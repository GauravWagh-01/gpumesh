#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <openssl/asn1.h>
#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include "gpumesh/batch_scheduler.hpp"
#include "gpumesh/mock_backend.hpp"
#include "gpumesh/mtls_transport.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/worker_node.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct EvpPkeyDeleter {
    void operator()(EVP_PKEY* k) const noexcept { EVP_PKEY_free(k); }
};
struct EvpPkeyCtxDeleter {
    void operator()(EVP_PKEY_CTX* c) const noexcept { EVP_PKEY_CTX_free(c); }
};
struct X509Deleter {
    void operator()(X509* x) const noexcept { X509_free(x); }
};
struct X509ExtDeleter {
    void operator()(X509_EXTENSION* e) const noexcept { X509_EXTENSION_free(e); }
};
struct BioDeleter {
    void operator()(BIO* b) const noexcept { BIO_free_all(b); }
};

using EvpPkeyPtr = std::unique_ptr<EVP_PKEY, EvpPkeyDeleter>;
using EvpPkeyCtxPtr = std::unique_ptr<EVP_PKEY_CTX, EvpPkeyCtxDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using X509ExtPtr = std::unique_ptr<X509_EXTENSION, X509ExtDeleter>;
using BioPtr = std::unique_ptr<BIO, BioDeleter>;

struct TempDirGuard {
    std::filesystem::path dir{};
    explicit TempDirGuard(const std::filesystem::path& p) : dir(p) {
        std::filesystem::create_directories(dir);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

EvpPkeyPtr generate_ec_key() {
    EvpPkeyCtxPtr ctx(EVP_PKEY_CTX_new_id(EVP_PKEY_EC, nullptr));
    if (!ctx || EVP_PKEY_keygen_init(ctx.get()) <= 0 ||
        EVP_PKEY_CTX_set_ec_paramgen_curve_nid(ctx.get(), NID_X9_62_prime256v1) <= 0) {
        throw std::runtime_error("failed to initialize EC keygen");
    }
    EVP_PKEY* raw = nullptr;
    if (EVP_PKEY_keygen(ctx.get(), &raw) <= 0 || raw == nullptr) {
        throw std::runtime_error("EVP_PKEY_keygen failed");
    }
    return EvpPkeyPtr(raw);
}

void add_x509_ext(X509* cert, X509* issuer, int nid, const char* value) {
    X509V3_CTX ctx{};
    X509V3_set_ctx_nodb(&ctx);
    X509V3_set_ctx(&ctx, issuer, cert, nullptr, nullptr, 0);
    X509ExtPtr ext(X509V3_EXT_conf_nid(nullptr, &ctx, nid, value));
    if (!ext || X509_add_ext(cert, ext.get(), -1) != 1) {
        throw std::runtime_error("failed to add X509 extension");
    }
}

void set_cn(X509_NAME* name, const std::string& cn) {
    if (X509_NAME_add_entry_by_txt(
            name,
            "CN",
            MBSTRING_UTF8,
            reinterpret_cast<const unsigned char*>(cn.data()),
            static_cast<int>(cn.size()),
            -1,
            0) != 1) {
        throw std::runtime_error("failed to set CN");
    }
}

struct CertBundle {
    EvpPkeyPtr key;
    X509Ptr cert;
    std::string key_path;
    std::string cert_path;
};

void write_pem_files(const std::filesystem::path& key_path,
                     const std::filesystem::path& cert_path,
                     EVP_PKEY* key,
                     X509* cert) {
    {
        BioPtr bio(BIO_new_file(key_path.string().c_str(), "wb"));
        if (!bio || PEM_write_bio_PrivateKey(bio.get(), key, nullptr, nullptr, 0, nullptr, nullptr) != 1) {
            throw std::runtime_error("failed to write private key PEM");
        }
    }
    {
        BioPtr bio(BIO_new_file(cert_path.string().c_str(), "wb"));
        if (!bio || PEM_write_bio_X509(bio.get(), cert) != 1) {
            throw std::runtime_error("failed to write X509 PEM");
        }
    }
}

CertBundle create_ca(const std::filesystem::path& dir,
                     const std::string& prefix,
                     const std::string& cn,
                     long serial) {
    CertBundle out;
    out.key = generate_ec_key();
    out.cert.reset(X509_new());
    X509_set_version(out.cert.get(), 2);
    ASN1_INTEGER_set(X509_get_serialNumber(out.cert.get()), serial);
    X509_gmtime_adj(X509_getm_notBefore(out.cert.get()), -60);
    X509_gmtime_adj(X509_getm_notAfter(out.cert.get()), 86400);
    X509_set_pubkey(out.cert.get(), out.key.get());

    X509_NAME* name = X509_get_subject_name(out.cert.get());
    set_cn(name, cn);
    X509_set_issuer_name(out.cert.get(), name);

    add_x509_ext(out.cert.get(), out.cert.get(), NID_basic_constraints, "critical,CA:TRUE");
    add_x509_ext(out.cert.get(), out.cert.get(), NID_key_usage, "critical,keyCertSign,cRLSign");
    add_x509_ext(out.cert.get(), out.cert.get(), NID_subject_key_identifier, "hash");

    if (X509_sign(out.cert.get(), out.key.get(), EVP_sha256()) <= 0) {
        throw std::runtime_error("failed to sign CA cert");
    }

    out.key_path = (dir / (prefix + ".key.pem")).string();
    out.cert_path = (dir / (prefix + ".cert.pem")).string();
    write_pem_files(out.key_path, out.cert_path, out.key.get(), out.cert.get());
    return out;
}

CertBundle create_leaf_cert(const std::filesystem::path& dir,
                            const std::string& prefix,
                            const std::string& cn,
                            const std::string& spiffe_id,
                            long serial,
                            const CertBundle& ca) {
    CertBundle out;
    out.key = generate_ec_key();
    out.cert.reset(X509_new());
    X509_set_version(out.cert.get(), 2);
    ASN1_INTEGER_set(X509_get_serialNumber(out.cert.get()), serial);
    X509_gmtime_adj(X509_getm_notBefore(out.cert.get()), -60);
    X509_gmtime_adj(X509_getm_notAfter(out.cert.get()), 86400);
    X509_set_pubkey(out.cert.get(), out.key.get());

    X509_NAME* subj = X509_get_subject_name(out.cert.get());
    set_cn(subj, cn);
    X509_set_issuer_name(out.cert.get(), X509_get_subject_name(ca.cert.get()));

    add_x509_ext(out.cert.get(), ca.cert.get(), NID_basic_constraints, "critical,CA:FALSE");
    add_x509_ext(out.cert.get(), ca.cert.get(), NID_key_usage, "critical,digitalSignature,keyEncipherment");
    add_x509_ext(out.cert.get(), ca.cert.get(), NID_ext_key_usage, "serverAuth,clientAuth");
    const std::string san = "URI:" + spiffe_id;
    add_x509_ext(out.cert.get(), ca.cert.get(), NID_subject_alt_name, san.c_str());

    if (X509_sign(out.cert.get(), ca.key.get(), EVP_sha256()) <= 0) {
        throw std::runtime_error("failed to sign leaf cert");
    }

    out.key_path = (dir / (prefix + ".key.pem")).string();
    out.cert_path = (dir / (prefix + ".cert.pem")).string();
    write_pem_files(out.key_path, out.cert_path, out.key.get(), out.cert.get());
    return out;
}

struct TestPki {
    CertBundle cluster_ca;
    std::array<CertBundle, 4> nodes;
};

struct TokenEventRecord {
    uint64_t session_id = 0;
    uint32_t sequence_pos = 0;
    int32_t token_id = 0;
    bool is_final = false;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
    std::chrono::steady_clock::time_point timestamp{};
};

struct MultiSessionTracker {
    std::mutex mutex{};
    std::condition_variable cv{};
    std::unordered_map<uint64_t, std::vector<TokenEventRecord>> tokens_by_session{};
    std::unordered_map<uint64_t, gpumesh::ExecutionStatus> finished_status{};

    void on_token(uint64_t sid,
                  uint32_t pos,
                  int32_t tok,
                  bool is_final,
                  gpumesh::ExecutionStatus st) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            tokens_by_session[sid].push_back(TokenEventRecord{
                sid, pos, tok, is_final, st, std::chrono::steady_clock::now()});
        }
        cv.notify_all();
    }

    void on_finished(uint64_t sid, gpumesh::ExecutionStatus st, const std::string& /*err*/) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished_status[sid] = st;
        }
        cv.notify_all();
    }

    bool wait_for_token_count(uint64_t sid, std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&]() {
            const auto it = tokens_by_session.find(sid);
            return it != tokens_by_session.end() && it->second.size() >= count;
        });
    }

    bool wait_for_all_finished(const std::vector<uint64_t>& session_ids,
                               std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&]() {
            for (uint64_t sid : session_ids) {
                if (finished_status.find(sid) == finished_status.end()) {
                    return false;
                }
            }
            return true;
        });
    }

    std::vector<TokenEventRecord> tokens_for(uint64_t sid) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = tokens_by_session.find(sid);
        if (it == tokens_by_session.end()) {
            return {};
        }
        return it->second;
    }

    gpumesh::ExecutionStatus status_for(uint64_t sid) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = finished_status.find(sid);
        if (it == finished_status.end()) {
            return gpumesh::ExecutionStatus::ERROR;
        }
        return it->second;
    }
};

constexpr std::array<uint8_t, 16> kTestPipelineId = {
    0x21u, 0x32u, 0x43u, 0x54u, 0x65u, 0x76u, 0x87u, 0x98u,
    0xA9u, 0xBAu, 0xCBu, 0xDCu, 0xEDu, 0xFEu, 0x0Fu, 0x10u,
};

std::string spiffe_for_node(std::size_t idx) {
    return "spiffe://gpumesh/nodes/node-" + std::to_string(idx);
}

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "sim-llama-32l";
    shard.model_version = "v2.1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

gpumesh::SessionConfig make_session_config(uint32_t context_length,
                                           uint32_t max_tokens,
                                           uint64_t seed) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = context_length;
    cfg.batch_size = 1u;
    cfg.sampling.seed = seed;
    cfg.stop.max_tokens = max_tokens;
    return cfg;
}

gpumesh::MtlsDataPlaneConfig make_mtls_dp_config(const TestPki& pki,
                                                 std::size_t node_idx,
                                                 std::size_t prev_idx,
                                                 std::size_t next_idx,
                                                 uint64_t generation = 1u) {
    gpumesh::MtlsDataPlaneConfig cfg{};
    cfg.server_tls.ca_cert_pem_path = pki.cluster_ca.cert_path;
    cfg.server_tls.node_cert_pem_path = pki.nodes[node_idx].cert_path;
    cfg.server_tls.node_key_pem_path = pki.nodes[node_idx].key_path;
    cfg.client_tls.ca_cert_pem_path = pki.cluster_ca.cert_path;
    cfg.client_tls.node_cert_pem_path = pki.nodes[node_idx].cert_path;
    cfg.client_tls.node_key_pem_path = pki.nodes[node_idx].key_path;
    cfg.pipeline_id = kTestPipelineId;
    cfg.pipeline_generation_id = generation;
    cfg.stage_index = static_cast<uint8_t>(node_idx);
    cfg.expected_prev_spiffe_id = spiffe_for_node(prev_idx);
    cfg.expected_next_spiffe_id = spiffe_for_node(next_idx);
    return cfg;
}

std::vector<int32_t> make_prompt(std::size_t length, int32_t base_token) {
    std::vector<int32_t> tokens;
    tokens.reserve(length);
    for (std::size_t i = 0; i < length; ++i) {
        tokens.push_back(base_token + static_cast<int32_t>(i * 3u + 1u));
    }
    return tokens;
}

struct ContinuousBatchingRing {
    MultiSessionTracker last_tracker{};
    MultiSessionTracker first_tracker{};
    MultiSessionTracker mid1_tracker{};
    MultiSessionTracker mid2_tracker{};

    std::unique_ptr<gpumesh::WorkerNode> first{};
    std::unique_ptr<gpumesh::WorkerNode> mid1{};
    std::unique_ptr<gpumesh::WorkerNode> mid2{};
    std::unique_ptr<gpumesh::WorkerNode> last{};

    bool start(const TestPki& pki,
               const gpumesh::MockBackendConfig& backend_cfg,
               const gpumesh::SessionConfig& default_session_cfg,
               const gpumesh::BatchSchedulerConfig& sched_cfg) {
        auto make_node = [&](const std::string& id,
                             gpumesh::StageRole role,
                             uint32_t start_l,
                             uint32_t end_l,
                             std::size_t node_idx,
                             std::size_t prev_idx,
                             std::size_t next_idx,
                             MultiSessionTracker& tracker,
                             bool collect_tokens) {
            gpumesh::WorkerNodeConfig ncfg{};
            ncfg.worker_id = id;
            ncfg.role = role;
            ncfg.bind_host = "127.0.0.1";
            ncfg.listen_port = 0;
            ncfg.shard = make_shard(role, start_l, end_l);
            ncfg.default_session_config = default_session_cfg;
            ncfg.socket_timeout_ms = 2000;
            ncfg.security_mode = gpumesh::DataPlaneSecurityMode::MTLS;
            ncfg.mtls = make_mtls_dp_config(
                pki, node_idx, prev_idx, next_idx, sched_cfg.pipeline_generation_id);
            ncfg.enable_continuous_batching = true;
            ncfg.batch_scheduler = sched_cfg;
            if (collect_tokens) {
                ncfg.on_token_event = [&tracker](uint64_t sid,
                                                 uint32_t pos,
                                                 int32_t tok,
                                                 bool is_final,
                                                 gpumesh::ExecutionStatus st) {
                    tracker.on_token(sid, pos, tok, is_final, st);
                };
            }
            ncfg.on_session_finished = [&tracker](uint64_t sid,
                                                  gpumesh::ExecutionStatus st,
                                                  const std::string& err) {
                tracker.on_finished(sid, st, err);
            };
            auto backend = std::make_shared<gpumesh::MockComputeBackend>(backend_cfg);
            return std::make_unique<gpumesh::WorkerNode>(std::move(ncfg), std::move(backend));
        };

        first = make_node("cb-first", gpumesh::StageRole::FIRST, 0, 7, 0, 3, 1, first_tracker, false);
        mid1 = make_node("cb-mid1", gpumesh::StageRole::MIDDLE, 8, 15, 1, 0, 2, mid1_tracker, false);
        mid2 = make_node("cb-mid2", gpumesh::StageRole::MIDDLE, 16, 23, 2, 1, 3, mid2_tracker, false);
        last = make_node("cb-last", gpumesh::StageRole::LAST, 24, 31, 3, 2, 0, last_tracker, true);

        if (!first->start() || !mid1->start() || !mid2->start() || !last->start()) {
            return false;
        }
        if (first->bound_port() == 0u || mid1->bound_port() == 0u ||
            mid2->bound_port() == 0u || last->bound_port() == 0u) {
            return false;
        }

        first->set_next_endpoint("127.0.0.1", mid1->bound_port());
        mid1->set_next_endpoint("127.0.0.1", mid2->bound_port());
        mid2->set_next_endpoint("127.0.0.1", last->bound_port());
        last->set_next_endpoint("127.0.0.1", first->bound_port());
        return true;
    }

    void stop() {
        if (first) first->stop();
        if (mid1) mid1->stop();
        if (mid2) mid2->stop();
        if (last) last->stop();
    }

    void check_clean_counters() const {
        CHECK(first->protocol_errors() == 0u);
        CHECK(mid1->protocol_errors() == 0u);
        CHECK(mid2->protocol_errors() == 0u);
        CHECK(last->protocol_errors() == 0u);
        CHECK(first->stale_generation_drops() == 0u);
        CHECK(mid1->stale_generation_drops() == 0u);
        CHECK(mid2->stale_generation_drops() == 0u);
        CHECK(last->stale_generation_drops() == 0u);
        CHECK(first->batch_scheduler_stale_drops() == 0u);
        CHECK(first->batch_scheduler_inflight_batches() == 0u);
    }
};

// ---------------------------------------------------------------------------
// Test 1: Fixed-seed batched vs single-session token parity
// ---------------------------------------------------------------------------
void test_fixed_seed_batched_vs_single_parity(const TestPki& pki) {
    gpumesh::MockBackendConfig backend_cfg{};
    backend_cfg.hidden_size = 32u;
    backend_cfg.vocab_size = 32000u;
    backend_cfg.prefill_latency_ms = 0u;
    backend_cfg.decode_latency_ms = 0u;
    backend_cfg.deterministic_seed = 4242ULL;

    const gpumesh::SessionConfig session_cfg =
        make_session_config(/*context_length=*/256u, /*max_tokens=*/8u, /*seed=*/7777ULL);

    gpumesh::BatchSchedulerConfig sched_cfg{};
    sched_cfg.n_batch = 64u;
    sched_cfg.prefill_chunk_size = 16u;
    sched_cfg.max_prefill_per_decode_batch = 32u;
    sched_cfg.min_prefill_tokens_per_batch = 16u;
    sched_cfg.max_batch_sequences = 8u;
    sched_cfg.max_inflight_batches = 4u;
    sched_cfg.pipeline_generation_id = 3u;

    struct SessionSpec {
        uint64_t id = 0;
        std::vector<int32_t> prompt{};
    };
    const std::vector<SessionSpec> specs = {
        {4001ULL, make_prompt(5u, 100)},
        {4002ULL, make_prompt(18u, 200)},
        {4003ULL, make_prompt(40u, 300)},
        {4004ULL, make_prompt(12u, 400)},
    };

    constexpr auto kTimeout = std::chrono::milliseconds(10000);

    // 1) Single-session baseline: run each session one at a time on the 4-worker mTLS ring.
    std::unordered_map<uint64_t, std::vector<int32_t>> baseline_tokens;
    {
        ContinuousBatchingRing baseline_ring;
        CHECK(baseline_ring.start(pki, backend_cfg, session_cfg, sched_cfg));

        for (const SessionSpec& spec : specs) {
            CHECK(baseline_ring.first->submit_batched_turn(spec.id, spec.prompt, session_cfg));
            CHECK(baseline_ring.last_tracker.wait_for_all_finished({spec.id}, kTimeout));
            CHECK(baseline_ring.first_tracker.wait_for_all_finished({spec.id}, kTimeout));
            CHECK(baseline_ring.mid1_tracker.wait_for_all_finished({spec.id}, kTimeout));
            CHECK(baseline_ring.mid2_tracker.wait_for_all_finished({spec.id}, kTimeout));

            CHECK(baseline_ring.last_tracker.status_for(spec.id) ==
                  gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

            const auto events = baseline_ring.last_tracker.tokens_for(spec.id);
            CHECK(events.size() == 8u);
            std::vector<int32_t> toks;
            toks.reserve(events.size());
            for (std::size_t i = 0; i < events.size(); ++i) {
                CHECK(events[i].sequence_pos ==
                      static_cast<uint32_t>(spec.prompt.size() + i));
                CHECK(events[i].is_final == (i + 1u == events.size()));
                toks.push_back(events[i].token_id);
            }
            baseline_tokens[spec.id] = std::move(toks);
        }

        baseline_ring.stop();
        baseline_ring.check_clean_counters();
    }

    // 2) Concurrent continuous-batching run with staggered arrivals.
    {
        ContinuousBatchingRing batched_ring;
        CHECK(batched_ring.start(pki, backend_cfg, session_cfg, sched_cfg));

        CHECK(batched_ring.first->submit_batched_turn(
            specs[0].id, specs[0].prompt, session_cfg));
        CHECK(batched_ring.first->submit_batched_turn(
            specs[1].id, specs[1].prompt, session_cfg));

        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        CHECK(batched_ring.first->submit_batched_turn(
            specs[2].id, specs[2].prompt, session_cfg));

        std::this_thread::sleep_for(std::chrono::milliseconds(3));
        CHECK(batched_ring.first->submit_batched_turn(
            specs[3].id, specs[3].prompt, session_cfg));

        const std::vector<uint64_t> all_ids = {
            specs[0].id, specs[1].id, specs[2].id, specs[3].id};
        CHECK(batched_ring.last_tracker.wait_for_all_finished(all_ids, kTimeout));
        CHECK(batched_ring.first_tracker.wait_for_all_finished(all_ids, kTimeout));
        CHECK(batched_ring.mid1_tracker.wait_for_all_finished(all_ids, kTimeout));
        CHECK(batched_ring.mid2_tracker.wait_for_all_finished(all_ids, kTimeout));

        batched_ring.stop();
        batched_ring.check_clean_counters();

        for (const SessionSpec& spec : specs) {
            CHECK(batched_ring.last_tracker.status_for(spec.id) ==
                  gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
            CHECK(batched_ring.first_tracker.status_for(spec.id) ==
                  gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

            const auto events = batched_ring.last_tracker.tokens_for(spec.id);
            CHECK(events.size() == 8u);
            std::vector<int32_t> batched_toks;
            batched_toks.reserve(events.size());
            for (std::size_t i = 0; i < events.size(); ++i) {
                CHECK(events[i].sequence_pos ==
                      static_cast<uint32_t>(spec.prompt.size() + i));
                CHECK(events[i].is_final == (i + 1u == events.size()));
                batched_toks.push_back(events[i].token_id);
            }
            CHECK(batched_toks == baseline_tokens[spec.id]);
        }
    }
}

// ---------------------------------------------------------------------------
// Test 2: Chunked prefill bounded decode latency
// ---------------------------------------------------------------------------
void test_chunked_prefill_bounded_decode_latency(const TestPki& pki) {
    gpumesh::MockBackendConfig backend_cfg{};
    backend_cfg.hidden_size = 32u;
    backend_cfg.vocab_size = 32000u;
    backend_cfg.prefill_latency_ms = 2u;
    backend_cfg.decode_latency_ms = 1u;
    backend_cfg.deterministic_seed = 9001ULL;

    const gpumesh::SessionConfig session_cfg =
        make_session_config(/*context_length=*/512u, /*max_tokens=*/24u, /*seed=*/5555ULL);

    gpumesh::BatchSchedulerConfig sched_cfg{};
    sched_cfg.n_batch = 64u;
    sched_cfg.prefill_chunk_size = 32u;
    sched_cfg.max_prefill_per_decode_batch = 32u;
    sched_cfg.min_prefill_tokens_per_batch = 16u;
    sched_cfg.max_batch_sequences = 8u;
    sched_cfg.max_inflight_batches = 2u;
    sched_cfg.pipeline_generation_id = 11u;

    ContinuousBatchingRing ring;
    CHECK(ring.start(pki, backend_cfg, session_cfg, sched_cfg));

    constexpr uint64_t kDecodeSessionId = 5001ULL;
    constexpr uint64_t kLongPrefillSessionId = 5002ULL;
    const std::vector<int32_t> decode_prompt = make_prompt(4u, 10);
    const std::vector<int32_t> long_prompt = make_prompt(200u, 1000);

    constexpr auto kTimeout = std::chrono::milliseconds(15000);

    // Start the decode session and wait until it is actively decoding.
    CHECK(ring.first->submit_batched_turn(kDecodeSessionId, decode_prompt, session_cfg));
    CHECK(ring.last_tracker.wait_for_token_count(kDecodeSessionId, 2u, kTimeout));

    // Submit the 200-token prefill (ceil(200 / 32) = 7 chunks).
    const auto prefill_submit_time = std::chrono::steady_clock::now();
    CHECK(ring.first->submit_batched_turn(kLongPrefillSessionId, long_prompt, session_cfg));

    const std::vector<uint64_t> both_ids = {kDecodeSessionId, kLongPrefillSessionId};
    CHECK(ring.last_tracker.wait_for_all_finished(both_ids, kTimeout));
    CHECK(ring.first_tracker.wait_for_all_finished(both_ids, kTimeout));
    CHECK(ring.mid1_tracker.wait_for_all_finished(both_ids, kTimeout));
    CHECK(ring.mid2_tracker.wait_for_all_finished(both_ids, kTimeout));

    ring.stop();
    ring.check_clean_counters();

    const auto decode_events = ring.last_tracker.tokens_for(kDecodeSessionId);
    const auto prefill_events = ring.last_tracker.tokens_for(kLongPrefillSessionId);
    CHECK(decode_events.size() == 24u);
    CHECK(prefill_events.size() == 24u);
    CHECK(prefill_events.front().sequence_pos == 200u);
    CHECK(decode_events.front().sequence_pos == 4u);

    if (!prefill_events.empty()) {
        const auto prefill_first_token_time = prefill_events.front().timestamp;
        std::size_t interleaved_decode_steps = 0u;
        for (const auto& ev : decode_events) {
            if (ev.timestamp > prefill_submit_time && ev.timestamp < prefill_first_token_time) {
                ++interleaved_decode_steps;
            }
        }
        // With 7 prefill chunks of 32 tokens and max_prefill_per_decode_batch = 32,
        // the decode session must interleave multiple decode steps before prefill finishes.
        CHECK(interleaved_decode_steps >= 3u);
    }
}

// ---------------------------------------------------------------------------
// Test 3: StageRole::SINGLE continuous batching & cancellation
// ---------------------------------------------------------------------------
void test_single_worker_continuous_batching() {
    gpumesh::MockBackendConfig backend_cfg{};
    backend_cfg.hidden_size = 32u;
    backend_cfg.vocab_size = 32000u;
    backend_cfg.deterministic_seed = 77ULL;

    const gpumesh::SessionConfig session_cfg =
        make_session_config(/*context_length=*/256u, /*max_tokens=*/6u, /*seed=*/1234ULL);

    gpumesh::BatchSchedulerConfig sched_cfg{};
    sched_cfg.n_batch = 64u;
    sched_cfg.prefill_chunk_size = 16u;
    sched_cfg.max_prefill_per_decode_batch = 32u;
    sched_cfg.min_prefill_tokens_per_batch = 16u;
    sched_cfg.max_batch_sequences = 8u;
    sched_cfg.max_inflight_batches = 2u;
    sched_cfg.pipeline_generation_id = 1u;

    MultiSessionTracker tracker;
    gpumesh::WorkerNodeConfig ncfg{};
    ncfg.worker_id = "cb-single";
    ncfg.role = gpumesh::StageRole::SINGLE;
    ncfg.shard = make_shard(gpumesh::StageRole::SINGLE, 0, 31);
    ncfg.default_session_config = session_cfg;
    ncfg.enable_continuous_batching = true;
    ncfg.batch_scheduler = sched_cfg;
    ncfg.on_token_event = [&tracker](uint64_t sid,
                                     uint32_t pos,
                                     int32_t tok,
                                     bool is_final,
                                     gpumesh::ExecutionStatus st) {
        tracker.on_token(sid, pos, tok, is_final, st);
    };
    ncfg.on_session_finished = [&tracker](uint64_t sid,
                                          gpumesh::ExecutionStatus st,
                                          const std::string& err) {
        tracker.on_finished(sid, st, err);
    };

    auto backend = std::make_shared<gpumesh::MockComputeBackend>(backend_cfg);
    gpumesh::WorkerNode node(std::move(ncfg), backend);
    CHECK(node.start());

    const std::vector<int32_t> p1 = make_prompt(10u, 11);
    const std::vector<int32_t> p2 = make_prompt(35u, 55);
    CHECK(node.submit_batched_turn(6001ULL, p1, session_cfg));
    CHECK(node.submit_batched_turn(6002ULL, p2, session_cfg));

    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    CHECK(tracker.wait_for_all_finished({6001ULL, 6002ULL}, kTimeout));
    CHECK(tracker.status_for(6001ULL) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(tracker.status_for(6002ULL) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(tracker.tokens_for(6001ULL).size() == 6u);
    CHECK(tracker.tokens_for(6002ULL).size() == 6u);

    const std::vector<int32_t> p_cancel = make_prompt(120u, 99);
    const gpumesh::SessionConfig long_cfg =
        make_session_config(/*context_length=*/256u, /*max_tokens=*/50u, /*seed=*/1234ULL);
    CHECK(node.submit_batched_turn(6003ULL, p_cancel, long_cfg));
    CHECK(node.cancel_batched_session(6003ULL));
    CHECK(tracker.wait_for_all_finished({6003ULL}, kTimeout));
    CHECK(tracker.status_for(6003ULL) == gpumesh::ExecutionStatus::ERROR);

    node.stop();
    CHECK(node.batch_scheduler_inflight_batches() == 0u);
    CHECK(node.batch_scheduler_stale_drops() == 0u);
}

void test_single_worker_kv_preemption() {
    gpumesh::MockBackendConfig backend_cfg{};
    backend_cfg.hidden_size = 32u;
    backend_cfg.vocab_size = 32000u;
    backend_cfg.prefill_latency_ms = 0u;
    backend_cfg.decode_latency_ms = 0u;
    backend_cfg.deterministic_seed = 314159ULL;

    const gpumesh::SessionConfig session_cfg =
        make_session_config(/*context_length=*/32u, /*max_tokens=*/3u, /*seed=*/1111ULL);

    gpumesh::BatchSchedulerConfig sched_cfg{};
    sched_cfg.n_batch = 32u;
    sched_cfg.prefill_chunk_size = 4u;
    sched_cfg.max_prefill_per_decode_batch = 8u;
    sched_cfg.min_prefill_tokens_per_batch = 4u;
    sched_cfg.max_batch_sequences = 4u;
    sched_cfg.max_inflight_batches = 4u;
    sched_cfg.pipeline_generation_id = 1u;
    sched_cfg.kv_tokens_per_page = 16u;
    sched_cfg.kv_page_bytes = 2048u;
    sched_cfg.kv_total_pages = 4u;  // exactly two 32-token sessions

    MultiSessionTracker tracker;
    gpumesh::WorkerNodeConfig ncfg{};
    ncfg.worker_id = "cb-kv-single";
    ncfg.role = gpumesh::StageRole::SINGLE;
    ncfg.shard = make_shard(gpumesh::StageRole::SINGLE, 0, 31);
    ncfg.default_session_config = session_cfg;
    ncfg.enable_continuous_batching = true;
    ncfg.batch_scheduler = sched_cfg;
    ncfg.on_token_event = [&tracker](uint64_t sid,
                                     uint32_t pos,
                                     int32_t tok,
                                     bool is_final,
                                     gpumesh::ExecutionStatus st) {
        tracker.on_token(sid, pos, tok, is_final, st);
    };
    ncfg.on_session_finished = [&tracker](uint64_t sid,
                                          gpumesh::ExecutionStatus st,
                                          const std::string& err) {
        tracker.on_finished(sid, st, err);
    };

    auto backend = std::make_shared<gpumesh::MockComputeBackend>(backend_cfg);
    gpumesh::WorkerNode node(std::move(ncfg), backend);
    CHECK(node.start());

    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    const std::vector<int32_t> prompt_a = make_prompt(5u, 10);
    const std::vector<int32_t> prompt_b = make_prompt(5u, 50);

    CHECK(node.submit_batched_turn(7101ULL, prompt_a, session_cfg));
    CHECK(tracker.wait_for_all_finished({7101ULL}, kTimeout));
    CHECK(tracker.status_for(7101ULL) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    std::vector<int32_t> baseline_a;
    for (const auto& ev : tracker.tokens_for(7101ULL)) {
        baseline_a.push_back(ev.token_id);
    }
    CHECK(baseline_a.size() == 3u);

    CHECK(node.submit_batched_turn(7102ULL, prompt_b, session_cfg));
    CHECK(tracker.wait_for_all_finished({7102ULL}, kTimeout));
    CHECK(tracker.status_for(7102ULL) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(tracker.tokens_for(7101ULL).size() == 3u);

    // KV budget is full of idle sessions. Resubmitting an evicted session ID
    // must preempt (even when it picks the same idle victim) and finish cleanly.
    CHECK(node.submit_batched_turn(7101ULL, prompt_a, session_cfg));
    CHECK(tracker.wait_for_token_count(7101ULL, 6u, kTimeout));
    CHECK(tracker.status_for(7101ULL) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(tracker.tokens_for(7101ULL).size() == 6u);
    const auto second_run = tracker.tokens_for(7101ULL);
    CHECK(second_run.size() == 6u);
    if (second_run.size() == 6u) {
        for (std::size_t i = 0; i < 3u; ++i) {
            CHECK(second_run[3u + i].token_id == baseline_a[i]);
        }
    }

    // A brand-new session also preempts an idle victim when the budget is full.
    CHECK(node.submit_batched_turn(7105ULL, prompt_a, session_cfg));
    CHECK(tracker.wait_for_all_finished({7105ULL}, kTimeout));
    CHECK(tracker.status_for(7105ULL) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(tracker.tokens_for(7105ULL).size() == 3u);
    // Preempted idle sessions already finished; they must not flip to ERROR.
    CHECK(tracker.status_for(7102ULL) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

    node.stop();
    CHECK(node.batch_scheduler_inflight_batches() == 0u);
}

// ---------------------------------------------------------------------------
// Test 5: Mixed stop-and-continue batch with per-session StopConfig (§8.4)
// ---------------------------------------------------------------------------
void test_mixed_stop_and_continue_batch(const TestPki& pki) {
    gpumesh::MockBackendConfig backend_cfg{};
    backend_cfg.hidden_size = 32u;
    backend_cfg.vocab_size = 32000u;
    backend_cfg.prefill_latency_ms = 2u;
    backend_cfg.decode_latency_ms = 2u;
    backend_cfg.deterministic_seed = 1357ULL;

    gpumesh::BatchSchedulerConfig sched_cfg{};
    sched_cfg.n_batch = 64u;
    sched_cfg.prefill_chunk_size = 16u;
    sched_cfg.max_prefill_per_decode_batch = 32u;
    sched_cfg.min_prefill_tokens_per_batch = 16u;
    sched_cfg.max_batch_sequences = 8u;
    sched_cfg.max_inflight_batches = 4u;
    sched_cfg.pipeline_generation_id = 17u;

    const auto cfg_a = make_session_config(256u, 2u, 3333ULL);
    const auto cfg_b = make_session_config(512u, 5u, 4444ULL);
    const auto default_cfg = make_session_config(256u, 5u, 5555ULL);

    constexpr uint64_t kShortId = 8001ULL;
    constexpr uint64_t kLongId = 8002ULL;
    const std::vector<int32_t> prompt_a = make_prompt(6u, 20);
    const std::vector<int32_t> prompt_b = make_prompt(10u, 70);

    constexpr auto kTimeout = std::chrono::milliseconds(15000);

    ContinuousBatchingRing ring;
    CHECK(ring.start(pki, backend_cfg, default_cfg, sched_cfg));

    auto configure_downstream = [&](uint64_t sid, const gpumesh::SessionConfig& cfg) {
        CHECK(ring.mid1->configure_batched_session(sid, cfg));
        CHECK(ring.mid2->configure_batched_session(sid, cfg));
        CHECK(ring.last->configure_batched_session(sid, cfg));
    };
    configure_downstream(kShortId, cfg_a);
    configure_downstream(kLongId, cfg_b);

    CHECK(ring.first->submit_batched_turn(kShortId, prompt_a, cfg_a));
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    CHECK(ring.first->submit_batched_turn(kLongId, prompt_b, cfg_b));

    const std::vector<uint64_t> ids = {kShortId, kLongId};
    CHECK(ring.last_tracker.wait_for_all_finished(ids, kTimeout));
    CHECK(ring.first_tracker.wait_for_all_finished(ids, kTimeout));
    CHECK(ring.mid1_tracker.wait_for_all_finished(ids, kTimeout));
    CHECK(ring.mid2_tracker.wait_for_all_finished(ids, kTimeout));

    ring.stop();
    ring.check_clean_counters();

    for (uint64_t sid : ids) {
        CHECK(ring.last_tracker.status_for(sid) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
        CHECK(ring.first_tracker.status_for(sid) == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    }
    const auto short_events = ring.last_tracker.tokens_for(kShortId);
    const auto long_events = ring.last_tracker.tokens_for(kLongId);
    CHECK(short_events.size() == 2u);
    CHECK(long_events.size() == 5u);
    for (std::size_t i = 0; i < short_events.size(); ++i) {
        CHECK(short_events[i].sequence_pos == static_cast<uint32_t>(prompt_a.size() + i));
        CHECK(short_events[i].is_final == (i + 1u == short_events.size()));
    }
    for (std::size_t i = 0; i < long_events.size(); ++i) {
        CHECK(long_events[i].sequence_pos == static_cast<uint32_t>(prompt_b.size() + i));
        CHECK(long_events[i].is_final == (i + 1u == long_events.size()));
    }
    // The longer session must keep decoding after the short session stops.
    CHECK(!short_events.empty() && !long_events.empty());
    if (!short_events.empty() && !long_events.empty()) {
        CHECK(long_events.back().sequence_pos > short_events.back().sequence_pos);
    }
}

} // namespace

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() /
        ("gpumesh_test_continuous_batching_" + std::to_string(nonce));
    TempDirGuard guard(temp_dir);

    TestPki pki{
        create_ca(temp_dir, "cluster_ca", "gpumesh-cluster-ca", 1),
        {},
    };
    for (std::size_t i = 0; i < 4; ++i) {
        pki.nodes[i] = create_leaf_cert(
            temp_dir,
            "node_" + std::to_string(i),
            "node-" + std::to_string(i),
            spiffe_for_node(i),
            static_cast<long>(0x3001 + i),
            pki.cluster_ca);
    }

    test_fixed_seed_batched_vs_single_parity(pki);
    test_chunked_prefill_bounded_decode_latency(pki);
    test_single_worker_continuous_batching();
    test_single_worker_kv_preemption();
    test_mixed_stop_and_continue_batch(pki);

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all GPUmesh continuous batching simulation checks passed.\n";
    return 0;
}
