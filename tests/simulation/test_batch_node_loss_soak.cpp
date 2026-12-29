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

constexpr std::array<uint8_t, 16> kTestPipelineId = {
    0x31u, 0x42u, 0x53u, 0x64u, 0x75u, 0x86u, 0x97u, 0xA8u,
    0xB9u, 0xCAu, 0xDBu, 0xECu, 0xFDu, 0x0Eu, 0x1Fu, 0x20u,
};

std::string spiffe_for_node(std::size_t idx) {
    return "spiffe://gpumesh/nodes/node-" + std::to_string(idx);
}

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "soak-llama-32l";
    shard.model_version = "v2.1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

gpumesh::SessionConfig make_session_config(uint32_t max_tokens, uint64_t seed) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = 256u;
    cfg.batch_size = 1u;
    cfg.sampling.seed = seed;
    cfg.stop.max_tokens = max_tokens;
    return cfg;
}

gpumesh::MtlsDataPlaneConfig make_mtls_dp_config(const TestPki& pki,
                                                 std::size_t node_idx,
                                                 std::size_t prev_idx,
                                                 std::size_t next_idx,
                                                 uint64_t generation) {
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
        tokens.push_back(base_token + static_cast<int32_t>(i * 5u + 1u));
    }
    return tokens;
}

struct TokenRecord {
    uint32_t sequence_pos = 0;
    int32_t token_id = 0;
    bool is_final = false;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
};

struct Tracker {
    std::mutex mutex{};
    std::condition_variable cv{};
    std::unordered_map<uint64_t, std::vector<TokenRecord>> tokens{};
    std::unordered_map<uint64_t, gpumesh::ExecutionStatus> finished{};

    void on_token(uint64_t sid, uint32_t pos, int32_t tok, bool is_final, gpumesh::ExecutionStatus st) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            tokens[sid].push_back(TokenRecord{pos, tok, is_final, st});
        }
        cv.notify_all();
    }

    void on_finished(uint64_t sid, gpumesh::ExecutionStatus st) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished[sid] = st;
        }
        cv.notify_all();
    }

    bool wait_tokens(uint64_t sid, std::size_t count, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&]() {
            const auto it = tokens.find(sid);
            return it != tokens.end() && it->second.size() >= count;
        });
    }

    bool wait_finished(const std::vector<uint64_t>& ids, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [&]() {
            for (uint64_t sid : ids) {
                if (finished.find(sid) == finished.end()) {
                    return false;
                }
            }
            return true;
        });
    }

    std::vector<TokenRecord> tokens_for(uint64_t sid) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = tokens.find(sid);
        return it == tokens.end() ? std::vector<TokenRecord>{} : it->second;
    }

    gpumesh::ExecutionStatus status_for(uint64_t sid) {
        std::lock_guard<std::mutex> lock(mutex);
        const auto it = finished.find(sid);
        return it == finished.end() ? gpumesh::ExecutionStatus::ERROR : it->second;
    }
};

struct SoakRing {
    Tracker first_tracker{};
    Tracker last_tracker{};

    std::unique_ptr<gpumesh::WorkerNode> first{};
    std::unique_ptr<gpumesh::WorkerNode> mid1{};
    std::unique_ptr<gpumesh::WorkerNode> mid2{};
    std::unique_ptr<gpumesh::WorkerNode> last{};

    bool start(const TestPki& pki,
               const gpumesh::MockBackendConfig& backend_cfg,
               const gpumesh::SessionConfig& session_cfg,
               const gpumesh::BatchSchedulerConfig& sched_cfg,
               uint64_t generation) {
        auto make_node = [&](const std::string& id,
                             gpumesh::StageRole role,
                             uint32_t start_l,
                             uint32_t end_l,
                             std::size_t node_idx,
                             std::size_t prev_idx,
                             std::size_t next_idx,
                             Tracker& tracker,
                             bool collect) {
            gpumesh::WorkerNodeConfig ncfg{};
            ncfg.worker_id = id;
            ncfg.role = role;
            ncfg.bind_host = "127.0.0.1";
            ncfg.listen_port = 0;
            ncfg.shard = make_shard(role, start_l, end_l);
            ncfg.default_session_config = session_cfg;
            ncfg.socket_timeout_ms = 1000;
            ncfg.peer_loss_timeout_ms = 1200;
            ncfg.security_mode = gpumesh::DataPlaneSecurityMode::MTLS;
            ncfg.mtls = make_mtls_dp_config(pki, node_idx, prev_idx, next_idx, generation);
            ncfg.enable_continuous_batching = true;
            ncfg.batch_scheduler = sched_cfg;
            ncfg.batch_scheduler.pipeline_generation_id = generation;
            if (collect) {
                ncfg.on_token_event = [&tracker](uint64_t sid,
                                                 uint32_t pos,
                                                 int32_t tok,
                                                 bool is_final,
                                                 gpumesh::ExecutionStatus st) {
                    tracker.on_token(sid, pos, tok, is_final, st);
                };
            }
            // Only FIRST and LAST own edge completion. MIDDLE nodes share
            // first_tracker storage but must not signal session completion
            // during peer shutdown.
            if (role == gpumesh::StageRole::FIRST || role == gpumesh::StageRole::LAST) {
                ncfg.on_session_finished = [&tracker](uint64_t sid,
                                                      gpumesh::ExecutionStatus st,
                                                      const std::string&) {
                    tracker.on_finished(sid, st);
                };
            }
            auto backend = std::make_shared<gpumesh::MockComputeBackend>(backend_cfg);
            return std::make_unique<gpumesh::WorkerNode>(std::move(ncfg), std::move(backend));
        };

        // FIRST only delivers session-finished callbacks; LAST emits tokens returned on the ring.
        first = make_node("soak-first", gpumesh::StageRole::FIRST, 0, 7, 0, 3, 1, first_tracker, false);
        mid1 = make_node("soak-mid1", gpumesh::StageRole::MIDDLE, 8, 15, 1, 0, 2, first_tracker, false);
        mid2 = make_node("soak-mid2", gpumesh::StageRole::MIDDLE, 16, 23, 2, 1, 3, first_tracker, false);
        last = make_node("soak-last", gpumesh::StageRole::LAST, 24, 31, 3, 2, 0, last_tracker, true);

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
};

} // namespace

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() /
        ("gpumesh_test_batch_node_loss_soak_" + std::to_string(nonce));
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
            static_cast<long>(0x4001 + i),
            pki.cluster_ca);
    }

    gpumesh::MockBackendConfig backend_cfg{};
    backend_cfg.hidden_size = 32u;
    backend_cfg.vocab_size = 32000u;
    backend_cfg.prefill_latency_ms = 2u;
    backend_cfg.decode_latency_ms = 5u;
    backend_cfg.deterministic_seed = 314159ULL;

    gpumesh::BatchSchedulerConfig sched_cfg{};
    sched_cfg.n_batch = 64u;
    sched_cfg.prefill_chunk_size = 8u;
    sched_cfg.max_prefill_per_decode_batch = 16u;
    sched_cfg.min_prefill_tokens_per_batch = 8u;
    sched_cfg.max_batch_sequences = 4u;
    sched_cfg.max_inflight_batches = 2u;

    constexpr uint32_t kTotalTokens = 16u;
    const auto session_cfg = make_session_config(kTotalTokens, /*seed=*/4242ULL);
    constexpr uint64_t kSessionA = 8101ULL;
    constexpr uint64_t kSessionB = 8102ULL;
    constexpr uint64_t kSessionC = 8103ULL;
    const std::vector<int32_t> prompt_a = make_prompt(14u, 100);
    const std::vector<int32_t> prompt_b = make_prompt(22u, 500);
    const std::vector<int32_t> prompt_c = make_prompt(10u, 900);

    constexpr auto kTimeout = std::chrono::milliseconds(15000);

    // 1) Uninterrupted baseline for both sessions.
    std::unordered_map<uint64_t, std::vector<int32_t>> baseline;
    {
        SoakRing baseline_ring;
        CHECK(baseline_ring.start(pki, backend_cfg, session_cfg, sched_cfg, 1u));
        CHECK(baseline_ring.first->submit_batched_turn(kSessionA, prompt_a, session_cfg));
        CHECK(baseline_ring.first->submit_batched_turn(kSessionB, prompt_b, session_cfg));
        CHECK(baseline_ring.first_tracker.wait_finished({kSessionA, kSessionB}, kTimeout));
        CHECK(baseline_ring.last_tracker.wait_finished({kSessionA, kSessionB}, kTimeout));

        for (uint64_t sid : {kSessionA, kSessionB}) {
            const auto events = baseline_ring.last_tracker.tokens_for(sid);
            CHECK(events.size() == kTotalTokens);
            CHECK(baseline_ring.last_tracker.status_for(sid) ==
                  gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
            std::vector<int32_t> toks;
            for (const auto& ev : events) {
                toks.push_back(ev.token_id);
            }
            baseline[sid] = std::move(toks);
        }
        baseline_ring.stop();
    }

    // 2) Batched soak run: kill MIDDLE mid-decode, then replay committed tokens.
    std::unordered_map<uint64_t, std::vector<int32_t>> committed;
    {
        SoakRing ring;
        CHECK(ring.start(pki, backend_cfg, session_cfg, sched_cfg, 1u));
        CHECK(ring.first->submit_batched_turn(kSessionA, prompt_a, session_cfg));
        CHECK(ring.first->submit_batched_turn(kSessionB, prompt_b, session_cfg));

        // Wait until both sessions have committed tokens through the ring.
        CHECK(ring.last_tracker.wait_tokens(kSessionA, 2u, kTimeout));
        CHECK(ring.last_tracker.wait_tokens(kSessionB, 2u, kTimeout));

        const auto kill_time = std::chrono::steady_clock::now();
        ring.mid1->stop();

        CHECK(ring.first_tracker.wait_finished({kSessionA, kSessionB}, kTimeout));
        const auto failure_latency = std::chrono::steady_clock::now() - kill_time;
        CHECK(failure_latency < std::chrono::seconds(8));
        // Stall handling must drop abandoned inflight batch credits so the
        // scheduler is not permanently blocked by max_inflight_batches.
        CHECK(ring.first->batch_scheduler_inflight_batches() == 0u);

        for (uint64_t sid : {kSessionA, kSessionB}) {
            CHECK(ring.first_tracker.status_for(sid) == gpumesh::ExecutionStatus::ERROR);
            const auto events = ring.last_tracker.tokens_for(sid);
            CHECK(!events.empty());
            CHECK(events.size() < kTotalTokens);
            std::vector<int32_t> toks;
            for (const auto& ev : events) {
                toks.push_back(ev.token_id);
            }
            // Committed tokens must be an exact prefix of the baseline (no corruption).
            const auto& base = baseline[sid];
            CHECK(toks.size() <= base.size());
            const bool prefix_ok = std::equal(toks.begin(), toks.end(), base.begin());
            CHECK(prefix_ok);
            committed[sid] = std::move(toks);
        }

        // Generation bump fences the failed pipeline generation.
        ring.first->set_pipeline_generation(2u);
        CHECK(ring.first->pipeline_generation_id() == 2u);

        ring.stop();
    }

    auto make_replay_prompt = [&](uint64_t sid) {
        std::vector<int32_t> replay_prompt = (sid == kSessionA) ? prompt_a : prompt_b;
        replay_prompt.insert(replay_prompt.end(), committed[sid].begin(), committed[sid].end());
        return replay_prompt;
    };
    auto make_replay_cfg = [&](uint64_t sid) {
        return make_session_config(
            static_cast<uint32_t>(kTotalTokens - committed[sid].size()), 4242ULL);
    };

    // Expected continuation for the replay prompts, run solo on a generation 2 ring
    // whose default SessionConfig matches the remaining max_tokens budget.
    std::unordered_map<uint64_t, std::vector<int32_t>> replay_expected;
    for (uint64_t sid : {kSessionA, kSessionB}) {
        const auto replay_cfg = make_replay_cfg(sid);
        SoakRing replay_solo;
        CHECK(replay_solo.start(pki, backend_cfg, replay_cfg, sched_cfg, 2u));
        CHECK(replay_solo.first->submit_batched_turn(
            sid, make_replay_prompt(sid), replay_cfg));
        CHECK(replay_solo.last_tracker.wait_finished({sid}, kTimeout));
        CHECK(replay_solo.first_tracker.wait_finished({sid}, kTimeout));
        CHECK(replay_solo.last_tracker.status_for(sid) ==
              gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
        std::vector<int32_t> toks;
        for (const auto& ev : replay_solo.last_tracker.tokens_for(sid)) {
            toks.push_back(ev.token_id);
        }
        CHECK(toks.size() == kTotalTokens - committed[sid].size());
        replay_expected[sid] = std::move(toks);
        replay_solo.stop();
    }

    // 3) Recovery: one generation 2 ring replays committed tokens (INV-9) for
    //    both surviving sessions concurrently, each with its own SessionConfig,
    //    without deadlock or token corruption.
    {
        SoakRing recovered;
        CHECK(recovered.start(pki, backend_cfg, session_cfg, sched_cfg, 2u));
        CHECK(recovered.first->pipeline_generation_id() == 2u);
        for (uint64_t sid : {kSessionA, kSessionB}) {
            const auto replay_cfg = make_replay_cfg(sid);
            CHECK(recovered.mid1->configure_batched_session(sid, replay_cfg));
            CHECK(recovered.mid2->configure_batched_session(sid, replay_cfg));
            CHECK(recovered.last->configure_batched_session(sid, replay_cfg));
        }
        for (uint64_t sid : {kSessionA, kSessionB}) {
            const auto replay_cfg = make_replay_cfg(sid);
            CHECK(recovered.first->submit_batched_turn(
                sid, make_replay_prompt(sid), replay_cfg));
        }
        CHECK(recovered.first_tracker.wait_finished({kSessionA, kSessionB}, kTimeout));
        CHECK(recovered.last_tracker.wait_finished({kSessionA, kSessionB}, kTimeout));
        for (uint64_t sid : {kSessionA, kSessionB}) {
            CHECK(recovered.first_tracker.status_for(sid) ==
                  gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
            CHECK(recovered.last_tracker.status_for(sid) ==
                  gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

            const auto replay_events = recovered.last_tracker.tokens_for(sid);
            std::vector<int32_t> combined = committed[sid];
            std::vector<int32_t> replay_toks;
            for (const auto& ev : replay_events) {
                CHECK(ev.sequence_pos ==
                      static_cast<uint32_t>(make_replay_prompt(sid).size() +
                                            replay_toks.size()));
                combined.push_back(ev.token_id);
                replay_toks.push_back(ev.token_id);
            }
            CHECK(replay_events.size() == kTotalTokens - committed[sid].size());
            CHECK(combined.size() == kTotalTokens);
            CHECK(replay_toks == replay_expected[sid]);
        }
        recovered.stop();
        CHECK(recovered.first->batch_scheduler_stale_drops() == 0u);
        CHECK(recovered.first->batch_scheduler_inflight_batches() == 0u);
        CHECK(recovered.first->protocol_errors() == 0u);
        CHECK(recovered.last->protocol_errors() == 0u);
    }

    // A fresh session submitted on a generation 2 ring also finishes cleanly.
    {
        SoakRing fresh;
        CHECK(fresh.start(pki, backend_cfg, session_cfg, sched_cfg, 2u));
        CHECK(fresh.first->submit_batched_turn(kSessionC, prompt_c, session_cfg));
        CHECK(fresh.first_tracker.wait_finished({kSessionC}, kTimeout));
        CHECK(fresh.last_tracker.wait_finished({kSessionC}, kTimeout));
        const auto c_events = fresh.last_tracker.tokens_for(kSessionC);
        CHECK(c_events.size() == kTotalTokens);
        CHECK(!c_events.empty());
        if (!c_events.empty()) {
            CHECK(c_events.front().sequence_pos == prompt_c.size());
        }
        fresh.stop();
        CHECK(fresh.first->batch_scheduler_inflight_batches() == 0u);
    }

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "PASSED: all GPUmesh batched node-loss soak checks passed.\n";
    return 0;
}
