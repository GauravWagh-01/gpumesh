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
#include <vector>

#include <openssl/asn1.h>
#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include "gpumesh/mock_backend.hpp"
#include "gpumesh/mtls_transport.hpp"
#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/wire_protocol_v2.hpp"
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
    CertBundle rogue_ca;
    std::array<CertBundle, 4> nodes;
    CertBundle rogue_node;
};

struct TokenEventRecord {
    uint64_t session_id = 0;
    uint32_t sequence_pos = 0;
    int32_t token_id = 0;
    bool is_final = false;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
};

struct FinishWaiter {
    std::mutex mutex{};
    std::condition_variable cv{};
    bool finished = false;
    uint64_t session_id = 0;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
    std::string error{};

    void notify(uint64_t sid, gpumesh::ExecutionStatus st, const std::string& err) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished = true;
            session_id = sid;
            status = st;
            error = err;
        }
        cv.notify_all();
    }

    bool wait(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [this]() { return finished; });
    }
};

struct TokenCollector {
    std::mutex mutex{};
    std::vector<TokenEventRecord> events{};

    void record(uint64_t sid,
                uint32_t pos,
                int32_t token,
                bool is_final,
                gpumesh::ExecutionStatus status) {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back(TokenEventRecord{sid, pos, token, is_final, status});
    }

    std::vector<TokenEventRecord> snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return events;
    }
};

constexpr std::array<uint8_t, 16> kTestPipelineId = {
    0x10u, 0x20u, 0x30u, 0x40u, 0x50u, 0x60u, 0x70u, 0x80u,
    0x90u, 0xA0u, 0xB0u, 0xC0u, 0xD0u, 0xE0u, 0xF0u, 0x01u,
};

std::array<uint8_t, 16> encode_session_uuid(uint64_t session_id) noexcept {
    std::array<uint8_t, 16> out{};
    gpumesh::detail::write_le_u64(out.data(), session_id);
    return out;
}

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "sim-llama-32l";
    shard.model_version = "v2";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

gpumesh::SessionConfig make_session_config(uint32_t max_tokens,
                                           std::vector<int32_t> eos_tokens = {}) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = 256;
    cfg.batch_size = 1;
    cfg.stop.max_tokens = max_tokens;
    cfg.stop.eos_token_ids = std::move(eos_tokens);
    return cfg;
}

std::string spiffe_for_node(std::size_t idx) {
    return "spiffe://gpumesh/nodes/node-" + std::to_string(idx);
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

// ---------------------------------------------------------------------------
// Test 1: Full 4-worker mTLS ring inference (MAX_TOKENS and EOS)
// ---------------------------------------------------------------------------
void run_four_worker_mtls_case(const TestPki& pki,
                               uint64_t session_id,
                               const gpumesh::SessionConfig& session_cfg,
                               const std::vector<int32_t>& fixed_tokens,
                               const std::vector<int32_t>& expected_tokens,
                               const std::vector<uint32_t>& expected_positions,
                               gpumesh::ExecutionStatus expected_status) {
    TokenCollector last_tokens;
    FinishWaiter first_done;
    FinishWaiter mid1_done;
    FinishWaiter mid2_done;
    FinishWaiter last_done;

    auto make_backend = [&]() {
        gpumesh::MockBackendConfig bcfg{};
        bcfg.hidden_size = 32;
        bcfg.vocab_size = 32000;
        bcfg.prefill_latency_ms = 0;
        bcfg.decode_latency_ms = 0;
        bcfg.fixed_token_sequence = fixed_tokens;
        return std::make_shared<gpumesh::MockComputeBackend>(bcfg);
    };

    auto make_node_cfg = [&](const std::string& id,
                             gpumesh::StageRole role,
                             uint32_t start_l,
                             uint32_t end_l,
                             std::size_t node_idx,
                             std::size_t prev_idx,
                             std::size_t next_idx,
                             FinishWaiter& waiter,
                             bool collect_tokens) {
        gpumesh::WorkerNodeConfig ncfg{};
        ncfg.worker_id = id;
        ncfg.role = role;
        ncfg.bind_host = "127.0.0.1";
        ncfg.listen_port = 0;
        ncfg.shard = make_shard(role, start_l, end_l);
        ncfg.default_session_config = session_cfg;
        ncfg.socket_timeout_ms = 500;
        ncfg.security_mode = gpumesh::DataPlaneSecurityMode::MTLS;
        ncfg.mtls = make_mtls_dp_config(pki, node_idx, prev_idx, next_idx, /*generation=*/7u);
        if (collect_tokens) {
            ncfg.on_token_event = [&last_tokens](uint64_t sid,
                                                 uint32_t pos,
                                                 int32_t tok,
                                                 bool is_final,
                                                 gpumesh::ExecutionStatus st) {
                last_tokens.record(sid, pos, tok, is_final, st);
            };
        }
        ncfg.on_session_finished = [&waiter](uint64_t sid,
                                             gpumesh::ExecutionStatus st,
                                             const std::string& err) {
            waiter.notify(sid, st, err);
        };
        return ncfg;
    };

    gpumesh::WorkerNode first(
        make_node_cfg("mtls-first", gpumesh::StageRole::FIRST, 0, 7, 0, 3, 1, first_done, false),
        make_backend());
    gpumesh::WorkerNode mid1(
        make_node_cfg("mtls-mid1", gpumesh::StageRole::MIDDLE, 8, 15, 1, 0, 2, mid1_done, false),
        make_backend());
    gpumesh::WorkerNode mid2(
        make_node_cfg("mtls-mid2", gpumesh::StageRole::MIDDLE, 16, 23, 2, 1, 3, mid2_done, false),
        make_backend());
    gpumesh::WorkerNode last(
        make_node_cfg("mtls-last", gpumesh::StageRole::LAST, 24, 31, 3, 2, 0, last_done, true),
        make_backend());

    CHECK(first.start());
    CHECK(mid1.start());
    CHECK(mid2.start());
    CHECK(last.start());
    CHECK(first.bound_port() != 0u);
    CHECK(mid1.bound_port() != 0u);
    CHECK(mid2.bound_port() != 0u);
    CHECK(last.bound_port() != 0u);

    first.set_next_endpoint("127.0.0.1", mid1.bound_port());
    mid1.set_next_endpoint("127.0.0.1", mid2.bound_port());
    mid2.set_next_endpoint("127.0.0.1", last.bound_port());
    last.set_next_endpoint("127.0.0.1", first.bound_port());

    const std::vector<int32_t> prompt = {1, 2, 3};
    CHECK(first.run_session_prompt(session_id, prompt, session_cfg));

    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    CHECK(last_done.wait(kTimeout));
    CHECK(first_done.wait(kTimeout));
    CHECK(mid1_done.wait(kTimeout));
    CHECK(mid2_done.wait(kTimeout));

    first.stop();
    mid1.stop();
    mid2.stop();
    last.stop();

    CHECK(first_done.status == expected_status);
    CHECK(mid1_done.status == expected_status);
    CHECK(mid2_done.status == expected_status);
    CHECK(last_done.status == expected_status);

    CHECK(first.stale_generation_drops() == 0u && first.protocol_errors() == 0u);
    CHECK(mid1.stale_generation_drops() == 0u && mid1.protocol_errors() == 0u);
    CHECK(mid2.stale_generation_drops() == 0u && mid2.protocol_errors() == 0u);
    CHECK(last.stale_generation_drops() == 0u && last.protocol_errors() == 0u);

    const auto events = last_tokens.snapshot();
    CHECK(events.size() == expected_tokens.size());
    for (std::size_t i = 0; i < events.size() && i < expected_tokens.size(); ++i) {
        CHECK(events[i].session_id == session_id);
        CHECK(events[i].token_id == expected_tokens[i]);
        CHECK(events[i].sequence_pos == expected_positions[i]);
        CHECK(events[i].is_final == (i + 1u == expected_tokens.size()));
    }
    if (!events.empty()) {
        CHECK(events.back().status == expected_status);
    }
}

void test_four_worker_mtls_ring(const TestPki& pki) {
    const std::vector<int32_t> fixed = {101, 102, 103, 104, 105};
    run_four_worker_mtls_case(
        pki,
        3001ULL,
        make_session_config(/*max_tokens=*/4),
        fixed,
        {101, 102, 103, 104},
        {3u, 4u, 5u, 6u},
        gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

    run_four_worker_mtls_case(
        pki,
        3002ULL,
        make_session_config(/*max_tokens=*/10, /*eos_tokens=*/{103}),
        fixed,
        {101, 102, 103},
        {3u, 4u, 5u},
        gpumesh::ExecutionStatus::STOP_EOS);
}

// ---------------------------------------------------------------------------
// Test 2: Generation fencing
// ---------------------------------------------------------------------------
void test_generation_fencing(const TestPki& pki) {
    gpumesh::MockBackendConfig bcfg{};
    bcfg.hidden_size = 32;
    bcfg.vocab_size = 32000;
    auto backend = std::make_shared<gpumesh::MockComputeBackend>(bcfg);

    gpumesh::WorkerNodeConfig ncfg{};
    ncfg.worker_id = "gen-fence-receiver";
    ncfg.role = gpumesh::StageRole::LAST;
    ncfg.bind_host = "127.0.0.1";
    ncfg.listen_port = 0;
    ncfg.shard = make_shard(gpumesh::StageRole::LAST, 16, 31);
    ncfg.default_session_config = make_session_config(4);
    ncfg.socket_timeout_ms = 500;
    ncfg.security_mode = gpumesh::DataPlaneSecurityMode::MTLS;
    ncfg.mtls = make_mtls_dp_config(pki, /*node_idx=*/1, /*prev_idx=*/0, /*next_idx=*/0, /*generation=*/5u);

    gpumesh::WorkerNode node(ncfg, backend);
    CHECK(node.start());
    CHECK(node.pipeline_generation_id() == 5u);
    node.set_pipeline_generation(6u);
    CHECK(node.pipeline_generation_id() == 6u);

    gpumesh::net::MtlsConfig cli_cfg{};
    cli_cfg.ca_cert_pem_path = pki.cluster_ca.cert_path;
    cli_cfg.node_cert_pem_path = pki.nodes[0].cert_path;
    cli_cfg.node_key_pem_path = pki.nodes[0].key_path;
    cli_cfg.expected_peer_spiffe_id = spiffe_for_node(1);

    gpumesh::net::MtlsContext cli_ctx;
    std::string err;
    CHECK(gpumesh::net::MtlsContext::create(gpumesh::net::MtlsRole::CLIENT, cli_cfg, cli_ctx, err));

    // Connection A: valid HELLO(gen=6), stale ACTIVATIONS(gen=5), then PING(gen=6).
    {
        gpumesh::net::TcpSocket raw = gpumesh::net::TcpClient::connect("127.0.0.1", node.bound_port(), 3000);
        CHECK(raw.valid());
        gpumesh::net::MtlsSocket client(std::move(raw), cli_ctx);
        CHECK(client.handshake(err));

        gpumesh::FrameHeaderV2 hello{};
        hello.frame_type = gpumesh::FrameTypeV2::HELLO;
        hello.pipeline_id = kTestPipelineId;
        hello.pipeline_generation_id = 6u;
        hello.stage_index = 0u;
        hello.link_seq = 1u;
        CHECK(client.send_frame_v2(hello, {}, nullptr, 0u, err));

        gpumesh::FrameHeaderV2 act_hdr{};
        act_hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        act_hdr.pipeline_id = kTestPipelineId;
        act_hdr.pipeline_generation_id = 5u; // stale generation!
        act_hdr.batch_id = 1u;
        act_hdr.stage_index = 0u;
        act_hdr.dtype = gpumesh::WireDtypeV2::F32;
        act_hdr.link_seq = 2u;

        gpumesh::net::FrameEntryV2 entry{};
        entry.session_id = encode_session_uuid(9001ULL);
        entry.sequence_id = 0u;
        entry.sequence_pos = 0u;
        entry.token_count = 3u;
        entry.phase = gpumesh::BatchPhaseV2::PREFILL;
        entry.payload_offset = 0u;
        entry.payload_len = 3u * 32u * 4u;

        std::vector<uint8_t> payload(entry.payload_len, 0x01u);
        CHECK(client.send_frame_v2(act_hdr, {entry}, payload.data(), payload.size(), err));

        // Send PING to synchronize with server frame processing loop.
        gpumesh::FrameHeaderV2 ping{};
        ping.frame_type = gpumesh::FrameTypeV2::PING;
        ping.pipeline_id = kTestPipelineId;
        ping.pipeline_generation_id = 6u;
        ping.stage_index = 0u;
        ping.link_seq = 3u;
        CHECK(client.send_frame_v2(ping, {}, nullptr, 0u, err));

        gpumesh::FrameHeaderV2 pong{};
        std::vector<gpumesh::net::FrameEntryV2> pong_entries;
        std::vector<uint8_t> pong_payload;
        gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
        CHECK(client.recv_frame_v2(pong, pong_entries, pong_payload, val_err, err));
        CHECK(pong.frame_type == gpumesh::FrameTypeV2::PONG);

        client.close();
    }

    CHECK(node.stale_generation_drops() == 1u);
    CHECK(node.protocol_errors() == 0u);
    CHECK(backend->active_session_count() == 0u);
    CHECK(!backend->has_session("9001"));

    // Connection B: HELLO with stale generation -> dropped and connection closed.
    {
        gpumesh::net::TcpSocket raw = gpumesh::net::TcpClient::connect("127.0.0.1", node.bound_port(), 3000);
        CHECK(raw.valid());
        gpumesh::net::MtlsSocket client(std::move(raw), cli_ctx);
        CHECK(client.handshake(err));

        gpumesh::FrameHeaderV2 hello{};
        hello.frame_type = gpumesh::FrameTypeV2::HELLO;
        hello.pipeline_id = kTestPipelineId;
        hello.pipeline_generation_id = 5u; // stale generation!
        hello.stage_index = 0u;
        hello.link_seq = 1u;
        CHECK(client.send_frame_v2(hello, {}, nullptr, 0u, err));

        gpumesh::FrameHeaderV2 rx{};
        std::vector<gpumesh::net::FrameEntryV2> rx_entries;
        std::vector<uint8_t> rx_payload;
        gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
        CHECK(!client.recv_frame_v2(rx, rx_entries, rx_payload, val_err, err));

        client.close();
    }

    CHECK(node.stale_generation_drops() == 2u);
    CHECK(node.protocol_errors() == 0u);
    CHECK(backend->active_session_count() == 0u);

    node.stop();
}

// ---------------------------------------------------------------------------
// Test 3: Duplicate link_seq & malformed GPMS v2 headers
// ---------------------------------------------------------------------------
void test_link_seq_and_malformed_headers(const TestPki& pki) {
    gpumesh::MockBackendConfig bcfg{};
    bcfg.hidden_size = 32;
    auto backend = std::make_shared<gpumesh::MockComputeBackend>(bcfg);

    gpumesh::WorkerNodeConfig ncfg{};
    ncfg.worker_id = "proto-err-receiver";
    ncfg.role = gpumesh::StageRole::LAST;
    ncfg.bind_host = "127.0.0.1";
    ncfg.listen_port = 0;
    ncfg.shard = make_shard(gpumesh::StageRole::LAST, 16, 31);
    ncfg.default_session_config = make_session_config(4);
    ncfg.socket_timeout_ms = 500;
    ncfg.security_mode = gpumesh::DataPlaneSecurityMode::MTLS;
    ncfg.mtls = make_mtls_dp_config(pki, /*node_idx=*/1, /*prev_idx=*/0, /*next_idx=*/0, /*generation=*/1u);

    gpumesh::WorkerNode node(ncfg, backend);
    CHECK(node.start());

    gpumesh::net::MtlsConfig cli_cfg{};
    cli_cfg.ca_cert_pem_path = pki.cluster_ca.cert_path;
    cli_cfg.node_cert_pem_path = pki.nodes[0].cert_path;
    cli_cfg.node_key_pem_path = pki.nodes[0].key_path;
    cli_cfg.expected_peer_spiffe_id = spiffe_for_node(1);

    gpumesh::net::MtlsContext cli_ctx;
    std::string err;
    CHECK(gpumesh::net::MtlsContext::create(gpumesh::net::MtlsRole::CLIENT, cli_cfg, cli_ctx, err));

    auto expect_closed = [](gpumesh::net::MtlsSocket& client) {
        gpumesh::FrameHeaderV2 rx{};
        std::vector<gpumesh::net::FrameEntryV2> rx_entries;
        std::vector<uint8_t> rx_payload;
        gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
        std::string rx_err;
        return !client.recv_frame_v2(rx, rx_entries, rx_payload, val_err, rx_err);
    };

    // 3a) Duplicate link_seq (1 then 1 instead of 2)
    {
        gpumesh::net::TcpSocket raw = gpumesh::net::TcpClient::connect("127.0.0.1", node.bound_port(), 3000);
        CHECK(raw.valid());
        gpumesh::net::MtlsSocket client(std::move(raw), cli_ctx);
        CHECK(client.handshake(err));

        gpumesh::FrameHeaderV2 hello{};
        hello.frame_type = gpumesh::FrameTypeV2::HELLO;
        hello.pipeline_id = kTestPipelineId;
        hello.pipeline_generation_id = 1u;
        hello.link_seq = 1u;
        CHECK(client.send_frame_v2(hello, {}, nullptr, 0u, err));

        gpumesh::FrameHeaderV2 dup_ping{};
        dup_ping.frame_type = gpumesh::FrameTypeV2::PING;
        dup_ping.pipeline_id = kTestPipelineId;
        dup_ping.pipeline_generation_id = 1u;
        dup_ping.link_seq = 1u; // duplicate!
        CHECK(client.send_frame_v2(dup_ping, {}, nullptr, 0u, err));

        CHECK(expect_closed(client));
        client.close();
    }
    CHECK(node.protocol_errors() == 1u);

    // 3b) Malformed header: body_len > kWireV2MaxBodyBytes
    {
        gpumesh::net::TcpSocket raw = gpumesh::net::TcpClient::connect("127.0.0.1", node.bound_port(), 3000);
        CHECK(raw.valid());
        gpumesh::net::MtlsSocket client(std::move(raw), cli_ctx);
        CHECK(client.handshake(err));

        gpumesh::FrameHeaderV2 bad_hdr{};
        bad_hdr.frame_type = gpumesh::FrameTypeV2::PING;
        bad_hdr.pipeline_id = kTestPipelineId;
        bad_hdr.pipeline_generation_id = 1u;
        bad_hdr.body_len = static_cast<uint32_t>(gpumesh::kWireV2MaxBodyBytes + 1u);
        bad_hdr.link_seq = 1u;

        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw_hdr{};
        gpumesh::encode_header_v2(bad_hdr, raw_hdr);
        CHECK(client.send_all(raw_hdr.data(), raw_hdr.size(), err));

        CHECK(expect_closed(client));
        client.close();
    }
    CHECK(node.protocol_errors() == 2u);

    // 3c) Malformed header: bad magic
    {
        gpumesh::net::TcpSocket raw = gpumesh::net::TcpClient::connect("127.0.0.1", node.bound_port(), 3000);
        CHECK(raw.valid());
        gpumesh::net::MtlsSocket client(std::move(raw), cli_ctx);
        CHECK(client.handshake(err));

        gpumesh::FrameHeaderV2 bad_hdr{};
        bad_hdr.magic = 0xDEADBEEFu;
        bad_hdr.frame_type = gpumesh::FrameTypeV2::PING;
        bad_hdr.pipeline_id = kTestPipelineId;
        bad_hdr.pipeline_generation_id = 1u;
        bad_hdr.link_seq = 1u;

        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw_hdr{};
        gpumesh::encode_header_v2(bad_hdr, raw_hdr);
        CHECK(client.send_all(raw_hdr.data(), raw_hdr.size(), err));

        CHECK(expect_closed(client));
        client.close();
    }
    CHECK(node.protocol_errors() == 3u);

    node.stop();
}

// ---------------------------------------------------------------------------
// Test 4: Revoked peer serial, rogue CA, and wrong SPIFFE SAN rejection
// ---------------------------------------------------------------------------
bool attempt_mtls_ping(uint16_t port,
                       const gpumesh::net::MtlsConfig& cli_cfg,
                       uint64_t generation = 1u) {
    gpumesh::net::MtlsContext cli_ctx;
    std::string err;
    if (!gpumesh::net::MtlsContext::create(gpumesh::net::MtlsRole::CLIENT, cli_cfg, cli_ctx, err)) {
        return false;
    }
    gpumesh::net::TcpSocket raw = gpumesh::net::TcpClient::connect("127.0.0.1", port, 2000);
    if (!raw.valid()) {
        return false;
    }
    raw.set_timeouts(1000, 1000);
    gpumesh::net::MtlsSocket client(std::move(raw), cli_ctx);
    if (!client.handshake(err)) {
        client.close();
        return false;
    }

    gpumesh::FrameHeaderV2 ping{};
    ping.frame_type = gpumesh::FrameTypeV2::PING;
    ping.pipeline_id = kTestPipelineId;
    ping.pipeline_generation_id = generation;
    ping.link_seq = 1u;
    if (!client.send_frame_v2(ping, {}, nullptr, 0u, err)) {
        client.close();
        return false;
    }

    gpumesh::FrameHeaderV2 pong{};
    std::vector<gpumesh::net::FrameEntryV2> entries;
    std::vector<uint8_t> payload;
    gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
    const bool ok = client.recv_frame_v2(pong, entries, payload, val_err, err) &&
                    pong.frame_type == gpumesh::FrameTypeV2::PONG;
    client.close();
    return ok;
}

void test_peer_rejection(const TestPki& pki) {
    // 4a) Revoked peer serial at startup (node-0 has serial 0x1001)
    {
        auto backend = std::make_shared<gpumesh::MockComputeBackend>(gpumesh::MockBackendConfig{});
        gpumesh::WorkerNodeConfig ncfg{};
        ncfg.worker_id = "revoked-at-start";
        ncfg.role = gpumesh::StageRole::LAST;
        ncfg.bind_host = "127.0.0.1";
        ncfg.listen_port = 0;
        ncfg.shard = make_shard(gpumesh::StageRole::LAST, 16, 31);
        ncfg.socket_timeout_ms = 500;
        ncfg.security_mode = gpumesh::DataPlaneSecurityMode::MTLS;
        ncfg.mtls = make_mtls_dp_config(pki, 1, 0, 0, 1u);
        ncfg.mtls.server_tls.revoked_serials_hex = {"0x1001"};

        gpumesh::WorkerNode node(ncfg, backend);
        CHECK(node.start());

        gpumesh::net::MtlsConfig cli_cfg{};
        cli_cfg.ca_cert_pem_path = pki.cluster_ca.cert_path;
        cli_cfg.node_cert_pem_path = pki.nodes[0].cert_path;
        cli_cfg.node_key_pem_path = pki.nodes[0].key_path;
        cli_cfg.expected_peer_spiffe_id = spiffe_for_node(1);

        CHECK(!attempt_mtls_ping(node.bound_port(), cli_cfg));
        node.stop();
        CHECK(node.protocol_errors() >= 1u);
    }

    // 4b) Runtime update_revoked_serials + 4c) Rogue CA + 4d) Wrong SPIFFE SAN
    {
        auto backend = std::make_shared<gpumesh::MockComputeBackend>(gpumesh::MockBackendConfig{});
        gpumesh::WorkerNodeConfig ncfg{};
        ncfg.worker_id = "dynamic-revocation-and-san";
        ncfg.role = gpumesh::StageRole::LAST;
        ncfg.bind_host = "127.0.0.1";
        ncfg.listen_port = 0;
        ncfg.shard = make_shard(gpumesh::StageRole::LAST, 16, 31);
        ncfg.socket_timeout_ms = 500;
        ncfg.security_mode = gpumesh::DataPlaneSecurityMode::MTLS;
        ncfg.mtls = make_mtls_dp_config(pki, 1, 0, 0, 1u);

        gpumesh::WorkerNode node(ncfg, backend);
        CHECK(node.start());

        gpumesh::net::MtlsConfig node0_cli{};
        node0_cli.ca_cert_pem_path = pki.cluster_ca.cert_path;
        node0_cli.node_cert_pem_path = pki.nodes[0].cert_path;
        node0_cli.node_key_pem_path = pki.nodes[0].key_path;
        node0_cli.expected_peer_spiffe_id = spiffe_for_node(1);

        // Allowed before revocation
        CHECK(attempt_mtls_ping(node.bound_port(), node0_cli));
        CHECK(node.protocol_errors() == 0u);

        // 4c) Rogue CA rejected
        gpumesh::net::MtlsConfig rogue_cli{};
        rogue_cli.ca_cert_pem_path = pki.cluster_ca.cert_path;
        rogue_cli.node_cert_pem_path = pki.rogue_node.cert_path;
        rogue_cli.node_key_pem_path = pki.rogue_node.key_path;
        CHECK(!attempt_mtls_ping(node.bound_port(), rogue_cli));

        // 4d) Valid CA but wrong SPIFFE SAN (node-2 instead of expected node-0) rejected
        gpumesh::net::MtlsConfig wrong_san_cli{};
        wrong_san_cli.ca_cert_pem_path = pki.cluster_ca.cert_path;
        wrong_san_cli.node_cert_pem_path = pki.nodes[2].cert_path;
        wrong_san_cli.node_key_pem_path = pki.nodes[2].key_path;
        wrong_san_cli.expected_peer_spiffe_id = spiffe_for_node(1);
        CHECK(!attempt_mtls_ping(node.bound_port(), wrong_san_cli));

        // 4b) Revoke node-0 serial dynamically -> subsequent node-0 connection rejected
        std::string rev_err;
        CHECK(node.update_revoked_serials({"0x1001"}, &rev_err));
        CHECK(rev_err.empty());
        CHECK(!attempt_mtls_ping(node.bound_port(), node0_cli));

        node.stop();
        CHECK(node.protocol_errors() >= 3u);
    }
}

} // namespace

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / ("gpumesh_test_mtls_ring_v2_" + std::to_string(nonce));
    TempDirGuard guard(temp_dir);

    TestPki pki{
        create_ca(temp_dir, "cluster_ca", "gpumesh-cluster-ca", 1),
        create_ca(temp_dir, "rogue_ca", "gpumesh-rogue-ca", 2),
        {},
        {},
    };
    for (std::size_t i = 0; i < 4; ++i) {
        pki.nodes[i] = create_leaf_cert(
            temp_dir,
            "node_" + std::to_string(i),
            "node-" + std::to_string(i),
            spiffe_for_node(i),
            static_cast<long>(0x1001 + i),
            pki.cluster_ca);
    }
    pki.rogue_node = create_leaf_cert(
        temp_dir,
        "rogue_node",
        "rogue",
        "spiffe://gpumesh/nodes/rogue",
        0x2001,
        pki.rogue_ca);

    test_four_worker_mtls_ring(pki);
    test_generation_fencing(pki);
    test_link_seq_and_malformed_headers(pki);
    test_peer_rejection(pki);

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all GPUmesh mTLS GPMS v2 ring simulation checks passed.\n";
    return 0;
}
