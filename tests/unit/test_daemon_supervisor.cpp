#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <process.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include "gpumesh/daemon_command_dispatcher.hpp"
#include "gpumesh/daemon_control.hpp"
#include "gpumesh/daemon_control_client.hpp"
#include "gpumesh/daemon_supervisor.hpp"
#include "gpumesh/node_identity.hpp"

#ifndef GPUMESH_MOCK_WORKER_PATH
#error "GPUMESH_MOCK_WORKER_PATH must be defined"
#endif

namespace {

using namespace gpumesh::daemon;

struct BioDeleter {
    void operator()(BIO* b) const noexcept { BIO_free_all(b); }
};
struct EvpPkeyDeleter {
    void operator()(EVP_PKEY* k) const noexcept { EVP_PKEY_free(k); }
};
struct EvpPkeyCtxDeleter {
    void operator()(EVP_PKEY_CTX* c) const noexcept { EVP_PKEY_CTX_free(c); }
};
struct X509Deleter {
    void operator()(X509* x) const noexcept { X509_free(x); }
};
struct X509ReqDeleter {
    void operator()(X509_REQ* r) const noexcept { X509_REQ_free(r); }
};
struct X509ExtDeleter {
    void operator()(X509_EXTENSION* e) const noexcept { X509_EXTENSION_free(e); }
};
struct SslCtxDeleter {
    void operator()(SSL_CTX* c) const noexcept { SSL_CTX_free(c); }
};
struct SslDeleter {
    void operator()(SSL* s) const noexcept {
        if (s != nullptr) {
            SSL_free(s);
        }
    }
};

using BioPtr = std::unique_ptr<BIO, BioDeleter>;
using EvpPkeyPtr = std::unique_ptr<EVP_PKEY, EvpPkeyDeleter>;
using EvpPkeyCtxPtr = std::unique_ptr<EVP_PKEY_CTX, EvpPkeyCtxDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using X509ReqPtr = std::unique_ptr<X509_REQ, X509ReqDeleter>;
using X509ExtPtr = std::unique_ptr<X509_EXTENSION, X509ExtDeleter>;
using SslCtxPtr = std::unique_ptr<SSL_CTX, SslCtxDeleter>;
using SslPtr = std::unique_ptr<SSL, SslDeleter>;

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kNativeInvalid = INVALID_SOCKET;

void ensure_winsock() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        WSADATA wsa{};
        (void)::WSAStartup(MAKEWORD(2, 2), &wsa);
    });
}

void close_socket(NativeSocket s) noexcept {
    if (s != kNativeInvalid) {
        ::shutdown(s, SD_BOTH);
        ::closesocket(s);
    }
}

uint32_t current_pid() noexcept {
    return static_cast<uint32_t>(_getpid());
}
#else
using NativeSocket = int;
constexpr NativeSocket kNativeInvalid = -1;

void ensure_winsock() noexcept {}

void close_socket(NativeSocket s) noexcept {
    if (s != kNativeInvalid) {
        ::shutdown(s, SHUT_RDWR);
        ::close(s);
    }
}

uint32_t current_pid() noexcept {
    return static_cast<uint32_t>(getpid());
}
#endif

struct TestCa {
    EvpPkeyPtr key{};
    X509Ptr cert{};
    std::string cert_pem{};
    std::string fingerprint_hex{};
};

bool bio_to_string(BIO* bio, std::string& out) {
    BUF_MEM* mem = nullptr;
    BIO_get_mem_ptr(bio, &mem);
    if (mem == nullptr || mem->data == nullptr || mem->length == 0u) {
        return false;
    }
    out.assign(mem->data, mem->length);
    return true;
}

bool generate_test_ca(const std::string& cn, TestCa& out) {
    EvpPkeyCtxPtr pctx(EVP_PKEY_CTX_new_id(EVP_PKEY_EC, nullptr));
    if (!pctx || EVP_PKEY_keygen_init(pctx.get()) <= 0 ||
        EVP_PKEY_CTX_set_ec_paramgen_curve_nid(pctx.get(), NID_X9_62_prime256v1) <= 0) {
        return false;
    }
    EVP_PKEY* raw_key = nullptr;
    if (EVP_PKEY_keygen(pctx.get(), &raw_key) <= 0 || raw_key == nullptr) {
        return false;
    }
    EvpPkeyPtr key(raw_key);

    X509Ptr cert(X509_new());
    if (!cert ||
        X509_set_version(cert.get(), 2L) != 1 ||
        ASN1_INTEGER_set(X509_get_serialNumber(cert.get()), 1L) != 1 ||
        X509_gmtime_adj(X509_getm_notBefore(cert.get()), -60L) == nullptr ||
        X509_gmtime_adj(X509_getm_notAfter(cert.get()), 3600L) == nullptr ||
        X509_set_pubkey(cert.get(), key.get()) != 1) {
        return false;
    }

    X509_NAME* name = X509_get_subject_name(cert.get());
    if (name == nullptr ||
        X509_NAME_add_entry_by_txt(
            name,
            "CN",
            MBSTRING_UTF8,
            reinterpret_cast<const unsigned char*>(cn.data()),
            static_cast<int>(cn.size()),
            -1,
            0) != 1 ||
        X509_set_issuer_name(cert.get(), name) != 1) {
        return false;
    }

    X509V3_CTX v3ctx{};
    X509V3_set_ctx_nodb(&v3ctx);
    X509V3_set_ctx(&v3ctx, cert.get(), cert.get(), nullptr, nullptr, 0);
    X509ExtPtr bc(X509V3_EXT_conf_nid(nullptr, &v3ctx, NID_basic_constraints, "critical,CA:TRUE"));
    X509ExtPtr ku(X509V3_EXT_conf_nid(nullptr, &v3ctx, NID_key_usage, "critical,keyCertSign,cRLSign,digitalSignature"));
    if (!bc || !ku ||
        X509_add_ext(cert.get(), bc.get(), -1) != 1 ||
        X509_add_ext(cert.get(), ku.get(), -1) != 1 ||
        X509_sign(cert.get(), key.get(), EVP_sha256()) <= 0) {
        return false;
    }

    BioPtr bio(BIO_new(BIO_s_mem()));
    if (!bio || PEM_write_bio_X509(bio.get(), cert.get()) != 1 ||
        !bio_to_string(bio.get(), out.cert_pem)) {
        return false;
    }
    out.fingerprint_hex = cert_sha256_fingerprint_hex(out.cert_pem);
    out.key = std::move(key);
    out.cert = std::move(cert);
    return true;
}

bool sign_csr_with_ca(
    const std::string& csr_pem,
    const TestCa& ca,
    long serial_number,
    std::string& out_cert_pem) {
    BioPtr req_bio(BIO_new_mem_buf(csr_pem.data(), static_cast<int>(csr_pem.size())));
    if (!req_bio) {
        return false;
    }
    X509ReqPtr req(PEM_read_bio_X509_REQ(req_bio.get(), nullptr, nullptr, nullptr));
    if (!req) {
        return false;
    }
    EvpPkeyPtr req_pub(X509_REQ_get_pubkey(req.get()));
    if (!req_pub || X509_REQ_verify(req.get(), req_pub.get()) != 1) {
        return false;
    }

    X509Ptr leaf(X509_new());
    if (!leaf ||
        X509_set_version(leaf.get(), 2L) != 1 ||
        ASN1_INTEGER_set(X509_get_serialNumber(leaf.get()), serial_number) != 1 ||
        X509_gmtime_adj(X509_getm_notBefore(leaf.get()), -60L) == nullptr ||
        X509_gmtime_adj(X509_getm_notAfter(leaf.get()), 86400L) == nullptr ||
        X509_set_subject_name(leaf.get(), X509_REQ_get_subject_name(req.get())) != 1 ||
        X509_set_issuer_name(leaf.get(), X509_get_subject_name(ca.cert.get())) != 1 ||
        X509_set_pubkey(leaf.get(), req_pub.get()) != 1 ||
        X509_sign(leaf.get(), ca.key.get(), EVP_sha256()) <= 0) {
        return false;
    }

    BioPtr out_bio(BIO_new(BIO_s_mem()));
    if (!out_bio || PEM_write_bio_X509(out_bio.get(), leaf.get()) != 1) {
        return false;
    }
    return bio_to_string(out_bio.get(), out_cert_pem);
}

bool issue_identity_from_ca(
    const TestCa& ca,
    const std::string& name,
    const std::string& spiffe_or_cn,
    long serial,
    NodeIdentityFiles& out_id) {
    const NodeCsrBundle csr = generate_ecdsa_p256_csr(name, spiffe_or_cn);
    out_id.private_key_pem = csr.private_key_pem;
    out_id.ca_certificate_pem = ca.cert_pem;
    return sign_csr_with_ca(csr.csr_pem, ca, serial, out_id.certificate_pem);
}

class LoopbackMtlsControlServer {
public:
    LoopbackMtlsControlServer(
        const NodeIdentityFiles& server_id,
        const std::string& expected_client_ca_pem)
        : server_id_(server_id), expected_client_ca_pem_(expected_client_ca_pem) {}

    ~LoopbackMtlsControlServer() { stop(); }

    bool start() {
        ensure_winsock();
        ssl_ctx_.reset(SSL_CTX_new(TLS_server_method()));
        if (!ssl_ctx_ ||
            SSL_CTX_set_min_proto_version(ssl_ctx_.get(), TLS1_3_VERSION) != 1) {
            return false;
        }

        BioPtr cert_bio(BIO_new_mem_buf(
            server_id_.certificate_pem.data(),
            static_cast<int>(server_id_.certificate_pem.size())));
        BioPtr key_bio(BIO_new_mem_buf(
            server_id_.private_key_pem.data(),
            static_cast<int>(server_id_.private_key_pem.size())));
        BioPtr ca_bio(BIO_new_mem_buf(
            expected_client_ca_pem_.data(),
            static_cast<int>(expected_client_ca_pem_.size())));
        if (!cert_bio || !key_bio || !ca_bio) {
            return false;
        }
        X509Ptr srv_cert(PEM_read_bio_X509(cert_bio.get(), nullptr, nullptr, nullptr));
        EvpPkeyPtr srv_key(PEM_read_bio_PrivateKey(key_bio.get(), nullptr, nullptr, nullptr));
        X509Ptr ca_cert(PEM_read_bio_X509(ca_bio.get(), nullptr, nullptr, nullptr));
        if (!srv_cert || !srv_key || !ca_cert) {
            return false;
        }
        if (SSL_CTX_use_certificate(ssl_ctx_.get(), srv_cert.get()) != 1 ||
            SSL_CTX_use_PrivateKey(ssl_ctx_.get(), srv_key.get()) != 1 ||
            X509_STORE_add_cert(SSL_CTX_get_cert_store(ssl_ctx_.get()), ca_cert.get()) != 1) {
            return false;
        }
        SSL_CTX_set_verify(
            ssl_ctx_.get(),
            SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT,
            nullptr);

        listen_sock_ = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (listen_sock_ == kNativeInvalid) {
            return false;
        }
        int reuse = 1;
        ::setsockopt(listen_sock_, SOL_SOCKET, SO_REUSEADDR,
                     reinterpret_cast<const char*>(&reuse), sizeof(reuse));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;
        if (::bind(listen_sock_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(listen_sock_, 4) != 0) {
            close_socket(listen_sock_);
            listen_sock_ = kNativeInvalid;
            return false;
        }

        sockaddr_in bound{};
#ifdef _WIN32
        int blen = sizeof(bound);
#else
        socklen_t blen = sizeof(bound);
#endif
        if (::getsockname(listen_sock_, reinterpret_cast<sockaddr*>(&bound), &blen) != 0) {
            close_socket(listen_sock_);
            listen_sock_ = kNativeInvalid;
            return false;
        }
        port_ = ::ntohs(bound.sin_port);
        stop_flag_.store(false);
        worker_ = std::thread([this]() { serve(); });
        return true;
    }

    void stop() {
        stop_flag_.store(true);
        if (listen_sock_ != kNativeInvalid) {
            close_socket(listen_sock_);
            listen_sock_ = kNativeInvalid;
        }
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    uint16_t port() const noexcept { return port_; }
    std::vector<std::string> received_jsons() {
        std::lock_guard<std::mutex> lock(mu_);
        return received_jsons_;
    }

private:
    static uint32_t read_le_u32(const uint8_t* p) noexcept {
        return static_cast<uint32_t>(p[0]) |
               (static_cast<uint32_t>(p[1]) << 8u) |
               (static_cast<uint32_t>(p[2]) << 16u) |
               (static_cast<uint32_t>(p[3]) << 24u);
    }

    static bool ssl_read_exact(SSL* ssl, uint8_t* dst, std::size_t n) {
        std::size_t off = 0;
        while (off < n) {
            const int rc = SSL_read(ssl, dst + off, static_cast<int>(n - off));
            if (rc <= 0) {
                return false;
            }
            off += static_cast<std::size_t>(rc);
        }
        return true;
    }

    static bool ssl_write_frame(SSL* ssl, const std::string& json) {
        std::vector<uint8_t> frame;
        std::string err;
        if (!encode_control_json_frame(json, frame, err)) {
            return false;
        }
        std::size_t off = 0;
        while (off < frame.size()) {
            const int rc = SSL_write(ssl, frame.data() + off, static_cast<int>(frame.size() - off));
            if (rc <= 0) {
                return false;
            }
            off += static_cast<std::size_t>(rc);
        }
        return true;
    }

    void serve() {
        while (!stop_flag_.load()) {
            NativeSocket client = ::accept(listen_sock_, nullptr, nullptr);
            if (client == kNativeInvalid) {
                break;
            }
            SslPtr ssl(SSL_new(ssl_ctx_.get()));
            if (!ssl || SSL_set_fd(ssl.get(), static_cast<int>(client)) != 1 ||
                SSL_accept(ssl.get()) != 1) {
                close_socket(client);
                continue;
            }

            while (!stop_flag_.load()) {
                uint8_t hdr[4]{};
                if (!ssl_read_exact(ssl.get(), hdr, 4u)) {
                    break;
                }
                const uint32_t len = read_le_u32(hdr);
                if (len == 0u || len > kMaxControlJsonFrameBytes) {
                    break;
                }
                std::string payload(len, '\0');
                if (!ssl_read_exact(ssl.get(), reinterpret_cast<uint8_t*>(payload.data()), len)) {
                    break;
                }
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    received_jsons_.push_back(payload);
                }
                if (!ssl_write_frame(ssl.get(), R"({"type":"Ack","status":"OK"})")) {
                    break;
                }
            }
            (void)SSL_shutdown(ssl.get());
            close_socket(client);
        }
    }

    NodeIdentityFiles server_id_;
    std::string expected_client_ca_pem_;
    SslCtxPtr ssl_ctx_{};
    NativeSocket listen_sock_ = kNativeInvalid;
    uint16_t port_ = 0;
    std::atomic<bool> stop_flag_{false};
    std::thread worker_{};
    std::mutex mu_{};
    std::vector<std::string> received_jsons_{};
};

bool test_json_control_and_mtls_client() {
    // 1. JSON framing & message builders/parsers
    {
        ControlRegisterMessage reg{};
        reg.node_id = "node-1";
        reg.node_name = "host-alpha";
        reg.platform = "windows";
        reg.cpu_cores = 16u;
        reg.ram_total_bytes = 64ull * 1024ull * 1024ull * 1024ull;
        reg.timestamp_unix_ms = 123456789ull;
        const std::string reg_json = build_register_json(reg);
        std::vector<uint8_t> frame;
        std::string err;
        if (!encode_control_json_frame(reg_json, frame, err)) {
            std::cerr << "[FAIL] encode_control_json_frame failed: " << err << '\n';
            return false;
        }
        // Check 4-byte little-endian length prefix
        const uint32_t le_len = static_cast<uint32_t>(frame[0]) |
                                (static_cast<uint32_t>(frame[1]) << 8u) |
                                (static_cast<uint32_t>(frame[2]) << 16u) |
                                (static_cast<uint32_t>(frame[3]) << 24u);
        if (le_len != reg_json.size()) {
            std::cerr << "[FAIL] control JSON frame LE length prefix mismatch\n";
            return false;
        }
        std::string decoded_json;
        if (!decode_control_json_frame(frame.data(), frame.size(), decoded_json, err) ||
            decoded_json != reg_json) {
            std::cerr << "[FAIL] decode_control_json_frame mismatch: " << err << '\n';
            return false;
        }
        std::string msg_type;
        ControlRegisterMessage parsed_reg{};
        if (!parse_control_message_type(decoded_json, msg_type, err) ||
            msg_type != "Register" ||
            !parse_register_json(decoded_json, parsed_reg, err) ||
            parsed_reg.node_id != "node-1" || parsed_reg.cpu_cores != 16u) {
            std::cerr << "[FAIL] Register JSON roundtrip failed: " << err << '\n';
            return false;
        }

        ControlHeartbeatMessage hb{};
        hb.node_id = "node-1";
        hb.seq = 42u;
        hb.active_sessions = 2u;
        hb.quarantined = false;
        ControlHeartbeatMessage parsed_hb{};
        if (!parse_heartbeat_json(build_heartbeat_json(hb), parsed_hb, err) ||
            parsed_hb.seq != 42u || parsed_hb.active_sessions != 2u) {
            std::cerr << "[FAIL] Heartbeat JSON roundtrip failed: " << err << '\n';
            return false;
        }

        ControlStageFailureMessage sf{};
        sf.node_id = "node-1";
        sf.pipeline_id = "pipe-a";
        sf.pipeline_generation_id = 3u;
        sf.stage_index = 1u;
        sf.reason = "worker_crashed";
        sf.exit_code = -1;
        sf.affected_session_ids = {"s1", "s2"};
        ControlStageFailureMessage parsed_sf{};
        if (!parse_stage_failure_json(build_stage_failure_json(sf), parsed_sf, err) ||
            parsed_sf.pipeline_id != "pipe-a" ||
            parsed_sf.affected_session_ids.size() != 2u ||
            parsed_sf.exit_code != -1) {
            std::cerr << "[FAIL] StageFailure JSON roundtrip failed: " << err << '\n';
            return false;
        }

        ControlTokenEventMessage te{};
        te.node_id = "node-1";
        te.session_id = "s1";
        te.turn_id = "t1";
        te.pipeline_generation_id = 3u;
        te.token_index = 5u;
        te.token_id = -42;
        te.finish_reason = IpcFinishReason::STOP_EOS;
        ControlTokenEventMessage parsed_te{};
        if (!parse_token_event_json(build_token_event_json(te), parsed_te, err) ||
            parsed_te.token_id != -42 ||
            parsed_te.finish_reason != IpcFinishReason::STOP_EOS) {
            std::cerr << "[FAIL] TokenEvent JSON roundtrip failed: " << err << '\n';
            return false;
        }

        ControlCommandResultMessage cr{};
        cr.node_id = "node-1";
        cr.command_id = "cmd-9";
        cr.status = "SUCCEEDED";
        cr.n_past = 17u;
        ControlCommandResultMessage parsed_cr{};
        if (!parse_command_result_json(build_command_result_json(cr), parsed_cr, err) ||
            parsed_cr.command_id != "cmd-9" || parsed_cr.n_past != 17u) {
            std::cerr << "[FAIL] CommandResult JSON roundtrip failed: " << err << '\n';
            return false;
        }

        ControlLeavingMessage lv{};
        lv.node_id = "node-1";
        lv.deadline_ms = 2500u;
        lv.reason = "maintenance";
        ControlLeavingMessage parsed_lv{};
        if (!parse_leaving_json(build_leaving_json(lv), parsed_lv, err) ||
            parsed_lv.deadline_ms != 2500u || parsed_lv.reason != "maintenance") {
            std::cerr << "[FAIL] Leaving JSON roundtrip failed: " << err << '\n';
            return false;
        }
    }

    // 2. CrashTracker + GenerationFencedControlState quick verification
    {
        CrashTracker tracker(5u, std::chrono::seconds{300});
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) {
            if (tracker.record_crash(t0 + std::chrono::seconds{i})) {
                std::cerr << "[FAIL] CrashTracker quarantined before 5 crashes\n";
                return false;
            }
        }
        if (!tracker.record_crash(t0 + std::chrono::seconds{10}) || !tracker.is_quarantined()) {
            std::cerr << "[FAIL] CrashTracker did not quarantine at 5th crash\n";
            return false;
        }

        GenerationFencedControlState state;
        bool dup = false;
        if (!state.set_active_pipeline("pipe-x", 2u) ||
            state.accept_command("c1", "pipe-x", 1u, dup) ||
            state.stale_generation_drops() != 1u ||
            !state.accept_command("c1", "pipe-x", 2u, dup) || dup ||
            !state.accept_command("c1", "pipe-x", 2u, dup) || !dup) {
            std::cerr << "[FAIL] GenerationFencedControlState check failed\n";
            return false;
        }
    }

    // 3. OpenSSL TLS 1.3 mTLS loopback test (valid cert, bad CA pin, untrusted rogue cert)
    TestCa good_ca;
    TestCa rogue_ca;
    if (!generate_test_ca("gpumesh-good-ca", good_ca) ||
        !generate_test_ca("gpumesh-rogue-ca", rogue_ca)) {
        std::cerr << "[FAIL] generate_test_ca failed\n";
        return false;
    }

    NodeIdentityFiles server_id;
    NodeIdentityFiles node_id;
    NodeIdentityFiles rogue_node_id;
    if (!issue_identity_from_ca(good_ca, "coordinator", "spiffe://gpumesh/c1/coordinator", 10L, server_id) ||
        !issue_identity_from_ca(good_ca, "node-1", "spiffe://gpumesh/c1/node/node-1", 11L, node_id) ||
        !issue_identity_from_ca(rogue_ca, "rogue-1", "spiffe://gpumesh/c1/node/rogue-1", 12L, rogue_node_id)) {
        std::cerr << "[FAIL] issue_identity_from_ca failed\n";
        return false;
    }

    LoopbackMtlsControlServer server(server_id, good_ca.cert_pem);
    if (!server.start()) {
        std::cerr << "[FAIL] failed to start LoopbackMtlsControlServer\n";
        return false;
    }

    // Valid mTLS 1.3 connect + frame exchange
    {
        DaemonControlClient client;
        std::string err;
        if (!client.connect("127.0.0.1", server.port(), node_id, good_ca.fingerprint_hex, err)) {
            server.stop();
            std::cerr << "[FAIL] DaemonControlClient::connect valid failed: " << err << '\n';
            return false;
        }

        ControlRegisterMessage reg{};
        reg.node_id = "node-1";
        reg.node_name = "node-1";
        reg.platform = "windows";
        const std::string reg_json = build_register_json(reg);
        if (!client.send_json(reg_json, err)) {
            client.close();
            server.stop();
            std::cerr << "[FAIL] DaemonControlClient::send_json failed: " << err << '\n';
            return false;
        }
        std::string ack_json;
        if (!client.recv_json(ack_json, 3000, err) ||
            ack_json.find("\"Ack\"") == std::string::npos) {
            client.close();
            server.stop();
            std::cerr << "[FAIL] DaemonControlClient::recv_json failed: " << err << '\n';
            return false;
        }
        client.close();

        const auto msgs = server.received_jsons();
        if (msgs.empty() || msgs.front() != reg_json) {
            server.stop();
            std::cerr << "[FAIL] mTLS server did not receive expected JSON payload\n";
            return false;
        }
    }

    // Wrong CA pin must fail
    {
        DaemonControlClient client;
        std::string err;
        if (client.connect("127.0.0.1", server.port(), node_id, rogue_ca.fingerprint_hex, err)) {
            client.close();
            server.stop();
            std::cerr << "[FAIL] DaemonControlClient accepted wrong CA pin\n";
            return false;
        }
    }

    // Client with wrong CA trust store / untrusted cert must fail mTLS handshake
    {
        DaemonControlClient client;
        std::string err;
        if (client.connect("127.0.0.1", server.port(), rogue_node_id, rogue_ca.fingerprint_hex, err)) {
            client.close();
            server.stop();
            std::cerr << "[FAIL] DaemonControlClient accepted server cert from untrusted CA\n";
            return false;
        }
    }

    server.stop();
    std::cout << "[PASS] Test 1: JSON control framing, CrashTracker, GenerationFencedControlState & TLS 1.3 mTLS\n";
    return true;
}

bool test_daemon_supervisor_runtime_and_restart() {
    const auto unique_tag = std::to_string(current_pid()) + "_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
    const std::filesystem::path sock_fs =
        std::filesystem::temp_directory_path() / ("gm_ds_" + unique_tag + ".sock");
    std::error_code ec;
    std::filesystem::remove(sock_fs, ec);

    std::mutex ev_mutex;
    std::condition_variable ev_cv;
    std::vector<TokenEvent> tokens;
    std::vector<SessionResult> session_results;
    std::vector<StageFailure> stage_failures;
    std::vector<std::pair<uint32_t, uint32_t>> restarts;

    DaemonSupervisorCallbacks cbs{};
    cbs.on_token_event = [&](const TokenEvent& ev) {
        std::lock_guard<std::mutex> lock(ev_mutex);
        tokens.push_back(ev);
        ev_cv.notify_all();
    };
    cbs.on_session_result = [&](const SessionResult& sr) {
        std::lock_guard<std::mutex> lock(ev_mutex);
        session_results.push_back(sr);
        ev_cv.notify_all();
    };
    cbs.on_stage_failure = [&](const StageFailure& sf) {
        std::lock_guard<std::mutex> lock(ev_mutex);
        stage_failures.push_back(sf);
        ev_cv.notify_all();
    };
    cbs.on_worker_restarted = [&](uint32_t attempt, uint32_t new_pid) {
        std::lock_guard<std::mutex> lock(ev_mutex);
        restarts.emplace_back(attempt, new_pid);
        ev_cv.notify_all();
    };

    DaemonSupervisorRuntime runtime(std::move(cbs));
    DaemonSupervisorConfig cfg{};
    cfg.socket_path = sock_fs.string();
    cfg.worker_executable = std::filesystem::path(GPUMESH_MOCK_WORKER_PATH).make_preferred().string();
    cfg.auto_restart = true;
    cfg.restart_delay_override_ms = 50u;
    cfg.hello_timeout_ms = 5000;
    cfg.command_timeout_ms = 5000;
    cfg.monitor_poll_interval = std::chrono::milliseconds{20};

    std::string err;
    int sys_err = 0;
    if (!runtime.start(cfg, err, &sys_err)) {
#ifdef _WIN32
        if (sys_err == WSAEACCES) {
            std::cout << "[INFO] AF_UNIX bind skipped under AppContainer sandbox\n";
            return true;
        }
#endif
        std::cerr << "[FAIL] DaemonSupervisorRuntime::start failed: " << err << '\n';
        return false;
    }

    const uint32_t first_pid = runtime.worker_pid();
    if (first_pid == 0u || !runtime.is_worker_connected()) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] initial worker did not connect/authenticate\n";
        return false;
    }

    // LoadShard (generation 1)
    LoadShard load1{};
    load1.command_id = "cmd-load-1";
    load1.pipeline_id = "pipe-test";
    load1.pipeline_generation_id = 1u;
    load1.stage.worker_id = "w-0";
    load1.stage.stage_role = IpcStageRole::SINGLE;
    load1.stage.stage_index = 0u;
    load1.stage.layer_start = 0u;
    load1.stage.layer_end = 4u;
    LoadResult load_res1{};
    if (!runtime.load_shard(load1, load_res1, err) || !load_res1.success) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] LoadShard(1) failed: " << err << '\n';
        return false;
    }

    // Stale generation command should be rejected & counted
    {
        ReserveSession stale_res{};
        stale_res.command_id = "cmd-stale";
        stale_res.allocation.session_id = "sess-stale";
        stale_res.allocation.pipeline_id = "pipe-test";
        stale_res.allocation.pipeline_generation_id = 0u;
        SessionResult stale_out{};
        if (runtime.reserve_session(stale_res, stale_out, err) ||
            runtime.stale_generation_drops() != 1u) {
            runtime.stop(2000u);
            std::cerr << "[FAIL] stale generation command was not fenced\n";
            return false;
        }
    }

    // ReserveSession
    ReserveSession res1{};
    res1.command_id = "cmd-res-1";
    res1.allocation.session_id = "sess-100";
    res1.allocation.sequence_id = 1u;
    res1.allocation.pipeline_id = "pipe-test";
    res1.allocation.pipeline_generation_id = 1u;
    res1.allocation.n_ctx = 512u;
    res1.allocation.phase = IpcAllocatePhase::COMMIT;
    SessionResult res_out1{};
    if (!runtime.reserve_session(res1, res_out1, err) || !res_out1.success) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] ReserveSession(1) failed: " << err << '\n';
        return false;
    }

    // SubmitTurn
    SubmitTurn turn1{};
    turn1.session_id = "sess-100";
    turn1.turn_id = "turn-1";
    turn1.pipeline_id = "pipe-test";
    turn1.pipeline_generation_id = 1u;
    turn1.input_token_ids = {10, 20, 30};
    turn1.stop_config.max_tokens = 4;
    if (!runtime.submit_turn(turn1, err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] SubmitTurn(1) failed: " << err << '\n';
        return false;
    }

    {
        std::unique_lock<std::mutex> lock(ev_mutex);
        const bool got_turn1 = ev_cv.wait_for(
            lock,
            std::chrono::seconds{5},
            [&]() {
                return tokens.size() == 4u && session_results.size() >= 2u;
            });
        if (!got_turn1) {
            lock.unlock();
            runtime.stop(2000u);
            std::cerr << "[FAIL] timed out waiting for Turn 1 TokenEvents + SessionResult\n";
            return false;
        }
        for (std::size_t i = 0; i < 4u; ++i) {
            if (tokens[i].token_index != static_cast<uint32_t>(i + 1u) ||
                tokens[i].session_id != "sess-100") {
                lock.unlock();
                runtime.stop(2000u);
                std::cerr << "[FAIL] Turn 1 TokenEvent index/session mismatch\n";
                return false;
            }
        }
        if (tokens.back().finish_reason != IpcFinishReason::STOP_MAX_TOKENS) {
            lock.unlock();
            runtime.stop(2000u);
            std::cerr << "[FAIL] Turn 1 final TokenEvent finish_reason != STOP_MAX_TOKENS\n";
            return false;
        }
    }

    // Force-kill the worker subprocess and verify immediate StageFailure + auto-restart
    runtime.process_supervisor().terminate_force();

    {
        std::unique_lock<std::mutex> lock(ev_mutex);
        const bool got_failure_and_restart = ev_cv.wait_for(
            lock,
            std::chrono::seconds{5},
            [&]() {
                return !stage_failures.empty() && !restarts.empty();
            });
        if (!got_failure_and_restart) {
            lock.unlock();
            runtime.stop(2000u);
            std::cerr << "[FAIL] timed out waiting for StageFailure and worker auto-restart\n";
            return false;
        }
        const auto& sf = stage_failures.front();
        if (sf.pipeline_id != "pipe-test" ||
            sf.pipeline_generation_id != 1u ||
            sf.stage_index != 0u ||
            sf.affected_session_ids.size() != 1u ||
            sf.affected_session_ids.front() != "sess-100") {
            lock.unlock();
            runtime.stop(2000u);
            std::cerr << "[FAIL] StageFailure fields mismatch\n";
            return false;
        }
        if (restarts.front().first != 1u ||
            restarts.front().second == 0u ||
            restarts.front().second == first_pid) {
            lock.unlock();
            runtime.stop(2000u);
            std::cerr << "[FAIL] auto-restart attempt/pid mismatch\n";
            return false;
        }
    }

    if (runtime.crash_tracker().total_crashes() < 1u) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] CrashTracker did not increment after worker kill\n";
        return false;
    }

    // Fresh restarted worker: LoadShard (gen 2) + SubmitTurn (gen 2)
    {
        std::lock_guard<std::mutex> lock(ev_mutex);
        tokens.clear();
        session_results.clear();
    }

    LoadShard load2 = load1;
    load2.command_id = "cmd-load-2";
    load2.pipeline_generation_id = 2u;
    LoadResult load_res2{};
    if (!runtime.load_shard(load2, load_res2, err) || !load_res2.success) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] LoadShard(2) on restarted worker failed: " << err << '\n';
        return false;
    }

    SubmitTurn turn2{};
    turn2.session_id = "sess-200";
    turn2.turn_id = "turn-2";
    turn2.pipeline_id = "pipe-test";
    turn2.pipeline_generation_id = 2u;
    turn2.input_token_ids = {42, 43};
    turn2.stop_config.max_tokens = 3;
    if (!runtime.submit_turn(turn2, err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] SubmitTurn(2) on restarted worker failed: " << err << '\n';
        return false;
    }

    {
        std::unique_lock<std::mutex> lock(ev_mutex);
        const bool got_turn2 = ev_cv.wait_for(
            lock,
            std::chrono::seconds{5},
            [&]() {
                return tokens.size() == 3u && !session_results.empty();
            });
        if (!got_turn2) {
            lock.unlock();
            runtime.stop(2000u);
            std::cerr << "[FAIL] timed out waiting for Turn 2 on restarted worker\n";
            return false;
        }
    }

    runtime.stop(5000u);
    std::filesystem::remove(sock_fs, ec);
    std::cout << "[PASS] Test 2: DaemonSupervisorRuntime IPC, inference, kill->StageFailure & auto-restart\n";
    return true;
}

bool test_daemon_command_dispatcher_live() {
    const auto unique_tag = std::to_string(current_pid()) + "_disp_" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000);
    const std::filesystem::path sock_fs =
        std::filesystem::temp_directory_path() / ("gm_disp_" + unique_tag + ".sock");
    std::error_code ec;
    std::filesystem::remove(sock_fs, ec);

    std::mutex ev_mutex;
    std::condition_variable ev_cv;
    std::vector<TokenEvent> tokens;
    std::vector<SessionResult> session_results;

    DaemonSupervisorCallbacks cbs{};
    cbs.on_token_event = [&](const TokenEvent& ev) {
        std::lock_guard<std::mutex> lock(ev_mutex);
        tokens.push_back(ev);
        ev_cv.notify_all();
    };
    cbs.on_session_result = [&](const SessionResult& sr) {
        std::lock_guard<std::mutex> lock(ev_mutex);
        session_results.push_back(sr);
        ev_cv.notify_all();
    };

    DaemonSupervisorRuntime runtime(std::move(cbs));
    DaemonSupervisorConfig cfg{};
    cfg.socket_path = sock_fs.string();
    cfg.worker_executable = std::filesystem::path(GPUMESH_MOCK_WORKER_PATH).make_preferred().string();
    cfg.auto_restart = false;
    cfg.hello_timeout_ms = 5000;
    cfg.command_timeout_ms = 5000;
    cfg.monitor_poll_interval = std::chrono::milliseconds{20};

    std::string err;
    int sys_err = 0;
    if (!runtime.start(cfg, err, &sys_err)) {
#ifdef _WIN32
        if (sys_err == WSAEACCES) {
            std::cout << "[INFO] AF_UNIX bind skipped under AppContainer sandbox\n";
            return true;
        }
#endif
        std::cerr << "[FAIL] test_daemon_command_dispatcher_live runtime::start failed: " << err << '\n';
        return false;
    }

    std::mutex sent_mutex;
    std::vector<ControlCommandResultMessage> emitted_results;

    DaemonDispatcherConfig disp_cfg{};
    disp_cfg.node_id = "node-1";
    disp_cfg.data_advertise_host = "127.0.0.1";
    disp_cfg.default_data_port = 0u;

    DaemonCommandDispatcher dispatcher(
        runtime,
        disp_cfg,
        [&](std::string_view json, std::string& send_err) -> bool {
            ControlCommandResultMessage parsed{};
            if (!parse_command_result_json(json, parsed, send_err)) {
                return false;
            }
            std::lock_guard<std::mutex> lock(sent_mutex);
            emitted_results.push_back(std::move(parsed));
            return true;
        });

    // 1. Registered + RevocationList
    if (!dispatcher.handle_json(
            R"({"type":"Registered","nodeId":"node-1","heartbeatMs":2500,"leaseMs":20000})",
            err) ||
        !dispatcher.is_registered() ||
        dispatcher.heartbeat_ms() != 2500u ||
        dispatcher.lease_ms() != 20000u) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] Registered dispatch failed: " << err << '\n';
        return false;
    }

    if (!dispatcher.handle_json(
            R"({"type":"RevocationList","revokedSerials":["deadbeef"],"revokedNodeIds":["node-rogue"]})",
            err) ||
        dispatcher.revoked_serials().size() != 1u ||
        dispatcher.revoked_node_ids().size() != 1u) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] RevocationList dispatch failed: " << err << '\n';
        return false;
    }

    // 2. AssignPipeline with non-matching nodeId should fail
    if (dispatcher.handle_json(
            R"({"type":"AssignPipeline","commandId":"cmd-bad","pipelineId":"p1","generation":1,"modelId":"m","modelVersion":"1","securityMode":"MTLS","stages":[{"nodeId":"node-2","workerId":"w0","role":"FIRST","stageIndex":0,"startLayer":0,"endLayer":2,"backend":"cpu","gpuLayers":0},{"nodeId":"node-3","workerId":"w1","role":"LAST","stageIndex":1,"startLayer":2,"endLayer":4,"backend":"cpu","gpuLayers":0}]})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] AssignPipeline without matching stage should fail\n";
        return false;
    }

    // 3. AssignPipeline (SINGLE) -> LOAD_SHARD SUCCEEDED
    if (!dispatcher.handle_json(
            R"({"type":"AssignPipeline","commandId":"cmd-load-1","pipelineId":"pipe-live","generation":1,"modelId":"mock-llama","modelVersion":"v1","securityMode":"MTLS","stages":[{"nodeId":"node-1","workerId":"w-0","role":"SINGLE","stageIndex":0,"startLayer":0,"endLayer":4,"backend":"cpu","gpuLayers":0}]})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] AssignPipeline(SINGLE) dispatch failed: " << err << '\n';
        return false;
    }
    if (dispatcher.last_pipeline_id() != "pipe-live" || dispatcher.last_generation() != 1u) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] dispatcher pipeline/generation state mismatch\n";
        return false;
    }

    // 4. AllocateSession PREPARE + COMMIT
    if (!dispatcher.handle_json(
            R"({"type":"AllocateSession","commandId":"cmd-prep-1","sessionId":"sess-live-1","sequenceId":1,"pipelineId":"pipe-live","generation":1,"nCtx":512,"phase":"PREPARE","kvCacheDataType":"FP16"})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] AllocateSession(PREPARE) failed: " << err << '\n';
        return false;
    }
    if (!dispatcher.handle_json(
            R"({"type":"AllocateSession","commandId":"cmd-comm-1","sessionId":"sess-live-1","sequenceId":1,"pipelineId":"pipe-live","generation":1,"nCtx":512,"phase":"COMMIT","kvCacheDataType":"FP16"})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] AllocateSession(COMMIT) failed: " << err << '\n';
        return false;
    }

    // 5. SubmitTurn -> wait for TokenEvents
    if (!dispatcher.handle_json(
            R"({"type":"SubmitTurn","commandId":"cmd-turn-1","sessionId":"sess-live-1","turnId":"turn-live-1","pipelineId":"pipe-live","generation":1,"inputTokenIds":[11,22,33],"startSequencePos":0,"firstTokenIndex":1,"samplingConfig":{"temperature":1.0,"topP":1.0,"topK":0,"minP":0.0,"repeatPenalty":1.0,"repeatLastN":64,"seed":42,"greedy":true},"stopConfig":{"eosTokenIds":[],"maxTokens":3,"stopSequences":[]}})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] SubmitTurn dispatch failed: " << err << '\n';
        return false;
    }

    {
        std::unique_lock<std::mutex> lock(ev_mutex);
        const bool got_tokens = ev_cv.wait_for(
            lock,
            std::chrono::seconds{5},
            [&]() {
                return tokens.size() == 3u && session_results.size() >= 3u;
            });
        if (!got_tokens || tokens.back().finish_reason != IpcFinishReason::STOP_MAX_TOKENS) {
            lock.unlock();
            runtime.stop(2000u);
            std::cerr << "[FAIL] timed out or finish_reason mismatch waiting for dispatched TokenEvents\n";
            return false;
        }
    }

    // 6. TokenAck
    if (!dispatcher.handle_json(
            R"({"type":"TokenAck","sessionId":"sess-live-1","generation":1,"committedThroughIndex":3})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] TokenAck dispatch failed: " << err << '\n';
        return false;
    }

    // 7. Drain -> rejects subsequent SubmitTurn with NODE_DRAINING, but allows CancelSession & EvictSession
    if (!dispatcher.handle_json(
            R"({"type":"Drain","commandId":"cmd-drain-1","deadlineMs":3000,"force":false,"reason":null})",
            err) ||
        !dispatcher.draining()) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] Drain dispatch failed: " << err << '\n';
        return false;
    }

    if (!dispatcher.handle_json(
            R"({"type":"SubmitTurn","commandId":"cmd-turn-rejected","sessionId":"sess-live-1","turnId":"turn-live-2","pipelineId":"pipe-live","generation":1,"inputTokenIds":[1],"startSequencePos":3,"firstTokenIndex":4,"samplingConfig":{"temperature":1.0,"topP":1.0,"topK":0,"minP":0.0,"repeatPenalty":1.0,"repeatLastN":64,"seed":0,"greedy":false},"stopConfig":{"eosTokenIds":[],"maxTokens":2,"stopSequences":[]}})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] SubmitTurn while draining failed to emit CommandResult: " << err << '\n';
        return false;
    }

    if (!dispatcher.handle_json(
            R"({"type":"CancelSession","commandId":"cmd-cancel-1","sessionId":"sess-live-1","turnId":"turn-live-1","generation":1,"reason":"CANCELLED","detail":null})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] CancelSession while draining failed: " << err << '\n';
        return false;
    }

    if (!dispatcher.handle_json(
            R"({"type":"EvictSession","commandId":"cmd-evict-1","sessionId":"sess-live-1","generation":1,"reason":null})",
            err)) {
        runtime.stop(2000u);
        std::cerr << "[FAIL] EvictSession while draining failed: " << err << '\n';
        return false;
    }

    // Verify all emitted CommandResult messages
    {
        std::lock_guard<std::mutex> lock(sent_mutex);
        auto find_cmd = [&](const std::string& cid) -> const ControlCommandResultMessage* {
            for (const auto& r : emitted_results) {
                if (r.command_id == cid) {
                    return &r;
                }
            }
            return nullptr;
        };
        const auto* r_bad = find_cmd("cmd-bad");
        const auto* r_load = find_cmd("cmd-load-1");
        const auto* r_prep = find_cmd("cmd-prep-1");
        const auto* r_comm = find_cmd("cmd-comm-1");
        const auto* r_turn = find_cmd("cmd-turn-1");
        const auto* r_drain = find_cmd("cmd-drain-1");
        const auto* r_rej = find_cmd("cmd-turn-rejected");
        const auto* r_cancel = find_cmd("cmd-cancel-1");
        const auto* r_evict = find_cmd("cmd-evict-1");

        if (!r_bad || r_bad->status != "FAILED" || r_bad->error_code != "STAGE_NOT_FOUND" ||
            !r_load || r_load->status != "SUCCEEDED" || r_load->command_type != "LOAD_SHARD" ||
            !r_load->has_stage_index || r_load->stage_index != 0u ||
            !r_prep || r_prep->status != "SUCCEEDED" || r_prep->phase != "PREPARE" ||
            !r_comm || r_comm->status != "SUCCEEDED" || r_comm->phase != "COMMIT" ||
            !r_comm->has_sequence_id || r_comm->sequence_id != 1u ||
            !r_turn || r_turn->status != "SUCCEEDED" || r_turn->command_type != "SUBMIT_TURN" ||
            !r_drain || r_drain->status != "SUCCEEDED" || r_drain->command_type != "DRAIN" ||
            !r_rej || r_rej->status != "FAILED" || r_rej->error_code != "NODE_DRAINING" ||
            !r_cancel || r_cancel->status != "SUCCEEDED" || r_cancel->command_type != "CANCEL_SESSION" ||
            !r_evict || r_evict->status != "SUCCEEDED" || r_evict->command_type != "EVICT_SESSION") {
            runtime.stop(2000u);
            std::cerr << "[FAIL] emitted CommandResult verification failed\n";
            return false;
        }
    }

    runtime.stop(5000u);
    std::filesystem::remove(sock_fs, ec);
    std::cout << "[PASS] Test 3: DaemonCommandDispatcher live -> DaemonSupervisorRuntime -> gpumesh_mock_worker\n";
    return true;
}

} // namespace

int main() {
    if (!test_json_control_and_mtls_client()) {
        return 1;
    }
    if (!test_daemon_supervisor_runtime_and_restart()) {
        return 1;
    }
    if (!test_daemon_command_dispatcher_live()) {
        return 1;
    }
    return 0;
}
