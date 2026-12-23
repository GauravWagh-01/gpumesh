#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>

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

#include "gpumesh/daemon_enrollment.hpp"
#include "gpumesh/node_identity.hpp"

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
#endif

struct TestCaBundle {
    EvpPkeyPtr key{};
    X509Ptr cert{};
    std::string cert_pem{};
    std::string key_pem{};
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

bool generate_test_ca(std::string_view cn, TestCaBundle& out) {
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

    BioPtr cert_bio(BIO_new(BIO_s_mem()));
    BioPtr key_bio(BIO_new(BIO_s_mem()));
    if (!cert_bio || !key_bio ||
        PEM_write_bio_X509(cert_bio.get(), cert.get()) != 1 ||
        PEM_write_bio_PrivateKey(key_bio.get(), key.get(), nullptr, nullptr, 0, nullptr, nullptr) != 1) {
        return false;
    }

    if (!bio_to_string(cert_bio.get(), out.cert_pem) ||
        !bio_to_string(key_bio.get(), out.key_pem)) {
        return false;
    }
    out.fingerprint_hex = cert_sha256_fingerprint_hex(out.cert_pem);
    out.key = std::move(key);
    out.cert = std::move(cert);
    return true;
}

bool sign_csr_with_ca(
    std::string_view csr_pem,
    X509* ca_cert,
    EVP_PKEY* ca_key,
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
    EvpPkeyPtr req_pubkey(X509_REQ_get_pubkey(req.get()));
    if (!req_pubkey || X509_REQ_verify(req.get(), req_pubkey.get()) != 1) {
        return false;
    }

    X509Ptr leaf(X509_new());
    if (!leaf ||
        X509_set_version(leaf.get(), 2L) != 1 ||
        ASN1_INTEGER_set(X509_get_serialNumber(leaf.get()), serial_number) != 1 ||
        X509_gmtime_adj(X509_getm_notBefore(leaf.get()), -60L) == nullptr ||
        X509_gmtime_adj(X509_getm_notAfter(leaf.get()), 86400L) == nullptr ||
        X509_set_subject_name(leaf.get(), X509_REQ_get_subject_name(req.get())) != 1 ||
        X509_set_issuer_name(leaf.get(), X509_get_subject_name(ca_cert)) != 1 ||
        X509_set_pubkey(leaf.get(), req_pubkey.get()) != 1 ||
        X509_sign(leaf.get(), ca_key, EVP_sha256()) <= 0) {
        return false;
    }

    BioPtr out_bio(BIO_new(BIO_s_mem()));
    if (!out_bio || PEM_write_bio_X509(out_bio.get(), leaf.get()) != 1) {
        return false;
    }
    return bio_to_string(out_bio.get(), out_cert_pem);
}

std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (char ch : s) {
        switch (ch) {
        case '"':
            out.append("\\\"");
            break;
        case '\\':
            out.append("\\\\");
            break;
        case '\n':
            out.append("\\n");
            break;
        case '\r':
            out.append("\\r");
            break;
        case '\t':
            out.append("\\t");
            break;
        default:
            out.push_back(ch);
            break;
        }
    }
    return out;
}

bool extract_json_string_field(std::string_view json, std::string_view key, std::string& out) {
    const std::string needle = "\"" + std::string(key) + "\":\"";
    const std::size_t start = json.find(needle);
    if (start == std::string_view::npos) {
        return false;
    }
    std::size_t pos = start + needle.size();
    std::string result;
    while (pos < json.size()) {
        const char ch = json[pos++];
        if (ch == '"') {
            out = std::move(result);
            return true;
        }
        if (ch == '\\' && pos < json.size()) {
            const char esc = json[pos++];
            switch (esc) {
            case '"':
                result.push_back('"');
                break;
            case '\\':
                result.push_back('\\');
                break;
            case 'n':
                result.push_back('\n');
                break;
            case 'r':
                result.push_back('\r');
                break;
            case 't':
                result.push_back('\t');
                break;
            default:
                result.push_back(esc);
                break;
            }
        } else {
            result.push_back(ch);
        }
    }
    return false;
}

bool verify_key_matches_cert(std::string_view key_pem, std::string_view cert_pem, std::string_view ca_pem) {
    BioPtr kbio(BIO_new_mem_buf(key_pem.data(), static_cast<int>(key_pem.size())));
    BioPtr cbio(BIO_new_mem_buf(cert_pem.data(), static_cast<int>(cert_pem.size())));
    BioPtr cabio(BIO_new_mem_buf(ca_pem.data(), static_cast<int>(ca_pem.size())));
    if (!kbio || !cbio || !cabio) {
        return false;
    }
    EvpPkeyPtr pkey(PEM_read_bio_PrivateKey(kbio.get(), nullptr, nullptr, nullptr));
    X509Ptr cert(PEM_read_bio_X509(cbio.get(), nullptr, nullptr, nullptr));
    X509Ptr ca_cert(PEM_read_bio_X509(cabio.get(), nullptr, nullptr, nullptr));
    if (!pkey || !cert || !ca_cert) {
        return false;
    }
    if (X509_check_private_key(cert.get(), pkey.get()) != 1) {
        return false;
    }
    EvpPkeyPtr ca_pub(X509_get_pubkey(ca_cert.get()));
    if (!ca_pub || X509_verify(cert.get(), ca_pub.get()) != 1) {
        return false;
    }
    return true;
}

std::filesystem::path make_temp_dir(std::string_view suffix) {
    const auto tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    return std::filesystem::temp_directory_path() /
           ("gpumesh_enroll_test_" + std::string(suffix) + "_" + tag);
}

struct MockEnrollServerConfig {
    int status_code = 200;
    std::string error_body{};
    TestCaBundle* signing_ca = nullptr;
    TestCaBundle* returned_ca = nullptr;
    TestCaBundle* tls_server_ca = nullptr;
    std::string node_id = "node-999";
    std::string serial = "1042";
    std::string expires_at_utc = "2027-01-01T00:00:00Z";
    std::string expected_token{};
};

class LoopbackMockServer {
public:
    explicit LoopbackMockServer(const MockEnrollServerConfig& cfg) : cfg_(cfg) {}

    ~LoopbackMockServer() { stop(); }

    bool start() {
        ensure_winsock();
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
        int bound_len = sizeof(bound);
#else
        socklen_t bound_len = sizeof(bound);
#endif
        if (::getsockname(listen_sock_, reinterpret_cast<sockaddr*>(&bound), &bound_len) != 0) {
            close_socket(listen_sock_);
            listen_sock_ = kNativeInvalid;
            return false;
        }
        port_ = ::ntohs(bound.sin_port);

        if (cfg_.tls_server_ca != nullptr) {
            ssl_ctx_.reset(SSL_CTX_new(TLS_server_method()));
            if (!ssl_ctx_ ||
                SSL_CTX_set_min_proto_version(ssl_ctx_.get(), TLS1_3_VERSION) != 1 ||
                SSL_CTX_use_certificate(ssl_ctx_.get(), cfg_.tls_server_ca->cert.get()) != 1 ||
                SSL_CTX_use_PrivateKey(ssl_ctx_.get(), cfg_.tls_server_ca->key.get()) != 1) {
                close_socket(listen_sock_);
                listen_sock_ = kNativeInvalid;
                return false;
            }
        }

        worker_ = std::thread([this]() { serve_once(); });
        return true;
    }

    void stop() {
        if (listen_sock_ != kNativeInvalid) {
            close_socket(listen_sock_);
            listen_sock_ = kNativeInvalid;
        }
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    uint16_t port() const noexcept { return port_; }
    bool request_received() const noexcept { return request_received_.load(); }
    const std::string& last_request_target() const noexcept { return last_target_; }
    const std::string& last_request_body() const noexcept { return last_body_; }

private:
    void serve_once() {
        NativeSocket client = ::accept(listen_sock_, nullptr, nullptr);
        if (client == kNativeInvalid) {
            return;
        }

        SslPtr ssl;
        if (ssl_ctx_) {
            ssl.reset(SSL_new(ssl_ctx_.get()));
            if (!ssl || SSL_set_fd(ssl.get(), static_cast<int>(client)) != 1 ||
                SSL_accept(ssl.get()) != 1) {
                close_socket(client);
                return;
            }
        }

        auto recv_fn = [&](char* buf, std::size_t cap) -> int {
            if (ssl) {
                return SSL_read(ssl.get(), buf, static_cast<int>(cap));
            }
            return ::recv(client, buf, static_cast<int>(cap), 0);
        };
        auto send_fn = [&](const char* buf, std::size_t len) -> bool {
            std::size_t off = 0;
            while (off < len) {
                const int chunk = static_cast<int>(len - off);
                const int rc = ssl
                    ? SSL_write(ssl.get(), buf + off, chunk)
                    : ::send(client, buf + off, chunk, 0);
                if (rc <= 0) {
                    return false;
                }
                off += static_cast<std::size_t>(rc);
            }
            return true;
        };

        std::string raw;
        std::array<char, 4096> tmp{};
        std::size_t hdr_end = std::string::npos;
        while ((hdr_end = raw.find("\r\n\r\n")) == std::string::npos) {
            const int n = recv_fn(tmp.data(), tmp.size());
            if (n <= 0) {
                close_socket(client);
                return;
            }
            raw.append(tmp.data(), static_cast<std::size_t>(n));
        }

        const std::string headers = raw.substr(0, hdr_end);
        const std::size_t first_sp = headers.find(' ');
        const std::size_t second_sp = (first_sp == std::string::npos)
            ? std::string::npos
            : headers.find(' ', first_sp + 1);
        if (first_sp != std::string::npos && second_sp != std::string::npos) {
            last_target_ = headers.substr(first_sp + 1, second_sp - first_sp - 1);
        }

        std::size_t content_length = 0;
        const std::size_t cl_pos = headers.find("Content-Length:");
        if (cl_pos != std::string::npos) {
            const std::size_t line_end = headers.find("\r\n", cl_pos);
            const std::string val = headers.substr(
                cl_pos + 15,
                line_end == std::string::npos ? std::string::npos : line_end - (cl_pos + 15));
            content_length = static_cast<std::size_t>(std::stoul(val));
        }

        const std::size_t body_start = hdr_end + 4;
        while (raw.size() - body_start < content_length) {
            const int n = recv_fn(tmp.data(), tmp.size());
            if (n <= 0) {
                break;
            }
            raw.append(tmp.data(), static_cast<std::size_t>(n));
        }
        last_body_ = raw.substr(body_start, content_length);
        request_received_.store(true);

        std::string resp_body;
        int code = cfg_.status_code;
        if (code == 200) {
            std::string req_token;
            std::string csr_pem;
            if (!extract_json_string_field(last_body_, "token", req_token) ||
                !extract_json_string_field(last_body_, "csrPem", csr_pem)) {
                code = 400;
                resp_body = R"({"error":"missing token or csrPem"})";
            } else if (!cfg_.expected_token.empty() && req_token != cfg_.expected_token) {
                code = 401;
                resp_body = R"({"error":"invalid enrollment token"})";
            } else {
                std::string signed_cert_pem;
                if (!sign_csr_with_ca(
                        csr_pem,
                        cfg_.signing_ca->cert.get(),
                        cfg_.signing_ca->key.get(),
                        1042L,
                        signed_cert_pem)) {
                    code = 400;
                    resp_body = R"({"error":"invalid CSR"})";
                } else {
                    const std::string& ca_pem = (cfg_.returned_ca != nullptr)
                        ? cfg_.returned_ca->cert_pem
                        : cfg_.signing_ca->cert_pem;
                    std::ostringstream js;
                    js << "{\"nodeId\":\"" << json_escape(cfg_.node_id)
                       << "\",\"certificatePem\":\"" << json_escape(signed_cert_pem)
                       << "\",\"caCertificatePem\":\"" << json_escape(ca_pem)
                       << "\",\"serial\":\"" << json_escape(cfg_.serial)
                       << "\",\"expiresAtUtc\":\"" << json_escape(cfg_.expires_at_utc)
                       << "\"}";
                    resp_body = js.str();
                }
            }
        } else {
            resp_body = cfg_.error_body;
        }

        const char* reason = (code == 200) ? "OK"
            : (code == 401) ? "Unauthorized"
            : (code == 403) ? "Forbidden"
            : "Bad Request";
        std::ostringstream resp;
        resp << "HTTP/1.1 " << code << " " << reason << "\r\n"
             << "Content-Type: application/json\r\n"
             << "Content-Length: " << resp_body.size() << "\r\n"
             << "Connection: close\r\n\r\n"
             << resp_body;
        const std::string wire = resp.str();
        (void)send_fn(wire.data(), wire.size());
        if (ssl) {
            (void)SSL_shutdown(ssl.get());
        }
        close_socket(client);
    }

    MockEnrollServerConfig cfg_;
    NativeSocket listen_sock_ = kNativeInvalid;
    uint16_t port_ = 0;
    SslCtxPtr ssl_ctx_{};
    std::thread worker_{};
    std::atomic<bool> request_received_{false};
    std::string last_target_{};
    std::string last_body_{};
};

bool test_join_file_parsing() {
    JoinFileConfig cfg;
    std::string err;

    // 1. Standard coordinator payload with token + clusterId
    const std::string standard_json = R"({
        "coordinatorAddress": "https://coord.gpumesh.local:9444",
        "token": "tok-primary-123",
        "caFingerprintSha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "clusterId": "cluster-west-1"
    })";
    if (!parse_join_file_json(standard_json, cfg, err)) {
        std::cerr << "[FAIL] parse_join_file_json standard failed: " << err << '\n';
        return false;
    }
    if (cfg.coordinator_address != "https://coord.gpumesh.local:9444" ||
        cfg.token != "tok-primary-123" ||
        cfg.ca_fingerprint_sha256 != "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef" ||
        cfg.cluster_id != "cluster-west-1") {
        std::cerr << "[FAIL] parse_join_file_json standard field mismatch\n";
        return false;
    }

    // 2. joinToken alias
    const std::string join_token_json = R"({
        "coordinatorAddress": "127.0.0.1:9444",
        "joinToken": "tok-alias-join",
        "caFingerprintSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    })";
    if (!parse_join_file_json(join_token_json, cfg, err) || cfg.token != "tok-alias-join") {
        std::cerr << "[FAIL] parse_join_file_json joinToken alias failed: " << err << '\n';
        return false;
    }

    // 3. secret alias
    const std::string secret_json = R"({
        "coordinatorAddress": "127.0.0.1:9444",
        "secret": "tok-alias-secret",
        "caFingerprintSha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    })";
    if (!parse_join_file_json(secret_json, cfg, err) || cfg.token != "tok-alias-secret") {
        std::cerr << "[FAIL] parse_join_file_json secret alias failed: " << err << '\n';
        return false;
    }

    // 4. Missing fields rejection
    const std::string missing_coord = R"({
        "token": "tok",
        "caFingerprintSha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
    })";
    if (parse_join_file_json(missing_coord, cfg, err)) {
        std::cerr << "[FAIL] parse_join_file_json should reject missing coordinatorAddress\n";
        return false;
    }

    const std::string missing_token = R"({
        "coordinatorAddress": "127.0.0.1:9444",
        "caFingerprintSha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
    })";
    if (parse_join_file_json(missing_token, cfg, err)) {
        std::cerr << "[FAIL] parse_join_file_json should reject missing token\n";
        return false;
    }

    const std::string missing_pin = R"({
        "coordinatorAddress": "127.0.0.1:9444",
        "token": "tok"
    })";
    if (parse_join_file_json(missing_pin, cfg, err)) {
        std::cerr << "[FAIL] parse_join_file_json should reject missing caFingerprintSha256\n";
        return false;
    }

    // 5. load_join_file from disk
    const std::filesystem::path tmp_dir = make_temp_dir("joinfile");
    std::error_code ec;
    std::filesystem::create_directories(tmp_dir, ec);
    const std::filesystem::path join_path = tmp_dir / "join.json";
    {
        std::ofstream f(join_path, std::ios::binary);
        f << join_token_json;
    }
    JoinFileConfig file_cfg;
    const bool loaded_ok = load_join_file(join_path, file_cfg, err);
    std::filesystem::remove_all(tmp_dir, ec);
    if (!loaded_ok || file_cfg.token != "tok-alias-join") {
        std::cerr << "[FAIL] load_join_file failed: " << err << '\n';
        return false;
    }

    std::cout << "[PASS] join-file JSON parsing & disk load tests\n";
    return true;
}

bool test_enroll_success_http() {
    TestCaBundle ca;
    if (!generate_test_ca("gpumesh-test-ca", ca)) {
        std::cerr << "[FAIL] failed to generate test CA\n";
        return false;
    }

    MockEnrollServerConfig srv_cfg{};
    srv_cfg.status_code = 200;
    srv_cfg.signing_ca = &ca;
    srv_cfg.returned_ca = &ca;
    srv_cfg.expected_token = "secret-enroll-token-1";

    LoopbackMockServer server(srv_cfg);
    if (!server.start()) {
        std::cerr << "[FAIL] failed to start loopback mock server\n";
        return false;
    }

    const std::filesystem::path id_dir = make_temp_dir("http_ok");
    std::error_code ec;
    std::filesystem::remove_all(id_dir, ec);

    EnrollOptions opts{};
    opts.coordinator_address = "http://127.0.0.1:" + std::to_string(server.port());
    opts.token = "secret-enroll-token-1";
    opts.ca_fingerprint_sha256 = ca.fingerprint_hex;
    opts.node_name = "worker-node-01";
    opts.platform = "windows";
    opts.identity_dir = id_dir;
    opts.spiffe_or_cn = "spiffe://gpumesh/cluster-local/node/worker-node-01";

    EnrollOutcome outcome{};
    std::string err;
    const bool ok = enroll_with_coordinator(opts, outcome, err);
    server.stop();

    if (!ok) {
        std::cerr << "[FAIL] enroll_with_coordinator failed: " << err << '\n';
        std::filesystem::remove_all(id_dir, ec);
        return false;
    }
    if (server.last_request_target() != "/api/v1/nodes/enroll") {
        std::cerr << "[FAIL] unexpected request target: " << server.last_request_target() << '\n';
        std::filesystem::remove_all(id_dir, ec);
        return false;
    }
    if (outcome.node_id != "node-999" || outcome.serial != "1042" ||
        outcome.expires_at_utc != "2027-01-01T00:00:00Z" ||
        outcome.ca_fingerprint_sha256 != ca.fingerprint_hex) {
        std::cerr << "[FAIL] EnrollOutcome field mismatch\n";
        std::filesystem::remove_all(id_dir, ec);
        return false;
    }

    NodeIdentityFiles loaded{};
    if (!load_identity_files(id_dir, loaded, err)) {
        std::cerr << "[FAIL] load_identity_files failed: " << err << '\n';
        std::filesystem::remove_all(id_dir, ec);
        return false;
    }
    std::filesystem::remove_all(id_dir, ec);

    if (!verify_ca_pin(loaded.ca_certificate_pem, ca.fingerprint_hex)) {
        std::cerr << "[FAIL] saved CA cert failed verify_ca_pin\n";
        return false;
    }
    if (!verify_key_matches_cert(loaded.private_key_pem, loaded.certificate_pem, loaded.ca_certificate_pem)) {
        std::cerr << "[FAIL] saved node.key.pem / node.crt.pem / ca.crt.pem cryptographic verification failed\n";
        return false;
    }

    std::cout << "[PASS] loopback HTTP enrollment + real X.509 CSR signing + identity files verified\n";
    return true;
}

bool test_enroll_ca_pin_mismatch_writes_no_files() {
    TestCaBundle signing_ca;
    TestCaBundle rogue_ca;
    if (!generate_test_ca("gpumesh-real-ca", signing_ca) ||
        !generate_test_ca("gpumesh-rogue-ca", rogue_ca)) {
        std::cerr << "[FAIL] failed to generate test CAs\n";
        return false;
    }

    MockEnrollServerConfig srv_cfg{};
    srv_cfg.status_code = 200;
    srv_cfg.signing_ca = &rogue_ca;
    srv_cfg.returned_ca = &rogue_ca;

    LoopbackMockServer server(srv_cfg);
    if (!server.start()) {
        std::cerr << "[FAIL] failed to start loopback mock server (pin mismatch)\n";
        return false;
    }

    const std::filesystem::path id_dir = make_temp_dir("pin_mismatch");
    std::error_code ec;
    std::filesystem::remove_all(id_dir, ec);

    EnrollOptions opts{};
    opts.coordinator_address = "127.0.0.1:" + std::to_string(server.port());
    opts.token = "tok-pin-test";
    opts.ca_fingerprint_sha256 = signing_ca.fingerprint_hex; // Expected real CA, server returns rogue CA
    opts.node_name = "worker-node-02";
    opts.platform = "linux";
    opts.identity_dir = id_dir;

    EnrollOutcome outcome{};
    std::string err;
    const bool ok = enroll_with_coordinator(opts, outcome, err);
    server.stop();

    const bool files_exist =
        std::filesystem::exists(id_dir / "node.key.pem", ec) ||
        std::filesystem::exists(id_dir / "node.crt.pem", ec) ||
        std::filesystem::exists(id_dir / "ca.crt.pem", ec);
    std::filesystem::remove_all(id_dir, ec);

    if (ok) {
        std::cerr << "[FAIL] enroll_with_coordinator should have rejected CA pin mismatch\n";
        return false;
    }
    if (files_exist) {
        std::cerr << "[FAIL] CA pin mismatch must not write any identity files\n";
        return false;
    }

    std::cout << "[PASS] CA pin mismatch rejection (no files written)\n";
    return true;
}

bool test_enroll_http_error_propagation() {
    for (int code : {401, 403}) {
        MockEnrollServerConfig srv_cfg{};
        srv_cfg.status_code = code;
        srv_cfg.error_body = (code == 401)
            ? R"({"error":"INVALID_TOKEN"})"
            : R"({"error":"PERMISSION_DENIED"})";

        LoopbackMockServer server(srv_cfg);
        if (!server.start()) {
            std::cerr << "[FAIL] failed to start loopback mock server (HTTP error)\n";
            return false;
        }

        const std::filesystem::path id_dir = make_temp_dir("http_err_" + std::to_string(code));
        std::error_code ec;
        std::filesystem::remove_all(id_dir, ec);

        EnrollOptions opts{};
        opts.coordinator_address = "127.0.0.1:" + std::to_string(server.port());
        opts.token = "bad-token";
        opts.ca_fingerprint_sha256 = std::string(64u, 'a');
        opts.node_name = "worker-node-03";
        opts.platform = "windows";
        opts.identity_dir = id_dir;

        EnrollOutcome outcome{};
        std::string err;
        const bool ok = enroll_with_coordinator(opts, outcome, err);
        server.stop();

        const bool files_exist =
            std::filesystem::exists(id_dir / "node.key.pem", ec) ||
            std::filesystem::exists(id_dir / "node.crt.pem", ec) ||
            std::filesystem::exists(id_dir / "ca.crt.pem", ec);
        std::filesystem::remove_all(id_dir, ec);

        if (ok) {
            std::cerr << "[FAIL] enroll_with_coordinator should fail on HTTP " << code << '\n';
            return false;
        }
        if (err.find(std::to_string(code)) == std::string::npos) {
            std::cerr << "[FAIL] error message should include HTTP " << code << ", got: " << err << '\n';
            return false;
        }
        if (files_exist) {
            std::cerr << "[FAIL] HTTP " << code << " must not write any identity files\n";
            return false;
        }
    }

    std::cout << "[PASS] HTTP 401/403 error propagation without writing files\n";
    return true;
}

bool test_enroll_tls13_pin_verification() {
    TestCaBundle ca;
    TestCaBundle wrong_ca;
    if (!generate_test_ca("gpumesh-tls-ca", ca) ||
        !generate_test_ca("gpumesh-tls-wrong", wrong_ca)) {
        std::cerr << "[FAIL] failed to generate TLS test CAs\n";
        return false;
    }

    // 1. TLS 1.3 with wrong pin rejects BEFORE sending HTTP body/token
    {
        MockEnrollServerConfig srv_cfg{};
        srv_cfg.status_code = 200;
        srv_cfg.signing_ca = &ca;
        srv_cfg.returned_ca = &ca;
        srv_cfg.tls_server_ca = &ca;

        LoopbackMockServer server(srv_cfg);
        if (!server.start()) {
            std::cerr << "[FAIL] failed to start TLS mock server (bad pin)\n";
            return false;
        }

        const std::filesystem::path id_dir = make_temp_dir("tls_bad_pin");
        std::error_code ec;
        std::filesystem::remove_all(id_dir, ec);

        EnrollOptions opts{};
        opts.coordinator_address = "https://127.0.0.1:" + std::to_string(server.port());
        opts.token = "must-not-be-sent";
        opts.ca_fingerprint_sha256 = wrong_ca.fingerprint_hex;
        opts.node_name = "worker-tls-bad";
        opts.platform = "windows";
        opts.identity_dir = id_dir;

        EnrollOutcome outcome{};
        std::string err;
        const bool ok = enroll_with_coordinator(opts, outcome, err);
        server.stop();
        std::filesystem::remove_all(id_dir, ec);

        if (ok) {
            std::cerr << "[FAIL] TLS enrollment should fail when server cert mismatches CA pin\n";
            return false;
        }
        if (server.request_received()) {
            std::cerr << "[FAIL] token was sent over TLS despite CA pin mismatch\n";
            return false;
        }
    }

    // 2. TLS 1.3 with matching pin succeeds and writes verified identity files
    {
        MockEnrollServerConfig srv_cfg{};
        srv_cfg.status_code = 200;
        srv_cfg.signing_ca = &ca;
        srv_cfg.returned_ca = &ca;
        srv_cfg.tls_server_ca = &ca;
        srv_cfg.expected_token = "tls-secret-token";

        LoopbackMockServer server(srv_cfg);
        if (!server.start()) {
            std::cerr << "[FAIL] failed to start TLS mock server (good pin)\n";
            return false;
        }

        const std::filesystem::path id_dir = make_temp_dir("tls_ok");
        std::error_code ec;
        std::filesystem::remove_all(id_dir, ec);

        EnrollOptions opts{};
        opts.coordinator_address = "https://127.0.0.1:" + std::to_string(server.port());
        opts.token = "tls-secret-token";
        opts.ca_fingerprint_sha256 = ca.fingerprint_hex;
        opts.node_name = "worker-tls-ok";
        opts.platform = "windows";
        opts.identity_dir = id_dir;

        EnrollOutcome outcome{};
        std::string err;
        const bool ok = enroll_with_coordinator(opts, outcome, err);
        server.stop();

        if (!ok) {
            std::cerr << "[FAIL] TLS 1.3 enroll_with_coordinator failed: " << err << '\n';
            std::filesystem::remove_all(id_dir, ec);
            return false;
        }

        NodeIdentityFiles loaded{};
        const bool loaded_ok = load_identity_files(id_dir, loaded, err);
        std::filesystem::remove_all(id_dir, ec);
        if (!loaded_ok || !verify_ca_pin(loaded.ca_certificate_pem, ca.fingerprint_hex) ||
            !verify_key_matches_cert(loaded.private_key_pem, loaded.certificate_pem, loaded.ca_certificate_pem)) {
            std::cerr << "[FAIL] TLS 1.3 saved identity verification failed\n";
            return false;
        }
    }

    std::cout << "[PASS] TLS 1.3 pre-token CA pinning & enrollment round-trip\n";
    return true;
}

} // namespace

int main() {
    if (!test_join_file_parsing()) {
        return 1;
    }
    if (!test_enroll_success_http()) {
        return 1;
    }
    if (!test_enroll_ca_pin_mismatch_writes_no_files()) {
        return 1;
    }
    if (!test_enroll_http_error_propagation()) {
        return 1;
    }
    if (!test_enroll_tls13_pin_verification()) {
        return 1;
    }
    return 0;
}
