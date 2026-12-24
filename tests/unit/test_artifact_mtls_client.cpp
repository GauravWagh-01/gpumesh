#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <openssl/asn1.h>
#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

#include "gpumesh/artifact_cache.hpp"
#include "gpumesh/artifact_mtls_client.hpp"
#include "gpumesh/mtls_transport.hpp"
#include "gpumesh/sha256.hpp"
#include "gpumesh/tcp_transport.hpp"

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
    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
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

void write_pem_files(
    const std::filesystem::path& key_path,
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
            throw std::runtime_error("failed to write certificate PEM");
        }
    }
}

struct CertBundle {
    EvpPkeyPtr key;
    X509Ptr cert;
    std::string key_path;
    std::string cert_path;
};

CertBundle create_ca(
    const std::filesystem::path& dir,
    const std::string& prefix,
    const std::string& cn,
    long serial) {
    CertBundle ca;
    ca.key = generate_ec_key();
    ca.cert.reset(X509_new());
    if (!ca.cert) {
        throw std::runtime_error("X509_new failed");
    }

    X509_set_version(ca.cert.get(), 2);
    ASN1_INTEGER_set(X509_get_serialNumber(ca.cert.get()), serial);
    X509_gmtime_adj(X509_get_notBefore(ca.cert.get()), -60);
    X509_gmtime_adj(X509_get_notAfter(ca.cert.get()), 3600);
    X509_set_pubkey(ca.cert.get(), ca.key.get());

    X509_NAME* name = X509_get_subject_name(ca.cert.get());
    set_cn(name, cn);
    X509_set_issuer_name(ca.cert.get(), name);

    add_x509_ext(ca.cert.get(), ca.cert.get(), NID_basic_constraints, "critical,CA:TRUE");
    add_x509_ext(ca.cert.get(), ca.cert.get(), NID_key_usage, "critical,keyCertSign,cRLSign");

    if (X509_sign(ca.cert.get(), ca.key.get(), EVP_sha256()) <= 0) {
        throw std::runtime_error("failed to sign CA certificate");
    }

    const std::filesystem::path key_p = dir / (prefix + ".key.pem");
    const std::filesystem::path cert_p = dir / (prefix + ".crt.pem");
    write_pem_files(key_p, cert_p, ca.key.get(), ca.cert.get());
    ca.key_path = key_p.string();
    ca.cert_path = cert_p.string();
    return ca;
}

CertBundle create_leaf_cert(
    const std::filesystem::path& dir,
    const std::string& prefix,
    const std::string& cn,
    const std::string& san_value,
    const char* ext_key_usage,
    long serial,
    const CertBundle& ca) {
    CertBundle leaf;
    leaf.key = generate_ec_key();
    leaf.cert.reset(X509_new());
    if (!leaf.cert) {
        throw std::runtime_error("X509_new failed");
    }

    X509_set_version(leaf.cert.get(), 2);
    ASN1_INTEGER_set(X509_get_serialNumber(leaf.cert.get()), serial);
    X509_gmtime_adj(X509_get_notBefore(leaf.cert.get()), -60);
    X509_gmtime_adj(X509_get_notAfter(leaf.cert.get()), 3600);
    X509_set_pubkey(leaf.cert.get(), leaf.key.get());

    X509_NAME* subj = X509_get_subject_name(leaf.cert.get());
    set_cn(subj, cn);
    X509_set_issuer_name(leaf.cert.get(), X509_get_subject_name(ca.cert.get()));

    add_x509_ext(leaf.cert.get(), ca.cert.get(), NID_basic_constraints, "CA:FALSE");
    add_x509_ext(leaf.cert.get(), ca.cert.get(), NID_key_usage, "critical,digitalSignature,keyEncipherment");
    add_x509_ext(leaf.cert.get(), ca.cert.get(), NID_ext_key_usage, ext_key_usage);
    add_x509_ext(leaf.cert.get(), ca.cert.get(), NID_subject_alt_name, san_value.c_str());

    if (X509_sign(leaf.cert.get(), ca.key.get(), EVP_sha256()) <= 0) {
        throw std::runtime_error("failed to sign leaf certificate");
    }

    const std::filesystem::path key_p = dir / (prefix + ".key.pem");
    const std::filesystem::path cert_p = dir / (prefix + ".crt.pem");
    write_pem_files(key_p, cert_p, leaf.key.get(), leaf.cert.get());
    leaf.key_path = key_p.string();
    leaf.cert_path = cert_p.string();
    return leaf;
}

class LoopbackMtlsRangeServer {
public:
    LoopbackMtlsRangeServer(
        gpumesh::net::MtlsContext server_ctx,
        std::vector<uint8_t> payload,
        std::size_t expected_connections)
        : server_ctx_(std::move(server_ctx)),
          payload_(std::move(payload)),
          expected_connections_(expected_connections) {
        if (!tcp_server_.bind_and_listen("127.0.0.1", 0u, 16)) {
            throw std::runtime_error("failed to bind loopback mTLS HTTP server");
        }
        port_ = tcp_server_.local_port();
        worker_ = std::thread([this]() { run(); });
    }

    ~LoopbackMtlsRangeServer() {
        stop_ = true;
        tcp_server_.close();
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    LoopbackMtlsRangeServer(const LoopbackMtlsRangeServer&) = delete;
    LoopbackMtlsRangeServer& operator=(const LoopbackMtlsRangeServer&) = delete;

    [[nodiscard]] uint16_t port() const noexcept { return port_; }

private:
    void run() {
        for (std::size_t i = 0; i < expected_connections_ && !stop_; ++i) {
            gpumesh::net::TcpSocket accepted = tcp_server_.accept_one(5000u);
            if (!accepted.valid()) {
                continue;
            }
            (void)accepted.set_timeouts(5000u, 5000u);
            gpumesh::net::MtlsSocket tls_sock(std::move(accepted), server_ctx_);
            std::string err;
            if (!tls_sock.handshake(err)) {
                continue;
            }

            std::string req;
            uint8_t byte = 0;
            bool got_headers = false;
            while (req.size() < 16384u) {
                if (!tls_sock.recv_all(&byte, 1u, err)) {
                    break;
                }
                req.push_back(static_cast<char>(byte));
                const std::size_t n = req.size();
                if (n >= 4u &&
                    req[n - 4u] == '\r' &&
                    req[n - 3u] == '\n' &&
                    req[n - 2u] == '\r' &&
                    req[n - 1u] == '\n') {
                    got_headers = true;
                    break;
                }
            }
            if (!got_headers) {
                continue;
            }

            uint64_t start = 0;
            uint64_t end = payload_.empty() ? 0u : static_cast<uint64_t>(payload_.size() - 1u);
            bool is_range = false;

            const std::size_t range_pos = req.find("Range: bytes=");
            if (range_pos != std::string::npos) {
                const std::size_t val_start = range_pos + 13u;
                const std::size_t dash_pos = req.find('-', val_start);
                const std::size_t line_end = req.find("\r\n", val_start);
                if (dash_pos != std::string::npos && line_end != std::string::npos && dash_pos < line_end) {
                    start = std::stoull(req.substr(val_start, dash_pos - val_start));
                    end = std::stoull(req.substr(dash_pos + 1u, line_end - (dash_pos + 1u)));
                    is_range = true;
                }
            }

            if (payload_.empty() || start > end || end >= payload_.size()) {
                const std::string resp =
                    "HTTP/1.1 416 Range Not Satisfiable\r\n"
                    "Content-Length: 0\r\n"
                    "Connection: close\r\n\r\n";
                (void)tls_sock.send_all(
                    reinterpret_cast<const uint8_t*>(resp.data()),
                    resp.size(),
                    err);
                tls_sock.close();
                continue;
            }

            const std::size_t slice_len = static_cast<std::size_t>(end - start + 1u);
            std::ostringstream hdr;
            if (is_range) {
                hdr << "HTTP/1.1 206 Partial Content\r\n"
                    << "Content-Range: bytes " << start << "-" << end << "/" << payload_.size() << "\r\n";
            } else {
                hdr << "HTTP/1.1 200 OK\r\n";
            }
            hdr << "Content-Length: " << slice_len << "\r\n"
                << "Connection: close\r\n\r\n";

            const std::string hdr_str = hdr.str();
            if (tls_sock.send_all(
                    reinterpret_cast<const uint8_t*>(hdr_str.data()),
                    hdr_str.size(),
                    err)) {
                (void)tls_sock.send_all(payload_.data() + start, slice_len, err);
            }
            tls_sock.close();
        }
    }

    gpumesh::net::MtlsContext server_ctx_;
    std::vector<uint8_t> payload_;
    std::size_t expected_connections_ = 0;
    gpumesh::net::TcpServer tcp_server_{};
    uint16_t port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread worker_{};
};

} // namespace

int main() {
    const auto unique_tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / ("gpumesh_test_artifact_mtls_" + unique_tag);
    TempDirGuard guard(temp_dir);

    const std::filesystem::path certs_dir = temp_dir / "certs";
    const std::filesystem::path cache_dir = temp_dir / "cache";
    std::filesystem::create_directories(certs_dir);
    std::filesystem::create_directories(cache_dir);

    const CertBundle cluster_ca = create_ca(certs_dir, "cluster_ca", "GPUmesh Cluster CA", 1);
    const CertBundle server_cert = create_leaf_cert(
        certs_dir,
        "server",
        "coordinator.gpumesh.local",
        "DNS:localhost,IP:127.0.0.1,URI:spiffe://gpumesh.local/coordinator/1",
        "serverAuth",
        2,
        cluster_ca);
    const CertBundle client_cert = create_leaf_cert(
        certs_dir,
        "client",
        "worker-1.gpumesh.local",
        "URI:spiffe://gpumesh.local/node/worker-1",
        "clientAuth",
        3,
        cluster_ca);

    const CertBundle rogue_ca = create_ca(certs_dir, "rogue_ca", "Rogue Untrusted CA", 10);
    const CertBundle rogue_server_cert = create_leaf_cert(
        certs_dir,
        "rogue_server",
        "coordinator.gpumesh.local",
        "DNS:localhost,IP:127.0.0.1,URI:spiffe://gpumesh.local/coordinator/1",
        "serverAuth",
        11,
        rogue_ca);

    std::vector<uint8_t> synthetic_payload(64u);
    for (std::size_t i = 0; i < synthetic_payload.size(); ++i) {
        synthetic_payload[i] = static_cast<uint8_t>((i * 7u + 13u) & 0xFFu);
    }

    const std::vector<uint8_t> expected_slice(
        synthetic_payload.begin() + 4,
        synthetic_payload.begin() + 20);
    const std::string expected_slice_sha256 =
        gpumesh::sha256_hex(expected_slice.data(), expected_slice.size());

    // Build trusted mTLS server context (expects 3 connections: raw range fetch, valid install, tamper test).
    gpumesh::net::MtlsConfig server_mtls_cfg;
    server_mtls_cfg.ca_cert_pem_path = cluster_ca.cert_path;
    server_mtls_cfg.node_cert_pem_path = server_cert.cert_path;
    server_mtls_cfg.node_key_pem_path = server_cert.key_path;
    server_mtls_cfg.require_tls13 = true;

    gpumesh::net::MtlsContext trusted_server_ctx;
    std::string err;
    CHECK(gpumesh::net::MtlsContext::create(
        gpumesh::net::MtlsRole::SERVER,
        server_mtls_cfg,
        trusted_server_ctx,
        err));

    LoopbackMtlsRangeServer trusted_server(std::move(trusted_server_ctx), synthetic_payload, 3u);

    gpumesh::ArtifactMtlsConfig client_cfg;
    client_cfg.host = "127.0.0.1";
    client_cfg.port = trusted_server.port();
    client_cfg.ca_cert_pem_path = cluster_ca.cert_path;
    client_cfg.node_cert_pem_path = client_cert.cert_path;
    client_cfg.node_key_pem_path = client_cert.key_path;
    client_cfg.expected_server_spiffe_id = "spiffe://gpumesh.local/coordinator/1";
    client_cfg.timeout_ms = 5000u;

    gpumesh::ArtifactMtlsClient client(client_cfg);
    gpumesh::ArtifactCacheManager cache(cache_dir.string());

    // (a) Valid mTLS HTTPS Range: bytes=4-19 fetch + ArtifactCacheManager::install_global_tensor SHA-256 verification.
    {
        gpumesh::ArtifactRangeResponse resp;
        const bool ok = client.fetch_bytes(
            "/api/v1/artifacts/test-model.gguf",
            std::make_pair(uint64_t{4}, uint64_t{19}),
            resp,
            err);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(resp.status_code == 206u);
        CHECK(resp.content_range == "bytes 4-19/64");
        CHECK(resp.body == expected_slice);

        const bool installed = client.fetch_and_install_global_tensor(
            cache,
            "test-model",
            "tok_embd.weight",
            "/api/v1/artifacts/test-model.gguf",
            4u,
            16u,
            expected_slice_sha256,
            err);
        CHECK(installed);
        CHECK(err.empty());
        CHECK(cache.has_global_tensor("test-model", "tok_embd.weight"));
    }

    // (c) Rejection when fetched bytes fail SHA-256 verification (tamper test).
    {
        std::string tampered_sha256 = expected_slice_sha256;
        tampered_sha256.back() = (tampered_sha256.back() == '0') ? '1' : '0';

        const bool installed = client.fetch_and_install_global_tensor(
            cache,
            "test-model",
            "tampered.weight",
            "/api/v1/artifacts/test-model.gguf",
            4u,
            16u,
            tampered_sha256,
            err);
        CHECK(!installed);
        CHECK(!err.empty());
        CHECK(!cache.has_global_tensor("test-model", "tampered.weight"));
    }

    // (b) Rejection when server cert is signed by untrusted/rogue CA.
    {
        gpumesh::net::MtlsConfig rogue_server_cfg;
        rogue_server_cfg.ca_cert_pem_path = cluster_ca.cert_path;
        rogue_server_cfg.node_cert_pem_path = rogue_server_cert.cert_path;
        rogue_server_cfg.node_key_pem_path = rogue_server_cert.key_path;
        rogue_server_cfg.require_tls13 = true;

        gpumesh::net::MtlsContext rogue_server_ctx;
        CHECK(gpumesh::net::MtlsContext::create(
            gpumesh::net::MtlsRole::SERVER,
            rogue_server_cfg,
            rogue_server_ctx,
            err));

        LoopbackMtlsRangeServer rogue_server(std::move(rogue_server_ctx), synthetic_payload, 1u);

        gpumesh::ArtifactMtlsConfig rogue_client_cfg = client_cfg;
        rogue_client_cfg.port = rogue_server.port();
        gpumesh::ArtifactMtlsClient rogue_client(rogue_client_cfg);

        gpumesh::ArtifactRangeResponse resp;
        const bool ok = rogue_client.fetch_bytes(
            "/api/v1/artifacts/test-model.gguf",
            std::make_pair(uint64_t{4}, uint64_t{19}),
            resp,
            err);
        CHECK(!ok);
        CHECK(!err.empty());
    }

    if (g_failures != 0) {
        std::cerr << "[test_artifact_mtls_client] FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }

    std::cout << "[test_artifact_mtls_client] ALL PASSED\n";
    return 0;
}
