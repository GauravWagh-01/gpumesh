#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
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

#include "gpumesh/mtls_transport.hpp"
#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/wire_protocol_v2.hpp"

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
                            const CertBundle& ca,
                            long not_before_offset = -60,
                            long not_after_offset = 86400) {
    CertBundle out;
    out.key = generate_ec_key();
    out.cert.reset(X509_new());
    X509_set_version(out.cert.get(), 2);
    ASN1_INTEGER_set(X509_get_serialNumber(out.cert.get()), serial);
    X509_gmtime_adj(X509_getm_notBefore(out.cert.get()), not_before_offset);
    X509_gmtime_adj(X509_getm_notAfter(out.cert.get()), not_after_offset);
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

std::array<uint8_t, 16> make_id(uint8_t seed) {
    std::array<uint8_t, 16> id{};
    for (std::size_t i = 0; i < id.size(); ++i) {
        id[i] = static_cast<uint8_t>(seed + i);
    }
    return id;
}

struct TestPki {
    CertBundle cluster_ca;
    CertBundle rogue_ca;
    CertBundle node_a;
    CertBundle node_b;
    CertBundle rogue_node;
};

void test_valid_handshake_frames_and_ping(const TestPki& pki) {
    gpumesh::net::MtlsConfig server_cfg{};
    server_cfg.ca_cert_pem_path = pki.cluster_ca.cert_path;
    server_cfg.node_cert_pem_path = pki.node_a.cert_path;
    server_cfg.node_key_pem_path = pki.node_a.key_path;
    server_cfg.expected_peer_spiffe_id = "spiffe://gpumesh/nodes/node-b";

    gpumesh::net::MtlsConfig client_cfg{};
    client_cfg.ca_cert_pem_path = pki.cluster_ca.cert_path;
    client_cfg.node_cert_pem_path = pki.node_b.cert_path;
    client_cfg.node_key_pem_path = pki.node_b.key_path;
    client_cfg.expected_peer_spiffe_id = "spiffe://gpumesh/nodes/node-a";

    gpumesh::net::MtlsContext server_ctx;
    gpumesh::net::MtlsContext client_ctx;
    std::string err;
    CHECK(gpumesh::net::MtlsContext::create(gpumesh::net::MtlsRole::SERVER, server_cfg, server_ctx, err));
    CHECK(gpumesh::net::MtlsContext::create(gpumesh::net::MtlsRole::CLIENT, client_cfg, client_ctx, err));

    gpumesh::net::TcpServer server;
    CHECK(server.bind_and_listen("127.0.0.1", 0));
    const uint16_t port = server.local_port();
    CHECK(port > 0u);

    bool server_ok = false;
    std::string server_err;
    std::string server_peer_spiffe;
    std::string server_peer_serial;

    std::thread server_thread([&]() {
        gpumesh::net::TcpSocket accepted = server.accept_one(5000);
        if (!accepted.valid()) {
            server_err = "accept_one failed";
            return;
        }
        gpumesh::net::MtlsSocket mtls(std::move(accepted), server_ctx);
        if (!mtls.handshake(server_err)) {
            return;
        }
        server_peer_spiffe = mtls.peer_spiffe_id();
        server_peer_serial = mtls.peer_serial_hex();

        // Receive ACTIVATIONS frame
        gpumesh::FrameHeaderV2 rx_hdr{};
        std::vector<gpumesh::net::FrameEntryV2> rx_entries;
        std::vector<uint8_t> rx_payload;
        gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
        if (!mtls.recv_frame_v2(rx_hdr, rx_entries, rx_payload, val_err, server_err)) {
            return;
        }
        if (rx_hdr.frame_type != gpumesh::FrameTypeV2::ACTIVATIONS ||
            rx_entries.size() != 1u ||
            rx_payload.size() != 64u) {
            server_err = "unexpected ACTIVATIONS frame dimensions";
            return;
        }
        // Echo ACTIVATIONS frame back
        if (!mtls.send_frame_v2(rx_hdr, rx_entries, rx_payload.data(), rx_payload.size(), server_err)) {
            return;
        }

        // Handle PING -> PONG
        gpumesh::FrameHeaderV2 ping_hdr{};
        if (!mtls.recv_frame_v2(ping_hdr, rx_entries, rx_payload, val_err, server_err)) {
            return;
        }
        if (!mtls.handle_ping_send_pong(ping_hdr, server_err)) {
            return;
        }

        server_ok = true;
    });

    gpumesh::net::TcpSocket raw_client = gpumesh::net::TcpClient::connect("127.0.0.1", port, 3000);
    CHECK(raw_client.valid());
    gpumesh::net::MtlsSocket client_mtls(std::move(raw_client), client_ctx);
    CHECK(client_mtls.handshake(err));
    CHECK(client_mtls.peer_spiffe_id() == "spiffe://gpumesh/nodes/node-a");
    CHECK(client_mtls.peer_serial_hex() == "1001");

    // b) ACTIVATIONS frame (entry_count = 1, 64-byte aligned payload)
    gpumesh::FrameHeaderV2 tx_hdr{};
    tx_hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
    tx_hdr.pipeline_id = make_id(0x20u);
    tx_hdr.pipeline_generation_id = 42u;
    tx_hdr.batch_id = 7u;
    tx_hdr.stage_index = 1u;
    tx_hdr.dtype = gpumesh::WireDtypeV2::F32;
    tx_hdr.link_seq = 99u;

    gpumesh::net::FrameEntryV2 entry{};
    entry.session_id = make_id(0x30u);
    entry.turn_id = make_id(0x40u);
    entry.sequence_id = 1u;
    entry.sequence_pos = 0u;
    entry.token_count = 4u;
    entry.token_index = 0u;
    entry.phase = gpumesh::BatchPhaseV2::PREFILL;
    entry.payload_offset = 0u;
    entry.payload_len = 64u;

    std::vector<uint8_t> payload(64u);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i * 7u) & 0xFFu);
    }

    CHECK(client_mtls.send_frame_v2(tx_hdr, {entry}, payload.data(), payload.size(), err));

    gpumesh::FrameHeaderV2 echo_hdr{};
    std::vector<gpumesh::net::FrameEntryV2> echo_entries;
    std::vector<uint8_t> echo_payload;
    gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
    CHECK(client_mtls.recv_frame_v2(echo_hdr, echo_entries, echo_payload, val_err, err));
    CHECK(val_err == gpumesh::ValidationErrorV2::NONE);
    CHECK(echo_hdr.frame_type == gpumesh::FrameTypeV2::ACTIVATIONS);
    CHECK(echo_hdr.pipeline_id == tx_hdr.pipeline_id);
    CHECK(echo_hdr.batch_id == 7u);
    CHECK(echo_entries.size() == 1u);
    CHECK(echo_entries[0].token_count == 4u);
    CHECK(echo_payload == payload);

    // c) PING -> PONG link probe
    uint64_t rtt_us = 0u;
    CHECK(client_mtls.probe_rtt_us(tx_hdr.pipeline_id, 42u, rtt_us, err));
    CHECK(rtt_us < 5000000u);

    client_mtls.close();
    server_thread.join();
    server.close();

    CHECK(server_ok);
    if (!server_err.empty()) {
        std::cerr << "server_err: " << server_err << '\n';
    }
    CHECK(server_peer_spiffe == "spiffe://gpumesh/nodes/node-b");
    CHECK(server_peer_serial == "1002");
}

void test_handshake_rejection(const gpumesh::net::MtlsConfig& server_cfg,
                              const gpumesh::net::MtlsConfig& client_cfg,
                              const std::string& label) {
    gpumesh::net::MtlsContext server_ctx;
    gpumesh::net::MtlsContext client_ctx;
    std::string err;
    CHECK(gpumesh::net::MtlsContext::create(gpumesh::net::MtlsRole::SERVER, server_cfg, server_ctx, err));
    CHECK(gpumesh::net::MtlsContext::create(gpumesh::net::MtlsRole::CLIENT, client_cfg, client_ctx, err));

    gpumesh::net::TcpServer server;
    CHECK(server.bind_and_listen("127.0.0.1", 0));
    const uint16_t port = server.local_port();

    bool server_handshake_ok = true;
    std::thread server_thread([&]() {
        gpumesh::net::TcpSocket accepted = server.accept_one(5000);
        if (!accepted.valid()) {
            server_handshake_ok = false;
            return;
        }
        gpumesh::net::MtlsSocket mtls(std::move(accepted), server_ctx);
        std::string srv_err;
        server_handshake_ok = mtls.handshake(srv_err);
    });

    gpumesh::net::TcpSocket raw_client = gpumesh::net::TcpClient::connect("127.0.0.1", port, 3000);
    CHECK(raw_client.valid());
    gpumesh::net::MtlsSocket client_mtls(std::move(raw_client), client_ctx);
    std::string cli_err;
    const bool client_handshake_ok = client_mtls.handshake(cli_err);
    client_mtls.close();

    server_thread.join();
    server.close();

    if (server_handshake_ok && client_handshake_ok) {
        std::cerr << "[FAIL] expected handshake rejection for: " << label << '\n';
    }
    CHECK(!server_handshake_ok || !client_handshake_ok);
}

} // namespace

int main() {
    const auto nonce = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / ("gpumesh_test_mtls_" + std::to_string(nonce));
    TempDirGuard guard(temp_dir);

    TestPki pki{
        create_ca(temp_dir, "cluster_ca", "gpumesh-cluster-ca", 1),
        create_ca(temp_dir, "rogue_ca", "gpumesh-rogue-ca", 2),
        {},
        {},
        {},
    };
    pki.node_a = create_leaf_cert(
        temp_dir, "node_a", "node-a", "spiffe://gpumesh/nodes/node-a", 0x1001, pki.cluster_ca);
    pki.node_b = create_leaf_cert(
        temp_dir, "node_b", "node-b", "spiffe://gpumesh/nodes/node-b", 0x1002, pki.cluster_ca);
    pki.rogue_node = create_leaf_cert(
        temp_dir, "rogue", "rogue", "spiffe://gpumesh/nodes/rogue", 0x2001, pki.rogue_ca);

    // a), b), c)
    test_valid_handshake_frames_and_ping(pki);

    // d) SPIFFE ID mismatch
    {
        gpumesh::net::MtlsConfig srv{};
        srv.ca_cert_pem_path = pki.cluster_ca.cert_path;
        srv.node_cert_pem_path = pki.node_a.cert_path;
        srv.node_key_pem_path = pki.node_a.key_path;
        srv.expected_peer_spiffe_id = "spiffe://gpumesh/nodes/wrong-node";

        gpumesh::net::MtlsConfig cli{};
        cli.ca_cert_pem_path = pki.cluster_ca.cert_path;
        cli.node_cert_pem_path = pki.node_b.cert_path;
        cli.node_key_pem_path = pki.node_b.key_path;

        test_handshake_rejection(srv, cli, "SPIFFE ID mismatch");
    }

    // e) Revoked serial hex
    {
        gpumesh::net::MtlsConfig srv{};
        srv.ca_cert_pem_path = pki.cluster_ca.cert_path;
        srv.node_cert_pem_path = pki.node_a.cert_path;
        srv.node_key_pem_path = pki.node_a.key_path;
        srv.revoked_serials_hex = {"0x1002"};

        gpumesh::net::MtlsConfig cli{};
        cli.ca_cert_pem_path = pki.cluster_ca.cert_path;
        cli.node_cert_pem_path = pki.node_b.cert_path;
        cli.node_key_pem_path = pki.node_b.key_path;

        test_handshake_rejection(srv, cli, "revoked peer serial");
    }

    // f) Untrusted/rogue CA
    {
        gpumesh::net::MtlsConfig srv{};
        srv.ca_cert_pem_path = pki.cluster_ca.cert_path;
        srv.node_cert_pem_path = pki.node_a.cert_path;
        srv.node_key_pem_path = pki.node_a.key_path;

        gpumesh::net::MtlsConfig cli{};
        cli.ca_cert_pem_path = pki.cluster_ca.cert_path;
        cli.node_cert_pem_path = pki.rogue_node.cert_path;
        cli.node_key_pem_path = pki.rogue_node.key_path;

        test_handshake_rejection(srv, cli, "rogue CA certificate");
    }

    // g) Expired peer certificate (valid signature and SPIFFE SAN, expired validity)
    {
        const CertBundle expired_node = create_leaf_cert(
            temp_dir,
            "node_expired",
            "node-expired",
            "spiffe://gpumesh/nodes/node-expired",
            0x1003,
            pki.cluster_ca,
            -7200,
            -3600);

        gpumesh::net::MtlsConfig srv{};
        srv.ca_cert_pem_path = pki.cluster_ca.cert_path;
        srv.node_cert_pem_path = pki.node_a.cert_path;
        srv.node_key_pem_path = pki.node_a.key_path;
        srv.expected_peer_spiffe_id = "spiffe://gpumesh/nodes/node-expired";

        gpumesh::net::MtlsConfig cli{};
        cli.ca_cert_pem_path = pki.cluster_ca.cert_path;
        cli.node_cert_pem_path = expired_node.cert_path;
        cli.node_key_pem_path = expired_node.key_path;

        test_handshake_rejection(srv, cli, "expired peer certificate");
    }

    if (g_failures != 0) {
        std::cerr << "test_mtls_transport FAILED with " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "test_mtls_transport PASSED\n";
    return 0;
}
