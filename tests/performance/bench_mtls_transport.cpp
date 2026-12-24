#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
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

using Clock = std::chrono::steady_clock;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << '\n';
        std::exit(1);
    }
}

void require(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << '\n';
        std::exit(1);
    }
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1u);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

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

EvpPkeyPtr generate_ec_p256_key() {
    EvpPkeyCtxPtr ctx(EVP_PKEY_CTX_new_id(EVP_PKEY_EC, nullptr));
    if (!ctx || EVP_PKEY_keygen_init(ctx.get()) <= 0 ||
        EVP_PKEY_CTX_set_ec_paramgen_curve_nid(ctx.get(), NID_X9_62_prime256v1) <= 0) {
        throw std::runtime_error("failed to initialize EC P-256 keygen");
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
    out.key = generate_ec_p256_key();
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
    out.key = generate_ec_p256_key();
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

std::array<uint8_t, 16> make_id(uint8_t seed) {
    std::array<uint8_t, 16> id{};
    for (std::size_t i = 0; i < id.size(); ++i) {
        id[i] = static_cast<uint8_t>(seed + i);
    }
    return id;
}

struct EphemeralPki {
    CertBundle cluster_ca;
    CertBundle node_a;
    CertBundle node_b;
};

struct MtlsLoopbackPair {
    gpumesh::net::MtlsContext server_ctx;
    gpumesh::net::MtlsContext client_ctx;
    gpumesh::net::TcpServer listener;
    gpumesh::net::MtlsSocket server_sock;
    gpumesh::net::MtlsSocket client_sock;
};

MtlsLoopbackPair open_mtls_loopback(const EphemeralPki& pki) {
    MtlsLoopbackPair pair;
    std::string err;

    gpumesh::net::MtlsConfig server_cfg{};
    server_cfg.ca_cert_pem_path = pki.cluster_ca.cert_path;
    server_cfg.node_cert_pem_path = pki.node_a.cert_path;
    server_cfg.node_key_pem_path = pki.node_a.key_path;
    server_cfg.expected_peer_spiffe_id = "spiffe://gpumesh/nodes/node-b";
    server_cfg.require_tls13 = true;

    gpumesh::net::MtlsConfig client_cfg{};
    client_cfg.ca_cert_pem_path = pki.cluster_ca.cert_path;
    client_cfg.node_cert_pem_path = pki.node_b.cert_path;
    client_cfg.node_key_pem_path = pki.node_b.key_path;
    client_cfg.expected_peer_spiffe_id = "spiffe://gpumesh/nodes/node-a";
    client_cfg.require_tls13 = true;

    require(gpumesh::net::MtlsContext::create(
                gpumesh::net::MtlsRole::SERVER, server_cfg, pair.server_ctx, err),
            "MtlsContext::create(SERVER) failed: " + err);
    require(gpumesh::net::MtlsContext::create(
                gpumesh::net::MtlsRole::CLIENT, client_cfg, pair.client_ctx, err),
            "MtlsContext::create(CLIENT) failed: " + err);

    require(pair.listener.bind_and_listen("127.0.0.1", 0), "TcpServer bind_and_listen failed");
    const uint16_t port = pair.listener.local_port();
    require(port > 0u, "server ephemeral port must be > 0");

    bool server_ok = false;
    std::string server_err;
    std::thread server_thread([&]() {
        gpumesh::net::TcpSocket accepted = pair.listener.accept_one(5000);
        if (!accepted.valid()) {
            server_err = "TcpServer::accept_one failed";
            return;
        }
        (void)accepted.set_nodelay(true);
        pair.server_sock = gpumesh::net::MtlsSocket(std::move(accepted), pair.server_ctx);
        server_ok = pair.server_sock.handshake(server_err);
    });

    gpumesh::net::TcpSocket client_tcp = gpumesh::net::TcpClient::connect("127.0.0.1", port, 5000, 10, 10);
    require(client_tcp.valid(), "TcpClient::connect failed");
    require(client_tcp.set_nodelay(true), "client TCP_NODELAY failed");

    pair.client_sock = gpumesh::net::MtlsSocket(std::move(client_tcp), pair.client_ctx);
    std::string client_err;
    const bool client_ok = pair.client_sock.handshake(client_err);
    server_thread.join();

    require(server_ok, "server TLS 1.3 handshake failed: " + server_err);
    require(client_ok, "client TLS 1.3 handshake failed: " + client_err);
    require(pair.server_sock.peer_spiffe_id() == "spiffe://gpumesh/nodes/node-b",
            "server peer SPIFFE ID mismatch");
    require(pair.client_sock.peer_spiffe_id() == "spiffe://gpumesh/nodes/node-a",
            "client peer SPIFFE ID mismatch");

    return pair;
}

struct RttResult {
    std::size_t iters = 0;
    double min_us = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

RttResult bench_ping_pong_rtt(const EphemeralPki& pki, std::size_t iters) {
    auto pair = open_mtls_loopback(pki);
    const auto pipeline_id = make_id(0x10u);
    const uint64_t generation_id = 42u;

    bool server_ok = true;
    std::string server_err;
    std::thread server_thread([&]() {
        for (std::size_t i = 0; i < iters; ++i) {
            gpumesh::FrameHeaderV2 rx_hdr{};
            std::vector<gpumesh::net::FrameEntryV2> rx_entries;
            std::vector<uint8_t> rx_payload;
            gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
            if (!pair.server_sock.recv_frame_v2(rx_hdr, rx_entries, rx_payload, val_err, server_err)) {
                server_ok = false;
                return;
            }
            if (rx_hdr.frame_type != gpumesh::FrameTypeV2::PING ||
                val_err != gpumesh::ValidationErrorV2::NONE ||
                !rx_entries.empty() || !rx_payload.empty()) {
                server_err = "unexpected PING frame shape on server";
                server_ok = false;
                return;
            }
            if (!pair.server_sock.handle_ping_send_pong(rx_hdr, server_err)) {
                server_ok = false;
                return;
            }
        }
    });

    std::vector<double> samples_us;
    samples_us.reserve(iters);
    std::string client_err;

    for (std::size_t i = 0; i < iters; ++i) {
        uint64_t reported_rtt_us = 0u;
        const auto t0 = Clock::now();
        require(pair.client_sock.probe_rtt_us(pipeline_id, generation_id, reported_rtt_us, client_err),
                "probe_rtt_us failed: " + client_err);
        const auto t1 = Clock::now();
        const double rtt_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        samples_us.push_back(rtt_us);
    }

    server_thread.join();
    require(server_ok, "server PING/PONG loop failed: " + server_err);

    std::sort(samples_us.begin(), samples_us.end());
    RttResult out{};
    out.iters = iters;
    out.min_us = samples_us.front();
    out.p50_us = percentile_sorted(samples_us, 50.0);
    out.p99_us = percentile_sorted(samples_us, 99.0);
    out.max_us = samples_us.back();
    return out;
}

struct ActivationsResult {
    std::size_t payload_bytes = 0;
    std::size_t iters = 0;
    double throughput_mb_s = 0.0;
    double p50_us = 0.0;
    double p99_us = 0.0;
};

ActivationsResult bench_activations_v2(const EphemeralPki& pki,
                                       std::size_t payload_bytes,
                                       std::size_t iters) {
    auto pair = open_mtls_loopback(pki);
    const auto pipeline_id = make_id(0x20u);
    const auto session_id = make_id(0x30u);
    const auto turn_id = make_id(0x40u);

    std::vector<uint8_t> tx_payload(payload_bytes);
    for (std::size_t i = 0; i < payload_bytes; ++i) {
        tx_payload[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    std::vector<Clock::time_point> send_start_ts(iters);
    std::vector<Clock::time_point> recv_end_ts(iters);

    bool server_ok = true;
    std::string server_err;
    std::thread receiver([&]() {
        for (std::size_t i = 0; i < iters; ++i) {
            gpumesh::FrameHeaderV2 rx_hdr{};
            std::vector<gpumesh::net::FrameEntryV2> rx_entries;
            std::vector<uint8_t> rx_payload;
            gpumesh::ValidationErrorV2 val_err = gpumesh::ValidationErrorV2::NONE;
            if (!pair.server_sock.recv_frame_v2(rx_hdr, rx_entries, rx_payload, val_err, server_err)) {
                server_ok = false;
                return;
            }
            if (val_err != gpumesh::ValidationErrorV2::NONE) {
                server_err = "GPMS v2 validation error";
                server_ok = false;
                return;
            }
            if (rx_hdr.frame_type != gpumesh::FrameTypeV2::ACTIVATIONS) {
                server_err = "unexpected frame_type (expected ACTIVATIONS)";
                server_ok = false;
                return;
            }
            if (rx_hdr.entry_count != 1u || rx_entries.size() != 1u) {
                server_err = "unexpected entry_count (expected 1)";
                server_ok = false;
                return;
            }
            if (rx_entries[0].payload_len != payload_bytes || rx_payload.size() != payload_bytes) {
                server_err = "payload size mismatch";
                server_ok = false;
                return;
            }
            if (rx_payload[0] != tx_payload[0] ||
                rx_payload[payload_bytes / 2u] != tx_payload[payload_bytes / 2u] ||
                rx_payload[payload_bytes - 1u] != tx_payload[payload_bytes - 1u]) {
                server_err = "payload sentinel mismatch";
                server_ok = false;
                return;
            }
            recv_end_ts[i] = Clock::now();
        }
    });

    std::vector<gpumesh::net::FrameEntryV2> entries(1u);
    entries[0].session_id = session_id;
    entries[0].turn_id = turn_id;
    entries[0].sequence_id = 1u;
    entries[0].token_count = 1u;
    entries[0].token_index = 0u;
    entries[0].phase = gpumesh::BatchPhaseV2::DECODE;
    entries[0].payload_offset = 0u;
    entries[0].payload_len = static_cast<uint32_t>(payload_bytes);

    gpumesh::FrameHeaderV2 tx_hdr{};
    tx_hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
    tx_hdr.pipeline_id = pipeline_id;
    tx_hdr.pipeline_generation_id = 1u;
    tx_hdr.entry_count = 1u;
    tx_hdr.dtype = gpumesh::WireDtypeV2::F32;
    tx_hdr.body_len = static_cast<uint32_t>(gpumesh::kWireV2EntrySize + payload_bytes);

    std::string client_err;
    for (std::size_t i = 0; i < iters; ++i) {
        tx_hdr.batch_id = static_cast<uint64_t>(i + 1u);
        tx_hdr.link_seq = static_cast<uint64_t>(i + 1u);
        entries[0].sequence_pos = static_cast<uint32_t>(i);

        send_start_ts[i] = Clock::now();
        require(pair.client_sock.send_frame_v2(
                    tx_hdr, entries, tx_payload.data(), tx_payload.size(), client_err),
                "send_frame_v2(ACTIVATIONS) failed: " + client_err);
    }

    receiver.join();
    require(server_ok, "receiver ACTIVATIONS loop failed: " + server_err);

    const double total_sec =
        std::chrono::duration<double>(recv_end_ts.back() - send_start_ts.front()).count();
    const double total_mb =
        (static_cast<double>(iters) * static_cast<double>(payload_bytes)) / (1024.0 * 1024.0);

    std::vector<double> lat_us;
    lat_us.reserve(iters);
    for (std::size_t i = 0; i < iters; ++i) {
        const double d =
            std::chrono::duration<double, std::micro>(recv_end_ts[i] - send_start_ts[i]).count();
        lat_us.push_back(d > 0.0 ? d : 0.0);
    }
    std::sort(lat_us.begin(), lat_us.end());

    ActivationsResult out{};
    out.payload_bytes = payload_bytes;
    out.iters = iters;
    out.throughput_mb_s = (total_sec > 0.0) ? (total_mb / total_sec) : 0.0;
    out.p50_us = percentile_sorted(lat_us, 50.0);
    out.p99_us = percentile_sorted(lat_us, 99.0);
    return out;
}

} // namespace

int main() {
    const auto wall_start = Clock::now();

    const auto now_ticks = static_cast<long long>(
        Clock::now().time_since_epoch().count());
    const std::filesystem::path pki_dir =
        std::filesystem::temp_directory_path() /
        ("gpumesh_bench_mtls_" + std::to_string(now_ticks));
    TempDirGuard dir_guard(pki_dir);

    EphemeralPki pki;
    pki.cluster_ca = create_ca(pki_dir, "cluster_ca", "gpumesh-bench-ca", 1);
    pki.node_a = create_leaf_cert(
        pki_dir, "node_a", "node-a", "spiffe://gpumesh/nodes/node-a", 1001, pki.cluster_ca);
    pki.node_b = create_leaf_cert(
        pki_dir, "node_b", "node-b", "spiffe://gpumesh/nodes/node-b", 1002, pki.cluster_ca);

    const auto rtt = bench_ping_pong_rtt(pki, 200u);
    const auto act_4k = bench_activations_v2(pki, 4u * 1024u, 200u);
    const auto act_64k = bench_activations_v2(pki, 64u * 1024u, 200u);
    const auto act_1m = bench_activations_v2(pki, 1024u * 1024u, 50u);

    const auto wall_end = Clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[PASS] mTLS (TLS 1.3 ECDSA P-256) + GPMS v2 verification (0 errors)\n";
    std::cout << "[BENCH] PING/PONG RTT (" << rtt.iters << " iters): "
              << "min=" << rtt.min_us << " us, "
              << "p50=" << rtt.p50_us << " us, "
              << "p99=" << rtt.p99_us << " us, "
              << "max=" << rtt.max_us << " us\n";
    std::cout << "[BENCH] GPMS v2 ACTIVATIONS 4 KiB (" << act_4k.iters << " iters): "
              << "throughput=" << act_4k.throughput_mb_s << " MB/s, "
              << "p50=" << act_4k.p50_us << " us, "
              << "p99=" << act_4k.p99_us << " us\n";
    std::cout << "[BENCH] GPMS v2 ACTIVATIONS 64 KiB (" << act_64k.iters << " iters): "
              << "throughput=" << act_64k.throughput_mb_s << " MB/s, "
              << "p50=" << act_64k.p50_us << " us, "
              << "p99=" << act_64k.p99_us << " us\n";
    std::cout << "[BENCH] GPMS v2 ACTIVATIONS 1 MiB (" << act_1m.iters << " iters): "
              << "throughput=" << act_1m.throughput_mb_s << " MB/s, "
              << "p50=" << act_1m.p50_us << " us, "
              << "p99=" << act_1m.p99_us << " us\n";
    std::cout << "[BENCH] total_elapsed=" << total_ms << " ms\n";

    std::cout << "BENCH_JSON:{\"ping_pong_rtt\":{\"iters\":" << rtt.iters
              << ",\"min_us\":" << rtt.min_us
              << ",\"p50_us\":" << rtt.p50_us
              << ",\"p99_us\":" << rtt.p99_us
              << ",\"max_us\":" << rtt.max_us
              << "},\"activations_4k\":{\"iters\":" << act_4k.iters
              << ",\"payload_bytes\":" << act_4k.payload_bytes
              << ",\"throughput_mb_s\":" << act_4k.throughput_mb_s
              << ",\"p50_us\":" << act_4k.p50_us
              << ",\"p99_us\":" << act_4k.p99_us
              << "},\"activations_64k\":{\"iters\":" << act_64k.iters
              << ",\"payload_bytes\":" << act_64k.payload_bytes
              << ",\"throughput_mb_s\":" << act_64k.throughput_mb_s
              << ",\"p50_us\":" << act_64k.p50_us
              << ",\"p99_us\":" << act_64k.p99_us
              << "},\"activations_1m\":{\"iters\":" << act_1m.iters
              << ",\"payload_bytes\":" << act_1m.payload_bytes
              << ",\"throughput_mb_s\":" << act_1m.throughput_mb_s
              << ",\"p50_us\":" << act_1m.p50_us
              << ",\"p99_us\":" << act_1m.p99_us
              << "},\"total_elapsed_ms\":" << total_ms << "}\n";

    return 0;
}
