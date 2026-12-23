#include "gpumesh/mtls_transport.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>

#include <openssl/asn1.h>
#include <openssl/bio.h>
#include <openssl/bn.h>
#include <openssl/err.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509v3.h>

namespace gpumesh::net {

namespace {

struct X509Deleter {
    void operator()(X509* x) const noexcept { X509_free(x); }
};
struct BnDeleter {
    void operator()(BIGNUM* b) const noexcept { BN_free(b); }
};
struct OpenSslStrDeleter {
    void operator()(char* p) const noexcept { OPENSSL_free(p); }
};
struct GeneralNamesDeleter {
    void operator()(GENERAL_NAMES* g) const noexcept { GENERAL_NAMES_free(g); }
};
struct BioMethodDeleter {
    void operator()(BIO_METHOD* m) const noexcept { BIO_meth_free(m); }
};

using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using BnPtr = std::unique_ptr<BIGNUM, BnDeleter>;
using OpenSslStrPtr = std::unique_ptr<char, OpenSslStrDeleter>;
using GeneralNamesPtr = std::unique_ptr<GENERAL_NAMES, GeneralNamesDeleter>;
using BioMethodPtr = std::unique_ptr<BIO_METHOD, BioMethodDeleter>;

[[nodiscard]] std::string last_openssl_error() {
    const unsigned long err = ERR_get_error();
    if (err == 0ul) {
        return "unknown OpenSSL error";
    }
    char buf[256] = {};
    ERR_error_string_n(err, buf, sizeof(buf));
    return std::string(buf);
}

[[nodiscard]] std::string normalize_serial_hex(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    std::size_t start = 0;
    if (raw.size() >= 2 && raw[0] == '0' && (raw[1] == 'x' || raw[1] == 'X')) {
        start = 2;
    }
    for (std::size_t i = start; i < raw.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(raw[i]);
        if (ch == ':' || ch == ' ' || ch == '-') {
            continue;
        }
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    const std::size_t first_nonzero = out.find_first_not_of('0');
    if (first_nonzero == std::string::npos) {
        return out.empty() ? std::string{} : std::string("0");
    }
    return out.substr(first_nonzero);
}

int tcp_bio_write(BIO* bio, const char* data, int len) noexcept {
    if (bio == nullptr || data == nullptr || len < 0) {
        return -1;
    }
    auto* sock = static_cast<TcpSocket*>(BIO_get_data(bio));
    if (sock == nullptr || !sock->valid()) {
        return -1;
    }
    if (len == 0) {
        return 0;
    }
    if (!sock->send_all(reinterpret_cast<const uint8_t*>(data), static_cast<std::size_t>(len))) {
        return -1;
    }
    return len;
}

int tcp_bio_read(BIO* bio, char* data, int len) noexcept {
    if (bio == nullptr || data == nullptr || len < 0) {
        return -1;
    }
    auto* sock = static_cast<TcpSocket*>(BIO_get_data(bio));
    if (sock == nullptr || !sock->valid()) {
        return -1;
    }
    if (len == 0) {
        return 0;
    }
    if (!sock->recv_all(reinterpret_cast<uint8_t*>(data), static_cast<std::size_t>(len))) {
        return 0;
    }
    return len;
}

long tcp_bio_ctrl(BIO* bio, int cmd, long num, void* ptr) noexcept {
    (void)bio;
    (void)num;
    (void)ptr;
    switch (cmd) {
        case BIO_CTRL_FLUSH:
        case BIO_CTRL_PUSH:
        case BIO_CTRL_POP:
            return 1;
        default:
            return 0;
    }
}

int tcp_bio_create(BIO* bio) noexcept {
    BIO_set_init(bio, 1);
    return 1;
}

int tcp_bio_destroy(BIO* bio) noexcept {
    if (bio != nullptr) {
        BIO_set_data(bio, nullptr);
        BIO_set_init(bio, 0);
    }
    return 1;
}

const BIO_METHOD* get_tcp_bio_method() noexcept {
    static const BioMethodPtr method = []() {
        BIO_METHOD* m = BIO_meth_new(BIO_get_new_index() | BIO_TYPE_SOURCE_SINK, "gpumesh_tcp_bio");
        if (m != nullptr) {
            BIO_meth_set_write(m, tcp_bio_write);
            BIO_meth_set_read(m, tcp_bio_read);
            BIO_meth_set_ctrl(m, tcp_bio_ctrl);
            BIO_meth_set_create(m, tcp_bio_create);
            BIO_meth_set_destroy(m, tcp_bio_destroy);
        }
        return BioMethodPtr(m);
    }();
    return method.get();
}

[[nodiscard]] bool extract_peer_serial_hex(X509* cert, std::string& out_hex, std::string& err_out) {
    if (cert == nullptr) {
        err_out = "peer certificate is null";
        return false;
    }
    const ASN1_INTEGER* serial = X509_get0_serialNumber(cert);
    if (serial == nullptr) {
        err_out = "peer certificate has no serial number";
        return false;
    }
    BnPtr bn(ASN1_INTEGER_to_BN(serial, nullptr));
    if (!bn) {
        err_out = "ASN1_INTEGER_to_BN failed: " + last_openssl_error();
        return false;
    }
    OpenSslStrPtr hex_cstr(BN_bn2hex(bn.get()));
    if (!hex_cstr) {
        err_out = "BN_bn2hex failed: " + last_openssl_error();
        return false;
    }
    out_hex = normalize_serial_hex(hex_cstr.get());
    return true;
}

[[nodiscard]] std::vector<std::string> extract_san_uris(X509* cert) {
    std::vector<std::string> uris;
    if (cert == nullptr) {
        return uris;
    }
    GeneralNamesPtr sans(static_cast<GENERAL_NAMES*>(
        X509_get_ext_d2i(cert, NID_subject_alt_name, nullptr, nullptr)));
    if (!sans) {
        return uris;
    }
    const int count = sk_GENERAL_NAME_num(sans.get());
    for (int i = 0; i < count; ++i) {
        const GENERAL_NAME* gen = sk_GENERAL_NAME_value(sans.get(), i);
        if (gen != nullptr && gen->type == GEN_URI && gen->d.uniformResourceIdentifier != nullptr) {
            const unsigned char* data = ASN1_STRING_get0_data(gen->d.uniformResourceIdentifier);
            const int len = ASN1_STRING_length(gen->d.uniformResourceIdentifier);
            if (data != nullptr && len > 0) {
                uris.emplace_back(reinterpret_cast<const char*>(data), static_cast<std::size_t>(len));
            }
        }
    }
    return uris;
}

} // namespace

MtlsContext::~MtlsContext() noexcept {
    if (ctx_ != nullptr) {
        SSL_CTX_free(ctx_);
        ctx_ = nullptr;
    }
}

MtlsContext::MtlsContext(MtlsContext&& other) noexcept
    : ctx_(other.ctx_),
      role_(other.role_),
      config_(std::move(other.config_)) {
    other.ctx_ = nullptr;
}

MtlsContext& MtlsContext::operator=(MtlsContext&& other) noexcept {
    if (this != &other) {
        if (ctx_ != nullptr) {
            SSL_CTX_free(ctx_);
        }
        ctx_ = other.ctx_;
        role_ = other.role_;
        config_ = std::move(other.config_);
        other.ctx_ = nullptr;
    }
    return *this;
}

bool MtlsContext::create(MtlsRole role,
                         const MtlsConfig& config,
                         MtlsContext& out_ctx,
                         std::string& err_out) {
    if (config.ca_cert_pem_path.empty() ||
        config.node_cert_pem_path.empty() ||
        config.node_key_pem_path.empty()) {
        err_out = "MtlsConfig requires ca_cert_pem_path, node_cert_pem_path, and node_key_pem_path";
        return false;
    }

    SSL_CTX* raw_ctx = SSL_CTX_new(TLS_method());
    if (raw_ctx == nullptr) {
        err_out = "SSL_CTX_new(TLS_method) failed: " + last_openssl_error();
        return false;
    }

    auto free_on_err = [&raw_ctx]() noexcept {
        if (raw_ctx != nullptr) {
            SSL_CTX_free(raw_ctx);
            raw_ctx = nullptr;
        }
    };

    if (config.require_tls13) {
        if (SSL_CTX_set_min_proto_version(raw_ctx, TLS1_3_VERSION) != 1 ||
            SSL_CTX_set_max_proto_version(raw_ctx, TLS1_3_VERSION) != 1) {
            err_out = "failed to configure TLS 1.3 version bounds: " + last_openssl_error();
            free_on_err();
            return false;
        }
    }

    // Ensure OpenSSL requests exact record header/body sizes on our custom TcpSocket BIO.
    SSL_CTX_set_read_ahead(raw_ctx, 0);
    SSL_CTX_set_verify(raw_ctx, SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT, nullptr);
    SSL_CTX_set_verify_depth(raw_ctx, 4);

    if (SSL_CTX_load_verify_locations(raw_ctx, config.ca_cert_pem_path.c_str(), nullptr) != 1) {
        err_out = "SSL_CTX_load_verify_locations failed for '" + config.ca_cert_pem_path + "': " +
                  last_openssl_error();
        free_on_err();
        return false;
    }

    if (role == MtlsRole::SERVER) {
        STACK_OF(X509_NAME)* ca_list = SSL_load_client_CA_file(config.ca_cert_pem_path.c_str());
        if (ca_list == nullptr) {
            err_out = "SSL_load_client_CA_file failed for '" + config.ca_cert_pem_path + "': " +
                      last_openssl_error();
            free_on_err();
            return false;
        }
        SSL_CTX_set_client_CA_list(raw_ctx, ca_list);
    }

    if (SSL_CTX_use_certificate_chain_file(raw_ctx, config.node_cert_pem_path.c_str()) != 1) {
        err_out = "SSL_CTX_use_certificate_chain_file failed for '" + config.node_cert_pem_path + "': " +
                  last_openssl_error();
        free_on_err();
        return false;
    }

    if (SSL_CTX_use_PrivateKey_file(raw_ctx, config.node_key_pem_path.c_str(), SSL_FILETYPE_PEM) != 1) {
        err_out = "SSL_CTX_use_PrivateKey_file failed for '" + config.node_key_pem_path + "': " +
                  last_openssl_error();
        free_on_err();
        return false;
    }

    if (SSL_CTX_check_private_key(raw_ctx) != 1) {
        err_out = "node private key does not match certificate: " + last_openssl_error();
        free_on_err();
        return false;
    }

    MtlsContext result;
    result.ctx_ = raw_ctx;
    result.role_ = role;
    result.config_ = config;
    result.config_.revoked_serials_hex.clear();
    for (const std::string& serial : config.revoked_serials_hex) {
        const std::string norm = normalize_serial_hex(serial);
        if (!norm.empty()) {
            result.config_.revoked_serials_hex.insert(norm);
        }
    }

    out_ctx = std::move(result);
    return true;
}

MtlsSocket::MtlsSocket(TcpSocket&& tcp_sock, const MtlsContext& ctx) noexcept
    : tcp_sock_(std::make_unique<TcpSocket>(std::move(tcp_sock))),
      ctx_(ctx.native_handle()),
      role_(ctx.role()),
      config_(ctx.config()) {}

MtlsSocket::~MtlsSocket() noexcept {
    close();
}

MtlsSocket::MtlsSocket(MtlsSocket&& other) noexcept
    : tcp_sock_(std::move(other.tcp_sock_)),
      ssl_(other.ssl_),
      ctx_(other.ctx_),
      role_(other.role_),
      config_(std::move(other.config_)),
      handshake_done_(other.handshake_done_),
      peer_spiffe_id_(std::move(other.peer_spiffe_id_)),
      peer_serial_hex_(std::move(other.peer_serial_hex_)) {
    other.ssl_ = nullptr;
    other.ctx_ = nullptr;
    other.handshake_done_ = false;
}

MtlsSocket& MtlsSocket::operator=(MtlsSocket&& other) noexcept {
    if (this != &other) {
        close();
        tcp_sock_ = std::move(other.tcp_sock_);
        ssl_ = other.ssl_;
        ctx_ = other.ctx_;
        role_ = other.role_;
        config_ = std::move(other.config_);
        handshake_done_ = other.handshake_done_;
        peer_spiffe_id_ = std::move(other.peer_spiffe_id_);
        peer_serial_hex_ = std::move(other.peer_serial_hex_);
        other.ssl_ = nullptr;
        other.ctx_ = nullptr;
        other.handshake_done_ = false;
    }
    return *this;
}

bool MtlsSocket::valid() const noexcept {
    return tcp_sock_ != nullptr && tcp_sock_->valid() && ctx_ != nullptr;
}

void MtlsSocket::close() noexcept {
    if (ssl_ != nullptr) {
        if (handshake_done_ && tcp_sock_ != nullptr && tcp_sock_->valid()) {
            SSL_shutdown(ssl_);
        }
        SSL_free(ssl_);
        ssl_ = nullptr;
    }
    if (tcp_sock_ != nullptr) {
        tcp_sock_->close();
    }
    handshake_done_ = false;
}

bool MtlsSocket::handshake(std::string& err_out) {
    if (!valid()) {
        err_out = "MtlsSocket is not valid";
        return false;
    }
    if (handshake_done_) {
        return true;
    }

    const BIO_METHOD* method = get_tcp_bio_method();
    if (method == nullptr) {
        err_out = "failed to initialize custom OpenSSL TCP BIO_METHOD";
        return false;
    }

    SSL* raw_ssl = SSL_new(ctx_);
    if (raw_ssl == nullptr) {
        err_out = "SSL_new failed: " + last_openssl_error();
        return false;
    }

    BIO* bio = BIO_new(method);
    if (bio == nullptr) {
        SSL_free(raw_ssl);
        err_out = "BIO_new failed: " + last_openssl_error();
        return false;
    }
    BIO_set_data(bio, tcp_sock_.get());
    SSL_set_bio(raw_ssl, bio, bio);
    ssl_ = raw_ssl;

    ERR_clear_error();
    const int rc = (role_ == MtlsRole::SERVER) ? SSL_accept(ssl_) : SSL_connect(ssl_);
    if (rc != 1) {
        const int ssl_err = SSL_get_error(ssl_, rc);
        const long verify_res = SSL_get_verify_result(ssl_);
        std::string detail = last_openssl_error();
        if (verify_res != X509_V_OK) {
            detail = std::string(X509_verify_cert_error_string(verify_res)) + " (" + detail + ")";
        }
        err_out = "mTLS handshake failed (ssl_err=" + std::to_string(ssl_err) + "): " + detail;
        close();
        return false;
    }

    if (config_.require_tls13 && SSL_version(ssl_) != TLS1_3_VERSION) {
        err_out = "negotiated TLS version is not TLS 1.3";
        close();
        return false;
    }

    X509Ptr peer_cert(SSL_get1_peer_certificate(ssl_));
    if (!peer_cert) {
        err_out = "peer did not present an X.509 certificate";
        close();
        return false;
    }

    if (!extract_peer_serial_hex(peer_cert.get(), peer_serial_hex_, err_out)) {
        close();
        return false;
    }

    if (config_.revoked_serials_hex.find(peer_serial_hex_) != config_.revoked_serials_hex.end()) {
        err_out = "peer certificate serial is revoked: " + peer_serial_hex_;
        close();
        return false;
    }

    const std::vector<std::string> san_uris = extract_san_uris(peer_cert.get());
    if (!san_uris.empty()) {
        peer_spiffe_id_ = san_uris.front();
        for (const std::string& uri : san_uris) {
            if (uri.rfind("spiffe://", 0) == 0) {
                peer_spiffe_id_ = uri;
                break;
            }
        }
    }

    if (!config_.expected_peer_spiffe_id.empty()) {
        const bool matched = std::any_of(
            san_uris.begin(),
            san_uris.end(),
            [&](const std::string& uri) { return uri == config_.expected_peer_spiffe_id; });
        if (!matched) {
            err_out = "peer SPIFFE ID mismatch: expected '" + config_.expected_peer_spiffe_id +
                      "', got '" + peer_spiffe_id_ + "'";
            close();
            return false;
        }
        peer_spiffe_id_ = config_.expected_peer_spiffe_id;
    }

    handshake_done_ = true;
    return true;
}

bool MtlsSocket::send_all(const uint8_t* data, std::size_t size, std::string& err_out) noexcept {
    if (!handshake_done_ || ssl_ == nullptr) {
        err_out = "MtlsSocket handshake not completed";
        return false;
    }
    if (size == 0u) {
        return true;
    }
    if (data == nullptr) {
        err_out = "send_all called with null buffer";
        return false;
    }

    std::size_t sent = 0;
    while (sent < size) {
        const std::size_t remaining = size - sent;
        const int chunk = static_cast<int>(
            std::min<std::size_t>(remaining, static_cast<std::size_t>(std::numeric_limits<int>::max())));
        ERR_clear_error();
        const int written = SSL_write(ssl_, data + sent, chunk);
        if (written <= 0) {
            const int ssl_err = SSL_get_error(ssl_, written);
            err_out = "SSL_write failed (ssl_err=" + std::to_string(ssl_err) + "): " +
                      last_openssl_error();
            return false;
        }
        sent += static_cast<std::size_t>(written);
    }
    return true;
}

bool MtlsSocket::recv_all(uint8_t* data, std::size_t size, std::string& err_out) noexcept {
    if (!handshake_done_ || ssl_ == nullptr) {
        err_out = "MtlsSocket handshake not completed";
        return false;
    }
    if (size == 0u) {
        return true;
    }
    if (data == nullptr) {
        err_out = "recv_all called with null buffer";
        return false;
    }

    std::size_t received = 0;
    while (received < size) {
        const std::size_t remaining = size - received;
        const int chunk = static_cast<int>(
            std::min<std::size_t>(remaining, static_cast<std::size_t>(std::numeric_limits<int>::max())));
        ERR_clear_error();
        const int n = SSL_read(ssl_, data + received, chunk);
        if (n <= 0) {
            const int ssl_err = SSL_get_error(ssl_, n);
            if (ssl_err == SSL_ERROR_ZERO_RETURN) {
                err_out = "peer closed TLS connection";
            } else {
                err_out = "SSL_read failed (ssl_err=" + std::to_string(ssl_err) + "): " +
                          last_openssl_error();
            }
            return false;
        }
        received += static_cast<std::size_t>(n);
    }
    return true;
}

bool MtlsSocket::send_frame_v2(const FrameHeaderV2& header_in,
                               const std::vector<FrameEntryV2>& entries,
                               const uint8_t* payload,
                               std::size_t payload_size,
                               std::string& err_out) {
    if (payload_size > 0u && payload == nullptr) {
        err_out = "send_frame_v2 payload pointer is null with non-zero payload_size";
        return false;
    }

    const uint64_t entry_table_bytes =
        static_cast<uint64_t>(entries.size()) * static_cast<uint64_t>(kWireV2EntrySize);
    const uint64_t total_body = entry_table_bytes + static_cast<uint64_t>(payload_size);
    if (entries.size() > std::numeric_limits<uint32_t>::max() ||
        total_body > kWireV2MaxBodyBytes ||
        total_body > std::numeric_limits<uint32_t>::max()) {
        err_out = "GPMS v2 frame body exceeds maximum allowed size";
        return false;
    }

    FrameHeaderV2 header = header_in;
    header.magic = kWireV2Magic;
    header.version = kWireV2Version;
    header.header_len = static_cast<uint16_t>(kWireV2HeaderSize);
    header.entry_len = static_cast<uint16_t>(kWireV2EntrySize);
    header.entry_count = static_cast<uint32_t>(entries.size());
    header.body_len = static_cast<uint32_t>(total_body);

    ValidationErrorV2 val_err = ValidationErrorV2::NONE;
    if (!validate_header_v2(header, val_err)) {
        err_out = "invalid GPMS v2 header (code=" + std::to_string(static_cast<int>(val_err)) + ")";
        return false;
    }
    if (!validate_entries_v2(header, entries, val_err)) {
        err_out = "invalid GPMS v2 entries (code=" + std::to_string(static_cast<int>(val_err)) + ")";
        return false;
    }

    std::vector<uint8_t> frame_prefix(kWireV2HeaderSize + static_cast<std::size_t>(entry_table_bytes));
    std::array<uint8_t, kWireV2HeaderSize> raw_hdr{};
    encode_header_v2(header, raw_hdr);
    std::copy(raw_hdr.begin(), raw_hdr.end(), frame_prefix.begin());

    std::size_t cursor = kWireV2HeaderSize;
    for (const FrameEntryV2& entry : entries) {
        std::array<uint8_t, kWireV2EntrySize> raw_entry{};
        encode_entry_v2(entry, raw_entry);
        std::copy(raw_entry.begin(),
                  raw_entry.end(),
                  frame_prefix.begin() + static_cast<std::ptrdiff_t>(cursor));
        cursor += kWireV2EntrySize;
    }

    if (!send_all(frame_prefix.data(), frame_prefix.size(), err_out)) {
        return false;
    }
    if (payload_size > 0u) {
        if (!send_all(payload, payload_size, err_out)) {
            return false;
        }
    }
    return true;
}

bool MtlsSocket::recv_frame_v2(FrameHeaderV2& out_header,
                               std::vector<FrameEntryV2>& out_entries,
                               std::vector<uint8_t>& out_payload,
                               ValidationErrorV2& out_val_err,
                               std::string& err_out) {
    out_header = FrameHeaderV2{};
    out_entries.clear();
    out_payload.clear();
    out_val_err = ValidationErrorV2::NONE;

    std::array<uint8_t, kWireV2HeaderSize> raw_hdr{};
    if (!recv_all(raw_hdr.data(), raw_hdr.size(), err_out)) {
        return false;
    }

    if (!decode_header_v2(raw_hdr.data(), raw_hdr.size(), out_header, out_val_err)) {
        err_out = "invalid GPMS v2 header (code=" + std::to_string(static_cast<int>(out_val_err)) + ")";
        return false;
    }

    const std::size_t entry_count = static_cast<std::size_t>(out_header.entry_count);
    const std::size_t entry_table_bytes = entry_count * kWireV2EntrySize;
    const std::size_t payload_bytes = static_cast<std::size_t>(out_header.body_len) - entry_table_bytes;

    if (entry_count > 0u) {
        std::vector<uint8_t> raw_entries(entry_table_bytes);
        if (!recv_all(raw_entries.data(), raw_entries.size(), err_out)) {
            return false;
        }
        out_entries.resize(entry_count);
        for (std::size_t i = 0; i < entry_count; ++i) {
            if (!decode_entry_v2(raw_entries.data() + i * kWireV2EntrySize,
                                 kWireV2EntrySize,
                                 out_entries[i],
                                 out_val_err)) {
                out_entries.clear();
                err_out = "invalid GPMS v2 entry (code=" +
                          std::to_string(static_cast<int>(out_val_err)) + ")";
                return false;
            }
        }
    }

    if (!validate_entries_v2(out_header, out_entries, out_val_err)) {
        out_entries.clear();
        err_out = "GPMS v2 entry validation failed (code=" +
                  std::to_string(static_cast<int>(out_val_err)) + ")";
        return false;
    }

    out_payload.resize(payload_bytes);
    if (payload_bytes > 0u) {
        if (!recv_all(out_payload.data(), payload_bytes, err_out)) {
            out_entries.clear();
            out_payload.clear();
            return false;
        }
    }

    return true;
}

bool MtlsSocket::probe_rtt_us(const std::array<uint8_t, 16>& pipeline_id,
                              uint64_t generation_id,
                              uint64_t& out_rtt_us,
                              std::string& err_out) {
    FrameHeaderV2 ping{};
    ping.frame_type = FrameTypeV2::PING;
    ping.pipeline_id = pipeline_id;
    ping.pipeline_generation_id = generation_id;

    const auto t0 = std::chrono::steady_clock::now();
    if (!send_frame_v2(ping, {}, nullptr, 0u, err_out)) {
        return false;
    }

    FrameHeaderV2 pong{};
    std::vector<FrameEntryV2> entries;
    std::vector<uint8_t> payload;
    ValidationErrorV2 val_err = ValidationErrorV2::NONE;
    if (!recv_frame_v2(pong, entries, payload, val_err, err_out)) {
        return false;
    }
    const auto t1 = std::chrono::steady_clock::now();

    if (pong.frame_type != FrameTypeV2::PONG) {
        err_out = "expected PONG frame in response to PING";
        return false;
    }
    if (pong.pipeline_id != pipeline_id || pong.pipeline_generation_id != generation_id) {
        err_out = "PONG pipeline_id or generation_id mismatch";
        return false;
    }

    const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();
    out_rtt_us = elapsed > 0 ? static_cast<uint64_t>(elapsed) : 0u;
    return true;
}

bool MtlsSocket::handle_ping_send_pong(const FrameHeaderV2& ping_header,
                                       std::string& err_out) {
    if (ping_header.frame_type != FrameTypeV2::PING) {
        err_out = "handle_ping_send_pong called with non-PING frame";
        return false;
    }
    FrameHeaderV2 pong = ping_header;
    pong.frame_type = FrameTypeV2::PONG;
    pong.entry_count = 0u;
    pong.body_len = 0u;
    return send_frame_v2(pong, {}, nullptr, 0u, err_out);
}

} // namespace gpumesh::net
