#include "gpumesh/daemon_grpc_client.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <utility>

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
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include <openssl/bio.h>
#include <openssl/crypto.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509_vfy.h>

#include <grpcpp/grpcpp.h>
#include "gpumesh_v2_control.grpc.pb.h"

namespace gpumesh::daemon {

namespace {

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kNativeInvalid = INVALID_SOCKET;

[[nodiscard]] bool ensure_winsock(std::string& err_out) {
    static std::once_flag flag;
    static bool ok = false;
    std::call_once(flag, []() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    });
    if (!ok) {
        err_out = "WSAStartup failed";
        return false;
    }
    return true;
}

void close_native_socket(NativeSocket s) noexcept {
    if (s != kNativeInvalid) {
        ::shutdown(s, SD_BOTH);
        ::closesocket(s);
    }
}

void set_socket_timeout(NativeSocket s, int timeout_ms) noexcept {
    const DWORD tv = static_cast<DWORD>(std::max(1, timeout_ms));
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}
#else
using NativeSocket = int;
constexpr NativeSocket kNativeInvalid = -1;

[[nodiscard]] bool ensure_winsock(std::string&) noexcept {
    return true;
}

void close_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
        ::close(s);
    }
}

void set_socket_timeout(NativeSocket s, int timeout_ms) noexcept {
    const int clamped = std::max(1, timeout_ms);
    timeval tv{};
    tv.tv_sec = clamped / 1000;
    tv.tv_usec = (clamped % 1000) * 1000;
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
#endif

struct BioDeleter {
    void operator()(BIO* b) const noexcept { BIO_free_all(b); }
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
struct X509Deleter {
    void operator()(X509* x) const noexcept { X509_free(x); }
};
struct X509StoreDeleter {
    void operator()(X509_STORE* st) const noexcept { X509_STORE_free(st); }
};
struct X509StoreCtxDeleter {
    void operator()(X509_STORE_CTX* ctx) const noexcept { X509_STORE_CTX_free(ctx); }
};
struct AddrInfoDeleter {
    void operator()(addrinfo* ai) const noexcept {
        if (ai != nullptr) {
            ::freeaddrinfo(ai);
        }
    }
};

using BioPtr = std::unique_ptr<BIO, BioDeleter>;
using SslCtxPtr = std::unique_ptr<SSL_CTX, SslCtxDeleter>;
using SslPtr = std::unique_ptr<SSL, SslDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using X509StorePtr = std::unique_ptr<X509_STORE, X509StoreDeleter>;
using X509StoreCtxPtr = std::unique_ptr<X509_STORE_CTX, X509StoreCtxDeleter>;
using AddrInfoPtr = std::unique_ptr<addrinfo, AddrInfoDeleter>;

[[nodiscard]] bool normalize_pin(std::string_view input, std::string& out) noexcept {
    if (input.size() != 64u) {
        return false;
    }
    out.clear();
    out.reserve(64u);
    for (char ch : input) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (!std::isxdigit(uch)) {
            return false;
        }
        out.push_back(static_cast<char>(std::tolower(uch)));
    }
    return true;
}

[[nodiscard]] bool x509_sha256_hex(X509* cert, std::string& hex_out) noexcept {
    if (cert == nullptr) {
        return false;
    }
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int digest_len = 0;
    if (X509_digest(cert, EVP_sha256(), digest.data(), &digest_len) != 1 || digest_len != 32u) {
        return false;
    }
    static constexpr char kHex[] = "0123456789abcdef";
    hex_out.resize(64u);
    for (std::size_t i = 0; i < 32u; ++i) {
        hex_out[i * 2u] = kHex[(digest[i] >> 4u) & 0x0Fu];
        hex_out[i * 2u + 1u] = kHex[digest[i] & 0x0Fu];
    }
    return true;
}

[[nodiscard]] std::string x509_to_pem(X509* cert) {
    BioPtr bio(BIO_new(BIO_s_mem()));
    if (!bio || PEM_write_bio_X509(bio.get(), cert) != 1) {
        return {};
    }
    BUF_MEM* mem = nullptr;
    BIO_get_mem_ptr(bio.get(), &mem);
    if (mem == nullptr || mem->data == nullptr || mem->length == 0u) {
        return {};
    }
    return std::string(mem->data, mem->length);
}

[[nodiscard]] std::string openssl_error_string() {
    const unsigned long err = ERR_get_error();
    if (err == 0ul) {
        return "unknown OpenSSL error";
    }
    char buf[256] = {};
    ERR_error_string_n(err, buf, sizeof(buf));
    return std::string(buf);
}

[[nodiscard]] bool is_ip_literal(const std::string& host) noexcept {
    struct in_addr v4{};
    struct in6_addr v6{};
    return ::inet_pton(AF_INET, host.c_str(), &v4) == 1 ||
           ::inet_pton(AF_INET6, host.c_str(), &v6) == 1;
}

[[nodiscard]] bool split_host_port(
    const std::string& raw,
    std::string& out_host,
    uint16_t& out_port,
    std::string& err_out) {
    std::string addr = raw;
    const std::size_t scheme_pos = addr.find("://");
    if (scheme_pos != std::string::npos) {
        addr = addr.substr(scheme_pos + 3u);
    }
    const std::size_t slash_pos = addr.find('/');
    if (slash_pos != std::string::npos) {
        addr = addr.substr(0u, slash_pos);
    }
    if (addr.empty()) {
        err_out = "coordinator address must not be empty";
        return false;
    }
    std::string port_str;
    if (addr.front() == '[') {
        const std::size_t close_br = addr.find(']');
        if (close_br == std::string::npos || close_br + 2u >= addr.size() || addr[close_br + 1u] != ':') {
            err_out = "invalid bracketed host:port: " + raw;
            return false;
        }
        out_host = addr.substr(1u, close_br - 1u);
        port_str = addr.substr(close_br + 2u);
    } else {
        const std::size_t colon = addr.rfind(':');
        if (colon == std::string::npos || colon == 0u || colon + 1u >= addr.size()) {
            err_out = "expected <host:port>: " + raw;
            return false;
        }
        out_host = addr.substr(0u, colon);
        port_str = addr.substr(colon + 1u);
    }
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(port_str.c_str(), &end, 10);
    if (end != port_str.c_str() + port_str.size() || parsed == 0ul || parsed > 65535ul) {
        err_out = "invalid port: " + port_str;
        return false;
    }
    out_port = static_cast<uint16_t>(parsed);
    return true;
}

[[nodiscard]] std::string format_target(const std::string& host, uint16_t port) {
    if (host.find(':') != std::string::npos) {
        return "[" + host + "]:" + std::to_string(port);
    }
    return host + ":" + std::to_string(port);
}

[[nodiscard]] std::string format_unix_ms_iso(uint64_t unix_ms) {
    const std::time_t secs = static_cast<std::time_t>(unix_ms / 1000u);
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &secs);
#else
    gmtime_r(&secs, &utc);
#endif
    char buf[32] = {};
    std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc);
    return std::string(buf);
}

[[nodiscard]] gpumesh::control::v2::FinishReason to_proto_finish_reason(IpcFinishReason reason) noexcept {
    switch (reason) {
    case IpcFinishReason::NONE:
        return gpumesh::control::v2::FINISH_REASON_NONE;
    case IpcFinishReason::STOP_EOS:
        return gpumesh::control::v2::FINISH_REASON_STOP_EOS;
    case IpcFinishReason::STOP_MAX_TOKENS:
        return gpumesh::control::v2::FINISH_REASON_STOP_MAX_TOKENS;
    case IpcFinishReason::STOP_SEQUENCE:
        return gpumesh::control::v2::FINISH_REASON_STOP_SEQUENCE;
    case IpcFinishReason::CANCELLED:
        return gpumesh::control::v2::FINISH_REASON_CANCELLED;
    case IpcFinishReason::FINISH_ERROR:
        return gpumesh::control::v2::FINISH_REASON_ERROR;
    case IpcFinishReason::UNSPECIFIED:
    default:
        return gpumesh::control::v2::FINISH_REASON_UNSPECIFIED;
    }
}

[[nodiscard]] std::string grpc_status_str(const grpc::Status& status) {
    return "gRPC error " + std::to_string(static_cast<int>(status.error_code())) +
           ": " + status.error_message();
}

} // namespace

bool fetch_pinned_ca_cert_pem(
    const std::string& host,
    uint16_t port,
    const std::string& expected_ca_pin_sha256,
    std::string& out_ca_pem,
    std::string& err_out,
    int timeout_ms) {
    out_ca_pem.clear();
    err_out.clear();

    std::string normalized_pin;
    if (!normalize_pin(expected_ca_pin_sha256, normalized_pin)) {
        err_out = "ca_pin must be a 64-character hex SHA-256 fingerprint";
        return false;
    }
    if (!ensure_winsock(err_out)) {
        return false;
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    addrinfo* raw_res = nullptr;
    const std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &raw_res) != 0 || raw_res == nullptr) {
        err_out = "failed to resolve host '" + host + ":" + port_str + "'";
        return false;
    }
    AddrInfoPtr res(raw_res);

    NativeSocket sock = kNativeInvalid;
    for (addrinfo* rp = res.get(); rp != nullptr; rp = rp->ai_next) {
        sock = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (sock == kNativeInvalid) {
            continue;
        }
        set_socket_timeout(sock, timeout_ms);
#ifdef _WIN32
        const int addrlen = static_cast<int>(rp->ai_addrlen);
#else
        const socklen_t addrlen = rp->ai_addrlen;
#endif
        if (::connect(sock, rp->ai_addr, addrlen) == 0) {
            break;
        }
        close_native_socket(sock);
        sock = kNativeInvalid;
    }
    if (sock == kNativeInvalid) {
        err_out = "failed to connect to TLS endpoint " + host + ":" + port_str;
        return false;
    }

    SslCtxPtr ctx(SSL_CTX_new(TLS_client_method()));
    if (!ctx) {
        close_native_socket(sock);
        err_out = "SSL_CTX_new failed: " + openssl_error_string();
        return false;
    }
    SSL_CTX_set_min_proto_version(ctx.get(), TLS1_3_VERSION);
    SSL_CTX_set_max_proto_version(ctx.get(), TLS1_3_VERSION);
    // Verification is performed explicitly below against the pinned CA SHA-256.
    SSL_CTX_set_verify(ctx.get(), SSL_VERIFY_NONE, nullptr);

    SslPtr ssl(SSL_new(ctx.get()));
    if (!ssl) {
        close_native_socket(sock);
        err_out = "SSL_new failed: " + openssl_error_string();
        return false;
    }
    if (!is_ip_literal(host)) {
        SSL_set_tlsext_host_name(ssl.get(), host.c_str());
    }
    SSL_set_fd(ssl.get(), static_cast<int>(sock));
    if (SSL_connect(ssl.get()) != 1) {
        err_out = "TLS 1.3 handshake failed during CA pin fetch: " + openssl_error_string();
        close_native_socket(sock);
        return false;
    }

    X509Ptr leaf(SSL_get1_peer_certificate(ssl.get()));
    if (!leaf) {
        err_out = "TLS server did not present a certificate";
        SSL_shutdown(ssl.get());
        close_native_socket(sock);
        return false;
    }

    X509* matched_ca = nullptr;
    std::string leaf_fp;
    if (x509_sha256_hex(leaf.get(), leaf_fp) && leaf_fp.size() == 64u &&
        CRYPTO_memcmp(leaf_fp.data(), normalized_pin.data(), 64u) == 0) {
        matched_ca = leaf.get();
    }

    STACK_OF(X509)* chain = SSL_get_peer_cert_chain(ssl.get());
    if (matched_ca == nullptr && chain != nullptr) {
        const int count = sk_X509_num(chain);
        for (int i = 0; i < count; ++i) {
            X509* cert = sk_X509_value(chain, i);
            std::string fp;
            if (x509_sha256_hex(cert, fp) && fp.size() == 64u &&
                CRYPTO_memcmp(fp.data(), normalized_pin.data(), 64u) == 0) {
                matched_ca = cert;
                break;
            }
        }
    }

    if (matched_ca == nullptr) {
        err_out = "TLS server certificate chain does not match pinned CA fingerprint";
        SSL_shutdown(ssl.get());
        close_native_socket(sock);
        return false;
    }

    X509StorePtr store(X509_STORE_new());
    X509StoreCtxPtr verify_ctx(X509_STORE_CTX_new());
    if (!store || !verify_ctx ||
        X509_STORE_add_cert(store.get(), matched_ca) != 1 ||
        X509_STORE_CTX_init(verify_ctx.get(), store.get(), leaf.get(), chain) != 1 ||
        X509_verify_cert(verify_ctx.get()) != 1) {
        err_out = "TLS server certificate failed verification against pinned CA";
        SSL_shutdown(ssl.get());
        close_native_socket(sock);
        return false;
    }

    out_ca_pem = x509_to_pem(matched_ca);
    SSL_shutdown(ssl.get());
    close_native_socket(sock);

    if (out_ca_pem.empty()) {
        err_out = "failed to PEM-encode verified CA certificate";
        return false;
    }
    return true;
}

bool enroll_via_grpc(
    const EnrollOptions& opts,
    EnrollOutcome& out,
    std::string& err_out) {
    out = EnrollOutcome{};
    err_out.clear();

    if (opts.token.empty()) {
        err_out = "enrollment token must not be empty";
        return false;
    }
    if (opts.node_name.empty()) {
        err_out = "node_name must not be empty";
        return false;
    }
    if (opts.platform.empty()) {
        err_out = "platform must not be empty";
        return false;
    }
    if (opts.identity_dir.empty()) {
        err_out = "identity_dir must not be empty";
        return false;
    }

    std::string host;
    uint16_t port = 0u;
    if (!split_host_port(opts.coordinator_address, host, port, err_out)) {
        return false;
    }

    std::string ca_pem;
    if (!fetch_pinned_ca_cert_pem(host, port, opts.ca_fingerprint_sha256, ca_pem, err_out)) {
        return false;
    }

    NodeCsrBundle csr{};
    try {
        csr = generate_ecdsa_p256_csr(
            opts.node_name,
            opts.spiffe_or_cn.empty() ? opts.node_name : opts.spiffe_or_cn);
    } catch (const std::exception& ex) {
        err_out = std::string("failed to generate CSR: ") + ex.what();
        return false;
    }

    grpc::SslCredentialsOptions ssl_opts{};
    ssl_opts.pem_root_certs = ca_pem;
    auto channel = grpc::CreateChannel(format_target(host, port), grpc::SslCredentials(ssl_opts));
    auto stub = gpumesh::control::v2::NodeEnrollment::NewStub(channel);

    gpumesh::control::v2::EnrollRequest req;
    req.set_enrollment_token(opts.token);
    req.set_node_name(opts.node_name);
    req.set_platform(opts.platform);
    req.set_csr_pem(csr.csr_pem);
    req.set_pinned_ca_sha256(opts.ca_fingerprint_sha256);
    req.set_daemon_version("2.1.0");

    gpumesh::control::v2::EnrollResponse resp;
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(15));

    const grpc::Status status = stub->Enroll(&ctx, req, &resp);
    if (!status.ok()) {
        err_out = "NodeEnrollment.Enroll failed: " + grpc_status_str(status);
        return false;
    }
    if (!resp.accepted()) {
        err_out = "NodeEnrollment.Enroll rejected (" + resp.error().code() + "): " +
                  resp.error().message();
        return false;
    }

    const std::string resp_ca_pem = resp.ca_certificate_pem();
    if (!verify_ca_pin(resp_ca_pem, opts.ca_fingerprint_sha256)) {
        err_out = "enrolled CA certificate does not match pinned SHA-256 fingerprint";
        return false;
    }

    if (!save_identity_files(
            opts.identity_dir,
            csr.private_key_pem,
            resp.client_certificate_pem(),
            resp_ca_pem,
            err_out)) {
        return false;
    }

    out.node_id = resp.node_id();
    out.serial = resp.certificate_serial();
    out.expires_at_utc = format_unix_ms_iso(resp.not_after_unix_ms());
    out.ca_fingerprint_sha256 = cert_sha256_fingerprint_hex(resp_ca_pem);
    out.identity_dir = opts.identity_dir;
    return true;
}

struct DaemonGrpcControlClient::Impl {
    explicit Impl(GrpcControlCallbacks cbs) : callbacks(std::move(cbs)) {}

    GrpcControlCallbacks callbacks{};
    std::shared_ptr<grpc::Channel> channel{};
    std::unique_ptr<gpumesh::control::v2::NodeControl::Stub> stub{};

    std::unique_ptr<grpc::ClientContext> control_ctx{};
    std::unique_ptr<grpc::ClientReaderWriter<
        gpumesh::control::v2::NodeMessage,
        gpumesh::control::v2::CoordinatorMessage>> control_stream{};
    std::mutex control_write_mutex{};
    std::thread control_reader{};

    std::unique_ptr<grpc::ClientContext> tokens_ctx{};
    std::unique_ptr<grpc::ClientReaderWriter<
        gpumesh::control::v2::TokenEvent,
        gpumesh::control::v2::TokenAck>> tokens_stream{};
    std::mutex tokens_write_mutex{};
    std::thread tokens_reader{};

    std::atomic<bool> connected{false};

    void run_control_reader() {
        gpumesh::control::v2::CoordinatorMessage msg;
        while (control_stream && control_stream->Read(&msg)) {
            if (msg.has_registered() && callbacks.on_registered) {
                callbacks.on_registered(
                    msg.registered().node_id(),
                    msg.registered().heartbeat_ms(),
                    msg.registered().lease_ms());
            } else if (msg.has_drain() && callbacks.on_drain) {
                GrpcDrainCommand cmd{};
                cmd.command_id = msg.command_id();
                cmd.deadline_ms = msg.drain().deadline_ms();
                cmd.force = msg.drain().force();
                cmd.reason = msg.drain().reason();
                callbacks.on_drain(cmd);
            } else if (msg.has_revocation_list() && callbacks.on_revocation_list) {
                GrpcRevocationCommand cmd{};
                cmd.command_id = msg.command_id();
                cmd.issued_at_unix_ms = msg.revocation_list().issued_at_unix_ms();
                for (const auto& s : msg.revocation_list().revoked_serials()) {
                    cmd.revoked_serials.push_back(s);
                }
                callbacks.on_revocation_list(cmd);
            }
        }
        if (connected.load(std::memory_order_acquire) && callbacks.on_stream_error) {
            callbacks.on_stream_error("control", "Control stream closed by coordinator");
        }
    }

    void run_tokens_reader() {
        gpumesh::control::v2::TokenAck ack;
        while (tokens_stream && tokens_stream->Read(&ack)) {
            if (callbacks.on_token_ack) {
                callbacks.on_token_ack(
                    ack.session_id(),
                    ack.pipeline_generation_id(),
                    ack.committed_through_index());
            }
        }
        if (connected.load(std::memory_order_acquire) && callbacks.on_stream_error) {
            callbacks.on_stream_error("tokens", "Tokens stream closed by coordinator");
        }
    }
};

DaemonGrpcControlClient::DaemonGrpcControlClient(GrpcControlCallbacks callbacks)
    : impl_(std::make_unique<Impl>(std::move(callbacks))) {}

DaemonGrpcControlClient::~DaemonGrpcControlClient() {
    close();
}

bool DaemonGrpcControlClient::connect(
    const std::string& host,
    uint16_t port,
    const NodeIdentityFiles& identity,
    const std::string& ca_pin,
    std::string& err_out) {
    close();
    err_out.clear();

    if (!ca_pin.empty() && !verify_ca_pin(identity.ca_certificate_pem, ca_pin)) {
        err_out = "identity ca.crt.pem does not match provided ca_pin";
        return false;
    }

    grpc::SslCredentialsOptions ssl_opts{};
    ssl_opts.pem_root_certs = identity.ca_certificate_pem;
    ssl_opts.pem_private_key = identity.private_key_pem;
    ssl_opts.pem_cert_chain = identity.certificate_pem;

    impl_->channel = grpc::CreateChannel(format_target(host, port), grpc::SslCredentials(ssl_opts));
    if (!impl_->channel->WaitForConnected(
            std::chrono::system_clock::now() + std::chrono::seconds(10))) {
        err_out = "failed to establish mTLS gRPC connection to " + format_target(host, port);
        impl_->channel.reset();
        return false;
    }

    impl_->stub = gpumesh::control::v2::NodeControl::NewStub(impl_->channel);
    impl_->control_ctx = std::make_unique<grpc::ClientContext>();
    impl_->control_stream = impl_->stub->Control(impl_->control_ctx.get());
    if (!impl_->control_stream) {
        err_out = "failed to open NodeControl.Control gRPC stream";
        close();
        return false;
    }

    impl_->tokens_ctx = std::make_unique<grpc::ClientContext>();
    impl_->tokens_stream = impl_->stub->Tokens(impl_->tokens_ctx.get());
    if (!impl_->tokens_stream) {
        err_out = "failed to open NodeControl.Tokens gRPC stream";
        close();
        return false;
    }

    impl_->connected.store(true, std::memory_order_release);
    impl_->control_reader = std::thread([this]() { impl_->run_control_reader(); });
    impl_->tokens_reader = std::thread([this]() { impl_->run_tokens_reader(); });
    return true;
}

bool DaemonGrpcControlClient::send_register(
    const ControlRegisterMessage& msg,
    std::string& err_out) {
    if (!is_connected()) {
        err_out = "gRPC control client is not connected";
        return false;
    }
    gpumesh::control::v2::NodeMessage frame;
    frame.set_node_id(msg.node_id);
    frame.set_timestamp_unix_ms(msg.timestamp_unix_ms);

    auto* reg = frame.mutable_register_();
    reg->set_node_name(msg.node_name);
    reg->set_platform(msg.platform);
    reg->set_data_advertise_host(msg.data_advertise_host);

    auto* caps = reg->mutable_capabilities();
    caps->set_os(msg.platform);
    caps->set_cpu_cores(msg.cpu_cores);
    caps->set_ram_total_bytes(msg.ram_total_bytes);
    caps->set_compute_backend(msg.compute_backend);
    caps->set_vram_total_bytes(msg.vram_total_bytes);
    caps->set_max_concurrent_sessions(msg.max_concurrent_sessions);

    auto* vers = reg->mutable_protocol_versions();
    vers->set_daemon_version(msg.daemon_version);
    vers->set_engine_version(msg.engine_version);
    vers->set_ipc_version(msg.ipc_version);
    vers->set_control_version(msg.control_version);
    vers->set_gpms_version(msg.gpms_version);

    std::lock_guard<std::mutex> lock(impl_->control_write_mutex);
    if (!impl_->control_stream || !impl_->control_stream->Write(frame)) {
        err_out = "failed to write Register frame to gRPC Control stream";
        return false;
    }
    return true;
}

bool DaemonGrpcControlClient::send_heartbeat(
    const ControlHeartbeatMessage& msg,
    std::string& err_out) {
    if (!is_connected()) {
        err_out = "gRPC control client is not connected";
        return false;
    }
    gpumesh::control::v2::NodeMessage frame;
    frame.set_node_id(msg.node_id);
    frame.set_timestamp_unix_ms(msg.timestamp_unix_ms);

    auto* hb = frame.mutable_heartbeat();
    hb->set_seq(msg.seq);
    auto* res = hb->mutable_resources();
    res->set_cpu_utilization_pct(msg.cpu_utilization_pct);
    res->set_ram_used_bytes(msg.ram_used_bytes);
    res->set_gpu_utilization_pct(msg.gpu_utilization_pct);
    res->set_vram_used_bytes(msg.vram_used_bytes);

    if (!msg.worker_id.empty()) {
        auto* ws = hb->add_worker_status();
        ws->set_worker_id(msg.worker_id);
        ws->set_pipeline_id(msg.pipeline_id);
        ws->set_pipeline_generation_id(msg.pipeline_generation_id);
        ws->set_active_sessions(msg.active_sessions);
        ws->set_queue_depth(msg.queue_depth);
        ws->set_kv_used_bytes(msg.kv_used_bytes);
        ws->set_restart_count(msg.restart_count);
        ws->set_quarantined(msg.quarantined);
    }

    std::lock_guard<std::mutex> lock(impl_->control_write_mutex);
    if (!impl_->control_stream || !impl_->control_stream->Write(frame)) {
        err_out = "failed to write Heartbeat frame to gRPC Control stream";
        return false;
    }
    return true;
}

bool DaemonGrpcControlClient::send_stage_failure(
    const ControlStageFailureMessage& msg,
    std::string& err_out) {
    if (!is_connected()) {
        err_out = "gRPC control client is not connected";
        return false;
    }
    gpumesh::control::v2::NodeMessage frame;
    frame.set_node_id(msg.node_id);
    frame.set_timestamp_unix_ms(msg.timestamp_unix_ms);

    auto* sf = frame.mutable_stage_failure();
    sf->set_pipeline_id(msg.pipeline_id);
    sf->set_pipeline_generation_id(msg.pipeline_generation_id);
    sf->set_stage_index(msg.stage_index);
    sf->set_reason(msg.reason);
    sf->set_exit_code(msg.exit_code);
    sf->set_detail(msg.detail);
    for (const auto& sid : msg.affected_session_ids) {
        sf->add_affected_session_ids(sid);
    }

    std::lock_guard<std::mutex> lock(impl_->control_write_mutex);
    if (!impl_->control_stream || !impl_->control_stream->Write(frame)) {
        err_out = "failed to write StageFailure frame to gRPC Control stream";
        return false;
    }
    return true;
}

bool DaemonGrpcControlClient::send_token_event(
    const ControlTokenEventMessage& msg,
    std::string& err_out) {
    if (!is_connected()) {
        err_out = "gRPC control client is not connected";
        return false;
    }
    gpumesh::control::v2::TokenEvent ev;
    ev.set_session_id(msg.session_id);
    ev.set_turn_id(msg.turn_id);
    ev.set_pipeline_generation_id(msg.pipeline_generation_id);
    ev.set_token_index(msg.token_index);
    ev.set_token_id(msg.token_id);
    ev.set_finish_reason(to_proto_finish_reason(msg.finish_reason));
    ev.set_timestamp_unix_ms(msg.timestamp_unix_ms);

    std::lock_guard<std::mutex> lock(impl_->tokens_write_mutex);
    if (!impl_->tokens_stream || !impl_->tokens_stream->Write(ev)) {
        err_out = "failed to write TokenEvent frame to gRPC Tokens stream";
        return false;
    }
    return true;
}

bool DaemonGrpcControlClient::send_leaving(
    const ControlLeavingMessage& msg,
    std::string& err_out) {
    if (!is_connected()) {
        err_out = "gRPC control client is not connected";
        return false;
    }
    gpumesh::control::v2::NodeMessage frame;
    frame.set_node_id(msg.node_id);
    frame.set_timestamp_unix_ms(msg.timestamp_unix_ms);
    auto* lv = frame.mutable_leaving();
    lv->set_deadline_ms(msg.deadline_ms);
    lv->set_reason(msg.reason);

    std::lock_guard<std::mutex> lock(impl_->control_write_mutex);
    if (!impl_->control_stream || !impl_->control_stream->Write(frame)) {
        err_out = "failed to write Leaving frame to gRPC Control stream";
        return false;
    }
    return true;
}

bool DaemonGrpcControlClient::renew_certificate(
    const std::string& node_id,
    const std::string& current_serial,
    const std::string& csr_pem,
    std::string& out_client_cert_pem,
    std::string& out_ca_cert_pem,
    std::string& out_serial,
    uint64_t& out_not_after_unix_ms,
    std::string& err_out) {
    if (!impl_->stub) {
        err_out = "gRPC control client is not connected";
        return false;
    }
    gpumesh::control::v2::RenewRequest req;
    req.set_node_id(node_id);
    req.set_current_serial(current_serial);
    req.set_csr_pem(csr_pem);

    gpumesh::control::v2::RenewResponse resp;
    grpc::ClientContext ctx;
    ctx.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(15));
    const grpc::Status status = impl_->stub->RenewCertificate(&ctx, req, &resp);
    if (!status.ok()) {
        err_out = "RenewCertificate failed: " + grpc_status_str(status);
        return false;
    }
    if (!resp.accepted()) {
        err_out = "RenewCertificate rejected (" + resp.error().code() + "): " +
                  resp.error().message();
        return false;
    }
    out_client_cert_pem = resp.client_certificate_pem();
    out_ca_cert_pem = resp.ca_certificate_pem();
    out_serial = resp.certificate_serial();
    out_not_after_unix_ms = resp.not_after_unix_ms();
    return true;
}

void DaemonGrpcControlClient::close() noexcept {
    if (!impl_) {
        return;
    }
    impl_->connected.store(false, std::memory_order_release);
    if (impl_->control_stream) {
        std::lock_guard<std::mutex> lock(impl_->control_write_mutex);
        impl_->control_stream->WritesDone();
    }
    if (impl_->tokens_stream) {
        std::lock_guard<std::mutex> lock(impl_->tokens_write_mutex);
        impl_->tokens_stream->WritesDone();
    }
    if (impl_->control_ctx) {
        impl_->control_ctx->TryCancel();
    }
    if (impl_->tokens_ctx) {
        impl_->tokens_ctx->TryCancel();
    }
    if (impl_->control_reader.joinable()) {
        impl_->control_reader.join();
    }
    if (impl_->tokens_reader.joinable()) {
        impl_->tokens_reader.join();
    }
    impl_->control_stream.reset();
    impl_->control_ctx.reset();
    impl_->tokens_stream.reset();
    impl_->tokens_ctx.reset();
    impl_->stub.reset();
    impl_->channel.reset();
}

bool DaemonGrpcControlClient::is_connected() const noexcept {
    return impl_ && impl_->connected.load(std::memory_order_acquire);
}

} // namespace gpumesh::daemon
