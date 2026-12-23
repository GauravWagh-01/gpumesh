#include "gpumesh/daemon_enrollment.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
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
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509_vfy.h>

#include "gpumesh/node_identity.hpp"

namespace gpumesh::daemon {

namespace {

inline constexpr std::size_t kMaxHttpHeaderBytes = 64u * 1024u;
inline constexpr std::size_t kMaxHttpBodyBytes = 4u * 1024u * 1024u;
inline constexpr int kSocketTimeoutMs = 15000;

class JsonCursor {
public:
    explicit JsonCursor(std::string_view input) noexcept : input_(input) {}

    void skip_ws() noexcept {
        while (pos_ < input_.size()) {
            const unsigned char ch = static_cast<unsigned char>(input_[pos_]);
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
                ++pos_;
            } else {
                break;
            }
        }
    }

    [[nodiscard]] bool at_end() const noexcept { return pos_ >= input_.size(); }

    [[nodiscard]] char peek() const noexcept {
        return at_end() ? '\0' : input_[pos_];
    }

    [[nodiscard]] bool consume(char expected) noexcept {
        skip_ws();
        if (pos_ < input_.size() && input_[pos_] == expected) {
            ++pos_;
            return true;
        }
        return false;
    }

    [[nodiscard]] bool parse_string(std::string& out, std::string& err_out) {
        skip_ws();
        if (at_end() || input_[pos_] != '"') {
            err_out = "expected JSON string";
            return false;
        }
        ++pos_;
        std::string result;
        while (pos_ < input_.size()) {
            const char ch = input_[pos_++];
            if (ch == '"') {
                out = std::move(result);
                return true;
            }
            if (static_cast<unsigned char>(ch) < 0x20u) {
                err_out = "unescaped control character in JSON string";
                return false;
            }
            if (ch != '\\') {
                result.push_back(ch);
                continue;
            }
            if (at_end()) {
                err_out = "unterminated escape in JSON string";
                return false;
            }
            const char esc = input_[pos_++];
            switch (esc) {
            case '"':
                result.push_back('"');
                break;
            case '\\':
                result.push_back('\\');
                break;
            case '/':
                result.push_back('/');
                break;
            case 'b':
                result.push_back('\b');
                break;
            case 'f':
                result.push_back('\f');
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
            case 'u': {
                if (pos_ + 4u > input_.size()) {
                    err_out = "incomplete \\uXXXX escape in JSON string";
                    return false;
                }
                uint32_t cp = 0u;
                for (std::size_t i = 0; i < 4u; ++i) {
                    const char h = input_[pos_++];
                    cp <<= 4u;
                    if (h >= '0' && h <= '9') {
                        cp |= static_cast<uint32_t>(h - '0');
                    } else if (h >= 'a' && h <= 'f') {
                        cp |= static_cast<uint32_t>(h - 'a' + 10);
                    } else if (h >= 'A' && h <= 'F') {
                        cp |= static_cast<uint32_t>(h - 'A' + 10);
                    } else {
                        err_out = "invalid hex digit in \\uXXXX escape";
                        return false;
                    }
                }
                if (cp < 0x80u) {
                    result.push_back(static_cast<char>(cp));
                } else if (cp < 0x800u) {
                    result.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                    result.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                } else {
                    result.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                    result.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                    result.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                }
                break;
            }
            default:
                err_out = "invalid escape sequence in JSON string";
                return false;
            }
        }
        err_out = "unterminated JSON string";
        return false;
    }

    [[nodiscard]] bool skip_null_if_present() noexcept {
        skip_ws();
        if (input_.substr(pos_, 4u) == "null") {
            pos_ += 4u;
            return true;
        }
        return false;
    }

    [[nodiscard]] bool skip_value(std::string& err_out, int depth = 0) {
        if (depth > 32) {
            err_out = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (at_end()) {
            err_out = "unexpected end of JSON value";
            return false;
        }
        const char ch = peek();
        if (ch == '"') {
            std::string ignored;
            return parse_string(ignored, err_out);
        }
        if (ch == '{') {
            ++pos_;
            if (consume('}')) {
                return true;
            }
            while (true) {
                std::string key;
                if (!parse_string(key, err_out)) {
                    return false;
                }
                if (!consume(':')) {
                    err_out = "expected ':' in nested JSON object";
                    return false;
                }
                if (!skip_value(err_out, depth + 1)) {
                    return false;
                }
                if (consume('}')) {
                    return true;
                }
                if (!consume(',')) {
                    err_out = "expected ',' or '}' in nested JSON object";
                    return false;
                }
            }
        }
        if (ch == '[') {
            ++pos_;
            if (consume(']')) {
                return true;
            }
            while (true) {
                if (!skip_value(err_out, depth + 1)) {
                    return false;
                }
                if (consume(']')) {
                    return true;
                }
                if (!consume(',')) {
                    err_out = "expected ',' or ']' in JSON array";
                    return false;
                }
            }
        }
        if (input_.substr(pos_, 4u) == "true") {
            pos_ += 4u;
            return true;
        }
        if (input_.substr(pos_, 5u) == "false") {
            pos_ += 5u;
            return true;
        }
        if (input_.substr(pos_, 4u) == "null") {
            pos_ += 4u;
            return true;
        }
        if (ch == '-' || std::isdigit(static_cast<unsigned char>(ch))) {
            if (input_[pos_] == '-') {
                ++pos_;
            }
            if (at_end() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
                err_out = "invalid JSON number";
                return false;
            }
            while (pos_ < input_.size()) {
                const char nc = input_[pos_];
                if (std::isdigit(static_cast<unsigned char>(nc)) || nc == '.' ||
                    nc == 'e' || nc == 'E' || nc == '+' || nc == '-') {
                    ++pos_;
                } else {
                    break;
                }
            }
            return true;
        }
        err_out = "unexpected token in JSON value";
        return false;
    }

private:
    std::string_view input_;
    std::size_t pos_ = 0u;
};

void append_json_escaped(std::string& out, std::string_view value) {
    static constexpr char kHex[] = "0123456789abcdef";
    out.push_back('"');
    for (char ch : value) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        switch (ch) {
        case '"':
            out.append("\\\"");
            break;
        case '\\':
            out.append("\\\\");
            break;
        case '\b':
            out.append("\\b");
            break;
        case '\f':
            out.append("\\f");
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
            if (uch < 0x20u) {
                out.append("\\u00");
                out.push_back(kHex[(uch >> 4u) & 0x0Fu]);
                out.push_back(kHex[uch & 0x0Fu]);
            } else {
                out.push_back(ch);
            }
            break;
        }
    }
    out.push_back('"');
}

[[nodiscard]] std::string build_enroll_request_json(
    std::string_view token,
    std::string_view csr_pem,
    std::string_view node_name,
    std::string_view platform,
    std::string_view ca_fingerprint_sha256) {
    std::string json;
    json.reserve(token.size() + csr_pem.size() + node_name.size() +
                 platform.size() + ca_fingerprint_sha256.size() + 128u);
    json.append("{\"token\":");
    append_json_escaped(json, token);
    json.append(",\"csrPem\":");
    append_json_escaped(json, csr_pem);
    json.append(",\"nodeName\":");
    append_json_escaped(json, node_name);
    json.append(",\"platform\":");
    append_json_escaped(json, platform);
    json.append(",\"caFingerprintSha256\":");
    append_json_escaped(json, ca_fingerprint_sha256);
    json.push_back('}');
    return json;
}

[[nodiscard]] std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1u);
    }
    return sv;
}

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

[[nodiscard]] bool normalize_sha256_hex(
    std::string_view input,
    std::string& normalized_out) noexcept {
    if (input.size() != 64u) {
        return false;
    }
    normalized_out.clear();
    normalized_out.reserve(64u);
    for (char ch : input) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (!std::isxdigit(uch)) {
            return false;
        }
        normalized_out.push_back(static_cast<char>(std::tolower(uch)));
    }
    return true;
}

struct ParsedEndpoint {
    std::string host{};
    std::string port{};
    std::string request_target{};
    std::string host_header{};
    bool use_tls = false;
};

[[nodiscard]] bool parse_coordinator_endpoint(
    std::string_view address,
    bool force_tls,
    ParsedEndpoint& out,
    std::string& err_out) {
    err_out.clear();
    std::string_view sv = trim_ascii(address);
    if (sv.empty()) {
        err_out = "coordinator_address must not be empty";
        return false;
    }

    bool use_tls = force_tls;
    std::string default_port;

    const std::size_t scheme_pos = sv.find("://");
    if (scheme_pos != std::string_view::npos) {
        const std::string scheme = to_lower_ascii(sv.substr(0u, scheme_pos));
        sv.remove_prefix(scheme_pos + 3u);
        if (scheme == "http") {
            default_port = "80";
        } else if (scheme == "https") {
            use_tls = true;
            default_port = "443";
        } else {
            err_out = "unsupported URL scheme in coordinator_address: " + scheme;
            return false;
        }
    }

    std::string_view authority = sv;
    std::string base_path;
    const std::size_t slash_pos = sv.find('/');
    if (slash_pos != std::string_view::npos) {
        authority = sv.substr(0u, slash_pos);
        std::string_view path_sv = sv.substr(slash_pos);
        if (path_sv.find('?') != std::string_view::npos ||
            path_sv.find('#') != std::string_view::npos) {
            err_out = "coordinator_address must not contain query or fragment";
            return false;
        }
        while (!path_sv.empty() && path_sv.back() == '/') {
            path_sv.remove_suffix(1u);
        }
        base_path.assign(path_sv);
    }

    if (authority.empty()) {
        err_out = "missing host in coordinator_address";
        return false;
    }

    std::string host;
    std::string port;
    if (authority.front() == '[') {
        const std::size_t close_bracket = authority.find(']');
        if (close_bracket == std::string_view::npos || close_bracket == 1u) {
            err_out = "invalid bracketed IPv6 host in coordinator_address";
            return false;
        }
        host.assign(authority.substr(1u, close_bracket - 1u));
        const std::string_view rest = authority.substr(close_bracket + 1u);
        if (rest.empty()) {
            port = default_port;
        } else if (rest.front() == ':') {
            port.assign(rest.substr(1u));
        } else {
            err_out = "unexpected characters after ']' in coordinator_address";
            return false;
        }
    } else {
        const std::size_t first_colon = authority.find(':');
        const std::size_t last_colon = authority.rfind(':');
        if (first_colon != last_colon) {
            err_out = "unbracketed IPv6 literal must be wrapped in []";
            return false;
        }
        if (first_colon == std::string_view::npos) {
            host.assign(authority);
            port = default_port;
        } else {
            host.assign(authority.substr(0u, first_colon));
            port.assign(authority.substr(first_colon + 1u));
        }
    }

    if (host.empty()) {
        err_out = "empty host in coordinator_address";
        return false;
    }
    for (char ch : host) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (std::isspace(uch) || uch < 0x20u) {
            err_out = "invalid whitespace/control character in host";
            return false;
        }
    }

    if (port.empty()) {
        err_out = "missing port in coordinator_address";
        return false;
    }
    unsigned long port_num = 0ul;
    for (char ch : port) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) {
            err_out = "invalid port in coordinator_address: " + port;
            return false;
        }
        port_num = port_num * 10ul + static_cast<unsigned long>(ch - '0');
        if (port_num > 65535ul) {
            err_out = "port out of range in coordinator_address: " + port;
            return false;
        }
    }
    if (port_num == 0ul) {
        err_out = "port must be in 1..65535";
        return false;
    }

    ParsedEndpoint parsed{};
    parsed.host = std::move(host);
    parsed.port = std::move(port);
    parsed.request_target = base_path + "/api/v1/nodes/enroll";
    const bool is_ipv6 = (parsed.host.find(':') != std::string::npos);
    parsed.host_header = is_ipv6
        ? ("[" + parsed.host + "]:" + parsed.port)
        : (parsed.host + ":" + parsed.port);
    parsed.use_tls = use_tls;

    out = std::move(parsed);
    return true;
}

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

[[nodiscard]] std::string last_socket_error_str() {
    return "WSA error " + std::to_string(::WSAGetLastError());
}

void set_socket_timeouts(NativeSocket s, int timeout_ms) noexcept {
    const DWORD tv = static_cast<DWORD>(timeout_ms);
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
    if (s != kNativeInvalid) {
        ::shutdown(s, SHUT_RDWR);
        ::close(s);
    }
}

[[nodiscard]] std::string last_socket_error_str() {
    return std::string(std::strerror(errno));
}

void set_socket_timeouts(NativeSocket s, int timeout_ms) noexcept {
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}
#endif

class SocketGuard {
public:
    SocketGuard() = default;
    explicit SocketGuard(NativeSocket s) noexcept : sock_(s) {}
    ~SocketGuard() { reset(); }

    SocketGuard(const SocketGuard&) = delete;
    SocketGuard& operator=(const SocketGuard&) = delete;

    void reset(NativeSocket s = kNativeInvalid) noexcept {
        if (sock_ != kNativeInvalid) {
            close_native_socket(sock_);
        }
        sock_ = s;
    }

    [[nodiscard]] NativeSocket release() noexcept {
        const NativeSocket s = sock_;
        sock_ = kNativeInvalid;
        return s;
    }

    [[nodiscard]] NativeSocket get() const noexcept { return sock_; }
    [[nodiscard]] bool valid() const noexcept { return sock_ != kNativeInvalid; }

private:
    NativeSocket sock_ = kNativeInvalid;
};

struct AddrInfoDeleter {
    void operator()(addrinfo* ai) const noexcept {
        if (ai != nullptr) {
            ::freeaddrinfo(ai);
        }
    }
};
using AddrInfoPtr = std::unique_ptr<addrinfo, AddrInfoDeleter>;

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

using SslCtxPtr = std::unique_ptr<SSL_CTX, SslCtxDeleter>;
using SslPtr = std::unique_ptr<SSL, SslDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using X509StorePtr = std::unique_ptr<X509_STORE, X509StoreDeleter>;
using X509StoreCtxPtr = std::unique_ptr<X509_STORE_CTX, X509StoreCtxDeleter>;

[[nodiscard]] std::string openssl_error_string() {
    const unsigned long err = ERR_get_error();
    if (err == 0ul) {
        return "unknown OpenSSL error";
    }
    char buf[256] = {};
    ERR_error_string_n(err, buf, sizeof(buf));
    return std::string(buf);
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

[[nodiscard]] bool is_ip_literal(const std::string& host) noexcept {
    struct in_addr v4{};
    struct in6_addr v6{};
    return ::inet_pton(AF_INET, host.c_str(), &v4) == 1 ||
           ::inet_pton(AF_INET6, host.c_str(), &v6) == 1;
}

[[nodiscard]] bool verify_tls_peer_against_ca_pin(
    SSL* ssl,
    const std::string& normalized_expected_pin,
    std::string& err_out) {
    X509Ptr leaf(SSL_get1_peer_certificate(ssl));
    if (!leaf) {
        err_out = "TLS server did not present a peer certificate";
        return false;
    }

    std::string leaf_fp;
    if (x509_sha256_hex(leaf.get(), leaf_fp) && leaf_fp.size() == 64u &&
        CRYPTO_memcmp(leaf_fp.data(), normalized_expected_pin.data(), 64u) == 0) {
        return true;
    }

    STACK_OF(X509)* chain = SSL_get_peer_cert_chain(ssl);
    if (chain == nullptr) {
        err_out = "TLS server certificate does not match pinned CA fingerprint";
        return false;
    }

    X509* matched_ca = nullptr;
    const int chain_count = sk_X509_num(chain);
    for (int i = 0; i < chain_count; ++i) {
        X509* cert = sk_X509_value(chain, i);
        std::string fp;
        if (x509_sha256_hex(cert, fp) && fp.size() == 64u &&
            CRYPTO_memcmp(fp.data(), normalized_expected_pin.data(), 64u) == 0) {
            matched_ca = cert;
            break;
        }
    }

    if (matched_ca == nullptr) {
        err_out = "TLS server certificate chain does not match pinned CA fingerprint";
        return false;
    }

    X509StorePtr store(X509_STORE_new());
    if (!store || X509_STORE_add_cert(store.get(), matched_ca) != 1) {
        err_out = "failed to build pinned CA X509_STORE: " + openssl_error_string();
        return false;
    }

    X509StoreCtxPtr ctx(X509_STORE_CTX_new());
    if (!ctx || X509_STORE_CTX_init(ctx.get(), store.get(), leaf.get(), chain) != 1) {
        err_out = "failed to initialize X509_STORE_CTX: " + openssl_error_string();
        return false;
    }

    if (X509_verify_cert(ctx.get()) != 1) {
        const int verify_err = X509_STORE_CTX_get_error(ctx.get());
        err_out = std::string("TLS server certificate failed verification against pinned CA: ") +
                  X509_verify_cert_error_string(verify_err);
        return false;
    }
    return true;
}

[[nodiscard]] bool connect_tcp(
    const std::string& host,
    const std::string& port,
    SocketGuard& out_sock,
    std::string& err_out) {
    if (!ensure_winsock(err_out)) {
        return false;
    }

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    addrinfo* raw_res = nullptr;
    const int gai_rc = ::getaddrinfo(host.c_str(), port.c_str(), &hints, &raw_res);
    if (gai_rc != 0 || raw_res == nullptr) {
        err_out = "failed to resolve coordinator '" + host + ":" + port + "'";
        return false;
    }
    AddrInfoPtr res(raw_res);

    std::string last_err = "connect failed";
    for (addrinfo* rp = res.get(); rp != nullptr; rp = rp->ai_next) {
        NativeSocket s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s == kNativeInvalid) {
            last_err = last_socket_error_str();
            continue;
        }
        SocketGuard guard(s);
        set_socket_timeouts(s, kSocketTimeoutMs);
        int nodelay = 1;
        ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY,
                     reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));

#ifdef _WIN32
        const int addrlen = static_cast<int>(rp->ai_addrlen);
#else
        const socklen_t addrlen = rp->ai_addrlen;
#endif
        if (::connect(s, rp->ai_addr, addrlen) == 0) {
            out_sock.reset(guard.release());
            return true;
        }
        last_err = last_socket_error_str();
    }

    err_out = "failed to connect to " + host + ":" + port + ": " + last_err;
    return false;
}

class TransportStream {
public:
    explicit TransportStream(NativeSocket sock, SSL* ssl = nullptr) noexcept
        : sock_(sock), ssl_(ssl) {}

    [[nodiscard]] bool write_all(std::string_view data, std::string& err_out) {
        std::size_t offset = 0u;
        while (offset < data.size()) {
            const int chunk = static_cast<int>(std::min<std::size_t>(
                data.size() - offset, 64u * 1024u));
            int sent = 0;
            if (ssl_ != nullptr) {
                sent = SSL_write(ssl_, data.data() + offset, chunk);
                if (sent <= 0) {
                    const int ssl_err = SSL_get_error(ssl_, sent);
                    if (ssl_err == SSL_ERROR_WANT_READ || ssl_err == SSL_ERROR_WANT_WRITE) {
                        continue;
                    }
                    err_out = "TLS write failed: " + openssl_error_string();
                    return false;
                }
            } else {
                sent = ::send(sock_, data.data() + offset, chunk, 0);
                if (sent <= 0) {
#ifndef _WIN32
                    if (sent < 0 && errno == EINTR) {
                        continue;
                    }
#endif
                    err_out = "socket write failed: " + last_socket_error_str();
                    return false;
                }
            }
            offset += static_cast<std::size_t>(sent);
        }
        return true;
    }

    [[nodiscard]] int read_some(char* buf, std::size_t cap, std::string& err_out) {
        while (true) {
            if (ssl_ != nullptr) {
                const int rc = SSL_read(ssl_, buf, static_cast<int>(cap));
                if (rc > 0) {
                    return rc;
                }
                const int ssl_err = SSL_get_error(ssl_, rc);
                if (ssl_err == SSL_ERROR_ZERO_RETURN) {
                    return 0;
                }
                if (ssl_err == SSL_ERROR_WANT_READ || ssl_err == SSL_ERROR_WANT_WRITE) {
                    continue;
                }
                err_out = "TLS read failed: " + openssl_error_string();
                return -1;
            }
            const int rc = ::recv(sock_, buf, static_cast<int>(cap), 0);
            if (rc >= 0) {
                return rc;
            }
#ifndef _WIN32
            if (errno == EINTR) {
                continue;
            }
#endif
            err_out = "socket read failed: " + last_socket_error_str();
            return -1;
        }
    }

private:
    NativeSocket sock_ = kNativeInvalid;
    SSL* ssl_ = nullptr;
};

struct HttpResponse {
    int status_code = 0;
    std::string body{};
};

[[nodiscard]] bool decode_chunked_body(
    std::string& buffer,
    std::size_t& cursor,
    TransportStream& stream,
    std::string& body_out,
    std::string& err_out) {
    body_out.clear();
    std::array<char, 8192> tmp{};

    auto ensure_bytes = [&](std::size_t needed_from_cursor) -> bool {
        while (buffer.size() - cursor < needed_from_cursor) {
            const int n = stream.read_some(tmp.data(), tmp.size(), err_out);
            if (n < 0) {
                return false;
            }
            if (n == 0) {
                err_out = "unexpected EOF in chunked HTTP response";
                return false;
            }
            if (buffer.size() + static_cast<std::size_t>(n) > kMaxHttpBodyBytes + kMaxHttpHeaderBytes) {
                err_out = "HTTP response exceeded maximum allowed size";
                return false;
            }
            buffer.append(tmp.data(), static_cast<std::size_t>(n));
        }
        return true;
    };

    auto read_line = [&](std::string& line_out) -> bool {
        while (true) {
            const std::size_t crlf = buffer.find("\r\n", cursor);
            if (crlf != std::string::npos) {
                line_out.assign(buffer.data() + cursor, crlf - cursor);
                cursor = crlf + 2u;
                return true;
            }
            const int n = stream.read_some(tmp.data(), tmp.size(), err_out);
            if (n < 0) {
                return false;
            }
            if (n == 0) {
                err_out = "unexpected EOF reading chunked line";
                return false;
            }
            if (buffer.size() + static_cast<std::size_t>(n) > kMaxHttpBodyBytes + kMaxHttpHeaderBytes) {
                err_out = "HTTP chunked response exceeded maximum allowed size";
                return false;
            }
            buffer.append(tmp.data(), static_cast<std::size_t>(n));
        }
    };

    while (true) {
        std::string size_line;
        if (!read_line(size_line)) {
            return false;
        }
        const std::size_t semi = size_line.find(';');
        const std::string_view hex_sv = trim_ascii(
            semi == std::string::npos
                ? std::string_view(size_line)
                : std::string_view(size_line).substr(0u, semi));
        if (hex_sv.empty()) {
            err_out = "empty chunk size in HTTP response";
            return false;
        }
        std::size_t chunk_size = 0u;
        for (char ch : hex_sv) {
            const unsigned char uch = static_cast<unsigned char>(ch);
            if (!std::isxdigit(uch)) {
                err_out = "invalid hex digit in HTTP chunk size";
                return false;
            }
            if (chunk_size > (kMaxHttpBodyBytes >> 4u)) {
                err_out = "HTTP chunk size exceeds limit";
                return false;
            }
            chunk_size <<= 4u;
            if (ch >= '0' && ch <= '9') {
                chunk_size += static_cast<std::size_t>(ch - '0');
            } else if (ch >= 'a' && ch <= 'f') {
                chunk_size += static_cast<std::size_t>(ch - 'a' + 10);
            } else {
                chunk_size += static_cast<std::size_t>(ch - 'A' + 10);
            }
        }
        if (chunk_size == 0u) {
            return true;
        }
        if (body_out.size() + chunk_size > kMaxHttpBodyBytes) {
            err_out = "HTTP chunked body exceeded maximum size";
            return false;
        }
        if (!ensure_bytes(chunk_size + 2u)) {
            return false;
        }
        body_out.append(buffer.data() + cursor, chunk_size);
        cursor += chunk_size;
        if (buffer[cursor] != '\r' || buffer[cursor + 1u] != '\n') {
            err_out = "missing CRLF after HTTP chunk data";
            return false;
        }
        cursor += 2u;
    }
}

[[nodiscard]] bool read_http_response(
    TransportStream& stream,
    HttpResponse& out,
    std::string& err_out) {
    std::string buffer;
    std::array<char, 8192> tmp{};
    std::size_t header_end = std::string::npos;

    while (true) {
        header_end = buffer.find("\r\n\r\n");
        if (header_end != std::string::npos) {
            break;
        }
        if (buffer.size() >= kMaxHttpHeaderBytes) {
            err_out = "HTTP response headers exceeded 64 KiB";
            return false;
        }
        const int n = stream.read_some(tmp.data(), tmp.size(), err_out);
        if (n < 0) {
            return false;
        }
        if (n == 0) {
            err_out = "connection closed before HTTP response headers completed";
            return false;
        }
        buffer.append(tmp.data(), static_cast<std::size_t>(n));
    }

    const std::string_view header_block(buffer.data(), header_end);
    const std::size_t first_crlf = header_block.find("\r\n");
    const std::string_view status_line = (first_crlf == std::string_view::npos)
        ? header_block
        : header_block.substr(0u, first_crlf);

    if (status_line.substr(0u, 5u) != "HTTP/") {
        err_out = "invalid HTTP status line";
        return false;
    }
    const std::size_t sp1 = status_line.find(' ');
    if (sp1 == std::string_view::npos) {
        err_out = "malformed HTTP status line";
        return false;
    }
    std::string_view code_sv = trim_ascii(status_line.substr(sp1 + 1u));
    const std::size_t sp2 = code_sv.find(' ');
    if (sp2 != std::string_view::npos) {
        code_sv = code_sv.substr(0u, sp2);
    }
    if (code_sv.size() != 3u ||
        !std::isdigit(static_cast<unsigned char>(code_sv[0])) ||
        !std::isdigit(static_cast<unsigned char>(code_sv[1])) ||
        !std::isdigit(static_cast<unsigned char>(code_sv[2]))) {
        err_out = "invalid HTTP status code";
        return false;
    }
    const int status_code = (code_sv[0] - '0') * 100 +
                            (code_sv[1] - '0') * 10 +
                            (code_sv[2] - '0');

    bool has_content_length = false;
    std::size_t content_length = 0u;
    bool is_chunked = false;

    if (first_crlf != std::string_view::npos) {
        std::size_t pos = first_crlf + 2u;
        while (pos < header_block.size()) {
            const std::size_t next_crlf = header_block.find("\r\n", pos);
            const std::string_view line = (next_crlf == std::string_view::npos)
                ? header_block.substr(pos)
                : header_block.substr(pos, next_crlf - pos);
            const std::size_t colon = line.find(':');
            if (colon != std::string_view::npos) {
                const std::string name = to_lower_ascii(trim_ascii(line.substr(0u, colon)));
                const std::string_view val = trim_ascii(line.substr(colon + 1u));
                if (name == "content-length") {
                    std::size_t parsed_len = 0u;
                    if (val.empty()) {
                        err_out = "empty Content-Length header";
                        return false;
                    }
                    for (char ch : val) {
                        if (!std::isdigit(static_cast<unsigned char>(ch))) {
                            err_out = "invalid Content-Length header";
                            return false;
                        }
                        if (parsed_len > (kMaxHttpBodyBytes / 10u)) {
                            err_out = "Content-Length exceeds maximum body size";
                            return false;
                        }
                        parsed_len = parsed_len * 10u + static_cast<std::size_t>(ch - '0');
                    }
                    if (parsed_len > kMaxHttpBodyBytes) {
                        err_out = "Content-Length exceeds maximum body size";
                        return false;
                    }
                    has_content_length = true;
                    content_length = parsed_len;
                } else if (name == "transfer-encoding") {
                    if (to_lower_ascii(val).find("chunked") != std::string::npos) {
                        is_chunked = true;
                    }
                }
            }
            if (next_crlf == std::string_view::npos) {
                break;
            }
            pos = next_crlf + 2u;
        }
    }

    std::size_t body_cursor = header_end + 4u;
    std::string body;
    if (is_chunked) {
        if (!decode_chunked_body(buffer, body_cursor, stream, body, err_out)) {
            return false;
        }
    } else if (has_content_length) {
        while (buffer.size() - body_cursor < content_length) {
            const int n = stream.read_some(tmp.data(), tmp.size(), err_out);
            if (n < 0) {
                return false;
            }
            if (n == 0) {
                err_out = "unexpected EOF before Content-Length bytes received";
                return false;
            }
            buffer.append(tmp.data(), static_cast<std::size_t>(n));
        }
        body.assign(buffer.data() + body_cursor, content_length);
    } else {
        body.assign(buffer.data() + body_cursor, buffer.size() - body_cursor);
        while (true) {
            const int n = stream.read_some(tmp.data(), tmp.size(), err_out);
            if (n < 0) {
                return false;
            }
            if (n == 0) {
                break;
            }
            if (body.size() + static_cast<std::size_t>(n) > kMaxHttpBodyBytes) {
                err_out = "HTTP response body exceeded maximum size";
                return false;
            }
            body.append(tmp.data(), static_cast<std::size_t>(n));
        }
    }

    out.status_code = status_code;
    out.body = std::move(body);
    return true;
}

struct EnrollResponsePayload {
    std::string node_id{};
    std::string certificate_pem{};
    std::string ca_certificate_pem{};
    std::string serial{};
    std::string expires_at_utc{};
};

[[nodiscard]] bool parse_enroll_response_json(
    std::string_view json,
    EnrollResponsePayload& out,
    std::string& err_out) {
    err_out.clear();
    JsonCursor cursor(json);
    if (!cursor.consume('{')) {
        err_out = "expected '{' at start of enroll response JSON";
        return false;
    }

    EnrollResponsePayload parsed{};
    bool has_node_id = false;
    bool has_cert_pem = false;
    bool has_ca_pem = false;

    if (!cursor.consume('}')) {
        while (true) {
            std::string key;
            if (!cursor.parse_string(key, err_out)) {
                return false;
            }
            if (!cursor.consume(':')) {
                err_out = "expected ':' after JSON key '" + key + "'";
                return false;
            }
            if (key == "nodeId") {
                if (!cursor.parse_string(parsed.node_id, err_out)) {
                    err_out = "field 'nodeId' must be a string: " + err_out;
                    return false;
                }
                has_node_id = true;
            } else if (key == "certificatePem") {
                if (!cursor.parse_string(parsed.certificate_pem, err_out)) {
                    err_out = "field 'certificatePem' must be a string: " + err_out;
                    return false;
                }
                has_cert_pem = true;
            } else if (key == "caCertificatePem") {
                if (!cursor.parse_string(parsed.ca_certificate_pem, err_out)) {
                    err_out = "field 'caCertificatePem' must be a string: " + err_out;
                    return false;
                }
                has_ca_pem = true;
            } else if (key == "serial") {
                if (!cursor.skip_null_if_present() &&
                    !cursor.parse_string(parsed.serial, err_out)) {
                    err_out = "field 'serial' must be a string: " + err_out;
                    return false;
                }
            } else if (key == "expiresAtUtc") {
                if (!cursor.skip_null_if_present() &&
                    !cursor.parse_string(parsed.expires_at_utc, err_out)) {
                    err_out = "field 'expiresAtUtc' must be a string: " + err_out;
                    return false;
                }
            } else {
                if (!cursor.skip_value(err_out)) {
                    return false;
                }
            }

            if (cursor.consume('}')) {
                break;
            }
            if (!cursor.consume(',')) {
                err_out = "expected ',' or '}' in enroll response JSON";
                return false;
            }
        }
    }

    cursor.skip_ws();
    if (!cursor.at_end()) {
        err_out = "trailing data after enroll response JSON";
        return false;
    }

    if (!has_node_id || parsed.node_id.empty()) {
        err_out = "missing or empty 'nodeId' in enroll response JSON";
        return false;
    }
    if (!has_cert_pem || parsed.certificate_pem.empty()) {
        err_out = "missing or empty 'certificatePem' in enroll response JSON";
        return false;
    }
    if (!has_ca_pem || parsed.ca_certificate_pem.empty()) {
        err_out = "missing or empty 'caCertificatePem' in enroll response JSON";
        return false;
    }

    out = std::move(parsed);
    return true;
}

} // namespace

bool parse_join_file_json(
    std::string_view json,
    JoinFileConfig& out,
    std::string& err_out) {
    err_out.clear();
    JsonCursor cursor(json);
    if (!cursor.consume('{')) {
        err_out = "expected '{' at start of join file JSON";
        return false;
    }

    JoinFileConfig parsed{};
    bool has_coordinator = false;
    bool has_ca_fp = false;
    std::string tok_primary;
    std::string tok_join;
    std::string tok_secret;

    if (!cursor.consume('}')) {
        while (true) {
            std::string key;
            if (!cursor.parse_string(key, err_out)) {
                return false;
            }
            if (!cursor.consume(':')) {
                err_out = "expected ':' after JSON key '" + key + "'";
                return false;
            }

            if (key == "coordinatorAddress") {
                if (!cursor.parse_string(parsed.coordinator_address, err_out)) {
                    err_out = "field 'coordinatorAddress' must be a string: " + err_out;
                    return false;
                }
                has_coordinator = true;
            } else if (key == "token") {
                if (!cursor.parse_string(tok_primary, err_out)) {
                    err_out = "field 'token' must be a string: " + err_out;
                    return false;
                }
            } else if (key == "joinToken") {
                if (!cursor.parse_string(tok_join, err_out)) {
                    err_out = "field 'joinToken' must be a string: " + err_out;
                    return false;
                }
            } else if (key == "secret") {
                if (!cursor.parse_string(tok_secret, err_out)) {
                    err_out = "field 'secret' must be a string: " + err_out;
                    return false;
                }
            } else if (key == "caFingerprintSha256") {
                if (!cursor.parse_string(parsed.ca_fingerprint_sha256, err_out)) {
                    err_out = "field 'caFingerprintSha256' must be a string: " + err_out;
                    return false;
                }
                has_ca_fp = true;
            } else if (key == "clusterId") {
                if (!cursor.skip_null_if_present() &&
                    !cursor.parse_string(parsed.cluster_id, err_out)) {
                    err_out = "field 'clusterId' must be a string: " + err_out;
                    return false;
                }
            } else {
                if (!cursor.skip_value(err_out)) {
                    return false;
                }
            }

            if (cursor.consume('}')) {
                break;
            }
            if (!cursor.consume(',')) {
                err_out = "expected ',' or '}' in join file JSON";
                return false;
            }
        }
    }

    cursor.skip_ws();
    if (!cursor.at_end()) {
        err_out = "trailing data after join file JSON object";
        return false;
    }

    if (!tok_primary.empty()) {
        parsed.token = std::move(tok_primary);
    } else if (!tok_join.empty()) {
        parsed.token = std::move(tok_join);
    } else if (!tok_secret.empty()) {
        parsed.token = std::move(tok_secret);
    }

    if (!has_coordinator || parsed.coordinator_address.empty()) {
        err_out = "missing or empty 'coordinatorAddress' in join file JSON";
        return false;
    }
    if (parsed.token.empty()) {
        err_out = "missing or empty 'token'/'joinToken'/'secret' in join file JSON";
        return false;
    }
    if (!has_ca_fp || parsed.ca_fingerprint_sha256.empty()) {
        err_out = "missing or empty 'caFingerprintSha256' in join file JSON";
        return false;
    }

    out = std::move(parsed);
    return true;
}

bool load_join_file(
    const std::filesystem::path& path,
    JoinFileConfig& out,
    std::string& err_out) {
    err_out.clear();
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        err_out = "failed to open join file: " + path.string();
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (!in.good() && !in.eof()) {
        err_out = "failed to read join file: " + path.string();
        return false;
    }
    return parse_join_file_json(ss.str(), out, err_out);
}

bool enroll_with_coordinator(
    const EnrollOptions& opts,
    EnrollOutcome& out,
    std::string& err_out) {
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

    std::string normalized_pin;
    if (!normalize_sha256_hex(opts.ca_fingerprint_sha256, normalized_pin)) {
        err_out = "ca_fingerprint_sha256 must be a 64-character hex SHA-256 digest";
        return false;
    }

    ParsedEndpoint endpoint{};
    if (!parse_coordinator_endpoint(opts.coordinator_address, opts.use_tls, endpoint, err_out)) {
        return false;
    }

    NodeCsrBundle csr_bundle{};
    try {
        const std::string_view spiffe_or_cn =
            opts.spiffe_or_cn.empty()
                ? std::string_view(opts.node_name)
                : std::string_view(opts.spiffe_or_cn);
        csr_bundle = generate_ecdsa_p256_csr(opts.node_name, spiffe_or_cn);
    } catch (const std::exception& ex) {
        err_out = std::string("failed to generate ECDSA P-256 CSR: ") + ex.what();
        return false;
    }

    SocketGuard sock;
    if (!connect_tcp(endpoint.host, endpoint.port, sock, err_out)) {
        return false;
    }

    SslCtxPtr ssl_ctx;
    SslPtr ssl;
    if (endpoint.use_tls) {
        ssl_ctx.reset(SSL_CTX_new(TLS_client_method()));
        if (!ssl_ctx) {
            err_out = "SSL_CTX_new failed: " + openssl_error_string();
            return false;
        }
        if (SSL_CTX_set_min_proto_version(ssl_ctx.get(), TLS1_3_VERSION) != 1) {
            err_out = "SSL_CTX_set_min_proto_version(TLS1.3) failed: " + openssl_error_string();
            return false;
        }
        ssl.reset(SSL_new(ssl_ctx.get()));
        if (!ssl) {
            err_out = "SSL_new failed: " + openssl_error_string();
            return false;
        }
        if (!is_ip_literal(endpoint.host)) {
            SSL_set_tlsext_host_name(ssl.get(), endpoint.host.c_str());
        }
        if (SSL_set_fd(ssl.get(), static_cast<int>(sock.get())) != 1) {
            err_out = "SSL_set_fd failed: " + openssl_error_string();
            return false;
        }
        const int conn_rc = SSL_connect(ssl.get());
        if (conn_rc != 1) {
            err_out = "TLS 1.3 handshake failed: " + openssl_error_string();
            return false;
        }
        if (!verify_tls_peer_against_ca_pin(ssl.get(), normalized_pin, err_out)) {
            return false;
        }
    }

    const std::string request_body = build_enroll_request_json(
        opts.token,
        csr_bundle.csr_pem,
        opts.node_name,
        opts.platform,
        normalized_pin);

    std::ostringstream req;
    req << "POST " << endpoint.request_target << " HTTP/1.1\r\n"
        << "Host: " << endpoint.host_header << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Accept: application/json\r\n"
        << "Content-Length: " << request_body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << request_body;

    TransportStream stream(sock.get(), ssl.get());
    if (!stream.write_all(req.str(), err_out)) {
        return false;
    }

    HttpResponse http_resp{};
    if (!read_http_response(stream, http_resp, err_out)) {
        return false;
    }

    if (ssl) {
        (void)SSL_shutdown(ssl.get());
    }

    if (http_resp.status_code != 200) {
        std::string snippet = http_resp.body;
        if (snippet.size() > 512u) {
            snippet.resize(512u);
            snippet.append("...");
        }
        err_out = "coordinator enrollment failed with HTTP " +
                  std::to_string(http_resp.status_code) +
                  (snippet.empty() ? "" : (": " + snippet));
        return false;
    }

    EnrollResponsePayload payload{};
    if (!parse_enroll_response_json(http_resp.body, payload, err_out)) {
        return false;
    }

    // Strictly verify the returned CA certificate against the pinned SHA-256
    // BEFORE trusting or persisting any key/certificate material to disk.
    if (!verify_ca_pin(payload.ca_certificate_pem, normalized_pin)) {
        err_out = "CA certificate fingerprint mismatch; refusing to write identity files";
        return false;
    }

    if (!save_identity_files(
            opts.identity_dir,
            csr_bundle.private_key_pem,
            payload.certificate_pem,
            payload.ca_certificate_pem,
            err_out)) {
        return false;
    }

    EnrollOutcome outcome{};
    outcome.node_id = std::move(payload.node_id);
    outcome.serial = std::move(payload.serial);
    outcome.expires_at_utc = std::move(payload.expires_at_utc);
    outcome.ca_fingerprint_sha256 = normalized_pin;
    outcome.identity_dir = opts.identity_dir;
    out = std::move(outcome);
    return true;
}

} // namespace gpumesh::daemon
