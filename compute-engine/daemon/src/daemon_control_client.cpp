#include "gpumesh/daemon_control_client.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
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
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include <openssl/bio.h>
#include <openssl/err.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/ssl.h>
#include <openssl/x509.h>
#include <openssl/x509_vfy.h>

namespace gpumesh::daemon {

namespace {

inline constexpr std::uintptr_t kInvalidSock = static_cast<std::uintptr_t>(-1);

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

[[nodiscard]] NativeSocket to_native(std::uintptr_t h) noexcept {
    return (h == kInvalidSock) ? kNativeInvalid : static_cast<NativeSocket>(h);
}

[[nodiscard]] std::uintptr_t to_handle(NativeSocket s) noexcept {
    return (s == kNativeInvalid) ? kInvalidSock : static_cast<std::uintptr_t>(s);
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

void set_socket_timeout(NativeSocket s, int timeout_ms) noexcept {
    const DWORD tv = static_cast<DWORD>(std::max(1, timeout_ms));
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof(tv));
}

[[nodiscard]] bool wait_socket_ready(NativeSocket s, bool write_dir, int timeout_ms, std::string& err_out) {
    if (timeout_ms < 0) {
        return true;
    }
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(s, &fds);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    const int rc = ::select(
        0,
        write_dir ? nullptr : &fds,
        write_dir ? &fds : nullptr,
        nullptr,
        &tv);
    if (rc < 0) {
        err_out = "select failed: " + last_socket_error_str();
        return false;
    }
    if (rc == 0) {
        err_out = "control socket timed out";
        return false;
    }
    return true;
}
#else
using NativeSocket = int;
constexpr NativeSocket kNativeInvalid = -1;

[[nodiscard]] bool ensure_winsock(std::string&) noexcept {
    return true;
}

[[nodiscard]] NativeSocket to_native(std::uintptr_t h) noexcept {
    return (h == kInvalidSock) ? kNativeInvalid : static_cast<NativeSocket>(h);
}

[[nodiscard]] std::uintptr_t to_handle(NativeSocket s) noexcept {
    return (s == kNativeInvalid) ? kInvalidSock : static_cast<std::uintptr_t>(s);
}

void close_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
        ::close(s);
    }
}

[[nodiscard]] std::string last_socket_error_str() {
    return std::string(std::strerror(errno));
}

void set_socket_timeout(NativeSocket s, int timeout_ms) noexcept {
    const int clamped = std::max(1, timeout_ms);
    timeval tv{};
    tv.tv_sec = clamped / 1000;
    tv.tv_usec = (clamped % 1000) * 1000;
    ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

[[nodiscard]] bool wait_socket_ready(NativeSocket s, bool write_dir, int timeout_ms, std::string& err_out) {
    if (timeout_ms < 0) {
        return true;
    }
    for (;;) {
        pollfd pfd{};
        pfd.fd = s;
        pfd.events = write_dir ? POLLOUT : POLLIN;
        const int rc = ::poll(&pfd, 1, timeout_ms);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            err_out = "poll failed: " + last_socket_error_str();
            return false;
        }
        if (rc == 0) {
            err_out = "control socket timed out";
            return false;
        }
        return true;
    }
}
#endif

struct BioDeleter {
    void operator()(BIO* b) const noexcept { BIO_free_all(b); }
};
struct EvpPkeyDeleter {
    void operator()(EVP_PKEY* k) const noexcept { EVP_PKEY_free(k); }
};
struct X509Deleter {
    void operator()(X509* x) const noexcept { X509_free(x); }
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
struct AddrInfoDeleter {
    void operator()(addrinfo* ai) const noexcept {
        if (ai != nullptr) {
            ::freeaddrinfo(ai);
        }
    }
};

using BioPtr = std::unique_ptr<BIO, BioDeleter>;
using EvpPkeyPtr = std::unique_ptr<EVP_PKEY, EvpPkeyDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;
using SslCtxPtr = std::unique_ptr<SSL_CTX, SslCtxDeleter>;
using SslPtr = std::unique_ptr<SSL, SslDeleter>;
using AddrInfoPtr = std::unique_ptr<addrinfo, AddrInfoDeleter>;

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

void write_le_u32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

[[nodiscard]] uint32_t read_le_u32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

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

class JsonReader {
public:
    explicit JsonReader(std::string_view input) noexcept : input_(input) {}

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
                    err_out = "incomplete \\uXXXX escape";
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
                        err_out = "invalid hex in \\uXXXX escape";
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
                err_out = "invalid escape in JSON string";
                return false;
            }
        }
        err_out = "unterminated JSON string";
        return false;
    }

    [[nodiscard]] bool try_consume_null() noexcept {
        skip_ws();
        if (input_.substr(pos_, 4u) == "null") {
            pos_ += 4u;
            return true;
        }
        return false;
    }

    [[nodiscard]] bool parse_nullable_string(std::string& out, std::string& err_out) {
        if (try_consume_null()) {
            out.clear();
            return true;
        }
        return parse_string(out, err_out);
    }

    [[nodiscard]] bool parse_nullable_u32(uint32_t& out, std::string& err_out) {
        if (try_consume_null()) {
            out = 0u;
            return true;
        }
        return parse_u32(out, err_out);
    }

    [[nodiscard]] bool parse_bool(bool& out, std::string& err_out) {
        skip_ws();
        if (input_.substr(pos_, 4u) == "true") {
            pos_ += 4u;
            out = true;
            return true;
        }
        if (input_.substr(pos_, 5u) == "false") {
            pos_ += 5u;
            out = false;
            return true;
        }
        err_out = "expected JSON boolean";
        return false;
    }

    [[nodiscard]] bool parse_number_token(std::string& token_out, std::string& err_out) {
        skip_ws();
        const std::size_t start = pos_;
        if (pos_ < input_.size() && input_[pos_] == '-') {
            ++pos_;
        }
        if (pos_ >= input_.size() || !std::isdigit(static_cast<unsigned char>(input_[pos_]))) {
            err_out = "expected JSON number";
            return false;
        }
        while (pos_ < input_.size()) {
            const char ch = input_[pos_];
            if (std::isdigit(static_cast<unsigned char>(ch)) ||
                ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-') {
                ++pos_;
            } else {
                break;
            }
        }
        token_out.assign(input_.substr(start, pos_ - start));
        return true;
    }

    [[nodiscard]] bool parse_u64(uint64_t& out, std::string& err_out) {
        std::string tok;
        if (!parse_number_token(tok, err_out)) {
            return false;
        }
        if (tok.empty() || tok[0] == '-') {
            err_out = "expected unsigned integer";
            return false;
        }
        char* end = nullptr;
        const unsigned long long v = std::strtoull(tok.c_str(), &end, 10);
        if (end != tok.c_str() + tok.size()) {
            err_out = "invalid uint64 JSON number: " + tok;
            return false;
        }
        out = static_cast<uint64_t>(v);
        return true;
    }

    [[nodiscard]] bool parse_u32(uint32_t& out, std::string& err_out) {
        uint64_t tmp = 0u;
        if (!parse_u64(tmp, err_out) || tmp > std::numeric_limits<uint32_t>::max()) {
            err_out = "expected uint32 JSON number";
            return false;
        }
        out = static_cast<uint32_t>(tmp);
        return true;
    }

    [[nodiscard]] bool parse_i32(int32_t& out, std::string& err_out) {
        std::string tok;
        if (!parse_number_token(tok, err_out)) {
            return false;
        }
        char* end = nullptr;
        const long long v = std::strtoll(tok.c_str(), &end, 10);
        if (end != tok.c_str() + tok.size() ||
            v < std::numeric_limits<int32_t>::min() ||
            v > std::numeric_limits<int32_t>::max()) {
            err_out = "invalid int32 JSON number: " + tok;
            return false;
        }
        out = static_cast<int32_t>(v);
        return true;
    }

    [[nodiscard]] bool parse_f64(double& out, std::string& err_out) {
        std::string tok;
        if (!parse_number_token(tok, err_out)) {
            return false;
        }
        char* end = nullptr;
        const double v = std::strtod(tok.c_str(), &end);
        if (end != tok.c_str() + tok.size()) {
            err_out = "invalid double JSON number: " + tok;
            return false;
        }
        out = v;
        return true;
    }

    [[nodiscard]] bool parse_f32(float& out, std::string& err_out) {
        double v = 0.0;
        if (!parse_f64(v, err_out)) {
            return false;
        }
        out = static_cast<float>(v);
        return true;
    }

    [[nodiscard]] bool parse_i32_array(std::vector<int32_t>& out, std::string& err_out) {
        out.clear();
        if (try_consume_null()) {
            return true;
        }
        if (!consume('[')) {
            err_out = "expected '[' for JSON int32 array";
            return false;
        }
        if (consume(']')) {
            return true;
        }
        while (true) {
            int32_t item = 0;
            if (!parse_i32(item, err_out)) {
                return false;
            }
            out.push_back(item);
            if (consume(']')) {
                return true;
            }
            if (!consume(',')) {
                err_out = "expected ',' or ']' in JSON int32 array";
                return false;
            }
        }
    }

    [[nodiscard]] bool parse_string_array(std::vector<std::string>& out, std::string& err_out) {
        out.clear();
        if (try_consume_null()) {
            return true;
        }
        if (!consume('[')) {
            err_out = "expected '[' for JSON string array";
            return false;
        }
        if (consume(']')) {
            return true;
        }
        while (true) {
            std::string item;
            if (!parse_string(item, err_out)) {
                return false;
            }
            out.push_back(std::move(item));
            if (consume(']')) {
                return true;
            }
            if (!consume(',')) {
                err_out = "expected ',' or ']' in JSON string array";
                return false;
            }
        }
    }

    template <typename FieldHandler>
    [[nodiscard]] bool parse_object_fields(FieldHandler&& on_field, std::string& err_out) {
        if (!consume('{')) {
            err_out = "expected '{' at start of JSON object";
            return false;
        }
        if (consume('}')) {
            return true;
        }
        while (true) {
            std::string key;
            if (!parse_string(key, err_out)) {
                return false;
            }
            if (!consume(':')) {
                err_out = "expected ':' after key '" + key + "'";
                return false;
            }
            if (!on_field(key, *this, err_out)) {
                return false;
            }
            if (consume('}')) {
                return true;
            }
            if (!consume(',')) {
                err_out = "expected ',' or '}' in JSON object";
                return false;
            }
        }
    }

    template <typename ElementHandler>
    [[nodiscard]] bool parse_array_of_objects(ElementHandler&& on_elem, std::string& err_out) {
        if (try_consume_null()) {
            return true;
        }
        if (!consume('[')) {
            err_out = "expected '[' for JSON object array";
            return false;
        }
        if (consume(']')) {
            return true;
        }
        while (true) {
            if (!on_elem(*this, err_out)) {
                return false;
            }
            if (consume(']')) {
                return true;
            }
            if (!consume(',')) {
                err_out = "expected ',' or ']' in JSON object array";
                return false;
            }
        }
    }

    [[nodiscard]] bool skip_value(std::string& err_out, int depth = 0) {
        if (depth > 32) {
            err_out = "JSON nesting depth exceeded";
            return false;
        }
        skip_ws();
        if (at_end()) {
            err_out = "unexpected end of JSON";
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
                std::string k;
                if (!parse_string(k, err_out) || !consume(':') || !skip_value(err_out, depth + 1)) {
                    return false;
                }
                if (consume('}')) {
                    return true;
                }
                if (!consume(',')) {
                    err_out = "expected ',' or '}' in JSON object";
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
        std::string ignored_num;
        return parse_number_token(ignored_num, err_out);
    }

private:
    std::string_view input_;
    std::size_t pos_ = 0u;
};

template <typename FieldHandler>
[[nodiscard]] bool parse_json_object(
    std::string_view json,
    FieldHandler&& on_field,
    std::string& err_out) {
    err_out.clear();
    JsonReader reader(json);
    if (!reader.parse_object_fields(on_field, err_out)) {
        return false;
    }
    reader.skip_ws();
    if (!reader.at_end()) {
        err_out = "trailing data after JSON object";
        return false;
    }
    return true;
}

[[nodiscard]] bool load_identity_into_ctx(
    SSL_CTX* ctx,
    const NodeIdentityFiles& identity,
    std::string& err_out) {
    BioPtr cert_bio(BIO_new_mem_buf(
        identity.certificate_pem.data(),
        static_cast<int>(identity.certificate_pem.size())));
    if (!cert_bio) {
        err_out = "BIO_new_mem_buf(cert) failed";
        return false;
    }
    X509Ptr leaf_cert(PEM_read_bio_X509(cert_bio.get(), nullptr, nullptr, nullptr));
    if (!leaf_cert) {
        err_out = "PEM_read_bio_X509(node.crt.pem) failed: " + openssl_error_string();
        return false;
    }
    if (SSL_CTX_use_certificate(ctx, leaf_cert.get()) != 1) {
        err_out = "SSL_CTX_use_certificate failed: " + openssl_error_string();
        return false;
    }

    while (X509* extra = PEM_read_bio_X509(cert_bio.get(), nullptr, nullptr, nullptr)) {
        if (SSL_CTX_add_extra_chain_cert(ctx, extra) != 1) {
            X509_free(extra);
            err_out = "SSL_CTX_add_extra_chain_cert failed: " + openssl_error_string();
            return false;
        }
    }
    ERR_clear_error();

    BioPtr key_bio(BIO_new_mem_buf(
        identity.private_key_pem.data(),
        static_cast<int>(identity.private_key_pem.size())));
    if (!key_bio) {
        err_out = "BIO_new_mem_buf(key) failed";
        return false;
    }
    EvpPkeyPtr pkey(PEM_read_bio_PrivateKey(key_bio.get(), nullptr, nullptr, nullptr));
    if (!pkey) {
        err_out = "PEM_read_bio_PrivateKey(node.key.pem) failed: " + openssl_error_string();
        return false;
    }
    if (SSL_CTX_use_PrivateKey(ctx, pkey.get()) != 1) {
        err_out = "SSL_CTX_use_PrivateKey failed: " + openssl_error_string();
        return false;
    }
    if (SSL_CTX_check_private_key(ctx) != 1) {
        err_out = "node private key does not match certificate: " + openssl_error_string();
        return false;
    }

    X509_STORE* store = SSL_CTX_get_cert_store(ctx);
    if (store == nullptr) {
        err_out = "SSL_CTX_get_cert_store returned null";
        return false;
    }
    BioPtr ca_bio(BIO_new_mem_buf(
        identity.ca_certificate_pem.data(),
        static_cast<int>(identity.ca_certificate_pem.size())));
    if (!ca_bio) {
        err_out = "BIO_new_mem_buf(ca) failed";
        return false;
    }
    int ca_count = 0;
    while (X509* raw_ca = PEM_read_bio_X509(ca_bio.get(), nullptr, nullptr, nullptr)) {
        X509Ptr ca_cert(raw_ca);
        if (X509_STORE_add_cert(store, ca_cert.get()) != 1) {
            err_out = "X509_STORE_add_cert failed: " + openssl_error_string();
            return false;
        }
        ++ca_count;
    }
    ERR_clear_error();
    if (ca_count == 0) {
        err_out = "no CA certificates found in ca.crt.pem";
        return false;
    }
    return true;
}

[[nodiscard]] bool read_exact_tls(
    SSL* ssl,
    NativeSocket sock,
    uint8_t* dst,
    std::size_t len,
    int timeout_ms,
    std::string& err_out) {
    const auto start = std::chrono::steady_clock::now();
    std::size_t offset = 0u;
    while (offset < len) {
        int remaining_ms = timeout_ms;
        if (timeout_ms >= 0) {
            const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - start).count();
            remaining_ms = static_cast<int>(std::max<long long>(0, timeout_ms - elapsed));
            if (SSL_pending(ssl) == 0 && remaining_ms == 0) {
                err_out = "control read timed out";
                return false;
            }
        }
        if (SSL_pending(ssl) == 0 && timeout_ms >= 0) {
            if (!wait_socket_ready(sock, /*write_dir=*/false, remaining_ms, err_out)) {
                return false;
            }
        }
        const int chunk = static_cast<int>(std::min<std::size_t>(len - offset, 64u * 1024u));
        const int rc = SSL_read(ssl, dst + offset, chunk);
        if (rc > 0) {
            offset += static_cast<std::size_t>(rc);
            continue;
        }
        const int ssl_err = SSL_get_error(ssl, rc);
        if (ssl_err == SSL_ERROR_ZERO_RETURN) {
            err_out = "control TLS peer closed connection";
            return false;
        }
        if (ssl_err == SSL_ERROR_WANT_READ || ssl_err == SSL_ERROR_WANT_WRITE) {
            if (!wait_socket_ready(sock, ssl_err == SSL_ERROR_WANT_WRITE, remaining_ms, err_out)) {
                return false;
            }
            continue;
        }
        err_out = "control TLS read failed: " + openssl_error_string();
        return false;
    }
    return true;
}

} // namespace

const char* finish_reason_to_string(IpcFinishReason reason) noexcept {
    switch (reason) {
    case IpcFinishReason::UNSPECIFIED:
        return "UNSPECIFIED";
    case IpcFinishReason::NONE:
        return "NONE";
    case IpcFinishReason::STOP_EOS:
        return "STOP_EOS";
    case IpcFinishReason::STOP_MAX_TOKENS:
        return "STOP_MAX_TOKENS";
    case IpcFinishReason::STOP_SEQUENCE:
        return "STOP_SEQUENCE";
    case IpcFinishReason::CANCELLED:
        return "CANCELLED";
    case IpcFinishReason::FINISH_ERROR:
        return "ERROR";
    }
    return "UNSPECIFIED";
}

bool parse_finish_reason(std::string_view s, IpcFinishReason& out) noexcept {
    if (s == "UNSPECIFIED") {
        out = IpcFinishReason::UNSPECIFIED;
        return true;
    }
    if (s == "NONE") {
        out = IpcFinishReason::NONE;
        return true;
    }
    if (s == "STOP_EOS") {
        out = IpcFinishReason::STOP_EOS;
        return true;
    }
    if (s == "STOP_MAX_TOKENS") {
        out = IpcFinishReason::STOP_MAX_TOKENS;
        return true;
    }
    if (s == "STOP_SEQUENCE") {
        out = IpcFinishReason::STOP_SEQUENCE;
        return true;
    }
    if (s == "CANCELLED") {
        out = IpcFinishReason::CANCELLED;
        return true;
    }
    if (s == "ERROR" || s == "FINISH_ERROR") {
        out = IpcFinishReason::FINISH_ERROR;
        return true;
    }
    return false;
}

bool encode_control_json_frame(
    std::string_view json,
    std::vector<uint8_t>& out_frame,
    std::string& err_out) {
    err_out.clear();
    if (json.empty()) {
        err_out = "control JSON payload must not be empty";
        return false;
    }
    if (json.size() > kMaxControlJsonFrameBytes) {
        err_out = "control JSON payload exceeds maximum frame size";
        return false;
    }
    out_frame.resize(4u + json.size());
    write_le_u32(out_frame.data(), static_cast<uint32_t>(json.size()));
    std::memcpy(out_frame.data() + 4u, json.data(), json.size());
    return true;
}

bool decode_control_json_frame(
    const uint8_t* frame_bytes,
    std::size_t frame_len,
    std::string& out_json,
    std::string& err_out) {
    err_out.clear();
    if (frame_bytes == nullptr || frame_len < 4u) {
        err_out = "control JSON frame shorter than 4-byte length prefix";
        return false;
    }
    const uint32_t payload_len = read_le_u32(frame_bytes);
    if (payload_len == 0u || payload_len > kMaxControlJsonFrameBytes) {
        err_out = "control JSON frame length out of range";
        return false;
    }
    if (frame_len != 4u + static_cast<std::size_t>(payload_len)) {
        err_out = "control JSON frame length mismatch";
        return false;
    }
    out_json.assign(reinterpret_cast<const char*>(frame_bytes + 4u), payload_len);
    return true;
}

bool parse_control_message_type(
    std::string_view json,
    std::string& out_type,
    std::string& err_out) {
    out_type.clear();
    bool found = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") {
                found = true;
                return r.parse_string(out_type, e);
            }
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!found || out_type.empty()) {
        err_out = "missing or empty 'type' in control JSON message";
        return false;
    }
    return true;
}

std::string build_register_json(const ControlRegisterMessage& msg) {
    std::ostringstream ss;
    ss << "{\"type\":\"Register\",\"nodeId\":";
    {
        std::string esc;
        append_json_escaped(esc, msg.node_id);
        ss << esc;
    }
    ss << ",\"nodeName\":";
    {
        std::string esc;
        append_json_escaped(esc, msg.node_name);
        ss << esc;
    }
    ss << ",\"platform\":";
    {
        std::string esc;
        append_json_escaped(esc, msg.platform);
        ss << esc;
    }
    ss << ",\"daemonVersion\":";
    {
        std::string esc;
        append_json_escaped(esc, msg.daemon_version);
        ss << esc;
    }
    ss << ",\"engineVersion\":";
    {
        std::string esc;
        append_json_escaped(esc, msg.engine_version);
        ss << esc;
    }
    ss << ",\"ipcVersion\":" << msg.ipc_version
       << ",\"controlVersion\":" << msg.control_version
       << ",\"gpmsVersion\":" << msg.gpms_version
       << ",\"computeBackend\":";
    {
        std::string esc;
        append_json_escaped(esc, msg.compute_backend);
        ss << esc;
    }
    ss << ",\"cpuCores\":" << msg.cpu_cores
       << ",\"ramTotalBytes\":" << msg.ram_total_bytes
       << ",\"vramTotalBytes\":" << msg.vram_total_bytes
       << ",\"maxConcurrentSessions\":" << msg.max_concurrent_sessions
       << ",\"dataAdvertiseHost\":";
    {
        std::string esc;
        append_json_escaped(esc, msg.data_advertise_host);
        ss << esc;
    }
    if (msg.data_port > 0u) {
        ss << ",\"dataPort\":" << msg.data_port;
    }
    ss << ",\"timestampUnixMs\":" << msg.timestamp_unix_ms << '}';
    return ss.str();
}

std::string build_heartbeat_json(const ControlHeartbeatMessage& msg) {
    std::ostringstream ss;
    std::string nid;
    std::string wid;
    std::string pid;
    append_json_escaped(nid, msg.node_id);
    append_json_escaped(wid, msg.worker_id);
    append_json_escaped(pid, msg.pipeline_id);
    ss << "{\"type\":\"Heartbeat\",\"nodeId\":" << nid
       << ",\"seq\":" << msg.seq
       << ",\"cpuUtilizationPct\":" << msg.cpu_utilization_pct
       << ",\"ramUsedBytes\":" << msg.ram_used_bytes
       << ",\"gpuUtilizationPct\":" << msg.gpu_utilization_pct
       << ",\"vramUsedBytes\":" << msg.vram_used_bytes
       << ",\"workerId\":" << wid
       << ",\"pipelineId\":" << pid
       << ",\"pipelineGenerationId\":" << msg.pipeline_generation_id
       << ",\"activeSessions\":" << msg.active_sessions
       << ",\"queueDepth\":" << msg.queue_depth
       << ",\"kvUsedBytes\":" << msg.kv_used_bytes
       << ",\"restartCount\":" << msg.restart_count
       << ",\"quarantined\":" << (msg.quarantined ? "true" : "false")
       << ",\"timestampUnixMs\":" << msg.timestamp_unix_ms << '}';
    return ss.str();
}

std::string build_stage_failure_json(const ControlStageFailureMessage& msg) {
    std::ostringstream ss;
    std::string nid;
    std::string pid;
    std::string reason;
    std::string detail;
    append_json_escaped(nid, msg.node_id);
    append_json_escaped(pid, msg.pipeline_id);
    append_json_escaped(reason, msg.reason);
    append_json_escaped(detail, msg.detail);

    ss << "{\"type\":\"StageFailure\",\"nodeId\":" << nid
       << ",\"pipelineId\":" << pid
       << ",\"pipelineGenerationId\":" << msg.pipeline_generation_id
       << ",\"stageIndex\":" << msg.stage_index
       << ",\"reason\":" << reason
       << ",\"exitCode\":" << msg.exit_code
       << ",\"detail\":" << detail
       << ",\"affectedSessionIds\":[";
    for (std::size_t i = 0; i < msg.affected_session_ids.size(); ++i) {
        if (i > 0u) {
            ss << ',';
        }
        std::string sid;
        append_json_escaped(sid, msg.affected_session_ids[i]);
        ss << sid;
    }
    ss << "],\"timestampUnixMs\":" << msg.timestamp_unix_ms << '}';
    return ss.str();
}

std::string build_token_event_json(const ControlTokenEventMessage& msg) {
    std::ostringstream ss;
    std::string nid;
    std::string sid;
    std::string tid;
    std::string fr;
    append_json_escaped(nid, msg.node_id);
    append_json_escaped(sid, msg.session_id);
    append_json_escaped(tid, msg.turn_id);
    append_json_escaped(fr, finish_reason_to_string(msg.finish_reason));

    ss << "{\"type\":\"TokenEvent\",\"nodeId\":" << nid
       << ",\"sessionId\":" << sid
       << ",\"turnId\":" << tid
       << ",\"pipelineGenerationId\":" << msg.pipeline_generation_id
       << ",\"tokenIndex\":" << msg.token_index
       << ",\"tokenId\":" << msg.token_id
       << ",\"finishReason\":" << fr
       << ",\"timestampUnixMs\":" << msg.timestamp_unix_ms << '}';
    return ss.str();
}

std::string build_command_result_json(const ControlCommandResultMessage& msg) {
    std::ostringstream ss;
    std::string nid;
    std::string cid;
    std::string pid;
    std::string st;
    std::string ec;
    std::string em;
    append_json_escaped(nid, msg.node_id);
    append_json_escaped(cid, msg.command_id);
    append_json_escaped(pid, msg.pipeline_id);
    append_json_escaped(st, msg.status);
    append_json_escaped(ec, msg.error_code);
    append_json_escaped(em, msg.error_message);

    ss << "{\"type\":\"CommandResult\",\"nodeId\":" << nid
       << ",\"commandId\":" << cid
       << ",\"pipelineId\":" << pid
       << ",\"generation\":" << msg.pipeline_generation_id
       << ",\"pipelineGenerationId\":" << msg.pipeline_generation_id
       << ",\"status\":" << st
       << ",\"progressPct\":" << msg.progress_pct
       << ",\"nPast\":" << msg.n_past
       << ",\"errorCode\":" << ec
       << ",\"errorMessage\":" << em
       << ",\"retryable\":" << (msg.retryable ? "true" : "false")
       << ",\"timestampUnixMs\":" << msg.timestamp_unix_ms;
    if (!msg.command_type.empty()) {
        std::string ct;
        append_json_escaped(ct, msg.command_type);
        ss << ",\"commandType\":" << ct;
    }
    if (msg.has_stage_index) {
        ss << ",\"stageIndex\":" << msg.stage_index;
    }
    if (!msg.session_id.empty()) {
        std::string sid;
        append_json_escaped(sid, msg.session_id);
        ss << ",\"sessionId\":" << sid;
    }
    if (!msg.phase.empty()) {
        std::string ph;
        append_json_escaped(ph, msg.phase);
        ss << ",\"phase\":" << ph;
    }
    if (msg.has_sequence_id) {
        ss << ",\"sequenceId\":" << msg.sequence_id;
    }
    ss << '}';
    return ss.str();
}

std::string build_leaving_json(const ControlLeavingMessage& msg) {
    std::ostringstream ss;
    std::string nid;
    std::string reason;
    append_json_escaped(nid, msg.node_id);
    append_json_escaped(reason, msg.reason);

    ss << "{\"type\":\"Leaving\",\"nodeId\":" << nid
       << ",\"deadlineMs\":" << msg.deadline_ms
       << ",\"reason\":" << reason
       << ",\"timestampUnixMs\":" << msg.timestamp_unix_ms << '}';
    return ss.str();
}

bool parse_register_json(
    std::string_view json,
    ControlRegisterMessage& out,
    std::string& err_out) {
    ControlRegisterMessage parsed{};
    std::string type;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "nodeId") return r.parse_string(parsed.node_id, e);
            if (key == "nodeName") return r.parse_string(parsed.node_name, e);
            if (key == "platform") return r.parse_string(parsed.platform, e);
            if (key == "daemonVersion") return r.parse_string(parsed.daemon_version, e);
            if (key == "engineVersion") return r.parse_string(parsed.engine_version, e);
            if (key == "ipcVersion") return r.parse_u32(parsed.ipc_version, e);
            if (key == "controlVersion") return r.parse_u32(parsed.control_version, e);
            if (key == "gpmsVersion") return r.parse_u32(parsed.gpms_version, e);
            if (key == "computeBackend") return r.parse_string(parsed.compute_backend, e);
            if (key == "cpuCores") return r.parse_u32(parsed.cpu_cores, e);
            if (key == "ramTotalBytes") return r.parse_u64(parsed.ram_total_bytes, e);
            if (key == "vramTotalBytes") return r.parse_u64(parsed.vram_total_bytes, e);
            if (key == "maxConcurrentSessions") return r.parse_u32(parsed.max_concurrent_sessions, e);
            if (key == "dataAdvertiseHost") return r.parse_string(parsed.data_advertise_host, e);
            if (key == "dataPort") {
                uint32_t port = 0u;
                if (!r.parse_u32(port, e)) {
                    return false;
                }
                if (port > 65535u) {
                    e = "dataPort out of uint16 range";
                    return false;
                }
                parsed.data_port = static_cast<uint16_t>(port);
                return true;
            }
            if (key == "timestampUnixMs") return r.parse_u64(parsed.timestamp_unix_ms, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "Register") {
        err_out = "unexpected message type for Register: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_heartbeat_json(
    std::string_view json,
    ControlHeartbeatMessage& out,
    std::string& err_out) {
    ControlHeartbeatMessage parsed{};
    std::string type;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "nodeId") return r.parse_string(parsed.node_id, e);
            if (key == "seq") return r.parse_u64(parsed.seq, e);
            if (key == "cpuUtilizationPct") return r.parse_f64(parsed.cpu_utilization_pct, e);
            if (key == "ramUsedBytes") return r.parse_u64(parsed.ram_used_bytes, e);
            if (key == "gpuUtilizationPct") return r.parse_f64(parsed.gpu_utilization_pct, e);
            if (key == "vramUsedBytes") return r.parse_u64(parsed.vram_used_bytes, e);
            if (key == "workerId") return r.parse_string(parsed.worker_id, e);
            if (key == "pipelineId") return r.parse_string(parsed.pipeline_id, e);
            if (key == "pipelineGenerationId") return r.parse_u64(parsed.pipeline_generation_id, e);
            if (key == "activeSessions") return r.parse_u32(parsed.active_sessions, e);
            if (key == "queueDepth") return r.parse_u32(parsed.queue_depth, e);
            if (key == "kvUsedBytes") return r.parse_u64(parsed.kv_used_bytes, e);
            if (key == "restartCount") return r.parse_u32(parsed.restart_count, e);
            if (key == "quarantined") return r.parse_bool(parsed.quarantined, e);
            if (key == "timestampUnixMs") return r.parse_u64(parsed.timestamp_unix_ms, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "Heartbeat") {
        err_out = "unexpected message type for Heartbeat: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_stage_failure_json(
    std::string_view json,
    ControlStageFailureMessage& out,
    std::string& err_out) {
    ControlStageFailureMessage parsed{};
    std::string type;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "nodeId") return r.parse_string(parsed.node_id, e);
            if (key == "pipelineId") return r.parse_string(parsed.pipeline_id, e);
            if (key == "pipelineGenerationId") return r.parse_u64(parsed.pipeline_generation_id, e);
            if (key == "stageIndex") return r.parse_u32(parsed.stage_index, e);
            if (key == "reason") return r.parse_string(parsed.reason, e);
            if (key == "exitCode") return r.parse_i32(parsed.exit_code, e);
            if (key == "detail") return r.parse_string(parsed.detail, e);
            if (key == "affectedSessionIds") return r.parse_string_array(parsed.affected_session_ids, e);
            if (key == "timestampUnixMs") return r.parse_u64(parsed.timestamp_unix_ms, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "StageFailure") {
        err_out = "unexpected message type for StageFailure: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_token_event_json(
    std::string_view json,
    ControlTokenEventMessage& out,
    std::string& err_out) {
    ControlTokenEventMessage parsed{};
    std::string type;
    std::string fr_str;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "nodeId") return r.parse_string(parsed.node_id, e);
            if (key == "sessionId") return r.parse_string(parsed.session_id, e);
            if (key == "turnId") return r.parse_string(parsed.turn_id, e);
            if (key == "pipelineGenerationId") return r.parse_u64(parsed.pipeline_generation_id, e);
            if (key == "tokenIndex") return r.parse_u32(parsed.token_index, e);
            if (key == "tokenId") return r.parse_i32(parsed.token_id, e);
            if (key == "finishReason") return r.parse_string(fr_str, e);
            if (key == "timestampUnixMs") return r.parse_u64(parsed.timestamp_unix_ms, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "TokenEvent") {
        err_out = "unexpected message type for TokenEvent: " + type;
        return false;
    }
    if (!fr_str.empty() && !parse_finish_reason(fr_str, parsed.finish_reason)) {
        err_out = "invalid finishReason: " + fr_str;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_command_result_json(
    std::string_view json,
    ControlCommandResultMessage& out,
    std::string& err_out) {
    ControlCommandResultMessage parsed{};
    std::string type;
    bool has_pipeline_gen = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "nodeId") return r.parse_nullable_string(parsed.node_id, e);
            if (key == "commandId") return r.parse_nullable_string(parsed.command_id, e);
            if (key == "commandType") return r.parse_nullable_string(parsed.command_type, e);
            if (key == "pipelineId") return r.parse_nullable_string(parsed.pipeline_id, e);
            if (key == "pipelineGenerationId") {
                has_pipeline_gen = true;
                return r.parse_u64(parsed.pipeline_generation_id, e);
            }
            if (key == "generation") {
                uint64_t gen = 0u;
                if (!r.parse_u64(gen, e)) return false;
                if (!has_pipeline_gen) {
                    parsed.pipeline_generation_id = gen;
                }
                return true;
            }
            if (key == "stageIndex") {
                parsed.has_stage_index = true;
                return r.parse_u32(parsed.stage_index, e);
            }
            if (key == "sessionId") return r.parse_nullable_string(parsed.session_id, e);
            if (key == "phase") return r.parse_nullable_string(parsed.phase, e);
            if (key == "sequenceId") {
                parsed.has_sequence_id = true;
                return r.parse_u64(parsed.sequence_id, e);
            }
            if (key == "status") return r.parse_nullable_string(parsed.status, e);
            if (key == "progressPct") return r.parse_u32(parsed.progress_pct, e);
            if (key == "nPast") return r.parse_u32(parsed.n_past, e);
            if (key == "errorCode") return r.parse_nullable_string(parsed.error_code, e);
            if (key == "errorMessage") return r.parse_nullable_string(parsed.error_message, e);
            if (key == "retryable") return r.parse_bool(parsed.retryable, e);
            if (key == "timestampUnixMs") return r.parse_u64(parsed.timestamp_unix_ms, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "CommandResult") {
        err_out = "unexpected message type for CommandResult: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_leaving_json(
    std::string_view json,
    ControlLeavingMessage& out,
    std::string& err_out) {
    ControlLeavingMessage parsed{};
    std::string type;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "nodeId") return r.parse_string(parsed.node_id, e);
            if (key == "deadlineMs") return r.parse_u32(parsed.deadline_ms, e);
            if (key == "reason") return r.parse_string(parsed.reason, e);
            if (key == "timestampUnixMs") return r.parse_u64(parsed.timestamp_unix_ms, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "Leaving") {
        err_out = "unexpected message type for Leaving: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_registered_json(
    std::string_view json,
    ControlRegisteredMessage& out,
    std::string& err_out) {
    ControlRegisteredMessage parsed{};
    std::string type;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "nodeId") return r.parse_nullable_string(parsed.node_id, e);
            if (key == "heartbeatMs") return r.parse_u32(parsed.heartbeat_ms, e);
            if (key == "leaseMs") return r.parse_u32(parsed.lease_ms, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "Registered") {
        err_out = "unexpected message type for Registered: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_assign_pipeline_json(
    std::string_view json,
    ControlAssignPipelineMessage& out,
    std::string& err_out) {
    ControlAssignPipelineMessage parsed{};
    std::string type;
    bool has_gen = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "commandId") return r.parse_nullable_string(parsed.command_id, e);
            if (key == "pipelineId") return r.parse_nullable_string(parsed.pipeline_id, e);
            if (key == "generation") {
                has_gen = true;
                return r.parse_u64(parsed.generation, e);
            }
            if (key == "pipelineGenerationId") {
                uint64_t gen = 0u;
                if (!r.parse_u64(gen, e)) return false;
                if (!has_gen) {
                    parsed.generation = gen;
                }
                return true;
            }
            if (key == "modelId") return r.parse_nullable_string(parsed.model_id, e);
            if (key == "modelVersion") return r.parse_nullable_string(parsed.model_version, e);
            if (key == "securityMode") return r.parse_nullable_string(parsed.security_mode, e);
            if (key == "stages") {
                parsed.stages.clear();
                return r.parse_array_of_objects(
                    [&](JsonReader& sr, std::string& se) -> bool {
                        ControlAssignPipelineStage st{};
                        if (!sr.parse_object_fields(
                                [&](const std::string& skey, JsonReader& fr, std::string& fe) -> bool {
                                    if (skey == "nodeId") return fr.parse_nullable_string(st.node_id, fe);
                                    if (skey == "workerId") return fr.parse_nullable_string(st.worker_id, fe);
                                    if (skey == "role") return fr.parse_nullable_string(st.role, fe);
                                    if (skey == "stageIndex") return fr.parse_u32(st.stage_index, fe);
                                    if (skey == "startLayer") return fr.parse_u32(st.start_layer, fe);
                                    if (skey == "endLayer") return fr.parse_u32(st.end_layer, fe);
                                    if (skey == "backend") return fr.parse_nullable_string(st.backend, fe);
                                    if (skey == "gpuLayers") return fr.parse_u32(st.gpu_layers, fe);
                                    if (skey == "dataHost") return fr.parse_nullable_string(st.data_host, fe);
                                    if (skey == "dataPort") return fr.parse_nullable_u32(st.data_port, fe);
                                    return fr.skip_value(fe);
                                },
                                se)) {
                            return false;
                        }
                        parsed.stages.push_back(std::move(st));
                        return true;
                    },
                    e);
            }
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "AssignPipeline") {
        err_out = "unexpected message type for AssignPipeline: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_allocate_session_json(
    std::string_view json,
    ControlAllocateSessionMessage& out,
    std::string& err_out) {
    ControlAllocateSessionMessage parsed{};
    std::string type;
    bool has_gen = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "commandId") return r.parse_nullable_string(parsed.command_id, e);
            if (key == "sessionId") return r.parse_nullable_string(parsed.session_id, e);
            if (key == "sequenceId") return r.parse_u64(parsed.sequence_id, e);
            if (key == "pipelineId") return r.parse_nullable_string(parsed.pipeline_id, e);
            if (key == "generation") {
                has_gen = true;
                return r.parse_u64(parsed.generation, e);
            }
            if (key == "pipelineGenerationId") {
                uint64_t gen = 0u;
                if (!r.parse_u64(gen, e)) return false;
                if (!has_gen) {
                    parsed.generation = gen;
                }
                return true;
            }
            if (key == "nCtx") return r.parse_u32(parsed.n_ctx, e);
            if (key == "phase") return r.parse_nullable_string(parsed.phase, e);
            if (key == "kvCacheDataType") {
                if (!r.parse_nullable_string(parsed.kv_cache_data_type, e)) return false;
                if (parsed.kv_cache_data_type.empty()) {
                    parsed.kv_cache_data_type = "FP16";
                }
                return true;
            }
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "AllocateSession") {
        err_out = "unexpected message type for AllocateSession: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_submit_turn_json(
    std::string_view json,
    ControlSubmitTurnMessage& out,
    std::string& err_out) {
    ControlSubmitTurnMessage parsed{};
    std::string type;
    bool has_gen = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "commandId") return r.parse_nullable_string(parsed.command_id, e);
            if (key == "sessionId") return r.parse_nullable_string(parsed.session_id, e);
            if (key == "turnId") return r.parse_nullable_string(parsed.turn_id, e);
            if (key == "pipelineId") return r.parse_nullable_string(parsed.pipeline_id, e);
            if (key == "generation") {
                has_gen = true;
                return r.parse_u64(parsed.generation, e);
            }
            if (key == "pipelineGenerationId") {
                uint64_t gen = 0u;
                if (!r.parse_u64(gen, e)) return false;
                if (!has_gen) {
                    parsed.generation = gen;
                }
                return true;
            }
            if (key == "inputTokenIds") return r.parse_i32_array(parsed.input_token_ids, e);
            if (key == "startSequencePos") return r.parse_u32(parsed.start_sequence_pos, e);
            if (key == "firstTokenIndex") return r.parse_u32(parsed.first_token_index, e);
            if (key == "samplingConfig") {
                if (r.try_consume_null()) {
                    return true;
                }
                return r.parse_object_fields(
                    [&](const std::string& skey, JsonReader& sr, std::string& se) -> bool {
                        if (skey == "temperature") return sr.parse_f32(parsed.sampling_config.temperature, se);
                        if (skey == "topP") return sr.parse_f32(parsed.sampling_config.top_p, se);
                        if (skey == "topK") return sr.parse_i32(parsed.sampling_config.top_k, se);
                        if (skey == "minP") return sr.parse_f32(parsed.sampling_config.min_p, se);
                        if (skey == "repeatPenalty") return sr.parse_f32(parsed.sampling_config.repeat_penalty, se);
                        if (skey == "repeatLastN") return sr.parse_i32(parsed.sampling_config.repeat_last_n, se);
                        if (skey == "seed") return sr.parse_u64(parsed.sampling_config.seed, se);
                        if (skey == "greedy") return sr.parse_bool(parsed.sampling_config.greedy, se);
                        return sr.skip_value(se);
                    },
                    e);
            }
            if (key == "stopConfig") {
                if (r.try_consume_null()) {
                    return true;
                }
                return r.parse_object_fields(
                    [&](const std::string& skey, JsonReader& sr, std::string& se) -> bool {
                        if (skey == "eosTokenIds") return sr.parse_i32_array(parsed.stop_config.eos_token_ids, se);
                        if (skey == "maxTokens") return sr.parse_i32(parsed.stop_config.max_tokens, se);
                        if (skey == "stopSequences") return sr.parse_string_array(parsed.stop_config.stop_sequences, se);
                        return sr.skip_value(se);
                    },
                    e);
            }
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "SubmitTurn") {
        err_out = "unexpected message type for SubmitTurn: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_cancel_session_json(
    std::string_view json,
    ControlCancelSessionMessage& out,
    std::string& err_out) {
    ControlCancelSessionMessage parsed{};
    std::string type;
    bool has_gen = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "commandId") return r.parse_nullable_string(parsed.command_id, e);
            if (key == "sessionId") return r.parse_nullable_string(parsed.session_id, e);
            if (key == "turnId") return r.parse_nullable_string(parsed.turn_id, e);
            if (key == "generation") {
                has_gen = true;
                return r.parse_u64(parsed.generation, e);
            }
            if (key == "pipelineGenerationId") {
                uint64_t gen = 0u;
                if (!r.parse_u64(gen, e)) return false;
                if (!has_gen) {
                    parsed.generation = gen;
                }
                return true;
            }
            if (key == "reason") return r.parse_nullable_string(parsed.reason, e);
            if (key == "detail") return r.parse_nullable_string(parsed.detail, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "CancelSession") {
        err_out = "unexpected message type for CancelSession: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_evict_session_json(
    std::string_view json,
    ControlEvictSessionMessage& out,
    std::string& err_out) {
    ControlEvictSessionMessage parsed{};
    std::string type;
    bool has_gen = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "commandId") return r.parse_nullable_string(parsed.command_id, e);
            if (key == "sessionId") return r.parse_nullable_string(parsed.session_id, e);
            if (key == "generation") {
                has_gen = true;
                return r.parse_u64(parsed.generation, e);
            }
            if (key == "pipelineGenerationId") {
                uint64_t gen = 0u;
                if (!r.parse_u64(gen, e)) return false;
                if (!has_gen) {
                    parsed.generation = gen;
                }
                return true;
            }
            if (key == "reason") return r.parse_nullable_string(parsed.reason, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "EvictSession") {
        err_out = "unexpected message type for EvictSession: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_drain_json(
    std::string_view json,
    ControlDrainMessage& out,
    std::string& err_out) {
    ControlDrainMessage parsed{};
    std::string type;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "commandId") return r.parse_nullable_string(parsed.command_id, e);
            if (key == "deadlineMs") return r.parse_u64(parsed.deadline_ms, e);
            if (key == "force") return r.parse_bool(parsed.force, e);
            if (key == "reason") return r.parse_nullable_string(parsed.reason, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "Drain") {
        err_out = "unexpected message type for Drain: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_revocation_list_json(
    std::string_view json,
    ControlRevocationListMessage& out,
    std::string& err_out) {
    ControlRevocationListMessage parsed{};
    std::string type;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "revokedSerials") return r.parse_string_array(parsed.revoked_serials, e);
            if (key == "revokedNodeIds") return r.parse_string_array(parsed.revoked_node_ids, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "RevocationList") {
        err_out = "unexpected message type for RevocationList: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_token_ack_json(
    std::string_view json,
    ControlTokenAckMessage& out,
    std::string& err_out) {
    ControlTokenAckMessage parsed{};
    std::string type;
    bool has_gen = false;
    const bool ok = parse_json_object(
        json,
        [&](const std::string& key, JsonReader& r, std::string& e) -> bool {
            if (key == "type") return r.parse_string(type, e);
            if (key == "sessionId") return r.parse_nullable_string(parsed.session_id, e);
            if (key == "generation") {
                has_gen = true;
                return r.parse_u64(parsed.generation, e);
            }
            if (key == "pipelineGenerationId") {
                uint64_t gen = 0u;
                if (!r.parse_u64(gen, e)) return false;
                if (!has_gen) {
                    parsed.generation = gen;
                }
                return true;
            }
            if (key == "committedThroughIndex") return r.parse_u32(parsed.committed_through_index, e);
            return r.skip_value(e);
        },
        err_out);
    if (!ok) {
        return false;
    }
    if (!type.empty() && type != "TokenAck") {
        err_out = "unexpected message type for TokenAck: " + type;
        return false;
    }
    out = std::move(parsed);
    return true;
}

bool parse_coordinator_command_json(
    std::string_view json,
    CoordinatorCommandPayload& out,
    std::string& err_out) {
    std::string msg_type;
    if (!parse_control_message_type(json, msg_type, err_out)) {
        return false;
    }
    if (msg_type == "Registered") {
        ControlRegisteredMessage msg{};
        if (!parse_registered_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "AssignPipeline") {
        ControlAssignPipelineMessage msg{};
        if (!parse_assign_pipeline_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "AllocateSession") {
        ControlAllocateSessionMessage msg{};
        if (!parse_allocate_session_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "SubmitTurn") {
        ControlSubmitTurnMessage msg{};
        if (!parse_submit_turn_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "CancelSession") {
        ControlCancelSessionMessage msg{};
        if (!parse_cancel_session_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "EvictSession") {
        ControlEvictSessionMessage msg{};
        if (!parse_evict_session_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "Drain") {
        ControlDrainMessage msg{};
        if (!parse_drain_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "RevocationList") {
        ControlRevocationListMessage msg{};
        if (!parse_revocation_list_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    if (msg_type == "TokenAck") {
        ControlTokenAckMessage msg{};
        if (!parse_token_ack_json(json, msg, err_out)) return false;
        out = std::move(msg);
        return true;
    }
    err_out = "unsupported coordinator command type: " + msg_type;
    return false;
}

DaemonControlClient::~DaemonControlClient() {
    close();
}

bool DaemonControlClient::connect(
    const std::string& host,
    uint16_t port,
    const NodeIdentityFiles& identity,
    const std::string& ca_pin,
    std::string& err_out,
    int timeout_ms) {
    err_out.clear();
    close();

    if (host.empty() || port == 0u) {
        err_out = "host and port must be non-empty";
        return false;
    }
    if (!ca_pin.empty() && !verify_ca_pin(identity.ca_certificate_pem, ca_pin)) {
        err_out = "CA certificate fingerprint does not match expected ca_pin";
        return false;
    }
    if (!ensure_winsock(err_out)) {
        return false;
    }

    SslCtxPtr ctx(SSL_CTX_new(TLS_client_method()));
    if (!ctx) {
        err_out = "SSL_CTX_new failed: " + openssl_error_string();
        return false;
    }
    if (SSL_CTX_set_min_proto_version(ctx.get(), TLS1_3_VERSION) != 1) {
        err_out = "SSL_CTX_set_min_proto_version(TLS1_3_VERSION) failed: " + openssl_error_string();
        return false;
    }
    if (!load_identity_into_ctx(ctx.get(), identity, err_out)) {
        return false;
    }
    SSL_CTX_set_verify(ctx.get(), SSL_VERIFY_PEER, nullptr);

    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    const std::string port_str = std::to_string(port);
    addrinfo* raw_res = nullptr;
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &raw_res) != 0 ||
        raw_res == nullptr) {
        err_out = "failed to resolve coordinator '" + host + ":" + port_str + "'";
        return false;
    }
    AddrInfoPtr res(raw_res);

    NativeSocket connected_sock = kNativeInvalid;
    std::string last_err = "connect failed";
    for (addrinfo* rp = res.get(); rp != nullptr; rp = rp->ai_next) {
        NativeSocket s = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (s == kNativeInvalid) {
            last_err = last_socket_error_str();
            continue;
        }
        set_socket_timeout(s, timeout_ms);
        int nodelay = 1;
        ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY,
                     reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        const int addrlen = static_cast<int>(rp->ai_addrlen);
#else
        const socklen_t addrlen = rp->ai_addrlen;
#endif
        if (::connect(s, rp->ai_addr, addrlen) == 0) {
            connected_sock = s;
            break;
        }
        last_err = last_socket_error_str();
        close_native_socket(s);
    }

    if (connected_sock == kNativeInvalid) {
        err_out = "failed to connect to " + host + ":" + port_str + ": " + last_err;
        return false;
    }

    SslPtr ssl(SSL_new(ctx.get()));
    if (!ssl) {
        err_out = "SSL_new failed: " + openssl_error_string();
        close_native_socket(connected_sock);
        return false;
    }
    if (!is_ip_literal(host)) {
        SSL_set_tlsext_host_name(ssl.get(), host.c_str());
    }
    if (SSL_set_fd(ssl.get(), static_cast<int>(connected_sock)) != 1) {
        err_out = "SSL_set_fd failed: " + openssl_error_string();
        close_native_socket(connected_sock);
        return false;
    }
    if (SSL_connect(ssl.get()) != 1) {
        err_out = "mTLS 1.3 handshake failed: " + openssl_error_string();
        close_native_socket(connected_sock);
        return false;
    }
    X509Ptr peer_cert(SSL_get1_peer_certificate(ssl.get()));
    if (!peer_cert) {
        err_out = "coordinator presented no TLS certificate";
        close_native_socket(connected_sock);
        return false;
    }
    const long verify_rc = SSL_get_verify_result(ssl.get());
    if (verify_rc != X509_V_OK) {
        err_out = std::string("coordinator certificate verification failed: ") +
                  X509_verify_cert_error_string(verify_rc);
        close_native_socket(connected_sock);
        return false;
    }

    sock_ = to_handle(connected_sock);
    ssl_ctx_ = ctx.release();
    ssl_ = ssl.release();
    return true;
}

bool DaemonControlClient::send_json(std::string_view json, std::string& err_out) {
    err_out.clear();
    std::vector<uint8_t> frame;
    if (!encode_control_json_frame(json, frame, err_out)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(write_mutex_);
    if (!is_connected()) {
        err_out = "control client is not connected";
        return false;
    }

    SSL* ssl = static_cast<SSL*>(ssl_);
    const NativeSocket sock = to_native(sock_);
    std::size_t offset = 0u;
    while (offset < frame.size()) {
        const int chunk = static_cast<int>(std::min<std::size_t>(frame.size() - offset, 64u * 1024u));
        const int rc = SSL_write(ssl, frame.data() + offset, chunk);
        if (rc > 0) {
            offset += static_cast<std::size_t>(rc);
            continue;
        }
        const int ssl_err = SSL_get_error(ssl, rc);
        if (ssl_err == SSL_ERROR_WANT_READ || ssl_err == SSL_ERROR_WANT_WRITE) {
            if (!wait_socket_ready(sock, ssl_err == SSL_ERROR_WANT_WRITE, 5000, err_out)) {
                return false;
            }
            continue;
        }
        err_out = "control TLS write failed: " + openssl_error_string();
        return false;
    }
    return true;
}

bool DaemonControlClient::recv_json(
    std::string& out_json,
    int timeout_ms,
    std::string& err_out) {
    err_out.clear();
    out_json.clear();

    std::lock_guard<std::mutex> lock(read_mutex_);
    if (!is_connected()) {
        err_out = "control client is not connected";
        return false;
    }

    SSL* ssl = static_cast<SSL*>(ssl_);
    const NativeSocket sock = to_native(sock_);

    std::array<uint8_t, 4> hdr{};
    if (!read_exact_tls(ssl, sock, hdr.data(), hdr.size(), timeout_ms, err_out)) {
        return false;
    }
    const uint32_t payload_len = read_le_u32(hdr.data());
    if (payload_len == 0u || payload_len > kMaxControlJsonFrameBytes) {
        err_out = "control JSON frame length out of bounds";
        return false;
    }

    std::vector<uint8_t> buf(payload_len);
    if (!read_exact_tls(ssl, sock, buf.data(), buf.size(), timeout_ms, err_out)) {
        return false;
    }
    out_json.assign(reinterpret_cast<const char*>(buf.data()), buf.size());
    return true;
}

void DaemonControlClient::close() noexcept {
    const NativeSocket s = to_native(sock_);
    sock_ = kInvalidSock;
    if (s != kNativeInvalid) {
        close_native_socket(s);
    }

    std::scoped_lock<std::mutex, std::mutex> lock(write_mutex_, read_mutex_);
    SSL* ssl = static_cast<SSL*>(ssl_);
    SSL_CTX* ctx = static_cast<SSL_CTX*>(ssl_ctx_);
    ssl_ = nullptr;
    ssl_ctx_ = nullptr;

    if (ssl != nullptr) {
        SSL_free(ssl);
    }
    if (ctx != nullptr) {
        SSL_CTX_free(ctx);
    }
}

bool DaemonControlClient::is_connected() const noexcept {
    return ssl_ != nullptr && sock_ != kInvalidSock;
}

} // namespace gpumesh::daemon
