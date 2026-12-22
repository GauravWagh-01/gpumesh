#include "gpumesh/tcp_transport.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <thread>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/uio.h>
#include <unistd.h>
#endif

namespace gpumesh::net {

namespace {

constexpr std::size_t kMaxIoChunkBytes = 16u * 1024u * 1024u;

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kNativeInvalid = INVALID_SOCKET;
constexpr int kSendFlags = 0;

[[nodiscard]] inline SocketHandle to_handle(NativeSocket s) noexcept {
    return (s == kNativeInvalid) ? kInvalidSocket : static_cast<SocketHandle>(s);
}

[[nodiscard]] inline NativeSocket to_native(SocketHandle h) noexcept {
    return (h == kInvalidSocket) ? kNativeInvalid : static_cast<NativeSocket>(h);
}

inline void close_native(NativeSocket s) noexcept {
    if (s != kNativeInvalid) {
        ::shutdown(s, SD_BOTH);
        ::closesocket(s);
    }
}

[[nodiscard]] inline bool set_nonblocking(NativeSocket s, bool nonblocking) noexcept {
    u_long mode = nonblocking ? 1UL : 0UL;
    return ::ioctlsocket(s, FIONBIO, &mode) == 0;
}

[[nodiscard]] inline bool last_error_would_block() noexcept {
    const int err = ::WSAGetLastError();
    return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS;
}

[[nodiscard]] inline bool last_error_interrupted() noexcept {
    return ::WSAGetLastError() == WSAEINTR;
}

[[nodiscard]] inline int socket_select_nfds(NativeSocket) noexcept {
    return 0;
}

[[nodiscard]] inline int get_socket_error(NativeSocket s) noexcept {
    int err = 0;
    int len = static_cast<int>(sizeof(err));
    if (::getsockopt(s, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&err), &len) != 0) {
        return ::WSAGetLastError();
    }
    return err;
}

[[nodiscard]] inline int raw_send(NativeSocket s, const uint8_t* ptr, std::size_t chunk) noexcept {
    return ::send(s, reinterpret_cast<const char*>(ptr), static_cast<int>(chunk), kSendFlags);
}

[[nodiscard]] inline int raw_recv(NativeSocket s, uint8_t* ptr, std::size_t chunk) noexcept {
    return ::recv(s, reinterpret_cast<char*>(ptr), static_cast<int>(chunk), 0);
}

[[nodiscard]] bool send_two_buffers(NativeSocket s,
                                    const uint8_t* p1,
                                    std::size_t n1,
                                    const uint8_t* p2,
                                    std::size_t n2) noexcept {
    if (s == kNativeInvalid) {
        return false;
    }
    std::size_t off1 = 0;
    std::size_t off2 = 0;
    while (off1 < n1 || off2 < n2) {
        std::array<WSABUF, 2> bufs{};
        DWORD count = 0;
        if (off1 < n1) {
            const std::size_t rem1 = std::min(n1 - off1, kMaxIoChunkBytes);
            bufs[count].buf = const_cast<CHAR*>(reinterpret_cast<const char*>(p1 + off1));
            bufs[count].len = static_cast<ULONG>(rem1);
            ++count;
        }
        if (off2 < n2) {
            const std::size_t rem2 = std::min(n2 - off2, kMaxIoChunkBytes);
            bufs[count].buf = const_cast<CHAR*>(reinterpret_cast<const char*>(p2 + off2));
            bufs[count].len = static_cast<ULONG>(rem2);
            ++count;
        }
        DWORD bytes_sent = 0;
        const int rc = ::WSASend(s, bufs.data(), count, &bytes_sent, 0, nullptr, nullptr);
        if (rc == SOCKET_ERROR) {
            if (last_error_interrupted()) {
                continue;
            }
            return false;
        }
        if (bytes_sent == 0) {
            return false;
        }
        std::size_t consumed = static_cast<std::size_t>(bytes_sent);
        if (off1 < n1) {
            const std::size_t take1 = std::min(consumed, n1 - off1);
            off1 += take1;
            consumed -= take1;
        }
        if (off2 < n2 && consumed > 0) {
            off2 += std::min(consumed, n2 - off2);
        }
    }
    return true;
}

#else
using NativeSocket = int;
constexpr NativeSocket kNativeInvalid = -1;
#ifdef MSG_NOSIGNAL
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

[[nodiscard]] inline SocketHandle to_handle(NativeSocket s) noexcept {
    return (s < 0) ? kInvalidSocket : static_cast<SocketHandle>(s);
}

[[nodiscard]] inline NativeSocket to_native(SocketHandle h) noexcept {
    return (h == kInvalidSocket) ? kNativeInvalid : static_cast<NativeSocket>(h);
}

inline void close_native(NativeSocket s) noexcept {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
        ::close(s);
    }
}

[[nodiscard]] inline bool set_nonblocking(NativeSocket s, bool nonblocking) noexcept {
    const int flags = ::fcntl(s, F_GETFL, 0);
    if (flags < 0) {
        return false;
    }
    const int next = nonblocking ? (flags | O_NONBLOCK) : (flags & ~O_NONBLOCK);
    return ::fcntl(s, F_SETFL, next) == 0;
}

[[nodiscard]] inline bool last_error_would_block() noexcept {
    return errno == EINPROGRESS || errno == EWOULDBLOCK || errno == EAGAIN;
}

[[nodiscard]] inline bool last_error_interrupted() noexcept {
    return errno == EINTR;
}

[[nodiscard]] inline int socket_select_nfds(NativeSocket s) noexcept {
    return s + 1;
}

[[nodiscard]] inline int get_socket_error(NativeSocket s) noexcept {
    int err = 0;
    socklen_t len = static_cast<socklen_t>(sizeof(err));
    if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &err, &len) != 0) {
        return errno;
    }
    return err;
}

[[nodiscard]] inline ssize_t raw_send(NativeSocket s, const uint8_t* ptr, std::size_t chunk) noexcept {
    return ::send(s, ptr, chunk, kSendFlags);
}

[[nodiscard]] inline ssize_t raw_recv(NativeSocket s, uint8_t* ptr, std::size_t chunk) noexcept {
    return ::recv(s, ptr, chunk, 0);
}

[[nodiscard]] bool send_two_buffers(NativeSocket s,
                                    const uint8_t* p1,
                                    std::size_t n1,
                                    const uint8_t* p2,
                                    std::size_t n2) noexcept {
    if (s == kNativeInvalid) {
        return false;
    }
    std::size_t off1 = 0;
    std::size_t off2 = 0;
    while (off1 < n1 || off2 < n2) {
        std::array<struct iovec, 2> iov{};
        std::size_t count = 0;
        if (off1 < n1) {
            const std::size_t rem1 = std::min(n1 - off1, kMaxIoChunkBytes);
            iov[count].iov_base = const_cast<uint8_t*>(p1 + off1);
            iov[count].iov_len = rem1;
            ++count;
        }
        if (off2 < n2) {
            const std::size_t rem2 = std::min(n2 - off2, kMaxIoChunkBytes);
            iov[count].iov_base = const_cast<uint8_t*>(p2 + off2);
            iov[count].iov_len = rem2;
            ++count;
        }
        struct msghdr msg{};
        msg.msg_iov = iov.data();
        msg.msg_iovlen = static_cast<decltype(msg.msg_iovlen)>(count);
        const ssize_t n = ::sendmsg(s, &msg, kSendFlags);
        if (n > 0) {
            std::size_t consumed = static_cast<std::size_t>(n);
            if (off1 < n1) {
                const std::size_t take1 = std::min(consumed, n1 - off1);
                off1 += take1;
                consumed -= take1;
            }
            if (off2 < n2 && consumed > 0) {
                off2 += std::min(consumed, n2 - off2);
            }
        } else if (n < 0 && last_error_interrupted()) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}
#endif

std::mutex g_runtime_mutex;
int g_runtime_refcount = 0;

[[nodiscard]] bool acquire_runtime() noexcept {
    std::lock_guard<std::mutex> lock(g_runtime_mutex);
#ifdef _WIN32
    if (g_runtime_refcount == 0) {
        WSADATA wsa_data{};
        if (::WSAStartup(MAKEWORD(2, 2), &wsa_data) != 0) {
            return false;
        }
    }
#endif
    ++g_runtime_refcount;
    return true;
}

void release_runtime() noexcept {
    std::lock_guard<std::mutex> lock(g_runtime_mutex);
    if (g_runtime_refcount <= 0) {
        return;
    }
    --g_runtime_refcount;
#ifdef _WIN32
    if (g_runtime_refcount == 0) {
        ::WSACleanup();
    }
#endif
}

[[nodiscard]] bool apply_nodelay(NativeSocket s, bool enabled) noexcept {
    if (s == kNativeInvalid) {
        return false;
    }
    const int flag = enabled ? 1 : 0;
#ifdef _WIN32
    return ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY,
                        reinterpret_cast<const char*>(&flag),
                        static_cast<int>(sizeof(flag))) == 0;
#else
    return ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY,
                        &flag, static_cast<socklen_t>(sizeof(flag))) == 0;
#endif
}

[[nodiscard]] bool apply_timeout_option(NativeSocket s, int optname, uint32_t ms) noexcept {
    if (s == kNativeInvalid) {
        return false;
    }
#ifdef _WIN32
    const DWORD tv = static_cast<DWORD>(ms);
    return ::setsockopt(s, SOL_SOCKET, optname,
                        reinterpret_cast<const char*>(&tv),
                        static_cast<int>(sizeof(tv))) == 0;
#else
    struct timeval tv{};
    tv.tv_sec = static_cast<time_t>(ms / 1000u);
    tv.tv_usec = static_cast<suseconds_t>((ms % 1000u) * 1000u);
    return ::setsockopt(s, SOL_SOCKET, optname,
                        &tv, static_cast<socklen_t>(sizeof(tv))) == 0;
#endif
}

[[nodiscard]] bool apply_buffer_size_option(NativeSocket s, int optname, uint32_t bytes) noexcept {
    if (s == kNativeInvalid || bytes == 0u) {
        return false;
    }
    const int clamped = static_cast<int>(
        std::min<uint32_t>(bytes, static_cast<uint32_t>(std::numeric_limits<int>::max())));
#ifdef _WIN32
    return ::setsockopt(s, SOL_SOCKET, optname,
                        reinterpret_cast<const char*>(&clamped),
                        static_cast<int>(sizeof(clamped))) == 0;
#else
    return ::setsockopt(s, SOL_SOCKET, optname,
                        &clamped, static_cast<socklen_t>(sizeof(clamped))) == 0;
#endif
}

} // namespace

// ---------------------------------------------------------------------------
// SocketRuntime
// ---------------------------------------------------------------------------

SocketRuntime::SocketRuntime() noexcept : active_(acquire_runtime()) {}

SocketRuntime::~SocketRuntime() noexcept {
    if (active_) {
        release_runtime();
        active_ = false;
    }
}

SocketRuntime::SocketRuntime(SocketRuntime&& other) noexcept
    : active_(other.active_) {
    other.active_ = false;
}

SocketRuntime& SocketRuntime::operator=(SocketRuntime&& other) noexcept {
    if (this != &other) {
        if (active_) {
            release_runtime();
        }
        active_ = other.active_;
        other.active_ = false;
    }
    return *this;
}

// ---------------------------------------------------------------------------
// TcpSocket
// ---------------------------------------------------------------------------

TcpSocket::TcpSocket(SocketHandle handle) noexcept : handle_(handle) {}

TcpSocket::~TcpSocket() noexcept {
    close();
}

TcpSocket::TcpSocket(TcpSocket&& other) noexcept
    : runtime_(std::move(other.runtime_)),
      handle_(other.handle_.exchange(kInvalidSocket, std::memory_order_acq_rel)) {}

TcpSocket& TcpSocket::operator=(TcpSocket&& other) noexcept {
    if (this != &other) {
        close();
        runtime_ = std::move(other.runtime_);
        handle_.store(other.handle_.exchange(kInvalidSocket, std::memory_order_acq_rel),
                      std::memory_order_release);
    }
    return *this;
}

bool TcpSocket::valid() const noexcept {
    return handle_.load(std::memory_order_acquire) != kInvalidSocket;
}

void TcpSocket::close() noexcept {
    const SocketHandle h = handle_.exchange(kInvalidSocket, std::memory_order_acq_rel);
    if (h != kInvalidSocket) {
        close_native(to_native(h));
    }
}

bool TcpSocket::set_nodelay(bool enabled) noexcept {
    const SocketHandle h = handle_.load(std::memory_order_acquire);
    if (h == kInvalidSocket) {
        return false;
    }
    return apply_nodelay(to_native(h), enabled);
}

bool TcpSocket::set_timeouts(uint32_t recv_ms, uint32_t send_ms) noexcept {
    const SocketHandle h = handle_.load(std::memory_order_acquire);
    if (h == kInvalidSocket) {
        return false;
    }
    const NativeSocket s = to_native(h);
    const bool r_ok = apply_timeout_option(s, SO_RCVTIMEO, recv_ms);
    const bool s_ok = apply_timeout_option(s, SO_SNDTIMEO, send_ms);
    return r_ok && s_ok;
}

bool TcpSocket::set_socket_buffers(uint32_t recv_buf_bytes, uint32_t send_buf_bytes) noexcept {
    const SocketHandle h = handle_.load(std::memory_order_acquire);
    if (h == kInvalidSocket) {
        return false;
    }
    const NativeSocket s = to_native(h);
    const bool r_ok = apply_buffer_size_option(s, SO_RCVBUF, recv_buf_bytes);
    const bool s_ok = apply_buffer_size_option(s, SO_SNDBUF, send_buf_bytes);
    return r_ok && s_ok;
}

bool TcpSocket::send_all(const uint8_t* data, std::size_t size) noexcept {
    if (size == 0) {
        return valid();
    }
    if (data == nullptr) {
        return false;
    }
    const SocketHandle h = handle_.load(std::memory_order_acquire);
    if (h == kInvalidSocket) {
        return false;
    }
    const NativeSocket s = to_native(h);

    std::size_t sent_total = 0;
    while (sent_total < size) {
        const std::size_t chunk = std::min(size - sent_total, kMaxIoChunkBytes);
        const auto n = raw_send(s, data + sent_total, chunk);
        if (n > 0) {
            sent_total += static_cast<std::size_t>(n);
        } else if (n < 0 && last_error_interrupted()) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool TcpSocket::recv_all(uint8_t* data, std::size_t size) noexcept {
    if (size == 0) {
        return valid();
    }
    if (data == nullptr) {
        return false;
    }
    const SocketHandle h = handle_.load(std::memory_order_acquire);
    if (h == kInvalidSocket) {
        return false;
    }
    const NativeSocket s = to_native(h);

    std::size_t recv_total = 0;
    while (recv_total < size) {
        const std::size_t chunk = std::min(size - recv_total, kMaxIoChunkBytes);
        const auto n = raw_recv(s, data + recv_total, chunk);
        if (n > 0) {
            recv_total += static_cast<std::size_t>(n);
        } else if (n < 0 && last_error_interrupted()) {
            continue;
        } else {
            return false;
        }
    }
    return true;
}

bool TcpSocket::send_frame_view(const FrameHeader& header,
                                const uint8_t* payload,
                                std::size_t payload_size) noexcept {
    const SocketHandle h = handle_.load(std::memory_order_acquire);
    if (h == kInvalidSocket) {
        return false;
    }
    if (payload_size > 0u && payload == nullptr) {
        return false;
    }
    if (static_cast<uint64_t>(payload_size) > kMaxPayloadBytes) {
        return false;
    }

    FrameHeader checked = header;
    checked.magic = kWireMagic;
    checked.version = kWireVersion;
    checked.payload_length = static_cast<uint64_t>(payload_size);

    ValidationError err = ValidationError::NONE;
    if (!validate_header(checked, err)) {
        return false;
    }

    std::array<uint8_t, kWireHeaderSize> raw_header{};
    encode_header(checked, raw_header);

    return send_two_buffers(to_native(h),
                            raw_header.data(),
                            raw_header.size(),
                            payload,
                            payload_size);
}

bool TcpSocket::recv_frame_into(FrameHeader& out_header,
                                std::vector<uint8_t>& out_payload,
                                ValidationError& out_error) noexcept {
    out_error = ValidationError::NONE;
    out_payload.clear();

    if (!valid()) {
        return false;
    }

    std::array<uint8_t, kWireHeaderSize> raw_header{};
    if (!recv_all(raw_header.data(), raw_header.size())) {
        return false;
    }

    if (!decode_header(raw_header.data(), raw_header.size(), out_header, out_error)) {
        return false;
    }

    if (out_header.payload_length > kMaxPayloadBytes) {
        out_error = ValidationError::PAYLOAD_TOO_LARGE;
        return false;
    }

    if (out_header.payload_length > 0u) {
        const auto len = static_cast<std::size_t>(out_header.payload_length);
        try {
            if (len > out_payload.capacity()) {
                out_payload.reserve(len);
            }
            out_payload.resize(len);
        } catch (...) {
            out_error = ValidationError::PAYLOAD_TOO_LARGE;
            out_payload.clear();
            return false;
        }
        if (!recv_all(out_payload.data(), len)) {
            out_payload.clear();
            return false;
        }
    }

    return true;
}

bool TcpSocket::send_frame(const FrameHeader& header,
                           const std::vector<uint8_t>& payload) noexcept {
    return send_frame_view(header, payload.data(), payload.size());
}

bool TcpSocket::recv_frame(FrameHeader& out_header,
                           std::vector<uint8_t>& out_payload,
                           ValidationError& out_error) noexcept {
    return recv_frame_into(out_header, out_payload, out_error);
}

// ---------------------------------------------------------------------------
// TcpServer
// ---------------------------------------------------------------------------

TcpServer::~TcpServer() noexcept {
    close();
}

TcpServer::TcpServer(TcpServer&& other) noexcept
    : runtime_(std::move(other.runtime_)),
      handle_(other.handle_.exchange(kInvalidSocket, std::memory_order_acq_rel)),
      local_port_(other.local_port_) {
    other.local_port_ = 0;
}

TcpServer& TcpServer::operator=(TcpServer&& other) noexcept {
    if (this != &other) {
        close();
        runtime_ = std::move(other.runtime_);
        handle_.store(other.handle_.exchange(kInvalidSocket, std::memory_order_acq_rel),
                      std::memory_order_release);
        local_port_ = other.local_port_;
        other.local_port_ = 0;
    }
    return *this;
}

bool TcpServer::bind_and_listen(const std::string& host, uint16_t port, int backlog) {
    close();

    if (!runtime_.initialized()) {
        return false;
    }

    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_PASSIVE;

    const std::string port_str = std::to_string(port);
    const char* node = host.empty() ? nullptr : host.c_str();

    struct addrinfo* res = nullptr;
    if (::getaddrinfo(node, port_str.c_str(), &hints, &res) != 0 || res == nullptr) {
        return false;
    }

    NativeSocket listen_sock = kNativeInvalid;
    uint16_t bound_port = 0;

    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        NativeSocket s = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (s == kNativeInvalid) {
            continue;
        }

        const int reuse = 1;
#ifdef _WIN32
        ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR,
                     reinterpret_cast<const char*>(&reuse),
                     static_cast<int>(sizeof(reuse)));
#else
        ::setsockopt(s, SOL_SOCKET, SO_REUSEADDR,
                     &reuse, static_cast<socklen_t>(sizeof(reuse)));
#endif

        if (::bind(s, p->ai_addr, static_cast<socklen_t>(p->ai_addrlen)) != 0) {
            close_native(s);
            continue;
        }

        if (::listen(s, backlog) != 0) {
            close_native(s);
            continue;
        }

        struct sockaddr_storage ss{};
        socklen_t ss_len = static_cast<socklen_t>(sizeof(ss));
        if (::getsockname(s, reinterpret_cast<struct sockaddr*>(&ss), &ss_len) == 0) {
            if (ss.ss_family == AF_INET) {
                const auto* sin = reinterpret_cast<const struct sockaddr_in*>(&ss);
                bound_port = ntohs(sin->sin_port);
            } else if (ss.ss_family == AF_INET6) {
                const auto* sin6 = reinterpret_cast<const struct sockaddr_in6*>(&ss);
                bound_port = ntohs(sin6->sin6_port);
            }
        }

        listen_sock = s;
        break;
    }

    ::freeaddrinfo(res);

    if (listen_sock == kNativeInvalid) {
        return false;
    }

    handle_.store(to_handle(listen_sock), std::memory_order_release);
    local_port_ = bound_port;
    return true;
}

uint16_t TcpServer::local_port() const noexcept {
    return local_port_;
}

bool TcpServer::valid() const noexcept {
    return handle_.load(std::memory_order_acquire) != kInvalidSocket;
}

TcpSocket TcpServer::accept_one(uint32_t timeout_ms) noexcept {
    const SocketHandle h = handle_.load(std::memory_order_acquire);
    if (h == kInvalidSocket) {
        return TcpSocket{};
    }
    const NativeSocket listen_sock = to_native(h);

    fd_set read_fds;
    FD_ZERO(&read_fds);
    FD_SET(listen_sock, &read_fds);

    struct timeval tv{};
    tv.tv_sec = static_cast<long>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<long>((timeout_ms % 1000u) * 1000u);

    int ready = 0;
    do {
        ready = ::select(socket_select_nfds(listen_sock), &read_fds, nullptr, nullptr, &tv);
    } while (ready < 0 && last_error_interrupted());

    if (ready <= 0) {
        return TcpSocket{};
    }

    if (handle_.load(std::memory_order_acquire) == kInvalidSocket) {
        return TcpSocket{};
    }

    struct sockaddr_storage peer_addr{};
    socklen_t peer_len = static_cast<socklen_t>(sizeof(peer_addr));
    NativeSocket client = ::accept(listen_sock,
                                   reinterpret_cast<struct sockaddr*>(&peer_addr),
                                   &peer_len);
    if (client == kNativeInvalid) {
        return TcpSocket{};
    }

    (void)apply_nodelay(client, true);
    return TcpSocket(to_handle(client));
}

void TcpServer::close() noexcept {
    const SocketHandle h = handle_.exchange(kInvalidSocket, std::memory_order_acq_rel);
    local_port_ = 0;
    if (h != kInvalidSocket) {
        close_native(to_native(h));
    }
}

// ---------------------------------------------------------------------------
// TcpClient
// ---------------------------------------------------------------------------

TcpSocket TcpClient::connect(const std::string& host,
                             uint16_t port,
                             uint32_t timeout_ms,
                             int max_retries,
                             uint32_t retry_delay_ms) {
    SocketRuntime runtime;
    if (!runtime.initialized() || host.empty() || port == 0) {
        return TcpSocket{};
    }

    const int attempts = std::max(1, max_retries + 1);
    const std::string port_str = std::to_string(port);

    for (int attempt = 0; attempt < attempts; ++attempt) {
        struct addrinfo hints{};
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        hints.ai_protocol = IPPROTO_TCP;

        struct addrinfo* res = nullptr;
        if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) == 0 && res != nullptr) {
            for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
                NativeSocket s = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
                if (s == kNativeInvalid) {
                    continue;
                }

                bool connected = false;
                if (set_nonblocking(s, true)) {
                    const int rc = ::connect(s, p->ai_addr, static_cast<socklen_t>(p->ai_addrlen));
                    if (rc == 0) {
                        connected = true;
                    } else if (last_error_would_block()) {
                        fd_set write_fds;
                        fd_set except_fds;
                        FD_ZERO(&write_fds);
                        FD_ZERO(&except_fds);
                        FD_SET(s, &write_fds);
                        FD_SET(s, &except_fds);

                        struct timeval tv{};
                        tv.tv_sec = static_cast<long>(timeout_ms / 1000u);
                        tv.tv_usec = static_cast<long>((timeout_ms % 1000u) * 1000u);

                        int ready = 0;
                        do {
                            ready = ::select(socket_select_nfds(s), nullptr, &write_fds, &except_fds, &tv);
                        } while (ready < 0 && last_error_interrupted());

                        if (ready > 0 && FD_ISSET(s, &write_fds) && get_socket_error(s) == 0) {
                            connected = true;
                        }
                    }
                }

                if (connected) {
                    (void)set_nonblocking(s, false);
                    (void)apply_nodelay(s, true);
                    (void)apply_timeout_option(s, SO_RCVTIMEO, timeout_ms);
                    (void)apply_timeout_option(s, SO_SNDTIMEO, timeout_ms);
                    ::freeaddrinfo(res);
                    return TcpSocket(to_handle(s));
                }

                close_native(s);
            }
            ::freeaddrinfo(res);
        }

        if (attempt + 1 < attempts && retry_delay_ms > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms));
        }
    }

    return TcpSocket{};
}

} // namespace gpumesh::net
