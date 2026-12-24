#include "gpumesh/worker_daemon.hpp"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>

#include "gpumesh/wire_protocol.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <afunix.h>
#include <windows.h>
#include <bcrypt.h>
#else
#include <fstream>
#include <poll.h>
#include <random>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace gpumesh::daemon {

namespace {

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kNativeInvalidSocket = INVALID_SOCKET;

NativeSocket to_native(gpumesh::net::SocketHandle h) noexcept {
    return static_cast<NativeSocket>(h);
}

gpumesh::net::SocketHandle from_native(NativeSocket s) noexcept {
    return (s == INVALID_SOCKET) ? gpumesh::net::kInvalidSocket
                                 : static_cast<gpumesh::net::SocketHandle>(s);
}

void close_native_socket(gpumesh::net::SocketHandle& h) noexcept {
    if (h != gpumesh::net::kInvalidSocket) {
        closesocket(to_native(h));
        h = gpumesh::net::kInvalidSocket;
    }
}

int last_socket_error() noexcept {
    return WSAGetLastError();
}

bool wait_readable(NativeSocket sock, uint32_t timeout_ms, int& out_err) noexcept {
    fd_set readfds;
    FD_ZERO(&readfds);
    FD_SET(sock, &readfds);

    timeval tv{};
    tv.tv_sec = static_cast<long>(timeout_ms / 1000u);
    tv.tv_usec = static_cast<long>((timeout_ms % 1000u) * 1000u);

    const int rc = select(0, &readfds, nullptr, nullptr, &tv);
    if (rc == SOCKET_ERROR) {
        out_err = WSAGetLastError();
        return false;
    }
    if (rc == 0) {
        out_err = WSAETIMEDOUT;
        return false;
    }
    return FD_ISSET(sock, &readfds) != 0;
}
#else
using NativeSocket = int;
constexpr NativeSocket kNativeInvalidSocket = -1;

NativeSocket to_native(gpumesh::net::SocketHandle h) noexcept {
    return static_cast<NativeSocket>(h);
}

gpumesh::net::SocketHandle from_native(NativeSocket s) noexcept {
    return (s < 0) ? gpumesh::net::kInvalidSocket
                   : static_cast<gpumesh::net::SocketHandle>(s);
}

void close_native_socket(gpumesh::net::SocketHandle& h) noexcept {
    if (h != gpumesh::net::kInvalidSocket) {
        close(to_native(h));
        h = gpumesh::net::kInvalidSocket;
    }
}

int last_socket_error() noexcept {
    return errno;
}

bool wait_readable(NativeSocket sock, uint32_t timeout_ms, int& out_err) noexcept {
    pollfd pfd{};
    pfd.fd = sock;
    pfd.events = POLLIN;
    const int rc = poll(&pfd, 1, static_cast<int>(timeout_ms));
    if (rc < 0) {
        out_err = errno;
        return false;
    }
    if (rc == 0) {
        out_err = ETIMEDOUT;
        return false;
    }
    return (pfd.revents & POLLIN) != 0;
}
#endif

bool send_all_native(NativeSocket sock, const uint8_t* data, std::size_t len) noexcept {
    std::size_t total_sent = 0u;
    while (total_sent < len) {
        const std::size_t remaining = len - total_sent;
#ifdef _WIN32
        const int chunk = static_cast<int>(
            std::min<std::size_t>(remaining, static_cast<std::size_t>(std::numeric_limits<int>::max())));
        const int rc = send(sock, reinterpret_cast<const char*>(data + total_sent), chunk, 0);
        if (rc == SOCKET_ERROR || rc <= 0) {
            return false;
        }
        total_sent += static_cast<std::size_t>(rc);
#else
        const ssize_t rc = send(sock, data + total_sent, remaining, 0);
        if (rc <= 0) {
            return false;
        }
        total_sent += static_cast<std::size_t>(rc);
#endif
    }
    return true;
}

bool recv_all_native(NativeSocket sock, uint8_t* data, std::size_t len) noexcept {
    std::size_t total_recvd = 0u;
    while (total_recvd < len) {
        const std::size_t remaining = len - total_recvd;
#ifdef _WIN32
        const int chunk = static_cast<int>(
            std::min<std::size_t>(remaining, static_cast<std::size_t>(std::numeric_limits<int>::max())));
        const int rc = recv(sock, reinterpret_cast<char*>(data + total_recvd), chunk, 0);
        if (rc == SOCKET_ERROR || rc <= 0) {
            return false;
        }
        total_recvd += static_cast<std::size_t>(rc);
#else
        const ssize_t rc = recv(sock, data + total_recvd, remaining, 0);
        if (rc <= 0) {
            return false;
        }
        total_recvd += static_cast<std::size_t>(rc);
#endif
    }
    return true;
}

bool send_ipc_frame_on_socket(NativeSocket sock,
                              IpcMessageType type,
                              const std::vector<uint8_t>& payload,
                              std::string& err_out) {
    std::vector<uint8_t> encoded;
    if (!encode_ipc_frame(type, payload.data(), payload.size(), encoded, err_out)) {
        return false;
    }
    if (!send_all_native(sock, encoded.data(), encoded.size())) {
        err_out = "failed to send IPC frame (err=" + std::to_string(last_socket_error()) + ")";
        return false;
    }
    return true;
}

bool recv_ipc_frame_on_socket(NativeSocket sock, IpcFrame& out_frame, std::string& err_out) {
    std::array<uint8_t, kIpcFrameHeaderSize> header{};
    if (!recv_all_native(sock, header.data(), header.size())) {
        err_out = "failed to receive IPC frame header (err=" + std::to_string(last_socket_error()) + ")";
        return false;
    }

    uint32_t payload_len = 0u;
    IpcMessageType type = IpcMessageType::HEALTH;
    if (!validate_ipc_frame_header(header.data(), header.size(), payload_len, type, err_out)) {
        return false;
    }

    out_frame.type = type;
    out_frame.payload.resize(payload_len);
    if (payload_len > 0u) {
        if (!recv_all_native(sock, out_frame.payload.data(), out_frame.payload.size())) {
            err_out = "failed to receive IPC frame payload (err=" + std::to_string(last_socket_error()) + ")";
            return false;
        }
    }
    return true;
}

bool populate_unix_addr(const std::filesystem::path& socket_path,
                        sockaddr_un& out_addr,
                        std::string& err_out) {
    const std::string path_str = socket_path.string();
    if (path_str.empty() || path_str.size() >= sizeof(out_addr.sun_path)) {
        err_out = "invalid or oversized AF_UNIX socket path: " + path_str;
        return false;
    }
    std::memset(&out_addr, 0, sizeof(out_addr));
    out_addr.sun_family = AF_UNIX;
    std::memcpy(out_addr.sun_path, path_str.data(), path_str.size());
    out_addr.sun_path[path_str.size()] = '\0';
    return true;
}

} // namespace

const char* ipc_message_type_name(IpcMessageType type) noexcept {
    switch (type) {
    case IpcMessageType::HELLO:
        return "HELLO";
    case IpcMessageType::LOAD_SHARD:
        return "LOAD_SHARD";
    case IpcMessageType::RESERVE_SESSION:
        return "RESERVE_SESSION";
    case IpcMessageType::SUBMIT_TURN:
        return "SUBMIT_TURN";
    case IpcMessageType::CANCEL_SESSION:
        return "CANCEL_SESSION";
    case IpcMessageType::EVICT_SESSION:
        return "EVICT_SESSION";
    case IpcMessageType::TOKEN_ACK:
        return "TOKEN_ACK";
    case IpcMessageType::SHUTDOWN:
        return "SHUTDOWN";
    case IpcMessageType::LOAD_RESULT:
        return "LOAD_RESULT";
    case IpcMessageType::SESSION_RESULT:
        return "SESSION_RESULT";
    case IpcMessageType::TOKEN_EVENT:
        return "TOKEN_EVENT";
    case IpcMessageType::STAGE_FAILURE:
        return "STAGE_FAILURE";
    case IpcMessageType::HEALTH:
        return "HEALTH";
    }
    return "UNKNOWN";
}

bool validate_ipc_frame_header(const uint8_t* header_bytes,
                               std::size_t header_len,
                               uint32_t& out_payload_len,
                               IpcMessageType& out_type,
                               std::string& err_out) noexcept {
    if (header_bytes == nullptr || header_len < kIpcFrameHeaderSize) {
        err_out = "IPC frame header too short";
        return false;
    }

    const uint32_t payload_len = gpumesh::detail::read_le_u32(header_bytes);
    if (payload_len > kMaxIpcPayloadBytes) {
        err_out = "IPC frame payload exceeds 16 MiB limit";
        return false;
    }

    const uint16_t raw_type = gpumesh::detail::read_le_u16(header_bytes + 4);
    if (!is_valid_ipc_message_type(raw_type)) {
        err_out = "invalid IPC message type";
        return false;
    }

    out_payload_len = payload_len;
    out_type = static_cast<IpcMessageType>(raw_type);
    return true;
}

bool encode_ipc_frame(IpcMessageType type,
                      const uint8_t* payload,
                      std::size_t payload_size,
                      std::vector<uint8_t>& out_bytes,
                      std::string& err_out) {
    if (!is_valid_ipc_message_type(static_cast<uint16_t>(type))) {
        err_out = "cannot encode invalid IPC message type";
        return false;
    }
    if (payload_size > kMaxIpcPayloadBytes) {
        err_out = "IPC payload exceeds 16 MiB limit";
        return false;
    }
    if (payload_size > 0u && payload == nullptr) {
        err_out = "IPC payload pointer is null for non-zero size";
        return false;
    }

    out_bytes.resize(kIpcFrameHeaderSize + payload_size);
    gpumesh::detail::write_le_u32(out_bytes.data(), static_cast<uint32_t>(payload_size));
    gpumesh::detail::write_le_u16(out_bytes.data() + 4, static_cast<uint16_t>(type));
    if (payload_size > 0u) {
        std::memcpy(out_bytes.data() + kIpcFrameHeaderSize, payload, payload_size);
    }
    return true;
}

bool decode_ipc_frame(const uint8_t* data,
                      std::size_t size,
                      IpcFrame& out_frame,
                      std::string& err_out) {
    uint32_t payload_len = 0u;
    IpcMessageType type = IpcMessageType::HEALTH;
    if (!validate_ipc_frame_header(data, size, payload_len, type, err_out)) {
        return false;
    }
    if (size < kIpcFrameHeaderSize + static_cast<std::size_t>(payload_len)) {
        err_out = "truncated IPC frame payload";
        return false;
    }

    out_frame.type = type;
    out_frame.payload.assign(data + kIpcFrameHeaderSize,
                             data + kIpcFrameHeaderSize + payload_len);
    return true;
}

// Defined in local_ipc.cpp (declared in local_ipc.hpp, which cannot be included
// alongside worker_daemon.hpp due to conflicting IpcMessageType definitions).
[[nodiscard]] bool constant_time_equal_bytes(const uint8_t* a,
                                             const uint8_t* b,
                                             std::size_t len) noexcept;

std::array<uint8_t, kLaunchTokenSize> generate_launch_token() {
    std::array<uint8_t, kLaunchTokenSize> token{};
#ifdef _WIN32
    const NTSTATUS status = ::BCryptGenRandom(
        nullptr,
        token.data(),
        static_cast<ULONG>(token.size()),
        BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (status < 0) {
        throw std::runtime_error("BCryptGenRandom failed while generating launch token");
    }
#else
    std::ifstream urandom("/dev/urandom", std::ios::binary);
    if (urandom.is_open()) {
        urandom.read(reinterpret_cast<char*>(token.data()),
                     static_cast<std::streamsize>(token.size()));
        if (urandom.gcount() == static_cast<std::streamsize>(token.size())) {
            return token;
        }
    }
    std::random_device rd;
    for (std::size_t i = 0u; i < token.size(); i += 4u) {
        const unsigned int v = rd();
        token[i] = static_cast<uint8_t>(v & 0xFFu);
        token[i + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        token[i + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        token[i + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    }
#endif
    return token;
}

bool verify_launch_token(const std::array<uint8_t, kLaunchTokenSize>& expected,
                         const uint8_t* presented,
                         std::size_t presented_len) noexcept {
    if (presented == nullptr || presented_len != kLaunchTokenSize) {
        return false;
    }
    return constant_time_equal_bytes(expected.data(), presented, kLaunchTokenSize);
}

std::vector<uint8_t> encode_hello_payload(
    const std::array<uint8_t, kLaunchTokenSize>& launch_token,
    uint32_t pid,
    uint16_t ipc_version) {
    std::vector<uint8_t> payload(kHelloPayloadSize);
    std::memcpy(payload.data(), launch_token.data(), kLaunchTokenSize);
    gpumesh::detail::write_le_u32(payload.data() + kLaunchTokenSize, pid);
    gpumesh::detail::write_le_u16(payload.data() + kLaunchTokenSize + 4u, ipc_version);
    return payload;
}

bool decode_hello_payload(const std::vector<uint8_t>& payload,
                          std::array<uint8_t, kLaunchTokenSize>& out_token,
                          uint32_t& out_pid,
                          uint16_t& out_ipc_version,
                          std::string& err_out) noexcept {
    if (payload.size() != kHelloPayloadSize) {
        err_out = "invalid HELLO payload size";
        return false;
    }
    std::memcpy(out_token.data(), payload.data(), kLaunchTokenSize);
    out_pid = gpumesh::detail::read_le_u32(payload.data() + kLaunchTokenSize);
    out_ipc_version = gpumesh::detail::read_le_u16(payload.data() + kLaunchTokenSize + 4u);
    return true;
}

bool verify_hello_frame(const IpcFrame& frame,
                        const std::array<uint8_t, kLaunchTokenSize>& expected_token,
                        uint32_t& out_pid,
                        uint16_t& out_ipc_version,
                        std::string& err_out) noexcept {
    if (frame.type != IpcMessageType::HELLO) {
        err_out = "expected HELLO frame";
        return false;
    }
    std::array<uint8_t, kLaunchTokenSize> presented_token{};
    if (!decode_hello_payload(frame.payload, presented_token, out_pid, out_ipc_version, err_out)) {
        return false;
    }
    if (!verify_launch_token(expected_token, presented_token.data(), presented_token.size())) {
        err_out = "HELLO launch token mismatch";
        return false;
    }
    return true;
}

LocalWorkerIpc::LocalWorkerIpc(std::filesystem::path socket_path)
    : socket_path_(std::move(socket_path)) {}

LocalWorkerIpc::~LocalWorkerIpc() noexcept {
    close();
}

bool LocalWorkerIpc::listen(std::string& err_out, int* out_sys_err) {
    close();

    if (!runtime_.initialized()) {
        err_out = "socket runtime not initialized";
        return false;
    }

    const std::filesystem::path parent = socket_path_.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            err_out = "failed to create socket parent directory: " + ec.message();
            return false;
        }
#ifndef _WIN32
        if (chmod(parent.c_str(), S_IRWXU) != 0) {
            if (out_sys_err != nullptr) {
                *out_sys_err = errno;
            }
            err_out = "failed to set 0700 permissions on socket directory";
            return false;
        }
#endif
    }

    std::error_code rm_ec;
    std::filesystem::remove(socket_path_, rm_ec);

    sockaddr_un addr{};
    if (!populate_unix_addr(socket_path_, addr, err_out)) {
        return false;
    }

    const NativeSocket raw = socket(AF_UNIX, SOCK_STREAM, 0);
    if (raw == kNativeInvalidSocket) {
        const int err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = err;
        }
        err_out = "AF_UNIX socket() failed (err=" + std::to_string(err) + ")";
        return false;
    }

#ifdef _WIN32
    const int addr_len = static_cast<int>(sizeof(addr));
#else
    const socklen_t addr_len = static_cast<socklen_t>(sizeof(addr));
#endif

    if (bind(raw, reinterpret_cast<const sockaddr*>(&addr), addr_len) != 0) {
        const int err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = err;
        }
        err_out = "AF_UNIX bind() failed (err=" + std::to_string(err) + ")";
        gpumesh::net::SocketHandle tmp = from_native(raw);
        close_native_socket(tmp);
        return false;
    }

    if (::listen(raw, 4) != 0) {
        const int err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = err;
        }
        err_out = "AF_UNIX listen() failed (err=" + std::to_string(err) + ")";
        gpumesh::net::SocketHandle tmp = from_native(raw);
        close_native_socket(tmp);
        std::filesystem::remove(socket_path_, rm_ec);
        return false;
    }

    listen_sock_ = from_native(raw);
    return true;
}

bool LocalWorkerIpc::accept_and_authenticate(
    const std::array<uint8_t, kLaunchTokenSize>& expected_token,
    uint32_t timeout_ms,
    uint32_t& out_worker_pid,
    uint16_t& out_ipc_version,
    std::string& err_out) {
    if (!is_listening()) {
        err_out = "LocalWorkerIpc is not listening";
        return false;
    }

    close_client();

    if (timeout_ms > 0u) {
        int wait_err = 0;
        if (!wait_readable(to_native(listen_sock_), timeout_ms, wait_err)) {
            err_out = "accept timed out or failed (err=" + std::to_string(wait_err) + ")";
            return false;
        }
    }

    const NativeSocket accepted = accept(to_native(listen_sock_), nullptr, nullptr);
    if (accepted == kNativeInvalidSocket) {
        err_out = "AF_UNIX accept() failed (err=" + std::to_string(last_socket_error()) + ")";
        return false;
    }

    gpumesh::net::SocketHandle accepted_handle = from_native(accepted);
    IpcFrame hello_frame;
    if (!recv_ipc_frame_on_socket(accepted, hello_frame, err_out)) {
        close_native_socket(accepted_handle);
        return false;
    }

    if (!verify_hello_frame(hello_frame, expected_token, out_worker_pid, out_ipc_version, err_out)) {
        close_native_socket(accepted_handle);
        return false;
    }

    client_sock_ = accepted_handle;
    return true;
}

bool LocalWorkerIpc::send_frame(IpcMessageType type,
                                const std::vector<uint8_t>& payload,
                                std::string& err_out) {
    if (!has_client()) {
        err_out = "no authenticated worker client connected";
        return false;
    }
    return send_ipc_frame_on_socket(to_native(client_sock_), type, payload, err_out);
}

bool LocalWorkerIpc::recv_frame(IpcFrame& out_frame, std::string& err_out) {
    if (!has_client()) {
        err_out = "no authenticated worker client connected";
        return false;
    }
    return recv_ipc_frame_on_socket(to_native(client_sock_), out_frame, err_out);
}

void LocalWorkerIpc::close_client() noexcept {
    close_native_socket(client_sock_);
}

void LocalWorkerIpc::close() noexcept {
    close_client();
    if (listen_sock_ != gpumesh::net::kInvalidSocket) {
        close_native_socket(listen_sock_);
        std::error_code ec;
        std::filesystem::remove(socket_path_, ec);
    }
}

bool LocalWorkerIpc::is_listening() const noexcept {
    return listen_sock_ != gpumesh::net::kInvalidSocket;
}

bool LocalWorkerIpc::has_client() const noexcept {
    return client_sock_ != gpumesh::net::kInvalidSocket;
}

LocalWorkerIpcClient::~LocalWorkerIpcClient() noexcept {
    close();
}

bool LocalWorkerIpcClient::connect(const std::filesystem::path& socket_path,
                                   std::string& err_out,
                                   int* out_sys_err) {
    close();

    if (!runtime_.initialized()) {
        err_out = "socket runtime not initialized";
        return false;
    }

    sockaddr_un addr{};
    if (!populate_unix_addr(socket_path, addr, err_out)) {
        return false;
    }

    const NativeSocket raw = socket(AF_UNIX, SOCK_STREAM, 0);
    if (raw == kNativeInvalidSocket) {
        const int err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = err;
        }
        err_out = "AF_UNIX client socket() failed (err=" + std::to_string(err) + ")";
        return false;
    }

#ifdef _WIN32
    const int addr_len = static_cast<int>(sizeof(addr));
#else
    const socklen_t addr_len = static_cast<socklen_t>(sizeof(addr));
#endif

    if (::connect(raw, reinterpret_cast<const sockaddr*>(&addr), addr_len) != 0) {
        const int err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = err;
        }
        err_out = "AF_UNIX connect() failed (err=" + std::to_string(err) + ")";
        gpumesh::net::SocketHandle tmp = from_native(raw);
        close_native_socket(tmp);
        return false;
    }

    sock_ = from_native(raw);
    return true;
}

bool LocalWorkerIpcClient::authenticate(
    const std::array<uint8_t, kLaunchTokenSize>& launch_token,
    uint32_t pid,
    uint16_t ipc_version,
    std::string& err_out) {
    if (!connected()) {
        err_out = "client is not connected";
        return false;
    }
    const std::vector<uint8_t> payload = encode_hello_payload(launch_token, pid, ipc_version);
    return send_frame(IpcMessageType::HELLO, payload, err_out);
}

bool LocalWorkerIpcClient::send_frame(IpcMessageType type,
                                      const std::vector<uint8_t>& payload,
                                      std::string& err_out) {
    if (!connected()) {
        err_out = "client is not connected";
        return false;
    }
    return send_ipc_frame_on_socket(to_native(sock_), type, payload, err_out);
}

bool LocalWorkerIpcClient::recv_frame(IpcFrame& out_frame, std::string& err_out) {
    if (!connected()) {
        err_out = "client is not connected";
        return false;
    }
    return recv_ipc_frame_on_socket(to_native(sock_), out_frame, err_out);
}

void LocalWorkerIpcClient::close() noexcept {
    close_native_socket(sock_);
}

bool LocalWorkerIpcClient::connected() const noexcept {
    return sock_ != gpumesh::net::kInvalidSocket;
}

CrashSupervisor::CrashSupervisor(CrashSupervisorConfig config) noexcept
    : config_(config) {}

void CrashSupervisor::prune_old_crashes(TimePoint now) {
    while (!crash_timestamps_.empty()) {
        const auto elapsed = now - crash_timestamps_.front();
        if (elapsed > config_.crash_window) {
            crash_timestamps_.pop_front();
        } else {
            break;
        }
    }
}

void CrashSupervisor::record_crash(TimePoint now) {
    prune_old_crashes(now);
    crash_timestamps_.push_back(now);
    ++restart_attempt_;
    if (crash_timestamps_.size() >= config_.max_crashes_in_window) {
        quarantined_ = true;
    }
}

std::size_t CrashSupervisor::crashes_in_window(TimePoint now) const {
    std::size_t count = 0u;
    for (const auto& ts : crash_timestamps_) {
        if ((now - ts) <= config_.crash_window) {
            ++count;
        }
    }
    return count;
}

void CrashSupervisor::resume() noexcept {
    quarantined_ = false;
    crash_timestamps_.clear();
    restart_attempt_ = 0u;
}

void CrashSupervisor::record_coordinator_contact(TimePoint now) noexcept {
    has_coordinator_contact_ = true;
    last_coordinator_contact_ = now;
}

bool CrashSupervisor::is_lease_expired(TimePoint now) const noexcept {
    if (!has_coordinator_contact_) {
        return true;
    }
    return (now - last_coordinator_contact_) >= config_.coordinator_lease_timeout;
}

void CrashSupervisor::record_progress(uint64_t layer_counter, TimePoint now) noexcept {
    if (!has_progress_ || layer_counter != last_layer_counter_) {
        has_progress_ = true;
        last_layer_counter_ = layer_counter;
        last_progress_time_ = now;
    }
}

bool CrashSupervisor::is_hang_detected(bool has_queued_work, TimePoint now) const noexcept {
    if (!has_queued_work || !has_progress_) {
        return false;
    }
    const auto threshold = config_.is_cpu_or_mixed_offload
                               ? config_.cpu_hang_timeout
                               : config_.gpu_hang_timeout;
    return (now - last_progress_time_) >= threshold;
}

void CrashSupervisor::reset_progress() noexcept {
    has_progress_ = false;
    last_layer_counter_ = 0u;
    last_progress_time_ = TimePoint{};
}

} // namespace gpumesh::daemon
