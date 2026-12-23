#include "gpumesh/local_ipc.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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
#include <afunix.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <fstream>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace gpumesh::daemon {

namespace {

inline constexpr std::uintptr_t kInvalidHandle = static_cast<std::uintptr_t>(-1);
inline constexpr std::size_t kMaxStringBytes = 1024u * 1024u;
inline constexpr std::size_t kMaxVectorItems = 65536u;

#ifdef _WIN32
using NativeSocket = SOCKET;
constexpr NativeSocket kNativeInvalid = INVALID_SOCKET;

void ensure_winsock() {
    static std::once_flag flag;
    static bool ok = false;
    std::call_once(flag, []() {
        WSADATA wsa{};
        ok = (::WSAStartup(MAKEWORD(2, 2), &wsa) == 0);
    });
    if (!ok) {
        throw std::runtime_error("WSAStartup failed");
    }
}

[[nodiscard]] NativeSocket to_native(std::uintptr_t h) noexcept {
    return (h == kInvalidHandle) ? kNativeInvalid : static_cast<NativeSocket>(h);
}

[[nodiscard]] std::uintptr_t to_handle(NativeSocket s) noexcept {
    return (s == kNativeInvalid) ? kInvalidHandle : static_cast<std::uintptr_t>(s);
}

void close_native_socket(NativeSocket s) noexcept {
    if (s != kNativeInvalid) {
        ::shutdown(s, SD_BOTH);
        ::closesocket(s);
    }
}

[[nodiscard]] int last_socket_error() noexcept {
    return ::WSAGetLastError();
}

[[nodiscard]] bool wait_readable(NativeSocket s, int timeout_ms, std::string& err_out) {
    if (timeout_ms < 0) {
        return true;
    }
    fd_set readfds;
    FD_ZERO(&readfds);
    FD_SET(s, &readfds);
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    const int rc = ::select(0, &readfds, nullptr, nullptr, &tv);
    if (rc < 0) {
        err_out = "select failed with WSA error " + std::to_string(::WSAGetLastError());
        return false;
    }
    if (rc == 0) {
        err_out = "IPC read timed out";
        return false;
    }
    return true;
}

[[nodiscard]] bool send_all_native(NativeSocket s, const uint8_t* data, std::size_t len, std::string& err_out) {
    std::size_t offset = 0;
    while (offset < len) {
        const std::size_t rem = len - offset;
        const int chunk = static_cast<int>(std::min<std::size_t>(rem, 1024u * 1024u));
        const int rc = ::send(s, reinterpret_cast<const char*>(data + offset), chunk, 0);
        if (rc == SOCKET_ERROR || rc <= 0) {
            err_out = "AF_UNIX send failed with WSA error " + std::to_string(::WSAGetLastError());
            return false;
        }
        offset += static_cast<std::size_t>(rc);
    }
    return true;
}

[[nodiscard]] bool recv_all_native(
    NativeSocket s,
    uint8_t* data,
    std::size_t len,
    int timeout_ms,
    std::string& err_out) {
    std::size_t offset = 0;
    while (offset < len) {
        if (!wait_readable(s, timeout_ms, err_out)) {
            return false;
        }
        const std::size_t rem = len - offset;
        const int chunk = static_cast<int>(std::min<std::size_t>(rem, 1024u * 1024u));
        const int rc = ::recv(s, reinterpret_cast<char*>(data + offset), chunk, 0);
        if (rc == 0) {
            err_out = "AF_UNIX peer closed connection";
            return false;
        }
        if (rc == SOCKET_ERROR) {
            const int err = ::WSAGetLastError();
            if (err == WSAEINTR) {
                continue;
            }
            err_out = "AF_UNIX recv failed with WSA error " + std::to_string(err);
            return false;
        }
        offset += static_cast<std::size_t>(rc);
    }
    return true;
}

#else
using NativeSocket = int;
constexpr NativeSocket kNativeInvalid = -1;

void ensure_winsock() {}

[[nodiscard]] NativeSocket to_native(std::uintptr_t h) noexcept {
    return (h == kInvalidHandle) ? kNativeInvalid : static_cast<NativeSocket>(h);
}

[[nodiscard]] std::uintptr_t to_handle(NativeSocket s) noexcept {
    return (s == kNativeInvalid) ? kInvalidHandle : static_cast<std::uintptr_t>(s);
}

void close_native_socket(NativeSocket s) noexcept {
    if (s >= 0) {
        ::shutdown(s, SHUT_RDWR);
        ::close(s);
    }
}

[[nodiscard]] int last_socket_error() noexcept {
    return errno;
}

[[nodiscard]] bool wait_readable(NativeSocket s, int timeout_ms, std::string& err_out) {
    if (timeout_ms < 0) {
        return true;
    }
    for (;;) {
        pollfd pfd{};
        pfd.fd = s;
        pfd.events = POLLIN;
        const int rc = ::poll(&pfd, 1, timeout_ms);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            err_out = std::string("poll failed: ") + std::strerror(errno);
            return false;
        }
        if (rc == 0) {
            err_out = "IPC read timed out";
            return false;
        }
        return true;
    }
}

[[nodiscard]] bool send_all_native(NativeSocket s, const uint8_t* data, std::size_t len, std::string& err_out) {
    std::size_t offset = 0;
    while (offset < len) {
#ifdef MSG_NOSIGNAL
        constexpr int flags = MSG_NOSIGNAL;
#else
        constexpr int flags = 0;
#endif
        const ssize_t rc = ::send(s, data + offset, len - offset, flags);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            err_out = std::string("AF_UNIX send failed: ") + std::strerror(errno);
            return false;
        }
        if (rc == 0) {
            err_out = "AF_UNIX send returned 0";
            return false;
        }
        offset += static_cast<std::size_t>(rc);
    }
    return true;
}

[[nodiscard]] bool recv_all_native(
    NativeSocket s,
    uint8_t* data,
    std::size_t len,
    int timeout_ms,
    std::string& err_out) {
    std::size_t offset = 0;
    while (offset < len) {
        if (!wait_readable(s, timeout_ms, err_out)) {
            return false;
        }
        const ssize_t rc = ::recv(s, data + offset, len - offset, 0);
        if (rc == 0) {
            err_out = "AF_UNIX peer closed connection";
            return false;
        }
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            err_out = std::string("AF_UNIX recv failed: ") + std::strerror(errno);
            return false;
        }
        offset += static_cast<std::size_t>(rc);
    }
    return true;
}
#endif

[[nodiscard]] bool fill_sockaddr_un(
    const std::string& path,
    sockaddr_un& out_addr,
    std::string& err_out) {
    if (path.empty()) {
        err_out = "AF_UNIX socket path must not be empty";
        return false;
    }
    if (path.size() >= sizeof(out_addr.sun_path)) {
        err_out = "AF_UNIX socket path exceeds sun_path limit: " + path;
        return false;
    }
    std::memset(&out_addr, 0, sizeof(out_addr));
    out_addr.sun_family = AF_UNIX;
    std::memcpy(out_addr.sun_path, path.data(), path.size());
    out_addr.sun_path[path.size()] = '\0';
    return true;
}

void write_le_u16(uint8_t* dst, uint16_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
}

void write_le_u32(uint8_t* dst, uint32_t v) noexcept {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
}

void write_le_u64(uint8_t* dst, uint64_t v) noexcept {
    for (std::size_t i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> (i * 8u)) & 0xFFu);
    }
}

[[nodiscard]] uint16_t read_le_u16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(src[0]) |
        static_cast<uint16_t>(static_cast<uint16_t>(src[1]) << 8u));
}

[[nodiscard]] uint32_t read_le_u32(const uint8_t* src) noexcept {
    return static_cast<uint32_t>(src[0]) |
           (static_cast<uint32_t>(src[1]) << 8u) |
           (static_cast<uint32_t>(src[2]) << 16u) |
           (static_cast<uint32_t>(src[3]) << 24u);
}

[[nodiscard]] uint64_t read_le_u64(const uint8_t* src) noexcept {
    uint64_t v = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        v |= (static_cast<uint64_t>(src[i]) << (i * 8u));
    }
    return v;
}

class BufferWriter {
public:
    void write_u8(uint8_t v) { buf_.push_back(v); }
    void write_bool(bool v) { write_u8(v ? 1u : 0u); }

    void write_u32(uint32_t v) {
        const std::size_t pos = buf_.size();
        buf_.resize(pos + 4u);
        write_le_u32(buf_.data() + pos, v);
    }

    void write_i32(int32_t v) { write_u32(static_cast<uint32_t>(v)); }

    void write_u64(uint64_t v) {
        const std::size_t pos = buf_.size();
        buf_.resize(pos + 8u);
        write_le_u64(buf_.data() + pos, v);
    }

    void write_f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        write_u32(bits);
    }

    void write_bytes(const uint8_t* data, std::size_t len) {
        buf_.insert(buf_.end(), data, data + len);
    }

    void write_string(const std::string& s) {
        if (s.size() > kMaxStringBytes) {
            throw std::length_error("IPC string exceeds maximum length");
        }
        write_u32(static_cast<uint32_t>(s.size()));
        write_bytes(reinterpret_cast<const uint8_t*>(s.data()), s.size());
    }

    void write_i32_vec(const std::vector<int32_t>& vec) {
        if (vec.size() > kMaxVectorItems) {
            throw std::length_error("IPC int32 vector exceeds maximum size");
        }
        write_u32(static_cast<uint32_t>(vec.size()));
        for (int32_t x : vec) {
            write_i32(x);
        }
    }

    void write_string_vec(const std::vector<std::string>& vec) {
        if (vec.size() > kMaxVectorItems) {
            throw std::length_error("IPC string vector exceeds maximum size");
        }
        write_u32(static_cast<uint32_t>(vec.size()));
        for (const auto& s : vec) {
            write_string(s);
        }
    }

    void write_control_error(const ControlError& err) {
        write_string(err.code);
        write_string(err.message);
        write_bool(err.retryable);
    }

    void write_peer_endpoint(const PeerEndpoint& p) {
        write_string(p.node_id);
        write_string(p.host);
        write_u32(p.port);
    }

    std::vector<uint8_t>& buffer() noexcept { return buf_; }

private:
    std::vector<uint8_t> buf_{};
};

class BufferReader {
public:
    BufferReader(const uint8_t* data, std::size_t len) noexcept
        : data_(data), len_(len) {}

    [[nodiscard]] bool read_u8(uint8_t& out) noexcept {
        if (offset_ + 1u > len_) {
            return false;
        }
        out = data_[offset_++];
        return true;
    }

    [[nodiscard]] bool read_bool(bool& out) noexcept {
        uint8_t v = 0;
        if (!read_u8(v)) {
            return false;
        }
        out = (v != 0u);
        return true;
    }

    [[nodiscard]] bool read_u32(uint32_t& out) noexcept {
        if (offset_ + 4u > len_) {
            return false;
        }
        out = read_le_u32(data_ + offset_);
        offset_ += 4u;
        return true;
    }

    [[nodiscard]] bool read_i32(int32_t& out) noexcept {
        uint32_t raw = 0;
        if (!read_u32(raw)) {
            return false;
        }
        out = static_cast<int32_t>(raw);
        return true;
    }

    [[nodiscard]] bool read_u64(uint64_t& out) noexcept {
        if (offset_ + 8u > len_) {
            return false;
        }
        out = read_le_u64(data_ + offset_);
        offset_ += 8u;
        return true;
    }

    [[nodiscard]] bool read_f32(float& out) noexcept {
        uint32_t bits = 0;
        if (!read_u32(bits)) {
            return false;
        }
        std::memcpy(&out, &bits, sizeof(out));
        return true;
    }

    [[nodiscard]] bool read_bytes(uint8_t* dst, std::size_t n) noexcept {
        if (offset_ + n > len_) {
            return false;
        }
        std::memcpy(dst, data_ + offset_, n);
        offset_ += n;
        return true;
    }

    [[nodiscard]] bool read_string(std::string& out) {
        uint32_t n = 0;
        if (!read_u32(n) || n > kMaxStringBytes || offset_ + n > len_) {
            return false;
        }
        out.assign(reinterpret_cast<const char*>(data_ + offset_), n);
        offset_ += n;
        return true;
    }

    [[nodiscard]] bool read_i32_vec(std::vector<int32_t>& out) {
        uint32_t n = 0;
        if (!read_u32(n) || n > kMaxVectorItems) {
            return false;
        }
        out.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (!read_i32(out[i])) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool read_string_vec(std::vector<std::string>& out) {
        uint32_t n = 0;
        if (!read_u32(n) || n > kMaxVectorItems) {
            return false;
        }
        out.resize(n);
        for (uint32_t i = 0; i < n; ++i) {
            if (!read_string(out[i])) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool read_control_error(ControlError& out) {
        return read_string(out.code) &&
               read_string(out.message) &&
               read_bool(out.retryable);
    }

    [[nodiscard]] bool read_peer_endpoint(PeerEndpoint& out) {
        return read_string(out.node_id) &&
               read_string(out.host) &&
               read_u32(out.port);
    }

    [[nodiscard]] bool at_end() const noexcept { return offset_ == len_; }

private:
    const uint8_t* data_;
    std::size_t len_;
    std::size_t offset_ = 0;
};

template <class... Ts>
struct Overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts>
Overloaded(Ts...) -> Overloaded<Ts...>;

void encode_payload(BufferWriter& w, const Hello& m) {
    w.write_bytes(m.launch_token.data(), m.launch_token.size());
    w.write_u32(m.pid);
    w.write_u32(m.ipc_version);
}

bool decode_payload(BufferReader& r, Hello& m) {
    return r.read_bytes(m.launch_token.data(), m.launch_token.size()) &&
           r.read_u32(m.pid) &&
           r.read_u32(m.ipc_version);
}

void encode_payload(BufferWriter& w, const LoadShard& m) {
    w.write_string(m.command_id);
    w.write_string(m.pipeline_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_string(m.stage.node_id);
    w.write_string(m.stage.worker_id);
    w.write_u8(static_cast<uint8_t>(m.stage.stage_role));
    w.write_u32(m.stage.stage_index);
    w.write_u32(m.stage.layer_start);
    w.write_u32(m.stage.layer_end);
    w.write_string(m.stage.backend);
    w.write_u32(m.stage.gpu_layers);
    w.write_string(m.stage.artifact_manifest_hash);
    w.write_string(m.stage.manifest_url);
    w.write_string(m.stage.artifact_url);
    w.write_string(m.stage.artifact_sha256);
    w.write_bool(m.stage.tied_embeddings);
    w.write_bool(m.stage.includes_token_embd);
    w.write_bool(m.stage.includes_output_norm);
    w.write_bool(m.stage.includes_output_weight);
    w.write_peer_endpoint(m.stage.upstream_peer);
    w.write_peer_endpoint(m.stage.downstream_peer);
    w.write_peer_endpoint(m.stage.first_stage_peer);
    w.write_u32(m.transport_configuration.data_port_min);
    w.write_u32(m.transport_configuration.data_port_max);
    w.write_u32(m.transport_configuration.max_frame_bytes);
    w.write_u32(m.transport_configuration.max_inflight_batches);
    w.write_u32(m.resource_limits.n_seq_max);
    w.write_u32(m.resource_limits.kv_cells);
    w.write_u32(m.resource_limits.n_batch);
}

bool decode_payload(BufferReader& r, LoadShard& m) {
    uint8_t role_raw = 0;
    const bool ok =
        r.read_string(m.command_id) &&
        r.read_string(m.pipeline_id) &&
        r.read_u64(m.pipeline_generation_id) &&
        r.read_string(m.stage.node_id) &&
        r.read_string(m.stage.worker_id) &&
        r.read_u8(role_raw) &&
        r.read_u32(m.stage.stage_index) &&
        r.read_u32(m.stage.layer_start) &&
        r.read_u32(m.stage.layer_end) &&
        r.read_string(m.stage.backend) &&
        r.read_u32(m.stage.gpu_layers) &&
        r.read_string(m.stage.artifact_manifest_hash) &&
        r.read_string(m.stage.manifest_url) &&
        r.read_string(m.stage.artifact_url) &&
        r.read_string(m.stage.artifact_sha256) &&
        r.read_bool(m.stage.tied_embeddings) &&
        r.read_bool(m.stage.includes_token_embd) &&
        r.read_bool(m.stage.includes_output_norm) &&
        r.read_bool(m.stage.includes_output_weight) &&
        r.read_peer_endpoint(m.stage.upstream_peer) &&
        r.read_peer_endpoint(m.stage.downstream_peer) &&
        r.read_peer_endpoint(m.stage.first_stage_peer) &&
        r.read_u32(m.transport_configuration.data_port_min) &&
        r.read_u32(m.transport_configuration.data_port_max) &&
        r.read_u32(m.transport_configuration.max_frame_bytes) &&
        r.read_u32(m.transport_configuration.max_inflight_batches) &&
        r.read_u32(m.resource_limits.n_seq_max) &&
        r.read_u32(m.resource_limits.kv_cells) &&
        r.read_u32(m.resource_limits.n_batch);
    if (!ok || role_raw > static_cast<uint8_t>(IpcStageRole::SINGLE)) {
        return false;
    }
    m.stage.stage_role = static_cast<IpcStageRole>(role_raw);
    return true;
}

void encode_payload(BufferWriter& w, const LoadResult& m) {
    w.write_string(m.command_id);
    w.write_string(m.pipeline_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_bool(m.success);
    w.write_u64(m.kv_capacity_bytes);
    w.write_control_error(m.error);
}

bool decode_payload(BufferReader& r, LoadResult& m) {
    return r.read_string(m.command_id) &&
           r.read_string(m.pipeline_id) &&
           r.read_u64(m.pipeline_generation_id) &&
           r.read_bool(m.success) &&
           r.read_u64(m.kv_capacity_bytes) &&
           r.read_control_error(m.error);
}

void encode_payload(BufferWriter& w, const ReserveSession& m) {
    w.write_string(m.command_id);
    w.write_string(m.allocation.session_id);
    w.write_u32(m.allocation.sequence_id);
    w.write_string(m.allocation.pipeline_id);
    w.write_u64(m.allocation.pipeline_generation_id);
    w.write_u32(m.allocation.n_ctx);
    w.write_u8(static_cast<uint8_t>(m.allocation.phase));
    w.write_u8(static_cast<uint8_t>(m.allocation.kv_cache_data_type));
}

bool decode_payload(BufferReader& r, ReserveSession& m) {
    uint8_t phase_raw = 0;
    uint8_t dt_raw = 0;
    const bool ok =
        r.read_string(m.command_id) &&
        r.read_string(m.allocation.session_id) &&
        r.read_u32(m.allocation.sequence_id) &&
        r.read_string(m.allocation.pipeline_id) &&
        r.read_u64(m.allocation.pipeline_generation_id) &&
        r.read_u32(m.allocation.n_ctx) &&
        r.read_u8(phase_raw) &&
        r.read_u8(dt_raw);
    if (!ok ||
        phase_raw > static_cast<uint8_t>(IpcAllocatePhase::ABORT) ||
        dt_raw > static_cast<uint8_t>(IpcDataType::INT32)) {
        return false;
    }
    m.allocation.phase = static_cast<IpcAllocatePhase>(phase_raw);
    m.allocation.kv_cache_data_type = static_cast<IpcDataType>(dt_raw);
    return true;
}

void encode_payload(BufferWriter& w, const SessionResult& m) {
    w.write_string(m.command_id);
    w.write_string(m.session_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_bool(m.success);
    w.write_u32(m.n_past);
    w.write_control_error(m.error);
}

bool decode_payload(BufferReader& r, SessionResult& m) {
    return r.read_string(m.command_id) &&
           r.read_string(m.session_id) &&
           r.read_u64(m.pipeline_generation_id) &&
           r.read_bool(m.success) &&
           r.read_u32(m.n_past) &&
           r.read_control_error(m.error);
}

void encode_payload(BufferWriter& w, const SubmitTurn& m) {
    w.write_string(m.session_id);
    w.write_string(m.turn_id);
    w.write_string(m.pipeline_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_i32_vec(m.input_token_ids);
    w.write_u32(m.start_sequence_pos);
    w.write_u32(m.first_token_index);
    w.write_f32(m.sampling_config.temperature);
    w.write_f32(m.sampling_config.top_p);
    w.write_i32(m.sampling_config.top_k);
    w.write_f32(m.sampling_config.min_p);
    w.write_f32(m.sampling_config.repeat_penalty);
    w.write_i32(m.sampling_config.repeat_last_n);
    w.write_u64(m.sampling_config.seed);
    w.write_bool(m.sampling_config.greedy);
    w.write_i32_vec(m.stop_config.eos_token_ids);
    w.write_i32(m.stop_config.max_tokens);
    w.write_string_vec(m.stop_config.stop_sequences);
    w.write_u32(m.generated_so_far);
    w.write_i32_vec(m.prior_token_ids);
    w.write_bool(m.truncate);
}

bool decode_payload(BufferReader& r, SubmitTurn& m) {
    return r.read_string(m.session_id) &&
           r.read_string(m.turn_id) &&
           r.read_string(m.pipeline_id) &&
           r.read_u64(m.pipeline_generation_id) &&
           r.read_i32_vec(m.input_token_ids) &&
           r.read_u32(m.start_sequence_pos) &&
           r.read_u32(m.first_token_index) &&
           r.read_f32(m.sampling_config.temperature) &&
           r.read_f32(m.sampling_config.top_p) &&
           r.read_i32(m.sampling_config.top_k) &&
           r.read_f32(m.sampling_config.min_p) &&
           r.read_f32(m.sampling_config.repeat_penalty) &&
           r.read_i32(m.sampling_config.repeat_last_n) &&
           r.read_u64(m.sampling_config.seed) &&
           r.read_bool(m.sampling_config.greedy) &&
           r.read_i32_vec(m.stop_config.eos_token_ids) &&
           r.read_i32(m.stop_config.max_tokens) &&
           r.read_string_vec(m.stop_config.stop_sequences) &&
           r.read_u32(m.generated_so_far) &&
           r.read_i32_vec(m.prior_token_ids) &&
           r.read_bool(m.truncate);
}

void encode_payload(BufferWriter& w, const CancelSession& m) {
    w.write_string(m.session_id);
    w.write_string(m.turn_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_u8(static_cast<uint8_t>(m.reason));
    w.write_string(m.detail);
}

bool decode_payload(BufferReader& r, CancelSession& m) {
    uint8_t reason_raw = 0;
    const bool ok =
        r.read_string(m.session_id) &&
        r.read_string(m.turn_id) &&
        r.read_u64(m.pipeline_generation_id) &&
        r.read_u8(reason_raw) &&
        r.read_string(m.detail);
    if (!ok || reason_raw > static_cast<uint8_t>(IpcFinishReason::FINISH_ERROR)) {
        return false;
    }
    m.reason = static_cast<IpcFinishReason>(reason_raw);
    return true;
}

void encode_payload(BufferWriter& w, const EvictSession& m) {
    w.write_string(m.session_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_string(m.reason);
}

bool decode_payload(BufferReader& r, EvictSession& m) {
    return r.read_string(m.session_id) &&
           r.read_u64(m.pipeline_generation_id) &&
           r.read_string(m.reason);
}

void encode_payload(BufferWriter& w, const TokenEvent& m) {
    w.write_string(m.session_id);
    w.write_string(m.turn_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_u32(m.token_index);
    w.write_i32(m.token_id);
    w.write_u8(static_cast<uint8_t>(m.finish_reason));
    w.write_u64(m.timestamp_unix_ms);
}

bool decode_payload(BufferReader& r, TokenEvent& m) {
    uint8_t reason_raw = 0;
    const bool ok =
        r.read_string(m.session_id) &&
        r.read_string(m.turn_id) &&
        r.read_u64(m.pipeline_generation_id) &&
        r.read_u32(m.token_index) &&
        r.read_i32(m.token_id) &&
        r.read_u8(reason_raw) &&
        r.read_u64(m.timestamp_unix_ms);
    if (!ok || reason_raw > static_cast<uint8_t>(IpcFinishReason::FINISH_ERROR)) {
        return false;
    }
    m.finish_reason = static_cast<IpcFinishReason>(reason_raw);
    return true;
}

void encode_payload(BufferWriter& w, const TokenAck& m) {
    w.write_string(m.session_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_u32(m.committed_through_index);
}

bool decode_payload(BufferReader& r, TokenAck& m) {
    return r.read_string(m.session_id) &&
           r.read_u64(m.pipeline_generation_id) &&
           r.read_u32(m.committed_through_index);
}

void encode_payload(BufferWriter& w, const StageFailure& m) {
    w.write_string(m.pipeline_id);
    w.write_u64(m.pipeline_generation_id);
    w.write_u32(m.stage_index);
    w.write_string(m.reason);
    w.write_i32(m.exit_code);
    w.write_string(m.detail);
    w.write_string_vec(m.affected_session_ids);
}

bool decode_payload(BufferReader& r, StageFailure& m) {
    return r.read_string(m.pipeline_id) &&
           r.read_u64(m.pipeline_generation_id) &&
           r.read_u32(m.stage_index) &&
           r.read_string(m.reason) &&
           r.read_i32(m.exit_code) &&
           r.read_string(m.detail) &&
           r.read_string_vec(m.affected_session_ids);
}

void encode_payload(BufferWriter& w, const Health& m) {
    w.write_u64(m.seq);
    w.write_u32(m.queue_depth);
    w.write_u64(m.kv_used_bytes);
    w.write_u64(m.progress_counter);
}

bool decode_payload(BufferReader& r, Health& m) {
    return r.read_u64(m.seq) &&
           r.read_u32(m.queue_depth) &&
           r.read_u64(m.kv_used_bytes) &&
           r.read_u64(m.progress_counter);
}

void encode_payload(BufferWriter& w, const Shutdown& m) {
    w.write_u32(m.deadline_ms);
}

bool decode_payload(BufferReader& r, Shutdown& m) {
    return r.read_u32(m.deadline_ms);
}

template <typename T>
bool decode_variant(BufferReader& r, IpcPayload& out) {
    T msg{};
    if (!decode_payload(r, msg) || !r.at_end()) {
        return false;
    }
    out = std::move(msg);
    return true;
}

} // namespace

IpcMessageType IpcMessage::type() const noexcept {
    return std::visit(
        Overloaded{
            [](const Hello&) { return IpcMessageType::HELLO; },
            [](const LoadShard&) { return IpcMessageType::LOAD_SHARD; },
            [](const LoadResult&) { return IpcMessageType::LOAD_RESULT; },
            [](const ReserveSession&) { return IpcMessageType::RESERVE_SESSION; },
            [](const SessionResult&) { return IpcMessageType::SESSION_RESULT; },
            [](const SubmitTurn&) { return IpcMessageType::SUBMIT_TURN; },
            [](const CancelSession&) { return IpcMessageType::CANCEL_SESSION; },
            [](const EvictSession&) { return IpcMessageType::EVICT_SESSION; },
            [](const TokenEvent&) { return IpcMessageType::TOKEN_EVENT; },
            [](const TokenAck&) { return IpcMessageType::TOKEN_ACK; },
            [](const StageFailure&) { return IpcMessageType::STAGE_FAILURE; },
            [](const Health&) { return IpcMessageType::HEALTH; },
            [](const Shutdown&) { return IpcMessageType::SHUTDOWN; },
        },
        payload);
}

// Note: gpumesh::daemon::generate_launch_token() is defined in worker_daemon.cpp
// within gpumesh_daemon_lib using OS CSPRNG (BCryptGenRandom / /dev/urandom).

bool constant_time_equal_bytes(const uint8_t* a, const uint8_t* b, std::size_t len) noexcept {
    if (len == 0u) {
        return true;
    }
    if (a == nullptr || b == nullptr) {
        return false;
    }
    const volatile uint8_t* va = a;
    const volatile uint8_t* vb = b;
    uint8_t diff = 0u;
    for (std::size_t i = 0u; i < len; ++i) {
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(va[i] ^ vb[i]));
    }
    return diff == 0u;
}

bool constant_time_token_equal(const LaunchToken& a, const LaunchToken& b) noexcept {
    return constant_time_equal_bytes(a.data(), b.data(), kLaunchTokenBytes);
}

bool read_launch_token_from_stdin(LaunchToken& out_token, std::string& err_out) {
    err_out.clear();
    out_token.fill(0u);
    std::size_t total = 0u;
#ifdef _WIN32
    HANDLE h_stdin = ::GetStdHandle(STD_INPUT_HANDLE);
    if (h_stdin == INVALID_HANDLE_VALUE || h_stdin == nullptr) {
        err_out = "invalid STD_INPUT_HANDLE";
        return false;
    }
    while (total < kLaunchTokenBytes) {
        DWORD bytes_read = 0;
        const DWORD remaining = static_cast<DWORD>(kLaunchTokenBytes - total);
        if (!::ReadFile(h_stdin, out_token.data() + total, remaining, &bytes_read, nullptr)) {
            const DWORD err = ::GetLastError();
            if (err == ERROR_BROKEN_PIPE && total == kLaunchTokenBytes) {
                break;
            }
            err_out = "ReadFile from stdin failed with Win32 error " + std::to_string(err);
            return false;
        }
        if (bytes_read == 0) {
            err_out = "unexpected EOF reading launch token from stdin";
            return false;
        }
        total += static_cast<std::size_t>(bytes_read);
    }
#else
    while (total < kLaunchTokenBytes) {
        const ssize_t rc = ::read(STDIN_FILENO, out_token.data() + total, kLaunchTokenBytes - total);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            err_out = std::string("read(STDIN_FILENO) failed: ") + std::strerror(errno);
            return false;
        }
        if (rc == 0) {
            err_out = "unexpected EOF reading launch token from stdin";
            return false;
        }
        total += static_cast<std::size_t>(rc);
    }
#endif
    return true;
}

std::string launch_token_to_hex(const LaunchToken& token) {
    static constexpr char kHexDigits[] = "0123456789abcdef";
    std::string out;
    out.resize(token.size() * 2u);
    for (std::size_t i = 0; i < token.size(); ++i) {
        out[i * 2u] = kHexDigits[(token[i] >> 4u) & 0x0Fu];
        out[i * 2u + 1u] = kHexDigits[token[i] & 0x0Fu];
    }
    return out;
}

std::vector<uint8_t> encode_ipc_frame(const IpcMessage& msg) {
    BufferWriter writer;
    auto& buf = writer.buffer();
    buf.resize(kLocalIpcHeaderBytes);

    std::visit([&writer](const auto& p) { encode_payload(writer, p); }, msg.payload);

    const std::size_t payload_size = buf.size() - kLocalIpcHeaderBytes;
    if (payload_size > kMaxLocalIpcPayloadBytes) {
        throw std::length_error("IPC payload exceeds kMaxLocalIpcPayloadBytes");
    }

    write_le_u32(buf.data() + 0u, kLocalIpcMagic);
    write_le_u16(buf.data() + 4u, static_cast<uint16_t>(kLocalIpcVersion));
    write_le_u16(buf.data() + 6u, static_cast<uint16_t>(msg.type()));
    write_le_u64(buf.data() + 8u, msg.timestamp_unix_ms);
    write_le_u32(buf.data() + 16u, static_cast<uint32_t>(payload_size));
    return buf;
}

bool decode_ipc_frame(
    const uint8_t* data,
    std::size_t len,
    IpcMessage& out_msg,
    std::string& err_out) {
    err_out.clear();
    if (data == nullptr || len < kLocalIpcHeaderBytes) {
        err_out = "IPC frame shorter than header";
        return false;
    }

    const uint32_t magic = read_le_u32(data + 0u);
    if (magic != kLocalIpcMagic) {
        err_out = "invalid IPC frame magic";
        return false;
    }
    const uint16_t version = read_le_u16(data + 4u);
    if (version != static_cast<uint16_t>(kLocalIpcVersion)) {
        err_out = "unsupported IPC protocol version";
        return false;
    }
    const uint16_t raw_type = read_le_u16(data + 6u);
    const uint64_t ts = read_le_u64(data + 8u);
    const uint32_t payload_len = read_le_u32(data + 16u);
    if (payload_len > kMaxLocalIpcPayloadBytes) {
        err_out = "IPC payload exceeds maximum size";
        return false;
    }
    if (len != kLocalIpcHeaderBytes + static_cast<std::size_t>(payload_len)) {
        err_out = "IPC frame length mismatch";
        return false;
    }

    BufferReader reader(data + kLocalIpcHeaderBytes, payload_len);
    IpcPayload payload{Hello{}};
    bool decoded = false;
    switch (static_cast<IpcMessageType>(raw_type)) {
        case IpcMessageType::HELLO:
            decoded = decode_variant<Hello>(reader, payload);
            break;
        case IpcMessageType::LOAD_SHARD:
            decoded = decode_variant<LoadShard>(reader, payload);
            break;
        case IpcMessageType::LOAD_RESULT:
            decoded = decode_variant<LoadResult>(reader, payload);
            break;
        case IpcMessageType::RESERVE_SESSION:
            decoded = decode_variant<ReserveSession>(reader, payload);
            break;
        case IpcMessageType::SESSION_RESULT:
            decoded = decode_variant<SessionResult>(reader, payload);
            break;
        case IpcMessageType::SUBMIT_TURN:
            decoded = decode_variant<SubmitTurn>(reader, payload);
            break;
        case IpcMessageType::CANCEL_SESSION:
            decoded = decode_variant<CancelSession>(reader, payload);
            break;
        case IpcMessageType::EVICT_SESSION:
            decoded = decode_variant<EvictSession>(reader, payload);
            break;
        case IpcMessageType::TOKEN_EVENT:
            decoded = decode_variant<TokenEvent>(reader, payload);
            break;
        case IpcMessageType::TOKEN_ACK:
            decoded = decode_variant<TokenAck>(reader, payload);
            break;
        case IpcMessageType::STAGE_FAILURE:
            decoded = decode_variant<StageFailure>(reader, payload);
            break;
        case IpcMessageType::HEALTH:
            decoded = decode_variant<Health>(reader, payload);
            break;
        case IpcMessageType::SHUTDOWN:
            decoded = decode_variant<Shutdown>(reader, payload);
            break;
        default:
            err_out = "unknown IPC message type";
            return false;
    }

    if (!decoded) {
        err_out = "malformed IPC message payload";
        return false;
    }

    out_msg.timestamp_unix_ms = ts;
    out_msg.payload = std::move(payload);
    return true;
}

LocalIpcConnection::LocalIpcConnection(std::uintptr_t native_handle) noexcept
    : handle_(native_handle) {}

LocalIpcConnection::~LocalIpcConnection() {
    close();
}

LocalIpcConnection::LocalIpcConnection(LocalIpcConnection&& other) noexcept
    : handle_(other.handle_) {
    other.handle_ = kInvalidHandle;
}

LocalIpcConnection& LocalIpcConnection::operator=(LocalIpcConnection&& other) noexcept {
    if (this != &other) {
        close();
        handle_ = other.handle_;
        other.handle_ = kInvalidHandle;
    }
    return *this;
}

bool LocalIpcConnection::is_connected() const noexcept {
    return handle_ != kInvalidHandle;
}

void LocalIpcConnection::close() noexcept {
    if (handle_ != kInvalidHandle) {
        close_native_socket(to_native(handle_));
        handle_ = kInvalidHandle;
    }
}

bool LocalIpcConnection::send_message(const IpcMessage& msg, std::string& err_out) {
    err_out.clear();
    if (!is_connected()) {
        err_out = "IPC connection is not open";
        return false;
    }
    std::vector<uint8_t> frame;
    try {
        frame = encode_ipc_frame(msg);
    } catch (const std::exception& ex) {
        err_out = ex.what();
        return false;
    }
    std::lock_guard<std::mutex> lock(write_mutex_);
    if (!is_connected()) {
        err_out = "IPC connection closed";
        return false;
    }
    return send_all_native(to_native(handle_), frame.data(), frame.size(), err_out);
}

bool LocalIpcConnection::recv_message(
    IpcMessage& out_msg,
    std::string& err_out,
    int timeout_ms) {
    err_out.clear();
    if (!is_connected()) {
        err_out = "IPC connection is not open";
        return false;
    }
    std::lock_guard<std::mutex> lock(read_mutex_);
    if (!is_connected()) {
        err_out = "IPC connection closed";
        return false;
    }

    const NativeSocket sock = to_native(handle_);
    std::array<uint8_t, kLocalIpcHeaderBytes> header{};
    if (!recv_all_native(sock, header.data(), header.size(), timeout_ms, err_out)) {
        return false;
    }

    const uint32_t magic = read_le_u32(header.data() + 0u);
    const uint16_t version = read_le_u16(header.data() + 4u);
    const uint32_t payload_len = read_le_u32(header.data() + 16u);
    if (magic != kLocalIpcMagic) {
        err_out = "invalid IPC frame magic";
        return false;
    }
    if (version != static_cast<uint16_t>(kLocalIpcVersion)) {
        err_out = "unsupported IPC protocol version";
        return false;
    }
    if (payload_len > kMaxLocalIpcPayloadBytes) {
        err_out = "IPC payload exceeds maximum size";
        return false;
    }

    std::vector<uint8_t> frame(kLocalIpcHeaderBytes + static_cast<std::size_t>(payload_len));
    std::memcpy(frame.data(), header.data(), header.size());
    if (payload_len > 0u) {
        if (!recv_all_native(
                sock,
                frame.data() + kLocalIpcHeaderBytes,
                payload_len,
                timeout_ms,
                err_out)) {
            return false;
        }
    }

    return decode_ipc_frame(frame.data(), frame.size(), out_msg, err_out);
}

LocalIpcServer::~LocalIpcServer() {
    close();
}

LocalIpcServer::LocalIpcServer(LocalIpcServer&& other) noexcept
    : listen_handle_(other.listen_handle_), socket_path_(std::move(other.socket_path_)) {
    other.listen_handle_ = kInvalidHandle;
}

LocalIpcServer& LocalIpcServer::operator=(LocalIpcServer&& other) noexcept {
    if (this != &other) {
        close();
        listen_handle_ = other.listen_handle_;
        socket_path_ = std::move(other.socket_path_);
        other.listen_handle_ = kInvalidHandle;
    }
    return *this;
}

bool LocalIpcServer::listen(
    const std::string& socket_path,
    std::string& err_out,
    int* out_sys_err) {
    err_out.clear();
    if (out_sys_err != nullptr) {
        *out_sys_err = 0;
    }
    close();

    try {
        ensure_winsock();
    } catch (const std::exception& ex) {
        err_out = ex.what();
        return false;
    }

    sockaddr_un addr{};
    if (!fill_sockaddr_un(socket_path, addr, err_out)) {
        return false;
    }

    std::error_code ec;
    const std::filesystem::path sock_fs(socket_path);
    if (sock_fs.has_parent_path()) {
        std::filesystem::create_directories(sock_fs.parent_path(), ec);
#ifndef _WIN32
        ::chmod(sock_fs.parent_path().c_str(), 0700);
#endif
    }
    std::filesystem::remove(sock_fs, ec);

    const NativeSocket s = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (s == kNativeInvalid) {
        const int sys_err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = sys_err;
        }
        err_out = "socket(AF_UNIX) failed with error " + std::to_string(sys_err);
        return false;
    }

    if (::bind(s, reinterpret_cast<const sockaddr*>(&addr), static_cast<int>(sizeof(addr))) != 0) {
        const int sys_err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = sys_err;
        }
        err_out = "bind(AF_UNIX) failed with error " + std::to_string(sys_err) + " on " + socket_path;
        close_native_socket(s);
        return false;
    }

#ifndef _WIN32
    ::chmod(socket_path.c_str(), 0600);
#endif

    if (::listen(s, 8) != 0) {
        const int sys_err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = sys_err;
        }
        err_out = "listen(AF_UNIX) failed with error " + std::to_string(sys_err);
        close_native_socket(s);
        std::filesystem::remove(sock_fs, ec);
        return false;
    }

    listen_handle_ = to_handle(s);
    socket_path_ = socket_path;
    return true;
}

bool LocalIpcServer::accept_authenticated(
    const LaunchToken& expected_token,
    LocalIpcConnection& out_conn,
    Hello& out_hello,
    std::string& err_out,
    int timeout_ms) {
    err_out.clear();
    out_conn.close();
    if (!is_listening()) {
        err_out = "LocalIpcServer is not listening";
        return false;
    }

    const NativeSocket listen_sock = to_native(listen_handle_);
    if (!wait_readable(listen_sock, timeout_ms, err_out)) {
        return false;
    }

    const NativeSocket client_sock = ::accept(listen_sock, nullptr, nullptr);
    if (client_sock == kNativeInvalid) {
        err_out = "accept(AF_UNIX) failed with error " + std::to_string(last_socket_error());
        return false;
    }

    LocalIpcConnection candidate(to_handle(client_sock));
    IpcMessage first_msg{};
    const int hello_timeout_ms = (timeout_ms >= 0) ? timeout_ms : 5000;
    if (!candidate.recv_message(first_msg, err_out, hello_timeout_ms)) {
        candidate.close();
        return false;
    }

    const auto* hello = std::get_if<Hello>(&first_msg.payload);
    if (hello == nullptr) {
        candidate.close();
        err_out = "first IPC message from worker was not Hello";
        return false;
    }
    if (hello->ipc_version != kLocalIpcVersion) {
        candidate.close();
        err_out = "worker Hello ipc_version mismatch";
        return false;
    }
    if (!constant_time_token_equal(hello->launch_token, expected_token)) {
        candidate.close();
        err_out = "worker Hello launch_token rejected";
        return false;
    }

    out_hello = *hello;
    out_conn = std::move(candidate);
    return true;
}

bool LocalIpcServer::is_listening() const noexcept {
    return listen_handle_ != kInvalidHandle;
}

const std::string& LocalIpcServer::socket_path() const noexcept {
    return socket_path_;
}

void LocalIpcServer::close() noexcept {
    if (listen_handle_ != kInvalidHandle) {
        close_native_socket(to_native(listen_handle_));
        listen_handle_ = kInvalidHandle;
    }
    if (!socket_path_.empty()) {
        std::error_code ec;
        std::filesystem::remove(std::filesystem::path(socket_path_), ec);
        socket_path_.clear();
    }
}

bool LocalIpcClient::connect(
    const std::string& socket_path,
    std::string& err_out,
    int* out_sys_err) {
    err_out.clear();
    if (out_sys_err != nullptr) {
        *out_sys_err = 0;
    }
    conn_.close();

    try {
        ensure_winsock();
    } catch (const std::exception& ex) {
        err_out = ex.what();
        return false;
    }

    sockaddr_un addr{};
    if (!fill_sockaddr_un(socket_path, addr, err_out)) {
        return false;
    }

    const NativeSocket s = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (s == kNativeInvalid) {
        const int sys_err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = sys_err;
        }
        err_out = "client socket(AF_UNIX) failed with error " + std::to_string(sys_err);
        return false;
    }

    if (::connect(s, reinterpret_cast<const sockaddr*>(&addr), static_cast<int>(sizeof(addr))) != 0) {
        const int sys_err = last_socket_error();
        if (out_sys_err != nullptr) {
            *out_sys_err = sys_err;
        }
        err_out = "connect(AF_UNIX) failed with error " + std::to_string(sys_err);
        close_native_socket(s);
        return false;
    }

    conn_ = LocalIpcConnection(to_handle(s));
    return true;
}

bool LocalIpcClient::send_hello(
    const LaunchToken& token,
    uint32_t pid,
    std::string& err_out) {
    Hello hello{};
    hello.launch_token = token;
    hello.pid = pid;
    hello.ipc_version = kLocalIpcVersion;
    return conn_.send_payload(hello, err_out);
}

bool LocalIpcClient::send_message(const IpcMessage& msg, std::string& err_out) {
    return conn_.send_message(msg, err_out);
}

bool LocalIpcClient::recv_message(
    IpcMessage& out_msg,
    std::string& err_out,
    int timeout_ms) {
    return conn_.recv_message(out_msg, err_out, timeout_ms);
}

bool LocalIpcClient::is_connected() const noexcept {
    return conn_.is_connected();
}

LocalIpcConnection& LocalIpcClient::connection() noexcept {
    return conn_;
}

void LocalIpcClient::close() noexcept {
    conn_.close();
}

} // namespace gpumesh::daemon
