#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <string>
#include <vector>

#include "gpumesh/peer_auth.hpp"
#include "gpumesh/tcp_transport.hpp"

namespace gpumesh::daemon {

inline constexpr uint16_t kLocalIpcVersion = 1u;
inline constexpr std::size_t kIpcFrameHeaderSize = 6u; // uint32_t length + uint16_t type
inline constexpr uint32_t kMaxIpcPayloadBytes = 16u * 1024u * 1024u; // 16 MiB
inline constexpr std::size_t kLaunchTokenSize = gpumesh::net::kPeerAuthNonceSize; // 32 bytes (256-bit)
inline constexpr std::size_t kHelloPayloadSize = kLaunchTokenSize + 4u + 2u; // token + pid + ipc_version

enum class IpcMessageType : uint16_t {
    HELLO = 1,
    LOAD_SHARD = 2,
    RESERVE_SESSION = 3,
    SUBMIT_TURN = 4,
    CANCEL_SESSION = 5,
    EVICT_SESSION = 6,
    TOKEN_ACK = 7,
    SHUTDOWN = 8,
    LOAD_RESULT = 9,
    SESSION_RESULT = 10,
    TOKEN_EVENT = 11,
    STAGE_FAILURE = 12,
    HEALTH = 13,
};

[[nodiscard]] inline constexpr bool is_valid_ipc_message_type(uint16_t raw) noexcept {
    return raw >= static_cast<uint16_t>(IpcMessageType::HELLO) &&
           raw <= static_cast<uint16_t>(IpcMessageType::HEALTH);
}

[[nodiscard]] const char* ipc_message_type_name(IpcMessageType type) noexcept;

struct IpcFrame {
    IpcMessageType type = IpcMessageType::HEALTH;
    std::vector<uint8_t> payload;
};

[[nodiscard]] bool validate_ipc_frame_header(const uint8_t* header_bytes,
                                             std::size_t header_len,
                                             uint32_t& out_payload_len,
                                             IpcMessageType& out_type,
                                             std::string& err_out) noexcept;

[[nodiscard]] bool encode_ipc_frame(IpcMessageType type,
                                    const uint8_t* payload,
                                    std::size_t payload_size,
                                    std::vector<uint8_t>& out_bytes,
                                    std::string& err_out);

[[nodiscard]] bool decode_ipc_frame(const uint8_t* data,
                                    std::size_t size,
                                    IpcFrame& out_frame,
                                    std::string& err_out);

[[nodiscard]] std::array<uint8_t, kLaunchTokenSize> generate_launch_token();

[[nodiscard]] bool verify_launch_token(const std::array<uint8_t, kLaunchTokenSize>& expected,
                                       const uint8_t* presented,
                                       std::size_t presented_len) noexcept;

[[nodiscard]] std::vector<uint8_t> encode_hello_payload(
    const std::array<uint8_t, kLaunchTokenSize>& launch_token,
    uint32_t pid,
    uint16_t ipc_version = kLocalIpcVersion);

[[nodiscard]] bool decode_hello_payload(const std::vector<uint8_t>& payload,
                                        std::array<uint8_t, kLaunchTokenSize>& out_token,
                                        uint32_t& out_pid,
                                        uint16_t& out_ipc_version,
                                        std::string& err_out) noexcept;

[[nodiscard]] bool verify_hello_frame(
    const IpcFrame& frame,
    const std::array<uint8_t, kLaunchTokenSize>& expected_token,
    uint32_t& out_pid,
    uint16_t& out_ipc_version,
    std::string& err_out) noexcept;

class LocalWorkerIpc {
public:
    explicit LocalWorkerIpc(std::filesystem::path socket_path);
    ~LocalWorkerIpc() noexcept;

    LocalWorkerIpc(const LocalWorkerIpc&) = delete;
    LocalWorkerIpc& operator=(const LocalWorkerIpc&) = delete;

    [[nodiscard]] bool listen(std::string& err_out, int* out_sys_err = nullptr);

    [[nodiscard]] bool accept_and_authenticate(
        const std::array<uint8_t, kLaunchTokenSize>& expected_token,
        uint32_t timeout_ms,
        uint32_t& out_worker_pid,
        uint16_t& out_ipc_version,
        std::string& err_out);

    [[nodiscard]] bool send_frame(IpcMessageType type,
                                  const std::vector<uint8_t>& payload,
                                  std::string& err_out);

    [[nodiscard]] bool recv_frame(IpcFrame& out_frame, std::string& err_out);

    void close_client() noexcept;
    void close() noexcept;

    [[nodiscard]] bool is_listening() const noexcept;
    [[nodiscard]] bool has_client() const noexcept;
    [[nodiscard]] const std::filesystem::path& socket_path() const noexcept { return socket_path_; }

private:
    gpumesh::net::SocketRuntime runtime_{};
    std::filesystem::path socket_path_;
    gpumesh::net::SocketHandle listen_sock_ = gpumesh::net::kInvalidSocket;
    gpumesh::net::SocketHandle client_sock_ = gpumesh::net::kInvalidSocket;
};

class LocalWorkerIpcClient {
public:
    LocalWorkerIpcClient() noexcept = default;
    ~LocalWorkerIpcClient() noexcept;

    LocalWorkerIpcClient(const LocalWorkerIpcClient&) = delete;
    LocalWorkerIpcClient& operator=(const LocalWorkerIpcClient&) = delete;

    [[nodiscard]] bool connect(const std::filesystem::path& socket_path,
                               std::string& err_out,
                               int* out_sys_err = nullptr);

    [[nodiscard]] bool authenticate(const std::array<uint8_t, kLaunchTokenSize>& launch_token,
                                    uint32_t pid,
                                    uint16_t ipc_version,
                                    std::string& err_out);

    [[nodiscard]] bool send_frame(IpcMessageType type,
                                  const std::vector<uint8_t>& payload,
                                  std::string& err_out);

    [[nodiscard]] bool recv_frame(IpcFrame& out_frame, std::string& err_out);

    void close() noexcept;
    [[nodiscard]] bool connected() const noexcept;

private:
    gpumesh::net::SocketRuntime runtime_{};
    gpumesh::net::SocketHandle sock_ = gpumesh::net::kInvalidSocket;
};

struct CrashSupervisorConfig {
    uint32_t max_crashes_in_window = 5u;
    std::chrono::seconds crash_window{300};
    std::chrono::seconds coordinator_lease_timeout{15};
    std::chrono::seconds gpu_hang_timeout{60};
    std::chrono::seconds cpu_hang_timeout{300};
    bool is_cpu_or_mixed_offload = false;
};

class CrashSupervisor {
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    CrashSupervisor() = default;
    explicit CrashSupervisor(CrashSupervisorConfig config) noexcept;

    [[nodiscard]] static constexpr uint32_t backoff_seconds_for_attempt(uint32_t attempt) noexcept {
        switch (attempt) {
        case 0u:
            return 1u;
        case 1u:
            return 2u;
        case 2u:
            return 4u;
        case 3u:
            return 8u;
        case 4u:
            return 16u;
        default:
            return 30u;
        }
    }

    void record_crash(TimePoint now);
    [[nodiscard]] bool quarantined() const noexcept { return quarantined_; }
    [[nodiscard]] std::size_t crashes_in_window(TimePoint now) const;
    [[nodiscard]] uint32_t restart_attempt() const noexcept { return restart_attempt_; }
    [[nodiscard]] uint32_t next_backoff_seconds() const noexcept {
        return backoff_seconds_for_attempt(restart_attempt_);
    }
    void resume() noexcept;

    void record_coordinator_contact(TimePoint now) noexcept;
    [[nodiscard]] bool is_lease_expired(TimePoint now) const noexcept;

    void record_progress(uint64_t layer_counter, TimePoint now) noexcept;
    [[nodiscard]] bool is_hang_detected(bool has_queued_work, TimePoint now) const noexcept;
    void reset_progress() noexcept;

    [[nodiscard]] const CrashSupervisorConfig& config() const noexcept { return config_; }

private:
    void prune_old_crashes(TimePoint now);

    CrashSupervisorConfig config_{};
    std::deque<TimePoint> crash_timestamps_;
    uint32_t restart_attempt_ = 0u;
    bool quarantined_ = false;

    bool has_coordinator_contact_ = false;
    TimePoint last_coordinator_contact_{};

    bool has_progress_ = false;
    uint64_t last_layer_counter_ = 0u;
    TimePoint last_progress_time_{};
};

} // namespace gpumesh::daemon
