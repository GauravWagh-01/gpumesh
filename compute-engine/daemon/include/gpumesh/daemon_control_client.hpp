#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "gpumesh/local_ipc.hpp"
#include "gpumesh/node_identity.hpp"

namespace gpumesh::daemon {

inline constexpr uint32_t kMaxControlJsonFrameBytes = 16u * 1024u * 1024u;

struct ControlRegisterMessage {
    std::string node_id{};
    std::string node_name{};
    std::string platform{};
    std::string daemon_version = "2.1.0";
    std::string engine_version = "2.1.0";
    uint32_t ipc_version = kLocalIpcVersion;
    uint32_t control_version = 2u;
    uint32_t gpms_version = 2u;
    std::string compute_backend = "mock";
    uint32_t cpu_cores = 1u;
    uint64_t ram_total_bytes = 0u;
    uint64_t vram_total_bytes = 0u;
    uint32_t max_concurrent_sessions = 16u;
    std::string data_advertise_host{};
    uint64_t timestamp_unix_ms = 0u;
};

struct ControlHeartbeatMessage {
    std::string node_id{};
    uint64_t seq = 0u;
    double cpu_utilization_pct = 0.0;
    uint64_t ram_used_bytes = 0u;
    double gpu_utilization_pct = 0.0;
    uint64_t vram_used_bytes = 0u;
    std::string worker_id{};
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0u;
    uint32_t active_sessions = 0u;
    uint32_t queue_depth = 0u;
    uint64_t kv_used_bytes = 0u;
    uint32_t restart_count = 0u;
    bool quarantined = false;
    uint64_t timestamp_unix_ms = 0u;
};

struct ControlStageFailureMessage {
    std::string node_id{};
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0u;
    uint32_t stage_index = 0u;
    std::string reason{};
    int32_t exit_code = 0;
    std::string detail{};
    std::vector<std::string> affected_session_ids{};
    uint64_t timestamp_unix_ms = 0u;
};

struct ControlTokenEventMessage {
    std::string node_id{};
    std::string session_id{};
    std::string turn_id{};
    uint64_t pipeline_generation_id = 0u;
    uint32_t token_index = 0u;
    int32_t token_id = 0;
    IpcFinishReason finish_reason = IpcFinishReason::NONE;
    uint64_t timestamp_unix_ms = 0u;
};

struct ControlCommandResultMessage {
    std::string node_id{};
    std::string command_id{};
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0u;
    std::string status = "SUCCEEDED";
    uint32_t progress_pct = 100u;
    uint32_t n_past = 0u;
    std::string error_code{};
    std::string error_message{};
    bool retryable = false;
    uint64_t timestamp_unix_ms = 0u;
};

struct ControlLeavingMessage {
    std::string node_id{};
    uint32_t deadline_ms = 5000u;
    std::string reason{};
    uint64_t timestamp_unix_ms = 0u;
};

/// Encodes a UTF-8 JSON payload into a 4-byte little-endian uint32 length-prefixed frame.
[[nodiscard]] bool encode_control_json_frame(
    std::string_view json,
    std::vector<uint8_t>& out_frame,
    std::string& err_out);

/// Decodes a 4-byte little-endian uint32 length-prefixed UTF-8 JSON frame.
[[nodiscard]] bool decode_control_json_frame(
    const uint8_t* frame_bytes,
    std::size_t frame_len,
    std::string& out_json,
    std::string& err_out);

/// Extracts the `"type"` string field from a control JSON message.
[[nodiscard]] bool parse_control_message_type(
    std::string_view json,
    std::string& out_type,
    std::string& err_out);

[[nodiscard]] std::string build_register_json(const ControlRegisterMessage& msg);
[[nodiscard]] std::string build_heartbeat_json(const ControlHeartbeatMessage& msg);
[[nodiscard]] std::string build_stage_failure_json(const ControlStageFailureMessage& msg);
[[nodiscard]] std::string build_token_event_json(const ControlTokenEventMessage& msg);
[[nodiscard]] std::string build_command_result_json(const ControlCommandResultMessage& msg);
[[nodiscard]] std::string build_leaving_json(const ControlLeavingMessage& msg);

[[nodiscard]] bool parse_register_json(
    std::string_view json,
    ControlRegisterMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_heartbeat_json(
    std::string_view json,
    ControlHeartbeatMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_stage_failure_json(
    std::string_view json,
    ControlStageFailureMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_token_event_json(
    std::string_view json,
    ControlTokenEventMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_command_result_json(
    std::string_view json,
    ControlCommandResultMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_leaving_json(
    std::string_view json,
    ControlLeavingMessage& out,
    std::string& err_out);

[[nodiscard]] const char* finish_reason_to_string(IpcFinishReason reason) noexcept;
[[nodiscard]] bool parse_finish_reason(std::string_view s, IpcFinishReason& out) noexcept;

/// OpenSSL TLS 1.3 mTLS TCP control client exchanging 4-byte LE uint32 length-prefixed JSON frames.
class DaemonControlClient {
public:
    DaemonControlClient() noexcept = default;
    ~DaemonControlClient();

    DaemonControlClient(const DaemonControlClient&) = delete;
    DaemonControlClient& operator=(const DaemonControlClient&) = delete;
    DaemonControlClient(DaemonControlClient&&) = delete;
    DaemonControlClient& operator=(DaemonControlClient&&) = delete;

    [[nodiscard]] bool connect(
        const std::string& host,
        uint16_t port,
        const NodeIdentityFiles& identity,
        const std::string& ca_pin,
        std::string& err_out,
        int timeout_ms = 10000);

    [[nodiscard]] bool send_json(std::string_view json, std::string& err_out);

    [[nodiscard]] bool recv_json(
        std::string& out_json,
        int timeout_ms,
        std::string& err_out);

    void close() noexcept;
    [[nodiscard]] bool is_connected() const noexcept;

private:
    std::uintptr_t sock_ = static_cast<std::uintptr_t>(-1);
    void* ssl_ctx_ = nullptr;
    void* ssl_ = nullptr;
    mutable std::mutex write_mutex_{};
    mutable std::mutex read_mutex_{};
};

} // namespace gpumesh::daemon
