#pragma once

#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <variant>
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
    uint16_t data_port = 0u;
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
    std::string command_type{};
    uint32_t stage_index = 0u;
    bool has_stage_index = false;
    std::string session_id{};
    std::string phase{};
    uint64_t sequence_id = 0u;
    bool has_sequence_id = false;
};

struct ControlLeavingMessage {
    std::string node_id{};
    uint32_t deadline_ms = 5000u;
    std::string reason{};
    uint64_t timestamp_unix_ms = 0u;
};

// Inbound Coordinator -> Daemon control messages

struct ControlRegisteredMessage {
    std::string node_id{};
    uint32_t heartbeat_ms = 2000u;
    uint32_t lease_ms = 15000u;
};

struct ControlAssignPipelineStage {
    std::string node_id{};
    std::string worker_id{};
    std::string role{};
    uint32_t stage_index = 0u;
    uint32_t start_layer = 0u;
    uint32_t end_layer = 0u;
    std::string backend{};
    uint32_t gpu_layers = 0u;
    std::string data_host{};
    uint32_t data_port = 0u;
};

struct ControlAssignPipelineMessage {
    std::string command_id{};
    std::string pipeline_id{};
    uint64_t generation = 0u;
    std::string model_id{};
    std::string model_version{};
    std::string security_mode{};
    std::vector<ControlAssignPipelineStage> stages{};
};

struct ControlAllocateSessionMessage {
    std::string command_id{};
    std::string session_id{};
    uint64_t sequence_id = 0u;
    std::string pipeline_id{};
    uint64_t generation = 0u;
    uint32_t n_ctx = 4096u;
    std::string phase{};
    std::string kv_cache_data_type = "FP16";
};

struct ControlSubmitTurnMessage {
    std::string command_id{};
    std::string session_id{};
    std::string turn_id{};
    std::string pipeline_id{};
    uint64_t generation = 0u;
    std::vector<int32_t> input_token_ids{};
    uint32_t start_sequence_pos = 0u;
    uint32_t first_token_index = 0u;
    SamplingConfig sampling_config{};
    StopConfig stop_config{};
};

struct ControlCancelSessionMessage {
    std::string command_id{};
    std::string session_id{};
    std::string turn_id{};
    uint64_t generation = 0u;
    std::string reason{};
    std::string detail{};
};

struct ControlEvictSessionMessage {
    std::string command_id{};
    std::string session_id{};
    uint64_t generation = 0u;
    std::string reason{};
};

struct ControlDrainMessage {
    std::string command_id{};
    uint64_t deadline_ms = 0u;
    bool force = false;
    std::string reason{};
};

struct ControlRevocationListMessage {
    std::vector<std::string> revoked_serials{};
    std::vector<std::string> revoked_node_ids{};
};

struct ControlTokenAckMessage {
    std::string session_id{};
    uint64_t generation = 0u;
    uint32_t committed_through_index = 0u;
};

using CoordinatorCommandPayload = std::variant<
    ControlRegisteredMessage,
    ControlAssignPipelineMessage,
    ControlAllocateSessionMessage,
    ControlSubmitTurnMessage,
    ControlCancelSessionMessage,
    ControlEvictSessionMessage,
    ControlDrainMessage,
    ControlRevocationListMessage,
    ControlTokenAckMessage>;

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

[[nodiscard]] bool parse_registered_json(
    std::string_view json,
    ControlRegisteredMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_assign_pipeline_json(
    std::string_view json,
    ControlAssignPipelineMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_allocate_session_json(
    std::string_view json,
    ControlAllocateSessionMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_submit_turn_json(
    std::string_view json,
    ControlSubmitTurnMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_cancel_session_json(
    std::string_view json,
    ControlCancelSessionMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_evict_session_json(
    std::string_view json,
    ControlEvictSessionMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_drain_json(
    std::string_view json,
    ControlDrainMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_revocation_list_json(
    std::string_view json,
    ControlRevocationListMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_token_ack_json(
    std::string_view json,
    ControlTokenAckMessage& out,
    std::string& err_out);
[[nodiscard]] bool parse_coordinator_command_json(
    std::string_view json,
    CoordinatorCommandPayload& out,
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
