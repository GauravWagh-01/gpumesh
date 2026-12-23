#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace gpumesh::daemon {

inline constexpr uint32_t kLocalIpcMagic = 0x47504C49u; // ASCII "GPLI"
inline constexpr uint32_t kLocalIpcVersion = 1u;
inline constexpr std::size_t kLaunchTokenBytes = 32u;
inline constexpr std::size_t kLocalIpcHeaderBytes = 20u;
inline constexpr uint32_t kMaxLocalIpcPayloadBytes = 16u * 1024u * 1024u;

using LaunchToken = std::array<uint8_t, kLaunchTokenBytes>;

enum class IpcStageRole : uint8_t {
    UNSPECIFIED = 0,
    FIRST = 1,
    MIDDLE = 2,
    LAST = 3,
    SINGLE = 4,
};

enum class IpcAllocatePhase : uint8_t {
    UNSPECIFIED = 0,
    PREPARE = 1,
    COMMIT = 2,
    ABORT = 3,
};

enum class IpcFinishReason : uint8_t {
    UNSPECIFIED = 0,
    NONE = 1,
    STOP_EOS = 2,
    STOP_MAX_TOKENS = 3,
    STOP_SEQUENCE = 4,
    CANCELLED = 5,
    FINISH_ERROR = 6,
};

enum class IpcDataType : uint8_t {
    UNSPECIFIED = 0,
    FP32 = 1,
    FP16 = 2,
    BF16 = 3,
    INT32 = 4,
};

enum class IpcMessageType : uint16_t {
    HELLO = 1,
    LOAD_SHARD = 2,
    LOAD_RESULT = 3,
    RESERVE_SESSION = 4,
    SESSION_RESULT = 5,
    SUBMIT_TURN = 6,
    CANCEL_SESSION = 7,
    EVICT_SESSION = 8,
    TOKEN_EVENT = 9,
    TOKEN_ACK = 10,
    STAGE_FAILURE = 11,
    HEALTH = 12,
    SHUTDOWN = 13,
};

struct ControlError {
    std::string code{};
    std::string message{};
    bool retryable = false;
};

struct PeerEndpoint {
    std::string node_id{};
    std::string host{};
    uint32_t port = 0;
};

struct StageAssignment {
    std::string node_id{};
    std::string worker_id{};
    IpcStageRole stage_role = IpcStageRole::UNSPECIFIED;
    uint32_t stage_index = 0;
    uint32_t layer_start = 0;
    uint32_t layer_end = 0;
    std::string backend{};
    uint32_t gpu_layers = 0;
    std::string artifact_manifest_hash{};
    std::string manifest_url{};
    std::string artifact_url{};
    std::string artifact_sha256{};
    bool tied_embeddings = false;
    bool includes_token_embd = false;
    bool includes_output_norm = false;
    bool includes_output_weight = false;
    PeerEndpoint upstream_peer{};
    PeerEndpoint downstream_peer{};
    PeerEndpoint first_stage_peer{};
};

struct TransportConfiguration {
    uint32_t data_port_min = 0;
    uint32_t data_port_max = 0;
    uint32_t max_frame_bytes = 0;
    uint32_t max_inflight_batches = 0;
};

struct ResourceLimits {
    uint32_t n_seq_max = 0;
    uint32_t kv_cells = 0;
    uint32_t n_batch = 0;
};

struct AllocateSession {
    std::string session_id{};
    uint32_t sequence_id = 0;
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0;
    uint32_t n_ctx = 0;
    IpcAllocatePhase phase = IpcAllocatePhase::UNSPECIFIED;
    IpcDataType kv_cache_data_type = IpcDataType::FP16;
};

struct SamplingConfig {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    int32_t repeat_last_n = 64;
    uint64_t seed = 0;
    bool greedy = false;
};

struct StopConfig {
    std::vector<int32_t> eos_token_ids{};
    int32_t max_tokens = 256;
    std::vector<std::string> stop_sequences{};
};

struct Hello {
    LaunchToken launch_token{};
    uint32_t pid = 0;
    uint32_t ipc_version = kLocalIpcVersion;
};

struct LoadShard {
    std::string command_id{};
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0;
    StageAssignment stage{};
    TransportConfiguration transport_configuration{};
    ResourceLimits resource_limits{};
};

struct LoadResult {
    std::string command_id{};
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0;
    bool success = false;
    uint64_t kv_capacity_bytes = 0;
    ControlError error{};
};

struct ReserveSession {
    std::string command_id{};
    AllocateSession allocation{};
};

struct SessionResult {
    std::string command_id{};
    std::string session_id{};
    uint64_t pipeline_generation_id = 0;
    bool success = false;
    uint32_t n_past = 0;
    ControlError error{};
};

struct SubmitTurn {
    std::string session_id{};
    std::string turn_id{};
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0;
    std::vector<int32_t> input_token_ids{};
    uint32_t start_sequence_pos = 0;
    uint32_t first_token_index = 0;
    SamplingConfig sampling_config{};
    StopConfig stop_config{};
    uint32_t generated_so_far = 0;
    std::vector<int32_t> prior_token_ids{};
    bool truncate = false;
};

struct CancelSession {
    std::string session_id{};
    std::string turn_id{};
    uint64_t pipeline_generation_id = 0;
    IpcFinishReason reason = IpcFinishReason::CANCELLED;
    std::string detail{};
};

struct EvictSession {
    std::string session_id{};
    uint64_t pipeline_generation_id = 0;
    std::string reason{};
};

struct TokenEvent {
    std::string session_id{};
    std::string turn_id{};
    uint64_t pipeline_generation_id = 0;
    uint32_t token_index = 0;
    int32_t token_id = 0;
    IpcFinishReason finish_reason = IpcFinishReason::NONE;
    uint64_t timestamp_unix_ms = 0;
};

struct TokenAck {
    std::string session_id{};
    uint64_t pipeline_generation_id = 0;
    uint32_t committed_through_index = 0;
};

struct StageFailure {
    std::string pipeline_id{};
    uint64_t pipeline_generation_id = 0;
    uint32_t stage_index = 0;
    std::string reason{};
    int32_t exit_code = 0;
    std::string detail{};
    std::vector<std::string> affected_session_ids{};
};

struct Health {
    uint64_t seq = 0;
    uint32_t queue_depth = 0;
    uint64_t kv_used_bytes = 0;
    uint64_t progress_counter = 0;
};

struct Shutdown {
    uint32_t deadline_ms = 0;
};

using IpcPayload = std::variant<
    Hello,
    LoadShard,
    LoadResult,
    ReserveSession,
    SessionResult,
    SubmitTurn,
    CancelSession,
    EvictSession,
    TokenEvent,
    TokenAck,
    StageFailure,
    Health,
    Shutdown>;

struct IpcMessage {
    uint64_t timestamp_unix_ms = 0;
    IpcPayload payload{Hello{}};

    [[nodiscard]] IpcMessageType type() const noexcept;
};

/// Generates a 256-bit cryptographically secure random launch token via OS CSPRNG.
[[nodiscard]] LaunchToken generate_launch_token();

/// Constant-time comparison of arbitrary byte arrays.
[[nodiscard]] bool constant_time_equal_bytes(
    const uint8_t* a,
    const uint8_t* b,
    std::size_t len) noexcept;

/// Constant-time comparison of two 256-bit launch tokens.
[[nodiscard]] bool constant_time_token_equal(
    const LaunchToken& a,
    const LaunchToken& b) noexcept;

/// Reads exactly 32 bytes from stdin pipe (never argv or environment).
[[nodiscard]] bool read_launch_token_from_stdin(
    LaunchToken& out_token,
    std::string& err_out);

/// Formats a launch token as lowercase 64-char hex.
[[nodiscard]] std::string launch_token_to_hex(const LaunchToken& token);

/// Encodes an IpcMessage into a little-endian framed byte buffer.
[[nodiscard]] std::vector<uint8_t> encode_ipc_frame(const IpcMessage& msg);

/// Decodes a complete little-endian IPC frame (header + payload).
[[nodiscard]] bool decode_ipc_frame(
    const uint8_t* data,
    std::size_t len,
    IpcMessage& out_msg,
    std::string& err_out);

/// Bidirectional framed connection over an AF_UNIX stream socket.
class LocalIpcConnection {
public:
    LocalIpcConnection() noexcept = default;
    ~LocalIpcConnection();

    LocalIpcConnection(const LocalIpcConnection&) = delete;
    LocalIpcConnection& operator=(const LocalIpcConnection&) = delete;
    LocalIpcConnection(LocalIpcConnection&& other) noexcept;
    LocalIpcConnection& operator=(LocalIpcConnection&& other) noexcept;

    [[nodiscard]] bool is_connected() const noexcept;
    void close() noexcept;

    [[nodiscard]] bool send_message(const IpcMessage& msg, std::string& err_out);
    [[nodiscard]] bool recv_message(
        IpcMessage& out_msg,
        std::string& err_out,
        int timeout_ms = -1);

    template <typename PayloadT>
    [[nodiscard]] bool send_payload(
        PayloadT payload,
        std::string& err_out,
        uint64_t timestamp_unix_ms = 0) {
        IpcMessage msg{};
        msg.timestamp_unix_ms = timestamp_unix_ms;
        msg.payload = std::move(payload);
        return send_message(msg, err_out);
    }

private:
    friend class LocalIpcServer;
    friend class LocalIpcClient;

    explicit LocalIpcConnection(std::uintptr_t native_handle) noexcept;

    std::uintptr_t handle_ = static_cast<std::uintptr_t>(-1);
    mutable std::mutex write_mutex_{};
    mutable std::mutex read_mutex_{};
};

/// AF_UNIX stream socket server owned by the worker daemon.
class LocalIpcServer {
public:
    LocalIpcServer() noexcept = default;
    ~LocalIpcServer();

    LocalIpcServer(const LocalIpcServer&) = delete;
    LocalIpcServer& operator=(const LocalIpcServer&) = delete;
    LocalIpcServer(LocalIpcServer&& other) noexcept;
    LocalIpcServer& operator=(LocalIpcServer&& other) noexcept;

    [[nodiscard]] bool listen(
        const std::string& socket_path,
        std::string& err_out,
        int* out_sys_err = nullptr);

    /// Accepts one worker connection and validates Hello.launch_token in constant time.
    /// Closes the accepted socket immediately on mismatch or malformed Hello.
    [[nodiscard]] bool accept_authenticated(
        const LaunchToken& expected_token,
        LocalIpcConnection& out_conn,
        Hello& out_hello,
        std::string& err_out,
        int timeout_ms = 5000);

    [[nodiscard]] bool is_listening() const noexcept;
    [[nodiscard]] const std::string& socket_path() const noexcept;
    void close() noexcept;

private:
    std::uintptr_t listen_handle_ = static_cast<std::uintptr_t>(-1);
    std::string socket_path_{};
};

/// AF_UNIX stream socket client used by supervised compute workers.
class LocalIpcClient {
public:
    LocalIpcClient() noexcept = default;
    ~LocalIpcClient() = default;

    LocalIpcClient(const LocalIpcClient&) = delete;
    LocalIpcClient& operator=(const LocalIpcClient&) = delete;
    LocalIpcClient(LocalIpcClient&&) noexcept = default;
    LocalIpcClient& operator=(LocalIpcClient&&) noexcept = default;

    [[nodiscard]] bool connect(
        const std::string& socket_path,
        std::string& err_out,
        int* out_sys_err = nullptr);

    [[nodiscard]] bool send_hello(
        const LaunchToken& token,
        uint32_t pid,
        std::string& err_out);

    [[nodiscard]] bool send_message(const IpcMessage& msg, std::string& err_out);
    [[nodiscard]] bool recv_message(
        IpcMessage& out_msg,
        std::string& err_out,
        int timeout_ms = -1);

    [[nodiscard]] bool is_connected() const noexcept;
    [[nodiscard]] LocalIpcConnection& connection() noexcept;
    void close() noexcept;

private:
    LocalIpcConnection conn_{};
};

} // namespace gpumesh::daemon
