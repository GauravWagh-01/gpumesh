#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpumesh/batch_scheduler.hpp"
#include "gpumesh/compute_backend.hpp"
#include "gpumesh/mtls_transport.hpp"
#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/wire_protocol_v2.hpp"

namespace gpumesh {

enum class DataPlaneSecurityMode : uint8_t {
    LOCAL_LOOPBACK = 0,
    MTLS = 1,
};

struct MtlsDataPlaneConfig {
    net::MtlsConfig server_tls{};
    net::MtlsConfig client_tls{};
    std::array<uint8_t, 16> pipeline_id{};
    uint64_t pipeline_generation_id = 1u;
    uint8_t stage_index = 0u;
    std::string expected_prev_spiffe_id{};
    std::string expected_next_spiffe_id{};
};

using TokenEventCallback = std::function<void(uint64_t session_id,
                                              uint32_t sequence_pos,
                                              int32_t token_id,
                                              bool is_final,
                                              ExecutionStatus status)>;

using SessionFinishedCallback = std::function<void(uint64_t session_id,
                                                   ExecutionStatus status,
                                                   const std::string& error)>;

struct WorkerNodeConfig {
    std::string worker_id{};
    StageRole role = StageRole::SINGLE;
    std::string bind_host = "127.0.0.1";
    uint16_t listen_port = 0;
    std::string next_host{};
    uint16_t next_port = 0;
    ShardAssignment shard{};
    SessionConfig default_session_config{};
    uint32_t socket_timeout_ms = 5000;
    // Continuous batching: fail in-flight sessions when the next hop stops
    // replying for this long. 0 derives a safe value from socket_timeout_ms.
    uint32_t peer_loss_timeout_ms = 0;
    DataPlaneSecurityMode security_mode = DataPlaneSecurityMode::LOCAL_LOOPBACK;
    MtlsDataPlaneConfig mtls{};
    bool enable_continuous_batching = false;
    BatchSchedulerConfig batch_scheduler{};
    TokenEventCallback on_token_event{};
    SessionFinishedCallback on_session_finished{};
};

class WorkerNode {
public:
    WorkerNode(WorkerNodeConfig config, std::shared_ptr<IComputeBackend> backend);
    ~WorkerNode();

    WorkerNode(const WorkerNode&) = delete;
    WorkerNode& operator=(const WorkerNode&) = delete;
    WorkerNode(WorkerNode&&) = delete;
    WorkerNode& operator=(WorkerNode&&) = delete;

    bool start();
    [[nodiscard]] uint16_t bound_port() const noexcept;
    void set_next_endpoint(std::string host, uint16_t port);
    void stop();

    bool run_session_prompt(uint64_t session_id,
                            const std::vector<int32_t>& prompt_tokens,
                            const SessionConfig& config);

    bool submit_batched_turn(uint64_t session_id,
                             const std::vector<int32_t>& prompt_tokens,
                             const SessionConfig& config,
                             std::array<uint8_t, 16> turn_id = {});
    // Sets per-session SamplingConfig/StopConfig on downstream stages so
    // sessions in one batch can use different settings (§8.4). Call before
    // FIRST sends the turn's activation entries.
    bool configure_batched_session(uint64_t session_id, const SessionConfig& config);
    bool cancel_batched_session(uint64_t session_id);
    [[nodiscard]] uint64_t batch_scheduler_stale_drops() const noexcept;
    [[nodiscard]] std::size_t batch_scheduler_inflight_batches() const noexcept;

    [[nodiscard]] uint64_t stale_generation_drops() const noexcept;
    [[nodiscard]] uint64_t protocol_errors() const noexcept;
    [[nodiscard]] uint64_t pipeline_generation_id() const noexcept;
    void set_pipeline_generation(uint64_t generation_id);
    bool update_revoked_serials(const std::unordered_set<std::string>& revoked_serials_hex,
                                std::string* err_out = nullptr);

private:
    struct SessionState {
        uint64_t session_id = 0;
        std::string session_id_str{};
        uint32_t sequence_id = 0;
        SessionConfig config{};
        bool kv_allocated = false;
        bool prefill_done = false;
        bool finished = false;
        uint32_t next_sequence_pos = 0;
        std::mutex step_mutex{};
    };

    void accept_loop();
    void handle_connection(std::shared_ptr<net::TcpSocket> socket);
    void handle_mtls_connection(std::shared_ptr<net::MtlsSocket> socket,
                                std::shared_ptr<net::MtlsContext> ctx);
    bool dispatch_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);
    bool dispatch_mtls_frame(const FrameHeaderV2& header,
                             const std::vector<net::FrameEntryV2>& entries,
                             const std::vector<uint8_t>& payload);

    void scheduler_loop();
    void fail_scheduled_batch(const ScheduledBatch& batch, const std::string& error);
    void handle_single_batch_result(const ScheduledBatch& batch,
                                    const BatchExecutionResult& batch_res);
    void handle_first_batch_result(const ScheduledBatch& batch,
                                   const BatchExecutionResult& batch_res);
    bool handle_mtls_activations_batch(const FrameHeaderV2& header,
                                       const std::vector<net::FrameEntryV2>& entries,
                                       const std::vector<uint8_t>& payload);
    bool handle_mtls_tokens_batch(const FrameHeaderV2& header,
                                  const std::vector<net::FrameEntryV2>& entries,
                                  const std::vector<uint8_t>& payload);
    bool handle_mtls_decode_complete_batch(const FrameHeaderV2& header,
                                           const std::vector<net::FrameEntryV2>& entries);
    bool handle_mtls_error_batch(const FrameHeaderV2& header,
                                 const std::vector<net::FrameEntryV2>& entries,
                                 const std::vector<uint8_t>& payload);
    void notify_scheduler_decode_token(uint64_t session_id,
                                       uint32_t sequence_pos,
                                       int32_t token_id,
                                       ExecutionStatus status,
                                       uint64_t pipeline_generation_id,
                                       std::array<uint8_t, 16> turn_id = {});

    bool handle_activation_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);
    bool handle_token_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);
    bool handle_terminal_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);

    bool process_activation(uint64_t session_id,
                            uint32_t sequence_id,
                            uint32_t sequence_pos,
                            uint16_t stage_id,
                            uint16_t tensor_id,
                            Tensor activation_tensor);
    bool process_token(uint64_t session_id,
                       uint32_t sequence_id,
                       uint32_t sequence_pos,
                       int32_t token_id);
    bool process_terminal(uint64_t session_id,
                          uint32_t sequence_id,
                          uint32_t sequence_pos,
                          uint16_t stage_id,
                          ExecutionStatus status,
                          const std::string& error_msg,
                          bool is_decode_complete,
                          bool is_cancel,
                          const FrameHeader* raw_v1_header,
                          const std::vector<uint8_t>* raw_v1_payload);

    std::shared_ptr<SessionState> get_or_create_session(uint64_t session_id,
                                                        uint32_t sequence_id,
                                                        const SessionConfig& config,
                                                        bool create_if_missing);
    void finish_session(const std::shared_ptr<SessionState>& state,
                        ExecutionStatus status,
                        const std::string& error);

    bool ensure_next_hop_connected_locked();
    bool ensure_next_hop_mtls_connected_locked();
    [[nodiscard]] bool has_next_endpoint();
    bool send_raw_to_next_hop(const std::vector<uint8_t>& frame);
    bool send_v2_to_next_hop(FrameTypeV2 frame_type,
                              const std::vector<net::FrameEntryV2>& entries,
                              const uint8_t* payload,
                              std::size_t payload_size,
                              std::optional<uint64_t> explicit_batch_id = std::nullopt);
    bool send_activation_to_next_hop(uint64_t session_id,
                                     uint32_t sequence_id,
                                     uint32_t sequence_pos,
                                     uint16_t stage_id,
                                     uint16_t tensor_id,
                                     BatchPhaseV2 phase,
                                     const Tensor& activation);
    bool send_token_to_next_hop(uint64_t session_id,
                                uint32_t sequence_id,
                                uint32_t sequence_pos,
                                uint16_t stage_id,
                                int32_t token_id);
    bool send_error_to_next_hop(uint64_t session_id,
                                uint32_t sequence_id,
                                uint32_t sequence_pos,
                                uint16_t stage_id,
                                const std::string& error_message,
                                std::optional<uint64_t> explicit_batch_id = std::nullopt);
    bool send_decode_complete_to_next_hop(uint64_t session_id,
                                          uint32_t sequence_id,
                                          uint32_t sequence_pos,
                                          uint16_t stage_id,
                                          ExecutionStatus status);

    void rebuild_revoked_serials_locked();
    [[nodiscard]] bool is_peer_serial_revoked(const std::string& peer_serial_hex) const;

    static bool pack_v2_activations(std::vector<net::FrameEntryV2>& entries,
                                    const std::vector<const Tensor*>& activations,
                                    std::vector<uint8_t>& out_payload);
    static Tensor make_prompt_token_tensor(const std::vector<int32_t>& prompt_tokens);
    static Tensor make_single_token_tensor(int32_t token_id);
    static bool decode_session_error_payload(const std::vector<uint8_t>& payload,
                                             std::string& out_error);
    static ExecutionStatus stop_reason_to_status(uint16_t reason) noexcept;

    WorkerNodeConfig config_{};
    std::shared_ptr<IComputeBackend> backend_{};

    net::TcpServer server_{};
    std::atomic<uint16_t> bound_port_{0};
    std::atomic<bool> running_{false};
    std::atomic<uint64_t> pipeline_generation_id_{1u};
    std::atomic<uint64_t> stale_generation_drops_{0u};
    std::atomic<uint64_t> protocol_errors_{0u};
    std::atomic<int64_t> last_ring_activity_ms_{0};

    // Kept alive longer than any MtlsSocket created from them.
    mutable std::mutex mtls_ctx_mutex_{};
    std::shared_ptr<net::MtlsContext> server_mtls_ctx_{};
    std::shared_ptr<net::MtlsContext> client_mtls_ctx_{};
    std::unordered_set<std::string> normalized_revoked_serials_{};

    std::thread accept_thread_{};
    std::mutex conn_mutex_{};
    std::vector<std::shared_ptr<net::TcpSocket>> active_sockets_{};
    std::vector<std::shared_ptr<net::MtlsSocket>> active_mtls_sockets_{};
    std::vector<std::thread> conn_threads_{};

    std::mutex next_hop_mutex_{};
    net::TcpSocket next_hop_socket_{};
    std::shared_ptr<net::MtlsContext> next_hop_mtls_ctx_{};
    std::shared_ptr<net::MtlsSocket> next_hop_mtls_socket_{};
    uint64_t next_hop_link_seq_ = 1u;
    uint64_t next_batch_id_ = 1u;

    std::mutex sessions_mutex_{};
    std::unordered_map<uint64_t, std::shared_ptr<SessionState>> sessions_{};

    mutable std::mutex batch_scheduler_mutex_{};
    std::condition_variable scheduler_cv_{};
    std::unique_ptr<BatchScheduler> batch_scheduler_{};
    std::thread scheduler_thread_{};
};

} // namespace gpumesh
