#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "gpumesh/compute_backend.hpp"
#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/types.hpp"

namespace gpumesh {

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
    std::string peer_auth_secret{};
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
    bool dispatch_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);

    bool handle_activation_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);
    bool handle_token_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);
    bool handle_terminal_frame(const FrameHeader& header, const std::vector<uint8_t>& payload);

    std::shared_ptr<SessionState> get_or_create_session(uint64_t session_id,
                                                        uint32_t sequence_id,
                                                        const SessionConfig& config,
                                                        bool create_if_missing);
    void finish_session(const std::shared_ptr<SessionState>& state,
                        ExecutionStatus status,
                        const std::string& error);

    bool ensure_next_hop_connected_locked();
    [[nodiscard]] bool has_next_endpoint();
    bool send_raw_to_next_hop(const std::vector<uint8_t>& frame);
    bool send_error_to_next_hop(uint64_t session_id,
                                uint32_t sequence_id,
                                uint32_t sequence_pos,
                                uint16_t stage_id,
                                const std::string& error_message);
    bool send_decode_complete_to_next_hop(uint64_t session_id,
                                          uint32_t sequence_id,
                                          uint32_t sequence_pos,
                                          uint16_t stage_id,
                                          ExecutionStatus status);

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

    std::thread accept_thread_{};
    std::mutex conn_mutex_{};
    std::vector<std::shared_ptr<net::TcpSocket>> active_sockets_{};
    std::vector<std::thread> conn_threads_{};

    std::mutex next_hop_mutex_{};
    net::TcpSocket next_hop_socket_{};

    std::mutex sessions_mutex_{};
    std::unordered_map<uint64_t, std::shared_ptr<SessionState>> sessions_{};
};

} // namespace gpumesh
