#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "gpumesh/daemon_control_client.hpp"
#include "gpumesh/daemon_supervisor.hpp"

namespace gpumesh::daemon {

struct DaemonDispatcherConfig {
    std::string node_id{};
    std::string data_advertise_host = "127.0.0.1";
    uint16_t default_data_port = 5000u;
};

using SendJsonFn = std::function<bool(std::string_view, std::string&)>;

/// Dispatches inbound Coordinator JSON control frames onto `DaemonSupervisorRuntime`
/// and emits `CommandResult` responses via `SendJsonFn`.
class DaemonCommandDispatcher {
public:
    DaemonCommandDispatcher(
        DaemonSupervisorRuntime& runtime,
        DaemonDispatcherConfig cfg,
        SendJsonFn send_fn);

    DaemonCommandDispatcher(const DaemonCommandDispatcher&) = delete;
    DaemonCommandDispatcher& operator=(const DaemonCommandDispatcher&) = delete;
    DaemonCommandDispatcher(DaemonCommandDispatcher&&) = delete;
    DaemonCommandDispatcher& operator=(DaemonCommandDispatcher&&) = delete;

    /// Parses and executes a single inbound JSON frame from the Coordinator.
    [[nodiscard]] bool handle_json(std::string_view json, std::string& err_out);

    [[nodiscard]] bool is_registered() const noexcept;
    [[nodiscard]] uint32_t heartbeat_ms() const noexcept;
    [[nodiscard]] uint32_t lease_ms() const noexcept;

    [[nodiscard]] bool draining() const noexcept;
    [[nodiscard]] std::string last_pipeline_id() const;
    [[nodiscard]] uint64_t last_generation() const noexcept;

    [[nodiscard]] std::vector<std::string> revoked_serials() const;
    [[nodiscard]] std::vector<std::string> revoked_node_ids() const;

private:
    [[nodiscard]] bool handle_registered(const ControlRegisteredMessage& msg);
    [[nodiscard]] bool handle_assign_pipeline(
        const ControlAssignPipelineMessage& msg,
        std::string& err_out);
    [[nodiscard]] bool handle_allocate_session(
        const ControlAllocateSessionMessage& msg,
        std::string& err_out);
    [[nodiscard]] bool handle_submit_turn(
        const ControlSubmitTurnMessage& msg,
        std::string& err_out);
    [[nodiscard]] bool handle_cancel_session(
        const ControlCancelSessionMessage& msg,
        std::string& err_out);
    [[nodiscard]] bool handle_evict_session(
        const ControlEvictSessionMessage& msg,
        std::string& err_out);
    [[nodiscard]] bool handle_drain(
        const ControlDrainMessage& msg,
        std::string& err_out);
    [[nodiscard]] bool handle_revocation_list(const ControlRevocationListMessage& msg);
    [[nodiscard]] bool handle_token_ack(
        const ControlTokenAckMessage& msg,
        std::string& err_out);

    [[nodiscard]] bool send_command_result(
        const ControlCommandResultMessage& res,
        std::string& err_out);

    DaemonSupervisorRuntime& runtime_;
    DaemonDispatcherConfig cfg_{};
    SendJsonFn send_fn_{};

    mutable std::mutex state_mutex_{};
    bool registered_ = false;
    uint32_t heartbeat_ms_ = 2000u;
    uint32_t lease_ms_ = 15000u;
    std::atomic<bool> draining_{false};
    std::string last_pipeline_id_{};
    uint64_t last_generation_ = 0u;
    uint32_t last_stage_index_ = 0u;
    bool has_last_stage_index_ = false;
    std::vector<std::string> revoked_serials_{};
    std::vector<std::string> revoked_node_ids_{};
};

} // namespace gpumesh::daemon
