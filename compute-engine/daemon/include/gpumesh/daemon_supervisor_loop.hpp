#pragma once

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

#include "gpumesh/daemon_control.hpp"
#include "gpumesh/local_ipc.hpp"
#include "gpumesh/process_supervisor.hpp"

namespace gpumesh::daemon {

/// Configuration for the worker-kill auto-recovery supervisor loop.
struct RecoveryConfig {
    SupervisorConfig supervisor_config{};
    std::chrono::milliseconds poll_interval{25};
    std::chrono::milliseconds restart_delay_override{0};
    bool use_backoff = true;
};

/// Emitted by DaemonSupervisorLoop::tick() when a supervised worker exits unexpectedly.
struct WorkerRecoveryEvent {
    uint32_t previous_pid = 0;
    uint32_t new_pid = 0;
    int exit_code = 0;
    uint32_t crash_count = 0;
    uint64_t generation_id = 0;
    bool restarted = false;
    bool quarantined = false;
};

/// Supervises a compute worker process, tracking crashes, fencing generations,
/// rotating launch tokens, and auto-restarting unless quarantined.
class DaemonSupervisorLoop {
public:
    explicit DaemonSupervisorLoop(RecoveryConfig config = {});
    ~DaemonSupervisorLoop() = default;

    DaemonSupervisorLoop(const DaemonSupervisorLoop&) = delete;
    DaemonSupervisorLoop& operator=(const DaemonSupervisorLoop&) = delete;
    DaemonSupervisorLoop(DaemonSupervisorLoop&&) = delete;
    DaemonSupervisorLoop& operator=(DaemonSupervisorLoop&&) = delete;

    /// Starts the supervised worker process and records the initial generation ID.
    [[nodiscard]] bool start(
        const WorkerLaunchSpec& base_spec,
        uint64_t initial_generation_id,
        std::string& err_out);

    /// Polls for unexpected child exit; records crashes, bumps generation, rotates
    /// LaunchToken, and restarts the worker unless quarantined.
    [[nodiscard]] bool tick(
        std::vector<WorkerRecoveryEvent>& out_events,
        std::string& err_out);

    /// Cleanly stops the supervised worker process and disables auto-restart.
    [[nodiscard]] bool stop(std::string& err_out);

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] uint32_t current_pid() const noexcept;
    [[nodiscard]] uint64_t current_generation_id() const noexcept;
    [[nodiscard]] uint32_t crash_count() const noexcept;
    [[nodiscard]] bool is_quarantined() const noexcept;
    [[nodiscard]] const LaunchToken& current_launch_token() const noexcept;
    [[nodiscard]] const RecoveryConfig& config() const noexcept;
    [[nodiscard]] const GenerationFencedControlState& control_state() const noexcept;

private:
    RecoveryConfig config_{};
    ProcessSupervisor supervisor_;
    GenerationFencedControlState control_state_{};

    WorkerLaunchSpec base_spec_{};
    std::string pipeline_id_{"worker-supervisor"};
    uint64_t generation_id_ = 0;
    uint32_t current_pid_ = 0;
    bool supervision_active_ = false;
};

} // namespace gpumesh::daemon
