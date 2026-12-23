#include "gpumesh/daemon_supervisor_loop.hpp"

#include <chrono>
#include <exception>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace gpumesh::daemon {

DaemonSupervisorLoop::DaemonSupervisorLoop(RecoveryConfig config)
    : config_(config),
      supervisor_(config.supervisor_config) {}

bool DaemonSupervisorLoop::start(
    const WorkerLaunchSpec& base_spec,
    uint64_t initial_generation_id,
    std::string& err_out) {
    err_out.clear();
    if (supervision_active_ || supervisor_.is_running()) {
        err_out = "supervisor loop is already active";
        return false;
    }
    if (initial_generation_id == 0u) {
        err_out = "initial_generation_id must be greater than 0";
        return false;
    }

    base_spec_ = base_spec;

    WorkerLaunchSpec launch_spec = base_spec_;
    if (!launch_spec.launch_token.has_value()) {
        try {
            launch_spec.launch_token = generate_launch_token();
        } catch (const std::exception& ex) {
            err_out = ex.what();
            return false;
        }
    }

    if (!supervisor_.start(launch_spec, err_out)) {
        return false;
    }

    generation_id_ = initial_generation_id;
    current_pid_ = supervisor_.child_pid();
    supervision_active_ = true;

    // Reset control state with a fresh pipeline ID on initial start if needed;
    // GenerationFencedControlState accepts any generation on a new pipeline_id.
    (void)control_state_.set_active_pipeline(pipeline_id_, generation_id_);
    return true;
}

bool DaemonSupervisorLoop::tick(
    std::vector<WorkerRecoveryEvent>& out_events,
    std::string& err_out) {
    err_out.clear();
    if (!supervision_active_) {
        return true;
    }

    int exit_code = 0;
    if (!supervisor_.poll_exit(exit_code)) {
        return true;
    }

    const uint32_t previous_pid = current_pid_;
    current_pid_ = 0u;

    const bool quarantined = supervisor_.crash_tracker().record_crash();
    const uint32_t total_crashes = supervisor_.crash_tracker().total_crashes();

    ++generation_id_;
    if (!control_state_.set_active_pipeline(pipeline_id_, generation_id_)) {
        err_out = "failed to advance generation-fenced control state";
        supervision_active_ = false;
        return false;
    }

    WorkerRecoveryEvent event{};
    event.previous_pid = previous_pid;
    event.exit_code = exit_code;
    event.crash_count = total_crashes;
    event.generation_id = generation_id_;

    if (quarantined) {
        supervision_active_ = false;
        event.new_pid = 0u;
        event.restarted = false;
        event.quarantined = true;
        out_events.push_back(event);
        return true;
    }

    const std::chrono::milliseconds delay = config_.use_backoff
        ? std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::seconds{supervisor_.crash_tracker().next_backoff_seconds()})
        : config_.restart_delay_override;

    if (delay > std::chrono::milliseconds{0}) {
        std::this_thread::sleep_for(delay);
    }

    WorkerLaunchSpec restart_spec = base_spec_;
    try {
        restart_spec.launch_token = generate_launch_token();
    } catch (const std::exception& ex) {
        err_out = ex.what();
        supervision_active_ = false;
        return false;
    }

    if (!supervisor_.start(restart_spec, err_out)) {
        supervision_active_ = false;
        return false;
    }

    current_pid_ = supervisor_.child_pid();
    event.new_pid = current_pid_;
    event.restarted = true;
    event.quarantined = false;
    out_events.push_back(event);
    return true;
}

bool DaemonSupervisorLoop::stop(std::string& err_out) {
    err_out.clear();
    supervision_active_ = false;
    int exit_code = 0;
    const bool ok = supervisor_.stop(
        config_.supervisor_config.default_shutdown_deadline,
        exit_code,
        err_out);
    current_pid_ = 0u;
    return ok;
}

bool DaemonSupervisorLoop::is_running() const noexcept {
    return supervisor_.is_running();
}

uint32_t DaemonSupervisorLoop::current_pid() const noexcept {
    return supervisor_.is_running() ? supervisor_.child_pid() : 0u;
}

uint64_t DaemonSupervisorLoop::current_generation_id() const noexcept {
    return generation_id_;
}

uint32_t DaemonSupervisorLoop::crash_count() const noexcept {
    return supervisor_.crash_tracker().total_crashes();
}

bool DaemonSupervisorLoop::is_quarantined() const noexcept {
    return supervisor_.crash_tracker().is_quarantined();
}

const LaunchToken& DaemonSupervisorLoop::current_launch_token() const noexcept {
    return supervisor_.launch_token();
}

const RecoveryConfig& DaemonSupervisorLoop::config() const noexcept {
    return config_;
}

const GenerationFencedControlState& DaemonSupervisorLoop::control_state() const noexcept {
    return control_state_;
}

} // namespace gpumesh::daemon
