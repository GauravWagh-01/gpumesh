#include "gpumesh/daemon_supervisor.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

namespace gpumesh::daemon {

namespace {

[[nodiscard]] bool is_timeout_error(const std::string& err) noexcept {
    return err == "IPC read timed out";
}

} // namespace

DaemonSupervisorRuntime::DaemonSupervisorRuntime(DaemonSupervisorCallbacks callbacks)
    : callbacks_(std::move(callbacks)) {}

DaemonSupervisorRuntime::~DaemonSupervisorRuntime() {
    stop(5000u);
}

void DaemonSupervisorRuntime::set_callbacks(DaemonSupervisorCallbacks callbacks) {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    callbacks_ = std::move(callbacks);
}

DaemonSupervisorCallbacks DaemonSupervisorRuntime::snapshot_callbacks() const {
    std::lock_guard<std::mutex> lock(callback_mutex_);
    return callbacks_;
}

bool DaemonSupervisorRuntime::launch_and_authenticate(
    std::string& err_out,
    uint32_t& out_pid) {
    err_out.clear();
    out_pid = 0u;

    WorkerLaunchSpec spec{};
    spec.executable_path = config_.worker_executable;
    spec.working_directory = config_.working_directory;
    spec.args.reserve(2u + config_.worker_args.size());
    spec.args.emplace_back("--daemon-ipc");
    spec.args.push_back(config_.socket_path);
    for (const auto& extra : config_.worker_args) {
        spec.args.push_back(extra);
    }

    if (!supervisor_->start(spec, err_out)) {
        return false;
    }

    Hello hello{};
    if (!server_.accept_authenticated(
            supervisor_->launch_token(),
            conn_,
            hello,
            err_out,
            config_.hello_timeout_ms)) {
        supervisor_->terminate_force();
        conn_.close();
        return false;
    }

    out_pid = supervisor_->child_pid();
    if (out_pid == 0u) {
        out_pid = hello.pid;
    }
    worker_connected_.store(true, std::memory_order_release);
    return true;
}

bool DaemonSupervisorRuntime::start(
    const DaemonSupervisorConfig& cfg,
    std::string& err_out,
    int* out_sys_err) {
    err_out.clear();
    if (out_sys_err != nullptr) {
        *out_sys_err = 0;
    }

    std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);
    if (running_.load(std::memory_order_acquire)) {
        err_out = "DaemonSupervisorRuntime is already running";
        return false;
    }
    if (cfg.socket_path.empty()) {
        err_out = "socket_path must not be empty";
        return false;
    }
    if (cfg.worker_executable.empty()) {
        err_out = "worker_executable must not be empty";
        return false;
    }

    config_ = cfg;
    supervisor_ = std::make_unique<ProcessSupervisor>(config_.supervisor_config);
    stop_requested_.store(false, std::memory_order_release);
    worker_connected_.store(false, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        control_state_ = GenerationFencedControlState{};
        current_pipeline_id_.clear();
        current_generation_id_ = 0u;
        current_stage_index_ = 0u;
        active_session_ids_.clear();
    }

    if (!server_.listen(config_.socket_path, err_out, out_sys_err)) {
        supervisor_.reset();
        return false;
    }

    uint32_t initial_pid = 0u;
    if (!launch_and_authenticate(err_out, initial_pid)) {
        server_.close();
        supervisor_.reset();
        return false;
    }

    running_.store(true, std::memory_order_release);
    monitor_thread_ = std::thread(&DaemonSupervisorRuntime::monitor_loop, this);
    return true;
}

void DaemonSupervisorRuntime::stop(uint32_t deadline_ms) {
    std::thread thread_to_join;
    {
        std::lock_guard<std::mutex> life_lock(lifecycle_mutex_);
        if (!running_.exchange(false, std::memory_order_acq_rel)) {
            server_.close();
            conn_.close();
            return;
        }
        stop_requested_.store(true, std::memory_order_release);
        stop_cv_.notify_all();
        thread_to_join = std::move(monitor_thread_);
    }

    abort_all_pending_waiters("daemon supervisor stopping");

    if (supervisor_) {
        int exit_code = 0;
        std::string stop_err;
        (void)supervisor_->stop(
            std::chrono::milliseconds{deadline_ms},
            exit_code,
            stop_err,
            conn_.is_connected() ? &conn_ : nullptr);
    }

    conn_.close();
    worker_connected_.store(false, std::memory_order_release);

    if (thread_to_join.joinable() &&
        thread_to_join.get_id() != std::this_thread::get_id()) {
        thread_to_join.join();
    }

    server_.close();
}

void DaemonSupervisorRuntime::abort_all_pending_waiters(const std::string& reason) {
    std::unordered_map<std::string, std::shared_ptr<PendingLoadWaiter>> loads;
    std::unordered_map<std::string, std::shared_ptr<PendingSessionWaiter>> sessions;
    {
        std::lock_guard<std::mutex> lock(waiters_mutex_);
        loads.swap(pending_loads_);
        sessions.swap(pending_sessions_);
    }

    for (auto& [id, waiter] : loads) {
        (void)id;
        std::lock_guard<std::mutex> wlock(waiter->mutex);
        if (!waiter->done) {
            waiter->done = true;
            waiter->aborted = true;
            waiter->abort_reason = reason;
            waiter->cv.notify_all();
        }
    }
    for (auto& [id, waiter] : sessions) {
        (void)id;
        std::lock_guard<std::mutex> wlock(waiter->mutex);
        if (!waiter->done) {
            waiter->done = true;
            waiter->aborted = true;
            waiter->abort_reason = reason;
            waiter->cv.notify_all();
        }
    }
}

void DaemonSupervisorRuntime::dispatch_ipc_message(const IpcMessage& msg) {
    if (const auto* health = std::get_if<Health>(&msg.payload)) {
        if (supervisor_) {
            supervisor_->on_health(*health);
        }
        return;
    }

    if (const auto* load_res = std::get_if<LoadResult>(&msg.payload)) {
        std::shared_ptr<PendingLoadWaiter> waiter;
        {
            std::lock_guard<std::mutex> lock(waiters_mutex_);
            auto it = pending_loads_.find(load_res->command_id);
            if (it != pending_loads_.end()) {
                waiter = std::move(it->second);
                pending_loads_.erase(it);
            }
        }
        if (waiter) {
            std::lock_guard<std::mutex> wlock(waiter->mutex);
            waiter->result = *load_res;
            waiter->done = true;
            waiter->cv.notify_all();
        }
        return;
    }

    if (const auto* sess_res = std::get_if<SessionResult>(&msg.payload)) {
        std::shared_ptr<PendingSessionWaiter> waiter;
        if (!sess_res->command_id.empty()) {
            std::lock_guard<std::mutex> lock(waiters_mutex_);
            auto it = pending_sessions_.find(sess_res->command_id);
            if (it != pending_sessions_.end()) {
                waiter = std::move(it->second);
                pending_sessions_.erase(it);
            }
        }
        if (waiter) {
            std::lock_guard<std::mutex> wlock(waiter->mutex);
            waiter->result = *sess_res;
            waiter->done = true;
            waiter->cv.notify_all();
        }
        auto cbs = snapshot_callbacks();
        if (cbs.on_session_result) {
            cbs.on_session_result(*sess_res);
        }
        return;
    }

    if (const auto* tok = std::get_if<TokenEvent>(&msg.payload)) {
        auto cbs = snapshot_callbacks();
        if (cbs.on_token_event) {
            cbs.on_token_event(*tok);
        }
        return;
    }

    if (const auto* sf = std::get_if<StageFailure>(&msg.payload)) {
        auto cbs = snapshot_callbacks();
        if (cbs.on_stage_failure) {
            cbs.on_stage_failure(*sf);
        }
        return;
    }
}

void DaemonSupervisorRuntime::handle_worker_lost(
    const std::string& reason,
    int32_t exit_code,
    const std::string& detail) {
    worker_connected_.store(false, std::memory_order_release);
    conn_.close();
    abort_all_pending_waiters(detail);

    StageFailure failure{};
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        failure.pipeline_id = current_pipeline_id_;
        failure.pipeline_generation_id = current_generation_id_;
        failure.stage_index = current_stage_index_;
        failure.reason = reason;
        failure.exit_code = exit_code;
        failure.detail = detail;
        failure.affected_session_ids.assign(
            active_session_ids_.begin(),
            active_session_ids_.end());
        std::sort(failure.affected_session_ids.begin(), failure.affected_session_ids.end());
        active_session_ids_.clear();
    }

    auto cbs = snapshot_callbacks();
    if (cbs.on_stage_failure) {
        cbs.on_stage_failure(failure);
    }

    if (!supervisor_) {
        return;
    }

    const bool quarantined = supervisor_->crash_tracker().record_crash();
    if (!config_.auto_restart || quarantined || stop_requested_.load(std::memory_order_acquire)) {
        return;
    }

    const auto delay = config_.restart_delay_override_ms.has_value()
        ? std::chrono::milliseconds{*config_.restart_delay_override_ms}
        : std::chrono::duration_cast<std::chrono::milliseconds>(
              std::chrono::seconds{supervisor_->crash_tracker().next_backoff_seconds()});

    if (delay.count() > 0) {
        std::unique_lock<std::mutex> lock(lifecycle_mutex_);
        stop_cv_.wait_for(lock, delay, [this]() {
            return stop_requested_.load(std::memory_order_acquire);
        });
    }

    if (stop_requested_.load(std::memory_order_acquire)) {
        return;
    }

    std::string restart_err;
    uint32_t new_pid = 0u;
    if (launch_and_authenticate(restart_err, new_pid)) {
        const uint32_t attempt = supervisor_->crash_tracker().consecutive_crashes();
        auto restart_cbs = snapshot_callbacks();
        if (restart_cbs.on_worker_restarted) {
            restart_cbs.on_worker_restarted(attempt, new_pid);
        }
    }
}

void DaemonSupervisorRuntime::monitor_loop() {
    const int poll_ms = static_cast<int>(
        std::max<std::chrono::milliseconds::rep>(1, config_.monitor_poll_interval.count()));

    while (!stop_requested_.load(std::memory_order_acquire)) {
        if (!conn_.is_connected()) {
            std::unique_lock<std::mutex> lock(lifecycle_mutex_);
            stop_cv_.wait_for(lock, std::chrono::milliseconds{poll_ms}, [this]() {
                return stop_requested_.load(std::memory_order_acquire);
            });
            continue;
        }

        IpcMessage msg{};
        std::string recv_err;
        if (conn_.recv_message(msg, recv_err, poll_ms)) {
            dispatch_ipc_message(msg);
        } else if (!stop_requested_.load(std::memory_order_acquire) && !is_timeout_error(recv_err)) {
            int exit_code = -1;
            if (supervisor_ && !supervisor_->poll_exit(exit_code)) {
                if (!supervisor_->wait_for_exit(std::chrono::milliseconds{200}, exit_code)) {
                    supervisor_->terminate_force();
                    (void)supervisor_->poll_exit(exit_code);
                }
            }
            handle_worker_lost(
                "worker_crashed",
                static_cast<int32_t>(exit_code),
                "worker IPC disconnected: " + recv_err);
            continue;
        }

        if (stop_requested_.load(std::memory_order_acquire) || !supervisor_) {
            continue;
        }

        int exit_code = 0;
        if (supervisor_->poll_exit(exit_code)) {
            handle_worker_lost(
                "worker_exited",
                static_cast<int32_t>(exit_code),
                "worker subprocess exited unexpectedly with code " + std::to_string(exit_code));
            continue;
        }

        const HangStatus hang = supervisor_->check_hang();
        if (hang != HangStatus::OK) {
            const char* reason = (hang == HangStatus::SILENCE_TIMEOUT)
                ? "hang_silence_timeout"
                : "hang_progress_timeout";
            supervisor_->terminate_force();
            (void)supervisor_->poll_exit(exit_code);
            handle_worker_lost(
                reason,
                static_cast<int32_t>(exit_code),
                std::string("worker terminated due to ") + reason);
        }
    }
}

bool DaemonSupervisorRuntime::load_shard(
    const LoadShard& cmd,
    LoadResult& out,
    std::string& err_out) {
    err_out.clear();
    if (!running_.load(std::memory_order_acquire) || !conn_.is_connected()) {
        err_out = "worker is not connected";
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (!cmd.pipeline_id.empty()) {
            const bool is_same_pipeline =
                control_state_.has_active_pipeline() &&
                cmd.pipeline_id == control_state_.active_pipeline_id();
            if (!is_same_pipeline ||
                cmd.pipeline_generation_id > control_state_.active_generation()) {
                if (!control_state_.set_active_pipeline(
                        cmd.pipeline_id, cmd.pipeline_generation_id)) {
                    err_out = "rejected pipeline activation";
                    return false;
                }
            }
            if (!cmd.command_id.empty()) {
                bool dup = false;
                if (!control_state_.accept_command(
                        cmd.command_id,
                        cmd.pipeline_id,
                        cmd.pipeline_generation_id,
                        dup)) {
                    err_out = "rejected LoadShard for stale pipeline generation";
                    return false;
                }
                if (dup) {
                    out = LoadResult{};
                    out.command_id = cmd.command_id;
                    out.pipeline_id = cmd.pipeline_id;
                    out.pipeline_generation_id = cmd.pipeline_generation_id;
                    out.success = true;
                    return true;
                }
            } else if (is_same_pipeline &&
                       cmd.pipeline_generation_id < control_state_.active_generation()) {
                bool dup = false;
                (void)control_state_.accept_command(
                    "", cmd.pipeline_id, cmd.pipeline_generation_id, dup);
                err_out = "rejected LoadShard for stale pipeline generation";
                return false;
            }
            current_pipeline_id_ = cmd.pipeline_id;
            current_generation_id_ = cmd.pipeline_generation_id;
            current_stage_index_ = cmd.stage.stage_index;
        }
    }

    auto waiter = std::make_shared<PendingLoadWaiter>();
    {
        std::lock_guard<std::mutex> lock(waiters_mutex_);
        pending_loads_[cmd.command_id] = waiter;
    }

    if (!conn_.send_payload(cmd, err_out)) {
        std::lock_guard<std::mutex> lock(waiters_mutex_);
        pending_loads_.erase(cmd.command_id);
        return false;
    }

    std::unique_lock<std::mutex> wlock(waiter->mutex);
    const bool completed = waiter->cv.wait_for(
        wlock,
        std::chrono::milliseconds{config_.command_timeout_ms},
        [&waiter]() { return waiter->done; });

    if (!completed) {
        wlock.unlock();
        std::lock_guard<std::mutex> lock(waiters_mutex_);
        pending_loads_.erase(cmd.command_id);
        err_out = "timed out waiting for LoadResult";
        return false;
    }
    if (waiter->aborted) {
        err_out = waiter->abort_reason;
        return false;
    }
    out = waiter->result;
    if (!out.success && !out.error.message.empty()) {
        err_out = out.error.message;
    }
    return out.success;
}

bool DaemonSupervisorRuntime::reserve_session(
    const ReserveSession& cmd,
    SessionResult& out,
    std::string& err_out) {
    err_out.clear();
    if (!running_.load(std::memory_order_acquire) || !conn_.is_connected()) {
        err_out = "worker is not connected";
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (control_state_.has_active_pipeline() &&
            !cmd.allocation.pipeline_id.empty()) {
            bool dup = false;
            const std::string cmd_key = cmd.command_id.empty()
                ? ("reserve:" + cmd.allocation.session_id)
                : cmd.command_id;
            if (!control_state_.accept_command(
                    cmd_key,
                    cmd.allocation.pipeline_id,
                    cmd.allocation.pipeline_generation_id,
                    dup)) {
                err_out = "rejected ReserveSession for stale pipeline generation";
                return false;
            }
            if (dup && !cmd.command_id.empty()) {
                out = SessionResult{};
                out.command_id = cmd.command_id;
                out.session_id = cmd.allocation.session_id;
                out.pipeline_generation_id = cmd.allocation.pipeline_generation_id;
                out.success = true;
                return true;
            }
        }
        if (cmd.allocation.phase == IpcAllocatePhase::ABORT) {
            active_session_ids_.erase(cmd.allocation.session_id);
        } else if (!cmd.allocation.session_id.empty()) {
            active_session_ids_.insert(cmd.allocation.session_id);
        }
    }

    auto waiter = std::make_shared<PendingSessionWaiter>();
    {
        std::lock_guard<std::mutex> lock(waiters_mutex_);
        pending_sessions_[cmd.command_id] = waiter;
    }

    if (!conn_.send_payload(cmd, err_out)) {
        std::lock_guard<std::mutex> lock(waiters_mutex_);
        pending_sessions_.erase(cmd.command_id);
        return false;
    }

    std::unique_lock<std::mutex> wlock(waiter->mutex);
    const bool completed = waiter->cv.wait_for(
        wlock,
        std::chrono::milliseconds{config_.command_timeout_ms},
        [&waiter]() { return waiter->done; });

    if (!completed) {
        wlock.unlock();
        std::lock_guard<std::mutex> lock(waiters_mutex_);
        pending_sessions_.erase(cmd.command_id);
        err_out = "timed out waiting for SessionResult";
        return false;
    }
    if (waiter->aborted) {
        err_out = waiter->abort_reason;
        return false;
    }
    out = waiter->result;
    if (!out.success && !out.error.message.empty()) {
        err_out = out.error.message;
    }
    return out.success;
}

bool DaemonSupervisorRuntime::submit_turn(
    const SubmitTurn& cmd,
    std::string& err_out) {
    err_out.clear();
    if (!running_.load(std::memory_order_acquire) || !conn_.is_connected()) {
        err_out = "worker is not connected";
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (control_state_.has_active_pipeline() && !cmd.pipeline_id.empty()) {
            bool dup = false;
            const std::string cmd_key = cmd.turn_id.empty()
                ? ("turn:" + cmd.session_id)
                : ("turn:" + cmd.turn_id);
            if (!control_state_.accept_command(
                    cmd_key,
                    cmd.pipeline_id,
                    cmd.pipeline_generation_id,
                    dup)) {
                err_out = "rejected SubmitTurn for stale pipeline generation";
                return false;
            }
            if (dup && !cmd.turn_id.empty()) {
                return true;
            }
        }
        if (!cmd.session_id.empty()) {
            active_session_ids_.insert(cmd.session_id);
        }
    }

    return conn_.send_payload(cmd, err_out);
}

bool DaemonSupervisorRuntime::cancel_session(
    const CancelSession& cmd,
    std::string& err_out) {
    err_out.clear();
    if (!running_.load(std::memory_order_acquire) || !conn_.is_connected()) {
        err_out = "worker is not connected";
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (control_state_.has_active_pipeline() &&
            cmd.pipeline_generation_id != 0u &&
            cmd.pipeline_generation_id != control_state_.active_generation()) {
            bool dup = false;
            (void)control_state_.accept_command(
                "",
                control_state_.active_pipeline_id(),
                cmd.pipeline_generation_id,
                dup);
            err_out = "rejected CancelSession for stale pipeline generation";
            return false;
        }
    }

    return conn_.send_payload(cmd, err_out);
}

bool DaemonSupervisorRuntime::evict_session(
    const EvictSession& cmd,
    std::string& err_out) {
    err_out.clear();
    if (!running_.load(std::memory_order_acquire) || !conn_.is_connected()) {
        err_out = "worker is not connected";
        return false;
    }

    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (control_state_.has_active_pipeline() &&
            cmd.pipeline_generation_id != 0u &&
            cmd.pipeline_generation_id != control_state_.active_generation()) {
            bool dup = false;
            (void)control_state_.accept_command(
                "",
                control_state_.active_pipeline_id(),
                cmd.pipeline_generation_id,
                dup);
            err_out = "rejected EvictSession for stale pipeline generation";
            return false;
        }
        active_session_ids_.erase(cmd.session_id);
    }

    return conn_.send_payload(cmd, err_out);
}

bool DaemonSupervisorRuntime::send_token_ack(
    const TokenAck& ack,
    std::string& err_out) {
    err_out.clear();
    if (!running_.load(std::memory_order_acquire) || !conn_.is_connected()) {
        err_out = "worker is not connected";
        return false;
    }
    return conn_.send_payload(ack, err_out);
}

bool DaemonSupervisorRuntime::is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
}

bool DaemonSupervisorRuntime::is_worker_connected() const noexcept {
    return worker_connected_.load(std::memory_order_acquire);
}

uint32_t DaemonSupervisorRuntime::worker_pid() const noexcept {
    return supervisor_ ? supervisor_->child_pid() : 0u;
}

bool DaemonSupervisorRuntime::is_quarantined() const noexcept {
    return supervisor_ ? supervisor_->crash_tracker().is_quarantined() : false;
}

uint64_t DaemonSupervisorRuntime::stale_generation_drops() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return control_state_.stale_generation_drops();
}

uint64_t DaemonSupervisorRuntime::active_generation() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return control_state_.active_generation();
}

std::string DaemonSupervisorRuntime::active_pipeline_id() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return control_state_.active_pipeline_id();
}

ProcessSupervisor& DaemonSupervisorRuntime::process_supervisor() noexcept {
    return *supervisor_;
}

const ProcessSupervisor& DaemonSupervisorRuntime::process_supervisor() const noexcept {
    return *supervisor_;
}

CrashTracker& DaemonSupervisorRuntime::crash_tracker() noexcept {
    return supervisor_->crash_tracker();
}

const CrashTracker& DaemonSupervisorRuntime::crash_tracker() const noexcept {
    return supervisor_->crash_tracker();
}

} // namespace gpumesh::daemon
