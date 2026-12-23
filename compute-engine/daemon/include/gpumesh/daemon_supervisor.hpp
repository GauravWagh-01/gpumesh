#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpumesh/daemon_control.hpp"
#include "gpumesh/local_ipc.hpp"
#include "gpumesh/process_supervisor.hpp"

namespace gpumesh::daemon {

struct DaemonSupervisorConfig {
    std::string socket_path{};
    std::string worker_executable{};
    std::vector<std::string> worker_args{};
    std::string working_directory{};
    SupervisorConfig supervisor_config{};
    int hello_timeout_ms = 5000;
    int command_timeout_ms = 5000;
    bool auto_restart = true;
    std::optional<uint32_t> restart_delay_override_ms{};
    std::chrono::milliseconds monitor_poll_interval{25};
};

struct DaemonSupervisorCallbacks {
    std::function<void(const TokenEvent&)> on_token_event{};
    std::function<void(const SessionResult&)> on_session_result{};
    std::function<void(const StageFailure&)> on_stage_failure{};
    std::function<void(uint32_t attempt, uint32_t new_pid)> on_worker_restarted{};
};

/// Coordinates a supervised compute worker subprocess, authenticated local AF_UNIX IPC,
/// generation-fenced control state, immediate StageFailure emission, and crash-loop-guarded restarts.
class DaemonSupervisorRuntime {
public:
    DaemonSupervisorRuntime() = default;
    explicit DaemonSupervisorRuntime(DaemonSupervisorCallbacks callbacks);
    ~DaemonSupervisorRuntime();

    DaemonSupervisorRuntime(const DaemonSupervisorRuntime&) = delete;
    DaemonSupervisorRuntime& operator=(const DaemonSupervisorRuntime&) = delete;
    DaemonSupervisorRuntime(DaemonSupervisorRuntime&&) = delete;
    DaemonSupervisorRuntime& operator=(DaemonSupervisorRuntime&&) = delete;

    void set_callbacks(DaemonSupervisorCallbacks callbacks);

    /// Binds LocalIpcServer on `cfg.socket_path`, spawns `cfg.worker_executable` with
    /// `--daemon-ipc <socket_path>` + `cfg.worker_args`, authenticates `Hello`, and starts
    /// the monitor/IPC pump loop.
    [[nodiscard]] bool start(
        const DaemonSupervisorConfig& cfg,
        std::string& err_out,
        int* out_sys_err = nullptr);

    /// Stops the worker cleanly (sending Shutdown with `deadline_ms`), joins the monitor
    /// thread, and closes the local IPC server.
    void stop(uint32_t deadline_ms = 5000);

    [[nodiscard]] bool load_shard(
        const LoadShard& cmd,
        LoadResult& out,
        std::string& err_out);

    [[nodiscard]] bool reserve_session(
        const ReserveSession& cmd,
        SessionResult& out,
        std::string& err_out);

    [[nodiscard]] bool submit_turn(
        const SubmitTurn& cmd,
        std::string& err_out);

    [[nodiscard]] bool cancel_session(
        const CancelSession& cmd,
        std::string& err_out);

    [[nodiscard]] bool evict_session(
        const EvictSession& cmd,
        std::string& err_out);

    [[nodiscard]] bool send_token_ack(
        const TokenAck& ack,
        std::string& err_out);

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] bool is_worker_connected() const noexcept;
    [[nodiscard]] uint32_t worker_pid() const noexcept;
    [[nodiscard]] bool is_quarantined() const noexcept;

    [[nodiscard]] uint64_t stale_generation_drops() const noexcept;
    [[nodiscard]] uint64_t active_generation() const noexcept;
    [[nodiscard]] std::string active_pipeline_id() const noexcept;

    [[nodiscard]] ProcessSupervisor& process_supervisor() noexcept;
    [[nodiscard]] const ProcessSupervisor& process_supervisor() const noexcept;
    [[nodiscard]] CrashTracker& crash_tracker() noexcept;
    [[nodiscard]] const CrashTracker& crash_tracker() const noexcept;

private:
    struct PendingLoadWaiter {
        std::mutex mutex{};
        std::condition_variable cv{};
        bool done = false;
        bool aborted = false;
        std::string abort_reason{};
        LoadResult result{};
    };

    struct PendingSessionWaiter {
        std::mutex mutex{};
        std::condition_variable cv{};
        bool done = false;
        bool aborted = false;
        std::string abort_reason{};
        SessionResult result{};
    };

    [[nodiscard]] bool launch_and_authenticate(
        std::string& err_out,
        uint32_t& out_pid);
    void monitor_loop();
    void dispatch_ipc_message(const IpcMessage& msg);
    void handle_worker_lost(
        const std::string& reason,
        int32_t exit_code,
        const std::string& detail);
    void abort_all_pending_waiters(const std::string& reason);
    [[nodiscard]] DaemonSupervisorCallbacks snapshot_callbacks() const;

    DaemonSupervisorConfig config_{};
    std::unique_ptr<ProcessSupervisor> supervisor_{};
    LocalIpcServer server_{};
    LocalIpcConnection conn_{};

    mutable std::mutex callback_mutex_{};
    DaemonSupervisorCallbacks callbacks_{};

    mutable std::mutex state_mutex_{};
    GenerationFencedControlState control_state_{};
    std::string current_pipeline_id_{};
    uint64_t current_generation_id_ = 0;
    uint32_t current_stage_index_ = 0;
    std::unordered_set<std::string> active_session_ids_{};

    std::mutex waiters_mutex_{};
    std::unordered_map<std::string, std::shared_ptr<PendingLoadWaiter>> pending_loads_{};
    std::unordered_map<std::string, std::shared_ptr<PendingSessionWaiter>> pending_sessions_{};

    std::mutex lifecycle_mutex_{};
    std::condition_variable stop_cv_{};
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> worker_connected_{false};
    std::thread monitor_thread_{};
};

} // namespace gpumesh::daemon
