#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "gpumesh/local_ipc.hpp"

namespace gpumesh::daemon {

struct SupervisorConfig {
    std::chrono::milliseconds health_silence_timeout{5000};
    std::chrono::milliseconds progress_hang_timeout{60000};
    std::size_t quarantine_crash_threshold = 5;
    std::chrono::seconds quarantine_window{300};
    std::chrono::milliseconds default_shutdown_deadline{5000};
};

enum class HangStatus : uint8_t {
    OK = 0,
    SILENCE_TIMEOUT = 1,
    PROGRESS_HANG_TIMEOUT = 2,
};

struct WorkerLaunchSpec {
    std::string executable_path{};
    std::vector<std::string> args{};
    std::string working_directory{};
    std::optional<LaunchToken> launch_token{};
};

/// Exponential restart backoff: 1, 2, 4, 8, 16, 30 seconds (0 when crash_count == 0).
[[nodiscard]] uint32_t restart_backoff_seconds(uint32_t crash_count) noexcept;

/// Tracks worker crashes within a sliding window and enforces crash-loop quarantine.
class CrashTracker {
public:
    explicit CrashTracker(
        std::size_t max_crashes = 5,
        std::chrono::seconds window = std::chrono::seconds{300}) noexcept;

    /// Records a crash at `now`, prunes entries outside the window, and returns quarantine state.
    bool record_crash(
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());

    [[nodiscard]] bool is_quarantined() const noexcept;
    [[nodiscard]] std::size_t crashes_in_window(
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) const noexcept;
    [[nodiscard]] uint32_t total_crashes() const noexcept;
    [[nodiscard]] uint32_t consecutive_crashes() const noexcept;
    [[nodiscard]] uint32_t next_backoff_seconds() const noexcept;

    void reset_quarantine() noexcept;
    void reset_consecutive() noexcept;

private:
    void prune_expired(std::chrono::steady_clock::time_point now) const noexcept;

    std::size_t max_crashes_;
    std::chrono::seconds window_;
    mutable std::deque<std::chrono::steady_clock::time_point> recent_crashes_{};
    uint32_t total_crashes_ = 0;
    uint32_t consecutive_crashes_ = 0;
    bool quarantined_ = false;
};

/// Supervises a single compute worker subprocess with stdin token handoff,
/// orphan prevention (Windows Job Object / Linux PR_SET_PDEATHSIG), and hang detection.
class ProcessSupervisor {
public:
    explicit ProcessSupervisor(SupervisorConfig config = {});
    ~ProcessSupervisor();

    ProcessSupervisor(const ProcessSupervisor&) = delete;
    ProcessSupervisor& operator=(const ProcessSupervisor&) = delete;
    ProcessSupervisor(ProcessSupervisor&&) = delete;
    ProcessSupervisor& operator=(ProcessSupervisor&&) = delete;

    [[nodiscard]] bool start(const WorkerLaunchSpec& spec, std::string& err_out);

    [[nodiscard]] bool is_running() const noexcept;
    [[nodiscard]] uint32_t child_pid() const noexcept;
    [[nodiscard]] const LaunchToken& launch_token() const noexcept;

    [[nodiscard]] bool poll_exit(int& out_exit_code);
    [[nodiscard]] bool wait_for_exit(
        std::chrono::milliseconds timeout,
        int& out_exit_code);

    [[nodiscard]] bool stop(
        std::chrono::milliseconds deadline,
        int& out_exit_code,
        std::string& err_out,
        LocalIpcConnection* ipc_conn = nullptr);

    void terminate_force() noexcept;

    void on_health(
        const Health& health,
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now());

    [[nodiscard]] HangStatus check_hang(
        std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now()) const noexcept;

    [[nodiscard]] Health last_health() const noexcept;
    [[nodiscard]] CrashTracker& crash_tracker() noexcept;
    [[nodiscard]] const CrashTracker& crash_tracker() const noexcept;
    [[nodiscard]] const SupervisorConfig& config() const noexcept;

private:
    void cleanup_os_handles_locked() noexcept;

    SupervisorConfig config_{};
    CrashTracker crash_tracker_;
    LaunchToken launch_token_{};

    mutable std::mutex mutex_{};
    bool running_ = false;
    uint32_t child_pid_ = 0;
    int last_exit_code_ = 0;

    std::chrono::steady_clock::time_point started_at_{};
    std::chrono::steady_clock::time_point last_health_at_{};
    std::chrono::steady_clock::time_point last_progress_at_{};
    uint64_t last_progress_counter_ = 0;
    bool has_progress_baseline_ = false;
    Health last_health_{};

#ifdef _WIN32
    void* process_handle_ = nullptr;
    void* job_handle_ = nullptr;
#else
    int child_pid_raw_ = -1;
#endif
};

} // namespace gpumesh::daemon
