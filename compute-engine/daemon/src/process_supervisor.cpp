#include "gpumesh/process_supervisor.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace gpumesh::daemon {

namespace {

#ifdef _WIN32
std::string quote_windows_arg(const std::string& arg) {
    if (!arg.empty() && arg.find_first_of(" \t\n\v\"") == std::string::npos) {
        return arg;
    }
    std::string out;
    out.push_back('"');
    for (auto it = arg.begin();; ++it) {
        std::size_t backslashes = 0;
        while (it != arg.end() && *it == '\\') {
            ++it;
            ++backslashes;
        }
        if (it == arg.end()) {
            out.append(backslashes * 2u, '\\');
            break;
        }
        if (*it == '"') {
            out.append(backslashes * 2u + 1u, '\\');
            out.push_back('"');
        } else {
            out.append(backslashes, '\\');
            out.push_back(*it);
        }
    }
    out.push_back('"');
    return out;
}

std::string build_windows_command_line(
    const std::string& executable,
    const std::vector<std::string>& args) {
    std::string cmd = quote_windows_arg(executable);
    for (const auto& arg : args) {
        cmd.push_back(' ');
        cmd += quote_windows_arg(arg);
    }
    return cmd;
}
#endif

} // namespace

uint32_t restart_backoff_seconds(uint32_t crash_count) noexcept {
    if (crash_count == 0u) {
        return 0u;
    }
    if (crash_count >= 6u) {
        return 30u;
    }
    const uint32_t backoff = 1u << (crash_count - 1u);
    return std::min<uint32_t>(backoff, 30u);
}

CrashTracker::CrashTracker(
    std::size_t max_crashes,
    std::chrono::seconds window) noexcept
    : max_crashes_(max_crashes), window_(window) {}

void CrashTracker::prune_expired(std::chrono::steady_clock::time_point now) const noexcept {
    while (!recent_crashes_.empty()) {
        const auto age = now - recent_crashes_.front();
        if (age > window_) {
            recent_crashes_.pop_front();
        } else {
            break;
        }
    }
}

bool CrashTracker::record_crash(std::chrono::steady_clock::time_point now) {
    prune_expired(now);
    recent_crashes_.push_back(now);
    ++total_crashes_;
    ++consecutive_crashes_;
    if (max_crashes_ > 0u && recent_crashes_.size() >= max_crashes_) {
        quarantined_ = true;
    }
    return quarantined_;
}

bool CrashTracker::is_quarantined() const noexcept {
    return quarantined_;
}

std::size_t CrashTracker::crashes_in_window(
    std::chrono::steady_clock::time_point now) const noexcept {
    prune_expired(now);
    return recent_crashes_.size();
}

uint32_t CrashTracker::total_crashes() const noexcept {
    return total_crashes_;
}

uint32_t CrashTracker::consecutive_crashes() const noexcept {
    return consecutive_crashes_;
}

uint32_t CrashTracker::next_backoff_seconds() const noexcept {
    return restart_backoff_seconds(consecutive_crashes_);
}

void CrashTracker::reset_quarantine() noexcept {
    quarantined_ = false;
    consecutive_crashes_ = 0u;
    recent_crashes_.clear();
}

void CrashTracker::reset_consecutive() noexcept {
    consecutive_crashes_ = 0u;
}

ProcessSupervisor::ProcessSupervisor(SupervisorConfig config)
    : config_(config),
      crash_tracker_(config.quarantine_crash_threshold, config.quarantine_window) {}

ProcessSupervisor::~ProcessSupervisor() {
    terminate_force();
    std::lock_guard<std::mutex> lock(mutex_);
    cleanup_os_handles_locked();
}

void ProcessSupervisor::cleanup_os_handles_locked() noexcept {
#ifdef _WIN32
    if (process_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(process_handle_));
        process_handle_ = nullptr;
    }
    if (job_handle_ != nullptr) {
        ::CloseHandle(static_cast<HANDLE>(job_handle_));
        job_handle_ = nullptr;
    }
#else
    child_pid_raw_ = -1;
#endif
    child_pid_ = 0u;
}

bool ProcessSupervisor::start(const WorkerLaunchSpec& spec, std::string& err_out) {
    err_out.clear();
    std::lock_guard<std::mutex> lock(mutex_);

    if (running_) {
        err_out = "worker process is already running";
        return false;
    }
    if (crash_tracker_.is_quarantined()) {
        err_out = "worker is quarantined due to crash loop";
        return false;
    }
    if (spec.executable_path.empty()) {
        err_out = "executable_path must not be empty";
        return false;
    }

    cleanup_os_handles_locked();

    try {
        launch_token_ = spec.launch_token.has_value()
            ? *spec.launch_token
            : generate_launch_token();
    } catch (const std::exception& ex) {
        err_out = ex.what();
        return false;
    }

#ifdef _WIN32
    HANDLE job = ::CreateJobObjectA(nullptr, nullptr);
    if (job == nullptr) {
        err_out = "CreateJobObjectA failed with Win32 error " + std::to_string(::GetLastError());
        return false;
    }

    JOBOBJECT_EXTENDED_LIMIT_INFORMATION job_limits{};
    job_limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!::SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            &job_limits,
            static_cast<DWORD>(sizeof(job_limits)))) {
        err_out = "SetInformationJobObject failed with Win32 error " + std::to_string(::GetLastError());
        ::CloseHandle(job);
        return false;
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    sa.lpSecurityDescriptor = nullptr;

    HANDLE stdin_read = nullptr;
    HANDLE stdin_write = nullptr;
    if (!::CreatePipe(&stdin_read, &stdin_write, &sa, 0)) {
        err_out = "CreatePipe failed with Win32 error " + std::to_string(::GetLastError());
        ::CloseHandle(job);
        return false;
    }

    // Ensure child does not inherit the parent's write end of the stdin pipe.
    if (!::SetHandleInformation(stdin_write, HANDLE_FLAG_INHERIT, 0)) {
        err_out = "SetHandleInformation failed with Win32 error " + std::to_string(::GetLastError());
        ::CloseHandle(stdin_read);
        ::CloseHandle(stdin_write);
        ::CloseHandle(job);
        return false;
    }

    STARTUPINFOA si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdInput = stdin_read;
    si.hStdOutput = ::GetStdHandle(STD_OUTPUT_HANDLE);
    si.hStdError = ::GetStdHandle(STD_ERROR_HANDLE);

    PROCESS_INFORMATION pi{};
    std::string cmd_line = build_windows_command_line(spec.executable_path, spec.args);
    std::vector<char> mutable_cmd(cmd_line.begin(), cmd_line.end());
    mutable_cmd.push_back('\0');

    const char* work_dir = spec.working_directory.empty() ? nullptr : spec.working_directory.c_str();
    const BOOL created = ::CreateProcessA(
        spec.executable_path.c_str(),
        mutable_cmd.data(),
        nullptr,
        nullptr,
        TRUE,
        CREATE_SUSPENDED,
        nullptr,
        work_dir,
        &si,
        &pi);

    // Parent no longer needs the read end once CreateProcessA finishes.
    ::CloseHandle(stdin_read);

    if (!created) {
        err_out = "CreateProcessA failed with Win32 error " + std::to_string(::GetLastError());
        ::CloseHandle(stdin_write);
        ::CloseHandle(job);
        return false;
    }

    if (!::AssignProcessToJobObject(job, pi.hProcess)) {
        err_out = "AssignProcessToJobObject failed with Win32 error " + std::to_string(::GetLastError());
        ::TerminateProcess(pi.hProcess, 1);
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
        ::CloseHandle(stdin_write);
        ::CloseHandle(job);
        return false;
    }

    // Write the 256-bit launch token to the child's stdin pipe and close immediately.
    std::size_t written_total = 0;
    while (written_total < launch_token_.size()) {
        DWORD written = 0;
        const DWORD rem = static_cast<DWORD>(launch_token_.size() - written_total);
        if (!::WriteFile(stdin_write, launch_token_.data() + written_total, rem, &written, nullptr) ||
            written == 0) {
            err_out = "WriteFile to child stdin pipe failed with Win32 error " +
                      std::to_string(::GetLastError());
            ::TerminateProcess(pi.hProcess, 1);
            ::CloseHandle(pi.hThread);
            ::CloseHandle(pi.hProcess);
            ::CloseHandle(stdin_write);
            ::CloseHandle(job);
            return false;
        }
        written_total += static_cast<std::size_t>(written);
    }
    ::CloseHandle(stdin_write);

    if (::ResumeThread(pi.hThread) == static_cast<DWORD>(-1)) {
        err_out = "ResumeThread failed with Win32 error " + std::to_string(::GetLastError());
        ::TerminateProcess(pi.hProcess, 1);
        ::CloseHandle(pi.hThread);
        ::CloseHandle(pi.hProcess);
        ::CloseHandle(job);
        return false;
    }
    ::CloseHandle(pi.hThread);

    process_handle_ = pi.hProcess;
    job_handle_ = job;
    child_pid_ = static_cast<uint32_t>(pi.dwProcessId);
#else
    int pipefd[2] = {-1, -1};
    if (::pipe(pipefd) != 0) {
        err_out = std::string("pipe() failed: ") + std::strerror(errno);
        return false;
    }
    ::fcntl(pipefd[1], F_SETFD, FD_CLOEXEC);

    const pid_t pid = ::fork();
    if (pid < 0) {
        err_out = std::string("fork() failed: ") + std::strerror(errno);
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }

    if (pid == 0) {
        ::prctl(PR_SET_PDEATHSIG, SIGKILL);
        if (::dup2(pipefd[0], STDIN_FILENO) < 0) {
            ::_exit(127);
        }
        ::close(pipefd[0]);
        ::close(pipefd[1]);

        if (!spec.working_directory.empty()) {
            if (::chdir(spec.working_directory.c_str()) != 0) {
                ::_exit(127);
            }
        }

        std::vector<std::string> argv_storage;
        argv_storage.reserve(1u + spec.args.size());
        argv_storage.push_back(spec.executable_path);
        for (const auto& a : spec.args) {
            argv_storage.push_back(a);
        }
        std::vector<char*> argv_ptrs;
        argv_ptrs.reserve(argv_storage.size() + 1u);
        for (auto& s : argv_storage) {
            argv_ptrs.push_back(s.data());
        }
        argv_ptrs.push_back(nullptr);

        ::execvp(spec.executable_path.c_str(), argv_ptrs.data());
        ::_exit(127);
    }

    ::close(pipefd[0]);
    std::size_t written_total = 0;
    while (written_total < launch_token_.size()) {
        const ssize_t rc = ::write(
            pipefd[1],
            launch_token_.data() + written_total,
            launch_token_.size() - written_total);
        if (rc < 0) {
            if (errno == EINTR) {
                continue;
            }
            err_out = std::string("write to child stdin pipe failed: ") + std::strerror(errno);
            ::close(pipefd[1]);
            ::kill(pid, SIGKILL);
            int st = 0;
            ::waitpid(pid, &st, 0);
            return false;
        }
        written_total += static_cast<std::size_t>(rc);
    }
    ::close(pipefd[1]);

    child_pid_raw_ = static_cast<int>(pid);
    child_pid_ = static_cast<uint32_t>(pid);
#endif

    const auto now = std::chrono::steady_clock::now();
    running_ = true;
    last_exit_code_ = 0;
    started_at_ = now;
    last_health_at_ = now;
    last_progress_at_ = now;
    last_progress_counter_ = 0;
    has_progress_baseline_ = false;
    last_health_ = Health{};
    return true;
}

bool ProcessSupervisor::is_running() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return running_;
}

uint32_t ProcessSupervisor::child_pid() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return child_pid_;
}

const LaunchToken& ProcessSupervisor::launch_token() const noexcept {
    return launch_token_;
}

bool ProcessSupervisor::poll_exit(int& out_exit_code) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) {
        out_exit_code = last_exit_code_;
        return true;
    }

#ifdef _WIN32
    if (process_handle_ == nullptr) {
        running_ = false;
        out_exit_code = last_exit_code_;
        return true;
    }
    const DWORD wait_rc = ::WaitForSingleObject(static_cast<HANDLE>(process_handle_), 0);
    if (wait_rc == WAIT_OBJECT_0) {
        DWORD code = 0;
        ::GetExitCodeProcess(static_cast<HANDLE>(process_handle_), &code);
        last_exit_code_ = static_cast<int>(code);
        running_ = false;
        out_exit_code = last_exit_code_;
        return true;
    }
    return false;
#else
    if (child_pid_raw_ <= 0) {
        running_ = false;
        out_exit_code = last_exit_code_;
        return true;
    }
    int status = 0;
    const pid_t rc = ::waitpid(static_cast<pid_t>(child_pid_raw_), &status, WNOHANG);
    if (rc == static_cast<pid_t>(child_pid_raw_)) {
        if (WIFEXITED(status)) {
            last_exit_code_ = WEXITSTATUS(status);
        } else if (WIFSIGNALED(status)) {
            last_exit_code_ = 128 + WTERMSIG(status);
        } else {
            last_exit_code_ = -1;
        }
        running_ = false;
        out_exit_code = last_exit_code_;
        return true;
    }
    return false;
#endif
}

bool ProcessSupervisor::wait_for_exit(
    std::chrono::milliseconds timeout,
    int& out_exit_code) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    for (;;) {
        if (poll_exit(out_exit_code)) {
            return true;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) {
            return false;
        }
        const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        std::this_thread::sleep_for(std::min(remaining, std::chrono::milliseconds{10}));
    }
}

bool ProcessSupervisor::stop(
    std::chrono::milliseconds deadline,
    int& out_exit_code,
    std::string& err_out,
    LocalIpcConnection* ipc_conn) {
    err_out.clear();
    if (!is_running()) {
        return poll_exit(out_exit_code);
    }

    if (ipc_conn != nullptr && ipc_conn->is_connected()) {
        Shutdown shutdown{};
        shutdown.deadline_ms = static_cast<uint32_t>(
            std::max<std::chrono::milliseconds::rep>(0, deadline.count()));
        std::string send_err;
        (void)ipc_conn->send_payload(shutdown, send_err);
    }

    if (wait_for_exit(deadline, out_exit_code)) {
        return true;
    }

    terminate_force();
    if (wait_for_exit(std::chrono::milliseconds{2000}, out_exit_code)) {
        return true;
    }

    err_out = "failed to reap child process after forced termination";
    return false;
}

void ProcessSupervisor::terminate_force() noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!running_) {
        return;
    }
#ifdef _WIN32
    if (process_handle_ != nullptr) {
        ::TerminateProcess(static_cast<HANDLE>(process_handle_), 1);
        ::WaitForSingleObject(static_cast<HANDLE>(process_handle_), 2000);
        DWORD code = 1;
        ::GetExitCodeProcess(static_cast<HANDLE>(process_handle_), &code);
        last_exit_code_ = static_cast<int>(code);
    }
#else
    if (child_pid_raw_ > 0) {
        ::kill(static_cast<pid_t>(child_pid_raw_), SIGKILL);
        int status = 0;
        ::waitpid(static_cast<pid_t>(child_pid_raw_), &status, 0);
        last_exit_code_ = 128 + SIGKILL;
    }
#endif
    running_ = false;
}

void ProcessSupervisor::on_health(
    const Health& health,
    std::chrono::steady_clock::time_point now) {
    std::lock_guard<std::mutex> lock(mutex_);
    last_health_ = health;
    last_health_at_ = now;
    if (!has_progress_baseline_ ||
        health.queue_depth == 0u ||
        health.progress_counter != last_progress_counter_) {
        last_progress_counter_ = health.progress_counter;
        last_progress_at_ = now;
        has_progress_baseline_ = true;
    }
}

HangStatus ProcessSupervisor::check_hang(
    std::chrono::steady_clock::time_point now) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    if (now > last_health_at_ &&
        (now - last_health_at_) > config_.health_silence_timeout) {
        return HangStatus::SILENCE_TIMEOUT;
    }
    if (last_health_.queue_depth > 0u &&
        now > last_progress_at_ &&
        (now - last_progress_at_) > config_.progress_hang_timeout) {
        return HangStatus::PROGRESS_HANG_TIMEOUT;
    }
    return HangStatus::OK;
}

Health ProcessSupervisor::last_health() const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_health_;
}

CrashTracker& ProcessSupervisor::crash_tracker() noexcept {
    return crash_tracker_;
}

const CrashTracker& ProcessSupervisor::crash_tracker() const noexcept {
    return crash_tracker_;
}

const SupervisorConfig& ProcessSupervisor::config() const noexcept {
    return config_;
}

} // namespace gpumesh::daemon
