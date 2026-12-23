#include <chrono>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "gpumesh/daemon_supervisor_loop.hpp"
#include "gpumesh/local_ipc.hpp"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef NOGDI
#define NOGDI
#endif
#include <windows.h>
#else
#include <csignal>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace {

using namespace gpumesh::daemon;

int run_child_mode() {
    LaunchToken token{};
    std::string err;
    if (!read_launch_token_from_stdin(token, err)) {
        std::cerr << "[child] failed to read launch token: " << err << '\n';
        return 2;
    }

    std::cout << "READY\n" << std::flush;

    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds{50});
    }
}

std::string resolve_self_executable(const char* argv0) {
#ifdef _WIN32
    char buf[MAX_PATH]{};
    const DWORD len = ::GetModuleFileNameA(nullptr, buf, static_cast<DWORD>(sizeof(buf)));
    if (len > 0 && len < sizeof(buf)) {
        return std::string(buf, len);
    }
#endif
    return argv0 != nullptr ? std::string(argv0) : std::string{};
}

bool force_kill_pid(uint32_t pid, std::string& err_out) {
#ifdef _WIN32
    HANDLE proc = ::OpenProcess(PROCESS_TERMINATE | SYNCHRONIZE, FALSE, static_cast<DWORD>(pid));
    if (proc == nullptr) {
        err_out = "OpenProcess failed with Win32 error " + std::to_string(::GetLastError());
        return false;
    }
    const BOOL terminated = ::TerminateProcess(proc, 1u);
    if (!terminated) {
        err_out = "TerminateProcess failed with Win32 error " + std::to_string(::GetLastError());
        ::CloseHandle(proc);
        return false;
    }
    ::CloseHandle(proc);
    return true;
#else
    if (::kill(static_cast<pid_t>(pid), SIGKILL) != 0) {
        err_out = "kill(SIGKILL) failed";
        return false;
    }
    return true;
#endif
}

} // namespace

int main(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--child-mode") {
            return run_child_mode();
        }
    }

    const std::string self_exe = resolve_self_executable(argc > 0 ? argv[0] : nullptr);
    if (self_exe.empty()) {
        std::cerr << "[FAIL] could not resolve test executable path\n";
        return 1;
    }

    RecoveryConfig config{};
    config.poll_interval = std::chrono::milliseconds{25};
    config.restart_delay_override = std::chrono::milliseconds{0};
    config.use_backoff = false;

    DaemonSupervisorLoop loop(config);

    WorkerLaunchSpec spec{};
    spec.executable_path = self_exe;
    spec.args = {"--child-mode"};

    std::string err;
    if (!loop.start(spec, 1u, err)) {
        std::cerr << "[FAIL] DaemonSupervisorLoop::start failed: " << err << '\n';
        return 1;
    }

    if (!loop.is_running()) {
        std::cerr << "[FAIL] expected child process to be running after start()\n";
        (void)loop.stop(err);
        return 1;
    }

    const uint32_t pid1 = loop.current_pid();
    if (pid1 == 0u) {
        std::cerr << "[FAIL] expected pid1 > 0\n";
        (void)loop.stop(err);
        return 1;
    }

    if (loop.current_generation_id() != 1u) {
        std::cerr << "[FAIL] expected initial generation_id == 1, got "
                  << loop.current_generation_id() << '\n';
        (void)loop.stop(err);
        return 1;
    }

    const LaunchToken token1 = loop.current_launch_token();

    // Give the child a brief moment to initialize before killing it.
    std::this_thread::sleep_for(std::chrono::milliseconds{50});

    if (!force_kill_pid(pid1, err)) {
        std::cerr << "[FAIL] force_kill_pid(" << pid1 << ") failed: " << err << '\n';
        (void)loop.stop(err);
        return 1;
    }

    std::vector<WorkerRecoveryEvent> events;
    constexpr int kMaxTickAttempts = 200;
    for (int attempt = 0; attempt < kMaxTickAttempts; ++attempt) {
        if (!loop.tick(events, err)) {
            std::cerr << "[FAIL] DaemonSupervisorLoop::tick failed: " << err << '\n';
            (void)loop.stop(err);
            return 1;
        }
        if (!events.empty()) {
            break;
        }
        std::this_thread::sleep_for(config.poll_interval);
    }

    if (events.size() != 1u) {
        std::cerr << "[FAIL] expected 1 WorkerRecoveryEvent, got " << events.size() << '\n';
        (void)loop.stop(err);
        return 1;
    }

    const WorkerRecoveryEvent& ev = events.front();
    if (ev.previous_pid != pid1) {
        std::cerr << "[FAIL] expected previous_pid == " << pid1
                  << ", got " << ev.previous_pid << '\n';
        (void)loop.stop(err);
        return 1;
    }
    if (!ev.restarted || ev.quarantined) {
        std::cerr << "[FAIL] expected restarted=true, quarantined=false\n";
        (void)loop.stop(err);
        return 1;
    }
    if (ev.new_pid == 0u || ev.new_pid == pid1) {
        std::cerr << "[FAIL] expected new_pid != 0 and new_pid != pid1, got "
                  << ev.new_pid << '\n';
        (void)loop.stop(err);
        return 1;
    }
    if (ev.generation_id != 2u) {
        std::cerr << "[FAIL] expected generation_id == 2, got " << ev.generation_id << '\n';
        (void)loop.stop(err);
        return 1;
    }
    if (ev.crash_count != 1u) {
        std::cerr << "[FAIL] expected crash_count == 1, got " << ev.crash_count << '\n';
        (void)loop.stop(err);
        return 1;
    }

    if (!loop.is_running() || loop.current_pid() != ev.new_pid ||
        loop.current_generation_id() != 2u || loop.crash_count() != 1u ||
        loop.is_quarantined()) {
        std::cerr << "[FAIL] supervisor loop accessors did not match recovery event\n";
        (void)loop.stop(err);
        return 1;
    }

    const LaunchToken token2 = loop.current_launch_token();
    if (constant_time_token_equal(token1, token2)) {
        std::cerr << "[FAIL] expected new child to receive a fresh LaunchToken\n";
        (void)loop.stop(err);
        return 1;
    }

    if (!loop.stop(err)) {
        std::cerr << "[FAIL] DaemonSupervisorLoop::stop failed: " << err << '\n';
        return 1;
    }

    if (loop.is_running()) {
        std::cerr << "[FAIL] expected child process to be stopped after stop()\n";
        return 1;
    }

    std::cout << "[PASS] test_worker_kill_recovery (pid " << pid1
              << " -> " << ev.new_pid << ", gen 1 -> " << ev.generation_id << ")\n";
    return 0;
}
