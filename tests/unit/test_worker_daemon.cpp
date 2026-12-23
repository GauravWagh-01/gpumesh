#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <future>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "gpumesh/worker_daemon.hpp"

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
#include <winsock2.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

using namespace gpumesh::daemon;

int current_pid() noexcept {
#ifdef _WIN32
    return _getpid();
#else
    return static_cast<int>(getpid());
#endif
}

bool test_crash_supervisor() {
    // 1. Exponential backoff sequence: 1, 2, 4, 8, 16, 30, 30
    const std::array<uint32_t, 7> expected_backoff = {1u, 2u, 4u, 8u, 16u, 30u, 30u};
    for (uint32_t i = 0; i < expected_backoff.size(); ++i) {
        if (CrashSupervisor::backoff_seconds_for_attempt(i) != expected_backoff[i]) {
            std::cerr << "[FAIL] backoff mismatch at attempt " << i << '\n';
            return false;
        }
    }

    // 2. 5 crashes within 5 minutes -> quarantined -> resume() clears
    const auto t0 = CrashSupervisor::Clock::time_point{std::chrono::seconds(1000)};
    CrashSupervisor sup;
    for (int i = 0; i < 4; ++i) {
        sup.record_crash(t0 + std::chrono::seconds(i * 30));
        if (sup.quarantined()) {
            std::cerr << "[FAIL] quarantined too early at crash " << (i + 1) << '\n';
            return false;
        }
    }
    sup.record_crash(t0 + std::chrono::seconds(120));
    if (!sup.quarantined()) {
        std::cerr << "[FAIL] expected quarantine after 5 crashes in 5 minutes\n";
        return false;
    }
    if (sup.crashes_in_window(t0 + std::chrono::seconds(120)) != 5u) {
        std::cerr << "[FAIL] expected 5 crashes in window\n";
        return false;
    }
    sup.resume();
    if (sup.quarantined() || sup.restart_attempt() != 0u ||
        sup.crashes_in_window(t0 + std::chrono::seconds(121)) != 0u) {
        std::cerr << "[FAIL] resume() did not clear quarantine state\n";
        return false;
    }

    // 3. Crashes outside 5-minute window do not trigger quarantine
    CrashSupervisor window_sup;
    for (int i = 0; i < 4; ++i) {
        window_sup.record_crash(t0 + std::chrono::seconds(i));
    }
    window_sup.record_crash(t0 + std::chrono::seconds(301));
    if (window_sup.quarantined()) {
        std::cerr << "[FAIL] old crashes outside 5-minute window should be pruned\n";
        return false;
    }

    // 4. Coordinator lease expiry at 15s
    if (!sup.is_lease_expired(t0)) {
        std::cerr << "[FAIL] lease should be expired before first coordinator contact\n";
        return false;
    }
    sup.record_coordinator_contact(t0);
    if (sup.is_lease_expired(t0 + std::chrono::seconds(14))) {
        std::cerr << "[FAIL] lease expired prematurely at 14s\n";
        return false;
    }
    if (!sup.is_lease_expired(t0 + std::chrono::seconds(15))) {
        std::cerr << "[FAIL] lease should expire at 15s\n";
        return false;
    }

    // 5. Hang detection at 60s (GPU) and 300s (CPU)
    CrashSupervisor gpu_sup;
    gpu_sup.record_progress(1u, t0);
    if (gpu_sup.is_hang_detected(false, t0 + std::chrono::seconds(120))) {
        std::cerr << "[FAIL] idle worker without queued work must not trigger hang\n";
        return false;
    }
    // Stagnant layer_counter does not refresh progress timestamp
    gpu_sup.record_progress(1u, t0 + std::chrono::seconds(30));
    if (gpu_sup.is_hang_detected(true, t0 + std::chrono::seconds(59))) {
        std::cerr << "[FAIL] GPU hang triggered prematurely at 59s\n";
        return false;
    }
    if (!gpu_sup.is_hang_detected(true, t0 + std::chrono::seconds(60))) {
        std::cerr << "[FAIL] GPU hang should trigger at 60s\n";
        return false;
    }
    // Advancing layer_counter clears hang
    gpu_sup.record_progress(2u, t0 + std::chrono::seconds(61));
    if (gpu_sup.is_hang_detected(true, t0 + std::chrono::seconds(62))) {
        std::cerr << "[FAIL] GPU hang should clear after progress advances\n";
        return false;
    }

    CrashSupervisorConfig cpu_cfg;
    cpu_cfg.is_cpu_or_mixed_offload = true;
    CrashSupervisor cpu_sup(cpu_cfg);
    cpu_sup.record_progress(1u, t0);
    if (cpu_sup.is_hang_detected(true, t0 + std::chrono::seconds(299))) {
        std::cerr << "[FAIL] CPU hang triggered prematurely at 299s\n";
        return false;
    }
    if (!cpu_sup.is_hang_detected(true, t0 + std::chrono::seconds(300))) {
        std::cerr << "[FAIL] CPU hang should trigger at 300s\n";
        return false;
    }

    std::cout << "[PASS] CrashSupervisor tests\n";
    return true;
}

bool test_framing_and_token_auth() {
    const auto token = generate_launch_token();
    const uint32_t pid = static_cast<uint32_t>(current_pid());

    const std::vector<uint8_t> hello_payload = encode_hello_payload(token, pid, kLocalIpcVersion);
    std::vector<uint8_t> wire_bytes;
    std::string err;
    if (!encode_ipc_frame(IpcMessageType::HELLO,
                          hello_payload.data(),
                          hello_payload.size(),
                          wire_bytes,
                          err)) {
        std::cerr << "[FAIL] encode_ipc_frame(HELLO) failed: " << err << '\n';
        return false;
    }

    IpcFrame decoded;
    if (!decode_ipc_frame(wire_bytes.data(), wire_bytes.size(), decoded, err)) {
        std::cerr << "[FAIL] decode_ipc_frame(HELLO) failed: " << err << '\n';
        return false;
    }

    uint32_t out_pid = 0u;
    uint16_t out_ver = 0u;
    if (!verify_hello_frame(decoded, token, out_pid, out_ver, err)) {
        std::cerr << "[FAIL] verify_hello_frame(valid) failed: " << err << '\n';
        return false;
    }
    if (out_pid != pid || out_ver != kLocalIpcVersion) {
        std::cerr << "[FAIL] decoded HELLO metadata mismatch\n";
        return false;
    }

    // Wrong token must be rejected
    auto bad_token = token;
    bad_token[0] ^= 0x01u;
    if (verify_hello_frame(decoded, bad_token, out_pid, out_ver, err)) {
        std::cerr << "[FAIL] verify_hello_frame accepted mismatched token\n";
        return false;
    }

    // Oversized frame (>16 MiB) must be rejected
    std::array<uint8_t, kIpcFrameHeaderSize> bad_hdr = {
        0x01u, 0x00u, 0x00u, 0x01u, // 16 MiB + 1
        0x01u, 0x00u                // HELLO
    };
    uint32_t bad_len = 0u;
    IpcMessageType bad_type = IpcMessageType::HEALTH;
    if (validate_ipc_frame_header(bad_hdr.data(), bad_hdr.size(), bad_len, bad_type, err)) {
        std::cerr << "[FAIL] oversized frame header was not rejected\n";
        return false;
    }

    std::cout << "[PASS] IPC framing & launch-token auth helpers\n";
    return true;
}

bool test_af_unix_roundtrip() {
    const std::filesystem::path sock_path =
        std::filesystem::current_path() /
        ("gpumesh_worker_daemon_test_" + std::to_string(current_pid()) + ".sock");

    LocalWorkerIpc server(sock_path);
    std::string listen_err;
    int sys_err = 0;
    if (!server.listen(listen_err, &sys_err)) {
#ifdef _WIN32
        if (sys_err == WSAEACCES) {
            std::cout << "[INFO] AF_UNIX bind skipped under AppContainer sandbox; "
                         "tested framing & launch-token auth\n";
            return true;
        }
#endif
        std::cerr << "[FAIL] LocalWorkerIpc::listen failed: " << listen_err << '\n';
        return false;
    }

    const auto expected_token = generate_launch_token();
    const uint32_t expected_pid = static_cast<uint32_t>(current_pid());

    // 1. Reject bad token
    {
        auto bad_token = expected_token;
        bad_token[7] ^= 0xFFu;

        std::promise<bool> server_rejected_promise;
        auto server_rejected_fut = server_rejected_promise.get_future();

        std::thread srv_thread([&]() {
            uint32_t pid = 0u;
            uint16_t ver = 0u;
            std::string err;
            const bool accepted = server.accept_and_authenticate(expected_token, 3000u, pid, ver, err);
            server_rejected_promise.set_value(!accepted);
        });

        LocalWorkerIpcClient client;
        std::string cli_err;
        if (!client.connect(sock_path, cli_err)) {
            srv_thread.join();
            std::cerr << "[FAIL] client connect (bad token case) failed: " << cli_err << '\n';
            return false;
        }
        (void)client.authenticate(bad_token, expected_pid, kLocalIpcVersion, cli_err);
        client.close();
        srv_thread.join();

        if (!server_rejected_fut.get()) {
            std::cerr << "[FAIL] server accepted invalid launch token\n";
            return false;
        }
    }

    // 2. Accept valid token and exchange frames
    {
        std::promise<bool> server_ok_promise;
        auto server_ok_fut = server_ok_promise.get_future();

        std::thread srv_thread([&]() {
            uint32_t pid = 0u;
            uint16_t ver = 0u;
            std::string err;
            if (!server.accept_and_authenticate(expected_token, 3000u, pid, ver, err)) {
                std::cerr << "[FAIL] server accept_and_authenticate failed: " << err << '\n';
                server_ok_promise.set_value(false);
                return;
            }
            if (pid != expected_pid || ver != kLocalIpcVersion) {
                std::cerr << "[FAIL] server observed wrong pid/version\n";
                server_ok_promise.set_value(false);
                return;
            }

            const std::vector<uint8_t> load_payload = {0x10u, 0x20u, 0x30u, 0x40u};
            if (!server.send_frame(IpcMessageType::LOAD_SHARD, load_payload, err)) {
                std::cerr << "[FAIL] server send_frame(LOAD_SHARD) failed: " << err << '\n';
                server_ok_promise.set_value(false);
                return;
            }

            IpcFrame resp;
            if (!server.recv_frame(resp, err) || resp.type != IpcMessageType::LOAD_RESULT ||
                resp.payload != std::vector<uint8_t>{0x01u}) {
                std::cerr << "[FAIL] server recv_frame(LOAD_RESULT) mismatch\n";
                server_ok_promise.set_value(false);
                return;
            }

            server_ok_promise.set_value(true);
        });

        LocalWorkerIpcClient client;
        std::string cli_err;
        if (!client.connect(sock_path, cli_err)) {
            srv_thread.join();
            std::cerr << "[FAIL] client connect failed: " << cli_err << '\n';
            return false;
        }
        if (!client.authenticate(expected_token, expected_pid, kLocalIpcVersion, cli_err)) {
            srv_thread.join();
            std::cerr << "[FAIL] client authenticate failed: " << cli_err << '\n';
            return false;
        }

        IpcFrame cmd;
        if (!client.recv_frame(cmd, cli_err) || cmd.type != IpcMessageType::LOAD_SHARD ||
            cmd.payload != std::vector<uint8_t>{0x10u, 0x20u, 0x30u, 0x40u}) {
            srv_thread.join();
            std::cerr << "[FAIL] client recv_frame(LOAD_SHARD) mismatch: " << cli_err << '\n';
            return false;
        }

        if (!client.send_frame(IpcMessageType::LOAD_RESULT, {0x01u}, cli_err)) {
            srv_thread.join();
            std::cerr << "[FAIL] client send_frame(LOAD_RESULT) failed: " << cli_err << '\n';
            return false;
        }

        client.close();
        srv_thread.join();

        if (!server_ok_fut.get()) {
            return false;
        }
    }

    server.close();
    std::cout << "[PASS] LocalWorkerIpc AF_UNIX round-trip & launch-token auth\n";
    return true;
}

} // namespace

int main() {
    if (!test_crash_supervisor()) {
        return 1;
    }
    if (!test_framing_and_token_auth()) {
        return 1;
    }
    if (!test_af_unix_roundtrip()) {
        return 1;
    }
    return 0;
}
