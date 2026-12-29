#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

#include "gpumesh/daemon_command_dispatcher.hpp"
#include "gpumesh/daemon_control_client.hpp"
#include "gpumesh/daemon_enrollment.hpp"
#ifdef GPUMESH_ENABLE_GRPC
#include "gpumesh/daemon_grpc_client.hpp"
#endif
#include "gpumesh/daemon_supervisor.hpp"
#include "gpumesh/local_ipc.hpp"
#include "gpumesh/node_identity.hpp"
#include "gpumesh/process_supervisor.hpp"

namespace {

std::atomic<bool> g_stop_requested{false};

void signal_handler(int) noexcept {
    g_stop_requested.store(true, std::memory_order_release);
}

void print_usage() {
    std::cout
        << "gpumesh-worker-daemon (GPUmesh v2.1)\n"
        << "Usage:\n"
        << "  gpumesh-worker-daemon --version\n"
        << "  gpumesh-worker-daemon --help\n"
        << "  gpumesh-worker-daemon enroll [--join-file <path>] [--coordinator <host:port>]\n"
        << "                               [--token <secret>] [--ca-pin <sha256>]\n"
        << "                               [--node-name <name>] [--platform <plat>]\n"
        << "                               [--identity-dir <dir>] [--tls] [--grpc]\n"
        << "  gpumesh-worker-daemon run --socket-path <uds> --worker-exe <path>\n"
        << "                            [--identity-dir <dir>] [--coordinator-mtls <host:port>]\n"
        << "                            [--coordinator-grpc <host:port>]\n"
        << "                            [--ca-pin <sha256>] [--node-name <name>]\n"
        << "                            [--data-host <host>] [--data-port <port>]\n"
        << "  gpumesh-worker-daemon --generate-csr <node_name> [--spiffe <uri>]\n"
        << "  gpumesh-worker-daemon --verify-ca-pin <ca_pem_path> <sha256_hex>\n"
        << "  gpumesh-worker-daemon --socket-path <uds_path>\n";
}

std::string default_node_name() {
#ifdef _WIN32
    if (const char* env = std::getenv("COMPUTERNAME"); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
#else
    if (const char* env = std::getenv("HOSTNAME"); env != nullptr && env[0] != '\0') {
        return std::string(env);
    }
#endif
    return "gpumesh-node";
}

std::string default_platform_name() {
#ifdef _WIN32
    return "windows";
#elif defined(__APPLE__)
    return "darwin";
#else
    return "linux";
#endif
}

std::filesystem::path default_identity_dir() {
#ifdef _WIN32
    if (const char* home = std::getenv("USERPROFILE"); home != nullptr && home[0] != '\0') {
        return std::filesystem::path(home) / ".gpumesh" / "identity";
    }
#else
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return std::filesystem::path(home) / ".gpumesh" / "identity";
    }
#endif
    return std::filesystem::path("gpumesh-identity");
}

int handle_enroll_command(int argc, char** argv) {
    std::filesystem::path join_file;
    std::string coordinator;
    std::string token;
    std::string ca_pin;
    std::string node_name;
    std::string platform;
    std::filesystem::path identity_dir;
    bool use_tls = false;
    bool use_grpc = false;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        if (arg == "--tls") {
            use_tls = true;
            continue;
        }
        if (arg == "--grpc") {
            use_grpc = true;
            continue;
        }
        auto require_value = [&](const char* flag_name, std::string& dst) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << flag_name << " requires a value\n";
                return false;
            }
            dst = argv[++i];
            return true;
        };
        if (arg == "--join-file") {
            std::string path_str;
            if (!require_value("--join-file", path_str)) {
                return 1;
            }
            join_file = path_str;
        } else if (arg == "--coordinator") {
            if (!require_value("--coordinator", coordinator)) {
                return 1;
            }
        } else if (arg == "--token") {
            if (!require_value("--token", token)) {
                return 1;
            }
        } else if (arg == "--ca-pin") {
            if (!require_value("--ca-pin", ca_pin)) {
                return 1;
            }
        } else if (arg == "--node-name") {
            if (!require_value("--node-name", node_name)) {
                return 1;
            }
        } else if (arg == "--platform") {
            if (!require_value("--platform", platform)) {
                return 1;
            }
        } else if (arg == "--identity-dir") {
            std::string dir_str;
            if (!require_value("--identity-dir", dir_str)) {
                return 1;
            }
            identity_dir = dir_str;
        } else {
            std::cerr << "Error: unknown option for enroll: " << arg << '\n';
            print_usage();
            return 1;
        }
    }

    gpumesh::daemon::EnrollOptions opts{};
    if (!join_file.empty()) {
        gpumesh::daemon::JoinFileConfig join_cfg{};
        std::string err;
        if (!gpumesh::daemon::load_join_file(join_file, join_cfg, err)) {
            std::cerr << "Error loading join file: " << err << '\n';
            return 1;
        }
        opts.coordinator_address = std::move(join_cfg.coordinator_address);
        opts.token = std::move(join_cfg.token);
        opts.ca_fingerprint_sha256 = std::move(join_cfg.ca_fingerprint_sha256);
    }

    if (!coordinator.empty()) {
        opts.coordinator_address = std::move(coordinator);
    }
    if (!token.empty()) {
        opts.token = std::move(token);
    }
    if (!ca_pin.empty()) {
        opts.ca_fingerprint_sha256 = std::move(ca_pin);
    }
    opts.node_name = node_name.empty() ? default_node_name() : std::move(node_name);
    opts.platform = platform.empty() ? default_platform_name() : std::move(platform);
    opts.identity_dir = identity_dir.empty() ? default_identity_dir() : std::move(identity_dir);
    opts.use_tls = use_tls;

    gpumesh::daemon::EnrollOutcome outcome{};
    std::string err;
    bool ok = false;
    if (use_grpc) {
#ifdef GPUMESH_ENABLE_GRPC
        ok = gpumesh::daemon::enroll_via_grpc(opts, outcome, err);
#else
        err = "this binary was built without gRPC++ support (GPUMESH_ENABLE_GRPC=OFF)";
        ok = false;
#endif
    } else {
        ok = gpumesh::daemon::enroll_with_coordinator(opts, outcome, err);
    }
    if (!ok) {
        std::cerr << "Error enrolling node: " << err << '\n';
        return 1;
    }

    std::cout
        << "Enrolled node: " << outcome.node_id << '\n'
        << "Serial: " << outcome.serial << '\n'
        << "Expires (UTC): " << outcome.expires_at_utc << '\n'
        << "CA Fingerprint (SHA-256): " << outcome.ca_fingerprint_sha256 << '\n'
        << "Identity Directory: " << outcome.identity_dir.string() << '\n';
    return 0;
}

bool read_file_contents(const std::string& path, std::string& out, std::string& err_out) {
    std::ifstream in(path, std::ios::binary);
    if (!in.is_open()) {
        err_out = "failed to open file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    out = ss.str();
    return true;
}

bool parse_host_port(const std::string& raw, std::string& out_host, uint16_t& out_port, std::string& err_out) {
    out_host.clear();
    out_port = 0u;
    if (raw.empty()) {
        err_out = "coordinator-mtls address must not be empty";
        return false;
    }
    std::string port_str;
    if (raw.front() == '[') {
        const std::size_t close_br = raw.find(']');
        if (close_br == std::string::npos || close_br + 2u >= raw.size() || raw[close_br + 1u] != ':') {
            err_out = "invalid bracketed host:port: " + raw;
            return false;
        }
        out_host = raw.substr(1u, close_br - 1u);
        port_str = raw.substr(close_br + 2u);
    } else {
        const std::size_t colon = raw.rfind(':');
        if (colon == std::string::npos || colon == 0u || colon + 1u >= raw.size()) {
            err_out = "expected <host:port>: " + raw;
            return false;
        }
        out_host = raw.substr(0u, colon);
        port_str = raw.substr(colon + 1u);
    }

    char* end = nullptr;
    const unsigned long parsed = std::strtoul(port_str.c_str(), &end, 10);
    if (end != port_str.c_str() + port_str.size() || parsed == 0ul || parsed > 65535ul) {
        err_out = "invalid port in coordinator-mtls: " + port_str;
        return false;
    }
    out_port = static_cast<uint16_t>(parsed);
    return true;
}

uint64_t unix_now_ms() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

int handle_run_command(int argc, char** argv) {
    std::string socket_path;
    std::string worker_exe;
    std::filesystem::path identity_dir;
    std::string coordinator_mtls;
    std::string coordinator_grpc;
    std::string ca_pin;
    std::string node_name = default_node_name();
    std::string data_host = "127.0.0.1";
    uint16_t data_port = 5000u;

    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            print_usage();
            return 0;
        }
        auto require_value = [&](const char* flag_name, std::string& dst) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Error: " << flag_name << " requires a value\n";
                return false;
            }
            dst = argv[++i];
            return true;
        };
        if (arg == "--socket-path") {
            if (!require_value("--socket-path", socket_path)) return 1;
        } else if (arg == "--worker-exe") {
            if (!require_value("--worker-exe", worker_exe)) return 1;
        } else if (arg == "--identity-dir") {
            std::string dir_str;
            if (!require_value("--identity-dir", dir_str)) return 1;
            identity_dir = dir_str;
        } else if (arg == "--coordinator-mtls") {
            if (!require_value("--coordinator-mtls", coordinator_mtls)) return 1;
        } else if (arg == "--coordinator-grpc") {
            if (!require_value("--coordinator-grpc", coordinator_grpc)) return 1;
        } else if (arg == "--ca-pin") {
            if (!require_value("--ca-pin", ca_pin)) return 1;
        } else if (arg == "--node-name") {
            if (!require_value("--node-name", node_name)) return 1;
        } else if (arg == "--data-host") {
            if (!require_value("--data-host", data_host)) return 1;
        } else if (arg == "--data-port") {
            std::string port_str;
            if (!require_value("--data-port", port_str)) return 1;
            char* end = nullptr;
            const unsigned long parsed = std::strtoul(port_str.c_str(), &end, 10);
            if (end != port_str.c_str() + port_str.size() || parsed == 0ul || parsed > 65535ul) {
                std::cerr << "Error: invalid --data-port: " << port_str << '\n';
                return 1;
            }
            data_port = static_cast<uint16_t>(parsed);
        } else {
            std::cerr << "Error: unknown option for run: " << arg << '\n';
            print_usage();
            return 1;
        }
    }

    if (socket_path.empty() || worker_exe.empty()) {
        std::cerr << "Error: run requires --socket-path <uds> and --worker-exe <path>\n";
        return 1;
    }
    if (!coordinator_mtls.empty() && !coordinator_grpc.empty()) {
        std::cerr << "Error: specify either --coordinator-mtls or --coordinator-grpc, not both\n";
        return 1;
    }

#ifdef GPUMESH_ENABLE_GRPC
    gpumesh::daemon::GrpcControlCallbacks grpc_cbs{};
    grpc_cbs.on_registered = [](const std::string& nid, uint32_t hb_ms, uint32_t lease_ms) {
        std::cout << "[daemon][grpc] Registered node=" << nid
                  << " heartbeat_ms=" << hb_ms << " lease_ms=" << lease_ms << std::endl;
    };
    grpc_cbs.on_drain = [](const gpumesh::daemon::GrpcDrainCommand& cmd) {
        std::cout << "[daemon][grpc] Drain requested cmd=" << cmd.command_id
                  << " deadline_ms=" << cmd.deadline_ms << " force=" << cmd.force
                  << " reason=" << cmd.reason << std::endl;
    };
    grpc_cbs.on_revocation_list = [](const gpumesh::daemon::GrpcRevocationCommand& cmd) {
        std::cout << "[daemon][grpc] RevocationList count=" << cmd.revoked_serials.size() << std::endl;
    };
    grpc_cbs.on_stream_error = [](const std::string& stream, const std::string& err_msg) {
        std::cerr << "[daemon][grpc] stream=" << stream << " error=" << err_msg << std::endl;
    };
    gpumesh::daemon::DaemonGrpcControlClient grpc_client(std::move(grpc_cbs));
#endif
    if (!coordinator_grpc.empty()) {
#ifdef GPUMESH_ENABLE_GRPC
        std::string host;
        uint16_t port = 0u;
        std::string err;
        if (!parse_host_port(coordinator_grpc, host, port, err)) {
            std::cerr << "Error: " << err << '\n';
            return 1;
        }
        const std::filesystem::path id_dir =
            identity_dir.empty() ? default_identity_dir() : identity_dir;
        gpumesh::daemon::NodeIdentityFiles identity{};
        if (!gpumesh::daemon::load_identity_files(id_dir, identity, err)) {
            std::cerr << "Error loading node identity: " << err << '\n';
            return 1;
        }
        if (!grpc_client.connect(host, port, identity, ca_pin, err)) {
            std::cerr << "Error connecting to coordinator gRPC mTLS: " << err << '\n';
            return 1;
        }
        gpumesh::daemon::ControlRegisterMessage reg{};
        reg.node_id = node_name;
        reg.node_name = node_name;
        reg.platform = default_platform_name();
        reg.cpu_cores = std::max(1u, std::thread::hardware_concurrency());
        reg.ram_total_bytes = 16ull * 1024ull * 1024ull * 1024ull;
        reg.data_advertise_host = data_host;
        reg.data_port = data_port;
        reg.timestamp_unix_ms = unix_now_ms();
        if (!grpc_client.send_register(reg, err)) {
            std::cerr << "Error sending gRPC Register message: " << err << '\n';
            grpc_client.close();
            return 1;
        }
#else
        std::cerr << "Error: this binary was built without gRPC++ support (GPUMESH_ENABLE_GRPC=OFF)\n";
        return 1;
#endif
    }

    gpumesh::daemon::DaemonControlClient control_client;
    if (!coordinator_mtls.empty()) {
        std::string host;
        uint16_t port = 0u;
        std::string err;
        if (!parse_host_port(coordinator_mtls, host, port, err)) {
            std::cerr << "Error: " << err << '\n';
            return 1;
        }
        const std::filesystem::path id_dir =
            identity_dir.empty() ? default_identity_dir() : identity_dir;
        gpumesh::daemon::NodeIdentityFiles identity{};
        if (!gpumesh::daemon::load_identity_files(id_dir, identity, err)) {
            std::cerr << "Error loading node identity: " << err << '\n';
            return 1;
        }
        if (!control_client.connect(host, port, identity, ca_pin, err)) {
            std::cerr << "Error connecting to coordinator mTLS: " << err << '\n';
            return 1;
        }

        gpumesh::daemon::ControlRegisterMessage reg{};
        reg.node_id = node_name;
        reg.node_name = node_name;
        reg.platform = default_platform_name();
        reg.cpu_cores = std::max(1u, std::thread::hardware_concurrency());
        reg.ram_total_bytes = 16ull * 1024ull * 1024ull * 1024ull;
        reg.data_advertise_host = data_host;
        reg.data_port = data_port;
        reg.timestamp_unix_ms = unix_now_ms();
        if (!control_client.send_json(gpumesh::daemon::build_register_json(reg), err)) {
            std::cerr << "Error sending Register message: " << err << '\n';
            control_client.close();
            return 1;
        }
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    gpumesh::daemon::DaemonSupervisorCallbacks cbs{};
    cbs.on_stage_failure = [&](const gpumesh::daemon::StageFailure& sf) {
        std::cerr << "[daemon] StageFailure pipeline=" << sf.pipeline_id
                  << " gen=" << sf.pipeline_generation_id
                  << " reason=" << sf.reason
                  << " exit_code=" << sf.exit_code << '\n';
        if (control_client.is_connected()) {
            gpumesh::daemon::ControlStageFailureMessage msg{};
            msg.node_id = node_name;
            msg.pipeline_id = sf.pipeline_id;
            msg.pipeline_generation_id = sf.pipeline_generation_id;
            msg.stage_index = sf.stage_index;
            msg.reason = sf.reason;
            msg.exit_code = sf.exit_code;
            msg.detail = sf.detail;
            msg.affected_session_ids = sf.affected_session_ids;
            msg.timestamp_unix_ms = unix_now_ms();
            std::string send_err;
            (void)control_client.send_json(
                gpumesh::daemon::build_stage_failure_json(msg), send_err);
        }
#ifdef GPUMESH_ENABLE_GRPC
        if (grpc_client.is_connected()) {
            gpumesh::daemon::ControlStageFailureMessage msg{};
            msg.node_id = node_name;
            msg.pipeline_id = sf.pipeline_id;
            msg.pipeline_generation_id = sf.pipeline_generation_id;
            msg.stage_index = sf.stage_index;
            msg.reason = sf.reason;
            msg.exit_code = sf.exit_code;
            msg.detail = sf.detail;
            msg.affected_session_ids = sf.affected_session_ids;
            msg.timestamp_unix_ms = unix_now_ms();
            std::string send_err;
            (void)grpc_client.send_stage_failure(msg, send_err);
        }
#endif
    };
    cbs.on_token_event = [&](const gpumesh::daemon::TokenEvent& ev) {
        if (control_client.is_connected()) {
            gpumesh::daemon::ControlTokenEventMessage msg{};
            msg.node_id = node_name;
            msg.session_id = ev.session_id;
            msg.turn_id = ev.turn_id;
            msg.pipeline_generation_id = ev.pipeline_generation_id;
            msg.token_index = ev.token_index;
            msg.token_id = ev.token_id;
            msg.finish_reason = ev.finish_reason;
            msg.timestamp_unix_ms = ev.timestamp_unix_ms != 0u
                ? ev.timestamp_unix_ms
                : unix_now_ms();
            std::string send_err;
            (void)control_client.send_json(
                gpumesh::daemon::build_token_event_json(msg), send_err);
        }
#ifdef GPUMESH_ENABLE_GRPC
        if (grpc_client.is_connected()) {
            gpumesh::daemon::ControlTokenEventMessage msg{};
            msg.node_id = node_name;
            msg.session_id = ev.session_id;
            msg.turn_id = ev.turn_id;
            msg.pipeline_generation_id = ev.pipeline_generation_id;
            msg.token_index = ev.token_index;
            msg.token_id = ev.token_id;
            msg.finish_reason = ev.finish_reason;
            msg.timestamp_unix_ms = ev.timestamp_unix_ms != 0u
                ? ev.timestamp_unix_ms
                : unix_now_ms();
            std::string send_err;
            (void)grpc_client.send_token_event(msg, send_err);
        }
#endif
    };
    cbs.on_worker_restarted = [](uint32_t attempt, uint32_t new_pid) {
        std::cout << "[daemon] Worker restarted attempt=" << attempt
                  << " pid=" << new_pid << std::endl;
    };

    gpumesh::daemon::DaemonSupervisorRuntime runtime(std::move(cbs));
    gpumesh::daemon::DaemonSupervisorConfig sup_cfg{};
    sup_cfg.socket_path = socket_path;
    sup_cfg.worker_executable = worker_exe;
    if (!data_host.empty()) {
        sup_cfg.worker_args.push_back("--host");
        sup_cfg.worker_args.push_back(data_host);
    }

    std::string err;
    if (!runtime.start(sup_cfg, err)) {
        std::cerr << "Error starting DaemonSupervisorRuntime: " << err << '\n';
        control_client.close();
#ifdef GPUMESH_ENABLE_GRPC
        grpc_client.close();
#endif
        return 1;
    }

    std::cout << "gpumesh-worker-daemon running on " << socket_path
              << " (worker pid=" << runtime.worker_pid() << ")" << std::endl;

    gpumesh::daemon::DaemonDispatcherConfig disp_cfg{};
    disp_cfg.node_id = node_name;
    disp_cfg.data_advertise_host = data_host;
    disp_cfg.default_data_port = data_port;
    gpumesh::daemon::DaemonCommandDispatcher dispatcher(
        runtime,
        std::move(disp_cfg),
        [&control_client](std::string_view json, std::string& send_err) -> bool {
            return control_client.send_json(json, send_err);
        });

    std::thread command_reader_thread;
    if (control_client.is_connected()) {
        command_reader_thread = std::thread([&]() {
            while (!g_stop_requested.load(std::memory_order_acquire) &&
                   control_client.is_connected()) {
                std::string inbound_json;
                std::string recv_err;
                if (control_client.recv_json(inbound_json, 200, recv_err)) {
                    std::string dispatch_err;
                    if (!dispatcher.handle_json(inbound_json, dispatch_err)) {
                        std::cerr << "[daemon] inbound command dispatch error: "
                                  << dispatch_err << '\n';
                    }
                    continue;
                }
                if (recv_err == "control read timed out" ||
                    recv_err == "control socket timed out") {
                    continue;
                }
                if (!g_stop_requested.load(std::memory_order_acquire)) {
                    std::cerr << "[daemon] control stream read ended: "
                              << recv_err << '\n';
                }
                break;
            }
        });
    }

    uint64_t hb_seq = 0u;
    auto last_hb = std::chrono::steady_clock::now();
    while (!g_stop_requested.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds{100});
        const auto now = std::chrono::steady_clock::now();
        if (now - last_hb >= std::chrono::seconds{1}) {
            if (control_client.is_connected()) {
                last_hb = now;
                gpumesh::daemon::ControlHeartbeatMessage hb{};
                hb.node_id = node_name;
                hb.seq = ++hb_seq;
                hb.pipeline_id = runtime.active_pipeline_id();
                hb.pipeline_generation_id = runtime.active_generation();
                hb.restart_count = runtime.crash_tracker().total_crashes();
                hb.quarantined = runtime.is_quarantined();
                hb.timestamp_unix_ms = unix_now_ms();
                std::string hb_err;
                (void)control_client.send_json(
                    gpumesh::daemon::build_heartbeat_json(hb), hb_err);
            }
#ifdef GPUMESH_ENABLE_GRPC
            else if (grpc_client.is_connected()) {
                last_hb = now;
                gpumesh::daemon::ControlHeartbeatMessage hb{};
                hb.node_id = node_name;
                hb.seq = ++hb_seq;
                hb.pipeline_id = runtime.active_pipeline_id();
                hb.pipeline_generation_id = runtime.active_generation();
                hb.restart_count = runtime.crash_tracker().total_crashes();
                hb.quarantined = runtime.is_quarantined();
                hb.timestamp_unix_ms = unix_now_ms();
                std::string hb_err;
                (void)grpc_client.send_heartbeat(hb, hb_err);
            }
#endif
        }
    }

    if (control_client.is_connected()) {
        gpumesh::daemon::ControlLeavingMessage leaving{};
        leaving.node_id = node_name;
        leaving.deadline_ms = 5000u;
        leaving.reason = "daemon_shutdown";
        leaving.timestamp_unix_ms = unix_now_ms();
        std::string leave_err;
        (void)control_client.send_json(
            gpumesh::daemon::build_leaving_json(leaving), leave_err);
        control_client.close();
    }
    if (command_reader_thread.joinable()) {
        command_reader_thread.join();
    }
#ifdef GPUMESH_ENABLE_GRPC
    if (grpc_client.is_connected()) {
        gpumesh::daemon::ControlLeavingMessage leaving{};
        leaving.node_id = node_name;
        leaving.deadline_ms = 5000u;
        leaving.reason = "daemon_shutdown";
        leaving.timestamp_unix_ms = unix_now_ms();
        std::string leave_err;
        (void)grpc_client.send_leaving(leaving, leave_err);
        grpc_client.close();
    }
#endif

    runtime.stop(5000u);
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 0;
    }

    const std::string cmd = argv[1];
    if (cmd == "--version") {
        std::cout << "gpumesh-worker-daemon 2.1.0\n";
        return 0;
    }
    if (cmd == "--help" || cmd == "-h") {
        print_usage();
        return 0;
    }

    if (cmd == "enroll") {
        return handle_enroll_command(argc, argv);
    }

    if (cmd == "run") {
        return handle_run_command(argc, argv);
    }

    if (cmd == "--generate-csr") {
        if (argc < 3) {
            std::cerr << "Error: --generate-csr requires <node_name>\n";
            return 1;
        }
        const std::string node_name = argv[2];
        std::string spiffe_or_cn = node_name;
        for (int i = 3; i + 1 < argc; i += 2) {
            if (std::string(argv[i]) == "--spiffe") {
                spiffe_or_cn = argv[i + 1];
            }
        }
        try {
            const auto bundle = gpumesh::daemon::generate_ecdsa_p256_csr(node_name, spiffe_or_cn);
            std::cout << bundle.csr_pem;
            return 0;
        } catch (const std::exception& ex) {
            std::cerr << "Error generating CSR: " << ex.what() << '\n';
            return 1;
        }
    }

    if (cmd == "--verify-ca-pin") {
        if (argc < 4) {
            std::cerr << "Error: --verify-ca-pin requires <ca_pem_path> <sha256_hex>\n";
            return 1;
        }
        std::string ca_pem;
        std::string err;
        if (!read_file_contents(argv[2], ca_pem, err)) {
            std::cerr << "Error: " << err << '\n';
            return 1;
        }
        if (gpumesh::daemon::verify_ca_pin(ca_pem, argv[3])) {
            std::cout << "CA pin verified\n";
            return 0;
        }
        std::cerr << "CA pin verification failed\n";
        return 1;
    }

    if (cmd == "--socket-path") {
        if (argc < 3) {
            std::cerr << "Error: --socket-path requires <uds_path>\n";
            return 1;
        }
        std::signal(SIGINT, signal_handler);
        std::signal(SIGTERM, signal_handler);

        gpumesh::daemon::LocalIpcServer server;
        std::string err;
        int sys_err = 0;
        if (!server.listen(argv[2], err, &sys_err)) {
            std::cerr << "Error listening on " << argv[2] << ": " << err << '\n';
            return 1;
        }

        std::cout << "gpumesh-worker-daemon listening on " << server.socket_path() << std::endl;
        while (!g_stop_requested.load(std::memory_order_acquire)) {
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
        }
        server.close();
        return 0;
    }

    std::cerr << "Unknown option: " << cmd << '\n';
    print_usage();
    return 1;
}
