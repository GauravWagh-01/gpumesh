#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>

#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/worker_daemon.hpp"

namespace {

void print_usage(const char* argv0) {
    std::cout << "Usage: " << (argv0 != nullptr ? argv0 : "gpumesh-worker-daemon")
              << " [OPTIONS]\n"
              << "\n"
              << "Options:\n"
              << "  --node-name <name>        Logical node identifier (default: local-node)\n"
              << "  --coordinator <host:port> Coordinator mTLS endpoint (default: 127.0.0.1:9443)\n"
              << "  --socket-path <path>      Local AF_UNIX IPC socket path\n"
              << "  -h, --help                Show this help message and exit\n";
}

struct DaemonCliOptions {
    std::string node_name = "local-node";
    std::string coordinator = "127.0.0.1:9443";
    std::filesystem::path socket_path = std::filesystem::temp_directory_path() / "gpumesh-worker.sock";
    bool show_help = false;
};

bool parse_args(int argc, char** argv, DaemonCliOptions& out, std::string& err_out) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            out.show_help = true;
            return true;
        }
        auto require_value = [&](const char* flag_name, std::string& target) -> bool {
            if (i + 1 >= argc) {
                err_out = std::string("missing value for ") + flag_name;
                return false;
            }
            const std::string_view val(argv[++i]);
            if (val.empty()) {
                err_out = std::string("empty value for ") + flag_name;
                return false;
            }
            target = std::string(val);
            return true;
        };

        if (arg == "--node-name") {
            if (!require_value("--node-name", out.node_name)) {
                return false;
            }
        } else if (arg == "--coordinator") {
            if (!require_value("--coordinator", out.coordinator)) {
                return false;
            }
        } else if (arg == "--socket-path") {
            std::string raw_path;
            if (!require_value("--socket-path", raw_path)) {
                return false;
            }
            out.socket_path = std::filesystem::path(raw_path);
        } else {
            err_out = "unknown argument: " + std::string(arg);
            return false;
        }
    }

    if (out.node_name.empty()) {
        err_out = "--node-name must not be empty";
        return false;
    }
    if (out.coordinator.find(':') == std::string::npos) {
        err_out = "--coordinator must be in <host:port> format";
        return false;
    }
    if (out.socket_path.empty()) {
        err_out = "--socket-path must not be empty";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    DaemonCliOptions opts;
    std::string parse_err;
    if (!parse_args(argc, argv, opts, parse_err)) {
        std::cerr << "[gpumesh-worker-daemon] error: " << parse_err << '\n';
        print_usage(argc > 0 ? argv[0] : nullptr);
        return 2;
    }

    if (opts.show_help) {
        print_usage(argc > 0 ? argv[0] : nullptr);
        return 0;
    }

    gpumesh::net::SocketRuntime socket_runtime;
    if (!socket_runtime.initialized()) {
        std::cerr << "[gpumesh-worker-daemon] error: failed to initialize socket runtime\n";
        return 1;
    }

    const gpumesh::daemon::CrashSupervisor supervisor;
    const auto& cfg = supervisor.config();

    std::cout << "[gpumesh-worker-daemon] status=READY\n"
              << "  node_name=" << opts.node_name << '\n'
              << "  coordinator=" << opts.coordinator << '\n'
              << "  socket_path=" << opts.socket_path.string() << '\n'
              << "  ipc_version=" << gpumesh::daemon::kLocalIpcVersion << '\n'
              << "  lease_timeout_s=" << cfg.coordinator_lease_timeout.count() << '\n'
              << "  gpu_hang_timeout_s=" << cfg.gpu_hang_timeout.count() << '\n'
              << "  cpu_hang_timeout_s=" << cfg.cpu_hang_timeout.count() << '\n'
              << "  quarantine_threshold=" << cfg.max_crashes_in_window
              << " crashes / " << cfg.crash_window.count() << "s\n";

    return 0;
}
