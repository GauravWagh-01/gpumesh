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

#include "gpumesh/daemon_enrollment.hpp"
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
        << "                               [--identity-dir <dir>] [--tls]\n"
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
    if (!gpumesh::daemon::enroll_with_coordinator(opts, outcome, err)) {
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
