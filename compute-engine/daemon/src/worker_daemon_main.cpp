#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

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
        << "  gpumesh-worker-daemon --generate-csr <node_name> [--spiffe <uri>]\n"
        << "  gpumesh-worker-daemon --verify-ca-pin <ca_pem_path> <sha256_hex>\n"
        << "  gpumesh-worker-daemon --socket-path <uds_path>\n";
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
