#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include "gpumesh/mock_backend.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/worker_node.hpp"

namespace {

std::atomic<bool> g_stop_requested{false};

void signal_handler(int) noexcept {
    g_stop_requested.store(true, std::memory_order_release);
}

const char* role_to_string(gpumesh::StageRole role) noexcept {
    switch (role) {
        case gpumesh::StageRole::FIRST:
            return "FIRST";
        case gpumesh::StageRole::MIDDLE:
            return "MIDDLE";
        case gpumesh::StageRole::LAST:
            return "LAST";
        case gpumesh::StageRole::SINGLE:
            return "SINGLE";
    }
    return "UNKNOWN";
}

const char* status_to_string(gpumesh::ExecutionStatus status) noexcept {
    switch (status) {
        case gpumesh::ExecutionStatus::OK:
            return "OK";
        case gpumesh::ExecutionStatus::STOP_EOS:
            return "STOP_EOS";
        case gpumesh::ExecutionStatus::STOP_MAX_TOKENS:
            return "STOP_MAX_TOKENS";
        case gpumesh::ExecutionStatus::ERROR:
            return "ERROR";
    }
    return "ERROR";
}

bool parse_role(const std::string& raw, gpumesh::StageRole& out) noexcept {
    if (raw == "FIRST") {
        out = gpumesh::StageRole::FIRST;
        return true;
    }
    if (raw == "MIDDLE") {
        out = gpumesh::StageRole::MIDDLE;
        return true;
    }
    if (raw == "LAST") {
        out = gpumesh::StageRole::LAST;
        return true;
    }
    if (raw == "SINGLE") {
        out = gpumesh::StageRole::SINGLE;
        return true;
    }
    return false;
}

bool parse_u64(const std::string& raw, uint64_t& out) {
    if (raw.empty() || raw[0] == '-') {
        return false;
    }
    char* end = nullptr;
    const unsigned long long val = std::strtoull(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != '\0') {
        return false;
    }
    out = static_cast<uint64_t>(val);
    return true;
}

bool parse_u32(const std::string& raw, uint32_t& out) {
    uint64_t tmp = 0;
    if (!parse_u64(raw, tmp) || tmp > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(tmp);
    return true;
}

bool parse_u16(const std::string& raw, uint16_t& out) {
    uint64_t tmp = 0;
    if (!parse_u64(raw, tmp) || tmp > std::numeric_limits<uint16_t>::max()) {
        return false;
    }
    out = static_cast<uint16_t>(tmp);
    return true;
}

bool parse_i32(const std::string& raw, int32_t& out) {
    if (raw.empty()) {
        return false;
    }
    char* end = nullptr;
    const long long val = std::strtoll(raw.c_str(), &end, 10);
    if (end == raw.c_str() || *end != '\0') {
        return false;
    }
    if (val < std::numeric_limits<int32_t>::min() ||
        val > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    out = static_cast<int32_t>(val);
    return true;
}

bool parse_i32_csv(const std::string& csv, std::vector<int32_t>& out) {
    out.clear();
    if (csv.empty()) {
        return true;
    }
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) {
            continue;
        }
        int32_t value = 0;
        if (!parse_i32(item, value)) {
            return false;
        }
        out.push_back(value);
    }
    return true;
}

struct CliArgs {
    std::string id = "worker";
    gpumesh::StageRole role = gpumesh::StageRole::SINGLE;
    std::string host = "127.0.0.1";
    uint16_t port = 0;
    std::string next_host{};
    uint16_t next_port = 0;
    int32_t start_layer = 0;
    int32_t end_layer = 0;
    uint32_t hidden_size = 64;
    uint32_t latency_ms = 0;
    uint32_t max_tokens = 16;
    std::vector<int32_t> eos_tokens{};
    std::vector<int32_t> fixed_tokens{};
    std::optional<uint32_t> fail_on_step{};
    std::vector<int32_t> prompt_tokens{};
    uint64_t session_id = 1;
    bool auto_exit_after_session = false;
};

bool require_value(int argc, char** argv, int& index, std::string& out) {
    if (index + 1 >= argc) {
        std::cerr << "Missing value for flag: " << argv[index] << '\n';
        return false;
    }
    ++index;
    out = argv[index];
    return true;
}

bool parse_args(int argc, char** argv, CliArgs& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        std::string val;

        if (flag == "--id") {
            if (!require_value(argc, argv, i, args.id)) return false;
        } else if (flag == "--role") {
            if (!require_value(argc, argv, i, val) || !parse_role(val, args.role)) {
                std::cerr << "Invalid --role value: " << val << '\n';
                return false;
            }
        } else if (flag == "--host") {
            if (!require_value(argc, argv, i, args.host)) return false;
        } else if (flag == "--port") {
            if (!require_value(argc, argv, i, val) || !parse_u16(val, args.port)) {
                std::cerr << "Invalid --port value: " << val << '\n';
                return false;
            }
        } else if (flag == "--next-host") {
            if (!require_value(argc, argv, i, args.next_host)) return false;
        } else if (flag == "--next-port") {
            if (!require_value(argc, argv, i, val) || !parse_u16(val, args.next_port)) {
                std::cerr << "Invalid --next-port value: " << val << '\n';
                return false;
            }
        } else if (flag == "--start-layer") {
            if (!require_value(argc, argv, i, val) || !parse_i32(val, args.start_layer)) {
                std::cerr << "Invalid --start-layer value: " << val << '\n';
                return false;
            }
        } else if (flag == "--end-layer") {
            if (!require_value(argc, argv, i, val) || !parse_i32(val, args.end_layer)) {
                std::cerr << "Invalid --end-layer value: " << val << '\n';
                return false;
            }
        } else if (flag == "--hidden-size") {
            if (!require_value(argc, argv, i, val) || !parse_u32(val, args.hidden_size)) {
                std::cerr << "Invalid --hidden-size value: " << val << '\n';
                return false;
            }
        } else if (flag == "--latency-ms") {
            if (!require_value(argc, argv, i, val) || !parse_u32(val, args.latency_ms)) {
                std::cerr << "Invalid --latency-ms value: " << val << '\n';
                return false;
            }
        } else if (flag == "--max-tokens") {
            if (!require_value(argc, argv, i, val) || !parse_u32(val, args.max_tokens)) {
                std::cerr << "Invalid --max-tokens value: " << val << '\n';
                return false;
            }
        } else if (flag == "--eos-token") {
            int32_t eos = 0;
            if (!require_value(argc, argv, i, val) || !parse_i32(val, eos)) {
                std::cerr << "Invalid --eos-token value: " << val << '\n';
                return false;
            }
            args.eos_tokens.push_back(eos);
        } else if (flag == "--fixed-tokens") {
            if (!require_value(argc, argv, i, val) || !parse_i32_csv(val, args.fixed_tokens)) {
                std::cerr << "Invalid --fixed-tokens CSV: " << val << '\n';
                return false;
            }
        } else if (flag == "--fail-on-step") {
            uint32_t step = 0;
            if (!require_value(argc, argv, i, val) || !parse_u32(val, step)) {
                std::cerr << "Invalid --fail-on-step value: " << val << '\n';
                return false;
            }
            args.fail_on_step = step;
        } else if (flag == "--prompt-tokens") {
            if (!require_value(argc, argv, i, val) || !parse_i32_csv(val, args.prompt_tokens)) {
                std::cerr << "Invalid --prompt-tokens CSV: " << val << '\n';
                return false;
            }
        } else if (flag == "--session-id") {
            if (!require_value(argc, argv, i, val) || !parse_u64(val, args.session_id)) {
                std::cerr << "Invalid --session-id value: " << val << '\n';
                return false;
            }
        } else if (flag == "--auto-exit-after-session") {
            args.auto_exit_after_session = true;
        } else {
            std::cerr << "Unknown flag: " << flag << '\n';
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    CliArgs args{};
    if (!parse_args(argc, argv, args)) {
        return 2;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    gpumesh::MockBackendConfig backend_cfg{};
    backend_cfg.hidden_size = args.hidden_size;
    backend_cfg.prefill_latency_ms = args.latency_ms;
    backend_cfg.decode_latency_ms = args.latency_ms;
    backend_cfg.fixed_token_sequence = args.fixed_tokens;
    backend_cfg.fail_on_step = args.fail_on_step;

    auto backend = std::make_shared<gpumesh::MockComputeBackend>(backend_cfg);

    gpumesh::SessionConfig session_cfg{};
    session_cfg.stop.max_tokens = args.max_tokens;
    session_cfg.stop.eos_token_ids = args.eos_tokens;

    gpumesh::WorkerNodeConfig node_cfg{};
    node_cfg.worker_id = args.id;
    node_cfg.role = args.role;
    node_cfg.bind_host = args.host;
    node_cfg.listen_port = args.port;
    node_cfg.next_host = args.next_host;
    node_cfg.next_port = args.next_port;
    node_cfg.shard.model_id = "mock-model";
    node_cfg.shard.model_version = "v1";
    node_cfg.shard.start_layer = static_cast<uint32_t>(args.start_layer < 0 ? 0 : args.start_layer);
    node_cfg.shard.end_layer = static_cast<uint32_t>(args.end_layer < 0 ? 0 : args.end_layer);
    node_cfg.shard.role = args.role;
    node_cfg.default_session_config = session_cfg;

    std::mutex out_mutex;
    std::mutex done_mutex;
    std::condition_variable done_cv;
    bool session_done = false;

    node_cfg.on_token_event = [&out_mutex](uint64_t session_id,
                                           uint32_t sequence_pos,
                                           int32_t token_id,
                                           bool is_final,
                                           gpumesh::ExecutionStatus status) {
        std::lock_guard<std::mutex> lock(out_mutex);
        std::cout << "TOKEN session=" << session_id
                  << " pos=" << sequence_pos
                  << " token=" << token_id
                  << " final=" << (is_final ? 1 : 0)
                  << " status=" << status_to_string(status)
                  << '\n' << std::flush;
    };

    node_cfg.on_session_finished = [&out_mutex, &done_mutex, &done_cv, &session_done](
                                       uint64_t session_id,
                                       gpumesh::ExecutionStatus status,
                                       const std::string& error) {
        {
            std::lock_guard<std::mutex> lock(out_mutex);
            std::cout << "DONE session=" << session_id
                      << " status=" << status_to_string(status)
                      << " error=" << error
                      << '\n' << std::flush;
        }
        {
            std::lock_guard<std::mutex> lock(done_mutex);
            session_done = true;
        }
        done_cv.notify_all();
    };

    gpumesh::WorkerNode node(std::move(node_cfg), std::move(backend));
    if (!node.start()) {
        std::cerr << "Failed to start WorkerNode id=" << args.id << '\n';
        return 1;
    }

    {
        std::lock_guard<std::mutex> lock(out_mutex);
        std::cout << "READY id=" << args.id
                  << " role=" << role_to_string(args.role)
                  << " port=" << node.bound_port()
                  << '\n' << std::flush;
    }

    if (!args.prompt_tokens.empty() &&
        (args.role == gpumesh::StageRole::FIRST || args.role == gpumesh::StageRole::SINGLE)) {
        (void)node.run_session_prompt(args.session_id, args.prompt_tokens, session_cfg);
    }

    {
        std::unique_lock<std::mutex> lock(done_mutex);
        while (!g_stop_requested.load(std::memory_order_acquire)) {
            if (args.auto_exit_after_session && session_done) {
                break;
            }
            done_cv.wait_for(lock, std::chrono::milliseconds(50));
        }
    }

    node.stop();
    return 0;
}
