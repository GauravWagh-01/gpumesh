#include <array>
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
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include "gpumesh/local_ipc.hpp"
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

bool parse_u8(const std::string& raw, uint8_t& out) {
    uint64_t tmp = 0;
    if (!parse_u64(raw, tmp) || tmp > std::numeric_limits<uint8_t>::max()) {
        return false;
    }
    out = static_cast<uint8_t>(tmp);
    return true;
}

bool parse_security_mode(const std::string& raw,
                         gpumesh::DataPlaneSecurityMode& out,
                         std::string& err_out) noexcept {
    if (raw == "local") {
        out = gpumesh::DataPlaneSecurityMode::LOCAL_LOOPBACK;
        return true;
    }
    if (raw == "mtls") {
        out = gpumesh::DataPlaneSecurityMode::MTLS;
        return true;
    }
    if (raw == "gpma" || raw == "GPMA") {
        err_out = "Legacy GPMA security mode was removed in v2-M2; use 'mtls' or 'local' (loopback only).";
        return false;
    }
    err_out = "Invalid --security-mode value: " + raw + " (expected 'local' or 'mtls').";
    return false;
}

bool parse_pipeline_id_hex32(const std::string& raw, std::array<uint8_t, 16>& out) {
    std::string hex;
    hex.reserve(32);
    for (char ch : raw) {
        if (ch == '-') {
            continue;
        }
        hex.push_back(ch);
    }
    if (hex.size() != 32u) {
        return false;
    }
    auto nibble = [](char c, uint8_t& val) -> bool {
        if (c >= '0' && c <= '9') {
            val = static_cast<uint8_t>(c - '0');
            return true;
        }
        if (c >= 'a' && c <= 'f') {
            val = static_cast<uint8_t>(10 + (c - 'a'));
            return true;
        }
        if (c >= 'A' && c <= 'F') {
            val = static_cast<uint8_t>(10 + (c - 'A'));
            return true;
        }
        return false;
    };
    for (std::size_t i = 0; i < 16u; ++i) {
        uint8_t hi = 0;
        uint8_t lo = 0;
        if (!nibble(hex[i * 2u], hi) || !nibble(hex[i * 2u + 1u], lo)) {
            return false;
        }
        out[i] = static_cast<uint8_t>((hi << 4u) | lo);
    }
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
    std::string daemon_ipc_path{};
    gpumesh::DataPlaneSecurityMode security_mode = gpumesh::DataPlaneSecurityMode::LOCAL_LOOPBACK;
    std::string ca_cert{};
    std::string node_cert{};
    std::string node_key{};
    std::string expected_prev_spiffe{};
    std::string expected_next_spiffe{};
    std::array<uint8_t, 16> pipeline_id{};
    uint64_t generation = 1u;
    uint8_t stage_index = 0u;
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
        } else if (flag == "--daemon-ipc") {
            if (!require_value(argc, argv, i, args.daemon_ipc_path)) return false;
        } else if (flag == "--security-mode") {
            std::string sec_err;
            if (!require_value(argc, argv, i, val) ||
                !parse_security_mode(val, args.security_mode, sec_err)) {
                if (!sec_err.empty()) {
                    std::cerr << sec_err << '\n';
                }
                return false;
            }
        } else if (flag == "--ca-cert") {
            if (!require_value(argc, argv, i, args.ca_cert)) return false;
        } else if (flag == "--node-cert") {
            if (!require_value(argc, argv, i, args.node_cert)) return false;
        } else if (flag == "--node-key") {
            if (!require_value(argc, argv, i, args.node_key)) return false;
        } else if (flag == "--expected-prev-spiffe") {
            if (!require_value(argc, argv, i, args.expected_prev_spiffe)) return false;
        } else if (flag == "--expected-next-spiffe") {
            if (!require_value(argc, argv, i, args.expected_next_spiffe)) return false;
        } else if (flag == "--pipeline-id") {
            if (!require_value(argc, argv, i, val) ||
                !parse_pipeline_id_hex32(val, args.pipeline_id)) {
                std::cerr << "Invalid --pipeline-id hex32 value: " << val << '\n';
                return false;
            }
        } else if (flag == "--generation") {
            if (!require_value(argc, argv, i, val) || !parse_u64(val, args.generation)) {
                std::cerr << "Invalid --generation value: " << val << '\n';
                return false;
            }
        } else if (flag == "--stage-index") {
            if (!require_value(argc, argv, i, val) || !parse_u8(val, args.stage_index)) {
                std::cerr << "Invalid --stage-index value: " << val << '\n';
                return false;
            }
        } else {
            std::cerr << "Unknown flag: " << flag << '\n';
            return false;
        }
    }
    return true;
}

uint32_t current_pid_u32() noexcept {
#ifdef _WIN32
    return static_cast<uint32_t>(_getpid());
#else
    return static_cast<uint32_t>(getpid());
#endif
}

uint64_t unix_now_ms() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

uint64_t session_id_to_u64(const std::string& session_id) noexcept {
    if (!session_id.empty()) {
        bool all_digits = true;
        for (char ch : session_id) {
            if (ch < '0' || ch > '9') {
                all_digits = false;
                break;
            }
        }
        if (all_digits) {
            char* end = nullptr;
            const unsigned long long v = std::strtoull(session_id.c_str(), &end, 10);
            if (end == session_id.c_str() + session_id.size()) {
                return static_cast<uint64_t>(v);
            }
        }
    }
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char ch : session_id) {
        hash ^= static_cast<uint64_t>(ch);
        hash *= 1099511628211ull;
    }
    return hash == 0ull ? 1ull : hash;
}

gpumesh::StageRole map_ipc_role(gpumesh::daemon::IpcStageRole role) noexcept {
    switch (role) {
        case gpumesh::daemon::IpcStageRole::FIRST:
            return gpumesh::StageRole::FIRST;
        case gpumesh::daemon::IpcStageRole::MIDDLE:
            return gpumesh::StageRole::MIDDLE;
        case gpumesh::daemon::IpcStageRole::LAST:
            return gpumesh::StageRole::LAST;
        case gpumesh::daemon::IpcStageRole::SINGLE:
        case gpumesh::daemon::IpcStageRole::UNSPECIFIED:
            return gpumesh::StageRole::SINGLE;
    }
    return gpumesh::StageRole::SINGLE;
}

gpumesh::daemon::IpcFinishReason map_finish_reason(
    bool is_final,
    gpumesh::ExecutionStatus status) noexcept {
    if (!is_final && status == gpumesh::ExecutionStatus::OK) {
        return gpumesh::daemon::IpcFinishReason::NONE;
    }
    switch (status) {
        case gpumesh::ExecutionStatus::OK:
            return gpumesh::daemon::IpcFinishReason::NONE;
        case gpumesh::ExecutionStatus::STOP_EOS:
            return gpumesh::daemon::IpcFinishReason::STOP_EOS;
        case gpumesh::ExecutionStatus::STOP_MAX_TOKENS:
            return gpumesh::daemon::IpcFinishReason::STOP_MAX_TOKENS;
        case gpumesh::ExecutionStatus::ERROR:
            return gpumesh::daemon::IpcFinishReason::FINISH_ERROR;
    }
    return gpumesh::daemon::IpcFinishReason::NONE;
}

struct ActiveTurnContext {
    std::string session_id{};
    std::string turn_id{};
    uint64_t pipeline_generation_id = 0u;
    uint32_t next_token_index = 1u;
    uint32_t start_sequence_pos = 0u;
    uint32_t prompt_len = 0u;
    uint32_t emitted_tokens = 0u;
    bool result_sent = false;
    bool cancelled = false;
};

int run_daemon_ipc_mode(const CliArgs& args) {
    gpumesh::daemon::LaunchToken token{};
    std::string err;
    if (!gpumesh::daemon::read_launch_token_from_stdin(token, err)) {
        std::cerr << "Failed to read launch token from stdin: " << err << '\n';
        return 1;
    }

    gpumesh::daemon::LocalIpcClient ipc_client;
    if (!ipc_client.connect(args.daemon_ipc_path, err)) {
        std::cerr << "Failed to connect to daemon IPC at " << args.daemon_ipc_path
                  << ": " << err << '\n';
        return 1;
    }

    if (!ipc_client.send_hello(token, current_pid_u32(), err)) {
        std::cerr << "Failed to send Hello: " << err << '\n';
        return 1;
    }

    std::atomic<bool> stop_ipc{false};
    std::atomic<uint32_t> queue_depth{0u};
    std::atomic<uint64_t> kv_used_bytes{0u};
    std::atomic<uint64_t> progress_counter{0u};

    std::thread health_thread([&]() {
        uint64_t seq = 0u;
        while (!stop_ipc.load(std::memory_order_acquire) &&
               !g_stop_requested.load(std::memory_order_acquire) &&
               ipc_client.is_connected()) {
            gpumesh::daemon::Health h{};
            h.seq = ++seq;
            h.queue_depth = queue_depth.load(std::memory_order_acquire);
            h.kv_used_bytes = kv_used_bytes.load(std::memory_order_acquire);
            h.progress_counter = progress_counter.load(std::memory_order_acquire);
            std::string h_err;
            if (!ipc_client.connection().send_payload(h, h_err)) {
                break;
            }
            for (int i = 0; i < 10; ++i) {
                if (stop_ipc.load(std::memory_order_acquire) ||
                    g_stop_requested.load(std::memory_order_acquire)) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds{20});
            }
        }
    });

    std::mutex runtime_mutex;
    std::shared_ptr<gpumesh::MockComputeBackend> backend;
    std::unique_ptr<gpumesh::WorkerNode> node;
    std::unordered_map<std::string, gpumesh::daemon::AllocateSession> reserved_sessions;
    std::unordered_map<uint64_t, ActiveTurnContext> active_turns;
    std::thread active_turn_thread;

    auto join_active_turn = [&]() {
        if (active_turn_thread.joinable()) {
            active_turn_thread.join();
        }
    };

    while (!stop_ipc.load(std::memory_order_acquire) &&
           !g_stop_requested.load(std::memory_order_acquire)) {
        gpumesh::daemon::IpcMessage msg{};
        std::string recv_err;
        if (!ipc_client.recv_message(msg, recv_err, 50)) {
            if (recv_err == "IPC read timed out") {
                continue;
            }
            break;
        }

        if (const auto* load = std::get_if<gpumesh::daemon::LoadShard>(&msg.payload)) {
            join_active_turn();
            {
                std::lock_guard<std::mutex> lock(runtime_mutex);
                if (node) {
                    node->stop();
                    node.reset();
                }
                backend.reset();
                reserved_sessions.clear();
                active_turns.clear();
            }

            gpumesh::MockBackendConfig backend_cfg{};
            backend_cfg.hidden_size = args.hidden_size;
            backend_cfg.prefill_latency_ms = args.latency_ms;
            backend_cfg.decode_latency_ms = args.latency_ms;
            backend_cfg.fixed_token_sequence = args.fixed_tokens;
            backend_cfg.fail_on_step = args.fail_on_step;
            auto new_backend = std::make_shared<gpumesh::MockComputeBackend>(backend_cfg);

            gpumesh::WorkerNodeConfig node_cfg{};
            node_cfg.worker_id = load->stage.worker_id.empty() ? args.id : load->stage.worker_id;
            node_cfg.role = map_ipc_role(load->stage.stage_role);
            node_cfg.bind_host = args.host;
            node_cfg.listen_port = static_cast<uint16_t>(load->transport_configuration.data_port_min);
            node_cfg.next_host = load->stage.downstream_peer.host;
            node_cfg.next_port = static_cast<uint16_t>(load->stage.downstream_peer.port);
            node_cfg.shard.model_id = load->stage.artifact_manifest_hash.empty()
                ? "mock-model"
                : load->stage.artifact_manifest_hash;
            node_cfg.shard.model_version = "v1";
            node_cfg.shard.start_layer = load->stage.layer_start;
            node_cfg.shard.end_layer = load->stage.layer_end;
            node_cfg.shard.role = node_cfg.role;
            node_cfg.default_session_config.stop.max_tokens = args.max_tokens;
            node_cfg.default_session_config.stop.eos_token_ids = args.eos_tokens;

            node_cfg.on_token_event = [&](uint64_t sid,
                                          uint32_t /*sequence_pos*/,
                                          int32_t token_id,
                                          bool is_final,
                                          gpumesh::ExecutionStatus status) {
                gpumesh::daemon::TokenEvent ev{};
                bool should_send = false;
                {
                    std::lock_guard<std::mutex> lock(runtime_mutex);
                    auto it = active_turns.find(sid);
                    if (it != active_turns.end() && !it->second.cancelled) {
                        ev.session_id = it->second.session_id;
                        ev.turn_id = it->second.turn_id;
                        ev.pipeline_generation_id = it->second.pipeline_generation_id;
                        ev.token_index = it->second.next_token_index++;
                        ev.token_id = token_id;
                        ev.finish_reason = map_finish_reason(is_final, status);
                        ev.timestamp_unix_ms = unix_now_ms();
                        ++it->second.emitted_tokens;
                        should_send = true;
                    }
                }
                if (should_send) {
                    progress_counter.fetch_add(1u, std::memory_order_relaxed);
                    std::string send_err;
                    (void)ipc_client.connection().send_payload(ev, send_err, ev.timestamp_unix_ms);
                }
            };

            node_cfg.on_session_finished = [&](uint64_t sid,
                                               gpumesh::ExecutionStatus status,
                                               const std::string& error_msg) {
                gpumesh::daemon::SessionResult res{};
                bool should_send = false;
                {
                    std::lock_guard<std::mutex> lock(runtime_mutex);
                    auto it = active_turns.find(sid);
                    if (it != active_turns.end() && !it->second.result_sent) {
                        it->second.result_sent = true;
                        res.session_id = it->second.session_id;
                        res.pipeline_generation_id = it->second.pipeline_generation_id;
                        res.success = (status != gpumesh::ExecutionStatus::ERROR);
                        uint32_t n_past = it->second.start_sequence_pos +
                                          it->second.prompt_len +
                                          it->second.emitted_tokens;
                        if (new_backend) {
                            const auto pos_opt = new_backend->session_sequence_pos(std::to_string(sid));
                            if (pos_opt.has_value()) {
                                n_past = *pos_opt;
                            }
                        }
                        res.n_past = n_past;
                        if (!res.success) {
                            res.error.code = "EXECUTION_ERROR";
                            res.error.message = error_msg;
                        }
                        should_send = true;
                    }
                }
                if (should_send) {
                    const uint32_t prev = queue_depth.load(std::memory_order_acquire);
                    if (prev > 0u) {
                        queue_depth.fetch_sub(1u, std::memory_order_release);
                    }
                    std::string send_err;
                    (void)ipc_client.connection().send_payload(res, send_err);
                }
            };

            auto new_node = std::make_unique<gpumesh::WorkerNode>(std::move(node_cfg), new_backend);
            const bool started = new_node->start();

            gpumesh::daemon::LoadResult load_res{};
            load_res.command_id = load->command_id;
            load_res.pipeline_id = load->pipeline_id;
            load_res.pipeline_generation_id = load->pipeline_generation_id;
            load_res.success = started;
            load_res.kv_capacity_bytes = started ? (64ull * 1024ull * 1024ull) : 0ull;
            if (started) {
                std::lock_guard<std::mutex> lock(runtime_mutex);
                backend = std::move(new_backend);
                node = std::move(new_node);
            } else {
                load_res.error.code = "LOAD_FAILED";
                load_res.error.message = "WorkerNode::start() failed";
            }

            std::string send_err;
            (void)ipc_client.connection().send_payload(load_res, send_err);
        } else if (const auto* res_cmd = std::get_if<gpumesh::daemon::ReserveSession>(&msg.payload)) {
            gpumesh::daemon::SessionResult sr{};
            sr.command_id = res_cmd->command_id;
            sr.session_id = res_cmd->allocation.session_id;
            sr.pipeline_generation_id = res_cmd->allocation.pipeline_generation_id;
            {
                std::lock_guard<std::mutex> lock(runtime_mutex);
                if (!node) {
                    sr.success = false;
                    sr.error.code = "NO_SHARD_LOADED";
                    sr.error.message = "No shard is loaded on worker";
                } else {
                    if (res_cmd->allocation.phase == gpumesh::daemon::IpcAllocatePhase::ABORT) {
                        reserved_sessions.erase(res_cmd->allocation.session_id);
                    } else {
                        reserved_sessions[res_cmd->allocation.session_id] = res_cmd->allocation;
                    }
                    sr.success = true;
                    sr.n_past = 0u;
                }
            }
            std::string send_err;
            (void)ipc_client.connection().send_payload(sr, send_err);
        } else if (const auto* submit = std::get_if<gpumesh::daemon::SubmitTurn>(&msg.payload)) {
            join_active_turn();
            const uint64_t numeric_sid = session_id_to_u64(submit->session_id);
            gpumesh::SessionConfig sess_cfg{};
            {
                std::lock_guard<std::mutex> lock(runtime_mutex);
                auto rit = reserved_sessions.find(submit->session_id);
                if (rit != reserved_sessions.end() && rit->second.n_ctx > 0u) {
                    sess_cfg.context_length = rit->second.n_ctx;
                }
                sess_cfg.sampling.temperature = submit->sampling_config.temperature;
                sess_cfg.sampling.top_p = submit->sampling_config.top_p;
                sess_cfg.sampling.top_k = submit->sampling_config.top_k;
                sess_cfg.sampling.seed = submit->sampling_config.seed;
                sess_cfg.sampling.repeat_penalty = submit->sampling_config.repeat_penalty;
                sess_cfg.stop.max_tokens = submit->stop_config.max_tokens > 0
                    ? static_cast<uint32_t>(submit->stop_config.max_tokens)
                    : args.max_tokens;
                sess_cfg.stop.eos_token_ids = submit->stop_config.eos_token_ids;

                ActiveTurnContext ctx{};
                ctx.session_id = submit->session_id;
                ctx.turn_id = submit->turn_id;
                ctx.pipeline_generation_id = submit->pipeline_generation_id;
                ctx.next_token_index = submit->first_token_index > 0u
                    ? submit->first_token_index
                    : 1u;
                ctx.start_sequence_pos = submit->start_sequence_pos;
                ctx.prompt_len = static_cast<uint32_t>(submit->input_token_ids.size());
                active_turns[numeric_sid] = std::move(ctx);
            }

            gpumesh::daemon::SubmitTurn turn_copy = *submit;
            active_turn_thread = std::thread([&, numeric_sid, turn_copy, sess_cfg]() {
                queue_depth.fetch_add(1u, std::memory_order_release);
                progress_counter.fetch_add(1u, std::memory_order_relaxed);
                gpumesh::WorkerNode* raw_node = nullptr;
                {
                    std::lock_guard<std::mutex> lock(runtime_mutex);
                    raw_node = node.get();
                }

                bool launched_ok = false;
                if (raw_node != nullptr) {
                    launched_ok = raw_node->run_session_prompt(
                        numeric_sid, turn_copy.input_token_ids, sess_cfg);
                }

                if (!launched_ok) {
                    gpumesh::daemon::SessionResult sr{};
                    bool need_send = false;
                    {
                        std::lock_guard<std::mutex> lock(runtime_mutex);
                        auto it = active_turns.find(numeric_sid);
                        if (it != active_turns.end() && !it->second.result_sent) {
                            it->second.result_sent = true;
                            sr.session_id = turn_copy.session_id;
                            sr.pipeline_generation_id = turn_copy.pipeline_generation_id;
                            sr.success = false;
                            sr.error.code = raw_node == nullptr ? "NO_SHARD_LOADED" : "SUBMIT_FAILED";
                            sr.error.message = raw_node == nullptr
                                ? "No shard loaded"
                                : "WorkerNode::run_session_prompt failed";
                            need_send = true;
                        }
                    }
                    if (need_send) {
                        const uint32_t prev = queue_depth.load(std::memory_order_acquire);
                        if (prev > 0u) {
                            queue_depth.fetch_sub(1u, std::memory_order_release);
                        }
                        std::string send_err;
                        (void)ipc_client.connection().send_payload(sr, send_err);
                    }
                }
            });
        } else if (const auto* cancel = std::get_if<gpumesh::daemon::CancelSession>(&msg.payload)) {
            const uint64_t numeric_sid = session_id_to_u64(cancel->session_id);
            gpumesh::daemon::SessionResult sr{};
            sr.session_id = cancel->session_id;
            sr.pipeline_generation_id = cancel->pipeline_generation_id;
            sr.success = true;
            {
                std::lock_guard<std::mutex> lock(runtime_mutex);
                auto it = active_turns.find(numeric_sid);
                if (it != active_turns.end()) {
                    it->second.cancelled = true;
                }
                if (backend) {
                    sr.n_past = backend->session_sequence_pos(std::to_string(numeric_sid)).value_or(0u);
                }
            }
            std::string send_err;
            (void)ipc_client.connection().send_payload(sr, send_err);
        } else if (const auto* evict = std::get_if<gpumesh::daemon::EvictSession>(&msg.payload)) {
            const uint64_t numeric_sid = session_id_to_u64(evict->session_id);
            {
                std::lock_guard<std::mutex> lock(runtime_mutex);
                reserved_sessions.erase(evict->session_id);
                active_turns.erase(numeric_sid);
                if (backend) {
                    backend->evict_session(std::to_string(numeric_sid));
                }
            }
            gpumesh::daemon::SessionResult sr{};
            sr.session_id = evict->session_id;
            sr.pipeline_generation_id = evict->pipeline_generation_id;
            sr.success = true;
            sr.n_past = 0u;
            std::string send_err;
            (void)ipc_client.connection().send_payload(sr, send_err);
        } else if (std::get_if<gpumesh::daemon::Shutdown>(&msg.payload) != nullptr) {
            break;
        }
    }

    stop_ipc.store(true, std::memory_order_release);
    join_active_turn();
    {
        std::lock_guard<std::mutex> lock(runtime_mutex);
        if (node) {
            node->stop();
            node.reset();
        }
        backend.reset();
    }
    ipc_client.close();
    if (health_thread.joinable()) {
        health_thread.join();
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    CliArgs args{};
    if (!parse_args(argc, argv, args)) {
        return 2;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (!args.daemon_ipc_path.empty()) {
        return run_daemon_ipc_mode(args);
    }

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
    node_cfg.security_mode = args.security_mode;
    if (args.security_mode == gpumesh::DataPlaneSecurityMode::MTLS) {
        node_cfg.mtls.server_tls.ca_cert_pem_path = args.ca_cert;
        node_cfg.mtls.server_tls.node_cert_pem_path = args.node_cert;
        node_cfg.mtls.server_tls.node_key_pem_path = args.node_key;
        node_cfg.mtls.client_tls.ca_cert_pem_path = args.ca_cert;
        node_cfg.mtls.client_tls.node_cert_pem_path = args.node_cert;
        node_cfg.mtls.client_tls.node_key_pem_path = args.node_key;
        node_cfg.mtls.expected_prev_spiffe_id = args.expected_prev_spiffe;
        node_cfg.mtls.expected_next_spiffe_id = args.expected_next_spiffe;
        node_cfg.mtls.pipeline_id = args.pipeline_id;
        node_cfg.mtls.pipeline_generation_id = args.generation;
        node_cfg.mtls.stage_index = args.stage_index;
    }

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
