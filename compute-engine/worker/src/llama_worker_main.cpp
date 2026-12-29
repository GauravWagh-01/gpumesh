// Standalone GPUmesh worker process backed by the live llama.cpp adapter.
// Built only when GPUMESH_ENABLE_LLAMA_CPP=ON.
//
// Reports the same line protocol on stdout as gpumesh_mock_worker.exe:
//   READY id=<id> role=<role> port=<p2p-port>
//   TOKEN session=<id> pos=<n> token=<id> final=<0|1> status=<OK|STOP_EOS|STOP_MAX_TOKENS|ERROR>
//   DONE session=<id> status=<status> error=<message>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "gpumesh/llama_cpp_backend.hpp"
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

bool parse_f32(const std::string& raw, float& out) {
    if (raw.empty()) {
        return false;
    }
    char* end = nullptr;
    const float val = std::strtof(raw.c_str(), &end);
    if (end == raw.c_str() || *end != '\0') {
        return false;
    }
    out = val;
    return true;
}

bool parse_i32_csv(const std::string& csv, std::vector<int32_t>& out) {
    out.clear();
    if (csv.empty()) {
        return true;
    }
    std::string item;
    std::size_t start = 0;
    while (start <= csv.size()) {
        const std::size_t comma = csv.find(',', start);
        item = csv.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
        if (!item.empty()) {
            int32_t value = 0;
            if (!parse_i32(item, value)) {
                return false;
            }
            out.push_back(value);
        }
        if (comma == std::string::npos) {
            break;
        }
        start = comma + 1;
    }
    return true;
}

struct CliArgs {
    std::string id = "llama-worker";
    gpumesh::StageRole role = gpumesh::StageRole::SINGLE;
    std::string host = "127.0.0.1";
    uint16_t port = 0;
    std::string next_host{};
    uint16_t next_port = 0;
    int32_t start_layer = 0;
    int32_t end_layer = 15;
    uint32_t max_tokens = 16;
    uint32_t context_length = 512;
    int32_t threads = 4;
    int32_t gpu_layers = 0;
    int32_t main_gpu = -1;
    std::string gpu_backend = "auto";
    float temperature = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    float repeat_penalty = 1.0f;
    uint64_t seed = 0;
    std::vector<int32_t> eos_tokens{};
    std::vector<int32_t> prompt_tokens{};
    uint64_t session_id = 1;
    std::string model_path{};
    std::string shard_dir{};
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
        } else if (flag == "--max-tokens") {
            if (!require_value(argc, argv, i, val) || !parse_u32(val, args.max_tokens)) {
                std::cerr << "Invalid --max-tokens value: " << val << '\n';
                return false;
            }
        } else if (flag == "--context-length") {
            if (!require_value(argc, argv, i, val) || !parse_u32(val, args.context_length)) {
                std::cerr << "Invalid --context-length value: " << val << '\n';
                return false;
            }
        } else if (flag == "--threads") {
            if (!require_value(argc, argv, i, val) || !parse_i32(val, args.threads)) {
                std::cerr << "Invalid --threads value: " << val << '\n';
                return false;
            }
        } else if (flag == "--gpu-layers") {
            if (!require_value(argc, argv, i, val) || !parse_i32(val, args.gpu_layers)) {
                std::cerr << "Invalid --gpu-layers value: " << val << '\n';
                return false;
            }
        } else if (flag == "--main-gpu") {
            if (!require_value(argc, argv, i, val) || !parse_i32(val, args.main_gpu)) {
                std::cerr << "Invalid --main-gpu value: " << val << '\n';
                return false;
            }
        } else if (flag == "--gpu-backend") {
            if (!require_value(argc, argv, i, args.gpu_backend)) return false;
            for (char& ch : args.gpu_backend) {
                if (ch >= 'A' && ch <= 'Z') {
                    ch = static_cast<char>(ch - 'A' + 'a');
                }
            }
            if (args.gpu_backend != "auto" &&
                args.gpu_backend != "cpu" &&
                args.gpu_backend != "cuda" &&
                args.gpu_backend != "vulkan") {
                std::cerr << "Invalid --gpu-backend value: " << args.gpu_backend << '\n';
                return false;
            }
        } else if (flag == "--temperature") {
            if (!require_value(argc, argv, i, val) || !parse_f32(val, args.temperature)) {
                std::cerr << "Invalid --temperature value: " << val << '\n';
                return false;
            }
        } else if (flag == "--top-p") {
            if (!require_value(argc, argv, i, val) || !parse_f32(val, args.top_p)) {
                std::cerr << "Invalid --top-p value: " << val << '\n';
                return false;
            }
        } else if (flag == "--top-k") {
            if (!require_value(argc, argv, i, val) || !parse_i32(val, args.top_k)) {
                std::cerr << "Invalid --top-k value: " << val << '\n';
                return false;
            }
        } else if (flag == "--repeat-penalty") {
            if (!require_value(argc, argv, i, val) || !parse_f32(val, args.repeat_penalty)) {
                std::cerr << "Invalid --repeat-penalty value: " << val << '\n';
                return false;
            }
        } else if (flag == "--seed") {
            if (!require_value(argc, argv, i, val) || !parse_u64(val, args.seed)) {
                std::cerr << "Invalid --seed value: " << val << '\n';
                return false;
            }
        } else if (flag == "--eos-token") {
            int32_t eos = 0;
            if (!require_value(argc, argv, i, val) || !parse_i32(val, eos)) {
                std::cerr << "Invalid --eos-token value: " << val << '\n';
                return false;
            }
            args.eos_tokens.push_back(eos);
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
        } else if (flag == "--model") {
            if (!require_value(argc, argv, i, args.model_path)) return false;
        } else if (flag == "--shard-dir") {
            if (!require_value(argc, argv, i, args.shard_dir)) return false;
        } else if (flag == "--auto-exit-after-session") {
            args.auto_exit_after_session = true;
        } else {
            std::cerr << "Unknown flag: " << flag << '\n';
            return false;
        }
    }
    if (args.model_path.empty()) {
        std::cerr << "Missing required flag: --model\n";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    CliArgs args{};
    if (!parse_args(argc, argv, args)) {
        return 2;
    }
    if (!gpumesh::LlamaCppBackend::is_enabled()) {
        std::cerr << "gpumesh_llama_worker was built without GPUMESH_ENABLE_LLAMA_CPP\n";
        return 1;
    }

    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    if (args.shard_dir.empty()) {
        args.shard_dir = (std::filesystem::temp_directory_path()
                          / ("gpumesh_shard_" + args.id)).string();
    }
    std::error_code ec;
    std::filesystem::create_directories(args.shard_dir, ec);

    auto backend = std::make_shared<gpumesh::LlamaCppBackend>();
    backend->set_source_gguf_path(args.model_path);
    backend->set_shard_output_dir(args.shard_dir);
    backend->set_threads(args.threads);

    // Pin the selected Vulkan GPU BEFORE llama_backend_init() / capability probing
    // so multi-GPU systems (e.g. GPU0=Intel iGPU, GPU1=NVIDIA GTX 1650) expose only
    // the chosen physical device as Vulkan0 instead of failing on main_gpu > 0.
#ifdef GPUMESH_ENABLE_VULKAN
    if (args.gpu_backend != "cpu" && args.gpu_backend != "cuda" && args.main_gpu >= 0) {
        const std::string visible_idx = std::to_string(args.main_gpu);
#ifdef _WIN32
        _putenv_s("GGML_VK_VISIBLE_DEVICES", visible_idx.c_str());
#else
        setenv("GGML_VK_VISIBLE_DEVICES", visible_idx.c_str(), 1);
#endif
    }
#endif

    const gpumesh::GpuBackendCapabilities caps = backend->capabilities();
    gpumesh::GpuBackendType selected_backend = gpumesh::GpuBackendType::CPU;
    if (args.gpu_backend == "cpu") {
        selected_backend = gpumesh::GpuBackendType::CPU;
    } else if (args.gpu_backend == "cuda") {
        if (caps.cuda_compiled) {
            selected_backend = gpumesh::GpuBackendType::CUDA;
        } else {
            std::cerr << "WARN requested --gpu-backend cuda, but worker was built without CUDA; falling back to CPU\n";
            selected_backend = gpumesh::GpuBackendType::CPU;
        }
    } else if (args.gpu_backend == "vulkan") {
        if (caps.vulkan_compiled) {
            selected_backend = gpumesh::GpuBackendType::VULKAN;
        } else {
            std::cerr << "WARN requested --gpu-backend vulkan, but worker was built without Vulkan; falling back to CPU\n";
            selected_backend = gpumesh::GpuBackendType::CPU;
        }
    } else {
        selected_backend = caps.active_backend;
#ifdef GPUMESH_ENABLE_VULKAN
        if (selected_backend == gpumesh::GpuBackendType::CPU && caps.vulkan_compiled) {
            selected_backend = gpumesh::GpuBackendType::VULKAN;
        }
#endif
    }

    int32_t effective_main_gpu = args.main_gpu >= 0 ? args.main_gpu : 0;
#ifdef GPUMESH_ENABLE_VULKAN
    if (selected_backend == gpumesh::GpuBackendType::VULKAN && args.main_gpu >= 0) {
        effective_main_gpu = 0;
    }
#endif

    const int32_t effective_gpu_layers =
        selected_backend == gpumesh::GpuBackendType::CPU ? 0 : args.gpu_layers;
    backend->set_gpu_backend(selected_backend);
    backend->set_main_gpu(effective_main_gpu);
    backend->set_gpu_layers(effective_gpu_layers);

    const char* backend_name = selected_backend == gpumesh::GpuBackendType::CUDA
        ? "cuda"
        : (selected_backend == gpumesh::GpuBackendType::VULKAN ? "vulkan" : "cpu");
    std::cerr << "INFO gpu_backend=" << backend_name
              << " main_gpu=" << effective_main_gpu
              << " requested_main_gpu=" << args.main_gpu
              << " gpu_layers=" << effective_gpu_layers
              << " requested_backend=" << args.gpu_backend
              << '\n' << std::flush;

    gpumesh::SessionConfig session_cfg{};
    session_cfg.context_length = args.context_length;
    session_cfg.batch_size = 64u;
    session_cfg.sampling.temperature = args.temperature;
    session_cfg.sampling.top_p = args.top_p;
    session_cfg.sampling.top_k = args.top_k;
    session_cfg.sampling.repeat_penalty = args.repeat_penalty;
    session_cfg.sampling.seed = args.seed;
    session_cfg.stop.max_tokens = args.max_tokens;
    session_cfg.stop.eos_token_ids = args.eos_tokens;

    gpumesh::WorkerNodeConfig node_cfg{};
    node_cfg.worker_id = args.id;
    node_cfg.role = args.role;
    node_cfg.bind_host = args.host;
    node_cfg.listen_port = args.port;
    node_cfg.next_host = args.next_host;
    node_cfg.next_port = args.next_port;
    node_cfg.shard.model_id = "llama-3.2-1b-instruct";
    node_cfg.shard.model_version = "1";
    node_cfg.shard.start_layer =
        static_cast<uint32_t>(args.start_layer < 0 ? 0 : args.start_layer);
    node_cfg.shard.end_layer =
        static_cast<uint32_t>(args.end_layer < 0 ? 0 : args.end_layer);
    node_cfg.shard.role = args.role;
    node_cfg.default_session_config = session_cfg;
    node_cfg.socket_timeout_ms = 120000u;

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
        std::cerr << "Failed to start llama WorkerNode id=" << args.id << '\n';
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
        const bool ok = node.run_session_prompt(args.session_id, args.prompt_tokens, session_cfg);
        if (!ok) {
            std::cerr << "Prompt execution failed to start for id=" << args.id << '\n';
        }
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
