#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "gpumesh/gpu_capabilities.hpp"
#include "gpumesh/llama_cpp_backend.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_probe_capabilities() {
    const gpumesh::GpuBackendCapabilities caps = gpumesh::probe_gpu_backend_capabilities();
#if !defined(GPUMESH_ENABLE_CUDA) && !defined(GPUMESH_ENABLE_VULKAN) && \
    !defined(GGML_USE_CUDA) && !defined(GGML_USE_VULKAN)
    CHECK(!caps.cuda_compiled);
    CHECK(!caps.vulkan_compiled);
    CHECK(!caps.gpu_offload_supported);
    CHECK(caps.active_backend == gpumesh::GpuBackendType::CPU);
    CHECK(caps.vram_total_bytes == 0u);
    CHECK(caps.vram_free_bytes == 0u);
    CHECK(caps.device_name == "CPU");
#else
    // Dynamic runtime probing must never crash. Either a concrete device is discovered with
    // sane VRAM figures, or the probe falls back cleanly to CPU-only.
    if (caps.active_backend == gpumesh::GpuBackendType::CUDA) {
        CHECK(caps.cuda_compiled);
        CHECK(caps.vram_total_bytes > 0u);
        CHECK(caps.vram_free_bytes <= caps.vram_total_bytes);
        CHECK(caps.gpu_offload_supported);
        CHECK(!caps.device_name.empty());
        CHECK(caps.device_name != "CPU");
    } else if (caps.active_backend == gpumesh::GpuBackendType::VULKAN) {
        CHECK(caps.vulkan_compiled);
        CHECK(caps.vram_total_bytes > 0u);
        CHECK(caps.vram_free_bytes <= caps.vram_total_bytes);
        CHECK(caps.gpu_offload_supported);
        CHECK(!caps.device_name.empty());
        CHECK(caps.device_name != "CPU");
    } else {
        CHECK(caps.active_backend == gpumesh::GpuBackendType::CPU);
        CHECK(caps.vram_total_bytes == 0u);
        CHECK(caps.vram_free_bytes == 0u);
        CHECK(caps.device_name == "CPU");
    }
#endif
}

void test_kv_bytes_per_token_gqa() {
    // Llama-3 8B style: 32 layers, 8 KV heads, 128 head_dim, FP16 (2 bytes)
    CHECK(gpumesh::compute_kv_bytes_per_token(32u, 8u, 128u, 2u) ==
          2ULL * 32ULL * 8ULL * 128ULL * 2ULL);

    // Llama-3.2 1B style (§9.1): 16 layers, 8 KV heads, 64 head_dim, FP16 (2 bytes) = 32 KiB
    CHECK(gpumesh::compute_kv_bytes_per_token(16u, 8u, 64u, 2u) == 32ULL * 1024ULL);

    // Mistral 7B FP8 KV: 32 layers, 8 KV heads, 128 head_dim, FP8 (1 byte)
    CHECK(gpumesh::compute_kv_bytes_per_token(32u, 8u, 128u, 1u) ==
          2ULL * 32ULL * 8ULL * 128ULL * 1ULL);

    // Qwen2 7B Q8_0 KV: 28 layers, 4 KV heads, 128 head_dim, Q8_0 (1 byte)
    CHECK(gpumesh::compute_kv_bytes_per_token(28u, 4u, 128u, 1u) ==
          2ULL * 28ULL * 4ULL * 128ULL * 1ULL);

    // Zero parameter guards
    CHECK(gpumesh::compute_kv_bytes_per_token(0u, 8u, 128u, 2u) == 0u);
    CHECK(gpumesh::compute_kv_bytes_per_token(32u, 0u, 128u, 2u) == 0u);
    CHECK(gpumesh::compute_kv_bytes_per_token(32u, 8u, 0u, 2u) == 0u);
    CHECK(gpumesh::compute_kv_bytes_per_token(32u, 8u, 128u, 0u) == 0u);
}

void test_plan_partial_gpu_offload() {
    constexpr uint64_t kMb = 1024ULL * 1024ULL;
    constexpr uint64_t kBytesPerLayer = 250ULL * kMb;
    constexpr uint64_t kKvReserve = 1000ULL * kMb;

    // 1. CUDA partial offload: 8000 MB free, 10% margin -> 7200 - 1000 = 6200 MB usable -> 24/32 layers
    {
        const auto plan = gpumesh::plan_partial_gpu_offload(
            gpumesh::GpuBackendType::CUDA, 8000ULL * kMb, 10u, 32u, kBytesPerLayer, kKvReserve);
        CHECK(plan.assigned_layers == 32u);
        CHECK(plan.gpu_offload_layers == 24u);
        CHECK(plan.cpu_fallback_layers == 8u);
        CHECK(plan.estimated_vram_used_bytes == 24ULL * kBytesPerLayer + kKvReserve);
    }

    // 2. VULKAN full shard fit: 20000 MB free, 10% margin -> clamped to assigned 28 layers
    {
        const auto plan = gpumesh::plan_partial_gpu_offload(
            gpumesh::GpuBackendType::VULKAN, 20000ULL * kMb, 10u, 28u, kBytesPerLayer, kKvReserve);
        CHECK(plan.assigned_layers == 28u);
        CHECK(plan.gpu_offload_layers == 28u);
        CHECK(plan.cpu_fallback_layers == 0u);
        CHECK(plan.estimated_vram_used_bytes == 28ULL * kBytesPerLayer + kKvReserve);
    }

    // 3. VULKAN severe VRAM pressure: 900 MB free, 10% margin -> 810 <= 1000 MB -> 0 GPU layers
    {
        const auto plan = gpumesh::plan_partial_gpu_offload(
            gpumesh::GpuBackendType::VULKAN, 900ULL * kMb, 10u, 16u, kBytesPerLayer, kKvReserve);
        CHECK(plan.assigned_layers == 16u);
        CHECK(plan.gpu_offload_layers == 0u);
        CHECK(plan.cpu_fallback_layers == 16u);
        CHECK(plan.estimated_vram_used_bytes == 0u);
    }

    // 4. CPU backend always offloads 0 layers regardless of free VRAM
    {
        const auto plan = gpumesh::plan_partial_gpu_offload(
            gpumesh::GpuBackendType::CPU, 64000ULL * kMb, 0u, 26u, kBytesPerLayer, kKvReserve);
        CHECK(plan.assigned_layers == 26u);
        CHECK(plan.gpu_offload_layers == 0u);
        CHECK(plan.cpu_fallback_layers == 26u);
        CHECK(plan.estimated_vram_used_bytes == 0u);
    }

    // 5. 100% safety margin leaves 0 usable VRAM
    {
        const auto plan = gpumesh::plan_partial_gpu_offload(
            gpumesh::GpuBackendType::CUDA, 16000ULL * kMb, 100u, 16u, kBytesPerLayer, kKvReserve);
        CHECK(plan.gpu_offload_layers == 0u);
        CHECK(plan.cpu_fallback_layers == 16u);
        CHECK(plan.estimated_vram_used_bytes == 0u);
    }
}

void test_measure_ms_per_layer_i() {
    constexpr uint64_t kMb = 1024ULL * 1024ULL;

    const auto zero = gpumesh::measure_ms_per_layer_i(
        gpumesh::GpuBackendType::CUDA, 0u, 64ULL * kMb, 100.0);
    CHECK(zero.layer_count == 0u);
    CHECK(zero.ms_per_layer.empty());
    CHECK(zero.avg_ms_per_layer == 0.0);

    const auto zero_bytes = gpumesh::measure_ms_per_layer_i(
        gpumesh::GpuBackendType::CPU, 4u, 0u, 0.0);
    CHECK(zero_bytes.ms_per_layer.size() == 4u);
    for (double v : zero_bytes.ms_per_layer) {
        CHECK(v == 0.0);
    }
    CHECK(zero_bytes.avg_ms_per_layer == 0.0);

    // Deterministic GPU profile: 64 MiB per layer at 100 GB/s -> 0.67108864 ms/layer.
    const auto gpu = gpumesh::measure_ms_per_layer_i(
        gpumesh::GpuBackendType::CUDA, 4u, 64ULL * kMb, 100.0);
    CHECK(gpu.backend == gpumesh::GpuBackendType::CUDA);
    CHECK(gpu.layer_count == 4u);
    CHECK(gpu.ms_per_layer.size() == 4u);
    const double expected = (65536.0 * 1024.0 / 100.0e9) * 1000.0;
    for (double v : gpu.ms_per_layer) {
        CHECK(std::isfinite(v));
        CHECK(v > 0.0);
        CHECK(std::abs(v - expected) < 1e-6);
    }
    CHECK(std::abs(gpu.avg_ms_per_layer - expected) < 1e-6);

    // Half the bandwidth doubles ms_per_layer_i.
    const auto half = gpumesh::measure_ms_per_layer_i(
        gpumesh::GpuBackendType::VULKAN, 2u, 64ULL * kMb, 50.0);
    CHECK(half.ms_per_layer.size() == 2u);
    CHECK(std::abs(half.ms_per_layer[0] - (2.0 * expected)) < 1e-6);

    // CPU path (no GPU bandwidth): bounded host memcpy probe gives positive, finite timings.
    const auto cpu = gpumesh::measure_ms_per_layer_i(
        gpumesh::GpuBackendType::CPU, 3u, 4ULL * kMb, 0.0);
    CHECK(cpu.backend == gpumesh::GpuBackendType::CPU);
    CHECK(cpu.layer_count == 3u);
    CHECK(cpu.ms_per_layer.size() == 3u);
    CHECK(cpu.avg_ms_per_layer > 0.0);
    CHECK(std::isfinite(cpu.avg_ms_per_layer));
    for (double v : cpu.ms_per_layer) {
        CHECK(v > 0.0);
        CHECK(std::isfinite(v));
    }

    // GPU backend with unknown runtime bandwidth also falls back to host-measured bandwidth.
    const auto gpu_fallback = gpumesh::measure_ms_per_layer_i(
        gpumesh::GpuBackendType::CUDA, 2u, 4ULL * kMb, 0.0);
    CHECK(gpu_fallback.ms_per_layer.size() == 2u);
    CHECK(gpu_fallback.avg_ms_per_layer > 0.0);
    CHECK(std::isfinite(gpu_fallback.avg_ms_per_layer));
}

void test_kv_budget_pressure_no_oom() {
    // Overflow-safe KV math: huge dimensions must not wrap into a small positive value.
    CHECK(gpumesh::compute_kv_bytes_per_token(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu) == 0u);
    const uint64_t per_token = gpumesh::compute_kv_bytes_per_token(16u, 8u, 64u, 2u);
    CHECK(per_token == 32ULL * 1024ULL);
    const uint64_t per_session = per_token * 4096u;  // 128 MiB full-context reservation
    CHECK(per_session == 128ULL * 1024ULL * 1024ULL);

    // Minimal admission controller mirroring Java KvAdmissionController rules.
    struct Reservation {
        uint64_t bytes;
        bool active;
        uint64_t last_ms;
    };
    std::map<std::string, Reservation> sessions;
    const uint64_t budget = 3u * per_session;
    auto reserved = [&]() {
        uint64_t sum = 0;
        for (const auto& entry : sessions) {
            sum += entry.second.bytes;
        }
        return sum;
    };
    auto admit = [&](const std::string& id,
                     uint64_t bytes,
                     uint64_t now,
                     std::vector<std::string>& evicted) -> bool {
        evicted.clear();
        uint64_t free_bytes = budget > reserved() ? (budget - reserved()) : 0u;
        if (free_bytes < bytes) {
            std::vector<std::pair<uint64_t, std::string>> idle;
            uint64_t idle_total = 0;
            for (const auto& entry : sessions) {
                if (!entry.second.active) {
                    idle.emplace_back(entry.second.last_ms, entry.first);
                    idle_total += entry.second.bytes;
                }
            }
            if (free_bytes + idle_total < bytes) {
                return false;
            }
            std::sort(idle.begin(), idle.end());
            for (const auto& item : idle) {
                if (free_bytes >= bytes) {
                    break;
                }
                free_bytes += sessions[item.second].bytes;
                evicted.push_back(item.second);
                sessions.erase(item.second);
            }
        }
        sessions[id] = Reservation{bytes, true, now};
        return true;
    };

    std::vector<std::string> evicted;
    CHECK(admit("s1", per_session, 100u, evicted));
    CHECK(admit("s2", per_session, 200u, evicted));
    CHECK(admit("s3", per_session, 300u, evicted));
    CHECK(reserved() == budget);

    // Active sessions fill the budget: a fourth must be rejected cleanly, with no eviction.
    CHECK(!admit("s4", per_session, 400u, evicted));
    CHECK(evicted.empty());
    CHECK(reserved() == budget);

    // Idle sessions are evicted oldest-first: s2 (350) before s1 (500); active s3 stays.
    sessions["s2"].active = false;
    sessions["s2"].last_ms = 350u;
    sessions["s1"].active = false;
    sessions["s1"].last_ms = 500u;
    CHECK(admit("s4", per_session, 600u, evicted));
    CHECK(evicted.size() == 1u);
    CHECK(evicted[0] == "s2");
    CHECK(reserved() == budget);
    CHECK(sessions.count("s1") == 1u);
    CHECK(sessions.count("s3") == 1u);
    CHECK(sessions.count("s4") == 1u);

    // Oversized request larger than the whole budget rejects without touching sessions.
    CHECK(!admit("s5", budget + per_session, 700u, evicted));
    CHECK(evicted.empty());
    CHECK(sessions.count("s1") == 1u);
    CHECK(reserved() == budget);
}

void test_llama_cpp_backend_offload_config() {
    gpumesh::LlamaCppBackend backend;
    CHECK(backend.gpu_backend() == gpumesh::GpuBackendType::CPU);
    CHECK(backend.gpu_layers() == 0);
    CHECK(backend.main_gpu() == 0);

    // CPU backend always yields 0 effective GPU layers even if gpu_layers is positive or negative.
    backend.set_gpu_layers(12);
    CHECK(backend.gpu_layers() == 12);
    CHECK(backend.effective_gpu_layers_for_shard(16u) == 0u);
    backend.set_gpu_layers(-1);
    CHECK(backend.effective_gpu_layers_for_shard(16u) == 0u);

    // CUDA backend clamps positive gpu_layers to [0, shard_layers].
    backend.set_gpu_backend(gpumesh::GpuBackendType::CUDA);
    CHECK(backend.gpu_backend() == gpumesh::GpuBackendType::CUDA);
    backend.set_gpu_layers(10);
    CHECK(backend.effective_gpu_layers_for_shard(16u) == 10u);
    CHECK(backend.effective_gpu_layers_for_shard(6u) == 6u);
    CHECK(backend.effective_gpu_layers_for_shard(0u) == 0u);

    // VULKAN backend with negative gpu_layers performs full shard offload.
    backend.set_gpu_backend(gpumesh::GpuBackendType::VULKAN);
    CHECK(backend.gpu_backend() == gpumesh::GpuBackendType::VULKAN);
    backend.set_gpu_layers(-1);
    CHECK(backend.effective_gpu_layers_for_shard(28u) == 28u);
    CHECK(backend.effective_gpu_layers_for_shard(0u) == 0u);

    backend.set_main_gpu(2);
    CHECK(backend.main_gpu() == 2);

    const auto caps = backend.capabilities();
    const auto probed = gpumesh::probe_gpu_backend_capabilities();
    CHECK(caps.active_backend == probed.active_backend);
    CHECK(caps.cuda_compiled == probed.cuda_compiled);
    CHECK(caps.vulkan_compiled == probed.vulkan_compiled);
    CHECK(caps.gpu_offload_supported == probed.gpu_offload_supported);
}

}  // namespace

int main() {
    test_probe_capabilities();
    test_kv_bytes_per_token_gqa();
    test_plan_partial_gpu_offload();
    test_measure_ms_per_layer_i();
    test_kv_budget_pressure_no_oom();
    test_llama_cpp_backend_offload_config();

    if (g_failures != 0) {
        std::cerr << g_failures << " test check(s) failed.\n";
        return 1;
    }
    std::cout << "All GPU capabilities and partial offload unit tests passed.\n";
    return 0;
}
