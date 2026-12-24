#include <cstdint>
#include <iostream>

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
#if defined(GGML_USE_CUDA)
    CHECK(caps.cuda_compiled);
    CHECK(caps.gpu_offload_supported);
    CHECK(caps.active_backend == gpumesh::GpuBackendType::CUDA);
#elif defined(GGML_USE_VULKAN)
    CHECK(caps.vulkan_compiled);
    CHECK(caps.gpu_offload_supported);
    CHECK(caps.active_backend == gpumesh::GpuBackendType::VULKAN);
#else
    CHECK(!caps.cuda_compiled);
    CHECK(!caps.vulkan_compiled);
    CHECK(!caps.gpu_offload_supported);
    CHECK(caps.active_backend == gpumesh::GpuBackendType::CPU);
    CHECK(caps.vram_total_bytes == 0u);
    CHECK(caps.vram_free_bytes == 0u);
    CHECK(caps.device_name == "CPU");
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
    test_llama_cpp_backend_offload_config();

    if (g_failures != 0) {
        std::cerr << g_failures << " test check(s) failed.\n";
        return 1;
    }
    std::cout << "All GPU capabilities and partial offload unit tests passed.\n";
    return 0;
}
