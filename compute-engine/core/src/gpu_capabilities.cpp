#include "gpumesh/gpu_capabilities.hpp"

#include <algorithm>
#include <limits>

#if defined(GPUMESH_ENABLE_LLAMA_CPP)
#if __has_include("llama.h")
#include "llama.h"
#define GPUMESH_GPU_CAPS_HAS_LLAMA_H 1
#endif
#endif

namespace gpumesh {
namespace {

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

uint64_t apply_safety_margin(uint64_t vram_free_bytes, uint32_t safety_margin_pct) noexcept {
    if (safety_margin_pct >= 100u) {
        return 0u;
    }
    const uint64_t keep_pct = static_cast<uint64_t>(100u - safety_margin_pct);
    // Exact integer floor(vram_free_bytes * keep_pct / 100) without uint64_t overflow.
    const uint64_t q = vram_free_bytes / 100u;
    const uint64_t r = vram_free_bytes % 100u;
    return q * keep_pct + (r * keep_pct) / 100u;
}

}  // namespace

GpuBackendCapabilities probe_gpu_backend_capabilities() {
    GpuBackendCapabilities caps{};

#ifdef GGML_USE_CUDA
    caps.cuda_compiled = true;
#endif
#ifdef GGML_USE_VULKAN
    caps.vulkan_compiled = true;
#endif

    bool runtime_offload = false;
#ifdef GPUMESH_GPU_CAPS_HAS_LLAMA_H
    runtime_offload = llama_supports_gpu_offload();
#endif

    caps.gpu_offload_supported = caps.cuda_compiled || caps.vulkan_compiled || runtime_offload;
    if (caps.cuda_compiled) {
        caps.active_backend = GpuBackendType::CUDA;
        caps.device_name = "CUDA";
    } else if (caps.vulkan_compiled) {
        caps.active_backend = GpuBackendType::VULKAN;
        caps.device_name = "Vulkan";
    } else {
        caps.active_backend = GpuBackendType::CPU;
        caps.device_name = "CPU";
    }
    return caps;
}

uint64_t compute_kv_bytes_per_token(uint32_t layers,
                                    uint32_t head_count_kv,
                                    uint32_t head_dim,
                                    uint32_t kv_element_bytes) noexcept {
    if (layers == 0u || head_count_kv == 0u || head_dim == 0u || kv_element_bytes == 0u) {
        return 0u;
    }
    uint64_t acc = 2u;
    if (!checked_mul_u64(acc, layers, acc) ||
        !checked_mul_u64(acc, head_count_kv, acc) ||
        !checked_mul_u64(acc, head_dim, acc) ||
        !checked_mul_u64(acc, kv_element_bytes, acc)) {
        return 0u;
    }
    return acc;
}

PartialOffloadResult plan_partial_gpu_offload(GpuBackendType backend,
                                              uint64_t vram_free_bytes,
                                              uint32_t safety_margin_pct,
                                              uint32_t assigned_layers,
                                              uint64_t bytes_per_layer,
                                              uint64_t kv_reserve_bytes) noexcept {
    PartialOffloadResult result{};
    result.assigned_layers = assigned_layers;

    if (backend == GpuBackendType::CPU || assigned_layers == 0u || bytes_per_layer == 0u) {
        result.gpu_offload_layers = 0u;
        result.cpu_fallback_layers = assigned_layers;
        result.estimated_vram_used_bytes = 0u;
        return result;
    }

    const uint64_t after_margin = apply_safety_margin(vram_free_bytes, safety_margin_pct);
    if (after_margin <= kv_reserve_bytes) {
        result.gpu_offload_layers = 0u;
        result.cpu_fallback_layers = assigned_layers;
        result.estimated_vram_used_bytes = 0u;
        return result;
    }

    const uint64_t usable_vram = after_margin - kv_reserve_bytes;
    const uint64_t fit_layers = usable_vram / bytes_per_layer;
    const uint32_t gpu_layers =
        static_cast<uint32_t>(std::min<uint64_t>(fit_layers, assigned_layers));
    const uint32_t cpu_layers = assigned_layers - gpu_layers;

    result.gpu_offload_layers = gpu_layers;
    result.cpu_fallback_layers = cpu_layers;
    result.estimated_vram_used_bytes =
        (gpu_layers == 0u)
            ? 0u
            : (static_cast<uint64_t>(gpu_layers) * bytes_per_layer + kv_reserve_bytes);
    return result;
}

}  // namespace gpumesh
