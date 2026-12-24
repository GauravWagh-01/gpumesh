#pragma once

#include <cstdint>
#include <string>

namespace gpumesh {

enum class GpuBackendType : uint8_t {
    CPU = 0,
    CUDA = 1,
    VULKAN = 2,
};

[[nodiscard]] inline constexpr const char* gpu_backend_type_to_string(
    GpuBackendType backend) noexcept {
    switch (backend) {
        case GpuBackendType::CPU:
            return "CPU";
        case GpuBackendType::CUDA:
            return "CUDA";
        case GpuBackendType::VULKAN:
            return "VULKAN";
    }
    return "UNKNOWN";
}

struct GpuBackendCapabilities {
    GpuBackendType active_backend = GpuBackendType::CPU;
    bool cuda_compiled = false;
    bool vulkan_compiled = false;
    bool gpu_offload_supported = false;
    uint64_t vram_total_bytes = 0;
    uint64_t vram_free_bytes = 0;
    std::string device_name{};
};

struct PartialOffloadResult {
    uint32_t assigned_layers = 0;
    uint32_t gpu_offload_layers = 0;
    uint32_t cpu_fallback_layers = 0;
    uint64_t estimated_vram_used_bytes = 0;
};

[[nodiscard]] GpuBackendCapabilities probe_gpu_backend_capabilities();

// §9.1 KV accounting: 2 * layers * head_count_kv * head_dim * kv_element_bytes.
[[nodiscard]] uint64_t compute_kv_bytes_per_token(uint32_t layers,
                                                  uint32_t head_count_kv,
                                                  uint32_t head_dim,
                                                  uint32_t kv_element_bytes) noexcept;

// §10.5 partial GPU offload planner matching Java GpuPlacementPlanner.planPartialOffload.
[[nodiscard]] PartialOffloadResult plan_partial_gpu_offload(GpuBackendType backend,
                                                              uint64_t vram_free_bytes,
                                                              uint32_t safety_margin_pct,
                                                              uint32_t assigned_layers,
                                                              uint64_t bytes_per_layer,
                                                              uint64_t kv_reserve_bytes) noexcept;

}  // namespace gpumesh
