#include "gpumesh/gpu_capabilities.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(GPUMESH_ENABLE_LLAMA_CPP)
#if __has_include("llama.h")
#include "llama.h"
#define GPUMESH_GPU_CAPS_HAS_LLAMA_H 1
#endif
#endif

namespace gpumesh {
namespace {

#if defined(GPUMESH_ENABLE_CUDA) || defined(GGML_USE_CUDA) || \
    defined(GPUMESH_ENABLE_VULKAN) || defined(GGML_USE_VULKAN)
using DynamicLibrary = void*;

DynamicLibrary load_dynamic_library(const char* name) {
#if defined(_WIN32)
    return reinterpret_cast<DynamicLibrary>(LoadLibraryA(name));
#else
    return dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
}

void unload_dynamic_library(DynamicLibrary lib) {
    if (lib == nullptr) {
        return;
    }
#if defined(_WIN32)
    FreeLibrary(static_cast<HMODULE>(lib));
#else
    dlclose(lib);
#endif
}

void* load_dynamic_symbol(DynamicLibrary lib, const char* name) {
    if (lib == nullptr) {
        return nullptr;
    }
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

template <typename Fn>
Fn symbol_as(void* raw) noexcept {
    Fn fn = nullptr;
    static_assert(sizeof(fn) == sizeof(raw), "function pointer and data pointer sizes differ");
    std::memcpy(&fn, &raw, sizeof(raw));
    return fn;
}
#endif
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

// ---------------------------------------------------------------------------
// Concrete CUDA driver probing (dynamic nvcuda.dll / libcuda.so loader)
// ---------------------------------------------------------------------------
#if defined(GPUMESH_ENABLE_CUDA) || defined(GGML_USE_CUDA)
struct CudaProbe {
    bool device_found = false;
    std::string device_name{};
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;
};

using CuInitFn = int (*)(unsigned int);
using CuDeviceGetCountFn = int (*)(int*);
using CuDeviceGetFn = int (*)(int*, int);
using CuDeviceGetNameFn = int (*)(char*, int, int);
using CuDeviceTotalMemFn = int (*)(uint64_t*, int);
using CuDevicePrimaryCtxRetainFn = int (*)(void**, int);
using CuDevicePrimaryCtxReleaseFn = int (*)(int);
using CuCtxPushCurrentFn = int (*)(void*);
using CuCtxPopCurrentFn = int (*)(void**);
using CuMemGetInfoFn = int (*)(uint64_t*, uint64_t*);

CudaProbe probe_cuda_runtime() {
    CudaProbe probe;
#if defined(_WIN32)
    const char* const candidates[] = {"nvcuda.dll"};
#else
    const char* const candidates[] = {"libcuda.so.1", "libcuda.so"};
#endif
    DynamicLibrary lib = nullptr;
    for (const char* name : candidates) {
        lib = load_dynamic_library(name);
        if (lib != nullptr) {
            break;
        }
    }
    if (lib == nullptr) {
        return probe;
    }

    const auto cu_init = symbol_as<CuInitFn>(load_dynamic_symbol(lib, "cuInit"));
    const auto cu_device_get_count =
        symbol_as<CuDeviceGetCountFn>(load_dynamic_symbol(lib, "cuDeviceGetCount"));
    const auto cu_device_get = symbol_as<CuDeviceGetFn>(load_dynamic_symbol(lib, "cuDeviceGet"));
    const auto cu_device_get_name =
        symbol_as<CuDeviceGetNameFn>(load_dynamic_symbol(lib, "cuDeviceGetName"));
    const auto cu_device_total_mem =
        symbol_as<CuDeviceTotalMemFn>(load_dynamic_symbol(lib, "cuDeviceTotalMem_v2"));
    const auto cu_primary_ctx_retain =
        symbol_as<CuDevicePrimaryCtxRetainFn>(load_dynamic_symbol(lib, "cuDevicePrimaryCtxRetain"));
    const auto cu_primary_ctx_release =
        symbol_as<CuDevicePrimaryCtxReleaseFn>(load_dynamic_symbol(lib, "cuDevicePrimaryCtxRelease_v2"));
    const auto cu_ctx_push_current =
        symbol_as<CuCtxPushCurrentFn>(load_dynamic_symbol(lib, "cuCtxPushCurrent_v2"));
    const auto cu_ctx_pop_current =
        symbol_as<CuCtxPopCurrentFn>(load_dynamic_symbol(lib, "cuCtxPopCurrent_v2"));
    const auto cu_mem_get_info =
        symbol_as<CuMemGetInfoFn>(load_dynamic_symbol(lib, "cuMemGetInfo_v2"));

    if (cu_init == nullptr || cu_device_get_count == nullptr || cu_device_get == nullptr) {
        unload_dynamic_library(lib);
        return probe;
    }

    int device_count = 0;
    if (cu_init(0u) == 0 && cu_device_get_count(&device_count) == 0 && device_count > 0) {
        int device = 0;
        if (cu_device_get(&device, 0) == 0) {
            probe.device_found = true;
            if (cu_device_get_name != nullptr) {
                char name_buf[256] = {};
                if (cu_device_get_name(name_buf, static_cast<int>(sizeof(name_buf)), device) == 0) {
                    probe.device_name = name_buf;
                }
            }
            if (cu_device_total_mem != nullptr) {
                uint64_t total = 0;
                if (cu_device_total_mem(&total, device) == 0) {
                    probe.vram_total = total;
                }
            }
            if (cu_mem_get_info != nullptr) {
                void* retained_ctx = nullptr;
                bool ctx_pushed = false;
                if (cu_primary_ctx_retain != nullptr && cu_ctx_push_current != nullptr &&
                    cu_primary_ctx_retain(&retained_ctx, device) == 0 && retained_ctx != nullptr) {
                    if (cu_ctx_push_current(retained_ctx) == 0) {
                        ctx_pushed = true;
                    } else if (cu_primary_ctx_release != nullptr) {
                        cu_primary_ctx_release(device);
                        retained_ctx = nullptr;
                    }
                }
                uint64_t free_bytes = 0;
                uint64_t total_bytes = 0;
                if (cu_mem_get_info(&free_bytes, &total_bytes) == 0) {
                    probe.vram_free = free_bytes;
                    if (probe.vram_total == 0u) {
                        probe.vram_total = total_bytes;
                    }
                }
                if (ctx_pushed && cu_ctx_pop_current != nullptr) {
                    void* popped = nullptr;
                    cu_ctx_pop_current(&popped);
                }
                if (retained_ctx != nullptr && cu_primary_ctx_release != nullptr) {
                    cu_primary_ctx_release(device);
                }
            }
            if (probe.vram_total == 0u) {
                probe.vram_total = probe.vram_free;
            }
            if (probe.vram_free > probe.vram_total) {
                probe.vram_free = probe.vram_total;
            }
            if (probe.device_name.empty()) {
                probe.device_name = "CUDA";
            }
        }
    }
    unload_dynamic_library(lib);
    return probe;
}
#endif

// ---------------------------------------------------------------------------
// Concrete Vulkan loader probing (dynamic vulkan-1.dll / libvulkan.so loader)
// ---------------------------------------------------------------------------
#if defined(GPUMESH_ENABLE_VULKAN) || defined(GGML_USE_VULKAN)
using VkResult = int32_t;
using VkInstance = void*;
using VkPhysicalDevice = void*;
constexpr VkResult kVkSuccess = 0;
constexpr uint32_t kVkDeviceLocalHeapBit = 1u << 0;
constexpr uint32_t kVkPhysicalDeviceTypeDiscreteGpu = 2u;
constexpr int32_t kVkStructureTypeMemoryProperties2 = 1000059001;
constexpr int32_t kVkStructureTypeMemoryBudgetExt = 1000237000;

struct VkApplicationInfo {
    int32_t s_type;
    const void* p_next;
    const char* p_application_name;
    uint32_t application_version;
    const char* p_engine_name;
    uint32_t engine_version;
    uint32_t api_version;
};

struct VkInstanceCreateInfo {
    int32_t s_type;
    uint32_t flags;
    const VkApplicationInfo* p_application_info;
    uint32_t enabled_layer_count;
    const char* const* pp_enabled_layer_names;
    uint32_t enabled_extension_count;
    const char* const* pp_enabled_extension_names;
};

struct VkMemoryType {
    uint32_t property_flags;
    uint32_t heap_index;
};

struct VkMemoryHeap {
    uint64_t size;
    uint32_t flags;
};

struct VkPhysicalDeviceMemoryProperties {
    uint32_t memory_type_count;
    VkMemoryType memory_types[32];
    uint32_t memory_heap_count;
    VkMemoryHeap memory_heaps[16];
};

struct VkExtensionProperties {
    char extension_name[256];
    uint32_t spec_version;
};

struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    int32_t s_type;
    void* p_next;
    uint64_t heap_budget[16];
    uint64_t heap_usage[16];
};

struct VkPhysicalDeviceMemoryProperties2 {
    int32_t s_type;
    void* p_next;
    VkPhysicalDeviceMemoryProperties memory_properties;
};

using VkGetInstanceProcAddrFn = void* (*)(VkInstance, const char*);
using VkCreateInstanceFn = VkResult (*)(const VkInstanceCreateInfo*, const void*, VkInstance*);
using VkDestroyInstanceFn = void (*)(VkInstance, const void*);
using VkEnumeratePhysicalDevicesFn = VkResult (*)(VkInstance, uint32_t*, VkPhysicalDevice*);
using VkGetPhysicalDevicePropertiesFn = void (*)(VkPhysicalDevice, void*);
using VkGetPhysicalDeviceMemoryPropertiesFn =
    void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties*);
using VkGetPhysicalDeviceMemoryProperties2Fn =
    void (*)(VkPhysicalDevice, VkPhysicalDeviceMemoryProperties2*);
using VkEnumerateInstanceExtensionPropertiesFn =
    VkResult (*)(const char*, uint32_t*, VkExtensionProperties*);

struct VulkanProbe {
    bool device_found = false;
    std::string device_name{};
    uint64_t vram_total = 0;
    uint64_t vram_free = 0;
};

VulkanProbe probe_vulkan_runtime() {
    VulkanProbe probe;
#if defined(_WIN32)
    const char* const candidates[] = {"vulkan-1.dll"};
#else
    const char* const candidates[] = {"libvulkan.so.1", "libvulkan.so"};
#endif
    DynamicLibrary lib = nullptr;
    for (const char* name : candidates) {
        lib = load_dynamic_library(name);
        if (lib != nullptr) {
            break;
        }
    }
    if (lib == nullptr) {
        return probe;
    }

    const auto get_instance_proc_addr =
        symbol_as<VkGetInstanceProcAddrFn>(load_dynamic_symbol(lib, "vkGetInstanceProcAddr"));
    const auto enumerate_instance_ext =
        symbol_as<VkEnumerateInstanceExtensionPropertiesFn>(
            load_dynamic_symbol(lib, "vkEnumerateInstanceExtensionProperties"));
    if (get_instance_proc_addr == nullptr) {
        unload_dynamic_library(lib);
        return probe;
    }

    const auto create_instance =
        symbol_as<VkCreateInstanceFn>(get_instance_proc_addr(nullptr, "vkCreateInstance"));
    if (create_instance == nullptr) {
        unload_dynamic_library(lib);
        return probe;
    }

    bool enable_props2 = false;
    bool enable_budget = false;
    if (enumerate_instance_ext != nullptr) {
        uint32_t ext_count = 0;
        if (enumerate_instance_ext(nullptr, &ext_count, nullptr) == kVkSuccess &&
            ext_count > 0u && ext_count <= 4096u) {
            std::vector<VkExtensionProperties> exts(ext_count);
            if (enumerate_instance_ext(nullptr, &ext_count, exts.data()) == kVkSuccess) {
                for (const VkExtensionProperties& ext : exts) {
                    if (std::strcmp(ext.extension_name,
                                    "VK_KHR_get_physical_device_properties2") == 0) {
                        enable_props2 = true;
                    }
                    if (std::strcmp(ext.extension_name, "VK_EXT_memory_budget") == 0) {
                        enable_budget = true;
                    }
                }
            }
        }
    }
    // VK_EXT_memory_budget requires VK_KHR_get_physical_device_properties2.
    if (!enable_props2) {
        enable_budget = false;
    }

    const char* enabled_exts[2] = {nullptr, nullptr};
    uint32_t enabled_ext_count = 0;
    if (enable_props2) {
        enabled_exts[enabled_ext_count++] = "VK_KHR_get_physical_device_properties2";
    }
    if (enable_budget) {
        enabled_exts[enabled_ext_count++] = "VK_EXT_memory_budget";
    }

    VkApplicationInfo app_info{};
    app_info.s_type = 0;
    app_info.p_next = nullptr;
    app_info.p_application_name = "GPUmesh";
    app_info.application_version = 1u;
    app_info.p_engine_name = "GPUmesh";
    app_info.engine_version = 1u;
    app_info.api_version = (1u << 22u);  // Vulkan 1.0

    VkInstanceCreateInfo create_info{};
    create_info.s_type = 1;
    create_info.flags = 0u;
    create_info.p_application_info = &app_info;
    create_info.enabled_layer_count = 0u;
    create_info.pp_enabled_layer_names = nullptr;
    create_info.enabled_extension_count = enabled_ext_count;
    create_info.pp_enabled_extension_names = enabled_ext_count > 0u ? enabled_exts : nullptr;

    VkInstance instance = nullptr;
    if (create_instance(&create_info, nullptr, &instance) != kVkSuccess || instance == nullptr) {
        // Retry without optional extensions (graceful fallback).
        create_info.enabled_extension_count = 0u;
        create_info.pp_enabled_extension_names = nullptr;
        enabled_ext_count = 0u;
        enable_budget = false;
        if (create_instance(&create_info, nullptr, &instance) != kVkSuccess ||
            instance == nullptr) {
            unload_dynamic_library(lib);
            return probe;
        }
    }

    const auto destroy_instance = symbol_as<VkDestroyInstanceFn>(
        get_instance_proc_addr(instance, "vkDestroyInstance"));
    const auto enumerate_devices = symbol_as<VkEnumeratePhysicalDevicesFn>(
        get_instance_proc_addr(instance, "vkEnumeratePhysicalDevices"));
    const auto get_props = symbol_as<VkGetPhysicalDevicePropertiesFn>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceProperties"));
    const auto get_mem_props = symbol_as<VkGetPhysicalDeviceMemoryPropertiesFn>(
        get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties"));
    VkGetPhysicalDeviceMemoryProperties2Fn get_mem_props2 = nullptr;
    if (enable_props2) {
        get_mem_props2 = symbol_as<VkGetPhysicalDeviceMemoryProperties2Fn>(
            get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties2KHR"));
        if (get_mem_props2 == nullptr) {
            get_mem_props2 = symbol_as<VkGetPhysicalDeviceMemoryProperties2Fn>(
                get_instance_proc_addr(instance, "vkGetPhysicalDeviceMemoryProperties2"));
        }
    }

    if (enumerate_devices != nullptr) {
        uint32_t dev_count = 0;
        if (enumerate_devices(instance, &dev_count, nullptr) == kVkSuccess && dev_count > 0u) {
            std::vector<VkPhysicalDevice> devices(std::min<uint32_t>(dev_count, 32u));
            uint32_t query_count = static_cast<uint32_t>(devices.size());
            if (enumerate_devices(instance, &query_count, devices.data()) == kVkSuccess &&
                query_count > 0u) {
                VkPhysicalDevice dev = devices[0];
                std::string chosen_name;
                if (get_props != nullptr) {
                    struct PropertiesPrefix {
                        uint32_t api_version;
                        uint32_t driver_version;
                        uint32_t vendor_id;
                        uint32_t device_id;
                        uint32_t device_type;
                        char device_name[256];
                    };
                    // Prefer a discrete GPU over an integrated GPU when both are present.
                    bool found_discrete = false;
                    for (uint32_t i = 0u; i < query_count; ++i) {
                        alignas(8) unsigned char raw_props[2048] = {};
                        get_props(devices[i], raw_props);
                        PropertiesPrefix prefix{};
                        std::memcpy(&prefix, raw_props, sizeof(prefix));
                        prefix.device_name[sizeof(prefix.device_name) - 1u] = '\0';
                        if (i == 0u) {
                            dev = devices[i];
                            chosen_name = prefix.device_name;
                        }
                        if (prefix.device_type == kVkPhysicalDeviceTypeDiscreteGpu) {
                            dev = devices[i];
                            chosen_name = prefix.device_name;
                            found_discrete = true;
                            break;
                        }
                    }
                    static_cast<void>(found_discrete);
                    probe.device_name = chosen_name;
                }
                probe.device_found = true;
                if (probe.device_name.empty()) {
                    probe.device_name = "Vulkan";
                }

                bool budget_filled = false;
                if (enable_budget && get_mem_props2 != nullptr) {
                    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
                    budget.s_type = kVkStructureTypeMemoryBudgetExt;
                    budget.p_next = nullptr;
                    VkPhysicalDeviceMemoryProperties2 props2{};
                    props2.s_type = kVkStructureTypeMemoryProperties2;
                    props2.p_next = &budget;
                    get_mem_props2(dev, &props2);
                    const VkPhysicalDeviceMemoryProperties& mp = props2.memory_properties;
                    uint64_t total = 0;
                    uint64_t free_sum = 0;
                    for (uint32_t heap_idx = 0;
                         heap_idx < mp.memory_heap_count && heap_idx < 16u;
                         ++heap_idx) {
                        if ((mp.memory_heaps[heap_idx].flags & kVkDeviceLocalHeapBit) != 0u) {
                            total += mp.memory_heaps[heap_idx].size;
                            const uint64_t b = budget.heap_budget[heap_idx];
                            const uint64_t u = budget.heap_usage[heap_idx];
                            free_sum += b > u ? (b - u) : 0u;
                        }
                    }
                    if (total > 0u) {
                        probe.vram_total = total;
                        probe.vram_free = std::min(free_sum, total);
                        budget_filled = true;
                    }
                }
                if (!budget_filled && get_mem_props != nullptr) {
                    VkPhysicalDeviceMemoryProperties mp{};
                    get_mem_props(dev, &mp);
                    uint64_t total = 0;
                    for (uint32_t heap_idx = 0;
                         heap_idx < mp.memory_heap_count && heap_idx < 16u;
                         ++heap_idx) {
                        if ((mp.memory_heaps[heap_idx].flags & kVkDeviceLocalHeapBit) != 0u) {
                            total += mp.memory_heaps[heap_idx].size;
                        }
                    }
                    probe.vram_total = total;
                    probe.vram_free = total;
                }
                if (probe.vram_free > probe.vram_total) {
                    probe.vram_free = probe.vram_total;
                }
            }
        }
    }

    if (destroy_instance != nullptr) {
        destroy_instance(instance, nullptr);
    }
    unload_dynamic_library(lib);
    return probe;
}
#endif

double measure_host_bandwidth_gbps() {
    constexpr uint64_t kMaxProbeBytes = 1ULL << 20;  // 1 MiB bounded copy probe
    constexpr int kIterations = 8;
    std::vector<uint8_t> src(static_cast<size_t>(kMaxProbeBytes), 1u);
    std::vector<uint8_t> dst(src.size(), 0u);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIterations; ++i) {
        std::memcpy(dst.data(), src.data(), src.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    // Prevent the copy loop from being optimized away.
    volatile uint8_t sink = dst[0];
    static_cast<void>(sink);
    const double seconds = std::chrono::duration<double>(t1 - t0).count();
    if (seconds <= 0.0) {
        return 10.0;
    }
    const double bytes = static_cast<double>(src.size()) * static_cast<double>(kIterations) * 2.0;
    const double gbps = (bytes / seconds) / 1.0e9;
    return gbps > 0.01 ? gbps : 10.0;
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
#ifdef GPUMESH_ENABLE_CUDA
    caps.cuda_compiled = true;
#endif
#ifdef GPUMESH_ENABLE_VULKAN
    caps.vulkan_compiled = true;
#endif

    bool runtime_offload = false;
#ifdef GPUMESH_GPU_CAPS_HAS_LLAMA_H
    runtime_offload = llama_supports_gpu_offload();
#endif

    bool cuda_device = false;
#if defined(GPUMESH_ENABLE_CUDA) || defined(GGML_USE_CUDA)
    if (caps.cuda_compiled) {
        const CudaProbe probe = probe_cuda_runtime();
        if (probe.device_found) {
            cuda_device = true;
            caps.active_backend = GpuBackendType::CUDA;
            caps.device_name = probe.device_name.empty() ? "CUDA" : probe.device_name;
            caps.vram_total_bytes = probe.vram_total;
            caps.vram_free_bytes = probe.vram_free;
        }
    }
#endif

    bool vulkan_device = false;
#if defined(GPUMESH_ENABLE_VULKAN) || defined(GGML_USE_VULKAN)
    if (!cuda_device && caps.vulkan_compiled) {
        const VulkanProbe probe = probe_vulkan_runtime();
        if (probe.device_found) {
            vulkan_device = true;
            caps.active_backend = GpuBackendType::VULKAN;
            caps.device_name = probe.device_name.empty() ? "Vulkan" : probe.device_name;
            caps.vram_total_bytes = probe.vram_total;
            caps.vram_free_bytes = probe.vram_free;
        }
    }
#endif

    if (!cuda_device && !vulkan_device) {
        caps.active_backend = GpuBackendType::CPU;
        caps.vram_total_bytes = 0u;
        caps.vram_free_bytes = 0u;
        caps.device_name = "CPU";
    }
    caps.gpu_offload_supported = cuda_device || vulkan_device || runtime_offload;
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

LayerTimingProfile measure_ms_per_layer_i(GpuBackendType backend,
                                          uint32_t layer_count,
                                          uint64_t layer_bytes,
                                          double effective_bandwidth_gbps) {
    LayerTimingProfile profile;
    profile.backend = backend;
    profile.layer_count = layer_count;
    profile.ms_per_layer.assign(layer_count, 0.0);
    if (layer_count == 0u || layer_bytes == 0u) {
        return profile;
    }

    double bandwidth_gbps = effective_bandwidth_gbps;
    if (backend == GpuBackendType::CPU || !(bandwidth_gbps > 0.0)) {
        // CPU path or GPU runtime bandwidth unavailable: measure host memcpy bandwidth.
        bandwidth_gbps = measure_host_bandwidth_gbps();
    }
    const double ms_per_layer =
        (static_cast<double>(layer_bytes) / (bandwidth_gbps * 1.0e9)) * 1000.0;
    double total_ms = 0.0;
    for (uint32_t i = 0; i < layer_count; ++i) {
        profile.ms_per_layer[i] = ms_per_layer;
        total_ms += ms_per_layer;
    }
    profile.avg_ms_per_layer = total_ms / static_cast<double>(layer_count);
    return profile;
}

}  // namespace gpumesh
