#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpumesh/compute_backend.hpp"
#include "gpumesh/gpu_capabilities.hpp"
#include "gpumesh/types.hpp"

namespace gpumesh {

// Milestone 4 real inference backend backed by a minimally patched llama.cpp
// fork (ADR-017 / ADR-018 / ADR-023).
//
// When GPUMESH_ENABLE_LLAMA_CPP is NOT defined (the default on build hosts
// without a local llama.cpp clone), every method fails safely and explicitly
// with ExecutionStatus::ERROR and never fabricates tokens or activations.
// See docs/architecture/M4_LLAMA_CPP_DESIGN.md for patch & build details.
class LlamaCppBackend final : public IComputeBackend {
public:
    LlamaCppBackend();
    ~LlamaCppBackend() override;
    LlamaCppBackend(const LlamaCppBackend&) = delete;
    LlamaCppBackend& operator=(const LlamaCppBackend&) = delete;

    [[nodiscard]] static constexpr bool is_enabled() noexcept {
#ifdef GPUMESH_ENABLE_LLAMA_CPP
        return true;
#else
        return false;
#endif
    }

    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

    // Live M4 configuration (used when GPUMESH_ENABLE_LLAMA_CPP is defined).
    // `path` is the canonical GGUF model file (llama, mistral, qwen2).
    void set_source_gguf_path(std::string path);
    // Directory where SyntheticGgufShardLoader writes partial shard artifacts.
    void set_shard_output_dir(std::string dir);
    // GPU backend type for layer offload (CPU = 0 layers offloaded).
    void set_gpu_backend(GpuBackendType backend);
    [[nodiscard]] GpuBackendType gpu_backend() const noexcept { return gpu_backend_; }
    // Number of layers offloaded to GPU (0 = CPU only, < 0 = full shard offload).
    void set_gpu_layers(int32_t n_gpu_layers);
    [[nodiscard]] int32_t gpu_layers() const noexcept { return gpu_layers_; }
    // Primary GPU device index passed to llama_model_params::main_gpu.
    void set_main_gpu(int32_t main_gpu);
    [[nodiscard]] int32_t main_gpu() const noexcept { return main_gpu_; }
    // Computes effective GPU layers to offload for a shard of `shard_layers`.
    [[nodiscard]] uint32_t effective_gpu_layers_for_shard(uint32_t shard_layers) const noexcept;
    // Probes compiled/runtime GPU backend capabilities.
    [[nodiscard]] GpuBackendCapabilities capabilities() const;
    // Worker threads for decode/prefill (0 = hardware concurrency).
    void set_threads(int32_t n_threads);
    // Continuous batching limits (default 1 keeps single-session per-context mode).
    void set_max_batch_sequences(uint32_t max_sequences);
    [[nodiscard]] uint32_t max_batch_sequences() const noexcept { return max_batch_sequences_; }
    void set_max_batch_tokens(uint32_t max_tokens);
    [[nodiscard]] uint32_t max_batch_tokens() const noexcept { return max_batch_tokens_; }

    // Tokenizer helpers backed by the loaded llama.cpp vocabulary (raw text
    // stays on the desktop; the Coordinator/worker side owns tokenization).
    bool tokenize(const std::string& text,
                  std::vector<int32_t>& out_tokens,
                  bool add_special = true);
    bool detokenize(const std::vector<int32_t>& tokens, std::string& out_text);

    bool initialize(StageRole role) override;
    bool load_model_shard(const ShardAssignment& shard) override;
    bool allocate_kv_cache(const std::string& session_id,
                           const SessionConfig& config) override;
    ExecutionResult run_prefill(const ExecutionRequest& request) override;
    ExecutionResult run_decode_step(const ExecutionRequest& request) override;
    BatchExecutionResult run_batch(const BatchExecutionRequest& request) override;
    void evict_session(const std::string& session_id) override;

private:
    struct Impl;

    StageRole role_ = StageRole::SINGLE;
    ShardAssignment assignment_{};
    std::string last_error_{};
    std::string source_gguf_path_{};
    std::string shard_output_dir_{};
    GpuBackendType gpu_backend_ = GpuBackendType::CPU;
    int32_t gpu_layers_ = 0;
    int32_t main_gpu_ = 0;
    int32_t threads_ = 0;
    uint32_t max_batch_sequences_ = 1u;
    uint32_t max_batch_tokens_ = 512u;
    std::unique_ptr<Impl> impl_;
};

} // namespace gpumesh
