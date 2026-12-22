#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "gpumesh/compute_backend.hpp"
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
    // `path` is the canonical Llama 3.x GGUF model file.
    void set_source_gguf_path(std::string path);
    // Directory where SyntheticGgufShardLoader writes partial shard artifacts.
    void set_shard_output_dir(std::string dir);
    // Number of layers offloaded to GPU (0 = CPU only).
    void set_gpu_layers(int32_t n_gpu_layers);
    // Worker threads for decode/prefill (0 = hardware concurrency).
    void set_threads(int32_t n_threads);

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
    void evict_session(const std::string& session_id) override;

private:
    struct Impl;

    StageRole role_ = StageRole::SINGLE;
    ShardAssignment assignment_{};
    std::string last_error_{};
    std::string source_gguf_path_{};
    std::string shard_output_dir_{};
    int32_t gpu_layers_ = 0;
    int32_t threads_ = 0;
    std::unique_ptr<Impl> impl_;
};

} // namespace gpumesh
