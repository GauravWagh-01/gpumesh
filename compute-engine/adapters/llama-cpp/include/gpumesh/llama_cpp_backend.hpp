#pragma once

#include <string>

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
    LlamaCppBackend() = default;
    ~LlamaCppBackend() override = default;

    [[nodiscard]] static constexpr bool is_enabled() noexcept {
#ifdef GPUMESH_ENABLE_LLAMA_CPP
        return true;
#else
        return false;
#endif
    }

    [[nodiscard]] const std::string& last_error() const noexcept { return last_error_; }

    bool initialize(StageRole role) override;
    bool load_model_shard(const ShardAssignment& shard) override;
    bool allocate_kv_cache(const std::string& session_id,
                           const SessionConfig& config) override;
    ExecutionResult run_prefill(const ExecutionRequest& request) override;
    ExecutionResult run_decode_step(const ExecutionRequest& request) override;
    void evict_session(const std::string& session_id) override;

private:
    StageRole role_ = StageRole::SINGLE;
    ShardAssignment assignment_{};
    std::string last_error_{};
};

}  // namespace gpumesh
