#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpumesh/compute_backend.hpp"

namespace gpumesh {

struct MockBackendConfig {
    uint32_t hidden_size = 64;
    uint32_t vocab_size = 32000;
    uint32_t prefill_latency_ms = 0;
    uint32_t decode_latency_ms = 0;
    size_t max_kv_sessions = 16;
    uint64_t deterministic_seed = 42;
    std::vector<int32_t> fixed_token_sequence{};
    std::optional<uint32_t> fail_on_step{};
    int32_t fail_error_code = 500;
    std::string fail_error_message = "Simulated worker compute failure";
};

class MockComputeBackend final : public IComputeBackend {
public:
    explicit MockComputeBackend(MockBackendConfig config = {});

    bool initialize(StageRole role) override;
    bool load_model_shard(const ShardAssignment& assignment) override;
    bool allocate_kv_cache(const std::string& session_id,
                           const SessionConfig& config) override;
    ExecutionResult run_prefill(const ExecutionRequest& request) override;
    ExecutionResult run_decode_step(const ExecutionRequest& request) override;
    BatchExecutionResult run_batch(const BatchExecutionRequest& request) override;
    void evict_session(const std::string& session_id) override;

    [[nodiscard]] bool has_session(const std::string& session_id) const;
    [[nodiscard]] size_t active_session_count() const;
    [[nodiscard]] std::optional<uint32_t> session_sequence_pos(
        const std::string& session_id) const;

private:
    struct SessionState {
        SessionConfig config{};
        uint32_t next_sequence_pos = 0;
        bool prefill_done = false;
        uint32_t generated_tokens = 0;
        uint32_t decode_steps = 0;
        uint64_t kv_blocks_reserved = 0;
    };

    MockBackendConfig config_{};
    mutable std::mutex mutex_{};
    bool initialized_ = false;
    bool shard_loaded_ = false;
    StageRole role_ = StageRole::SINGLE;
    ShardAssignment shard_{};
    std::unordered_map<std::string, SessionState> sessions_{};
};

} // namespace gpumesh
