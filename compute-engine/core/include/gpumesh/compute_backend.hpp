#pragma once

#include <string>

#include "gpumesh/types.hpp"

namespace gpumesh {

class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;

    virtual bool initialize(StageRole role) = 0;
    virtual bool load_model_shard(const ShardAssignment& shard) = 0;
    virtual bool allocate_kv_cache(const std::string& session_id,
                                   const SessionConfig& config) = 0;
    virtual ExecutionResult run_prefill(const ExecutionRequest& request) = 0;
    virtual ExecutionResult run_decode_step(const ExecutionRequest& request) = 0;
    virtual void evict_session(const std::string& session_id) = 0;
};

} // namespace gpumesh
