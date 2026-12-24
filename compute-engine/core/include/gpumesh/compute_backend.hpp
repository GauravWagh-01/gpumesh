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
    virtual BatchExecutionResult run_batch(const BatchExecutionRequest& request) {
        BatchExecutionResult out{};
        out.batch_id = request.batch_id;
        out.status = ExecutionStatus::OK;
        out.entries.reserve(request.entries.size());

        for (const auto& entry : request.entries) {
            ExecutionRequest single_req{};
            single_req.session_id = entry.session_id;
            single_req.sequence_pos = entry.sequence_pos;
            single_req.payload = entry.payload;

            BatchExecutionEntryResult entry_res{};
            entry_res.session_id = entry.session_id;
            entry_res.sequence_id = entry.sequence_id;

            if (entry.phase == BatchPhase::PREFILL) {
                entry_res.result = run_prefill(single_req);
                uint32_t rows = 0;
                if (entry.payload.data_type == DataType::INT32) {
                    rows = static_cast<uint32_t>(entry.payload.element_count());
                } else if (entry.payload.data_type == DataType::FP32) {
                    rows = entry.payload.dims[1];
                }
                entry_res.next_sequence_pos =
                    (entry_res.result.status == ExecutionStatus::ERROR)
                        ? entry.sequence_pos
                        : (entry.sequence_pos + rows);
            } else {
                entry_res.result = run_decode_step(single_req);
                entry_res.next_sequence_pos =
                    (entry_res.result.status == ExecutionStatus::ERROR)
                        ? entry.sequence_pos
                        : (entry.sequence_pos + 1u);
            }
            out.entries.push_back(std::move(entry_res));
        }

        return out;
    }
    virtual void evict_session(const std::string& session_id) = 0;
};

} // namespace gpumesh
