#include "gpumesh/worker_manager.hpp"

#include <unordered_set>
#include <utility>

namespace gpumesh {

bool WorkerManager::register_worker(WorkerRecord record) {
    if (record.worker_id.empty()) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (workers_.find(record.worker_id) != workers_.end()) {
        return false;
    }
    workers_.emplace(record.worker_id, std::move(record));
    return true;
}

bool WorkerManager::heartbeat(const std::string& worker_id,
                              uint64_t now_ms,
                              WorkerState state) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = workers_.find(worker_id);
    if (it == workers_.end()) {
        return false;
    }
    it->second.last_heartbeat_ms = now_ms;
    it->second.state = state;
    return true;
}

std::vector<std::string> WorkerManager::mark_stale_workers(uint64_t now_ms,
                                                           uint64_t timeout_ms) {
    std::vector<std::string> stale_ids;
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& [worker_id, record] : workers_) {
        if (record.state == WorkerState::DISCONNECTED) {
            continue;
        }
        if (now_ms > record.last_heartbeat_ms &&
            (now_ms - record.last_heartbeat_ms) > timeout_ms) {
            record.state = WorkerState::DISCONNECTED;
            stale_ids.push_back(worker_id);
        }
    }
    return stale_ids;
}

bool WorkerManager::assign_pipeline(const std::string& pipeline_id,
                                    uint32_t total_layers,
                                    const std::vector<ShardAssignment>& assignments,
                                    const std::vector<std::string>& worker_ids,
                                    std::string& error_out) {
    error_out.clear();

    if (pipeline_id.empty()) {
        error_out = "pipeline_id must not be empty";
        return false;
    }
    if (total_layers == 0u) {
        error_out = "total_layers must be greater than zero";
        return false;
    }
    if (worker_ids.empty()) {
        error_out = "worker_ids must not be empty";
        return false;
    }
    if (assignments.size() != worker_ids.size()) {
        error_out = "assignments size must match worker_ids size";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    if (pipelines_.find(pipeline_id) != pipelines_.end()) {
        error_out = "pipeline_id is already assigned: " + pipeline_id;
        return false;
    }

    const std::size_t stage_count = worker_ids.size();
    std::unordered_set<std::string> seen_workers;
    seen_workers.reserve(stage_count);

    // Validate roles, worker availability, uniqueness, and contiguous layer coverage
    // before mutating any worker state.
    uint32_t expected_next_layer = 0u;
    for (std::size_t i = 0; i < stage_count; ++i) {
        const std::string& worker_id = worker_ids[i];
        const ShardAssignment& shard = assignments[i];

        if (!seen_workers.insert(worker_id).second) {
            error_out = "duplicate worker_id in pipeline: " + worker_id;
            return false;
        }

        const auto worker_it = workers_.find(worker_id);
        if (worker_it == workers_.end()) {
            error_out = "worker not registered: " + worker_id;
            return false;
        }
        if (worker_it->second.state != WorkerState::AVAILABLE) {
            error_out = "worker is not AVAILABLE: " + worker_id;
            return false;
        }

        if (stage_count == 1u) {
            if (shard.role != StageRole::SINGLE) {
                error_out = "single-worker pipeline must use StageRole::SINGLE";
                return false;
            }
        } else if (i == 0u) {
            if (shard.role != StageRole::FIRST) {
                error_out = "first stage in multi-worker pipeline must use StageRole::FIRST";
                return false;
            }
        } else if (i == stage_count - 1u) {
            if (shard.role != StageRole::LAST) {
                error_out = "last stage in multi-worker pipeline must use StageRole::LAST";
                return false;
            }
        } else {
            if (shard.role != StageRole::MIDDLE) {
                error_out = "intermediate stage in multi-worker pipeline must use StageRole::MIDDLE";
                return false;
            }
        }

        if (shard.start_layer > shard.end_layer) {
            error_out = "invalid layer range (start_layer > end_layer) for worker: " + worker_id;
            return false;
        }
        if (shard.end_layer >= total_layers) {
            error_out = "end_layer out of bounds for worker: " + worker_id;
            return false;
        }
        if (shard.start_layer != expected_next_layer) {
            error_out = "non-contiguous or overlapping layer assignment at worker: " + worker_id;
            return false;
        }

        expected_next_layer = shard.end_layer + 1u;
    }

    if (expected_next_layer != total_layers) {
        error_out = "layer assignments do not cover [0, total_layers - 1]";
        return false;
    }

    PipelinePlan plan{};
    plan.pipeline_id = pipeline_id;
    plan.total_layers = total_layers;
    plan.stages.reserve(stage_count);

    for (std::size_t i = 0; i < stage_count; ++i) {
        WorkerRecord& record = workers_.at(worker_ids[i]);
        const ShardAssignment& shard = assignments[i];
        record.role = shard.role;
        record.state = WorkerState::BUSY;
        record.assigned_start_layer = shard.start_layer;
        record.assigned_end_layer = shard.end_layer;
        plan.stages.push_back(record);
    }

    pipelines_.emplace(pipeline_id, std::move(plan));
    return true;
}

void WorkerManager::release_pipeline(const std::string& pipeline_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto plan_it = pipelines_.find(pipeline_id);
    if (plan_it == pipelines_.end()) {
        return;
    }

    for (const WorkerRecord& stage : plan_it->second.stages) {
        const auto worker_it = workers_.find(stage.worker_id);
        if (worker_it != workers_.end() &&
            worker_it->second.state != WorkerState::DISCONNECTED) {
            worker_it->second.state = WorkerState::AVAILABLE;
            worker_it->second.assigned_start_layer = 0u;
            worker_it->second.assigned_end_layer = 0u;
        }
    }

    pipelines_.erase(plan_it);
}

std::optional<WorkerRecord> WorkerManager::get_worker(const std::string& worker_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = workers_.find(worker_id);
    if (it == workers_.end()) {
        return std::nullopt;
    }
    return it->second;
}

std::size_t WorkerManager::available_worker_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::size_t count = 0u;
    for (const auto& [worker_id, record] : workers_) {
        (void)worker_id;
        if (record.state == WorkerState::AVAILABLE) {
            ++count;
        }
    }
    return count;
}

} // namespace gpumesh
