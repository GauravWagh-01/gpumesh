#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "gpumesh/types.hpp"

namespace gpumesh {

// Canonical worker lifecycle states (v1.2-frozen Section 6).
enum class WorkerState : uint8_t {
    DISCONNECTED = 0,
    AVAILABLE = 1,
    INITIALIZING = 2,
    STAGING_ARTIFACT = 3,
    LOADING_MODEL = 4,
    BUSY = 5,
    SYNCHRONIZING = 6,
    ERROR = 7,
    MAINTENANCE = 8,
};

struct WorkerRecord {
    std::string worker_id{};
    std::string host{};
    uint16_t port = 0;
    StageRole role = StageRole::SINGLE;
    WorkerState state = WorkerState::DISCONNECTED;
    uint64_t vram_bytes = 0;
    uint64_t ram_bytes = 0;
    uint64_t last_heartbeat_ms = 0; // Monotonic steady_clock milliseconds.
    uint32_t assigned_start_layer = 0;
    uint32_t assigned_end_layer = 0;
};

struct PipelinePlan {
    std::string pipeline_id{};
    uint32_t total_layers = 0;
    std::vector<WorkerRecord> stages{}; // Ordered FIRST, MIDDLE..., LAST or single SINGLE.
};

class WorkerManager {
public:
    bool register_worker(WorkerRecord record);

    bool heartbeat(const std::string& worker_id, uint64_t now_ms, WorkerState state);

    std::vector<std::string> mark_stale_workers(uint64_t now_ms, uint64_t timeout_ms);

    bool assign_pipeline(const std::string& pipeline_id,
                         uint32_t total_layers,
                         const std::vector<ShardAssignment>& assignments,
                         const std::vector<std::string>& worker_ids,
                         std::string& error_out);

    void release_pipeline(const std::string& pipeline_id);

    [[nodiscard]] std::optional<WorkerRecord> get_worker(const std::string& worker_id) const;

    [[nodiscard]] std::size_t available_worker_count() const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, WorkerRecord> workers_;
    std::unordered_map<std::string, PipelinePlan> pipelines_;
};

} // namespace gpumesh
