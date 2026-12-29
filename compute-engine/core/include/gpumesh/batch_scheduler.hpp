#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpumesh/paged_kv_allocator.hpp"
#include "gpumesh/types.hpp"

namespace gpumesh {

struct BatchSchedulerConfig {
    uint32_t n_batch = 512u;
    uint32_t prefill_chunk_size = 256u;
    uint32_t max_prefill_per_decode_batch = 256u;
    uint32_t min_prefill_tokens_per_batch = 32u;
    uint32_t max_batch_sequences = 8u;
    uint32_t max_inflight_batches = 4u;
    uint32_t max_preemptions_per_session = 2u;
    uint64_t pipeline_generation_id = 1u;
    // Optional paged KV budget (disabled when kv_total_pages == 0).
    // Full-context pages are reserved per session on submit and reused after
    // eviction/preemption.
    uint32_t kv_tokens_per_page = 16u;
    uint64_t kv_page_bytes = 1024u * 1024u;
    uint64_t kv_total_pages = 0u;
};

struct ScheduledBatchEntry {
    uint64_t session_id = 0;
    std::string session_id_str{};
    std::array<uint8_t, 16> turn_id{};
    uint32_t sequence_id = 0;
    uint32_t sequence_pos = 0;
    BatchPhase phase = BatchPhase::PREFILL;
    bool output_requested = true;
    bool truncate = false;
    std::vector<int32_t> tokens{};
};

struct ScheduledBatch {
    uint64_t batch_id = 0;
    uint64_t pipeline_generation_id = 1u;
    std::vector<ScheduledBatchEntry> entries{};
};

struct PreemptedSessionInfo {
    uint64_t session_id = 0;
    std::string session_id_str{};
    uint32_t preemption_count = 0;
    bool kv_exhausted = false;
    std::vector<int32_t> committed_tokens{};
};

class BatchScheduler {
public:
    explicit BatchScheduler(BatchSchedulerConfig config = {});

    // When kv_exhausted is non-null, it is set to true only when the optional
    // paged KV budget could not satisfy this turn. Other rejections (busy
    // session, invalid prompt/context) leave it false so callers can preempt
    // safely only for KV pressure.
    bool submit_turn(uint64_t session_id,
                     const std::vector<int32_t>& prompt_tokens,
                     const SessionConfig& config,
                     std::array<uint8_t, 16> turn_id = {},
                     bool is_idle = false,
                     bool* kv_exhausted = nullptr);

    bool mark_session_idle(uint64_t session_id, bool idle);

    [[nodiscard]] bool next_batch(ScheduledBatch& out_batch);

    bool on_decode_token(uint64_t session_id,
                         uint32_t next_sequence_pos,
                         int32_t token_id,
                         ExecutionStatus status,
                         uint64_t generation_id,
                         std::array<uint8_t, 16> turn_id = {});

    bool on_credit(uint64_t batch_id, uint64_t generation_id);

    // Cancels a session turn and releases its paged KV reservation.
    bool cancel_session(uint64_t session_id);

    void evict_session(uint64_t session_id);

    // Drops inflight batch tracking after a ring reset/peer-loss stall so
    // abandoned credits cannot permanently consume max_inflight_batches.
    void reset_inflight_batches();

    bool preempt_for_kv_pressure(PreemptedSessionInfo& out_preempted);

    // Generation bumps fence old work and release session KV reservations.
    void set_pipeline_generation(uint64_t generation_id);

    [[nodiscard]] uint64_t pipeline_generation_id() const noexcept;
    [[nodiscard]] uint64_t stale_generation_drops() const noexcept;
    [[nodiscard]] uint32_t inflight_batches() const noexcept;
    [[nodiscard]] std::size_t active_session_count() const;
    [[nodiscard]] std::vector<uint64_t> active_session_ids() const;
    [[nodiscard]] bool has_pending_work() const;
    [[nodiscard]] std::optional<SessionConfig> session_config(uint64_t session_id) const;
    [[nodiscard]] uint64_t kv_total_pages() const noexcept;
    [[nodiscard]] uint64_t kv_used_pages() const;
    [[nodiscard]] uint64_t kv_used_bytes() const;
    [[nodiscard]] std::optional<PagedKvStats> kv_stats() const;

private:
    struct SessionState {
        uint64_t session_id = 0;
        std::string session_id_str{};
        std::array<uint8_t, 16> turn_id{};
        uint32_t sequence_id = 0;
        SessionConfig config{};
        std::vector<int32_t> prompt_tokens{};
        size_t prefill_offset = 0;
        bool decode_ready = false;
        int32_t pending_decode_token = 0;
        uint32_t next_decode_pos = 0;
        bool awaiting_token = false;
        bool is_idle = false;
        bool turn_cancelled = false;
        bool started = false;
        bool needs_truncate = false;
        uint64_t submit_seq = 0;
        uint64_t admission_seq = 0;
        uint64_t decode_ready_seq = 0;
        uint64_t last_activity_seq = 0;
        uint32_t preemption_count = 0;
        // Tokens committed from OK decode returns (fed-back context tokens).
        std::vector<int32_t> committed_tokens{};
    };

    struct CancelledTurnKey {
        uint64_t session_id = 0;
        std::array<uint8_t, 16> turn_id{};
        bool operator==(const CancelledTurnKey& other) const noexcept {
            return session_id == other.session_id && turn_id == other.turn_id;
        }
    };
    struct CancelledTurnKeyHash {
        std::size_t operator()(const CancelledTurnKey& key) const noexcept {
            std::size_t h = std::hash<uint64_t>{}(key.session_id);
            for (uint8_t b : key.turn_id) {
                h ^= static_cast<std::size_t>(b) + 0x9e3779b9u + (h << 6u) + (h >> 2u);
            }
            return h;
        }
    };

    BatchSchedulerConfig config_{};
    std::unique_ptr<PagedKvAllocator> kv_allocator_{};
    mutable std::mutex mutex_{};
    std::atomic<uint64_t> pipeline_generation_atomic_{1u};
    std::atomic<uint64_t> stale_generation_drops_atomic_{0u};
    std::atomic<uint32_t> inflight_batches_atomic_{0u};
    uint64_t next_batch_id_ = 1u;
    uint32_t next_sequence_id_ = 0u;
    uint64_t sequence_counter_ = 0u;
    std::unordered_map<uint64_t, SessionState> sessions_{};
    std::unordered_map<uint64_t, uint32_t> preemption_counts_{};
    std::unordered_set<uint64_t> inflight_batch_ids_{};
    // §6.3 rule 3: tombstone (session_id, turn_id) for cancelled turns so stale
    // ring returns cannot pollute a subsequent turn on the same session_id.
    std::unordered_set<CancelledTurnKey, CancelledTurnKeyHash> cancelled_turns_{};
};

} // namespace gpumesh
