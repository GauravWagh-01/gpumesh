#include "gpumesh/batch_scheduler.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <utility>

namespace gpumesh {

namespace {

[[nodiscard]] bool is_zero_turn_id(const std::array<uint8_t, 16>& turn_id) noexcept {
    for (uint8_t b : turn_id) {
        if (b != 0u) {
            return false;
        }
    }
    return true;
}

} // namespace

BatchScheduler::BatchScheduler(BatchSchedulerConfig config)
    : config_(config),
      pipeline_generation_atomic_(config.pipeline_generation_id) {
    if (config_.kv_total_pages > 0u) {
        PagedKvConfig kv_cfg{};
        kv_cfg.tokens_per_page = config_.kv_tokens_per_page > 0u ? config_.kv_tokens_per_page : 1u;
        kv_cfg.page_bytes = config_.kv_page_bytes > 0u ? config_.kv_page_bytes : 1u;
        kv_cfg.total_pages = config_.kv_total_pages;
        kv_allocator_ = std::make_unique<PagedKvAllocator>(kv_cfg);
    }
}

bool BatchScheduler::submit_turn(uint64_t session_id,
                                 const std::vector<int32_t>& prompt_tokens,
                                 const SessionConfig& config,
                                 std::array<uint8_t, 16> turn_id,
                                 bool is_idle,
                                 bool* kv_exhausted) {
    if (kv_exhausted != nullptr) {
        *kv_exhausted = false;
    }
    if (prompt_tokens.empty() || config.context_length == 0u ||
        prompt_tokens.size() > static_cast<std::size_t>(config.context_length)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto existing = sessions_.find(session_id);
    if (existing != sessions_.end()) {
        SessionState& state = existing->second;
        const bool turn_active =
            !state.is_idle && !state.turn_cancelled &&
            (state.prefill_offset < state.prompt_tokens.size() ||
             state.decode_ready ||
             state.awaiting_token);
        if (turn_active) {
            return false;
        }

        // Reserve KV capacity before mutating the existing turn state so a
        // failed resubmit leaves the idle session exactly as it was.
        if (kv_allocator_ &&
            !kv_allocator_->ensure_capacity(session_id, config.context_length)) {
            if (kv_exhausted != nullptr) {
                *kv_exhausted = true;
            }
            return false;
        }

        state.turn_id = turn_id;
        state.config = config;
        state.prompt_tokens = prompt_tokens;
        state.prefill_offset = 0;
        state.decode_ready = false;
        state.pending_decode_token = 0;
        state.next_decode_pos = 0;
        state.awaiting_token = false;
        state.is_idle = is_idle;
        state.turn_cancelled = false;
        state.started = false;
        state.needs_truncate = true;
        state.submit_seq = ++sequence_counter_;
        state.last_activity_seq = state.submit_seq;
        state.committed_tokens.clear();
        return true;
    }

    if (kv_allocator_ && !kv_allocator_->allocate_session(session_id, config.context_length)) {
        if (kv_exhausted != nullptr) {
            *kv_exhausted = true;
        }
        return false;
    }

    SessionState state{};
    state.session_id = session_id;
    state.session_id_str = std::to_string(session_id);
    state.turn_id = turn_id;
    state.sequence_id = next_sequence_id_++;
    state.config = config;
    state.prompt_tokens = prompt_tokens;
    state.prefill_offset = 0;
    state.decode_ready = false;
    state.pending_decode_token = 0;
    state.next_decode_pos = 0;
    state.awaiting_token = false;
    state.is_idle = is_idle;
    state.turn_cancelled = false;
    state.started = false;
    state.needs_truncate = false;
    state.submit_seq = ++sequence_counter_;
    state.admission_seq = state.submit_seq;
    state.last_activity_seq = state.submit_seq;

    const auto p_it = preemption_counts_.find(session_id);
    if (p_it != preemption_counts_.end()) {
        state.preemption_count = p_it->second;
    }

    sessions_.emplace(session_id, std::move(state));
    return true;
}

bool BatchScheduler::mark_session_idle(uint64_t session_id, bool idle) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }
    it->second.is_idle = idle;
    it->second.last_activity_seq = ++sequence_counter_;
    return true;
}

bool BatchScheduler::next_batch(ScheduledBatch& out_batch) {
    out_batch = ScheduledBatch{};

    std::lock_guard<std::mutex> lock(mutex_);
    if (config_.n_batch == 0u ||
        config_.max_batch_sequences == 0u ||
        inflight_batch_ids_.size() >= config_.max_inflight_batches) {
        return false;
    }

    std::vector<SessionState*> decode_candidates;
    std::vector<SessionState*> prefill_candidates;
    decode_candidates.reserve(sessions_.size());
    prefill_candidates.reserve(sessions_.size());

    for (auto& kv : sessions_) {
        SessionState& s = kv.second;
        if (s.is_idle || s.turn_cancelled) {
            continue;
        }
        if (s.decode_ready) {
            decode_candidates.push_back(&s);
        } else if (s.prefill_offset < s.prompt_tokens.size()) {
            prefill_candidates.push_back(&s);
        }
    }

    if (decode_candidates.empty() && prefill_candidates.empty()) {
        return false;
    }

    std::sort(decode_candidates.begin(), decode_candidates.end(),
              [](const SessionState* a, const SessionState* b) {
                  return a->decode_ready_seq < b->decode_ready_seq;
              });
    std::sort(prefill_candidates.begin(), prefill_candidates.end(),
              [](const SessionState* a, const SessionState* b) {
                  return a->submit_seq < b->submit_seq;
              });

    uint32_t remaining_tokens = config_.n_batch;
    uint32_t remaining_seqs = config_.max_batch_sequences;

    uint32_t reserved_prefill_tokens = 0u;
    uint32_t reserved_prefill_seqs = 0u;
    if (!prefill_candidates.empty() &&
        config_.min_prefill_tokens_per_batch > 0u &&
        config_.n_batch > config_.min_prefill_tokens_per_batch) {
        size_t total_waiting_prefill = 0u;
        for (const SessionState* s : prefill_candidates) {
            total_waiting_prefill += (s->prompt_tokens.size() - s->prefill_offset);
        }
        reserved_prefill_tokens = static_cast<uint32_t>(std::min<size_t>(
            total_waiting_prefill,
            static_cast<size_t>(config_.min_prefill_tokens_per_batch)));
        if (config_.max_batch_sequences > 1u && reserved_prefill_tokens > 0u) {
            reserved_prefill_seqs = 1u;
        }
    }

    const uint32_t decode_token_budget = remaining_tokens - reserved_prefill_tokens;
    const uint32_t decode_seq_budget = remaining_seqs - reserved_prefill_seqs;

    uint32_t decode_count = 0u;
    for (SessionState* s : decode_candidates) {
        if (decode_count >= decode_seq_budget || decode_count >= decode_token_budget) {
            break;
        }
        ScheduledBatchEntry entry{};
        entry.session_id = s->session_id;
        entry.session_id_str = s->session_id_str;
        entry.turn_id = s->turn_id;
        entry.sequence_id = s->sequence_id;
        entry.sequence_pos = s->next_decode_pos;
        entry.phase = BatchPhase::DECODE;
        entry.output_requested = true;
        entry.truncate = false;
        entry.tokens = {s->pending_decode_token};

        s->decode_ready = false;
        s->awaiting_token = true;
        s->started = true;
        s->last_activity_seq = ++sequence_counter_;

        out_batch.entries.push_back(std::move(entry));
        ++decode_count;
        --remaining_tokens;
        --remaining_seqs;
    }

    uint32_t prefill_budget = remaining_tokens;
    if (decode_count > 0u) {
        const uint32_t cap = std::max(config_.max_prefill_per_decode_batch,
                                      reserved_prefill_tokens);
        prefill_budget = std::min(prefill_budget, cap);
    }

    for (SessionState* s : prefill_candidates) {
        if (remaining_seqs == 0u || prefill_budget == 0u) {
            break;
        }
        const size_t remaining_prompt = s->prompt_tokens.size() - s->prefill_offset;
        const uint32_t per_session_cap =
            (config_.prefill_chunk_size > 0u) ? config_.prefill_chunk_size : prefill_budget;
        const uint32_t chunk_len = static_cast<uint32_t>(std::min<size_t>({
            remaining_prompt,
            static_cast<size_t>(per_session_cap),
            static_cast<size_t>(prefill_budget),
        }));
        if (chunk_len == 0u) {
            continue;
        }

        const bool is_final_chunk =
            (s->prefill_offset + static_cast<size_t>(chunk_len) == s->prompt_tokens.size());

        ScheduledBatchEntry entry{};
        entry.session_id = s->session_id;
        entry.session_id_str = s->session_id_str;
        entry.turn_id = s->turn_id;
        entry.sequence_id = s->sequence_id;
        entry.sequence_pos = static_cast<uint32_t>(s->prefill_offset);
        entry.phase = BatchPhase::PREFILL;
        entry.output_requested = is_final_chunk;
        entry.truncate = (s->prefill_offset == 0u && s->needs_truncate);
        if (entry.truncate) {
            s->needs_truncate = false;
        }
        const auto start_it =
            s->prompt_tokens.begin() + static_cast<std::ptrdiff_t>(s->prefill_offset);
        const auto end_it =
            start_it + static_cast<std::ptrdiff_t>(chunk_len);
        entry.tokens.assign(start_it, end_it);

        s->prefill_offset += static_cast<size_t>(chunk_len);
        s->started = true;
        if (is_final_chunk) {
            s->awaiting_token = true;
        }
        s->last_activity_seq = ++sequence_counter_;

        out_batch.entries.push_back(std::move(entry));
        prefill_budget -= chunk_len;
        remaining_tokens -= chunk_len;
        --remaining_seqs;
    }

    if (out_batch.entries.empty()) {
        return false;
    }

    out_batch.batch_id = next_batch_id_++;
    out_batch.pipeline_generation_id = config_.pipeline_generation_id;
    inflight_batch_ids_.insert(out_batch.batch_id);
    inflight_batches_atomic_.store(static_cast<uint32_t>(inflight_batch_ids_.size()),
                                   std::memory_order_release);
    return true;
}

bool BatchScheduler::on_decode_token(uint64_t session_id,
                                     uint32_t next_sequence_pos,
                                     int32_t token_id,
                                     ExecutionStatus status,
                                     uint64_t generation_id,
                                     std::array<uint8_t, 16> turn_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (generation_id != config_.pipeline_generation_id) {
        stale_generation_drops_atomic_.fetch_add(1u, std::memory_order_acq_rel);
        return false;
    }

    if (!is_zero_turn_id(turn_id) &&
        cancelled_turns_.find(CancelledTurnKey{session_id, turn_id}) != cancelled_turns_.end()) {
        return false;
    }

    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }

    SessionState& s = it->second;
    if (s.turn_cancelled || !s.awaiting_token) {
        return false;
    }
    if (!is_zero_turn_id(s.turn_id) && !is_zero_turn_id(turn_id) && s.turn_id != turn_id) {
        return false;
    }

    s.awaiting_token = false;
    s.last_activity_seq = ++sequence_counter_;

    if (status == ExecutionStatus::ERROR) {
        s.decode_ready = false;
        s.is_idle = true;
        return true;
    }

    if (status == ExecutionStatus::STOP_EOS || status == ExecutionStatus::STOP_MAX_TOKENS) {
        // DECODE_COMPLETE carries no token payload; never record a placeholder
        // token. The stopping token is not fed back into the KV cache.
        s.decode_ready = false;
        s.is_idle = true;
        return true;
    }

    s.committed_tokens.push_back(token_id);
    s.pending_decode_token = token_id;
    s.next_decode_pos = next_sequence_pos;
    s.decode_ready = true;
    s.decode_ready_seq = s.last_activity_seq;
    return true;
}

bool BatchScheduler::on_credit(uint64_t batch_id, uint64_t generation_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (generation_id != config_.pipeline_generation_id) {
        stale_generation_drops_atomic_.fetch_add(1u, std::memory_order_acq_rel);
        return false;
    }

    const auto erased = inflight_batch_ids_.erase(batch_id);
    if (erased == 0u) {
        return false;
    }
    inflight_batches_atomic_.store(static_cast<uint32_t>(inflight_batch_ids_.size()),
                                   std::memory_order_release);
    return true;
}

bool BatchScheduler::cancel_session(uint64_t session_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }
    if (!is_zero_turn_id(it->second.turn_id)) {
        cancelled_turns_.insert(CancelledTurnKey{session_id, it->second.turn_id});
    }
    sessions_.erase(it);
    preemption_counts_.erase(session_id);
    if (kv_allocator_) {
        (void)kv_allocator_->evict_session(session_id);
    }
    return true;
}

void BatchScheduler::evict_session(uint64_t session_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    sessions_.erase(session_id);
    preemption_counts_.erase(session_id);
    if (kv_allocator_) {
        (void)kv_allocator_->evict_session(session_id);
    }
}

void BatchScheduler::reset_inflight_batches() {
    std::lock_guard<std::mutex> lock(mutex_);
    inflight_batch_ids_.clear();
    inflight_batches_atomic_.store(0u, std::memory_order_release);
}

bool BatchScheduler::preempt_for_kv_pressure(PreemptedSessionInfo& out_preempted) {
    out_preempted = PreemptedSessionInfo{};

    std::lock_guard<std::mutex> lock(mutex_);
    if (sessions_.empty()) {
        return false;
    }

    SessionState* victim = nullptr;

    // 1. Idle sessions, least recently used first (§9.3).
    uint64_t oldest_idle_seq = std::numeric_limits<uint64_t>::max();
    for (auto& kv : sessions_) {
        SessionState& s = kv.second;
        if (s.is_idle && s.last_activity_seq < oldest_idle_seq) {
            oldest_idle_seq = s.last_activity_seq;
            victim = &s;
        }
    }

    // 2. Otherwise most recently admitted generating session (§9.3).
    if (victim == nullptr) {
        uint64_t newest_generating_admission = 0u;
        for (auto& kv : sessions_) {
            SessionState& s = kv.second;
            if (!s.is_idle && s.started && s.admission_seq >= newest_generating_admission) {
                newest_generating_admission = s.admission_seq;
                victim = &s;
            }
        }
    }

    // 3. Fallback if only unstarted queued turns exist.
    if (victim == nullptr) {
        uint64_t newest_admission = 0u;
        for (auto& kv : sessions_) {
            SessionState& s = kv.second;
            if (s.admission_seq >= newest_admission) {
                newest_admission = s.admission_seq;
                victim = &s;
            }
        }
    }

    if (victim == nullptr) {
        return false;
    }

    const uint64_t victim_id = victim->session_id;
    const bool was_idle = victim->is_idle;
    // §9.3 rule 1: normal LRU idle eviction does NOT count toward the
    // emergency preemption thrash limit (rules 3-4).
    uint32_t new_count = victim->preemption_count;
    bool kv_exhausted = false;
    if (!was_idle) {
        new_count = victim->preemption_count + 1u;
        preemption_counts_[victim_id] = new_count;
        kv_exhausted = (new_count >= config_.max_preemptions_per_session);
    }

    out_preempted.session_id = victim->session_id;
    out_preempted.session_id_str = victim->session_id_str;
    out_preempted.preemption_count = new_count;
    out_preempted.kv_exhausted = kv_exhausted;
    out_preempted.committed_tokens = std::move(victim->committed_tokens);

    sessions_.erase(victim_id);
    if (kv_allocator_) {
        (void)kv_allocator_->evict_session(victim_id);
    }
    return true;
}

void BatchScheduler::set_pipeline_generation(uint64_t generation_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (generation_id == config_.pipeline_generation_id) {
        return;
    }
    config_.pipeline_generation_id = generation_id;
    pipeline_generation_atomic_.store(generation_id, std::memory_order_release);
    next_batch_id_ = 1u;
    inflight_batch_ids_.clear();
    inflight_batches_atomic_.store(0u, std::memory_order_release);
    // Old-generation sessions can no longer complete; release their KV pages
    // so replay under the new generation starts from a clean budget.
    if (kv_allocator_) {
        for (const auto& kv : sessions_) {
            (void)kv_allocator_->evict_session(kv.first);
        }
    }
    sessions_.clear();
    preemption_counts_.clear();
    cancelled_turns_.clear();
}

uint64_t BatchScheduler::pipeline_generation_id() const noexcept {
    return pipeline_generation_atomic_.load(std::memory_order_acquire);
}

uint64_t BatchScheduler::stale_generation_drops() const noexcept {
    return stale_generation_drops_atomic_.load(std::memory_order_acquire);
}

uint32_t BatchScheduler::inflight_batches() const noexcept {
    return inflight_batches_atomic_.load(std::memory_order_acquire);
}

std::size_t BatchScheduler::active_session_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessions_.size();
}

std::vector<uint64_t> BatchScheduler::active_session_ids() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<uint64_t> ids;
    ids.reserve(sessions_.size());
    for (const auto& kv : sessions_) {
        ids.push_back(kv.first);
    }
    return ids;
}

bool BatchScheduler::has_pending_work() const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& kv : sessions_) {
        const SessionState& s = kv.second;
        if (s.is_idle || s.turn_cancelled) {
            continue;
        }
        if (s.decode_ready || s.prefill_offset < s.prompt_tokens.size()) {
            return true;
        }
    }
    return false;
}

std::optional<SessionConfig> BatchScheduler::session_config(uint64_t session_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return std::nullopt;
    }
    return it->second.config;
}

uint64_t BatchScheduler::kv_total_pages() const noexcept {
    return kv_allocator_ ? kv_allocator_->total_pages() : 0u;
}

uint64_t BatchScheduler::kv_used_pages() const {
    return kv_allocator_ ? kv_allocator_->used_pages() : 0u;
}

uint64_t BatchScheduler::kv_used_bytes() const {
    return kv_allocator_ ? kv_allocator_->used_pages() * kv_allocator_->page_bytes() : 0u;
}

std::optional<PagedKvStats> BatchScheduler::kv_stats() const {
    if (!kv_allocator_) {
        return std::nullopt;
    }
    return kv_allocator_->stats();
}

} // namespace gpumesh
