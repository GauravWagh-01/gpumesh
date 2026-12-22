#include "gpumesh/session_coordinator.hpp"

#include <algorithm>
#include <string>

namespace gpumesh {

const char* session_state_name(SessionState state) noexcept {
    switch (state) {
        case SessionState::CREATED:
            return "CREATED";
        case SessionState::ALLOCATING:
            return "ALLOCATING";
        case SessionState::PREFILLING:
            return "PREFILLING";
        case SessionState::READY:
            return "READY";
        case SessionState::DECODING:
            return "DECODING";
        case SessionState::COMPLETED:
            return "COMPLETED";
        case SessionState::EVICTED:
            return "EVICTED";
        case SessionState::ALLOCATION_FAILED:
            return "ALLOCATION_FAILED";
        case SessionState::PREFILL_FAILED:
            return "PREFILL_FAILED";
        case SessionState::WORKER_LOST:
            return "WORKER_LOST";
        case SessionState::RECOVERY_REQUIRED:
            return "RECOVERY_REQUIRED";
        case SessionState::CANCELLED:
            return "CANCELLED";
        case SessionState::EXPIRED:
            return "EXPIRED";
    }
    return "UNKNOWN";
}

bool is_valid_session_transition(SessionState from, SessionState to) noexcept {
    switch (from) {
        case SessionState::CREATED:
            return to == SessionState::ALLOCATING ||
                   to == SessionState::EXPIRED ||
                   to == SessionState::CANCELLED;

        case SessionState::ALLOCATING:
            return to == SessionState::PREFILLING ||
                   to == SessionState::ALLOCATION_FAILED ||
                   to == SessionState::CANCELLED ||
                   to == SessionState::EXPIRED;

        case SessionState::PREFILLING:
            return to == SessionState::READY ||
                   to == SessionState::PREFILL_FAILED ||
                   to == SessionState::WORKER_LOST ||
                   to == SessionState::RECOVERY_REQUIRED ||
                   to == SessionState::CANCELLED;

        case SessionState::READY:
            return to == SessionState::DECODING ||
                   to == SessionState::COMPLETED ||
                   to == SessionState::WORKER_LOST ||
                   to == SessionState::CANCELLED;

        case SessionState::DECODING:
            return to == SessionState::DECODING ||
                   to == SessionState::COMPLETED ||
                   to == SessionState::WORKER_LOST ||
                   to == SessionState::CANCELLED;

        case SessionState::WORKER_LOST:
            return to == SessionState::RECOVERY_REQUIRED;

        case SessionState::PREFILL_FAILED:
            return to == SessionState::RECOVERY_REQUIRED ||
                   to == SessionState::EVICTED;

        case SessionState::RECOVERY_REQUIRED:
            return to == SessionState::ALLOCATING ||
                   to == SessionState::EXPIRED ||
                   to == SessionState::CANCELLED;

        case SessionState::COMPLETED:
        case SessionState::CANCELLED:
        case SessionState::ALLOCATION_FAILED:
        case SessionState::EXPIRED:
            return to == SessionState::EVICTED;

        case SessionState::EVICTED:
            return false;
    }
    return false;
}

bool SessionCoordinator::create_session(const std::string& session_id,
                                        const std::string& model_id,
                                        const std::string& model_version,
                                        const std::vector<int32_t>& prompt_tokens,
                                        const SessionConfig& config,
                                        std::string& err_out) {
    err_out.clear();

    if (session_id.empty()) {
        err_out = "session_id must not be empty";
        return false;
    }
    if (model_id.empty()) {
        err_out = "model_id must not be empty";
        return false;
    }
    if (prompt_tokens.empty()) {
        err_out = "prompt_tokens must not be empty";
        return false;
    }
    if (config.context_length == 0u) {
        err_out = "context_length must be greater than zero";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    if (sessions_.find(session_id) != sessions_.end()) {
        err_out = "session_id already exists: " + session_id;
        return false;
    }

    SessionRecord record{};
    record.session_id = session_id;
    record.model_id = model_id;
    record.model_version = model_version;
    record.state = SessionState::CREATED;
    record.config = config;
    record.prompt_tokens = prompt_tokens;
    record.sequence_pos = 0u;
    record.recovery_count = 0u;

    sessions_.emplace(session_id, std::move(record));
    return true;
}

bool SessionCoordinator::transition_state(const std::string& session_id,
                                          SessionState next_state,
                                          const std::string& reason,
                                          std::string& err_out) {
    err_out.clear();

    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        err_out = "session not found: " + session_id;
        return false;
    }

    SessionRecord& record = it->second;
    if (!is_valid_session_transition(record.state, next_state)) {
        err_out = std::string("invalid session state transition: ") +
                  session_state_name(record.state) + " -> " +
                  session_state_name(next_state);
        return false;
    }

    record.state = next_state;
    if (!reason.empty()) {
        record.last_error = reason;
    }
    return true;
}

bool SessionCoordinator::attach_pipeline(const std::string& session_id,
                                         const std::string& pipeline_id,
                                         std::string& err_out) {
    err_out.clear();

    if (pipeline_id.empty()) {
        err_out = "pipeline_id must not be empty";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        err_out = "session not found: " + session_id;
        return false;
    }

    SessionRecord& record = it->second;
    switch (record.state) {
        case SessionState::COMPLETED:
        case SessionState::CANCELLED:
        case SessionState::EXPIRED:
        case SessionState::EVICTED:
            err_out = std::string("cannot attach pipeline in state: ") +
                      session_state_name(record.state);
            return false;
        default:
            break;
    }

    record.pipeline_id = pipeline_id;
    return true;
}

bool SessionCoordinator::record_committed_token(const std::string& session_id,
                                                int32_t token_id,
                                                uint32_t sequence_pos,
                                                std::string& err_out) {
    err_out.clear();

    if (token_id < 0) {
        err_out = "token_id must be non-negative (ERR_INVALID_TOKEN_ID)";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        err_out = "session not found: " + session_id;
        return false;
    }

    SessionRecord& record = it->second;
    if (record.state != SessionState::READY && record.state != SessionState::DECODING) {
        err_out = std::string("cannot commit token in state: ") +
                  session_state_name(record.state);
        return false;
    }

    if (record.committed_tokens.empty()) {
        if (sequence_pos < record.sequence_pos) {
            err_out = "non-monotonic sequence_pos: expected >= " +
                      std::to_string(record.sequence_pos) + ", got " +
                      std::to_string(sequence_pos);
            return false;
        }
    } else if (sequence_pos <= record.sequence_pos) {
        err_out = "non-monotonic sequence_pos: expected > " +
                  std::to_string(record.sequence_pos) + ", got " +
                  std::to_string(sequence_pos);
        return false;
    }

    record.committed_tokens.push_back(token_id);
    record.sequence_pos = sequence_pos;
    return true;
}

std::vector<std::string> SessionCoordinator::handle_worker_failure(
    const std::string& worker_id,
    const std::unordered_set<std::string>& affected_pipeline_ids) {
    std::vector<std::string> affected_sessions;
    if (affected_pipeline_ids.empty()) {
        return affected_sessions;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& [session_id, record] : sessions_) {
        if (record.pipeline_id.empty()) {
            continue;
        }
        if (affected_pipeline_ids.find(record.pipeline_id) == affected_pipeline_ids.end()) {
            continue;
        }
        if (!is_valid_session_transition(record.state, SessionState::WORKER_LOST)) {
            continue;
        }

        record.state = SessionState::WORKER_LOST;
        if (!is_valid_session_transition(record.state, SessionState::RECOVERY_REQUIRED)) {
            continue;
        }
        record.state = SessionState::RECOVERY_REQUIRED;
        record.last_error = "worker lost: " +
                            (worker_id.empty() ? std::string("unknown") : worker_id) +
                            " (pipeline: " + record.pipeline_id + ")";
        affected_sessions.push_back(session_id);
    }

    std::sort(affected_sessions.begin(), affected_sessions.end());
    return affected_sessions;
}

bool SessionCoordinator::begin_recovery(const std::string& session_id,
                                        const std::string& new_pipeline_id,
                                        std::vector<int32_t>& replay_tokens_out,
                                        std::string& err_out) {
    replay_tokens_out.clear();
    err_out.clear();

    if (new_pipeline_id.empty()) {
        err_out = "new_pipeline_id must not be empty";
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        err_out = "session not found: " + session_id;
        return false;
    }

    SessionRecord& record = it->second;
    if (record.state != SessionState::RECOVERY_REQUIRED ||
        !is_valid_session_transition(record.state, SessionState::ALLOCATING)) {
        err_out = std::string("session is not in RECOVERY_REQUIRED state: ") +
                  session_state_name(record.state);
        return false;
    }

    replay_tokens_out.reserve(record.prompt_tokens.size() + record.committed_tokens.size());
    replay_tokens_out.insert(replay_tokens_out.end(),
                             record.prompt_tokens.begin(),
                             record.prompt_tokens.end());
    replay_tokens_out.insert(replay_tokens_out.end(),
                             record.committed_tokens.begin(),
                             record.committed_tokens.end());

    record.pipeline_id = new_pipeline_id;
    ++record.recovery_count;
    record.state = SessionState::ALLOCATING;
    record.last_error.clear();
    return true;
}

bool SessionCoordinator::cancel_session(const std::string& session_id, std::string& err_out) {
    return transition_state(session_id, SessionState::CANCELLED, "cancelled", err_out);
}

bool SessionCoordinator::evict_session(const std::string& session_id, std::string& err_out) {
    err_out.clear();

    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        err_out = "session not found: " + session_id;
        return false;
    }

    SessionRecord& record = it->second;
    if (!is_valid_session_transition(record.state, SessionState::EVICTED)) {
        err_out = std::string("invalid session state transition: ") +
                  session_state_name(record.state) + " -> EVICTED";
        return false;
    }

    record.state = SessionState::EVICTED;
    record.pipeline_id.clear();
    return true;
}

std::optional<SessionRecord> SessionCoordinator::get_session(
    const std::string& session_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return std::nullopt;
    }
    return it->second;
}

} // namespace gpumesh
