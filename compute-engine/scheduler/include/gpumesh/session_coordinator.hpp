#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpumesh/types.hpp"

namespace gpumesh {

// Canonical inference session lifecycle states (v1.2-frozen Section 6).
enum class SessionState : uint8_t {
    CREATED = 0,
    ALLOCATING = 1,
    PREFILLING = 2,
    READY = 3,
    DECODING = 4,
    COMPLETED = 5,
    EVICTED = 6,
    ALLOCATION_FAILED = 7,
    PREFILL_FAILED = 8,
    WORKER_LOST = 9,
    RECOVERY_REQUIRED = 10,
    CANCELLED = 11,
    EXPIRED = 12,
};

[[nodiscard]] const char* session_state_name(SessionState state) noexcept;

// Enforces the frozen transition table in docs/api/PROTOCOLS.md Section 5.
[[nodiscard]] bool is_valid_session_transition(SessionState from, SessionState to) noexcept;

struct SessionRecord {
    std::string session_id{};
    std::string model_id{};
    std::string model_version{};
    std::string pipeline_id{};
    SessionState state = SessionState::CREATED;
    SessionConfig config{};
    std::vector<int32_t> prompt_tokens{};
    std::vector<int32_t> committed_tokens{};
    uint32_t sequence_pos = 0;
    uint32_t recovery_count = 0;
    std::string last_error{};
};

class SessionCoordinator {
public:
    bool create_session(const std::string& session_id,
                        const std::string& model_id,
                        const std::string& model_version,
                        const std::vector<int32_t>& prompt_tokens,
                        const SessionConfig& config,
                        std::string& err_out);

    bool transition_state(const std::string& session_id,
                          SessionState next_state,
                          const std::string& reason,
                          std::string& err_out);

    bool attach_pipeline(const std::string& session_id,
                         const std::string& pipeline_id,
                         std::string& err_out);

    bool record_committed_token(const std::string& session_id,
                                int32_t token_id,
                                uint32_t sequence_pos,
                                std::string& err_out);

    std::vector<std::string> handle_worker_failure(
        const std::string& worker_id,
        const std::unordered_set<std::string>& affected_pipeline_ids);

    bool begin_recovery(const std::string& session_id,
                        const std::string& new_pipeline_id,
                        std::vector<int32_t>& replay_tokens_out,
                        std::string& err_out);

    bool cancel_session(const std::string& session_id, std::string& err_out);

    bool evict_session(const std::string& session_id, std::string& err_out);

    [[nodiscard]] std::optional<SessionRecord> get_session(const std::string& session_id) const;

private:
    mutable std::mutex mutex_;
    std::unordered_map<std::string, SessionRecord> sessions_;
};

} // namespace gpumesh
