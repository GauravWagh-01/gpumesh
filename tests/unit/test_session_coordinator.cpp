#include <cstdint>
#include <iostream>
#include <string>
#include <unordered_set>
#include <vector>

#include "gpumesh/session_coordinator.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

gpumesh::SessionConfig make_config(uint32_t context_length = 2048, uint32_t max_tokens = 64) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = context_length;
    cfg.batch_size = 1;
    cfg.stop.max_tokens = max_tokens;
    cfg.stop.eos_token_ids = {128001, 128009};
    return cfg;
}

void test_transition_matrix() {
    using S = gpumesh::SessionState;

    // Valid transitions from PROTOCOLS.md Section 5.
    CHECK(gpumesh::is_valid_session_transition(S::CREATED, S::ALLOCATING));
    CHECK(gpumesh::is_valid_session_transition(S::CREATED, S::EXPIRED));
    CHECK(gpumesh::is_valid_session_transition(S::CREATED, S::CANCELLED));

    CHECK(gpumesh::is_valid_session_transition(S::ALLOCATING, S::PREFILLING));
    CHECK(gpumesh::is_valid_session_transition(S::ALLOCATING, S::ALLOCATION_FAILED));
    CHECK(gpumesh::is_valid_session_transition(S::ALLOCATING, S::CANCELLED));
    CHECK(gpumesh::is_valid_session_transition(S::ALLOCATING, S::EXPIRED));

    CHECK(gpumesh::is_valid_session_transition(S::PREFILLING, S::READY));
    CHECK(gpumesh::is_valid_session_transition(S::PREFILLING, S::PREFILL_FAILED));
    CHECK(gpumesh::is_valid_session_transition(S::PREFILLING, S::WORKER_LOST));
    CHECK(gpumesh::is_valid_session_transition(S::PREFILLING, S::RECOVERY_REQUIRED));
    CHECK(gpumesh::is_valid_session_transition(S::PREFILLING, S::CANCELLED));

    CHECK(gpumesh::is_valid_session_transition(S::READY, S::DECODING));
    CHECK(gpumesh::is_valid_session_transition(S::READY, S::COMPLETED));
    CHECK(gpumesh::is_valid_session_transition(S::READY, S::WORKER_LOST));
    CHECK(gpumesh::is_valid_session_transition(S::READY, S::CANCELLED));

    CHECK(gpumesh::is_valid_session_transition(S::DECODING, S::DECODING));
    CHECK(gpumesh::is_valid_session_transition(S::DECODING, S::COMPLETED));
    CHECK(gpumesh::is_valid_session_transition(S::DECODING, S::WORKER_LOST));
    CHECK(gpumesh::is_valid_session_transition(S::DECODING, S::CANCELLED));

    CHECK(gpumesh::is_valid_session_transition(S::WORKER_LOST, S::RECOVERY_REQUIRED));
    CHECK(gpumesh::is_valid_session_transition(S::PREFILL_FAILED, S::RECOVERY_REQUIRED));
    CHECK(gpumesh::is_valid_session_transition(S::PREFILL_FAILED, S::EVICTED));

    CHECK(gpumesh::is_valid_session_transition(S::RECOVERY_REQUIRED, S::ALLOCATING));
    CHECK(gpumesh::is_valid_session_transition(S::RECOVERY_REQUIRED, S::EXPIRED));
    CHECK(gpumesh::is_valid_session_transition(S::RECOVERY_REQUIRED, S::CANCELLED));

    CHECK(gpumesh::is_valid_session_transition(S::COMPLETED, S::EVICTED));
    CHECK(gpumesh::is_valid_session_transition(S::CANCELLED, S::EVICTED));
    CHECK(gpumesh::is_valid_session_transition(S::ALLOCATION_FAILED, S::EVICTED));
    CHECK(gpumesh::is_valid_session_transition(S::EXPIRED, S::EVICTED));

    // Invalid transitions.
    CHECK(!gpumesh::is_valid_session_transition(S::CREATED, S::PREFILLING));
    CHECK(!gpumesh::is_valid_session_transition(S::CREATED, S::DECODING));
    CHECK(!gpumesh::is_valid_session_transition(S::ALLOCATING, S::READY));
    CHECK(!gpumesh::is_valid_session_transition(S::PREFILLING, S::DECODING));
    CHECK(!gpumesh::is_valid_session_transition(S::DECODING, S::EVICTED));
    CHECK(!gpumesh::is_valid_session_transition(S::COMPLETED, S::DECODING));
    CHECK(!gpumesh::is_valid_session_transition(S::COMPLETED, S::CANCELLED));
    CHECK(!gpumesh::is_valid_session_transition(S::WORKER_LOST, S::ALLOCATING));
    CHECK(!gpumesh::is_valid_session_transition(S::RECOVERY_REQUIRED, S::DECODING));
    CHECK(!gpumesh::is_valid_session_transition(S::EVICTED, S::CREATED));
    CHECK(!gpumesh::is_valid_session_transition(S::EVICTED, S::EVICTED));
}

void test_happy_path_lifecycle() {
    using S = gpumesh::SessionState;
    gpumesh::SessionCoordinator coord;
    std::string err;

    const std::vector<int32_t> prompt = {128000, 9906, 1917};
    CHECK(coord.create_session("s-happy", "llama3-8b-q4", "1.0.0", prompt, make_config(), err));
    CHECK(err.empty());

    auto rec = coord.get_session("s-happy");
    CHECK(rec.has_value());
    CHECK(rec->state == S::CREATED);
    CHECK(rec->model_id == "llama3-8b-q4");
    CHECK(rec->model_version == "1.0.0");
    CHECK(rec->prompt_tokens == prompt);
    CHECK(rec->committed_tokens.empty());
    CHECK(rec->sequence_pos == 0u);
    CHECK(rec->recovery_count == 0u);

    CHECK(coord.attach_pipeline("s-happy", "pipe-1", err));
    CHECK(coord.transition_state("s-happy", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-happy", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s-happy", S::READY, "", err));
    CHECK(coord.record_committed_token("s-happy", 501, 3u, err));
    CHECK(coord.transition_state("s-happy", S::DECODING, "", err));
    CHECK(coord.record_committed_token("s-happy", 502, 4u, err));
    CHECK(coord.transition_state("s-happy", S::DECODING, "", err));
    CHECK(coord.record_committed_token("s-happy", 503, 5u, err));
    CHECK(coord.transition_state("s-happy", S::COMPLETED, "eos", err));
    CHECK(coord.evict_session("s-happy", err));

    rec = coord.get_session("s-happy");
    CHECK(rec.has_value());
    CHECK(rec->state == S::EVICTED);
    CHECK(rec->pipeline_id.empty());
    CHECK((rec->committed_tokens == std::vector<int32_t>{501, 502, 503}));
    CHECK(rec->sequence_pos == 5u);
    CHECK(rec->last_error == "eos");
}

void test_create_validation_and_invalid_transitions() {
    using S = gpumesh::SessionState;
    gpumesh::SessionCoordinator coord;
    std::string err;

    CHECK(!coord.create_session("", "m", "1", {1}, make_config(), err));
    CHECK(!coord.create_session("s1", "", "1", {1}, make_config(), err));
    CHECK(!coord.create_session("s1", "m", "1", {}, make_config(), err));
    CHECK(!coord.create_session("s1", "m", "1", {1}, make_config(0u), err));

    CHECK(coord.create_session("s1", "m", "1", {10, 20}, make_config(), err));
    CHECK(!coord.create_session("s1", "m", "1", {10, 20}, make_config(), err));

    CHECK(!coord.get_session("missing").has_value());
    CHECK(!coord.transition_state("missing", S::ALLOCATING, "", err));
    CHECK(!coord.attach_pipeline("missing", "pipe-x", err));
    CHECK(!coord.attach_pipeline("s1", "", err));

    // Skip directly from CREATED to DECODING must fail.
    CHECK(!coord.transition_state("s1", S::DECODING, "", err));
    CHECK(!err.empty());
    CHECK(coord.get_session("s1")->state == S::CREATED);

    // Cannot evict from CREATED or DECODING.
    CHECK(!coord.evict_session("s1", err));
    CHECK(coord.transition_state("s1", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s1", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s1", S::READY, "", err));
    CHECK(coord.transition_state("s1", S::DECODING, "", err));
    CHECK(!coord.evict_session("s1", err));

    CHECK(coord.transition_state("s1", S::COMPLETED, "max_tokens", err));
    // Cannot cancel or resume after COMPLETED.
    CHECK(!coord.cancel_session("s1", err));
    CHECK(!coord.transition_state("s1", S::DECODING, "", err));
    CHECK(!coord.attach_pipeline("s1", "pipe-late", err));

    CHECK(coord.evict_session("s1", err));
    // EVICTED is strictly terminal.
    CHECK(!coord.evict_session("s1", err));
    CHECK(!coord.cancel_session("s1", err));
    CHECK(!coord.transition_state("s1", S::ALLOCATING, "", err));
}

void test_monotonic_sequence_pos_and_token_validation() {
    using S = gpumesh::SessionState;
    gpumesh::SessionCoordinator coord;
    std::string err;

    CHECK(coord.create_session("s-tok", "m", "1", {1, 2, 3}, make_config(), err));

    // Cannot commit before READY/DECODING.
    CHECK(!coord.record_committed_token("s-tok", 10, 3u, err));

    CHECK(coord.transition_state("s-tok", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-tok", S::PREFILLING, "", err));
    CHECK(!coord.record_committed_token("s-tok", 10, 3u, err));

    CHECK(coord.transition_state("s-tok", S::READY, "", err));
    // Negative token ID rejected (signed int32_t contract).
    CHECK(!coord.record_committed_token("s-tok", -1, 3u, err));

    CHECK(coord.record_committed_token("s-tok", 100, 3u, err));
    CHECK(coord.transition_state("s-tok", S::DECODING, "", err));

    // Duplicate and regressing sequence_pos rejected.
    CHECK(!coord.record_committed_token("s-tok", 101, 3u, err));
    CHECK(!coord.record_committed_token("s-tok", 101, 2u, err));
    CHECK(coord.get_session("s-tok")->committed_tokens.size() == 1u);

    // Strictly advancing sequence_pos accepted.
    CHECK(coord.record_committed_token("s-tok", 101, 4u, err));
    CHECK(coord.record_committed_token("s-tok", 102, 7u, err)); // gap allowed if monotonic
    CHECK(!coord.record_committed_token("s-tok", 103, 7u, err));
    CHECK(!coord.record_committed_token("s-tok", 103, 6u, err));

    auto rec = coord.get_session("s-tok");
    CHECK(rec.has_value());
    CHECK((rec->committed_tokens == std::vector<int32_t>{100, 101, 102}));
    CHECK(rec->sequence_pos == 7u);
}

void test_adr010_worker_failure_and_recovery() {
    using S = gpumesh::SessionState;
    gpumesh::SessionCoordinator coord;
    std::string err;

    const std::vector<int32_t> prompt = {11, 22, 33, 44};

    // Session A: active DECODING on affected pipeline "pipe-A" (2 committed tokens).
    CHECK(coord.create_session("s-rec", "llama3-8b", "1.0", prompt, make_config(), err));
    CHECK(coord.attach_pipeline("s-rec", "pipe-A", err));
    CHECK(coord.transition_state("s-rec", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-rec", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s-rec", S::READY, "", err));
    CHECK(coord.record_committed_token("s-rec", 101, 4u, err));
    CHECK(coord.transition_state("s-rec", S::DECODING, "", err));
    CHECK(coord.record_committed_token("s-rec", 102, 5u, err));

    // Session B: active DECODING on unaffected pipeline "pipe-B".
    CHECK(coord.create_session("s-safe", "llama3-8b", "1.0", {7, 8}, make_config(), err));
    CHECK(coord.attach_pipeline("s-safe", "pipe-B", err));
    CHECK(coord.transition_state("s-safe", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-safe", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s-safe", S::READY, "", err));
    CHECK(coord.transition_state("s-safe", S::DECODING, "", err));

    // Session C: already COMPLETED on affected pipeline "pipe-A" (must remain untouched).
    CHECK(coord.create_session("s-done", "llama3-8b", "1.0", {9}, make_config(), err));
    CHECK(coord.attach_pipeline("s-done", "pipe-A", err));
    CHECK(coord.transition_state("s-done", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-done", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s-done", S::READY, "", err));
    CHECK(coord.transition_state("s-done", S::COMPLETED, "eos", err));

    // Simulate loss of worker-2 hosting pipe-A.
    const std::unordered_set<std::string> failed_pipelines = {"pipe-A"};
    const auto affected = coord.handle_worker_failure("worker-2", failed_pipelines);
    CHECK((affected == std::vector<std::string>{"s-rec"}));

    CHECK(coord.get_session("s-rec")->state == S::RECOVERY_REQUIRED);
    CHECK(!coord.get_session("s-rec")->last_error.empty());
    CHECK(coord.get_session("s-safe")->state == S::DECODING);
    CHECK(coord.get_session("s-done")->state == S::COMPLETED);

    // begin_recovery rejected for sessions not in RECOVERY_REQUIRED or empty pipeline ID.
    std::vector<int32_t> replay;
    CHECK(!coord.begin_recovery("s-safe", "pipe-C", replay, err));
    CHECK(!coord.begin_recovery("s-rec", "", replay, err));

    // Recover onto a replacement pipeline with potentially different layer boundaries.
    CHECK(coord.begin_recovery("s-rec", "pipe-A-rebalanced", replay, err));
    const std::vector<int32_t> expected_replay = {11, 22, 33, 44, 101, 102};
    CHECK(replay == expected_replay);

    auto rec = coord.get_session("s-rec");
    CHECK(rec.has_value());
    CHECK(rec->state == S::ALLOCATING);
    CHECK(rec->pipeline_id == "pipe-A-rebalanced");
    CHECK(rec->recovery_count == 1u);
    CHECK(rec->last_error.empty());

    // Continue execution after re-prefill on replacement pipeline.
    CHECK(coord.transition_state("s-rec", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s-rec", S::READY, "", err));
    CHECK(coord.transition_state("s-rec", S::DECODING, "", err));
    CHECK(!coord.record_committed_token("s-rec", 103, 5u, err)); // must be > 5
    CHECK(coord.record_committed_token("s-rec", 103, 6u, err));
    CHECK(coord.transition_state("s-rec", S::COMPLETED, "eos", err));
    CHECK(coord.evict_session("s-rec", err));
    CHECK(coord.get_session("s-rec")->state == S::EVICTED);
}

void test_cancel_and_evict_states() {
    using S = gpumesh::SessionState;
    gpumesh::SessionCoordinator coord;
    std::string err;

    // Cancel from DECODING -> CANCELLED -> EVICTED.
    CHECK(coord.create_session("s-cancel", "m", "1", {1, 2}, make_config(), err));
    CHECK(coord.transition_state("s-cancel", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-cancel", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s-cancel", S::READY, "", err));
    CHECK(coord.transition_state("s-cancel", S::DECODING, "", err));
    CHECK(coord.cancel_session("s-cancel", err));
    CHECK(coord.get_session("s-cancel")->state == S::CANCELLED);
    CHECK(!coord.record_committed_token("s-cancel", 99, 2u, err));
    CHECK(coord.evict_session("s-cancel", err));
    CHECK(coord.get_session("s-cancel")->state == S::EVICTED);

    // Evict from ALLOCATION_FAILED.
    CHECK(coord.create_session("s-alloc-fail", "m", "1", {1}, make_config(), err));
    CHECK(coord.transition_state("s-alloc-fail", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-alloc-fail", S::ALLOCATION_FAILED, "oom", err));
    CHECK(coord.evict_session("s-alloc-fail", err));
    CHECK(coord.get_session("s-alloc-fail")->state == S::EVICTED);

    // Evict from PREFILL_FAILED.
    CHECK(coord.create_session("s-prefill-fail", "m", "1", {1}, make_config(), err));
    CHECK(coord.transition_state("s-prefill-fail", S::ALLOCATING, "", err));
    CHECK(coord.transition_state("s-prefill-fail", S::PREFILLING, "", err));
    CHECK(coord.transition_state("s-prefill-fail", S::PREFILL_FAILED, "nan", err));
    CHECK(coord.evict_session("s-prefill-fail", err));
    CHECK(coord.get_session("s-prefill-fail")->state == S::EVICTED);

    // Evict from EXPIRED.
    CHECK(coord.create_session("s-exp", "m", "1", {1}, make_config(), err));
    CHECK(coord.transition_state("s-exp", S::EXPIRED, "queue_ttl", err));
    CHECK(coord.evict_session("s-exp", err));
    CHECK(coord.get_session("s-exp")->state == S::EVICTED);
}

} // namespace

int main() {
    test_transition_matrix();
    test_happy_path_lifecycle();
    test_create_validation_and_invalid_transitions();
    test_monotonic_sequence_pos_and_token_validation();
    test_adr010_worker_failure_and_recovery();
    test_cancel_and_evict_states();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all SessionCoordinator unit tests passed.\n";
    return 0;
}
