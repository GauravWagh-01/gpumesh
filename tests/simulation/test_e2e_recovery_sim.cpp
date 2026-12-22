#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "gpumesh/mock_backend.hpp"
#include "gpumesh/session_coordinator.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/worker_manager.hpp"
#include "gpumesh/worker_node.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct TokenEventRecord {
    uint64_t session_id = 0;
    uint32_t sequence_pos = 0;
    int32_t token_id = 0;
    bool is_final = false;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
};

struct FinishWaiter {
    std::mutex mutex{};
    std::condition_variable cv{};
    bool finished = false;
    uint64_t session_id = 0;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
    std::string error{};

    void notify(uint64_t sid, gpumesh::ExecutionStatus st, const std::string& err) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished = true;
            session_id = sid;
            status = st;
            error = err;
        }
        cv.notify_all();
    }

    bool wait(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [this]() { return finished; });
    }
};

struct TokenCollector {
    std::mutex mutex{};
    std::vector<TokenEventRecord> events{};

    void record(uint64_t sid,
                uint32_t pos,
                int32_t token,
                bool is_final,
                gpumesh::ExecutionStatus status) {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back(TokenEventRecord{sid, pos, token, is_final, status});
    }

    std::vector<TokenEventRecord> snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return events;
    }
};

gpumesh::WorkerRecord make_worker_record(const std::string& id,
                                         uint16_t port,
                                         uint64_t last_heartbeat_ms) {
    gpumesh::WorkerRecord rec{};
    rec.worker_id = id;
    rec.host = "127.0.0.1";
    rec.port = port;
    rec.role = gpumesh::StageRole::SINGLE;
    rec.state = gpumesh::WorkerState::AVAILABLE;
    rec.vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    rec.ram_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    rec.last_heartbeat_ms = last_heartbeat_ms;
    return rec;
}

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "sim-llama-32l";
    shard.model_version = "v1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

gpumesh::SessionConfig make_session_config(uint32_t max_tokens) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = 256;
    cfg.batch_size = 1;
    cfg.stop.max_tokens = max_tokens;
    return cfg;
}

std::shared_ptr<gpumesh::MockComputeBackend> make_backend(
    const std::vector<int32_t>& fixed_tokens,
    std::optional<uint32_t> fail_on_step = std::nullopt) {
    gpumesh::MockBackendConfig bcfg{};
    bcfg.hidden_size = 32;
    bcfg.vocab_size = 32000;
    bcfg.prefill_latency_ms = 0;
    bcfg.decode_latency_ms = 0;
    bcfg.fixed_token_sequence = fixed_tokens;
    bcfg.fail_on_step = fail_on_step;
    bcfg.fail_error_code = 500;
    bcfg.fail_error_message = "injected MIDDLE-2 failure";
    return std::make_shared<gpumesh::MockComputeBackend>(bcfg);
}

gpumesh::WorkerNodeConfig make_node_config(const std::string& id,
                                           const gpumesh::ShardAssignment& shard,
                                           const gpumesh::SessionConfig& session_cfg,
                                           FinishWaiter& waiter,
                                           TokenCollector* collector) {
    gpumesh::WorkerNodeConfig ncfg{};
    ncfg.worker_id = id;
    ncfg.role = shard.role;
    ncfg.bind_host = "127.0.0.1";
    ncfg.listen_port = 0;
    ncfg.shard = shard;
    ncfg.default_session_config = session_cfg;
    ncfg.socket_timeout_ms = 5000;
    if (collector != nullptr) {
        ncfg.on_token_event = [collector](uint64_t sid,
                                          uint32_t pos,
                                          int32_t tok,
                                          bool is_final,
                                          gpumesh::ExecutionStatus st) {
            collector->record(sid, pos, tok, is_final, st);
        };
    }
    ncfg.on_session_finished = [&waiter](uint64_t sid,
                                         gpumesh::ExecutionStatus st,
                                         const std::string& err) {
        waiter.notify(sid, st, err);
    };
    return ncfg;
}

void test_adr010_e2e_recovery_with_dynamic_resharding() {
    using S = gpumesh::SessionState;
    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    constexpr uint64_t kSessionIdNum = 1001ULL;
    const std::string kSessionId = "1001";
    constexpr uint32_t kTotalLayers = 32u;
    constexpr uint32_t kMaxTokens = 5u;

    const std::vector<int32_t> prompt = {10, 20, 30};
    const std::vector<int32_t> fixed_seq = {201, 202, 203, 204, 205};
    const gpumesh::SessionConfig cfg_v1 = make_session_config(kMaxTokens);

    gpumesh::WorkerManager wm;
    gpumesh::SessionCoordinator coord;
    std::string err;

    // ---------------------------------------------------------------------
    // Phase 1: Initial 4-worker pipeline "pipe-v1" (layers 0..7, 8..15, 16..23, 24..31).
    // ---------------------------------------------------------------------
    const std::vector<gpumesh::ShardAssignment> shards_v1 = {
        make_shard(gpumesh::StageRole::FIRST, 0, 7),
        make_shard(gpumesh::StageRole::MIDDLE, 8, 15),
        make_shard(gpumesh::StageRole::MIDDLE, 16, 23),
        make_shard(gpumesh::StageRole::LAST, 24, 31),
    };

    FinishWaiter w1_done, w2_done, w3_done, w4_done;
    TokenCollector v1_tokens;

    auto w1 = std::make_unique<gpumesh::WorkerNode>(
        make_node_config("w1", shards_v1[0], cfg_v1, w1_done, nullptr),
        make_backend(fixed_seq));
    auto w2 = std::make_unique<gpumesh::WorkerNode>(
        make_node_config("w2", shards_v1[1], cfg_v1, w2_done, nullptr),
        make_backend(fixed_seq));
    // fail_on_step = 2 lets prefill (token 201) and decode step 1 (token 202) succeed,
    // then fails on decode step 2 (decode_steps + 1 == 2).
    auto w3 = std::make_unique<gpumesh::WorkerNode>(
        make_node_config("w3", shards_v1[2], cfg_v1, w3_done, nullptr),
        make_backend(fixed_seq, /*fail_on_step=*/2u));
    auto w4 = std::make_unique<gpumesh::WorkerNode>(
        make_node_config("w4", shards_v1[3], cfg_v1, w4_done, &v1_tokens),
        make_backend(fixed_seq));

    CHECK(w1->start() && w2->start() && w3->start() && w4->start());
    CHECK(w1->bound_port() != 0u && w2->bound_port() != 0u &&
          w3->bound_port() != 0u && w4->bound_port() != 0u);

    w1->set_next_endpoint("127.0.0.1", w2->bound_port());
    w2->set_next_endpoint("127.0.0.1", w3->bound_port());
    w3->set_next_endpoint("127.0.0.1", w4->bound_port());
    w4->set_next_endpoint("127.0.0.1", w1->bound_port());

    CHECK(wm.register_worker(make_worker_record("w1", w1->bound_port(), 1000)));
    CHECK(wm.register_worker(make_worker_record("w2", w2->bound_port(), 1000)));
    CHECK(wm.register_worker(make_worker_record("w3", w3->bound_port(), 1000)));
    CHECK(wm.register_worker(make_worker_record("w4", w4->bound_port(), 1000)));
    CHECK(wm.assign_pipeline("pipe-v1", kTotalLayers, shards_v1, {"w1", "w2", "w3", "w4"}, err));
    CHECK(err.empty());
    CHECK(wm.available_worker_count() == 0u);

    CHECK(coord.create_session(kSessionId, "sim-llama-32l", "v1", prompt, cfg_v1, err));
    CHECK(coord.attach_pipeline(kSessionId, "pipe-v1", err));
    CHECK(coord.transition_state(kSessionId, S::ALLOCATING, "assign pipe-v1", err));
    CHECK(coord.transition_state(kSessionId, S::PREFILLING, "start prefill", err));

    CHECK(w1->run_session_prompt(kSessionIdNum, prompt, cfg_v1));

    // Wait for injected failure on w3 (MIDDLE-2) and propagation to w4 (LAST).
    CHECK(w3_done.wait(kTimeout));
    CHECK(w4_done.wait(kTimeout));
    CHECK(w3_done.status == gpumesh::ExecutionStatus::ERROR);
    CHECK(!w3_done.error.empty());
    CHECK(w4_done.status == gpumesh::ExecutionStatus::ERROR);
    CHECK(!w4_done.error.empty());

    // Record committed tokens emitted by LAST prior to the failure.
    const auto v1_events = v1_tokens.snapshot();
    CHECK(v1_events.size() == 2u);
    CHECK(v1_events.size() < kMaxTokens);

    std::vector<int32_t> combined_output;
    if (!v1_events.empty()) {
        CHECK(coord.transition_state(kSessionId, S::READY, "prefill complete", err));
        CHECK(coord.record_committed_token(
            kSessionId, v1_events[0].token_id, v1_events[0].sequence_pos, err));
        CHECK(err.empty());
        combined_output.push_back(v1_events[0].token_id);

        CHECK(coord.transition_state(kSessionId, S::DECODING, "decoding", err));
        for (std::size_t i = 1; i < v1_events.size(); ++i) {
            CHECK(coord.record_committed_token(
                kSessionId, v1_events[i].token_id, v1_events[i].sequence_pos, err));
            CHECK(err.empty());
            combined_output.push_back(v1_events[i].token_id);
        }
    }

    CHECK((combined_output == std::vector<int32_t>{201, 202}));
    if (v1_events.size() == 2u) {
        CHECK(v1_events[0].session_id == kSessionIdNum);
        CHECK(v1_events[0].sequence_pos == 3u);
        CHECK(v1_events[0].token_id == 201);
        CHECK(!v1_events[0].is_final);
        CHECK(v1_events[1].session_id == kSessionIdNum);
        CHECK(v1_events[1].sequence_pos == 4u);
        CHECK(v1_events[1].token_id == 202);
        CHECK(!v1_events[1].is_final);
    }

    // ---------------------------------------------------------------------
    // Phase 2: Failure detection, session transition to RECOVERY_REQUIRED, cleanup.
    // ---------------------------------------------------------------------
    CHECK(wm.heartbeat("w1", 5000, gpumesh::WorkerState::BUSY));
    CHECK(wm.heartbeat("w2", 5000, gpumesh::WorkerState::BUSY));
    CHECK(wm.heartbeat("w4", 5000, gpumesh::WorkerState::BUSY));

    const auto stale = wm.mark_stale_workers(7001, 5000);
    CHECK((stale == std::vector<std::string>{"w3"}));
    const auto w3_rec = wm.get_worker("w3");
    CHECK(w3_rec.has_value() && w3_rec->state == gpumesh::WorkerState::DISCONNECTED);

    const std::unordered_set<std::string> failed_pipelines = {"pipe-v1"};
    const auto affected = coord.handle_worker_failure("w3", failed_pipelines);
    CHECK((affected == std::vector<std::string>{kSessionId}));

    const auto rec_after_loss = coord.get_session(kSessionId);
    CHECK(rec_after_loss.has_value());
    CHECK(rec_after_loss->state == S::RECOVERY_REQUIRED);
    CHECK(!rec_after_loss->last_error.empty());

    wm.release_pipeline("pipe-v1");
    CHECK(wm.available_worker_count() == 3u);
    CHECK(wm.get_worker("w3")->state == gpumesh::WorkerState::DISCONNECTED);

    w1->stop();
    w2->stop();
    w3->stop();
    w4->stop();

    // ---------------------------------------------------------------------
    // Phase 3: Recovery onto replacement 3-worker pipeline "pipe-v2" with
    //          DIFFERENT layer boundaries (0..10, 11..21, 22..31).
    // ---------------------------------------------------------------------
    std::vector<int32_t> replay_tokens;
    CHECK(coord.begin_recovery(kSessionId, "pipe-v2", replay_tokens, err));
    CHECK(err.empty());

    std::vector<int32_t> expected_replay = prompt;
    expected_replay.insert(expected_replay.end(), combined_output.begin(), combined_output.end());
    CHECK(replay_tokens == expected_replay);

    const auto rec_recovering = coord.get_session(kSessionId);
    CHECK(rec_recovering.has_value());
    CHECK(rec_recovering->state == S::ALLOCATING);
    CHECK(rec_recovering->pipeline_id == "pipe-v2");
    CHECK(rec_recovering->recovery_count == 1u);
    CHECK(rec_recovering->last_error.empty());

    const std::size_t remaining_tokens = kMaxTokens - combined_output.size();
    CHECK(remaining_tokens == 3u);
    const std::vector<int32_t> remaining_fixed(
        fixed_seq.begin() + static_cast<std::ptrdiff_t>(combined_output.size()),
        fixed_seq.end());
    const gpumesh::SessionConfig cfg_v2 =
        make_session_config(static_cast<uint32_t>(remaining_tokens));

    const std::vector<gpumesh::ShardAssignment> shards_v2 = {
        make_shard(gpumesh::StageRole::FIRST, 0, 10),
        make_shard(gpumesh::StageRole::MIDDLE, 11, 21),
        make_shard(gpumesh::StageRole::LAST, 22, 31),
    };

    FinishWaiter r1_done, r2_done, r3_done;
    TokenCollector v2_tokens;

    auto r1 = std::make_unique<gpumesh::WorkerNode>(
        make_node_config("r1", shards_v2[0], cfg_v2, r1_done, nullptr),
        make_backend(remaining_fixed));
    auto r2 = std::make_unique<gpumesh::WorkerNode>(
        make_node_config("r2", shards_v2[1], cfg_v2, r2_done, nullptr),
        make_backend(remaining_fixed));
    auto r3 = std::make_unique<gpumesh::WorkerNode>(
        make_node_config("r3", shards_v2[2], cfg_v2, r3_done, &v2_tokens),
        make_backend(remaining_fixed));

    CHECK(r1->start() && r2->start() && r3->start());
    CHECK(r1->bound_port() != 0u && r2->bound_port() != 0u && r3->bound_port() != 0u);

    r1->set_next_endpoint("127.0.0.1", r2->bound_port());
    r2->set_next_endpoint("127.0.0.1", r3->bound_port());
    r3->set_next_endpoint("127.0.0.1", r1->bound_port());

    CHECK(wm.register_worker(make_worker_record("r1", r1->bound_port(), 8000)));
    CHECK(wm.register_worker(make_worker_record("r2", r2->bound_port(), 8000)));
    CHECK(wm.register_worker(make_worker_record("r3", r3->bound_port(), 8000)));
    CHECK(wm.assign_pipeline("pipe-v2", kTotalLayers, shards_v2, {"r1", "r2", "r3"}, err));
    CHECK(err.empty());

    CHECK(wm.get_worker("r1")->assigned_start_layer == 0u &&
          wm.get_worker("r1")->assigned_end_layer == 10u);
    CHECK(wm.get_worker("r2")->assigned_start_layer == 11u &&
          wm.get_worker("r2")->assigned_end_layer == 21u);
    CHECK(wm.get_worker("r3")->assigned_start_layer == 22u &&
          wm.get_worker("r3")->assigned_end_layer == 31u);

    CHECK(coord.transition_state(kSessionId, S::PREFILLING, "replay on pipe-v2", err));
    CHECK(r1->run_session_prompt(kSessionIdNum, replay_tokens, cfg_v2));

    CHECK(r3_done.wait(kTimeout));
    CHECK(r1_done.wait(kTimeout));
    r1->stop();
    r2->stop();
    r3->stop();

    CHECK(r3_done.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(r1_done.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

    const auto v2_events = v2_tokens.snapshot();
    CHECK(v2_events.size() == remaining_tokens);

    if (!v2_events.empty()) {
        CHECK(coord.transition_state(kSessionId, S::READY, "replay prefill complete", err));
        CHECK(coord.record_committed_token(
            kSessionId, v2_events[0].token_id, v2_events[0].sequence_pos, err));
        CHECK(err.empty());
        combined_output.push_back(v2_events[0].token_id);

        CHECK(coord.transition_state(kSessionId, S::DECODING, "resume decoding", err));
        for (std::size_t i = 1; i < v2_events.size(); ++i) {
            CHECK(coord.record_committed_token(
                kSessionId, v2_events[i].token_id, v2_events[i].sequence_pos, err));
            CHECK(err.empty());
            combined_output.push_back(v2_events[i].token_id);
        }

        CHECK(v2_events.back().is_final);
        CHECK(v2_events.back().status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    }

    for (std::size_t i = 0; i < v2_events.size(); ++i) {
        CHECK(v2_events[i].session_id == kSessionIdNum);
        CHECK(v2_events[i].sequence_pos == static_cast<uint32_t>(replay_tokens.size() + i));
        CHECK(v2_events[i].is_final == (i + 1u == v2_events.size()));
    }

    CHECK(coord.transition_state(kSessionId, S::COMPLETED, "STOP_MAX_TOKENS", err));
    CHECK(coord.evict_session(kSessionId, err));
    wm.release_pipeline("pipe-v2");

    CHECK(combined_output == fixed_seq);

    const auto final_rec = coord.get_session(kSessionId);
    CHECK(final_rec.has_value());
    CHECK(final_rec->state == S::EVICTED);
    CHECK(final_rec->pipeline_id.empty());
    CHECK(final_rec->recovery_count == 1u);
    CHECK(final_rec->committed_tokens == fixed_seq);
    CHECK(final_rec->sequence_pos == 7u);
}

} // namespace

int main() {
    test_adr010_e2e_recovery_with_dynamic_resharding();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all GPUmesh ADR-010 E2E recovery simulation checks passed.\n";
    return 0;
}
