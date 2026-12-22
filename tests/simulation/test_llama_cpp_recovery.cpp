// Milestone 4 live end-to-end session-level failure recovery recomputation
// test on real Llama 3.2 1B GGUF shards (requires the downloaded
// Llama-3.2-1B-Instruct-Q4_K_M.gguf model; skips cleanly when absent).
//
// Covers:
//   Step A (Baseline): SINGLE role (0..15), greedy sampling (temp = 0.0f,
//     max_tokens = 6) on "The capital of France is" -> 6 reference tokens.
//   Step B (Live 4-worker P2P pipeline pipe-v1): FIRST 0..3, MIDDLE 4..7,
//     MIDDLE 8..11, LAST 12..15 over persistent P2P TCP on 127.0.0.1.
//     Deterministic failure on w3 after 2 tokens emitted by LAST -> verify
//     ERROR propagation, record 2 committed tokens, handle_worker_failure,
//     transition to RECOVERY_REQUIRED, release pipe-v1, stop w1..w4.
//   Step C (Recovery on pipe-v2 with different layer boundaries):
//     begin_recovery -> ALLOCATING, 3-worker pipeline FIRST 0..4, MIDDLE 5..10,
//     LAST 11..15 with max_tokens = 6 - 2 = 4, replay prompt + committed
//     tokens, assert token-for-token equivalence with baseline_tokens and
//     final SessionCoordinator EVICTED state with recovery_count == 1.

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "gpumesh/llama_cpp_backend.hpp"
#include "gpumesh/session_coordinator.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/worker_manager.hpp"
#include "gpumesh/worker_node.hpp"

#ifndef GPUMESH_TEST_MODEL_PATH
#define GPUMESH_TEST_MODEL_PATH "models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
#endif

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

// Delegating wrapper around LlamaCppBackend that lets prefill and
// (fail_on_decode_step - 1) decode steps succeed, then deterministically fails
// on decode step `fail_on_decode_step` with ExecutionStatus::ERROR.
class FaultInjectingBackend final : public gpumesh::IComputeBackend {
public:
    FaultInjectingBackend(std::shared_ptr<gpumesh::IComputeBackend> inner,
                          uint32_t fail_on_decode_step)
        : inner_(std::move(inner)), fail_on_decode_step_(fail_on_decode_step) {}

    bool initialize(gpumesh::StageRole role) override {
        return inner_->initialize(role);
    }

    bool load_model_shard(const gpumesh::ShardAssignment& shard) override {
        return inner_->load_model_shard(shard);
    }

    bool allocate_kv_cache(const std::string& session_id,
                           const gpumesh::SessionConfig& config) override {
        return inner_->allocate_kv_cache(session_id, config);
    }

    gpumesh::ExecutionResult run_prefill(const gpumesh::ExecutionRequest& request) override {
        return inner_->run_prefill(request);
    }

    gpumesh::ExecutionResult run_decode_step(const gpumesh::ExecutionRequest& request) override {
        const uint32_t step = ++decode_calls_;
        if (step == fail_on_decode_step_) {
            gpumesh::ExecutionResult err{};
            err.status = gpumesh::ExecutionStatus::ERROR;
            err.error_code = 500;
            err.error_message = "injected w3 failure at decode step " + std::to_string(step);
            return err;
        }
        return inner_->run_decode_step(request);
    }

    void evict_session(const std::string& session_id) override {
        inner_->evict_session(session_id);
    }

private:
    std::shared_ptr<gpumesh::IComputeBackend> inner_;
    uint32_t fail_on_decode_step_ = 0;
    uint32_t decode_calls_ = 0;
};

gpumesh::Tensor make_token_tensor(const std::vector<int32_t>& tokens) {
    gpumesh::Tensor t{};
    t.data_type = gpumesh::DataType::INT32;
    t.dims = {1u, static_cast<uint32_t>(tokens.size()), 1u, 1u};
    t.data.resize(tokens.size() * sizeof(int32_t));
    if (!tokens.empty()) {
        std::memcpy(t.data.data(), tokens.data(), t.data.size());
    }
    return t;
}

gpumesh::SessionConfig make_greedy_config(uint32_t context_length, uint32_t max_tokens) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = context_length;
    cfg.batch_size = 64u;
    cfg.sampling.temperature = 0.0f;
    cfg.stop.max_tokens = max_tokens;
    return cfg;
}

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
    shard.model_id = "llama-3.2-1b-instruct";
    shard.model_version = "1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

std::shared_ptr<gpumesh::LlamaCppBackend> make_llama_backend(const std::string& model_path,
                                                             const std::string& shard_dir) {
    auto backend = std::make_shared<gpumesh::LlamaCppBackend>();
    backend->set_source_gguf_path(model_path);
    backend->set_shard_output_dir(shard_dir);
    backend->set_threads(4);
    return backend;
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
    ncfg.socket_timeout_ms = 30000;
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

bool run_greedy_single(gpumesh::LlamaCppBackend& backend,
                       const std::vector<int32_t>& prompt_tokens,
                       uint32_t max_tokens,
                       std::vector<int32_t>& generated,
                       std::string& err_out) {
    generated.clear();
    gpumesh::SessionConfig cfg = make_greedy_config(512u, max_tokens);
    if (!backend.allocate_kv_cache("sess-baseline", cfg)) {
        err_out = backend.last_error();
        return false;
    }

    gpumesh::ExecutionRequest prefill{};
    prefill.session_id = "sess-baseline";
    prefill.sequence_pos = 0u;
    prefill.payload = make_token_tensor(prompt_tokens);

    gpumesh::ExecutionResult res = backend.run_prefill(prefill);
    if (res.status == gpumesh::ExecutionStatus::ERROR || !res.sampled_token_id.has_value()) {
        err_out = "prefill failed: " + res.error_message;
        return false;
    }
    int32_t tok = *res.sampled_token_id;
    generated.push_back(tok);
    uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());

    while (res.status == gpumesh::ExecutionStatus::OK &&
           generated.size() < static_cast<size_t>(max_tokens)) {
        gpumesh::ExecutionRequest step{};
        step.session_id = "sess-baseline";
        step.sequence_pos = pos;
        step.payload = make_token_tensor({tok});
        gpumesh::ExecutionResult step_res = backend.run_decode_step(step);
        if (step_res.status == gpumesh::ExecutionStatus::ERROR ||
            !step_res.sampled_token_id.has_value()) {
            err_out = "decode failed: " + step_res.error_message;
            return false;
        }
        tok = *step_res.sampled_token_id;
        generated.push_back(tok);
        ++pos;
        res = step_res;
    }

    if (res.status != gpumesh::ExecutionStatus::STOP_MAX_TOKENS &&
        res.status != gpumesh::ExecutionStatus::STOP_EOS) {
        err_out = "generation did not reach a stop condition";
        return false;
    }
    if (res.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS &&
        generated.size() != static_cast<size_t>(max_tokens)) {
        err_out = "STOP_MAX_TOKENS returned with the wrong token count";
        return false;
    }
    return true;
}

}  // namespace

int main() {
    const std::filesystem::path model_path(GPUMESH_TEST_MODEL_PATH);
    if (!std::filesystem::exists(model_path)) {
        std::cout << "[SKIP] live llama.cpp recovery test: model file not found: "
                  << model_path.string() << '\n';
        return 0;
    }
    if (!gpumesh::LlamaCppBackend::is_enabled()) {
        std::cout << "[SKIP] live llama.cpp recovery test: GPUMESH_ENABLE_LLAMA_CPP is OFF\n";
        return 0;
    }

    using S = gpumesh::SessionState;
    constexpr auto kTimeout = std::chrono::milliseconds(60000);
    constexpr uint64_t kSessionIdNum = 4001ULL;
    const std::string kSessionId = "4001";
    constexpr uint32_t kTotalLayers = 16u;
    constexpr uint32_t kMaxTokens = 6u;

    const std::string model_str = model_path.string();
    const std::filesystem::path temp_root =
        std::filesystem::temp_directory_path() / "gpumesh_llama_recovery_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_root, ec);
    std::filesystem::create_directories(temp_root, ec);
    const std::string shard_dir_str = (temp_root / "shards").string();

    // -------------------------------------------------------------------------
    // Step A (Baseline): SINGLE role (0..15) with greedy sampling, max_tokens=6.
    // -------------------------------------------------------------------------
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> baseline_tokens;
    {
        gpumesh::LlamaCppBackend single;
        single.set_source_gguf_path(model_str);
        single.set_threads(8);
        CHECK(single.initialize(gpumesh::StageRole::SINGLE));
        CHECK(single.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0u, 15u)));

        CHECK(single.tokenize("The capital of France is", prompt_tokens, true));
        CHECK(!prompt_tokens.empty());

        std::string err;
        const bool ok = run_greedy_single(single, prompt_tokens, kMaxTokens, baseline_tokens, err);
        if (!ok) {
            std::cerr << "[FAIL] SINGLE baseline failed: " << err << " (last_error="
                      << single.last_error() << ")\n";
            ++g_failures;
        }
        CHECK(baseline_tokens.size() == kMaxTokens);

        std::string baseline_text;
        CHECK(single.detokenize(baseline_tokens, baseline_text));
        std::cout << "[INFO] baseline tokens:";
        for (int32_t tok : baseline_tokens) {
            std::cout << ' ' << tok;
        }
        std::cout << "\n[INFO] baseline text: " << baseline_text << '\n';

        single.evict_session("sess-baseline");
    }

    if (prompt_tokens.empty() || baseline_tokens.size() != kMaxTokens) {
        std::filesystem::remove_all(temp_root, ec);
        return 1;
    }

    gpumesh::WorkerManager wm;
    gpumesh::SessionCoordinator coord;
    std::string err;
    std::vector<int32_t> combined_output;

    // -------------------------------------------------------------------------
    // Step B (Live 4-worker P2P pipeline pipe-v1):
    //   FIRST 0..3 -> MIDDLE 4..7 -> MIDDLE 8..11 (fails on step 2) -> LAST 12..15.
    // -------------------------------------------------------------------------
    {
        const gpumesh::SessionConfig cfg_v1 = make_greedy_config(512u, kMaxTokens);
        const std::vector<gpumesh::ShardAssignment> shards_v1 = {
            make_shard(gpumesh::StageRole::FIRST, 0u, 3u),
            make_shard(gpumesh::StageRole::MIDDLE, 4u, 7u),
            make_shard(gpumesh::StageRole::MIDDLE, 8u, 11u),
            make_shard(gpumesh::StageRole::LAST, 12u, 15u),
        };

        FinishWaiter w1_done, w2_done, w3_done, w4_done;
        TokenCollector v1_tokens;

        auto w1 = std::make_unique<gpumesh::WorkerNode>(
            make_node_config("w1", shards_v1[0], cfg_v1, w1_done, nullptr),
            make_llama_backend(model_str, shard_dir_str));
        auto w2 = std::make_unique<gpumesh::WorkerNode>(
            make_node_config("w2", shards_v1[1], cfg_v1, w2_done, nullptr),
            make_llama_backend(model_str, shard_dir_str));
        auto w3_backend = std::make_shared<FaultInjectingBackend>(
            make_llama_backend(model_str, shard_dir_str), /*fail_on_decode_step=*/2u);
        auto w3 = std::make_unique<gpumesh::WorkerNode>(
            make_node_config("w3", shards_v1[2], cfg_v1, w3_done, nullptr),
            std::move(w3_backend));
        auto w4 = std::make_unique<gpumesh::WorkerNode>(
            make_node_config("w4", shards_v1[3], cfg_v1, w4_done, &v1_tokens),
            make_llama_backend(model_str, shard_dir_str));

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
        CHECK(wm.assign_pipeline("pipe-v1", kTotalLayers, shards_v1,
                                 {"w1", "w2", "w3", "w4"}, err));
        CHECK(err.empty());

        CHECK(coord.create_session(kSessionId, "llama-3.2-1b-instruct", "1",
                                   prompt_tokens, cfg_v1, err));
        CHECK(coord.attach_pipeline(kSessionId, "pipe-v1", err));
        CHECK(coord.transition_state(kSessionId, S::ALLOCATING, "assign pipe-v1", err));
        CHECK(coord.transition_state(kSessionId, S::PREFILLING, "start prefill", err));

        CHECK(w1->run_session_prompt(kSessionIdNum, prompt_tokens, cfg_v1));

        CHECK(w3_done.wait(kTimeout));
        CHECK(w4_done.wait(kTimeout));
        CHECK(w3_done.status == gpumesh::ExecutionStatus::ERROR);
        CHECK(!w3_done.error.empty());
        CHECK(w4_done.status == gpumesh::ExecutionStatus::ERROR);
        CHECK(!w4_done.error.empty());

        const auto v1_events = v1_tokens.snapshot();
        CHECK(v1_events.size() == 2u);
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

        CHECK(combined_output.size() == 2u);
        if (combined_output.size() == 2u) {
            CHECK(combined_output[0] == baseline_tokens[0]);
            CHECK(combined_output[1] == baseline_tokens[1]);
        }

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

        wm.release_pipeline("pipe-v1");
        w1->stop();
        w2->stop();
        w3->stop();
        w4->stop();
    }

    // -------------------------------------------------------------------------
    // Step C (Recovery on pipe-v2 with DIFFERENT layer boundaries):
    //   FIRST 0..4 -> MIDDLE 5..10 -> LAST 11..15.
    // -------------------------------------------------------------------------
    {
        std::vector<int32_t> replay_tokens;
        CHECK(coord.begin_recovery(kSessionId, "pipe-v2", replay_tokens, err));
        CHECK(err.empty());

        std::vector<int32_t> expected_replay = prompt_tokens;
        expected_replay.insert(expected_replay.end(),
                               combined_output.begin(),
                               combined_output.end());
        CHECK(replay_tokens == expected_replay);

        const auto rec_recovering = coord.get_session(kSessionId);
        CHECK(rec_recovering.has_value());
        CHECK(rec_recovering->state == S::ALLOCATING);
        CHECK(rec_recovering->pipeline_id == "pipe-v2");
        CHECK(rec_recovering->recovery_count == 1u);

        const uint32_t remaining_tokens =
            kMaxTokens - static_cast<uint32_t>(combined_output.size());
        CHECK(remaining_tokens == 4u);
        const gpumesh::SessionConfig cfg_v2 = make_greedy_config(512u, remaining_tokens);

        const std::vector<gpumesh::ShardAssignment> shards_v2 = {
            make_shard(gpumesh::StageRole::FIRST, 0u, 4u),
            make_shard(gpumesh::StageRole::MIDDLE, 5u, 10u),
            make_shard(gpumesh::StageRole::LAST, 11u, 15u),
        };

        FinishWaiter r1_done, r2_done, r3_done;
        TokenCollector v2_tokens;

        auto r1 = std::make_unique<gpumesh::WorkerNode>(
            make_node_config("r1", shards_v2[0], cfg_v2, r1_done, nullptr),
            make_llama_backend(model_str, shard_dir_str));
        auto r2 = std::make_unique<gpumesh::WorkerNode>(
            make_node_config("r2", shards_v2[1], cfg_v2, r2_done, nullptr),
            make_llama_backend(model_str, shard_dir_str));
        auto r3 = std::make_unique<gpumesh::WorkerNode>(
            make_node_config("r3", shards_v2[2], cfg_v2, r3_done, &v2_tokens),
            make_llama_backend(model_str, shard_dir_str));

        CHECK(r1->start() && r2->start() && r3->start());
        CHECK(r1->bound_port() != 0u && r2->bound_port() != 0u && r3->bound_port() != 0u);

        r1->set_next_endpoint("127.0.0.1", r2->bound_port());
        r2->set_next_endpoint("127.0.0.1", r3->bound_port());
        r3->set_next_endpoint("127.0.0.1", r1->bound_port());

        CHECK(wm.register_worker(make_worker_record("r1", r1->bound_port(), 8000)));
        CHECK(wm.register_worker(make_worker_record("r2", r2->bound_port(), 8000)));
        CHECK(wm.register_worker(make_worker_record("r3", r3->bound_port(), 8000)));
        CHECK(wm.assign_pipeline("pipe-v2", kTotalLayers, shards_v2,
                                 {"r1", "r2", "r3"}, err));
        CHECK(err.empty());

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

        CHECK(coord.transition_state(kSessionId, S::COMPLETED, "STOP_MAX_TOKENS", err));
        CHECK(coord.evict_session(kSessionId, err));
        wm.release_pipeline("pipe-v2");

        std::cout << "[INFO] recovered combined tokens:";
        for (int32_t tok : combined_output) {
            std::cout << ' ' << tok;
        }
        std::cout << '\n';

        CHECK(combined_output == baseline_tokens);

        const auto final_rec = coord.get_session(kSessionId);
        CHECK(final_rec.has_value());
        CHECK(final_rec->state == S::EVICTED);
        CHECK(final_rec->recovery_count == 1u);
        CHECK(final_rec->committed_tokens == baseline_tokens);
    }

    std::filesystem::remove_all(temp_root, ec);
    if (g_failures != 0) {
        std::cerr << g_failures << " live llama.cpp recovery check(s) failed.\n";
        return 1;
    }
    std::cout << "All live llama.cpp E2E recovery checks passed.\n";
    return 0;
}
