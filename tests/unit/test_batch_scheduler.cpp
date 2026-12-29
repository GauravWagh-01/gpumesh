#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "gpumesh/batch_scheduler.hpp"
#include "gpumesh/mock_backend.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

gpumesh::SessionConfig make_session_cfg(uint32_t context_length = 1024u,
                                        uint32_t max_tokens = 16u,
                                        uint64_t seed = 42u) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = context_length;
    cfg.batch_size = 1u;
    cfg.sampling.seed = seed;
    cfg.stop.max_tokens = max_tokens;
    return cfg;
}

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

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "mock-batch-model";
    shard.model_version = "v2.1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

void test_chunked_prefill_output_requested_inv3() {
    gpumesh::BatchSchedulerConfig cfg{};
    cfg.n_batch = 512u;
    cfg.prefill_chunk_size = 4u;
    cfg.max_inflight_batches = 4u;
    cfg.pipeline_generation_id = 7u;

    gpumesh::BatchScheduler sched(cfg);
    std::vector<int32_t> prompt = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19}; // 10 tokens -> 4 + 4 + 2
    CHECK(sched.submit_turn(101u, prompt, make_session_cfg()));
    CHECK(sched.active_session_count() == 1u);
    CHECK(sched.has_pending_work());
    CHECK(sched.session_config(101u).has_value());

    gpumesh::ScheduledBatch b1{};
    CHECK(sched.next_batch(b1));
    CHECK(b1.batch_id == 1u);
    CHECK(b1.pipeline_generation_id == 7u);
    CHECK(b1.entries.size() == 1u);
    CHECK(b1.entries[0].session_id == 101u);
    CHECK(b1.entries[0].phase == gpumesh::BatchPhase::PREFILL);
    CHECK(b1.entries[0].sequence_pos == 0u);
    CHECK(!b1.entries[0].output_requested);
    CHECK((b1.entries[0].tokens == std::vector<int32_t>{10, 11, 12, 13}));

    // Consecutive prefill chunks may be in flight together without waiting for credit.
    gpumesh::ScheduledBatch b2{};
    CHECK(sched.next_batch(b2));
    CHECK(b2.batch_id == 2u);
    CHECK(b2.entries.size() == 1u);
    CHECK(b2.entries[0].sequence_pos == 4u);
    CHECK(!b2.entries[0].output_requested);
    CHECK((b2.entries[0].tokens == std::vector<int32_t>{14, 15, 16, 17}));

    gpumesh::ScheduledBatch b3{};
    CHECK(sched.next_batch(b3));
    CHECK(b3.batch_id == 3u);
    CHECK(b3.entries.size() == 1u);
    CHECK(b3.entries[0].sequence_pos == 8u);
    CHECK(b3.entries[0].output_requested); // INV-3: final chunk only
    CHECK((b3.entries[0].tokens == std::vector<int32_t>{18, 19}));

    // No more prefill or decode-ready work until LAST returns a token.
    gpumesh::ScheduledBatch b4{};
    CHECK(!sched.next_batch(b4));
    CHECK(!sched.has_pending_work());
    CHECK(sched.inflight_batches() == 3u);
}

void test_decode_priority_prefill_cap_and_antistarvation() {
    // 1. Mixed batch caps prefill at max_prefill_per_decode_batch; no-decode uses full n_batch.
    {
        gpumesh::BatchSchedulerConfig cfg{};
        cfg.n_batch = 100u;
        cfg.prefill_chunk_size = 80u;
        cfg.max_prefill_per_decode_batch = 40u;
        cfg.min_prefill_tokens_per_batch = 16u;
        cfg.max_batch_sequences = 8u;
        cfg.max_inflight_batches = 8u;

        gpumesh::BatchScheduler sched(cfg);
        std::vector<int32_t> p1(10u, 1);
        std::vector<int32_t> p2(100u, 2);
        std::vector<int32_t> p3(100u, 3);
        CHECK(sched.submit_turn(1u, p1, make_session_cfg()));

        // No decode work -> prefill uses prefill_chunk_size (80), full budget up to n_batch.
        CHECK(sched.submit_turn(2u, p2, make_session_cfg()));
        gpumesh::ScheduledBatch b1{};
        CHECK(sched.next_batch(b1));
        CHECK(b1.entries.size() == 2u);
        CHECK(b1.entries[0].session_id == 1u && b1.entries[0].tokens.size() == 10u);
        CHECK(b1.entries[1].session_id == 2u && b1.entries[1].tokens.size() == 80u);

        // Session 1 finishes prefill and becomes decode-ready.
        CHECK(sched.on_decode_token(1u, 10u, 500, gpumesh::ExecutionStatus::OK, 1u));
        CHECK(sched.submit_turn(3u, p3, make_session_cfg()));

        gpumesh::ScheduledBatch b2{};
        CHECK(sched.next_batch(b2));
        // Decode entry first, then prefill capped at max_prefill_per_decode_batch (40).
        CHECK(b2.entries.size() >= 2u);
        CHECK(b2.entries[0].session_id == 1u);
        CHECK(b2.entries[0].phase == gpumesh::BatchPhase::DECODE);
        CHECK(b2.entries[0].tokens.size() == 1u);
        uint32_t prefill_tokens_in_b2 = 0u;
        for (size_t i = 1; i < b2.entries.size(); ++i) {
            CHECK(b2.entries[i].phase == gpumesh::BatchPhase::PREFILL);
            prefill_tokens_in_b2 += static_cast<uint32_t>(b2.entries[i].tokens.size());
        }
        CHECK(prefill_tokens_in_b2 == 40u);
        // Oldest turn (session 2 remaining 20 tokens) goes before session 3 (20 tokens).
        CHECK(b2.entries[1].session_id == 2u && b2.entries[1].tokens.size() == 20u);
        CHECK(b2.entries[2].session_id == 3u && b2.entries[2].tokens.size() == 20u);
    }

    // 2. Anti-starvation: decode load cannot starve waiting prefill (token budget + sequence slot).
    {
        gpumesh::BatchSchedulerConfig cfg{};
        cfg.n_batch = 36u;
        cfg.prefill_chunk_size = 64u;
        cfg.max_prefill_per_decode_batch = 32u;
        cfg.min_prefill_tokens_per_batch = 32u;
        cfg.max_batch_sequences = 8u;
        cfg.max_inflight_batches = 8u;

        gpumesh::BatchScheduler sched(cfg);
        for (uint64_t sid = 1u; sid <= 6u; ++sid) {
            CHECK(sched.submit_turn(sid, {1}, make_session_cfg()));
        }
        gpumesh::ScheduledBatch prefill_dec_init{};
        CHECK(sched.next_batch(prefill_dec_init));
        CHECK(prefill_dec_init.entries.size() == 6u);
        for (uint64_t sid = 1u; sid <= 6u; ++sid) {
            CHECK(sched.on_decode_token(sid, 1u, 42, gpumesh::ExecutionStatus::OK, 1u));
        }

        // Submit waiting prefill of 40 tokens; n_batch (36) - min_prefill (32) = 4 decode max.
        std::vector<int32_t> long_prompt(40u, 9);
        CHECK(sched.submit_turn(99u, long_prompt, make_session_cfg()));

        gpumesh::ScheduledBatch mixed{};
        CHECK(sched.next_batch(mixed));
        uint32_t dec_count = 0u;
        uint32_t pref_tokens = 0u;
        for (const auto& e : mixed.entries) {
            if (e.phase == gpumesh::BatchPhase::DECODE) {
                ++dec_count;
            } else {
                pref_tokens += static_cast<uint32_t>(e.tokens.size());
            }
        }
        CHECK(dec_count == 4u);
        CHECK(pref_tokens == 32u);
    }

    // 3. Anti-starvation when decode-ready sessions >= max_batch_sequences.
    {
        gpumesh::BatchSchedulerConfig cfg{};
        cfg.n_batch = 512u;
        cfg.prefill_chunk_size = 64u;
        cfg.max_prefill_per_decode_batch = 64u;
        cfg.min_prefill_tokens_per_batch = 32u;
        cfg.max_batch_sequences = 4u;
        cfg.max_inflight_batches = 8u;

        gpumesh::BatchScheduler sched(cfg);
        for (uint64_t sid = 1u; sid <= 4u; ++sid) {
            CHECK(sched.submit_turn(sid, {1}, make_session_cfg()));
        }
        gpumesh::ScheduledBatch init{};
        CHECK(sched.next_batch(init));
        for (uint64_t sid = 1u; sid <= 4u; ++sid) {
            CHECK(sched.on_decode_token(sid, 1u, 7, gpumesh::ExecutionStatus::OK, 1u));
        }
        std::vector<int32_t> wait_prompt(48u, 5);
        CHECK(sched.submit_turn(50u, wait_prompt, make_session_cfg()));

        gpumesh::ScheduledBatch mixed{};
        CHECK(sched.next_batch(mixed));
        CHECK(mixed.entries.size() == 4u);
        CHECK(mixed.entries.back().session_id == 50u);
        CHECK(mixed.entries.back().phase == gpumesh::BatchPhase::PREFILL);
        CHECK(mixed.entries.back().tokens.size() == 48u);
    }
}

void test_inflight_credits_and_generation_fencing() {
    gpumesh::BatchSchedulerConfig cfg{};
    cfg.prefill_chunk_size = 2u;
    cfg.max_inflight_batches = 2u;
    cfg.pipeline_generation_id = 10u;

    gpumesh::BatchScheduler sched(cfg);
    CHECK(sched.pipeline_generation_id() == 10u);
    CHECK(sched.submit_turn(1u, {1, 2, 3, 4, 5, 6}, make_session_cfg()));

    gpumesh::ScheduledBatch b1{};
    gpumesh::ScheduledBatch b2{};
    gpumesh::ScheduledBatch b3{};
    CHECK(sched.next_batch(b1));
    CHECK(sched.next_batch(b2));
    CHECK(sched.inflight_batches() == 2u);
    CHECK(!sched.next_batch(b3)); // blocked by max_inflight_batches

    // Stale generation credit & decode token dropped and counted.
    CHECK(!sched.on_credit(b1.batch_id, 9u));
    CHECK(sched.stale_generation_drops() == 1u);
    CHECK(sched.inflight_batches() == 2u);

    CHECK(!sched.on_decode_token(1u, 2u, 77, gpumesh::ExecutionStatus::OK, 11u));
    CHECK(sched.stale_generation_drops() == 2u);

    // Valid credit frees slot; unknown/duplicate credit returns false.
    CHECK(!sched.on_credit(999u, 10u));
    CHECK(sched.on_credit(b1.batch_id, 10u));
    CHECK(!sched.on_credit(b1.batch_id, 10u));
    CHECK(sched.inflight_batches() == 1u);

    CHECK(sched.next_batch(b3));
    CHECK(b3.batch_id == 3u);
    CHECK(sched.inflight_batches() == 2u);

    // Generation bump resets batch_id to 1 and clears inflight batches.
    sched.set_pipeline_generation(11u);
    CHECK(sched.pipeline_generation_id() == 11u);
    CHECK(sched.inflight_batches() == 0u);
    CHECK(sched.submit_turn(2u, {9, 10}, make_session_cfg()));
    gpumesh::ScheduledBatch gen11_b1{};
    CHECK(sched.next_batch(gen11_b1));
    CHECK(gen11_b1.batch_id == 1u);
    CHECK(gen11_b1.pipeline_generation_id == 11u);
}

void test_preemption_order_and_kv_exhausted() {
    gpumesh::BatchSchedulerConfig cfg{};
    cfg.max_preemptions_per_session = 2u;
    cfg.max_inflight_batches = 8u;

    gpumesh::BatchScheduler sched(cfg);
    // Idle sessions 1 (older) and 2 (newer).
    CHECK(sched.submit_turn(1u, {1, 2}, make_session_cfg(), {}, true));
    CHECK(sched.submit_turn(2u, {3, 4}, make_session_cfg(), {}, true));

    // Active generating sessions 3 (admitted earlier) and 4 (admitted later).
    CHECK(sched.submit_turn(3u, {5, 6}, make_session_cfg()));
    CHECK(sched.submit_turn(4u, {7, 8}, make_session_cfg()));
    gpumesh::ScheduledBatch b1{};
    CHECK(sched.next_batch(b1));
    CHECK(sched.on_decode_token(3u, 2u, 111, gpumesh::ExecutionStatus::OK, 1u));
    CHECK(sched.on_decode_token(4u, 2u, 222, gpumesh::ExecutionStatus::OK, 1u));

    // 1st preemption: idle LRU first -> session 1 (idle eviction does NOT count as emergency preemption, §9.3).
    gpumesh::PreemptedSessionInfo p1{};
    CHECK(sched.preempt_for_kv_pressure(p1));
    CHECK(p1.session_id == 1u);
    CHECK(p1.preemption_count == 0u);
    CHECK(!p1.kv_exhausted);

    // 2nd preemption: remaining idle -> session 2.
    gpumesh::PreemptedSessionInfo p2{};
    CHECK(sched.preempt_for_kv_pressure(p2));
    CHECK(p2.session_id == 2u);
    CHECK(p2.preemption_count == 0u);
    CHECK(!p2.kv_exhausted);

    // 3rd preemption: no idle sessions left -> most recently admitted generating session -> 4.
    gpumesh::PreemptedSessionInfo p3{};
    CHECK(sched.preempt_for_kv_pressure(p3));
    CHECK(p3.session_id == 4u);
    CHECK(p3.preemption_count == 1u);
    CHECK(!p3.kv_exhausted);
    CHECK((p3.committed_tokens == std::vector<int32_t>{222}));

    // Replay session 4 and preempt it a 2nd time -> kv_exhausted == true.
    CHECK(sched.submit_turn(4u, {7, 8, 222}, make_session_cfg()));
    gpumesh::ScheduledBatch b2{};
    CHECK(sched.next_batch(b2));
    gpumesh::PreemptedSessionInfo p4{};
    CHECK(sched.preempt_for_kv_pressure(p4));
    CHECK(p4.session_id == 4u);
    CHECK(p4.preemption_count == 2u);
    CHECK(p4.kv_exhausted);

    // Cancel and evict checks on session 3.
    CHECK(sched.cancel_session(3u));
    CHECK(!sched.on_decode_token(3u, 3u, 333, gpumesh::ExecutionStatus::OK, 1u));
    CHECK(!sched.has_pending_work());
    sched.evict_session(3u);
    CHECK(sched.active_session_count() == 0u);
    CHECK(!sched.session_config(3u).has_value());
}

void test_mock_backend_mixed_batch_and_parity() {
    constexpr uint32_t kHidden = 16u;
    gpumesh::MockBackendConfig cfg{};
    cfg.hidden_size = kHidden;
    cfg.vocab_size = 50000u;
    cfg.deterministic_seed = 9001u;
    // Note: fixed_token_sequence intentionally empty to test hash/seed parity.

    // Baseline 1: unchunked solo SINGLE execution for 1 session (10 prompt tokens + 4 decode steps).
    const std::vector<int32_t> target_prompt = {101, 102, 103, 104, 105, 106, 107, 108, 109, 110};
    const gpumesh::SessionConfig target_scfg = make_session_cfg(128u, 16u, 7777u);
    std::vector<int32_t> baseline_single_tokens;
    {
        gpumesh::MockComputeBackend solo(cfg);
        CHECK(solo.initialize(gpumesh::StageRole::SINGLE));
        CHECK(solo.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0u, 11u)));
        CHECK(solo.allocate_kv_cache("target", target_scfg));

        const auto p = solo.run_prefill({"target", 0u, make_token_tensor(target_prompt)});
        CHECK(p.status == gpumesh::ExecutionStatus::OK);
        CHECK(p.sampled_token_id.has_value());
        baseline_single_tokens.push_back(*p.sampled_token_id);

        uint32_t pos = static_cast<uint32_t>(target_prompt.size());
        for (int step = 0; step < 4; ++step) {
            const auto d = solo.run_decode_step(
                {"target", pos, make_token_tensor({baseline_single_tokens.back()})});
            CHECK(d.sampled_token_id.has_value());
            baseline_single_tokens.push_back(*d.sampled_token_id);
            ++pos;
        }
    }

    // Baseline 2: unchunked solo 3-stage pipeline execution (FIRST -> MIDDLE -> LAST).
    std::vector<int32_t> baseline_pipeline_tokens;
    {
        gpumesh::MockComputeBackend solo_first(cfg);
        gpumesh::MockComputeBackend solo_mid(cfg);
        gpumesh::MockComputeBackend solo_last(cfg);
        CHECK(solo_first.initialize(gpumesh::StageRole::FIRST));
        CHECK(solo_first.load_model_shard(make_shard(gpumesh::StageRole::FIRST, 0u, 3u)));
        CHECK(solo_mid.initialize(gpumesh::StageRole::MIDDLE));
        CHECK(solo_mid.load_model_shard(make_shard(gpumesh::StageRole::MIDDLE, 4u, 7u)));
        CHECK(solo_last.initialize(gpumesh::StageRole::LAST));
        CHECK(solo_last.load_model_shard(make_shard(gpumesh::StageRole::LAST, 8u, 11u)));
        CHECK(solo_first.allocate_kv_cache("target", target_scfg));
        CHECK(solo_mid.allocate_kv_cache("target", target_scfg));
        CHECK(solo_last.allocate_kv_cache("target", target_scfg));

        const auto pf = solo_first.run_prefill({"target", 0u, make_token_tensor(target_prompt)});
        const auto pm = solo_mid.run_prefill({"target", 0u, *pf.output_activation});
        const auto pl = solo_last.run_prefill({"target", 0u, *pm.output_activation});
        CHECK(pl.sampled_token_id.has_value());
        baseline_pipeline_tokens.push_back(*pl.sampled_token_id);

        uint32_t pos = static_cast<uint32_t>(target_prompt.size());
        for (int step = 0; step < 4; ++step) {
            const auto df = solo_first.run_decode_step(
                {"target", pos, make_token_tensor({baseline_pipeline_tokens.back()})});
            const auto dm = solo_mid.run_decode_step({"target", pos, *df.output_activation});
            const auto dl = solo_last.run_decode_step({"target", pos, *dm.output_activation});
            CHECK(dl.sampled_token_id.has_value());
            baseline_pipeline_tokens.push_back(*dl.sampled_token_id);
            ++pos;
        }
    }

    // Batched + chunked 4-stage pipeline (FIRST -> MIDDLE -> LAST) AND SINGLE with 4 concurrent sessions.
    gpumesh::MockComputeBackend first(cfg);
    gpumesh::MockComputeBackend middle(cfg);
    gpumesh::MockComputeBackend last(cfg);
    gpumesh::MockComputeBackend single_batched(cfg);

    CHECK(first.initialize(gpumesh::StageRole::FIRST));
    CHECK(first.load_model_shard(make_shard(gpumesh::StageRole::FIRST, 0u, 3u)));
    CHECK(middle.initialize(gpumesh::StageRole::MIDDLE));
    CHECK(middle.load_model_shard(make_shard(gpumesh::StageRole::MIDDLE, 4u, 7u)));
    CHECK(last.initialize(gpumesh::StageRole::LAST));
    CHECK(last.load_model_shard(make_shard(gpumesh::StageRole::LAST, 8u, 11u)));
    CHECK(single_batched.initialize(gpumesh::StageRole::SINGLE));
    CHECK(single_batched.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0u, 11u)));

    const std::array<std::string, 4> sids = {"s0", "s1", "target", "s3"};
    for (size_t i = 0; i < sids.size(); ++i) {
        const auto sc = (sids[i] == "target") ? target_scfg : make_session_cfg(128u, 16u, 100u + i);
        CHECK(first.allocate_kv_cache(sids[i], sc));
        CHECK(middle.allocate_kv_cache(sids[i], sc));
        CHECK(last.allocate_kv_cache(sids[i], sc));
        CHECK(single_batched.allocate_kv_cache(sids[i], sc));
    }

    // Pre-prefill s0 and s1 so they are decoding while target & s3 are prefilling.
    auto run_pipeline_batch = [&](const gpumesh::BatchExecutionRequest& first_req,
                                  gpumesh::BatchExecutionResult& last_out) {
        const auto r_first = first.run_batch(first_req);
        CHECK(r_first.status == gpumesh::ExecutionStatus::OK);
        CHECK(r_first.entries.size() == first_req.entries.size());

        gpumesh::BatchExecutionRequest mid_req = first_req;
        for (size_t i = 0; i < mid_req.entries.size(); ++i) {
            CHECK(r_first.entries[i].result.status == gpumesh::ExecutionStatus::OK);
            CHECK(r_first.entries[i].result.output_activation.has_value());
            mid_req.entries[i].payload = *r_first.entries[i].result.output_activation;
        }
        const auto r_mid = middle.run_batch(mid_req);
        CHECK(r_mid.status == gpumesh::ExecutionStatus::OK);

        gpumesh::BatchExecutionRequest last_req = first_req;
        for (size_t i = 0; i < last_req.entries.size(); ++i) {
            CHECK(r_mid.entries[i].result.status == gpumesh::ExecutionStatus::OK);
            CHECK(r_mid.entries[i].result.output_activation.has_value());
            last_req.entries[i].payload = *r_mid.entries[i].result.output_activation;
        }
        last_out = last.run_batch(last_req);
    };

    gpumesh::BatchExecutionRequest init_req{};
    init_req.batch_id = 1u;
    init_req.entries = {
        {"s0", 0u, 0u, gpumesh::BatchPhase::PREFILL, true, false, make_token_tensor({1, 2, 3})},
        {"s1", 1u, 0u, gpumesh::BatchPhase::PREFILL, true, false, make_token_tensor({4, 5})},
    };
    gpumesh::BatchExecutionResult last_r1{};
    run_pipeline_batch(init_req, last_r1);
    gpumesh::BatchExecutionResult single_r1 = single_batched.run_batch(init_req);
    int32_t s0_tok = *last_r1.entries[0].result.sampled_token_id;
    int32_t s1_tok = *last_r1.entries[1].result.sampled_token_id;
    int32_t single_s0_tok = *single_r1.entries[0].result.sampled_token_id;
    int32_t single_s1_tok = *single_r1.entries[1].result.sampled_token_id;

    // Mixed batch 2: s0 decode, s1 decode, target chunk 1 (4 tokens, output_requested=false), s3 prefill.
    gpumesh::BatchExecutionRequest mixed_b2{};
    mixed_b2.batch_id = 2u;
    mixed_b2.entries = {
        {"s0", 0u, 3u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s0_tok})},
        {"s1", 1u, 2u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s1_tok})},
        {"target", 2u, 0u, gpumesh::BatchPhase::PREFILL, false, false,
         make_token_tensor({101, 102, 103, 104})},
        {"s3", 3u, 0u, gpumesh::BatchPhase::PREFILL, true, false, make_token_tensor({8, 9})},
    };
    gpumesh::BatchExecutionRequest single_mixed_b2 = mixed_b2;
    single_mixed_b2.entries[0].payload = make_token_tensor({single_s0_tok});
    single_mixed_b2.entries[1].payload = make_token_tensor({single_s1_tok});
    gpumesh::BatchExecutionResult last_r2{};
    run_pipeline_batch(mixed_b2, last_r2);
    gpumesh::BatchExecutionResult single_r2 = single_batched.run_batch(single_mixed_b2);
    s0_tok = *last_r2.entries[0].result.sampled_token_id;
    s1_tok = *last_r2.entries[1].result.sampled_token_id;
    int32_t s3_tok = *last_r2.entries[3].result.sampled_token_id;
    single_s0_tok = *single_r2.entries[0].result.sampled_token_id;
    single_s1_tok = *single_r2.entries[1].result.sampled_token_id;
    int32_t single_s3_tok = *single_r2.entries[3].result.sampled_token_id;
    // Intermediate chunk must NOT sample and must NOT mark prefill_done.
    CHECK(!last_r2.entries[2].result.sampled_token_id.has_value());
    CHECK(!single_r2.entries[2].result.sampled_token_id.has_value());
    CHECK(last_r2.entries[2].next_sequence_pos == 4u);
    CHECK(last.session_sequence_pos("target") == 4u);

    // Mixed batch 3: target chunk 2 (3 tokens, output_requested=false) + s0/s1/s3 decode.
    gpumesh::BatchExecutionRequest mixed_b3{};
    mixed_b3.batch_id = 3u;
    mixed_b3.entries = {
        {"s0", 0u, 4u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s0_tok})},
        {"s1", 1u, 3u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s1_tok})},
        {"s3", 3u, 2u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s3_tok})},
        {"target", 2u, 4u, gpumesh::BatchPhase::PREFILL, false, false,
         make_token_tensor({105, 106, 107})},
    };
    gpumesh::BatchExecutionRequest single_mixed_b3 = mixed_b3;
    single_mixed_b3.entries[0].payload = make_token_tensor({single_s0_tok});
    single_mixed_b3.entries[1].payload = make_token_tensor({single_s1_tok});
    single_mixed_b3.entries[2].payload = make_token_tensor({single_s3_tok});
    gpumesh::BatchExecutionResult last_r3{};
    run_pipeline_batch(mixed_b3, last_r3);
    gpumesh::BatchExecutionResult single_r3 = single_batched.run_batch(single_mixed_b3);
    s0_tok = *last_r3.entries[0].result.sampled_token_id;
    s1_tok = *last_r3.entries[1].result.sampled_token_id;
    s3_tok = *last_r3.entries[2].result.sampled_token_id;
    single_s0_tok = *single_r3.entries[0].result.sampled_token_id;
    single_s1_tok = *single_r3.entries[1].result.sampled_token_id;
    single_s3_tok = *single_r3.entries[2].result.sampled_token_id;
    CHECK(!last_r3.entries[3].result.sampled_token_id.has_value());
    CHECK(last_r3.entries[3].next_sequence_pos == 7u);

    // Mixed batch 4: target final chunk (3 tokens, output_requested=true) + s0/s1/s3 decode.
    gpumesh::BatchExecutionRequest mixed_b4{};
    mixed_b4.batch_id = 4u;
    mixed_b4.entries = {
        {"s0", 0u, 5u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s0_tok})},
        {"s1", 1u, 4u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s1_tok})},
        {"s3", 3u, 3u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s3_tok})},
        {"target", 2u, 7u, gpumesh::BatchPhase::PREFILL, true, false,
         make_token_tensor({108, 109, 110})},
    };
    gpumesh::BatchExecutionRequest single_mixed_b4 = mixed_b4;
    single_mixed_b4.entries[0].payload = make_token_tensor({single_s0_tok});
    single_mixed_b4.entries[1].payload = make_token_tensor({single_s1_tok});
    single_mixed_b4.entries[2].payload = make_token_tensor({single_s3_tok});
    gpumesh::BatchExecutionResult last_r4{};
    run_pipeline_batch(mixed_b4, last_r4);
    gpumesh::BatchExecutionResult single_r4 = single_batched.run_batch(single_mixed_b4);
    s0_tok = *last_r4.entries[0].result.sampled_token_id;
    s1_tok = *last_r4.entries[1].result.sampled_token_id;
    s3_tok = *last_r4.entries[2].result.sampled_token_id;
    single_s0_tok = *single_r4.entries[0].result.sampled_token_id;
    single_s1_tok = *single_r4.entries[1].result.sampled_token_id;
    single_s3_tok = *single_r4.entries[2].result.sampled_token_id;

    std::vector<int32_t> pipeline_target_tokens;
    std::vector<int32_t> single_target_tokens;
    CHECK(last_r4.entries[3].result.sampled_token_id.has_value());
    CHECK(single_r4.entries[3].result.sampled_token_id.has_value());
    pipeline_target_tokens.push_back(*last_r4.entries[3].result.sampled_token_id);
    single_target_tokens.push_back(*single_r4.entries[3].result.sampled_token_id);

    // 4 concurrent decode steps for all 4 sessions.
    uint32_t target_pos = 10u;
    for (int step = 0; step < 4; ++step) {
        gpumesh::BatchExecutionRequest dec_req{};
        dec_req.batch_id = static_cast<uint64_t>(5 + step);
        dec_req.entries = {
            {"s0", 0u, static_cast<uint32_t>(6 + step), gpumesh::BatchPhase::DECODE, true, false,
             make_token_tensor({s0_tok})},
            {"s1", 1u, static_cast<uint32_t>(5 + step), gpumesh::BatchPhase::DECODE, true, false,
             make_token_tensor({s1_tok})},
            {"s3", 3u, static_cast<uint32_t>(4 + step), gpumesh::BatchPhase::DECODE, true, false,
             make_token_tensor({s3_tok})},
            {"target", 2u, target_pos, gpumesh::BatchPhase::DECODE, true, false,
             make_token_tensor({pipeline_target_tokens.back()})},
        };
        gpumesh::BatchExecutionRequest single_dec_req = dec_req;
        single_dec_req.entries[0].payload = make_token_tensor({single_s0_tok});
        single_dec_req.entries[1].payload = make_token_tensor({single_s1_tok});
        single_dec_req.entries[2].payload = make_token_tensor({single_s3_tok});
        single_dec_req.entries[3].payload = make_token_tensor({single_target_tokens.back()});

        gpumesh::BatchExecutionResult dec_last{};
        run_pipeline_batch(dec_req, dec_last);
        gpumesh::BatchExecutionResult dec_single = single_batched.run_batch(single_dec_req);
        s0_tok = *dec_last.entries[0].result.sampled_token_id;
        s1_tok = *dec_last.entries[1].result.sampled_token_id;
        s3_tok = *dec_last.entries[2].result.sampled_token_id;
        single_s0_tok = *dec_single.entries[0].result.sampled_token_id;
        single_s1_tok = *dec_single.entries[1].result.sampled_token_id;
        single_s3_tok = *dec_single.entries[2].result.sampled_token_id;
        pipeline_target_tokens.push_back(*dec_last.entries[3].result.sampled_token_id);
        single_target_tokens.push_back(*dec_single.entries[3].result.sampled_token_id);
        ++target_pos;
    }

    CHECK(pipeline_target_tokens == baseline_pipeline_tokens);
    CHECK(single_target_tokens == baseline_single_tokens);

    // Error isolation & truncate test in run_batch.
    gpumesh::BatchExecutionRequest err_req{};
    err_req.batch_id = 99u;
    err_req.entries = {
        {"missing", 9u, 0u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({1})},
        {"s0", 0u, 999u, gpumesh::BatchPhase::DECODE, true, false, make_token_tensor({s0_tok})},
        {"s1", 1u, 3u, gpumesh::BatchPhase::DECODE, true, true, make_token_tensor({123})},
    };
    const auto err_res = single_batched.run_batch(err_req);
    CHECK(err_res.status == gpumesh::ExecutionStatus::OK);
    CHECK(err_res.entries.size() == 3u);
    CHECK(err_res.entries[0].result.status == gpumesh::ExecutionStatus::ERROR);
    CHECK(err_res.entries[1].result.status == gpumesh::ExecutionStatus::ERROR);
    CHECK(err_res.entries[2].result.status == gpumesh::ExecutionStatus::OK);
    CHECK(err_res.entries[2].next_sequence_pos == 4u);
}

void test_turn_reset_and_stop_commit_semantics() {
    // 1. A STOP decode return (or DECODE_COMPLETE without token payload) must
    //    not record a placeholder token in committed_tokens.
    {
        gpumesh::BatchScheduler sched(gpumesh::BatchSchedulerConfig{});
        const auto scfg = make_session_cfg(64u, 4u, 7u);
        CHECK(sched.submit_turn(801u, {1, 2}, scfg));
        gpumesh::ScheduledBatch b{};
        CHECK(sched.next_batch(b));
        CHECK(sched.on_decode_token(801u, 2u, 0, gpumesh::ExecutionStatus::STOP_MAX_TOKENS, 1u));
        gpumesh::PreemptedSessionInfo p{};
        CHECK(sched.preempt_for_kv_pressure(p));
        CHECK(p.session_id == 801u);
        CHECK(p.committed_tokens.empty());
    }
    {
        gpumesh::BatchScheduler sched(gpumesh::BatchSchedulerConfig{});
        const auto scfg = make_session_cfg(64u, 4u, 8u);
        CHECK(sched.submit_turn(802u, {3, 4}, scfg));
        gpumesh::ScheduledBatch b{};
        CHECK(sched.next_batch(b));
        CHECK(sched.on_credit(b.batch_id, 1u));
        CHECK(sched.on_decode_token(802u, 2u, 222, gpumesh::ExecutionStatus::OK, 1u));
        CHECK(sched.next_batch(b));
        CHECK(b.entries.size() == 1u);
        CHECK(b.entries[0].phase == gpumesh::BatchPhase::DECODE);
        CHECK(sched.on_credit(b.batch_id, 1u));
        CHECK(sched.on_decode_token(802u, 3u, 333, gpumesh::ExecutionStatus::STOP_MAX_TOKENS, 1u));
        gpumesh::PreemptedSessionInfo p{};
        CHECK(sched.preempt_for_kv_pressure(p));
        CHECK(p.session_id == 802u);
        CHECK((p.committed_tokens == std::vector<int32_t>{222}));
    }

    // 2. Truncate to sequence_pos == 0 starts a new turn: max_tokens counter resets.
    {
        gpumesh::MockBackendConfig bcfg{};
        bcfg.hidden_size = 16u;
        bcfg.vocab_size = 1000u;
        bcfg.deterministic_seed = 99u;
        gpumesh::MockComputeBackend mock(bcfg);
        CHECK(mock.initialize(gpumesh::StageRole::SINGLE));
        CHECK(mock.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0u, 3u)));

        const auto mt = make_session_cfg(64u, 2u, 77u);
        CHECK(mock.allocate_kv_cache("mt", mt));

        gpumesh::BatchExecutionRequest pre{};
        pre.batch_id = 1u;
        pre.entries = {{"mt", 0u, 0u, gpumesh::BatchPhase::PREFILL, true, false,
                       make_token_tensor({1, 2, 3})}};
        const auto r1 = mock.run_batch(pre);
        CHECK(r1.status == gpumesh::ExecutionStatus::OK);
        CHECK(r1.entries.size() == 1u);
        CHECK(r1.entries[0].result.status == gpumesh::ExecutionStatus::OK);
        CHECK(r1.entries[0].result.sampled_token_id.has_value());
        CHECK(r1.entries[0].next_sequence_pos == 3u);
        const int32_t t1 = *r1.entries[0].result.sampled_token_id;

        gpumesh::BatchExecutionRequest dec{};
        dec.batch_id = 2u;
        dec.entries = {{"mt", 0u, 3u, gpumesh::BatchPhase::DECODE, true, false,
                       make_token_tensor({t1})}};
        const auto r2 = mock.run_batch(dec);
        CHECK(r2.entries.size() == 1u);
        CHECK(r2.entries[0].result.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
        CHECK(r2.entries[0].next_sequence_pos == 4u);

        // New turn on the same session with truncate at pos 0.
        gpumesh::BatchExecutionRequest turn2{pre};
        turn2.batch_id = 3u;
        turn2.entries[0].truncate = true;
        const auto r3 = mock.run_batch(turn2);
        CHECK(r3.entries.size() == 1u);
        CHECK(r3.entries[0].result.status == gpumesh::ExecutionStatus::OK);
        CHECK(r3.entries[0].result.sampled_token_id.has_value());
        CHECK(r3.entries[0].next_sequence_pos == 3u);
        const int32_t t2 = *r3.entries[0].result.sampled_token_id;
        CHECK(t2 == t1);

        gpumesh::BatchExecutionRequest dec2{dec};
        dec2.batch_id = 4u;
        dec2.entries[0].payload = make_token_tensor({t2});
        const auto r4 = mock.run_batch(dec2);
        CHECK(r4.entries.size() == 1u);
        CHECK(r4.entries[0].result.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

        // max_tokens == 0 means unlimited (parity with LlamaCppBackend).
        const auto unlim = make_session_cfg(64u, 0u, 88u);
        CHECK(mock.allocate_kv_cache("ul", unlim));
        gpumesh::BatchExecutionRequest upre{};
        upre.batch_id = 5u;
        upre.entries = {{"ul", 0u, 0u, gpumesh::BatchPhase::PREFILL, true, false,
                         make_token_tensor({5, 6})}};
        const auto u1 = mock.run_batch(upre);
        CHECK(u1.entries.size() == 1u);
        CHECK(u1.entries[0].result.status == gpumesh::ExecutionStatus::OK);
        CHECK(u1.entries[0].result.sampled_token_id.has_value());
        gpumesh::BatchExecutionRequest udec{};
        udec.batch_id = 6u;
        udec.entries = {{"ul", 0u, 2u, gpumesh::BatchPhase::DECODE, true, false,
                         make_token_tensor({*u1.entries[0].result.sampled_token_id})}};
        const auto u2 = mock.run_batch(udec);
        CHECK(u2.entries.size() == 1u);
        CHECK(u2.entries[0].result.status == gpumesh::ExecutionStatus::OK);
    }
}

void test_cancelled_turn_tombstone_and_unsolicited_token_guard() {
    gpumesh::BatchSchedulerConfig cfg{};
    cfg.max_inflight_batches = 4u;
    gpumesh::BatchScheduler sched(cfg);

    std::array<uint8_t, 16> turn1{};
    turn1[0] = 1u;
    std::array<uint8_t, 16> turn2{};
    turn2[0] = 2u;

    const auto scfg = make_session_cfg(64u, 8u, 55u);
    CHECK(sched.submit_turn(901u, {10, 11}, scfg, turn1));
    gpumesh::ScheduledBatch b1{};
    CHECK(sched.next_batch(b1));
    CHECK(b1.entries.size() == 1u);
    CHECK(b1.entries[0].turn_id == turn1);

    // Cancel turn1 while its batch is still in flight, then immediately start turn2 on same session.
    CHECK(sched.cancel_session(901u));
    CHECK(sched.submit_turn(901u, {20, 21}, scfg, turn2));
    gpumesh::ScheduledBatch b2{};
    CHECK(sched.next_batch(b2));
    CHECK(b2.entries.size() == 1u);
    CHECK(b2.entries[0].turn_id == turn2);

    // Stale token from cancelled turn1 must be dropped and must not disturb turn2.
    CHECK(!sched.on_decode_token(901u, 2u, 111, gpumesh::ExecutionStatus::OK, 1u, turn1));

    // Legitimate token for turn2 succeeds.
    CHECK(sched.on_decode_token(901u, 2u, 222, gpumesh::ExecutionStatus::OK, 1u, turn2));

    // Unsolicited duplicate token while not awaiting_token must be rejected.
    CHECK(!sched.on_decode_token(901u, 3u, 333, gpumesh::ExecutionStatus::OK, 1u, turn2));
}

} // namespace

int main() {
    test_chunked_prefill_output_requested_inv3();
    test_decode_priority_prefill_cap_and_antistarvation();
    test_inflight_credits_and_generation_fencing();
    test_preemption_order_and_kv_exhausted();
    test_mock_backend_mixed_batch_and_parity();
    test_turn_reset_and_stop_commit_semantics();
    test_cancelled_turn_tombstone_and_unsolicited_token_guard();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all BatchScheduler and MockComputeBackend::run_batch tests passed.\n";
    return 0;
}
