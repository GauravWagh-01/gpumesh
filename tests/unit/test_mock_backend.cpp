#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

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

gpumesh::Tensor make_token_tensor(const std::vector<int32_t>& tokens) {
    gpumesh::Tensor t{};
    t.data_type = gpumesh::DataType::INT32;
    t.dims = {1U, static_cast<uint32_t>(tokens.size()), 1U, 1U};
    t.data.resize(tokens.size() * sizeof(int32_t));
    if (!tokens.empty()) {
        std::memcpy(t.data.data(), tokens.data(), t.data.size());
    }
    return t;
}

gpumesh::Tensor make_activation_tensor(uint32_t seq_len,
                                       uint32_t hidden_size,
                                       float fill_base) {
    gpumesh::Tensor t{};
    t.data_type = gpumesh::DataType::FP32;
    t.dims = {1U, seq_len, hidden_size, 1U};
    const size_t elems = static_cast<size_t>(seq_len) * static_cast<size_t>(hidden_size);
    t.data.resize(elems * sizeof(float));
    for (size_t i = 0; i < elems; ++i) {
        const float v = fill_base + static_cast<float>(i) * 0.01f;
        std::memcpy(t.data.data() + i * sizeof(float), &v, sizeof(float));
    }
    return t;
}

bool all_floats_finite(const gpumesh::Tensor& t) {
    if (t.data_type != gpumesh::DataType::FP32 || !t.is_valid()) {
        return false;
    }
    const size_t count = t.data.size() / sizeof(float);
    for (size_t i = 0; i < count; ++i) {
        float v = 0.0f;
        std::memcpy(&v, t.data.data() + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v)) {
            return false;
        }
    }
    return true;
}

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "mock-model";
    shard.model_version = "v1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

gpumesh::SessionConfig make_session_cfg(uint32_t context_length = 64,
                                        uint32_t max_tokens = 8,
                                        std::vector<int32_t> eos_ids = {}) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = context_length;
    cfg.batch_size = 1;
    cfg.stop.max_tokens = max_tokens;
    cfg.stop.eos_token_ids = std::move(eos_ids);
    return cfg;
}

void test_init_and_shard_validation() {
    gpumesh::MockComputeBackend backend{};

    // Cannot load shard before initialize
    CHECK(!backend.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 3)));

    CHECK(backend.initialize(gpumesh::StageRole::FIRST));
    // Role mismatch rejected
    CHECK(!backend.load_model_shard(make_shard(gpumesh::StageRole::LAST, 0, 3)));
    // Invalid layer range rejected
    CHECK(!backend.load_model_shard(make_shard(gpumesh::StageRole::FIRST, 5, 2)));
    // Cannot allocate KV cache before shard loaded
    CHECK(!backend.allocate_kv_cache("s0", make_session_cfg()));

    CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::FIRST, 0, 3)));
    CHECK(!backend.allocate_kv_cache("", make_session_cfg()));
    CHECK(!backend.allocate_kv_cache("s0", make_session_cfg(0)));
    CHECK(backend.allocate_kv_cache("s0", make_session_cfg()));
    // Duplicate active session rejected
    CHECK(!backend.allocate_kv_cache("s0", make_session_cfg()));
}

void test_pipeline_all_four_roles_and_multi_step() {
    constexpr uint32_t kHidden = 16;
    gpumesh::MockBackendConfig cfg{};
    cfg.hidden_size = kHidden;
    cfg.deterministic_seed = 1234;
    cfg.fixed_token_sequence = {11, 22, 33, 44};

    gpumesh::MockComputeBackend first(cfg);
    gpumesh::MockComputeBackend middle(cfg);
    gpumesh::MockComputeBackend last(cfg);
    gpumesh::MockComputeBackend single(cfg);

    CHECK(first.initialize(gpumesh::StageRole::FIRST));
    CHECK(first.load_model_shard(make_shard(gpumesh::StageRole::FIRST, 0, 3)));
    CHECK(middle.initialize(gpumesh::StageRole::MIDDLE));
    CHECK(middle.load_model_shard(make_shard(gpumesh::StageRole::MIDDLE, 4, 7)));
    CHECK(last.initialize(gpumesh::StageRole::LAST));
    CHECK(last.load_model_shard(make_shard(gpumesh::StageRole::LAST, 8, 11)));
    CHECK(single.initialize(gpumesh::StageRole::SINGLE));
    CHECK(single.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 11)));

    const std::string sid = "pipe-1";
    const auto scfg = make_session_cfg(32, 4, {});
    CHECK(first.allocate_kv_cache(sid, scfg));
    CHECK(middle.allocate_kv_cache(sid, scfg));
    CHECK(last.allocate_kv_cache(sid, scfg));
    CHECK(single.allocate_kv_cache(sid, scfg));

    // Multi-token prefill (P = 5)
    const std::vector<int32_t> prompt = {1, 2, 3, 4, 5};
    const auto p_first = first.run_prefill({sid, 0, make_token_tensor(prompt)});
    CHECK(p_first.status == gpumesh::ExecutionStatus::OK);
    CHECK(p_first.output_activation.has_value());
    CHECK(!p_first.sampled_token_id.has_value());
    CHECK((p_first.output_activation->dims == std::array<uint32_t, 4>{1U, 5U, kHidden, 1U}));
    CHECK(all_floats_finite(*p_first.output_activation));
    CHECK(first.session_sequence_pos(sid) == 5U);

    const auto p_mid = middle.run_prefill({sid, 0, *p_first.output_activation});
    CHECK(p_mid.status == gpumesh::ExecutionStatus::OK);
    CHECK(p_mid.output_activation.has_value());
    CHECK(!p_mid.sampled_token_id.has_value());
    CHECK((p_mid.output_activation->dims == std::array<uint32_t, 4>{1U, 5U, kHidden, 1U}));
    CHECK(all_floats_finite(*p_mid.output_activation));
    CHECK(middle.session_sequence_pos(sid) == 5U);

    // LAST emits ONLY sampled_token_id (no output_activation)
    const auto p_last = last.run_prefill({sid, 0, *p_mid.output_activation});
    CHECK(p_last.status == gpumesh::ExecutionStatus::OK);
    CHECK(!p_last.output_activation.has_value());
    CHECK(p_last.sampled_token_id == 11);
    CHECK(last.session_sequence_pos(sid) == 5U);

    // SINGLE also emits ONLY sampled_token_id
    const auto p_single = single.run_prefill({sid, 0, make_token_tensor(prompt)});
    CHECK(p_single.status == gpumesh::ExecutionStatus::OK);
    CHECK(!p_single.output_activation.has_value());
    CHECK(p_single.sampled_token_id == 11);
    CHECK(single.session_sequence_pos(sid) == 5U);

    // Multi-step decode through FIRST -> MIDDLE -> LAST and SINGLE
    int32_t next_tok = *p_last.sampled_token_id;
    uint32_t pos = 5;
    for (int step = 1; step < 4; ++step) {
        const auto d_first = first.run_decode_step({sid, pos, make_token_tensor({next_tok})});
        CHECK(d_first.status == gpumesh::ExecutionStatus::OK);
        CHECK(d_first.output_activation.has_value());
        CHECK((d_first.output_activation->dims == std::array<uint32_t, 4>{1U, 1U, kHidden, 1U}));
        CHECK(all_floats_finite(*d_first.output_activation));

        const auto d_mid = middle.run_decode_step({sid, pos, *d_first.output_activation});
        CHECK(d_mid.status == gpumesh::ExecutionStatus::OK);
        CHECK(d_mid.output_activation.has_value());
        CHECK((d_mid.output_activation->dims == std::array<uint32_t, 4>{1U, 1U, kHidden, 1U}));

        const auto d_last = last.run_decode_step({sid, pos, *d_mid.output_activation});
        CHECK(!d_last.output_activation.has_value());
        CHECK(d_last.sampled_token_id == cfg.fixed_token_sequence[static_cast<size_t>(step)]);

        const auto d_single =
            single.run_decode_step({sid, pos, make_token_tensor({next_tok})});
        CHECK(!d_single.output_activation.has_value());
        CHECK(d_single.sampled_token_id == cfg.fixed_token_sequence[static_cast<size_t>(step)]);

        if (step < 3) {
            CHECK(d_last.status == gpumesh::ExecutionStatus::OK);
            CHECK(d_single.status == gpumesh::ExecutionStatus::OK);
        } else {
            CHECK(d_last.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
            CHECK(d_single.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
        }

        next_tok = *d_last.sampled_token_id;
        ++pos;
    }

    CHECK(first.session_sequence_pos(sid) == 8U);
    CHECK(middle.session_sequence_pos(sid) == 8U);
    CHECK(last.session_sequence_pos(sid) == 8U);
    CHECK(single.session_sequence_pos(sid) == 8U);
}

void test_final_token_only_lm_head_contract() {
    constexpr uint32_t kHidden = 8;
    gpumesh::MockBackendConfig cfg{};
    cfg.hidden_size = kHidden;
    cfg.vocab_size = 50000;
    cfg.deterministic_seed = 777;

    gpumesh::MockComputeBackend last(cfg);
    CHECK(last.initialize(gpumesh::StageRole::LAST));
    CHECK(last.load_model_shard(make_shard(gpumesh::StageRole::LAST, 4, 7)));

    CHECK(last.allocate_kv_cache("a", make_session_cfg(16, 4)));
    CHECK(last.allocate_kv_cache("b", make_session_cfg(16, 4)));

    gpumesh::Tensor act_a = make_activation_tensor(4, kHidden, 1.0f);
    gpumesh::Tensor act_b = act_a;

    // Modify ONLY an earlier row (position 0), keep final row (position 3) identical.
    const float perturbed = 999.0f;
    std::memcpy(act_b.data.data(), &perturbed, sizeof(float));

    const auto res_a = last.run_prefill({"a", 0, act_a});
    const auto res_b = last.run_prefill({"b", 0, act_b});
    CHECK(res_a.status == gpumesh::ExecutionStatus::OK);
    CHECK(res_b.status == gpumesh::ExecutionStatus::OK);
    CHECK(!res_a.output_activation.has_value());
    CHECK(!res_b.output_activation.has_value());
    CHECK(res_a.sampled_token_id == res_b.sampled_token_id);

    // Perturbing the final row changes the LM head hash/input.
    CHECK(last.allocate_kv_cache("c", make_session_cfg(16, 4)));
    gpumesh::Tensor act_c = act_a;
    const size_t last_row_offset = static_cast<size_t>(3U * kHidden) * sizeof(float);
    std::memcpy(act_c.data.data() + last_row_offset, &perturbed, sizeof(float));
    const auto res_c = last.run_prefill({"c", 0, act_c});
    CHECK(res_c.status == gpumesh::ExecutionStatus::OK);
    CHECK(res_c.sampled_token_id != res_a.sampled_token_id);
}

void test_stop_eos_and_max_tokens() {
    gpumesh::MockBackendConfig cfg{};
    cfg.fixed_token_sequence = {10, 20, 999, 30};

    gpumesh::MockComputeBackend backend(cfg);
    CHECK(backend.initialize(gpumesh::StageRole::SINGLE));
    CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 1)));

    // EOS before max_tokens
    CHECK(backend.allocate_kv_cache("eos", make_session_cfg(16, 10, {999})));
    auto r = backend.run_prefill({"eos", 0, make_token_tensor({1, 2})});
    CHECK(r.status == gpumesh::ExecutionStatus::OK && r.sampled_token_id == 10);
    r = backend.run_decode_step({"eos", 2, make_token_tensor({10})});
    CHECK(r.status == gpumesh::ExecutionStatus::OK && r.sampled_token_id == 20);
    r = backend.run_decode_step({"eos", 3, make_token_tensor({20})});
    CHECK(r.status == gpumesh::ExecutionStatus::STOP_EOS && r.sampled_token_id == 999);

    // EOS takes precedence when hit on the exact max_tokens boundary
    CHECK(backend.allocate_kv_cache("eos_exact", make_session_cfg(16, 3, {999})));
    r = backend.run_prefill({"eos_exact", 0, make_token_tensor({1})});
    CHECK(r.status == gpumesh::ExecutionStatus::OK);
    r = backend.run_decode_step({"eos_exact", 1, make_token_tensor({10})});
    CHECK(r.status == gpumesh::ExecutionStatus::OK);
    r = backend.run_decode_step({"eos_exact", 2, make_token_tensor({20})});
    CHECK(r.status == gpumesh::ExecutionStatus::STOP_EOS);

    // STOP_MAX_TOKENS on prefill when max_tokens == 1
    CHECK(backend.allocate_kv_cache("max1", make_session_cfg(16, 1, {999})));
    r = backend.run_prefill({"max1", 0, make_token_tensor({1, 2, 3})});
    CHECK(r.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(r.sampled_token_id == 10);
}

void test_sequence_pos_and_prefill_errors() {
    gpumesh::MockBackendConfig cfg{};
    cfg.hidden_size = 8;

    gpumesh::MockComputeBackend backend(cfg);
    CHECK(backend.initialize(gpumesh::StageRole::SINGLE));
    CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 1)));
    CHECK(backend.allocate_kv_cache("s1", make_session_cfg(4, 10)));

    // Missing session
    CHECK(backend.run_prefill({"missing", 0, make_token_tensor({1})}).status ==
          gpumesh::ExecutionStatus::ERROR);

    // Decode before prefill rejected
    CHECK(backend.run_decode_step({"s1", 0, make_token_tensor({1})}).status ==
          gpumesh::ExecutionStatus::ERROR);

    // Prefill with non-zero sequence_pos rejected
    CHECK(backend.run_prefill({"s1", 1, make_token_tensor({1})}).status ==
          gpumesh::ExecutionStatus::ERROR);

    // Wrong dtype for SINGLE rejected
    CHECK(backend.run_prefill({"s1", 0, make_activation_tensor(1, 8, 0.0f)}).status ==
          gpumesh::ExecutionStatus::ERROR);

    // Valid prefill of length 3
    CHECK(backend.run_prefill({"s1", 0, make_token_tensor({1, 2, 3})}).status ==
          gpumesh::ExecutionStatus::OK);

    // Duplicate prefill rejected
    CHECK(backend.run_prefill({"s1", 0, make_token_tensor({1})}).status ==
          gpumesh::ExecutionStatus::ERROR);

    // Wrong sequence_pos on decode rejected
    CHECK(backend.run_decode_step({"s1", 2, make_token_tensor({4})}).status ==
          gpumesh::ExecutionStatus::ERROR);
    CHECK(backend.run_decode_step({"s1", 4, make_token_tensor({4})}).status ==
          gpumesh::ExecutionStatus::ERROR);

    // Valid decode fills context_length (pos 3 -> next_pos 4)
    CHECK(backend.run_decode_step({"s1", 3, make_token_tensor({4})}).status ==
          gpumesh::ExecutionStatus::OK);

    // Context overflow rejected
    CHECK(backend.run_decode_step({"s1", 4, make_token_tensor({5})}).status ==
          gpumesh::ExecutionStatus::ERROR);
}

void test_max_kv_sessions_and_eviction() {
    gpumesh::MockBackendConfig cfg{};
    cfg.max_kv_sessions = 2;

    gpumesh::MockComputeBackend backend(cfg);
    CHECK(backend.initialize(gpumesh::StageRole::SINGLE));
    CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 1)));

    CHECK(backend.active_session_count() == 0U);
    CHECK(!backend.has_session("a"));
    CHECK(!backend.session_sequence_pos("a").has_value());

    CHECK(backend.allocate_kv_cache("a", make_session_cfg()));
    CHECK(backend.allocate_kv_cache("b", make_session_cfg()));
    CHECK(backend.active_session_count() == 2U);
    CHECK(backend.has_session("a"));
    CHECK(backend.has_session("b"));

    // Capacity reached
    CHECK(!backend.allocate_kv_cache("c", make_session_cfg()));

    // Evict frees slot and is idempotent
    backend.evict_session("a");
    backend.evict_session("a");
    backend.evict_session("does-not-exist");
    CHECK(!backend.has_session("a"));
    CHECK(backend.active_session_count() == 1U);
    CHECK(!backend.session_sequence_pos("a").has_value());

    CHECK(backend.allocate_kv_cache("c", make_session_cfg()));
    CHECK(backend.active_session_count() == 2U);
}

void test_fail_on_step() {
    // Prefill failure (fail_on_step == 0)
    {
        gpumesh::MockBackendConfig cfg{};
        cfg.fail_on_step = 0;
        cfg.fail_error_code = 503;
        cfg.fail_error_message = "boom prefill";

        gpumesh::MockComputeBackend backend(cfg);
        CHECK(backend.initialize(gpumesh::StageRole::SINGLE));
        CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 1)));
        CHECK(backend.allocate_kv_cache("f0", make_session_cfg()));

        const auto res = backend.run_prefill({"f0", 0, make_token_tensor({1, 2})});
        CHECK(res.status == gpumesh::ExecutionStatus::ERROR);
        CHECK(res.error_code == 503);
        CHECK(res.error_message == "boom prefill");
        CHECK(backend.session_sequence_pos("f0") == 0U);
    }

    // Decode failure for SINGLE (fail_on_step == 2 -> fails on 2nd decode step)
    {
        gpumesh::MockBackendConfig cfg{};
        cfg.fail_on_step = 2;
        cfg.fail_error_code = 502;
        cfg.fail_error_message = "boom decode";
        cfg.fixed_token_sequence = {1, 2, 3, 4};

        gpumesh::MockComputeBackend backend(cfg);
        CHECK(backend.initialize(gpumesh::StageRole::SINGLE));
        CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 1)));
        CHECK(backend.allocate_kv_cache("f2", make_session_cfg(16, 10)));

        CHECK(backend.run_prefill({"f2", 0, make_token_tensor({100})}).status ==
              gpumesh::ExecutionStatus::OK);
        CHECK(backend.run_decode_step({"f2", 1, make_token_tensor({1})}).status ==
              gpumesh::ExecutionStatus::OK);
        const auto fail_res = backend.run_decode_step({"f2", 2, make_token_tensor({2})});
        CHECK(fail_res.status == gpumesh::ExecutionStatus::ERROR);
        CHECK(fail_res.error_code == 502);
        CHECK(fail_res.error_message == "boom decode");
        CHECK(backend.session_sequence_pos("f2") == 2U);
    }

    // Decode failure for FIRST (step counter)
    {
        gpumesh::MockBackendConfig cfg{};
        cfg.hidden_size = 8;
        cfg.fail_on_step = 1;
        cfg.fail_error_code = 504;
        cfg.fail_error_message = "boom first";

        gpumesh::MockComputeBackend backend(cfg);
        CHECK(backend.initialize(gpumesh::StageRole::FIRST));
        CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::FIRST, 0, 1)));
        CHECK(backend.allocate_kv_cache("ff", make_session_cfg(16, 10)));

        CHECK(backend.run_prefill({"ff", 0, make_token_tensor({100})}).status ==
              gpumesh::ExecutionStatus::OK);
        const auto fail_res = backend.run_decode_step({"ff", 1, make_token_tensor({1})});
        CHECK(fail_res.status == gpumesh::ExecutionStatus::ERROR);
        CHECK(fail_res.error_code == 504);
        CHECK(backend.session_sequence_pos("ff") == 1U);
    }
}

void test_concurrent_sessions_isolation() {
    gpumesh::MockBackendConfig cfg{};
    cfg.max_kv_sessions = 16;
    cfg.prefill_latency_ms = 2;
    cfg.decode_latency_ms = 1;
    cfg.fixed_token_sequence = {5, 6, 7, 8, 9};

    gpumesh::MockComputeBackend backend(cfg);
    CHECK(backend.initialize(gpumesh::StageRole::SINGLE));
    CHECK(backend.load_model_shard(make_shard(gpumesh::StageRole::SINGLE, 0, 3)));

    constexpr int kNumThreads = 8;
    std::vector<std::thread> threads;
    std::vector<bool> thread_ok(kNumThreads, true);
    threads.reserve(kNumThreads);

    for (int i = 0; i < kNumThreads; ++i) {
        threads.emplace_back([&, i]() {
            const std::string sid = "conc-" + std::to_string(i);
            const uint32_t prompt_len = static_cast<uint32_t>(i + 1);
            if (!backend.allocate_kv_cache(sid, make_session_cfg(64, 4, {}))) {
                thread_ok[static_cast<size_t>(i)] = false;
                return;
            }
            std::vector<int32_t> prompt(prompt_len, i + 10);
            auto res = backend.run_prefill({sid, 0, make_token_tensor(prompt)});
            if (res.status != gpumesh::ExecutionStatus::OK || res.sampled_token_id != 5) {
                thread_ok[static_cast<size_t>(i)] = false;
                return;
            }
            uint32_t pos = prompt_len;
            int32_t tok = *res.sampled_token_id;
            for (int step = 1; step < 4; ++step) {
                auto dres = backend.run_decode_step({sid, pos, make_token_tensor({tok})});
                const auto expected_status =
                    (step == 3) ? gpumesh::ExecutionStatus::STOP_MAX_TOKENS
                                : gpumesh::ExecutionStatus::OK;
                if (dres.status != expected_status ||
                    dres.sampled_token_id != cfg.fixed_token_sequence[static_cast<size_t>(step)]) {
                    thread_ok[static_cast<size_t>(i)] = false;
                    return;
                }
                tok = *dres.sampled_token_id;
                ++pos;
            }
            if (backend.session_sequence_pos(sid) != prompt_len + 3U) {
                thread_ok[static_cast<size_t>(i)] = false;
            }
        });
    }

    for (auto& t : threads) {
        t.join();
    }

    for (int i = 0; i < kNumThreads; ++i) {
        CHECK(thread_ok[static_cast<size_t>(i)]);
    }
    CHECK(backend.active_session_count() == static_cast<size_t>(kNumThreads));
}

} // namespace

int main() {
    test_init_and_shard_validation();
    test_pipeline_all_four_roles_and_multi_step();
    test_final_token_only_lm_head_contract();
    test_stop_eos_and_max_tokens();
    test_sequence_pos_and_prefill_errors();
    test_max_kv_sessions_and_eviction();
    test_fail_on_step();
    test_concurrent_sessions_isolation();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all MockComputeBackend unit tests passed.\n";
    return 0;
}
