// Milestone 4 live llama.cpp integration test (requires the downloaded
// Llama 3.2 1B Instruct Q4_K_M GGUF model; skips cleanly when absent).
//
// Covers:
//   1. SINGLE role: real model load, tokenize, prefill, greedy decode loop,
//      stop conditions (STOP_MAX_TOKENS / STOP_EOS), evict_session cleanup.
//   2. 4-shard pipeline (FIRST 0..3 -> MIDDLE 4..7 -> MIDDLE 8..11 -> LAST 12..15)
//      over the synthetic shard artifacts, compared token-for-token against SINGLE.

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include "gpumesh/llama_cpp_backend.hpp"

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

// Runs a greedy generation through one backend role. `prefill_payload` is the
// INT32 prompt (FIRST/SINGLE) or FP32 hidden state (MIDDLE/LAST).
bool run_greedy_single(gpumesh::LlamaCppBackend& backend,
                       const std::vector<int32_t>& prompt_tokens,
                       uint32_t max_tokens,
                       std::vector<int32_t>& generated,
                       std::string& err_out) {
    generated.clear();
    gpumesh::SessionConfig cfg = make_greedy_config(512u, max_tokens);
    if (!backend.allocate_kv_cache("sess-single", cfg)) {
        err_out = backend.last_error();
        return false;
    }
    gpumesh::ExecutionRequest prefill{};
    prefill.session_id = "sess-single";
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
        step.session_id = "sess-single";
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

// Runs one token through the 4-stage pipeline: FIRST -> MIDDLE -> MIDDLE -> LAST.
bool pipeline_step(gpumesh::LlamaCppBackend& first,
                   gpumesh::LlamaCppBackend& middle_a,
                   gpumesh::LlamaCppBackend& middle_b,
                   gpumesh::LlamaCppBackend& last,
                   const std::string& session_id,
                   uint32_t pos,
                   const gpumesh::Tensor& first_payload,
                   bool is_prefill,
                   gpumesh::ExecutionResult& last_result,
                   std::string& err_out) {
    gpumesh::LlamaCppBackend* stages[4] = {&first, &middle_a, &middle_b, &last};
    gpumesh::ExecutionRequest req{};
    req.session_id = session_id;
    req.sequence_pos = pos;
    req.payload = first_payload;

    gpumesh::ExecutionResult res{};
    for (int i = 0; i < 4; ++i) {
        res = is_prefill ? stages[i]->run_prefill(req) : stages[i]->run_decode_step(req);
        if (res.status == gpumesh::ExecutionStatus::ERROR) {
            err_out = "pipeline stage " + std::to_string(i) + " failed: " +
                      res.error_message;
            return false;
        }
        if (i < 3) {
            if (!res.output_activation.has_value()) {
                err_out = "pipeline stage " + std::to_string(i) +
                          " produced no hidden-state activation";
                return false;
            }
            req.payload = *res.output_activation;
        }
    }
    last_result = res;
    return true;
}

}  // namespace

int main() {
    const std::filesystem::path model_path(GPUMESH_TEST_MODEL_PATH);
    if (!std::filesystem::exists(model_path)) {
        std::cout << "[SKIP] live llama.cpp test: model file not found: "
                  << model_path.string() << '\n';
        return 0;
    }
    if (!gpumesh::LlamaCppBackend::is_enabled()) {
        std::cout << "[SKIP] live llama.cpp test: GPUMESH_ENABLE_LLAMA_CPP is OFF\n";
        return 0;
    }

    const std::string model_str = model_path.string();
    const std::filesystem::path temp_root =
        std::filesystem::temp_directory_path() / "gpumesh_llama_live_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_root, ec);
    std::filesystem::create_directories(temp_root, ec);

    // ---- 1. Single-role real inference ----
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> single_ids;
    {
        gpumesh::LlamaCppBackend single;
        single.set_source_gguf_path(model_str);
        single.set_threads(8);
        CHECK(single.initialize(gpumesh::StageRole::SINGLE));

        gpumesh::ShardAssignment assign{};
        assign.model_id = "llama-3.2-1b-instruct";
        assign.model_version = "1";
        assign.start_layer = 0u;
        assign.end_layer = 15u;
        assign.role = gpumesh::StageRole::SINGLE;
        CHECK(single.load_model_shard(assign));

        CHECK(single.tokenize("The capital of France is", prompt_tokens, true));
        CHECK(!prompt_tokens.empty());
        std::cout << "[INFO] prompt tokens: " << prompt_tokens.size() << '\n';

        std::string err;
        const bool ok = run_greedy_single(single, prompt_tokens, 8u, single_ids, err);
        if (!ok) {
            std::cerr << "[FAIL] SINGLE generation: " << err << " (last_error="
                      << single.last_error() << ")\n";
            ++g_failures;
        }
        CHECK(single_ids.size() == 8u);

        std::string text;
        CHECK(single.detokenize(single_ids, text));
        CHECK(!text.empty());
        std::cout << "[INFO] SINGLE greedy tokens:";
        for (int32_t id : single_ids) {
            std::cout << ' ' << id;
        }
        std::cout << "\n[INFO] SINGLE generated text: " << text << '\n';

        single.evict_session("sess-single");
        gpumesh::ExecutionRequest after_evict{};
        after_evict.session_id = "sess-single";
        after_evict.payload = make_token_tensor(prompt_tokens);
        gpumesh::ExecutionResult evicted_res = single.run_prefill(after_evict);
        CHECK(evicted_res.status == gpumesh::ExecutionStatus::ERROR);
    }

    // ---- 2. 4-shard pipeline equivalence against SINGLE ----
    if (!prompt_tokens.empty() && single_ids.size() >= 4u) {
        const std::filesystem::path shard_dir = temp_root / "shards";
        const std::string shard_dir_str = shard_dir.string();

        gpumesh::LlamaCppBackend first;
        gpumesh::LlamaCppBackend middle_a;
        gpumesh::LlamaCppBackend middle_b;
        gpumesh::LlamaCppBackend last;

        struct StageCfg {
            gpumesh::LlamaCppBackend* backend;
            gpumesh::StageRole role;
            uint32_t start_layer;
            uint32_t end_layer;
        };
        StageCfg stages[4] = {
            {&first, gpumesh::StageRole::FIRST, 0u, 3u},
            {&middle_a, gpumesh::StageRole::MIDDLE, 4u, 7u},
            {&middle_b, gpumesh::StageRole::MIDDLE, 8u, 11u},
            {&last, gpumesh::StageRole::LAST, 12u, 15u},
        };

        bool loaded = true;
        for (auto& stage : stages) {
            stage.backend->set_source_gguf_path(model_str);
            stage.backend->set_shard_output_dir(shard_dir_str);
            stage.backend->set_threads(8);
            stage.backend->set_max_batch_sequences(4u);
            stage.backend->set_max_batch_tokens(128u);
            CHECK(stage.backend->initialize(stage.role));
            gpumesh::ShardAssignment assign{};
            assign.model_id = "llama-3.2-1b-instruct";
            assign.model_version = "1";
            assign.start_layer = stage.start_layer;
            assign.end_layer = stage.end_layer;
            assign.role = stage.role;
            if (!stage.backend->load_model_shard(assign)) {
                std::cerr << "[FAIL] shard load failed: " << stage.backend->last_error()
                          << '\n';
                ++g_failures;
                loaded = false;
            }
        }

        if (loaded) {
            gpumesh::SessionConfig cfg = make_greedy_config(512u, 4u);
            for (auto& stage : stages) {
                CHECK(stage.backend->allocate_kv_cache("sess-pipe", cfg));
            }

            std::string err;
            gpumesh::ExecutionResult last_res{};
            const bool pipe_prefill = pipeline_step(
                first, middle_a, middle_b, last, "sess-pipe", 0u,
                make_token_tensor(prompt_tokens), true, last_res, err);
            if (!pipe_prefill || !last_res.sampled_token_id.has_value()) {
                std::cerr << "[FAIL] pipeline prefill: " << err
                          << " (last_error=" << last.last_error() << ")\n";
                ++g_failures;
            } else {
                std::vector<int32_t> pipe_ids;
                pipe_ids.push_back(*last_res.sampled_token_id);
                uint32_t pos = static_cast<uint32_t>(prompt_tokens.size());
                while (last_res.status == gpumesh::ExecutionStatus::OK &&
                       pipe_ids.size() < 4u) {
                    const bool ok = pipeline_step(
                        first, middle_a, middle_b, last, "sess-pipe", pos,
                        make_token_tensor({pipe_ids.back()}), false, last_res, err);
                    if (!ok || !last_res.sampled_token_id.has_value()) {
                        std::cerr << "[FAIL] pipeline decode at pos " << pos << ": " << err
                                  << " (last_error=" << last.last_error() << ")\n";
                        ++g_failures;
                        break;
                    }
                    pipe_ids.push_back(*last_res.sampled_token_id);
                    ++pos;
                }
                std::cout << "[INFO] pipeline greedy tokens:";
                for (int32_t id : pipe_ids) {
                    std::cout << ' ' << id;
                }
                std::cout << '\n';
                CHECK(pipe_ids.size() == 4u);
                const size_t compare = std::min(pipe_ids.size(), single_ids.size());
                CHECK(compare == 4u);
                for (size_t i = 0; i < compare; ++i) {
                    CHECK(pipe_ids[i] == single_ids[i]);
                }
            }

            // ---- 2b. Multi-sequence batched run_batch across all 4 shards ----
            // Exercises llama_batch_ext_get_embeddings on FIRST/MIDDLE and
            // llama_batch_ext_get_logits on LAST with 2 concurrent sessions.
            std::vector<int32_t> prompt_b_pipe;
            CHECK(first.tokenize("Two plus two equals", prompt_b_pipe, true));
            CHECK(!prompt_b_pipe.empty());
            gpumesh::SessionConfig cfg_batched = make_greedy_config(256u, 4u);
            bool alloc_ok = true;
            for (auto& stage : stages) {
                alloc_ok = stage.backend->allocate_kv_cache("sess-b0", cfg_batched) && alloc_ok;
                alloc_ok = stage.backend->allocate_kv_cache("sess-b1", cfg_batched) && alloc_ok;
            }
            CHECK(alloc_ok);
            if (alloc_ok && !prompt_b_pipe.empty()) {
                auto run_stage_batch = [&](gpumesh::BatchExecutionRequest req,
                                           gpumesh::BatchExecutionResult& last_out) {
                    for (int i = 0; i < 4; ++i) {
                        gpumesh::BatchExecutionResult res = stages[i].backend->run_batch(req);
                        CHECK(res.status == gpumesh::ExecutionStatus::OK);
                        CHECK(res.entries.size() == 2u);
                        if (i < 3) {
                            for (size_t j = 0; j < req.entries.size() && j < res.entries.size(); ++j) {
                                CHECK(res.entries[j].result.status == gpumesh::ExecutionStatus::OK);
                                CHECK(res.entries[j].result.output_activation.has_value());
                                if (res.entries[j].result.output_activation.has_value()) {
                                    req.entries[j].payload = *res.entries[j].result.output_activation;
                                }
                            }
                        } else {
                            last_out = std::move(res);
                        }
                    }
                };

                std::vector<int32_t> b0_ids;
                std::vector<int32_t> b1_ids;
                gpumesh::BatchExecutionRequest pre_b{};
                pre_b.batch_id = 1u;
                pre_b.entries = {
                    {"sess-b0", 0u, 0u, gpumesh::BatchPhase::PREFILL, true, false,
                     make_token_tensor(prompt_tokens)},
                    {"sess-b1", 1u, 0u, gpumesh::BatchPhase::PREFILL, true, false,
                     make_token_tensor(prompt_b_pipe)},
                };
                gpumesh::BatchExecutionResult pre_out{};
                run_stage_batch(pre_b, pre_out);
                if (pre_out.entries.size() == 2u &&
                    pre_out.entries[0].result.sampled_token_id.has_value() &&
                    pre_out.entries[1].result.sampled_token_id.has_value()) {
                    b0_ids.push_back(*pre_out.entries[0].result.sampled_token_id);
                    b1_ids.push_back(*pre_out.entries[1].result.sampled_token_id);
                }
                uint32_t pos0 = static_cast<uint32_t>(prompt_tokens.size());
                uint32_t pos1 = static_cast<uint32_t>(prompt_b_pipe.size());
                for (int step = 0; step < 3 && !b0_ids.empty() && !b1_ids.empty(); ++step) {
                    gpumesh::BatchExecutionRequest dec_b{};
                    dec_b.batch_id = static_cast<uint64_t>(2 + step);
                    dec_b.entries = {
                        {"sess-b0", 0u, pos0, gpumesh::BatchPhase::DECODE, true, false,
                         make_token_tensor({b0_ids.back()})},
                        {"sess-b1", 1u, pos1, gpumesh::BatchPhase::DECODE, true, false,
                         make_token_tensor({b1_ids.back()})},
                    };
                    gpumesh::BatchExecutionResult dec_out{};
                    run_stage_batch(dec_b, dec_out);
                    if (dec_out.entries.size() == 2u &&
                        dec_out.entries[0].result.sampled_token_id.has_value() &&
                        dec_out.entries[1].result.sampled_token_id.has_value()) {
                        b0_ids.push_back(*dec_out.entries[0].result.sampled_token_id);
                        b1_ids.push_back(*dec_out.entries[1].result.sampled_token_id);
                    } else {
                        break;
                    }
                    ++pos0;
                    ++pos1;
                }
                CHECK(b0_ids.size() == 4u);
                CHECK(b1_ids.size() == 4u);
                std::cout << "[INFO] 4-shard batched tokens b0:";
                for (int32_t id : b0_ids) {
                    std::cout << ' ' << id;
                }
                std::cout << " b1:";
                for (int32_t id : b1_ids) {
                    std::cout << ' ' << id;
                }
                std::cout << '\n';
            }
            for (auto& stage : stages) {
                stage.backend->evict_session("sess-b0");
                stage.backend->evict_session("sess-b1");
                stage.backend->evict_session("sess-pipe");
            }
        }
    }

    // ---- 3. Multi-sequence batched run_batch + chunked prefill parity ----
    if (!prompt_tokens.empty() && single_ids.size() >= 4u) {
        gpumesh::LlamaCppBackend batched;
        batched.set_source_gguf_path(model_str);
        batched.set_threads(8);
        batched.set_max_batch_sequences(4u);
        batched.set_max_batch_tokens(128u);
        CHECK(batched.initialize(gpumesh::StageRole::SINGLE));

        gpumesh::ShardAssignment assign{};
        assign.model_id = "llama-3.2-1b-instruct";
        assign.model_version = "1";
        assign.start_layer = 0u;
        assign.end_layer = 15u;
        assign.role = gpumesh::StageRole::SINGLE;
        CHECK(batched.load_model_shard(assign));

        std::vector<int32_t> prompt_b;
        CHECK(batched.tokenize("Two plus two equals", prompt_b, true));
        CHECK(!prompt_b.empty());

        gpumesh::LlamaCppBackend solo_b;
        solo_b.set_source_gguf_path(model_str);
        solo_b.set_threads(8);
        CHECK(solo_b.initialize(gpumesh::StageRole::SINGLE));
        CHECK(solo_b.load_model_shard(assign));
        std::vector<int32_t> solo_b_ids;
        std::string solo_err;
        CHECK(run_greedy_single(solo_b, prompt_b, 4u, solo_b_ids, solo_err));
        CHECK(solo_b_ids.size() == 4u);

        const gpumesh::SessionConfig cfg_batch = make_greedy_config(256u, 4u);
        CHECK(batched.allocate_kv_cache("batch-a", cfg_batch));
        CHECK(batched.allocate_kv_cache("batch-b", cfg_batch));

        // Chunk prompt_tokens of batch-a across 2 chunks (INV-3) while prefilling batch-b
        const size_t split_a = std::max<size_t>(1u, prompt_tokens.size() / 2u);
        const std::vector<int32_t> chunk_a0(prompt_tokens.begin(),
                                            prompt_tokens.begin() + static_cast<ptrdiff_t>(split_a));
        const std::vector<int32_t> chunk_a1(prompt_tokens.begin() + static_cast<ptrdiff_t>(split_a),
                                            prompt_tokens.end());

        gpumesh::BatchExecutionRequest r0{};
        r0.batch_id = 1u;
        r0.entries.push_back({"batch-a", 0u, 0u, gpumesh::BatchPhase::PREFILL,
                              chunk_a1.empty(), false, make_token_tensor(chunk_a0)});
        r0.entries.push_back({"batch-b", 1u, 0u, gpumesh::BatchPhase::PREFILL,
                              true, false, make_token_tensor(prompt_b)});
        const gpumesh::BatchExecutionResult b0 = batched.run_batch(r0);
        CHECK(b0.status == gpumesh::ExecutionStatus::OK);
        CHECK(b0.entries.size() == 2u);
        if (b0.entries.size() == 2u) {
            CHECK(b0.entries[0].result.status == gpumesh::ExecutionStatus::OK);
            CHECK(!b0.entries[0].result.sampled_token_id.has_value());
            CHECK(b0.entries[1].result.sampled_token_id.has_value());
        }

        std::vector<int32_t> batch_a_ids;
        std::vector<int32_t> batch_b_ids;
        if (b0.entries.size() == 2u && b0.entries[1].result.sampled_token_id.has_value()) {
            batch_b_ids.push_back(*b0.entries[1].result.sampled_token_id);
        }

        // Mixed batch: final prefill chunk of batch-a + decode step of batch-b
        gpumesh::BatchExecutionRequest r1{};
        r1.batch_id = 2u;
        r1.entries.push_back({"batch-a", 0u, static_cast<uint32_t>(split_a),
                              gpumesh::BatchPhase::PREFILL, true, false,
                              make_token_tensor(chunk_a1)});
        r1.entries.push_back({"batch-b", 1u, static_cast<uint32_t>(prompt_b.size()),
                              gpumesh::BatchPhase::DECODE, true, false,
                              make_token_tensor({batch_b_ids.back()})});
        const gpumesh::BatchExecutionResult b1 = batched.run_batch(r1);
        CHECK(b1.status == gpumesh::ExecutionStatus::OK);
        if (b1.entries.size() == 2u) {
            CHECK(b1.entries[0].result.sampled_token_id.has_value());
            CHECK(b1.entries[1].result.sampled_token_id.has_value());
            if (b1.entries[0].result.sampled_token_id.has_value()) {
                batch_a_ids.push_back(*b1.entries[0].result.sampled_token_id);
            }
            if (b1.entries[1].result.sampled_token_id.has_value()) {
                batch_b_ids.push_back(*b1.entries[1].result.sampled_token_id);
            }
        }

        uint32_t pos_a = static_cast<uint32_t>(prompt_tokens.size());
        uint32_t pos_b = static_cast<uint32_t>(prompt_b.size()) + 1u;
        for (int step = 0; step < 3 && !batch_a_ids.empty() && !batch_b_ids.empty(); ++step) {
            gpumesh::BatchExecutionRequest rd{};
            rd.batch_id = static_cast<uint64_t>(3 + step);
            rd.entries.push_back({"batch-a", 0u, pos_a, gpumesh::BatchPhase::DECODE,
                                  true, false, make_token_tensor({batch_a_ids.back()})});
            if (batch_b_ids.size() < 4u) {
                rd.entries.push_back({"batch-b", 1u, pos_b, gpumesh::BatchPhase::DECODE,
                                      true, false, make_token_tensor({batch_b_ids.back()})});
            }
            const gpumesh::BatchExecutionResult bd = batched.run_batch(rd);
            CHECK(bd.status == gpumesh::ExecutionStatus::OK);
            if (!bd.entries.empty() && bd.entries[0].result.sampled_token_id.has_value()) {
                batch_a_ids.push_back(*bd.entries[0].result.sampled_token_id);
                ++pos_a;
            }
            if (bd.entries.size() > 1u && bd.entries[1].result.sampled_token_id.has_value()) {
                batch_b_ids.push_back(*bd.entries[1].result.sampled_token_id);
                ++pos_b;
            }
        }

        CHECK(batch_a_ids.size() == 4u);
        CHECK(batch_b_ids.size() == 4u);
        std::cout << "[INFO] batched chunked-a tokens:";
        for (int32_t id : batch_a_ids) {
            std::cout << ' ' << id;
        }
        std::cout << "\n[INFO] batched b tokens:";
        for (int32_t id : batch_b_ids) {
            std::cout << ' ' << id;
        }
        std::cout << '\n';

        // Compare chunked batched-a against a chunked solo-a baseline (llama.cpp Q4_K_M
        // matmul kernels can nudge near-tie logits by ~0.05-0.2 across different n_tokens
        // batch shapes, e.g., token 6864 " capital" vs 469 " E" after "Paris. The").
        gpumesh::LlamaCppBackend solo_a_chunked;
        solo_a_chunked.set_source_gguf_path(model_str);
        solo_a_chunked.set_threads(8);
        solo_a_chunked.set_max_batch_sequences(4u);
        solo_a_chunked.set_max_batch_tokens(128u);
        CHECK(solo_a_chunked.initialize(gpumesh::StageRole::SINGLE));
        CHECK(solo_a_chunked.load_model_shard(assign));
        CHECK(solo_a_chunked.allocate_kv_cache("solo-a", cfg_batch));
        (void)solo_a_chunked.run_batch(
            {1u, 1u, {{"solo-a", 0u, 0u, gpumesh::BatchPhase::PREFILL, false, false,
                       make_token_tensor(chunk_a0)}}});
        const auto sa1 = solo_a_chunked.run_batch(
            {2u, 1u, {{"solo-a", 0u, static_cast<uint32_t>(split_a),
                       gpumesh::BatchPhase::PREFILL, true, false,
                       make_token_tensor(chunk_a1)}}});
        std::vector<int32_t> solo_a_chunked_ids;
        if (!sa1.entries.empty() && sa1.entries[0].result.sampled_token_id.has_value()) {
            solo_a_chunked_ids.push_back(*sa1.entries[0].result.sampled_token_id);
        }
        uint32_t sa_pos = static_cast<uint32_t>(prompt_tokens.size());
        for (int step = 0; step < 3 && !solo_a_chunked_ids.empty(); ++step) {
            const auto sd = solo_a_chunked.run_batch(
                {static_cast<uint64_t>(3 + step), 1u,
                 {{"solo-a", 0u, sa_pos, gpumesh::BatchPhase::DECODE, true, false,
                   make_token_tensor({solo_a_chunked_ids.back()})}}});
            if (!sd.entries.empty() && sd.entries[0].result.sampled_token_id.has_value()) {
                solo_a_chunked_ids.push_back(*sd.entries[0].result.sampled_token_id);
                ++sa_pos;
            }
        }
        CHECK(solo_a_chunked_ids.size() == 4u);
        for (size_t i = 0; i < std::min(batch_a_ids.size(), solo_a_chunked_ids.size()); ++i) {
            CHECK(batch_a_ids[i] == solo_a_chunked_ids[i]);
        }
        for (size_t i = 0; i < std::min(batch_b_ids.size(), solo_b_ids.size()); ++i) {
            CHECK(batch_b_ids[i] == solo_b_ids[i]);
        }
        // New turn on the same SINGLE session with truncate at pos 0: per-turn
        // generated_tokens and sampler state must reset (INV-1).
        gpumesh::BatchExecutionRequest rt{};
        rt.batch_id = 100u;
        rt.entries.push_back({"batch-a", 0u, 0u, gpumesh::BatchPhase::PREFILL,
                              true, true, make_token_tensor(prompt_tokens)});
        const gpumesh::BatchExecutionResult tr = batched.run_batch(rt);
        CHECK(tr.status == gpumesh::ExecutionStatus::OK);
        CHECK(tr.entries.size() == 1u);
        if (tr.entries.size() == 1u) {
            CHECK(tr.entries[0].result.status == gpumesh::ExecutionStatus::OK);
            CHECK(tr.entries[0].result.sampled_token_id.has_value());
            CHECK(tr.entries[0].next_sequence_pos ==
                  static_cast<uint32_t>(prompt_tokens.size()));
            if (tr.entries[0].result.sampled_token_id.has_value() && !batch_a_ids.empty()) {
                CHECK(*tr.entries[0].result.sampled_token_id == batch_a_ids.front());
            }
        }

        solo_a_chunked.evict_session("solo-a");
        batched.evict_session("batch-a");
        batched.evict_session("batch-b");
    }

    std::filesystem::remove_all(temp_root, ec);
    if (g_failures != 0) {
        std::cerr << g_failures << " live llama.cpp check(s) failed.\n";
        return 1;
    }
    std::cout << "All live llama.cpp integration checks passed.\n";
    return 0;
}
