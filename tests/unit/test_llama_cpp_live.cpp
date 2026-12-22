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
        }
    }

    std::filesystem::remove_all(temp_root, ec);
    if (g_failures != 0) {
        std::cerr << g_failures << " live llama.cpp check(s) failed.\n";
        return 1;
    }
    std::cout << "All live llama.cpp integration checks passed.\n";
    return 0;
}
