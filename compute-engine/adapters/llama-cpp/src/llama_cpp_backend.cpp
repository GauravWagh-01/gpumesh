#include "gpumesh/llama_cpp_backend.hpp"

#include <cstdint>
#include <string>

#ifdef GPUMESH_ENABLE_LLAMA_CPP
// Expected upstream llama.cpp header when GPUMESH_ENABLE_LLAMA_CPP=ON.
// See docs/architecture/M4_LLAMA_CPP_DESIGN.md for the pinned fork patches.
#include "llama.h"
#endif

namespace gpumesh {
namespace {

constexpr int32_t kLlamaCppDisabledErrorCode = -1;
constexpr const char* kLlamaCppDisabledMessage =
    "llama.cpp integration is disabled at build time (GPUMESH_ENABLE_LLAMA_CPP is not defined); "
    "see docs/architecture/M4_LLAMA_CPP_DESIGN.md for patch and build instructions";

ExecutionResult make_error_result(int32_t code, const std::string& message) {
    ExecutionResult result;
    result.status = ExecutionStatus::ERROR;
    result.error_code = code;
    result.error_message = message;
    return result;
}

}  // namespace

bool LlamaCppBackend::initialize(StageRole role) {
    role_ = role;
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    last_error_ = kLlamaCppDisabledMessage;
    return false;
#else
    // Integration hook (ADR-018):
    //   1. Call llama_backend_init() once per worker process.
    //   2. Record StageRole so load_model_shard() and run_prefill()/run_decode_step()
    //      select the correct input/output contract (FIRST/MIDDLE/LAST/SINGLE).
    last_error_ = "llama.cpp runtime initialization hook not yet wired; see "
                  "docs/architecture/M4_LLAMA_CPP_DESIGN.md";
    return false;
#endif
}

bool LlamaCppBackend::load_model_shard(const ShardAssignment& shard) {
    assignment_ = shard;
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    last_error_ = kLlamaCppDisabledMessage;
    return false;
#else
    // Integration hook (ADR-018 / ADR-023 Option A):
    //   1. Materialize synthetic shard GGUF via SyntheticGgufShardLoader::load_shard().
    //   2. Call llama_model_load_from_file(synthetic_gguf_path.c_str(), model_params).
    //   3. Apply the two mandatory Milestone 4 fork patches when creating contexts:
    //        (a) Call llama_set_causal_attn(ctx, true) on intermediate shards
    //            (FIRST and MIDDLE) so attention masking matches the full model.
    //        (b) Configure inp_out_ids selection to fire at shard-final `end_layer`
    //            (patched upstream check: `il == n_layer - 1` -> `il == shard_end_layer`).
    last_error_ = "llama.cpp shard loading hook not yet wired; see "
                  "docs/architecture/M4_LLAMA_CPP_DESIGN.md";
    return false;
#endif
}

bool LlamaCppBackend::allocate_kv_cache(const std::string& session_id,
                                        const SessionConfig& config) {
    static_cast<void>(session_id);
    static_cast<void>(config);
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    last_error_ = kLlamaCppDisabledMessage;
    return false;
#else
    // Integration hook:
    //   1. Allocate a llama_context / KV sequence slot sized to config.context_length
    //      for this shard's local layer range [assignment_.start_layer..assignment_.end_layer].
    //   2. For FIRST and MIDDLE stages, explicitly call llama_set_causal_attn(ctx, true).
    //   3. Verify RoPE base/scaling matches the canonical model metadata so sequence_pos
    //      produces identical rotary embeddings on every worker stage.
    last_error_ = "llama.cpp KV-cache allocation hook not yet wired; see "
                  "docs/architecture/M4_LLAMA_CPP_DESIGN.md";
    return false;
#endif
}

ExecutionResult LlamaCppBackend::run_prefill(const ExecutionRequest& request) {
    static_cast<void>(request);
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    last_error_ = kLlamaCppDisabledMessage;
    return make_error_result(kLlamaCppDisabledErrorCode, last_error_);
#else
    // Integration hook (prefill, prompt length P starting at request.sequence_pos):
    //   - Token ID parity: FIRST/SINGLE read signed int32_t token IDs matching llama_token
    //     (static_assert(sizeof(llama_token) == sizeof(int32_t))).
    //   - FIRST/MIDDLE: Run layers [start_layer..end_layer] with llama_set_causal_attn(ctx, true)
    //     and inp_out_ids patched to trigger at shard-final `end_layer`; emit [P, hidden_dim]
    //     activation tensor for the downstream stage.
    //   - LAST/SINGLE: Populate KV cache for all prompt positions [0..P-1], but enable logits
    //     computation ONLY for the final prompt token (index P - 1) so output_norm.weight,
    //     LM head (output.weight or tied token_embd.weight), and sampling execute once.
    //     Check StopConfig (eos_token_ids, max_tokens) synchronously and return INT32 token ID.
    last_error_ = "llama.cpp run_prefill hook not yet wired; see "
                  "docs/architecture/M4_LLAMA_CPP_DESIGN.md";
    return make_error_result(kLlamaCppDisabledErrorCode, last_error_);
#endif
}

ExecutionResult LlamaCppBackend::run_decode_step(const ExecutionRequest& request) {
    static_cast<void>(request);
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    last_error_ = kLlamaCppDisabledMessage;
    return make_error_result(kLlamaCppDisabledErrorCode, last_error_);
#else
    // Integration hook (single-token decode at request.sequence_pos == n_past):
    //   - FIRST/SINGLE: Accept 1 signed int32_t token ID (llama_token parity) at sequence_pos.
    //   - MIDDLE/LAST: Accept [1, hidden_dim] activation tensor at sequence_pos.
    //   - FIRST/MIDDLE: Keep llama_set_causal_attn(ctx, true) active; output [1, hidden_dim]
    //     from shard-final `end_layer`.
    //   - LAST/SINGLE: Run final norm, LM head, sampling, and synchronous StopConfig check;
    //     return ExecutionStatus::OK, STOP_EOS, or STOP_MAX_TOKENS with sampled_token_id.
    last_error_ = "llama.cpp run_decode_step hook not yet wired; see "
                  "docs/architecture/M4_LLAMA_CPP_DESIGN.md";
    return make_error_result(kLlamaCppDisabledErrorCode, last_error_);
#endif
}

void LlamaCppBackend::evict_session(const std::string& session_id) {
    static_cast<void>(session_id);
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    last_error_ = kLlamaCppDisabledMessage;
#else
    // Integration hook:
    //   Clear KV-cache entries for `session_id` (e.g., llama_kv_cache_seq_rm / llama_memory_seq_rm)
    //   and release any per-session sampler or scratch buffer state.
#endif
}

}  // namespace gpumesh
