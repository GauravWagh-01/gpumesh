#include "gpumesh/llama_cpp_backend.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "gpumesh/gguf_manifest.hpp"
#include "gpumesh/shard_loader.hpp"

#ifdef GPUMESH_ENABLE_LLAMA_CPP
#include "llama.h"

static_assert(sizeof(llama_token) == sizeof(int32_t),
              "GPUmesh requires 32-bit signed llama_token parity (ADR-021)");
#endif

namespace gpumesh {
namespace {

constexpr int32_t kErrDisabled = -1;
constexpr int32_t kErrNotInitialized = 2001;
constexpr int32_t kErrModelNotLoaded = 2002;
constexpr int32_t kErrSessionNotFound = 2003;
constexpr int32_t kErrInvalidPayload = 2004;
constexpr int32_t kErrInvalidConfig = 2005;
constexpr int32_t kErrDecodeFailed = 2006;
constexpr int32_t kErrSamplingFailed = 2007;
constexpr int32_t kErrPositionMismatch = 2008;

constexpr const char* kDisabledMessage =
    "llama.cpp integration is disabled at build time (GPUMESH_ENABLE_LLAMA_CPP is not defined); "
    "see docs/architecture/M4_LLAMA_CPP_DESIGN.md for patch and build instructions";

ExecutionResult make_error_result(int32_t code, const std::string& message) {
    ExecutionResult result;
    result.status = ExecutionStatus::ERROR;
    result.error_code = code;
    result.error_message = message;
    return result;
}

#ifdef GPUMESH_ENABLE_LLAMA_CPP
llama_sampler* create_session_sampler(const SamplingConfig& s, const llama_vocab* vocab) {
    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    sparams.no_perf = true;
    llama_sampler* chain = llama_sampler_chain_init(sparams);
    if (chain == nullptr) {
        return nullptr;
    }
    if (s.temperature <= 0.0f) {
        llama_sampler_chain_add(chain, llama_sampler_init_greedy());
    } else {
        if (s.repeat_penalty > 1.0f && vocab != nullptr) {
            llama_sampler_chain_add(
                chain,
                llama_sampler_init_penalties(llama_vocab_n_tokens(vocab),
                                             64,
                                             s.repeat_penalty,
                                             0.0f,
                                             0.0f));
        }
        if (s.top_k > 0) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_k(s.top_k));
        }
        if (s.top_p < 1.0f) {
            llama_sampler_chain_add(chain, llama_sampler_init_top_p(s.top_p, 1));
        }
        llama_sampler_chain_add(chain, llama_sampler_init_temp(s.temperature));
        uint32_t effective_seed = static_cast<uint32_t>(s.seed);
        if (s.seed == 0u) {
            std::random_device rd;
            effective_seed = rd();
        }
        llama_sampler_chain_add(chain, llama_sampler_init_dist(effective_seed));
    }
    return chain;
}
#endif

}  // namespace

struct LlamaCppBackend::Impl {
#ifdef GPUMESH_ENABLE_LLAMA_CPP
    struct SessionState {
        llama_context* ctx = nullptr;
        bool owns_ctx = true;
        llama_seq_id seq_id = 0;
        llama_sampler* sampler = nullptr;
        SessionConfig config{};
        uint32_t next_sequence_pos = 0;
        uint32_t generated_tokens = 0;
        bool prefill_done = false;
    };

    llama_model* model = nullptr;
    const llama_vocab* vocab = nullptr;
    bool role_initialized = false;
    std::string loaded_artifact_path;
    std::string cached_manifest_source;
    ModelManifest cached_manifest;
    llama_context* shared_ctx = nullptr;
    uint32_t shared_max_session_ctx = 0;
    uint32_t shared_n_seq_max = 0;
    uint32_t shared_n_batch = 0;
    std::vector<bool> seq_id_in_use;
    std::unordered_map<std::string, SessionState> sessions;

    ExecutionResult sample_at_index(SessionState& state, int32_t batch_idx);

    void release_model() {
        for (auto& entry : sessions) {
            if (entry.second.sampler != nullptr) {
                llama_sampler_free(entry.second.sampler);
                entry.second.sampler = nullptr;
            }
            if (entry.second.owns_ctx && entry.second.ctx != nullptr) {
                llama_free(entry.second.ctx);
                entry.second.ctx = nullptr;
            }
        }
        sessions.clear();
        if (shared_ctx != nullptr) {
            llama_free(shared_ctx);
            shared_ctx = nullptr;
        }
        shared_max_session_ctx = 0;
        shared_n_seq_max = 0;
        shared_n_batch = 0;
        seq_id_in_use.clear();
        if (model != nullptr) {
            llama_model_free(model);
            model = nullptr;
        }
        vocab = nullptr;
    }
#endif
};

#ifdef GPUMESH_ENABLE_LLAMA_CPP
ExecutionResult LlamaCppBackend::Impl::sample_at_index(SessionState& state, int32_t batch_idx) {
    if (state.sampler == nullptr) {
        state.sampler = create_session_sampler(state.config.sampling, vocab);
        if (state.sampler == nullptr) {
            return make_error_result(kErrSamplingFailed, "llama_sampler_chain_init failed");
        }
    }

    const llama_token sampled = llama_sampler_sample(state.sampler, state.ctx, batch_idx);
    if (sampled == LLAMA_TOKEN_NULL) {
        return make_error_result(kErrSamplingFailed, "sampling returned LLAMA_TOKEN_NULL");
    }

    state.generated_tokens += 1u;

    bool is_eos = llama_vocab_is_eog(vocab, sampled);
    if (!is_eos) {
        for (int32_t id : state.config.stop.eos_token_ids) {
            if (id == static_cast<int32_t>(sampled)) {
                is_eos = true;
                break;
            }
        }
    }

    ExecutionResult result;
    result.sampled_token_id = static_cast<int32_t>(sampled);
    if (is_eos) {
        result.status = ExecutionStatus::STOP_EOS;
    } else if (state.config.stop.max_tokens > 0u &&
               state.generated_tokens >= state.config.stop.max_tokens) {
        result.status = ExecutionStatus::STOP_MAX_TOKENS;
    } else {
        result.status = ExecutionStatus::OK;
    }
    return result;
}
#endif

LlamaCppBackend::LlamaCppBackend() : impl_(std::make_unique<Impl>()) {}

LlamaCppBackend::~LlamaCppBackend() {
    if (impl_) {
#ifdef GPUMESH_ENABLE_LLAMA_CPP
        impl_->release_model();
#endif
    }
}

void LlamaCppBackend::set_source_gguf_path(std::string path) {
    source_gguf_path_ = std::move(path);
}

void LlamaCppBackend::set_shard_output_dir(std::string dir) {
    shard_output_dir_ = std::move(dir);
}

void LlamaCppBackend::set_gpu_backend(GpuBackendType backend) {
    gpu_backend_ = backend;
}

void LlamaCppBackend::set_gpu_layers(int32_t n_gpu_layers) {
    gpu_layers_ = n_gpu_layers;
}

void LlamaCppBackend::set_main_gpu(int32_t main_gpu) {
    main_gpu_ = main_gpu;
}

uint32_t LlamaCppBackend::effective_gpu_layers_for_shard(uint32_t shard_layers) const noexcept {
    if (gpu_backend_ == GpuBackendType::CPU || shard_layers == 0u) {
        return 0u;
    }
    if (gpu_layers_ < 0) {
        return shard_layers;
    }
    return std::min<uint32_t>(static_cast<uint32_t>(gpu_layers_), shard_layers);
}

GpuBackendCapabilities LlamaCppBackend::capabilities() const {
    return probe_gpu_backend_capabilities();
}

void LlamaCppBackend::set_threads(int32_t n_threads) {
    threads_ = n_threads;
}

void LlamaCppBackend::set_max_batch_sequences(uint32_t max_sequences) {
    max_batch_sequences_ = std::max<uint32_t>(1u, max_sequences);
}

void LlamaCppBackend::set_max_batch_tokens(uint32_t max_tokens) {
    max_batch_tokens_ = std::max<uint32_t>(1u, max_tokens);
}

bool LlamaCppBackend::initialize(StageRole role) {
    role_ = role;
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    static_cast<void>(role);
    last_error_ = kDisabledMessage;
    return false;
#else
    static std::once_flag backend_once;
    std::call_once(backend_once, []() { llama_backend_init(); });
    if (!impl_) {
        impl_ = std::make_unique<Impl>();
    }
    impl_->role_initialized = true;
    last_error_.clear();
    return true;
#endif
}

bool LlamaCppBackend::load_model_shard(const ShardAssignment& shard) {
    assignment_ = shard;
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    static_cast<void>(shard);
    last_error_ = kDisabledMessage;
    return false;
#else
    if (!impl_ || !impl_->role_initialized) {
        last_error_ = "initialize() must be called before load_model_shard()";
        return false;
    }
    if (source_gguf_path_.empty()) {
        last_error_ = "source GGUF path is not set; call set_source_gguf_path()";
        return false;
    }

    const bool is_single = (shard.role == StageRole::SINGLE);
    std::string model_path = source_gguf_path_;
    if (!is_single) {
        if (shard_output_dir_.empty()) {
            last_error_ = "shard output directory is not set; call set_shard_output_dir()";
            return false;
        }
        std::string err;
        if (impl_->cached_manifest_source != source_gguf_path_) {
            ModelManifest manifest;
            if (!generate_gguf_manifest(source_gguf_path_, shard.model_id, manifest, err)) {
                last_error_ = "manifest generation failed: " + err;
                return false;
            }
            impl_->cached_manifest_source = source_gguf_path_;
            impl_->cached_manifest = std::move(manifest);
        }
        SyntheticGgufShardLoader loader;
        std::string artifact_path;
        if (!loader.load_shard(shard, impl_->cached_manifest, source_gguf_path_,
                               shard_output_dir_, artifact_path, err)) {
            last_error_ = "shard materialization failed: " + err;
            return false;
        }
        impl_->loaded_artifact_path = artifact_path;
        model_path = artifact_path;
    } else {
        impl_->loaded_artifact_path.clear();
    }

    impl_->release_model();

    llama_model_params mparams = llama_model_default_params();
    const uint32_t shard_layers =
        (shard.end_layer >= shard.start_layer) ? (shard.end_layer - shard.start_layer + 1u) : 0u;
    mparams.n_gpu_layers = static_cast<int32_t>(effective_gpu_layers_for_shard(shard_layers));
    mparams.main_gpu = main_gpu_;
    if (gpu_backend_ != GpuBackendType::CPU && main_gpu_ >= 0) {
        mparams.split_mode = LLAMA_SPLIT_MODE_NONE;
    }
    llama_model* model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (model == nullptr) {
        last_error_ = "llama_model_load_from_file failed for: " + model_path;
        return false;
    }
    impl_->model = model;
    impl_->vocab = llama_model_get_vocab(model);
    last_error_.clear();
    return true;
#endif
}

bool LlamaCppBackend::allocate_kv_cache(const std::string& session_id,
                                        const SessionConfig& config) {
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    static_cast<void>(session_id);
    static_cast<void>(config);
    last_error_ = kDisabledMessage;
    return false;
#else
    if (!impl_ || impl_->model == nullptr) {
        last_error_ = "no model shard is loaded; call load_model_shard() first";
        return false;
    }
    if (session_id.empty()) {
        last_error_ = "session_id must not be empty";
        return false;
    }
    if (config.context_length == 0) {
        last_error_ = "SessionConfig.context_length must be greater than zero";
        return false;
    }

    evict_session(session_id);

    int32_t hw_threads = static_cast<int32_t>(std::thread::hardware_concurrency());
    if (hw_threads <= 0) {
        hw_threads = 4;
    }
    const int32_t threads = threads_ > 0 ? threads_ : hw_threads;
    const bool intermediate =
        (role_ == StageRole::FIRST || role_ == StageRole::MIDDLE);

    if (max_batch_sequences_ > 1u) {
        if (impl_->shared_ctx != nullptr &&
            impl_->sessions.empty() &&
            (impl_->shared_n_seq_max != max_batch_sequences_ ||
             impl_->shared_n_batch != max_batch_tokens_ ||
             config.context_length > impl_->shared_max_session_ctx)) {
            llama_free(impl_->shared_ctx);
            impl_->shared_ctx = nullptr;
            impl_->shared_max_session_ctx = 0;
            impl_->shared_n_seq_max = 0;
            impl_->shared_n_batch = 0;
            impl_->seq_id_in_use.clear();
        }

        if (impl_->shared_ctx != nullptr &&
            config.context_length > impl_->shared_max_session_ctx) {
            last_error_ = "session context_length exceeds active shared batch context capacity";
            return false;
        }

        if (impl_->shared_ctx == nullptr) {
            const uint64_t total_ctx =
                static_cast<uint64_t>(max_batch_sequences_) *
                static_cast<uint64_t>(config.context_length);
            if (total_ctx > std::numeric_limits<uint32_t>::max()) {
                last_error_ = "shared batch context size overflows uint32_t";
                return false;
            }
            llama_context_params cparams = llama_context_default_params();
            cparams.n_seq_max = max_batch_sequences_;
            cparams.n_ctx = static_cast<uint32_t>(total_ctx);
            cparams.n_batch = max_batch_tokens_;
            cparams.n_ubatch = max_batch_tokens_;
            cparams.n_threads = threads;
            cparams.n_threads_batch = std::max(threads, hw_threads);
            cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
            cparams.no_perf = true;
            cparams.embeddings = intermediate;

            llama_context* ctx = llama_init_from_model(impl_->model, cparams);
            if (ctx == nullptr) {
                last_error_ = "llama_init_from_model failed for shared batch context";
                return false;
            }
            llama_set_causal_attn(ctx, true);
            if (intermediate) {
                llama_set_embeddings(ctx, true);
            }
            impl_->shared_ctx = ctx;
            impl_->shared_max_session_ctx = config.context_length;
            impl_->shared_n_seq_max = max_batch_sequences_;
            impl_->shared_n_batch = max_batch_tokens_;
            impl_->seq_id_in_use.assign(max_batch_sequences_, false);
        }

        llama_seq_id assigned_seq_id = -1;
        for (size_t i = 0; i < impl_->seq_id_in_use.size(); ++i) {
            if (!impl_->seq_id_in_use[i]) {
                assigned_seq_id = static_cast<llama_seq_id>(i);
                break;
            }
        }
        if (assigned_seq_id < 0) {
            last_error_ = "max_batch_sequences capacity reached";
            return false;
        }

        llama_sampler* sampler = create_session_sampler(config.sampling, impl_->vocab);
        if (sampler == nullptr) {
            last_error_ = "llama_sampler_chain_init failed";
            return false;
        }

        llama_memory_seq_rm(llama_get_memory(impl_->shared_ctx), assigned_seq_id, -1, -1);
        impl_->seq_id_in_use[static_cast<size_t>(assigned_seq_id)] = true;

        Impl::SessionState state{};
        state.ctx = impl_->shared_ctx;
        state.owns_ctx = false;
        state.seq_id = assigned_seq_id;
        state.sampler = sampler;
        state.config = config;
        state.next_sequence_pos = 0u;
        state.generated_tokens = 0u;
        state.prefill_done = false;
        impl_->sessions.emplace(session_id, state);
        last_error_.clear();
        return true;
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = config.context_length;
    cparams.n_batch = config.context_length;
    cparams.n_ubatch = std::min<uint32_t>(config.context_length, 512u);
    cparams.n_seq_max = 1;
    cparams.n_threads = threads;
    cparams.n_threads_batch = std::max(threads, hw_threads);
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    cparams.no_perf = true;
    cparams.embeddings = intermediate;

    llama_context* ctx = llama_init_from_model(impl_->model, cparams);
    if (ctx == nullptr) {
        last_error_ = "llama_init_from_model failed";
        return false;
    }

    // ADR-018 fork patch 1 (adapter side): causal attention is mandatory on
    // every pipeline stage, and especially on intermediate (FIRST/MIDDLE) shards.
    llama_set_causal_attn(ctx, true);
    if (intermediate) {
        llama_set_embeddings(ctx, true);
    }

    llama_sampler* sampler = nullptr;
    if (!intermediate) {
        sampler = create_session_sampler(config.sampling, impl_->vocab);
        if (sampler == nullptr) {
            llama_free(ctx);
            last_error_ = "llama_sampler_chain_init failed";
            return false;
        }
    }

    Impl::SessionState state{};
    state.ctx = ctx;
    state.owns_ctx = true;
    state.seq_id = 0;
    state.sampler = sampler;
    state.config = config;
    state.next_sequence_pos = 0u;
    state.generated_tokens = 0u;
    state.prefill_done = false;
    impl_->sessions.emplace(session_id, state);
    last_error_.clear();
    return true;
#endif
}

ExecutionResult LlamaCppBackend::run_prefill(const ExecutionRequest& request) {
    return [&]() -> ExecutionResult {
#ifndef GPUMESH_ENABLE_LLAMA_CPP
        static_cast<void>(request);
        last_error_ = kDisabledMessage;
        return make_error_result(kErrDisabled, last_error_);
#else
        if (!impl_ || impl_->model == nullptr) {
            last_error_ = "no model shard is loaded";
            return make_error_result(kErrModelNotLoaded, last_error_);
        }
        auto it = impl_->sessions.find(request.session_id);
        if (it == impl_->sessions.end()) {
            last_error_ = "session is not allocated: " + request.session_id;
            return make_error_result(kErrSessionNotFound, last_error_);
        }
        Impl::SessionState& state = it->second;
        if (state.prefill_done) {
            last_error_ = "prefill already ran for session: " + request.session_id;
            return make_error_result(kErrInvalidConfig, last_error_);
        }

        const bool token_input = (role_ == StageRole::FIRST || role_ == StageRole::SINGLE);
        const bool sampling_role = (role_ == StageRole::LAST || role_ == StageRole::SINGLE);
        const int32_t n_embd = llama_model_n_embd(impl_->model);

        uint32_t rows = 0;
        std::vector<llama_token> tokens;
        std::vector<float> hidden_in;

        if (token_input) {
            if (request.payload.data_type != DataType::INT32 || !request.payload.is_valid()) {
                last_error_ = "prefill requires a valid INT32 token payload";
                return make_error_result(kErrInvalidPayload, last_error_);
            }
            tokens.assign(static_cast<size_t>(request.payload.element_count()), 0);
            if (!tokens.empty()) {
                std::memcpy(tokens.data(), request.payload.data.data(),
                            tokens.size() * sizeof(llama_token));
            }
            rows = static_cast<uint32_t>(tokens.size());
        } else {
            if (request.payload.data_type != DataType::FP32 || !request.payload.is_valid()) {
                last_error_ = "prefill requires a valid FP32 hidden-state payload";
                return make_error_result(kErrInvalidPayload, last_error_);
            }
            rows = request.payload.dims[1];
            const uint32_t hidden = request.payload.dims[2];
            if (rows == 0u || hidden != static_cast<uint32_t>(n_embd)) {
                last_error_ = "hidden-state payload must have shape {1, seq_len, n_embd, 1}";
                return make_error_result(kErrInvalidPayload, last_error_);
            }
            hidden_in.resize(static_cast<size_t>(rows) * static_cast<size_t>(hidden));
            std::memcpy(hidden_in.data(), request.payload.data.data(),
                        hidden_in.size() * sizeof(float));
        }
        if (rows == 0u) {
            last_error_ = "prefill requires at least one input token";
            return make_error_result(kErrInvalidPayload, last_error_);
        }
        if (request.sequence_pos + rows > state.config.context_length) {
            last_error_ = "prefill exceeds session context_length";
            return make_error_result(kErrInvalidConfig, last_error_);
        }

        llama_batch_ext* batch = llama_batch_ext_init(state.ctx);
        if (batch == nullptr) {
            last_error_ = "llama_batch_ext_init failed during prefill";
            return make_error_result(kErrDecodeFailed, last_error_);
        }
        std::vector<int32_t> batch_indices;
        batch_indices.reserve(rows);
        for (uint32_t i = 0; i < rows; ++i) {
            int32_t idx = -1;
            if (token_input) {
                idx = llama_batch_ext_add_token(batch, state.seq_id, tokens[i]);
            } else {
                llama_embd embd{};
                embd.data = hidden_in.data() +
                            static_cast<size_t>(i) * static_cast<size_t>(n_embd);
                embd.n_rows = 1;
                embd.n_embd = static_cast<size_t>(n_embd);
                idx = llama_batch_ext_add_embd(batch, state.seq_id, embd);
            }
            llama_pos pos = static_cast<llama_pos>(request.sequence_pos + i);
            // Intermediate shards emit every row; LAST/SINGLE compute the LM head
            // (or final norm) only for the final prompt token (ADR-018 Section 4).
            const bool want_output = sampling_role ? (i == rows - 1u) : true;
            if (idx < 0 ||
                !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch, idx, want_output)) {
                llama_batch_ext_free(batch);
                last_error_ = "failed to build the prefill batch";
                return make_error_result(kErrInvalidPayload, last_error_);
            }
            batch_indices.push_back(idx);
        }

        const int32_t rc = llama_process(state.ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_batch_ext_free(batch);
        if (rc != 0) {
            last_error_ = "llama_decode failed during prefill (rc=" + std::to_string(rc) + ")";
            return make_error_result(kErrDecodeFailed, last_error_);
        }
        state.prefill_done = true;
        state.next_sequence_pos = request.sequence_pos + rows;

        if (sampling_role) {
            ExecutionResult sampled = impl_->sample_at_index(state, batch_indices.back());
            if (sampled.status != ExecutionStatus::ERROR) {
                last_error_.clear();
            }
            return sampled;
        }

        ExecutionResult result;
        result.status = ExecutionStatus::OK;
        Tensor out{};
        out.data_type = DataType::FP32;
        out.dims = {1u, rows, static_cast<uint32_t>(n_embd), 1u};
        out.data.resize(static_cast<size_t>(rows) * static_cast<size_t>(n_embd) * sizeof(float));
        for (uint32_t i = 0; i < rows; ++i) {
            const float* emb = llama_get_embeddings_ith(state.ctx, batch_indices[i]);
            if (emb == nullptr) {
                last_error_ = "llama_get_embeddings_ith returned null during prefill";
                return make_error_result(kErrDecodeFailed, last_error_);
            }
            std::memcpy(out.data.data() +
                            static_cast<size_t>(i) * static_cast<size_t>(n_embd) * sizeof(float),
                        emb,
                        static_cast<size_t>(n_embd) * sizeof(float));
        }
        result.output_activation = std::move(out);
        last_error_.clear();
        return result;
#endif
    }();
}

ExecutionResult LlamaCppBackend::run_decode_step(const ExecutionRequest& request) {
    return [&]() -> ExecutionResult {
#ifndef GPUMESH_ENABLE_LLAMA_CPP
        static_cast<void>(request);
        last_error_ = kDisabledMessage;
        return make_error_result(kErrDisabled, last_error_);
#else
        if (!impl_ || impl_->model == nullptr) {
            last_error_ = "no model shard is loaded";
            return make_error_result(kErrModelNotLoaded, last_error_);
        }
        auto it = impl_->sessions.find(request.session_id);
        if (it == impl_->sessions.end()) {
            last_error_ = "session is not allocated: " + request.session_id;
            return make_error_result(kErrSessionNotFound, last_error_);
        }
        Impl::SessionState& state = it->second;
        if (!state.prefill_done) {
            last_error_ = "run_prefill() must complete before run_decode_step()";
            return make_error_result(kErrInvalidConfig, last_error_);
        }

        const bool token_input = (role_ == StageRole::FIRST || role_ == StageRole::SINGLE);
        const bool sampling_role = (role_ == StageRole::LAST || role_ == StageRole::SINGLE);
        const int32_t n_embd = llama_model_n_embd(impl_->model);

        llama_token token = 0;
        std::vector<float> hidden_in;
        const uint32_t rows = 1u;

        if (token_input) {
            if (request.payload.data_type != DataType::INT32 ||
                request.payload.element_count() != 1u || !request.payload.is_valid()) {
                last_error_ = "decode requires a single INT32 token payload";
                return make_error_result(kErrInvalidPayload, last_error_);
            }
            std::memcpy(&token, request.payload.data.data(), sizeof(llama_token));
        } else {
            if (request.payload.data_type != DataType::FP32 || !request.payload.is_valid()) {
                last_error_ = "decode requires a valid FP32 hidden-state payload";
                return make_error_result(kErrInvalidPayload, last_error_);
            }
            if (request.payload.dims[1] != 1u ||
                request.payload.dims[2] != static_cast<uint32_t>(n_embd)) {
                last_error_ = "decode hidden-state payload must have shape {1, 1, n_embd, 1}";
                return make_error_result(kErrInvalidPayload, last_error_);
            }
            hidden_in.resize(static_cast<size_t>(n_embd));
            std::memcpy(hidden_in.data(), request.payload.data.data(),
                        hidden_in.size() * sizeof(float));
        }
        if (request.sequence_pos >= state.config.context_length) {
            last_error_ = "decode exceeds session context_length";
            return make_error_result(kErrInvalidConfig, last_error_);
        }

        llama_batch_ext* batch = llama_batch_ext_init(state.ctx);
        if (batch == nullptr) {
            last_error_ = "llama_batch_ext_init failed during decode";
            return make_error_result(kErrDecodeFailed, last_error_);
        }
        int32_t idx = -1;
        if (token_input) {
            idx = llama_batch_ext_add_token(batch, state.seq_id, token);
        } else {
            llama_embd embd{};
            embd.data = hidden_in.data();
            embd.n_rows = 1;
            embd.n_embd = static_cast<size_t>(n_embd);
            idx = llama_batch_ext_add_embd(batch, state.seq_id, embd);
        }
        llama_pos pos = static_cast<llama_pos>(request.sequence_pos);
        if (idx < 0 ||
            !llama_batch_ext_set_pos(batch, idx, &pos) ||
            !llama_batch_ext_set_output_logits(batch, idx, true)) {
            llama_batch_ext_free(batch);
            last_error_ = "failed to build the decode batch";
            return make_error_result(kErrInvalidPayload, last_error_);
        }

        const int32_t rc = llama_process(state.ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_batch_ext_free(batch);
        if (rc != 0) {
            last_error_ = "llama_decode failed during decode step (rc=" + std::to_string(rc) + ")";
            return make_error_result(kErrDecodeFailed, last_error_);
        }
        state.next_sequence_pos = request.sequence_pos + 1u;

        if (sampling_role) {
            ExecutionResult sampled = impl_->sample_at_index(state, idx);
            if (sampled.status != ExecutionStatus::ERROR) {
                last_error_.clear();
            }
            return sampled;
        }

        ExecutionResult result;
        result.status = ExecutionStatus::OK;
        const float* emb = llama_get_embeddings_ith(state.ctx, idx);
        if (emb == nullptr) {
            last_error_ = "llama_get_embeddings_ith returned null during decode";
            return make_error_result(kErrDecodeFailed, last_error_);
        }
        Tensor out{};
        out.data_type = DataType::FP32;
        out.dims = {1u, rows, static_cast<uint32_t>(n_embd), 1u};
        out.data.resize(static_cast<size_t>(n_embd) * sizeof(float));
        std::memcpy(out.data.data(), emb, out.data.size());
        result.output_activation = std::move(out);
        last_error_.clear();
        return result;
#endif
    }();
}

BatchExecutionResult LlamaCppBackend::run_batch(const BatchExecutionRequest& request) {
    BatchExecutionResult out{};
    out.batch_id = request.batch_id;
    out.status = ExecutionStatus::OK;

#ifndef GPUMESH_ENABLE_LLAMA_CPP
    static_cast<void>(request);
    last_error_ = kDisabledMessage;
    out.status = ExecutionStatus::ERROR;
    out.error_code = kErrDisabled;
    out.error_message = last_error_;
    return out;
#else
    if (!impl_ || impl_->model == nullptr) {
        last_error_ = "no model shard is loaded";
        out.status = ExecutionStatus::ERROR;
        out.error_code = kErrModelNotLoaded;
        out.error_message = last_error_;
        return out;
    }

    if (request.entries.empty()) {
        last_error_.clear();
        return out;
    }

    const bool token_input = (role_ == StageRole::FIRST || role_ == StageRole::SINGLE);
    const bool sampling_role = (role_ == StageRole::LAST || role_ == StageRole::SINGLE);
    const int32_t n_embd = llama_model_n_embd(impl_->model);

    out.entries.resize(request.entries.size());

    if (max_batch_sequences_ <= 1u) {
        for (size_t e = 0; e < request.entries.size(); ++e) {
            const BatchExecutionEntry& entry = request.entries[e];
            BatchExecutionEntryResult& entry_res = out.entries[e];
            entry_res.session_id = entry.session_id;
            entry_res.sequence_id = entry.sequence_id;
            entry_res.next_sequence_pos = entry.sequence_pos;

            auto it = impl_->sessions.find(entry.session_id);
            if (it == impl_->sessions.end()) {
                entry_res.result = make_error_result(
                    kErrSessionNotFound, "session is not allocated: " + entry.session_id);
                continue;
            }
            Impl::SessionState& state = it->second;
            llama_memory_t mem = llama_get_memory(state.ctx);

            if (entry.truncate) {
                if (entry.sequence_pos > state.next_sequence_pos) {
                    entry_res.result = make_error_result(
                        kErrPositionMismatch,
                        "POSITION_MISMATCH: failed to truncate KV cache");
                    continue;
                }
            } else if (entry.sequence_pos != state.next_sequence_pos) {
                entry_res.result = make_error_result(
                    kErrPositionMismatch,
                    "POSITION_MISMATCH: sequence_pos does not match n_past");
                continue;
            }

            const bool resets_prefill =
                entry.truncate && entry.phase == BatchPhase::PREFILL;
            if (entry.phase == BatchPhase::PREFILL && state.prefill_done && !resets_prefill) {
                entry_res.result = make_error_result(
                    kErrInvalidConfig, "prefill already ran for session: " + entry.session_id);
                continue;
            }
            if (entry.phase == BatchPhase::DECODE && !state.prefill_done) {
                entry_res.result = make_error_result(
                    kErrInvalidConfig, "prefill must complete before decode step");
                continue;
            }

            uint32_t rows = 0;
            std::vector<llama_token> tokens;
            std::vector<float> hidden_in;
            if (token_input) {
                if (entry.payload.data_type != DataType::INT32 || !entry.payload.is_valid()) {
                    entry_res.result = make_error_result(
                        kErrInvalidPayload, "entry requires a valid INT32 token payload");
                    continue;
                }
                const uint64_t cnt = entry.payload.element_count();
                if (cnt == 0u || (entry.phase == BatchPhase::DECODE && cnt != 1u)) {
                    entry_res.result = make_error_result(
                        kErrInvalidPayload, "invalid INT32 token count for batch entry");
                    continue;
                }
                tokens.assign(static_cast<size_t>(cnt), 0);
                std::memcpy(tokens.data(), entry.payload.data.data(),
                            tokens.size() * sizeof(llama_token));
                rows = static_cast<uint32_t>(tokens.size());
            } else {
                if (entry.payload.data_type != DataType::FP32 || !entry.payload.is_valid()) {
                    entry_res.result = make_error_result(
                        kErrInvalidPayload, "entry requires a valid FP32 hidden-state payload");
                    continue;
                }
                rows = entry.payload.dims[1];
                const uint32_t hidden = entry.payload.dims[2];
                if (rows == 0u || (entry.phase == BatchPhase::DECODE && rows != 1u) ||
                    hidden != static_cast<uint32_t>(n_embd)) {
                    entry_res.result = make_error_result(
                        kErrInvalidPayload, "invalid FP32 hidden-state dims for batch entry");
                    continue;
                }
                hidden_in.resize(static_cast<size_t>(rows) * static_cast<size_t>(hidden));
                std::memcpy(hidden_in.data(), entry.payload.data.data(),
                            hidden_in.size() * sizeof(float));
            }

            if (entry.sequence_pos + rows > state.config.context_length) {
                entry_res.result = make_error_result(
                    kErrInvalidConfig, "batch entry exceeds session context_length");
                continue;
            }

            // Apply truncation only after all entry validation passed, so a
            // malformed payload cannot mutate committed session state.
            if (entry.truncate) {
                if (!llama_memory_seq_rm(mem, state.seq_id,
                                         static_cast<llama_pos>(entry.sequence_pos), -1)) {
                    entry_res.result = make_error_result(
                        kErrPositionMismatch,
                        "POSITION_MISMATCH: failed to truncate KV cache");
                    continue;
                }
                state.next_sequence_pos = entry.sequence_pos;
                if (entry.phase == BatchPhase::PREFILL) {
                    state.prefill_done = false;
                }
                if (entry.sequence_pos == 0u) {
                    // New turn: counters and sampler state are per turn.
                    state.generated_tokens = 0u;
                    if (state.sampler != nullptr) {
                        llama_sampler_reset(state.sampler);
                    }
                }
            }

            llama_batch_ext* batch = llama_batch_ext_init(state.ctx);
            if (batch == nullptr) {
                entry_res.result = make_error_result(
                    kErrDecodeFailed, "llama_batch_ext_init failed");
                continue;
            }

            std::vector<int32_t> batch_indices;
            batch_indices.reserve(rows);
            bool build_ok = true;
            for (uint32_t i = 0; i < rows; ++i) {
                int32_t idx = -1;
                if (token_input) {
                    idx = llama_batch_ext_add_token(batch, state.seq_id, tokens[i]);
                } else {
                    llama_embd embd{};
                    embd.data = hidden_in.data() +
                                static_cast<size_t>(i) * static_cast<size_t>(n_embd);
                    embd.n_rows = 1;
                    embd.n_embd = static_cast<size_t>(n_embd);
                    idx = llama_batch_ext_add_embd(batch, state.seq_id, embd);
                }
                llama_pos pos = static_cast<llama_pos>(entry.sequence_pos + i);
                const bool want_output =
                    sampling_role
                        ? ((entry.phase == BatchPhase::PREFILL)
                               ? (entry.output_requested && i == rows - 1u)
                               : entry.output_requested)
                        : true;
                if (idx < 0 ||
                    !llama_batch_ext_set_pos(batch, idx, &pos) ||
                    !llama_batch_ext_set_output_logits(batch, idx, want_output)) {
                    build_ok = false;
                    break;
                }
                batch_indices.push_back(idx);
            }
            if (!build_ok) {
                llama_batch_ext_free(batch);
                entry_res.result = make_error_result(
                    kErrInvalidPayload, "failed to build batch entry");
                continue;
            }

            const int32_t rc = llama_process(state.ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
            if (rc != 0) {
                llama_batch_ext_free(batch);
                entry_res.result = make_error_result(
                    kErrDecodeFailed,
                    "llama_process failed (rc=" + std::to_string(rc) + ")");
                continue;
            }

            state.next_sequence_pos = entry.sequence_pos + rows;
            entry_res.next_sequence_pos = state.next_sequence_pos;
            if (entry.phase == BatchPhase::PREFILL && entry.output_requested) {
                state.prefill_done = true;
            }

            if (!sampling_role) {
                Tensor act{};
                act.data_type = DataType::FP32;
                act.dims = {1u, rows, static_cast<uint32_t>(n_embd), 1u};
                act.data.resize(static_cast<size_t>(rows) * static_cast<size_t>(n_embd) * sizeof(float));
                bool copy_ok = true;
                for (uint32_t i = 0; i < rows; ++i) {
                    const float* emb = llama_batch_ext_get_embeddings(
                        state.ctx, batch, batch_indices[i]);
                    if (emb == nullptr) {
                        copy_ok = false;
                        break;
                    }
                    std::memcpy(act.data.data() +
                                    static_cast<size_t>(i) * static_cast<size_t>(n_embd) * sizeof(float),
                                emb,
                                static_cast<size_t>(n_embd) * sizeof(float));
                }
                llama_batch_ext_free(batch);
                if (!copy_ok) {
                    entry_res.result = make_error_result(
                        kErrDecodeFailed, "llama_batch_ext_get_embeddings returned null");
                    continue;
                }
                entry_res.result.status = ExecutionStatus::OK;
                entry_res.result.output_activation = std::move(act);
            } else if (entry.output_requested) {
                if (llama_batch_ext_get_logits(state.ctx, batch, batch_indices.back()) == nullptr) {
                    llama_batch_ext_free(batch);
                    entry_res.result = make_error_result(
                        kErrDecodeFailed, "llama_batch_ext_get_logits returned null");
                    continue;
                }
                llama_batch_ext_free(batch);
                entry_res.result = impl_->sample_at_index(state, batch_indices.back());
            } else {
                llama_batch_ext_free(batch);
                entry_res.result.status = ExecutionStatus::OK;
            }
        }
        last_error_.clear();
        return out;
    }

    if (impl_->shared_ctx == nullptr) {
        for (size_t e = 0; e < request.entries.size(); ++e) {
            out.entries[e].session_id = request.entries[e].session_id;
            out.entries[e].sequence_id = request.entries[e].sequence_id;
            out.entries[e].next_sequence_pos = request.entries[e].sequence_pos;
            out.entries[e].result = make_error_result(
                kErrSessionNotFound,
                "session is not allocated: " + request.entries[e].session_id);
        }
        return out;
    }

    struct PreparedEntry {
        bool active = false;
        bool truncate = false;
        Impl::SessionState* state = nullptr;
        BatchPhase phase = BatchPhase::PREFILL;
        uint32_t sequence_pos = 0;
        uint32_t rows = 0;
        bool output_requested = true;
        std::vector<llama_token> tokens{};
        std::vector<float> hidden_in{};
        std::vector<int32_t> batch_indices{};
    };

    llama_context* ctx = impl_->shared_ctx;
    llama_memory_t mem = llama_get_memory(ctx);
    std::vector<PreparedEntry> prepared(request.entries.size());
    uint32_t total_batch_tokens = 0u;

    for (size_t e = 0; e < request.entries.size(); ++e) {
        const BatchExecutionEntry& entry = request.entries[e];
        BatchExecutionEntryResult& entry_res = out.entries[e];
        entry_res.session_id = entry.session_id;
        entry_res.sequence_id = entry.sequence_id;
        entry_res.next_sequence_pos = entry.sequence_pos;

        auto it = impl_->sessions.find(entry.session_id);
        if (it == impl_->sessions.end()) {
            entry_res.result = make_error_result(
                kErrSessionNotFound, "session is not allocated: " + entry.session_id);
            continue;
        }
        Impl::SessionState& state = it->second;

        // Validate position and phase before payload parsing. KV truncation is
        // deferred until after full validation so bad entries never mutate state.
        if (entry.truncate) {
            if (entry.sequence_pos > state.next_sequence_pos) {
                entry_res.result = make_error_result(
                    kErrPositionMismatch,
                    "POSITION_MISMATCH: failed to truncate KV cache");
                continue;
            }
        } else if (entry.sequence_pos != state.next_sequence_pos) {
            entry_res.result = make_error_result(
                kErrPositionMismatch,
                "POSITION_MISMATCH: sequence_pos does not match n_past");
            continue;
        }

        const bool resets_prefill =
            entry.truncate && entry.phase == BatchPhase::PREFILL;
        if (entry.phase == BatchPhase::PREFILL && state.prefill_done && !resets_prefill) {
            entry_res.result = make_error_result(
                kErrInvalidConfig, "prefill already ran for session: " + entry.session_id);
            continue;
        }
        if (entry.phase == BatchPhase::DECODE && !state.prefill_done) {
            entry_res.result = make_error_result(
                kErrInvalidConfig, "prefill must complete before decode step");
            continue;
        }

        PreparedEntry& p = prepared[e];
        p.state = &state;
        p.phase = entry.phase;
        p.sequence_pos = entry.sequence_pos;
        p.output_requested = entry.output_requested;
        p.truncate = entry.truncate;

        if (token_input) {
            if (entry.payload.data_type != DataType::INT32 || !entry.payload.is_valid()) {
                entry_res.result = make_error_result(
                    kErrInvalidPayload, "entry requires a valid INT32 token payload");
                continue;
            }
            const uint64_t cnt = entry.payload.element_count();
            if (cnt == 0u || (entry.phase == BatchPhase::DECODE && cnt != 1u)) {
                entry_res.result = make_error_result(
                    kErrInvalidPayload, "invalid INT32 token count for batch entry");
                continue;
            }
            p.tokens.assign(static_cast<size_t>(cnt), 0);
            std::memcpy(p.tokens.data(), entry.payload.data.data(),
                        p.tokens.size() * sizeof(llama_token));
            p.rows = static_cast<uint32_t>(p.tokens.size());
        } else {
            if (entry.payload.data_type != DataType::FP32 || !entry.payload.is_valid()) {
                entry_res.result = make_error_result(
                    kErrInvalidPayload, "entry requires a valid FP32 hidden-state payload");
                continue;
            }
            p.rows = entry.payload.dims[1];
            const uint32_t hidden = entry.payload.dims[2];
            if (p.rows == 0u || (entry.phase == BatchPhase::DECODE && p.rows != 1u) ||
                hidden != static_cast<uint32_t>(n_embd)) {
                entry_res.result = make_error_result(
                    kErrInvalidPayload, "invalid FP32 hidden-state dims for batch entry");
                continue;
            }
            p.hidden_in.resize(static_cast<size_t>(p.rows) * static_cast<size_t>(hidden));
            std::memcpy(p.hidden_in.data(), entry.payload.data.data(),
                        p.hidden_in.size() * sizeof(float));
        }

        if (entry.sequence_pos + p.rows > state.config.context_length) {
            entry_res.result = make_error_result(
                kErrInvalidConfig, "batch entry exceeds session context_length");
            continue;
        }
        if (total_batch_tokens + p.rows > max_batch_tokens_) {
            entry_res.result = make_error_result(
                kErrInvalidConfig, "batch exceeds max_batch_tokens");
            continue;
        }

        p.active = true;
        total_batch_tokens += p.rows;
    }

    if (total_batch_tokens == 0u) {
        return out;
    }

    llama_batch_ext* batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) {
        last_error_ = "llama_batch_ext_init failed during run_batch";
        out.status = ExecutionStatus::ERROR;
        out.error_code = kErrDecodeFailed;
        out.error_message = last_error_;
        return out;
    }

    size_t built_entries = 0u;
    for (size_t e = 0; e < request.entries.size(); ++e) {
        PreparedEntry& p = prepared[e];
        if (!p.active) {
            continue;
        }
        p.batch_indices.reserve(p.rows);
        bool entry_ok = true;
        for (uint32_t i = 0; i < p.rows; ++i) {
            int32_t idx = -1;
            if (token_input) {
                idx = llama_batch_ext_add_token(batch, p.state->seq_id, p.tokens[i]);
            } else {
                llama_embd embd{};
                embd.data = p.hidden_in.data() +
                            static_cast<size_t>(i) * static_cast<size_t>(n_embd);
                embd.n_rows = 1;
                embd.n_embd = static_cast<size_t>(n_embd);
                idx = llama_batch_ext_add_embd(batch, p.state->seq_id, embd);
            }
            llama_pos pos = static_cast<llama_pos>(p.sequence_pos + i);
            const bool want_output =
                sampling_role
                    ? ((p.phase == BatchPhase::PREFILL)
                           ? (p.output_requested && i == p.rows - 1u)
                           : p.output_requested)
                    : true;
            if (idx < 0 ||
                !llama_batch_ext_set_pos(batch, idx, &pos) ||
                !llama_batch_ext_set_output_logits(batch, idx, want_output)) {
                entry_ok = false;
                break;
            }
            p.batch_indices.push_back(idx);
        }
        if (!entry_ok) {
            llama_batch_ext_free(batch);
            last_error_ = "failed to build multi-sequence llama_batch_ext";
            out.status = ExecutionStatus::ERROR;
            out.error_code = kErrInvalidPayload;
            out.error_message = last_error_;
            return out;
        }
        ++built_entries;
    }
    if (built_entries == 0u) {
        llama_batch_ext_free(batch);
        last_error_.clear();
        return out;
    }

    // Apply KV truncations only after the entire batch built cleanly so a
    // failed batch construction cannot partially mutate committed KV state.
    for (size_t e = 0; e < request.entries.size(); ++e) {
        PreparedEntry& p = prepared[e];
        if (!p.active || !p.truncate) {
            continue;
        }
        if (!llama_memory_seq_rm(mem, p.state->seq_id,
                                 static_cast<llama_pos>(p.sequence_pos), -1)) {
            llama_batch_ext_free(batch);
            out.entries[e].result = make_error_result(
                kErrPositionMismatch,
                "POSITION_MISMATCH: failed to truncate KV cache");
            out.status = ExecutionStatus::ERROR;
            out.error_code = kErrPositionMismatch;
            out.error_message = out.entries[e].result.error_message;
            return out;
        }
        p.state->next_sequence_pos = p.sequence_pos;
        if (p.phase == BatchPhase::PREFILL) {
            p.state->prefill_done = false;
        }
        if (p.sequence_pos == 0u) {
            // New turn: counters and sampler state are per turn.
            p.state->generated_tokens = 0u;
            if (p.state->sampler != nullptr) {
                llama_sampler_reset(p.state->sampler);
            }
        }
    }

    const int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (rc != 0) {
        llama_batch_ext_free(batch);
        last_error_ = "llama_process failed during run_batch (rc=" + std::to_string(rc) + ")";
        out.status = ExecutionStatus::ERROR;
        out.error_code = kErrDecodeFailed;
        out.error_message = last_error_;
        for (size_t e = 0; e < request.entries.size(); ++e) {
            if (prepared[e].active) {
                out.entries[e].result = make_error_result(kErrDecodeFailed, last_error_);
            }
        }
        return out;
    }

    for (size_t e = 0; e < request.entries.size(); ++e) {
        PreparedEntry& p = prepared[e];
        if (!p.active) {
            continue;
        }
        BatchExecutionEntryResult& entry_res = out.entries[e];
        p.state->next_sequence_pos = p.sequence_pos + p.rows;
        entry_res.next_sequence_pos = p.state->next_sequence_pos;
        if (p.phase == BatchPhase::PREFILL && p.output_requested) {
            p.state->prefill_done = true;
        }

        if (!sampling_role) {
            Tensor act{};
            act.data_type = DataType::FP32;
            act.dims = {1u, p.rows, static_cast<uint32_t>(n_embd), 1u};
            act.data.resize(static_cast<size_t>(p.rows) * static_cast<size_t>(n_embd) * sizeof(float));
            bool copy_ok = true;
            for (uint32_t i = 0; i < p.rows; ++i) {
                const float* emb = llama_batch_ext_get_embeddings(ctx, batch, p.batch_indices[i]);
                if (emb == nullptr) {
                    copy_ok = false;
                    break;
                }
                std::memcpy(act.data.data() +
                                static_cast<size_t>(i) * static_cast<size_t>(n_embd) * sizeof(float),
                            emb,
                            static_cast<size_t>(n_embd) * sizeof(float));
            }
            if (!copy_ok) {
                entry_res.result = make_error_result(
                    kErrDecodeFailed, "llama_batch_ext_get_embeddings returned null in run_batch");
                continue;
            }
            entry_res.result.status = ExecutionStatus::OK;
            entry_res.result.output_activation = std::move(act);
        } else if (p.output_requested) {
            if (llama_batch_ext_get_logits(ctx, batch, p.batch_indices.back()) == nullptr) {
                entry_res.result = make_error_result(
                    kErrDecodeFailed, "llama_batch_ext_get_logits returned null in run_batch");
                continue;
            }
            entry_res.result = impl_->sample_at_index(*p.state, p.batch_indices.back());
        } else {
            entry_res.result.status = ExecutionStatus::OK;
        }
    }
    llama_batch_ext_free(batch);

    last_error_.clear();
    return out;
#endif
}

void LlamaCppBackend::evict_session(const std::string& session_id) {
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    static_cast<void>(session_id);
    last_error_ = kDisabledMessage;
#else
    if (!impl_) {
        return;
    }
    auto it = impl_->sessions.find(session_id);
    if (it == impl_->sessions.end()) {
        return;
    }
    if (it->second.sampler != nullptr) {
        llama_sampler_free(it->second.sampler);
        it->second.sampler = nullptr;
    }
    if (it->second.owns_ctx) {
        if (it->second.ctx != nullptr) {
            llama_free(it->second.ctx);
            it->second.ctx = nullptr;
        }
    } else if (impl_->shared_ctx != nullptr) {
        llama_memory_seq_rm(llama_get_memory(impl_->shared_ctx),
                            it->second.seq_id, -1, -1);
        if (it->second.seq_id >= 0 &&
            static_cast<size_t>(it->second.seq_id) < impl_->seq_id_in_use.size()) {
            impl_->seq_id_in_use[static_cast<size_t>(it->second.seq_id)] = false;
        }
    }
    impl_->sessions.erase(it);
#endif
}

bool LlamaCppBackend::tokenize(const std::string& text,
                               std::vector<int32_t>& out_tokens,
                               bool add_special) {
    out_tokens.clear();
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    static_cast<void>(text);
    static_cast<void>(add_special);
    last_error_ = kDisabledMessage;
    return false;
#else
    if (!impl_ || impl_->vocab == nullptr) {
        last_error_ = "no model is loaded; call load_model_shard() first";
        return false;
    }
    const bool add_bos = add_special && llama_vocab_get_add_bos(impl_->vocab);
    const int32_t text_len = static_cast<int32_t>(text.size());
    int32_t n = llama_tokenize(impl_->vocab, text.c_str(), text_len, nullptr, 0,
                               add_bos, true);
    if (n == 0) {
        return true;
    }
    if (n < 0) {
        n = -n;
    }
    out_tokens.resize(static_cast<size_t>(n));
    const int32_t written = llama_tokenize(impl_->vocab, text.c_str(), text_len,
                                           out_tokens.data(), n, add_bos, true);
    if (written < 0) {
        out_tokens.clear();
        last_error_ = "llama_tokenize failed";
        return false;
    }
    out_tokens.resize(static_cast<size_t>(written));
    return true;
#endif
}

bool LlamaCppBackend::detokenize(const std::vector<int32_t>& tokens, std::string& out_text) {
    out_text.clear();
#ifndef GPUMESH_ENABLE_LLAMA_CPP
    static_cast<void>(tokens);
    last_error_ = kDisabledMessage;
    return false;
#else
    if (!impl_ || impl_->vocab == nullptr) {
        last_error_ = "no model is loaded; call load_model_shard() first";
        return false;
    }
    for (int32_t id : tokens) {
        char buf[256];
        const int32_t n = llama_token_to_piece(impl_->vocab,
                                               static_cast<llama_token>(id),
                                               buf, static_cast<int32_t>(sizeof(buf)),
                                               0, false);
        if (n < 0) {
            std::string bigger(static_cast<size_t>(-n), '\0');
            const int32_t n2 = llama_token_to_piece(impl_->vocab,
                                                    static_cast<llama_token>(id),
                                                    bigger.data(),
                                                    static_cast<int32_t>(bigger.size()),
                                                    0, false);
            if (n2 > 0) {
                out_text.append(bigger.data(), static_cast<size_t>(n2));
            }
        } else if (n > 0) {
            out_text.append(buf, static_cast<size_t>(n));
        }
    }
    return true;
#endif
}

}  // namespace gpumesh
