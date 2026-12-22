#include "gpumesh/mock_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <thread>
#include <utility>

namespace gpumesh {

namespace {

constexpr int32_t kErrNotInitialized = 1001;
constexpr int32_t kErrShardNotLoaded = 1002;
constexpr int32_t kErrSessionNotFound = 1003;
constexpr int32_t kErrDuplicatePrefill = 1004;
constexpr int32_t kErrPrefillRequired = 1005;
constexpr int32_t kErrSequencePosMismatch = 1006;
constexpr int32_t kErrContextOverflow = 1007;
constexpr int32_t kErrInvalidPayload = 1008;
constexpr int32_t kErrInvalidConfig = 1009;

ExecutionResult make_error(int32_t code, std::string message) {
    ExecutionResult result{};
    result.status = ExecutionStatus::ERROR;
    result.error_code = code;
    result.error_message = std::move(message);
    return result;
}

[[nodiscard]] bool is_token_input_role(StageRole role) noexcept {
    return role == StageRole::FIRST || role == StageRole::SINGLE;
}

[[nodiscard]] bool is_sampling_role(StageRole role) noexcept {
    return role == StageRole::LAST || role == StageRole::SINGLE;
}

[[nodiscard]] uint64_t splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27U)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31U);
}

[[nodiscard]] uint64_t mix_hash(uint64_t state, uint64_t value) noexcept {
    return splitmix64(state ^ splitmix64(value));
}

[[nodiscard]] int32_t read_i32_at(const std::vector<uint8_t>& data, size_t index) noexcept {
    int32_t value = 0;
    std::memcpy(&value, data.data() + index * sizeof(int32_t), sizeof(int32_t));
    return value;
}

[[nodiscard]] uint32_t read_u32_at(const std::vector<uint8_t>& data, size_t index) noexcept {
    uint32_t value = 0;
    std::memcpy(&value, data.data() + index * sizeof(uint32_t), sizeof(uint32_t));
    return value;
}

[[nodiscard]] uint64_t compute_base_hash(const MockBackendConfig& config,
                                         const ShardAssignment& shard,
                                         uint32_t sequence_pos,
                                         const Tensor& payload,
                                         bool final_token_only) noexcept {
    uint64_t h = splitmix64(config.deterministic_seed);
    h = mix_hash(h, static_cast<uint64_t>(shard.start_layer));
    h = mix_hash(h, static_cast<uint64_t>(shard.end_layer));
    h = mix_hash(h, static_cast<uint64_t>(sequence_pos));

    if (payload.data_type == DataType::INT32) {
        const size_t count = static_cast<size_t>(payload.element_count());
        const size_t start = (final_token_only && count > 0) ? (count - 1U) : 0U;
        for (size_t i = start; i < count; ++i) {
            const int32_t token = read_i32_at(payload.data, i);
            h = mix_hash(h, static_cast<uint64_t>(static_cast<uint32_t>(token)));
        }
    } else if (payload.data_type == DataType::FP32) {
        const size_t seq_len = static_cast<size_t>(payload.dims[1]);
        const size_t hidden = static_cast<size_t>(payload.dims[2]);
        const size_t start_row = (final_token_only && seq_len > 0) ? (seq_len - 1U) : 0U;
        const size_t start_elem = start_row * hidden;
        const size_t end_elem = seq_len * hidden;
        for (size_t i = start_elem; i < end_elem; ++i) {
            const uint32_t bits = read_u32_at(payload.data, i);
            h = mix_hash(h, static_cast<uint64_t>(bits));
        }
    }

    return h;
}

[[nodiscard]] bool build_activation_tensor(uint32_t seq_len,
                                           uint32_t hidden_size,
                                           uint64_t base_hash,
                                           Tensor& out_tensor) {
    if (seq_len == 0 || hidden_size == 0) {
        return false;
    }

    const uint64_t elem_count =
        static_cast<uint64_t>(seq_len) * static_cast<uint64_t>(hidden_size);
    if (elem_count > std::numeric_limits<size_t>::max() / sizeof(float)) {
        return false;
    }

    out_tensor.data_type = DataType::FP32;
    out_tensor.dims = {1U, seq_len, hidden_size, 1U};
    out_tensor.data.resize(static_cast<size_t>(elem_count) * sizeof(float));

    constexpr double kInvTwoPow53 = 1.0 / 9007199254740992.0; // 1.0 / (1ULL << 53)
    for (uint64_t i = 0; i < elem_count; ++i) {
        const uint64_t h = splitmix64(base_hash ^ (i + 1ULL));
        const double unit = static_cast<double>(h >> 11U) * kInvTwoPow53;
        const float value = static_cast<float>(unit * 2.0 - 1.0);
        std::memcpy(out_tensor.data.data() + static_cast<size_t>(i) * sizeof(float),
                    &value,
                    sizeof(float));
    }

    return true;
}

[[nodiscard]] int32_t sample_deterministic_token(const MockBackendConfig& config,
                                                 const SessionConfig& session_cfg,
                                                 uint64_t final_pos_hash,
                                                 uint32_t token_index) noexcept {
    if (!config.fixed_token_sequence.empty()) {
        const size_t idx =
            static_cast<size_t>(token_index) % config.fixed_token_sequence.size();
        return config.fixed_token_sequence[idx];
    }

    uint64_t h = mix_hash(final_pos_hash, session_cfg.sampling.seed);
    h = mix_hash(h, static_cast<uint64_t>(token_index));
    const uint64_t vocab_limit = std::min<uint64_t>(
        static_cast<uint64_t>(config.vocab_size),
        static_cast<uint64_t>(std::numeric_limits<int32_t>::max()));
    return static_cast<int32_t>(h % vocab_limit);
}

[[nodiscard]] ExecutionStatus evaluate_stop_status(const StopConfig& stop,
                                                   int32_t sampled_token,
                                                   uint32_t generated_tokens) noexcept {
    const auto it = std::find(stop.eos_token_ids.begin(),
                              stop.eos_token_ids.end(),
                              sampled_token);
    if (it != stop.eos_token_ids.end()) {
        return ExecutionStatus::STOP_EOS;
    }
    if (generated_tokens >= stop.max_tokens) {
        return ExecutionStatus::STOP_MAX_TOKENS;
    }
    return ExecutionStatus::OK;
}

[[nodiscard]] bool validate_prefill_payload(StageRole role,
                                            uint32_t hidden_size,
                                            const Tensor& payload,
                                            uint32_t& out_prompt_len,
                                            std::string& out_error) {
    if (!payload.is_valid()) {
        out_error = "Invalid prefill tensor payload (size or data type mismatch)";
        return false;
    }

    if (is_token_input_role(role)) {
        if (payload.data_type != DataType::INT32) {
            out_error = "FIRST/SINGLE prefill requires DataType::INT32 token payload";
            return false;
        }
        const uint64_t count = payload.element_count();
        if (count == 0 || count > std::numeric_limits<uint32_t>::max()) {
            out_error = "FIRST/SINGLE prefill requires at least 1 token";
            return false;
        }
        out_prompt_len = static_cast<uint32_t>(count);
        return true;
    }

    if (payload.data_type != DataType::FP32) {
        out_error = "MIDDLE/LAST prefill requires DataType::FP32 activation payload";
        return false;
    }
    if (payload.dims[0] != 1U || payload.dims[1] < 1U ||
        payload.dims[2] != hidden_size || payload.dims[3] != 1U) {
        out_error = "MIDDLE/LAST prefill requires dims [1, P >= 1, hidden_size, 1]";
        return false;
    }
    out_prompt_len = payload.dims[1];
    return true;
}

[[nodiscard]] bool validate_decode_payload(StageRole role,
                                           uint32_t hidden_size,
                                           const Tensor& payload,
                                           std::string& out_error) {
    if (!payload.is_valid()) {
        out_error = "Invalid decode tensor payload (size or data type mismatch)";
        return false;
    }

    if (is_token_input_role(role)) {
        if (payload.data_type != DataType::INT32) {
            out_error = "FIRST/SINGLE decode requires DataType::INT32 token payload";
            return false;
        }
        if (payload.element_count() != 1ULL) {
            out_error = "FIRST/SINGLE decode requires exactly 1 token";
            return false;
        }
        return true;
    }

    if (payload.data_type != DataType::FP32) {
        out_error = "MIDDLE/LAST decode requires DataType::FP32 activation payload";
        return false;
    }
    if (payload.dims[0] != 1U || payload.dims[1] != 1U ||
        payload.dims[2] != hidden_size || payload.dims[3] != 1U) {
        out_error = "MIDDLE/LAST decode requires dims [1, 1, hidden_size, 1]";
        return false;
    }
    return true;
}

} // namespace

MockComputeBackend::MockComputeBackend(MockBackendConfig config)
    : config_(std::move(config)) {}

bool MockComputeBackend::initialize(StageRole role) {
    std::lock_guard<std::mutex> lock(mutex_);
    role_ = role;
    initialized_ = true;
    shard_loaded_ = false;
    shard_ = {};
    sessions_.clear();
    return true;
}

bool MockComputeBackend::load_model_shard(const ShardAssignment& assignment) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!initialized_) {
        return false;
    }
    if (assignment.role != role_) {
        return false;
    }
    if (assignment.start_layer > assignment.end_layer) {
        return false;
    }
    shard_ = assignment;
    shard_loaded_ = true;
    return true;
}

bool MockComputeBackend::allocate_kv_cache(const std::string& session_id,
                                           const SessionConfig& config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!shard_loaded_) {
        return false;
    }
    if (session_id.empty()) {
        return false;
    }
    if (config.context_length == 0U) {
        return false;
    }
    if (sessions_.size() >= config_.max_kv_sessions) {
        return false;
    }
    if (sessions_.find(session_id) != sessions_.end()) {
        return false;
    }

    SessionState state{};
    state.config = config;
    state.next_sequence_pos = 0;
    state.prefill_done = false;
    state.generated_tokens = 0;
    state.decode_steps = 0;
    state.kv_blocks_reserved = static_cast<uint64_t>(config.context_length);

    sessions_.emplace(session_id, std::move(state));
    return true;
}

ExecutionResult MockComputeBackend::run_prefill(const ExecutionRequest& request) {
    StageRole role{};
    ShardAssignment shard{};
    SessionConfig session_cfg{};
    uint32_t prompt_len = 0;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!initialized_) {
            return make_error(kErrNotInitialized, "Mock backend is not initialized");
        }
        if (!shard_loaded_) {
            return make_error(kErrShardNotLoaded, "Model shard is not loaded");
        }

        const auto it = sessions_.find(request.session_id);
        if (it == sessions_.end()) {
            return make_error(kErrSessionNotFound, "Session not found");
        }
        if (it->second.prefill_done) {
            return make_error(kErrDuplicatePrefill, "Prefill already executed for session");
        }
        if (request.sequence_pos != 0U) {
            return make_error(kErrSequencePosMismatch,
                              "Prefill requires sequence_pos == 0");
        }

        std::string payload_error;
        if (!validate_prefill_payload(role_,
                                      config_.hidden_size,
                                      request.payload,
                                      prompt_len,
                                      payload_error)) {
            return make_error(kErrInvalidPayload, std::move(payload_error));
        }

        if (prompt_len > it->second.config.context_length) {
            return make_error(kErrContextOverflow,
                              "Prompt length exceeds session context_length");
        }

        if (!is_sampling_role(role_) && config_.hidden_size == 0U) {
            return make_error(kErrInvalidConfig, "hidden_size must be > 0");
        }
        if (is_sampling_role(role_) &&
            config_.fixed_token_sequence.empty() && config_.vocab_size == 0U) {
            return make_error(kErrInvalidConfig, "vocab_size must be > 0");
        }

        role = role_;
        shard = shard_;
        session_cfg = it->second.config;
    }

    if (config_.prefill_latency_ms > 0U) {
        std::this_thread::sleep_for(std::chrono::milliseconds(config_.prefill_latency_ms));
    }

    if (config_.fail_on_step.has_value() && *config_.fail_on_step == 0U) {
        return make_error(config_.fail_error_code, config_.fail_error_message);
    }

    const bool sampling = is_sampling_role(role);
    Tensor output_activation{};
    int32_t sampled_token = 0;

    if (!sampling) {
        const uint64_t base_hash =
            compute_base_hash(config_, shard, request.sequence_pos, request.payload, false);
        if (!build_activation_tensor(prompt_len,
                                     config_.hidden_size,
                                     base_hash,
                                     output_activation)) {
            return make_error(kErrInvalidConfig, "Failed to allocate output activation tensor");
        }
    } else {
        const uint64_t final_pos_hash = compute_base_hash(
            config_, shard, prompt_len - 1U, request.payload, true);
        sampled_token =
            sample_deterministic_token(config_, session_cfg, final_pos_hash, 0U);
    }

    ExecutionResult result{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = sessions_.find(request.session_id);
        if (it == sessions_.end()) {
            return make_error(kErrSessionNotFound, "Session was evicted during prefill");
        }
        if (it->second.prefill_done) {
            return make_error(kErrDuplicatePrefill, "Prefill already executed for session");
        }
        if (request.sequence_pos != it->second.next_sequence_pos) {
            return make_error(kErrSequencePosMismatch,
                              "sequence_pos changed during prefill");
        }

        it->second.prefill_done = true;
        it->second.next_sequence_pos += prompt_len;

        if (!sampling) {
            result.status = ExecutionStatus::OK;
            result.output_activation = std::move(output_activation);
        } else {
            it->second.generated_tokens += 1U;
            result.sampled_token_id = sampled_token;
            result.status = evaluate_stop_status(
                it->second.config.stop, sampled_token, it->second.generated_tokens);
        }
    }

    return result;
}

ExecutionResult MockComputeBackend::run_decode_step(const ExecutionRequest& request) {
    StageRole role{};
    ShardAssignment shard{};
    SessionConfig session_cfg{};
    uint32_t token_index = 0;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!initialized_) {
            return make_error(kErrNotInitialized, "Mock backend is not initialized");
        }
        if (!shard_loaded_) {
            return make_error(kErrShardNotLoaded, "Model shard is not loaded");
        }

        const auto it = sessions_.find(request.session_id);
        if (it == sessions_.end()) {
            return make_error(kErrSessionNotFound, "Session not found");
        }
        if (!it->second.prefill_done) {
            return make_error(kErrPrefillRequired,
                              "Prefill must complete before decode step");
        }
        if (request.sequence_pos != it->second.next_sequence_pos) {
            return make_error(kErrSequencePosMismatch,
                              "Decode sequence_pos does not match session state");
        }
        if (request.sequence_pos >= it->second.config.context_length) {
            return make_error(kErrContextOverflow,
                              "Decode step exceeds session context_length");
        }

        std::string payload_error;
        if (!validate_decode_payload(role_,
                                     config_.hidden_size,
                                     request.payload,
                                     payload_error)) {
            return make_error(kErrInvalidPayload, std::move(payload_error));
        }

        if (!is_sampling_role(role_) && config_.hidden_size == 0U) {
            return make_error(kErrInvalidConfig, "hidden_size must be > 0");
        }
        if (is_sampling_role(role_) &&
            config_.fixed_token_sequence.empty() && config_.vocab_size == 0U) {
            return make_error(kErrInvalidConfig, "vocab_size must be > 0");
        }

        role = role_;
        shard = shard_;
        session_cfg = it->second.config;
        token_index = is_sampling_role(role_) ? it->second.generated_tokens
                                              : (it->second.decode_steps + 1U);
    }

    if (config_.decode_latency_ms > 0U) {
        std::this_thread::sleep_for(std::chrono::milliseconds(config_.decode_latency_ms));
    }

    const bool sampling = is_sampling_role(role);
    Tensor output_activation{};
    int32_t sampled_token = 0;

    if (!sampling) {
        const uint64_t base_hash =
            compute_base_hash(config_, shard, request.sequence_pos, request.payload, false);
        if (!build_activation_tensor(1U,
                                     config_.hidden_size,
                                     base_hash,
                                     output_activation)) {
            return make_error(kErrInvalidConfig, "Failed to allocate output activation tensor");
        }
    } else {
        const uint64_t final_pos_hash = compute_base_hash(
            config_, shard, request.sequence_pos, request.payload, true);
        sampled_token =
            sample_deterministic_token(config_, session_cfg, final_pos_hash, token_index);
    }

    ExecutionResult result{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = sessions_.find(request.session_id);
        if (it == sessions_.end()) {
            return make_error(kErrSessionNotFound, "Session was evicted during decode");
        }
        if (!it->second.prefill_done) {
            return make_error(kErrPrefillRequired,
                              "Prefill must complete before decode step");
        }
        if (request.sequence_pos != it->second.next_sequence_pos) {
            return make_error(kErrSequencePosMismatch,
                              "sequence_pos changed during decode");
        }
        if (request.sequence_pos >= it->second.config.context_length) {
            return make_error(kErrContextOverflow,
                              "Decode step exceeds session context_length");
        }

        const uint32_t step_value =
            sampling ? it->second.generated_tokens : (it->second.decode_steps + 1U);
        if (config_.fail_on_step.has_value() && *config_.fail_on_step == step_value) {
            return make_error(config_.fail_error_code, config_.fail_error_message);
        }

        it->second.next_sequence_pos += 1U;
        it->second.decode_steps += 1U;

        if (!sampling) {
            result.status = ExecutionStatus::OK;
            result.output_activation = std::move(output_activation);
        } else {
            it->second.generated_tokens += 1U;
            result.sampled_token_id = sampled_token;
            result.status = evaluate_stop_status(
                it->second.config.stop, sampled_token, it->second.generated_tokens);
        }
    }

    return result;
}

void MockComputeBackend::evict_session(const std::string& session_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    sessions_.erase(session_id);
}

bool MockComputeBackend::has_session(const std::string& session_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessions_.find(session_id) != sessions_.end();
}

size_t MockComputeBackend::active_session_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessions_.size();
}

std::optional<uint32_t> MockComputeBackend::session_sequence_pos(
    const std::string& session_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return std::nullopt;
    }
    return it->second.next_sequence_pos;
}

} // namespace gpumesh
