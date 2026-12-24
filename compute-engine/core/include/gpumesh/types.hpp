#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace gpumesh {

enum class StageRole : uint8_t {
    FIRST = 0,
    MIDDLE = 1,
    LAST = 2,
    SINGLE = 3,
};

enum class ExecutionStatus : uint8_t {
    OK = 0,
    STOP_EOS = 1,
    STOP_MAX_TOKENS = 2,
    ERROR = 3,
};

enum class DataType : uint16_t {
    FP32 = 1,
    FP16 = 2,
    BF16 = 3,
    INT32 = 4,
};

[[nodiscard]] inline constexpr bool is_valid_data_type(uint16_t raw) noexcept {
    return raw >= static_cast<uint16_t>(DataType::FP32) &&
           raw <= static_cast<uint16_t>(DataType::INT32);
}

[[nodiscard]] inline constexpr std::size_t element_size_bytes(DataType data_type) noexcept {
    switch (data_type) {
        case DataType::FP32:
            return 4;
        case DataType::FP16:
            return 2;
        case DataType::BF16:
            return 2;
        case DataType::INT32:
            return 4;
    }
    return 0;
}

struct Tensor {
    DataType data_type = DataType::FP32;
    std::array<uint32_t, 4> dims = {0, 0, 0, 0};
    std::vector<uint8_t> data{};

    [[nodiscard]] constexpr bool compute_element_count(uint64_t& out_count) const noexcept {
        uint64_t count = 1;
        for (uint32_t dim : dims) {
            if (dim == 0) {
                out_count = 0;
                return true;
            }
            if (count > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(dim)) {
                out_count = 0;
                return false;
            }
            count *= static_cast<uint64_t>(dim);
        }
        out_count = count;
        return true;
    }

    [[nodiscard]] constexpr uint64_t element_count() const noexcept {
        uint64_t count = 0;
        if (!compute_element_count(count)) {
            return 0;
        }
        return count;
    }

    [[nodiscard]] constexpr uint64_t expected_byte_size() const noexcept {
        const std::size_t elem_size = element_size_bytes(data_type);
        if (elem_size == 0) {
            return 0;
        }
        uint64_t count = 0;
        if (!compute_element_count(count)) {
            return 0;
        }
        const uint64_t elem_bytes = static_cast<uint64_t>(elem_size);
        if (count > std::numeric_limits<uint64_t>::max() / elem_bytes) {
            return 0;
        }
        return count * elem_bytes;
    }

    [[nodiscard]] bool is_valid() const noexcept {
        const std::size_t elem_size = element_size_bytes(data_type);
        if (elem_size == 0) {
            return false;
        }
        uint64_t count = 0;
        if (!compute_element_count(count)) {
            return false;
        }
        const uint64_t elem_bytes = static_cast<uint64_t>(elem_size);
        if (count > std::numeric_limits<uint64_t>::max() / elem_bytes) {
            return false;
        }
        return static_cast<uint64_t>(data.size()) == count * elem_bytes;
    }
};

struct SamplingConfig {
    float temperature = 1.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
    uint64_t seed = 0;
    float repeat_penalty = 1.0f;
};

struct StopConfig {
    uint32_t max_tokens = 256;
    std::vector<int32_t> eos_token_ids{};
};

struct SessionConfig {
    uint32_t context_length = 4096;
    uint32_t batch_size = 1;
    SamplingConfig sampling{};
    StopConfig stop{};
};

struct ShardAssignment {
    std::string model_id{};
    std::string model_version{};
    uint32_t start_layer = 0;
    uint32_t end_layer = 0;
    StageRole role = StageRole::SINGLE;
    std::string manifest_path{};
};

struct ExecutionRequest {
    std::string session_id{};
    uint32_t sequence_pos = 0;
    Tensor payload{};
};

struct ExecutionResult {
    ExecutionStatus status = ExecutionStatus::OK;
    int32_t error_code = 0;
    std::string error_message{};
    std::optional<Tensor> output_activation{};
    std::optional<int32_t> sampled_token_id{};
};

enum class BatchPhase : uint8_t {
    PREFILL = 1,
    DECODE = 2,
};

struct BatchExecutionEntry {
    std::string session_id{};
    uint32_t sequence_id = 0;
    uint32_t sequence_pos = 0;
    BatchPhase phase = BatchPhase::PREFILL;
    bool output_requested = true;
    bool truncate = false;
    Tensor payload{};
};

struct BatchExecutionRequest {
    uint64_t batch_id = 0;
    uint64_t pipeline_generation_id = 1;
    std::vector<BatchExecutionEntry> entries{};
};

struct BatchExecutionEntryResult {
    std::string session_id{};
    uint32_t sequence_id = 0;
    uint32_t next_sequence_pos = 0;
    ExecutionResult result{};
};

struct BatchExecutionResult {
    uint64_t batch_id = 0;
    ExecutionStatus status = ExecutionStatus::OK;
    int32_t error_code = 0;
    std::string error_message{};
    std::vector<BatchExecutionEntryResult> entries{};
};

} // namespace gpumesh
