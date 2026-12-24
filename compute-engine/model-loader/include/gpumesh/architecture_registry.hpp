#pragma once

#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace gpumesh {

enum class ModelArchitecture {
    LLAMA,
    MISTRAL,
    QWEN2,
    GEMMA2,
};

struct ArchitectureSpec {
    ModelArchitecture id = ModelArchitecture::LLAMA;
    std::string name{};
    bool supported_for_execution = false;
    bool stretch_only = false;
    bool supports_qkv_bias = false;
    bool supports_sliding_window = false;
    bool requires_extra_norms = false;
    std::string block_count_key{};
    std::string context_length_key{};
    std::string embedding_length_key{};
    std::string head_count_key{};
    std::string head_count_kv_key{};
    std::string sliding_window_key{};
};

class ArchitectureRegistry {
public:
    [[nodiscard]] static std::optional<ArchitectureSpec> lookup(std::string_view name);
    [[nodiscard]] static std::optional<ArchitectureSpec> lookup(ModelArchitecture id);
    [[nodiscard]] static bool is_supported(std::string_view name, bool include_stretch = false);
    [[nodiscard]] static std::vector<std::string> supported_names(bool include_stretch = false);
};

}  // namespace gpumesh
