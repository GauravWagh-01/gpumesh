#include "gpumesh/architecture_registry.hpp"

#include <array>
#include <cctype>
#include <string>

namespace gpumesh {
namespace {

ArchitectureSpec make_arch_spec(ModelArchitecture id,
                                std::string name,
                                bool supported_for_execution,
                                bool stretch_only,
                                bool supports_qkv_bias,
                                bool supports_sliding_window,
                                bool requires_extra_norms) {
    ArchitectureSpec spec;
    spec.id = id;
    spec.block_count_key = name + ".block_count";
    spec.context_length_key = name + ".context_length";
    spec.embedding_length_key = name + ".embedding_length";
    spec.head_count_key = name + ".attention.head_count";
    spec.head_count_kv_key = name + ".attention.head_count_kv";
    spec.sliding_window_key = name + ".attention.sliding_window";
    spec.name = std::move(name);
    spec.supported_for_execution = supported_for_execution;
    spec.stretch_only = stretch_only;
    spec.supports_qkv_bias = supports_qkv_bias;
    spec.supports_sliding_window = supports_sliding_window;
    spec.requires_extra_norms = requires_extra_norms;
    return spec;
}

const std::array<ArchitectureSpec, 4>& registry_specs() {
    static const std::array<ArchitectureSpec, 4> kSpecs = {
        make_arch_spec(ModelArchitecture::LLAMA, "llama", true, false, false, false, false),
        make_arch_spec(ModelArchitecture::MISTRAL, "mistral", true, false, false, true, false),
        make_arch_spec(ModelArchitecture::QWEN2, "qwen2", true, false, true, false, false),
        make_arch_spec(ModelArchitecture::GEMMA2, "gemma2", false, true, false, true, true),
    };
    return kSpecs;
}

std::string ascii_lower(std::string_view input) {
    std::string out;
    out.reserve(input.size());
    for (char ch : input) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

}  // namespace

std::optional<ArchitectureSpec> ArchitectureRegistry::lookup(std::string_view name) {
    if (name.empty()) {
        return std::nullopt;
    }
    const std::string normalized = ascii_lower(name);
    for (const auto& spec : registry_specs()) {
        if (spec.name == normalized) {
            return spec;
        }
    }
    return std::nullopt;
}

std::optional<ArchitectureSpec> ArchitectureRegistry::lookup(ModelArchitecture id) {
    for (const auto& spec : registry_specs()) {
        if (spec.id == id) {
            return spec;
        }
    }
    return std::nullopt;
}

bool ArchitectureRegistry::is_supported(std::string_view name, bool include_stretch) {
    const auto spec = lookup(name);
    if (!spec.has_value()) {
        return false;
    }
    return spec->supported_for_execution || (include_stretch && spec->stretch_only);
}

std::vector<std::string> ArchitectureRegistry::supported_names(bool include_stretch) {
    std::vector<std::string> names;
    for (const auto& spec : registry_specs()) {
        if (spec.supported_for_execution || (include_stretch && spec.stretch_only)) {
            names.push_back(spec.name);
        }
    }
    return names;
}

}  // namespace gpumesh
