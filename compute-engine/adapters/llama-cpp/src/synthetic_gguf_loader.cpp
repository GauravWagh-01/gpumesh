#include "gpumesh/shard_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

#include "gpumesh/architecture_registry.hpp"

namespace gpumesh {
namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" in little-endian
constexpr uint32_t kGgufVersion3 = 3u;
constexpr uint64_t kShardAlignment = 32u;
constexpr uint64_t kFixedMetadataKvCount = 7u;
constexpr size_t kStreamChunkBytes = 4u * 1024u * 1024u;  // 4 MiB bounded chunk

enum class GgufValueType : uint32_t {
    UINT8 = 0u,
    INT8 = 1u,
    UINT16 = 2u,
    INT16 = 3u,
    UINT32 = 4u,
    INT32 = 5u,
    FLOAT32 = 6u,
    BOOL = 7u,
    STRING = 8u,
    ARRAY = 9u,
    UINT64 = 10u,
    INT64 = 11u,
    FLOAT64 = 12u,
};

bool lookup_ggml_type_id(const std::string& name, uint32_t& id_out) {
    struct Entry {
        const char* name;
        uint32_t id;
    };
    static constexpr Entry kTable[] = {
        {"F32", 0u},      {"F16", 1u},      {"Q4_0", 2u},     {"Q4_1", 3u},
        {"Q5_0", 6u},     {"Q5_1", 7u},     {"Q8_0", 8u},     {"Q8_1", 9u},
        {"Q2_K", 10u},    {"Q3_K", 11u},    {"Q4_K", 12u},    {"Q5_K", 13u},
        {"Q6_K", 14u},    {"Q8_K", 15u},    {"IQ2_XXS", 16u}, {"IQ2_XS", 17u},
        {"IQ3_XXS", 18u}, {"IQ1_S", 19u},   {"IQ4_NL", 20u},  {"IQ3_S", 21u},
        {"IQ2_S", 22u},   {"IQ4_XS", 23u},  {"I8", 24u},      {"I16", 25u},
        {"I32", 26u},     {"I64", 27u},     {"F64", 28u},     {"IQ1_M", 29u},
        {"BF16", 30u},
    };
    for (const auto& entry : kTable) {
        if (name == entry.name) {
            id_out = entry.id;
            return true;
        }
    }
    return false;
}

const char* stage_role_to_string(StageRole role) {
    switch (role) {
        case StageRole::FIRST:
            return "FIRST";
        case StageRole::MIDDLE:
            return "MIDDLE";
        case StageRole::LAST:
            return "LAST";
        case StageRole::SINGLE:
            return "SINGLE";
    }
    return "UNKNOWN";
}

std::string stage_role_to_lower(StageRole role) {
    switch (role) {
        case StageRole::FIRST:
            return "first";
        case StageRole::MIDDLE:
            return "middle";
        case StageRole::LAST:
            return "last";
        case StageRole::SINGLE:
            return "single";
    }
    return "unknown";
}

bool is_valid_stage_role(StageRole role) {
    return role == StageRole::FIRST || role == StageRole::MIDDLE ||
           role == StageRole::LAST || role == StageRole::SINGLE;
}

std::string sanitize_filename_token(const std::string& input) {
    std::string out;
    out.reserve(input.size());
    for (unsigned char ch : input) {
        if (std::isalnum(ch) != 0 || ch == '.' || ch == '_' || ch == '-') {
            out.push_back(static_cast<char>(ch));
        } else {
            out.push_back('_');
        }
    }
    if (out.empty()) {
        return "model";
    }
    return out;
}

bool align_up_checked(uint64_t value, uint64_t alignment, uint64_t& out) {
    if (alignment == 0u) {
        out = value;
        return true;
    }
    const uint64_t rem = value % alignment;
    if (rem == 0u) {
        out = value;
        return true;
    }
    const uint64_t pad = alignment - rem;
    if (pad > std::numeric_limits<uint64_t>::max() - value) {
        return false;
    }
    out = value + pad;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (b > std::numeric_limits<uint64_t>::max() - a) {
        return false;
    }
    out = a + b;
    return true;
}

void append_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

void append_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xffu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xffu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xffu));
}

void append_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    for (uint32_t i = 0; i < 8u; ++i) {
        buf.push_back(static_cast<uint8_t>((v >> (i * 8u)) & 0xffu));
    }
}

void append_gguf_string(std::vector<uint8_t>& buf, const std::string& s) {
    append_u64_le(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

void append_kv_string(std::vector<uint8_t>& buf, const std::string& k, const std::string& v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, static_cast<uint32_t>(GgufValueType::STRING));
    append_gguf_string(buf, v);
}

void append_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, static_cast<uint32_t>(GgufValueType::UINT32));
    append_u32_le(buf, v);
}

void append_kv_bool(std::vector<uint8_t>& buf, const std::string& k, bool v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, static_cast<uint32_t>(GgufValueType::BOOL));
    append_u8(buf, v ? 1u : 0u);
}

bool read_exact_stream(std::ifstream& f, void* dst, size_t n) {
    if (n == 0u) {
        return true;
    }
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    return f.gcount() == static_cast<std::streamsize>(n);
}

bool read_u32_stream(std::ifstream& f, uint32_t& out) {
    std::array<uint8_t, 4> b{};
    if (!read_exact_stream(f, b.data(), b.size())) {
        return false;
    }
    out = static_cast<uint32_t>(b[0]) |
          (static_cast<uint32_t>(b[1]) << 8u) |
          (static_cast<uint32_t>(b[2]) << 16u) |
          (static_cast<uint32_t>(b[3]) << 24u);
    return true;
}

bool read_u64_stream(std::ifstream& f, uint64_t& out) {
    std::array<uint8_t, 8> b{};
    if (!read_exact_stream(f, b.data(), b.size())) {
        return false;
    }
    out = 0u;
    for (uint32_t i = 0; i < 8u; ++i) {
        out |= (static_cast<uint64_t>(b[i]) << (i * 8u));
    }
    return true;
}

bool read_gguf_string_stream(std::ifstream& f, std::string& out) {
    uint64_t len = 0u;
    if (!read_u64_stream(f, len) || len > (1ull << 30u)) {
        return false;
    }
    out.resize(static_cast<size_t>(len));
    return read_exact_stream(f, out.data(), static_cast<size_t>(len));
}

bool gguf_scalar_size(uint32_t type, size_t& size) {
    switch (type) {
        case 0u:  // UINT8
        case 1u:  // INT8
        case 7u:  // BOOL
            size = 1u;
            return true;
        case 2u:  // UINT16
        case 3u:  // INT16
            size = 2u;
            return true;
        case 4u:  // UINT32
        case 5u:  // INT32
        case 6u:  // FLOAT32
            size = 4u;
            return true;
        case 10u:  // UINT64
        case 11u:  // INT64
        case 12u:  // FLOAT64
            size = 8u;
            return true;
        default:
            return false;
    }
}

// Captures the raw value bytes of one GGUF metadata value (little-endian wire
// format) so it can be re-emitted verbatim into the synthetic shard GGUF.
bool copy_gguf_value_raw(std::ifstream& src, uint32_t type, std::vector<uint8_t>& out) {
    if (type == static_cast<uint32_t>(GgufValueType::STRING)) {
        uint64_t len = 0u;
        if (!read_u64_stream(src, len) || len > (1ull << 30u)) {
            return false;
        }
        append_u64_le(out, len);
        const size_t base = out.size();
        out.resize(base + static_cast<size_t>(len));
        return read_exact_stream(src, out.data() + base, static_cast<size_t>(len));
    }
    if (type == static_cast<uint32_t>(GgufValueType::ARRAY)) {
        uint32_t elem_type = 0u;
        uint64_t count = 0u;
        if (!read_u32_stream(src, elem_type) || !read_u64_stream(src, count) || count > (1ull << 30u)) {
            return false;
        }
        append_u32_le(out, elem_type);
        append_u64_le(out, count);
        for (uint64_t i = 0; i < count; ++i) {
            if (!copy_gguf_value_raw(src, elem_type, out)) {
                return false;
            }
        }
        return true;
    }
    size_t sz = 0u;
    if (!gguf_scalar_size(type, sz)) {
        return false;
    }
    const size_t base = out.size();
    out.resize(base + sz);
    return read_exact_stream(src, out.data() + base, sz);
}

// Re-numbers `blk.<global>.*` to local `blk.<global - start_layer>.*` so the
// shard loads as a standalone model whose local layer 0 is the shard's first layer.
std::string local_tensor_name(const std::string& name, uint32_t start_layer) {
    if (start_layer == 0u || name.rfind("blk.", 0) != 0) {
        return name;
    }
    size_t pos = 4u;
    uint64_t index = 0u;
    bool any_digit = false;
    while (pos < name.size() && std::isdigit(static_cast<unsigned char>(name[pos])) != 0) {
        any_digit = true;
        index = index * 10u + static_cast<uint64_t>(name[pos] - '0');
        ++pos;
    }
    if (!any_digit || pos >= name.size() || name[pos] != '.' || index < start_layer) {
        return name;
    }
    return "blk." + std::to_string(index - start_layer) + name.substr(pos);
}

bool write_zeros(std::ofstream& out, uint64_t count, std::string& err_out) {
    static constexpr std::array<char, 64> kZeros{};
    while (count > 0u) {
        const size_t batch = static_cast<size_t>(std::min<uint64_t>(count, kZeros.size()));
        out.write(kZeros.data(), static_cast<std::streamsize>(batch));
        if (!out.good()) {
            err_out = "failed writing alignment padding to synthetic shard GGUF";
            return false;
        }
        count -= static_cast<uint64_t>(batch);
    }
    return true;
}

bool stream_copy_range(std::ifstream& src,
                       uint64_t src_offset,
                       uint64_t size_bytes,
                       std::ofstream& dst,
                       std::vector<uint8_t>& chunk_buf,
                       std::string& err_out) {
    if (src_offset > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
        err_out = "source tensor offset exceeds streamoff range";
        return false;
    }
    src.clear();
    src.seekg(static_cast<std::streamoff>(src_offset), std::ios::beg);
    if (!src.good()) {
        err_out = "failed to seek source GGUF to tensor offset " + std::to_string(src_offset);
        return false;
    }

    uint64_t remaining = size_bytes;
    while (remaining > 0u) {
        const size_t to_read =
            static_cast<size_t>(std::min<uint64_t>(remaining, chunk_buf.size()));
        src.read(reinterpret_cast<char*>(chunk_buf.data()), static_cast<std::streamsize>(to_read));
        const std::streamsize got = src.gcount();
        if (got != static_cast<std::streamsize>(to_read) || !src.good()) {
            err_out = "short read while streaming tensor payload from source GGUF";
            return false;
        }
        dst.write(reinterpret_cast<const char*>(chunk_buf.data()), got);
        if (!dst.good()) {
            err_out = "failed writing tensor payload to synthetic shard GGUF";
            return false;
        }
        remaining -= static_cast<uint64_t>(got);
    }
    return true;
}

bool should_select_tensor(const ManifestTensorEntry& entry,
                          StageRole role,
                          uint32_t start_layer,
                          uint32_t end_layer,
                          bool tied_embeddings) {
    if (entry.layer >= 0) {
        const auto layer_idx = static_cast<uint32_t>(entry.layer);
        if (role == StageRole::SINGLE) {
            return true;
        }
        return layer_idx >= start_layer && layer_idx <= end_layer;
    }

    // Llama 3.x frequency scaling tensor is global (layer == -1) and required
    // by RoPE in every transformer layer across FIRST, MIDDLE, LAST, and SINGLE.
    if (entry.name == "rope_freqs.weight") {
        return true;
    }

    switch (role) {
        case StageRole::FIRST:
            return entry.name == "token_embd.weight";
        case StageRole::MIDDLE:
            return false;
        case StageRole::LAST:
            if (entry.name == "output_norm.weight") {
                return true;
            }
            if (tied_embeddings) {
                return entry.name == "token_embd.weight";
            }
            return entry.name == "output.weight";
        case StageRole::SINGLE:
            return true;
    }
    return false;
}

struct SelectedTensor {
    const ManifestTensorEntry* entry = nullptr;
    uint32_t ggml_type_id = 0u;
    uint64_t relative_offset = 0u;
};

}  // namespace

bool SyntheticGgufShardLoader::load_shard(const ShardAssignment& assignment,
                                            const ModelManifest& manifest,
                                            const std::string& source_gguf_path,
                                            const std::string& output_dir,
                                            std::string& loaded_artifact_path,
                                            std::string& err_out) {
    loaded_artifact_path.clear();
    err_out.clear();

    if (!is_valid_stage_role(assignment.role)) {
        err_out = "invalid StageRole in ShardAssignment";
        return false;
    }
    const auto arch_spec = ArchitectureRegistry::lookup(manifest.architecture);
    if (!arch_spec.has_value() ||
        !ArchitectureRegistry::is_supported(manifest.architecture, /*include_stretch=*/false)) {
        err_out = "unsupported manifest architecture for shard loading: " +
                  manifest.architecture;
        return false;
    }
    if (assignment.end_layer < assignment.start_layer) {
        err_out = "invalid layer range: end_layer < start_layer";
        return false;
    }
    if (source_gguf_path.empty()) {
        err_out = "source_gguf_path must not be empty";
        return false;
    }
    if (output_dir.empty()) {
        err_out = "output_dir must not be empty";
        return false;
    }

    const uint64_t block_count_u64 =
        static_cast<uint64_t>(assignment.end_layer - assignment.start_layer) + 1u;
    if (block_count_u64 > std::numeric_limits<uint32_t>::max()) {
        err_out = "assigned " + arch_spec->block_count_key + " exceeds uint32_t range";
        return false;
    }
    const auto block_count = static_cast<uint32_t>(block_count_u64);

    // Open source canonical GGUF and obtain its size.
    std::ifstream src(source_gguf_path, std::ios::binary | std::ios::ate);
    if (!src.is_open()) {
        err_out = "failed to open source GGUF file: " + source_gguf_path;
        return false;
    }
    const std::streampos src_end = src.tellg();
    if (src_end <= 0) {
        err_out = "source GGUF file is empty or unreadable: " + source_gguf_path;
        return false;
    }
    const auto source_file_size = static_cast<uint64_t>(src_end);

    // Select assigned tensors and compute 32-byte-aligned relative offsets.
    std::vector<SelectedTensor> selected;
    std::unordered_set<std::string> selected_names;
    std::unordered_set<uint32_t> covered_layers;
    uint64_t rel_cursor = 0u;

    for (const auto& t : manifest.tensors) {
        if (!should_select_tensor(
                t, assignment.role, assignment.start_layer, assignment.end_layer,
                manifest.tied_embeddings)) {
            continue;
        }
        if (t.name.empty()) {
            err_out = "manifest contains tensor with empty name";
            return false;
        }
        if (!selected_names.insert(t.name).second) {
            err_out = "duplicate tensor selected from manifest: " + t.name;
            return false;
        }
        if (t.shape.empty() || t.shape.size() > 4u) {
            err_out = "unsupported tensor rank for " + t.name;
            return false;
        }
        for (uint64_t d : t.shape) {
            if (d == 0u) {
                err_out = "tensor has zero dimension: " + t.name;
                return false;
            }
        }
        if (t.size_bytes == 0u) {
            err_out = "tensor has zero size_bytes: " + t.name;
            return false;
        }

        uint64_t src_range_end = 0u;
        if (!checked_add_u64(t.absolute_offset, t.size_bytes, src_range_end) ||
            src_range_end > source_file_size) {
            err_out = "tensor byte range exceeds source GGUF size: " + t.name;
            return false;
        }

        uint32_t ggml_type_id = 0u;
        if (!lookup_ggml_type_id(t.data_type, ggml_type_id)) {
            err_out = "unsupported GGML data type \"" + t.data_type + "\" for tensor " + t.name;
            return false;
        }

        if (t.layer >= 0) {
            covered_layers.insert(static_cast<uint32_t>(t.layer));
        }

        uint64_t next_unaligned = 0u;
        if (!checked_add_u64(rel_cursor, t.size_bytes, next_unaligned)) {
            err_out = "shard data offset overflow at tensor " + t.name;
            return false;
        }
        uint64_t next_aligned = 0u;
        if (!align_up_checked(next_unaligned, kShardAlignment, next_aligned)) {
            err_out = "shard data alignment overflow at tensor " + t.name;
            return false;
        }

        selected.push_back(SelectedTensor{&t, ggml_type_id, rel_cursor});
        rel_cursor = next_aligned;
    }

    if (selected.empty()) {
        err_out = "no tensors matched ShardAssignment";
        return false;
    }

    // Validate required global tensors for the assigned role.
    if (assignment.role == StageRole::FIRST || assignment.role == StageRole::SINGLE) {
        if (selected_names.find("token_embd.weight") == selected_names.end()) {
            err_out = "missing required token_embd.weight for stage role " +
                      std::string(stage_role_to_string(assignment.role));
            return false;
        }
    }
    if (assignment.role == StageRole::LAST || assignment.role == StageRole::SINGLE) {
        if (selected_names.find("output_norm.weight") == selected_names.end()) {
            err_out = "missing required output_norm.weight for stage role " +
                      std::string(stage_role_to_string(assignment.role));
            return false;
        }
        if (manifest.tied_embeddings) {
            if (selected_names.find("token_embd.weight") == selected_names.end()) {
                err_out = "missing required tied token_embd.weight for stage role " +
                          std::string(stage_role_to_string(assignment.role));
                return false;
            }
        } else {
            if (selected_names.find("output.weight") == selected_names.end()) {
                err_out = "missing required untied output.weight for stage role " +
                          std::string(stage_role_to_string(assignment.role));
                return false;
            }
        }
    }

    // Validate every layer in [start_layer..end_layer] has at least one tensor.
    for (uint32_t layer = assignment.start_layer; layer <= assignment.end_layer; ++layer) {
        if (covered_layers.find(layer) == covered_layers.end()) {
            err_out = "assigned layer " + std::to_string(layer) + " is missing from manifest";
            return false;
        }
    }

    // Ensure output directory exists.
    std::error_code ec;
    const std::filesystem::path out_dir_path(output_dir);
    std::filesystem::create_directories(out_dir_path, ec);
    if (ec) {
        err_out = "failed to create output_dir \"" + output_dir + "\": " + ec.message();
        return false;
    }

    const std::string model_tag = sanitize_filename_token(
        assignment.model_id.empty() ? manifest.model_id : assignment.model_id);
    const std::string filename = model_tag + "-" + stage_role_to_lower(assignment.role) + "-" +
                                 std::to_string(assignment.start_layer) + "-" +
                                 std::to_string(assignment.end_layer) + ".gguf";
    const std::filesystem::path target_path = out_dir_path / filename;
    const std::filesystem::path tmp_path = out_dir_path / (filename + ".tmp");

    // Copy the full canonical GGUF metadata (vocabulary, RoPE and attention
    // hyper-parameters) so the shard is loadable by llama.cpp on its own; drop
    // alignment/block_count/gpumesh keys, which are written explicitly below.
    std::vector<uint8_t> copied_kvs;
    uint64_t copied_kv_count = 0u;
    {
        std::ifstream meta_src(source_gguf_path, std::ios::binary);
        uint32_t magic = 0u;
        uint32_t version = 0u;
        uint64_t tensor_count = 0u;
        uint64_t kv_count = 0u;
        if (!meta_src.is_open() ||
            !read_u32_stream(meta_src, magic) ||
            !read_u32_stream(meta_src, version) ||
            !read_u64_stream(meta_src, tensor_count) ||
            !read_u64_stream(meta_src, kv_count) ||
            magic != kGgufMagic || (version != 2u && version != 3u)) {
            err_out = "failed to read source GGUF header metadata: " + source_gguf_path;
            return false;
        }
        static_cast<void>(tensor_count);
        for (uint64_t i = 0; i < kv_count; ++i) {
            std::string key;
            uint32_t vtype = 0u;
            if (!read_gguf_string_stream(meta_src, key) || !read_u32_stream(meta_src, vtype)) {
                err_out = "failed to read source GGUF metadata key";
                return false;
            }
            std::vector<uint8_t> raw;
            if (!copy_gguf_value_raw(meta_src, vtype, raw)) {
                err_out = "failed to read source GGUF metadata value for key " + key;
                return false;
            }
            if (key == "general.alignment" || key == arch_spec->block_count_key ||
                key.rfind("gpumesh.", 0) == 0) {
                continue;
            }
            append_gguf_string(copied_kvs, key);
            append_u32_le(copied_kvs, vtype);
            copied_kvs.insert(copied_kvs.end(), raw.begin(), raw.end());
            ++copied_kv_count;
        }
    }

    std::vector<uint8_t> header;
    header.reserve(4096u + copied_kvs.size() + selected.size() * 64u);

    append_u32_le(header, kGgufMagic);
    append_u32_le(header, kGgufVersion3);
    append_u64_le(header, static_cast<uint64_t>(selected.size()));
    append_u64_le(header, copied_kv_count + kFixedMetadataKvCount);

    header.insert(header.end(), copied_kvs.begin(), copied_kvs.end());

    append_kv_u32(header, "general.alignment", static_cast<uint32_t>(kShardAlignment));
    append_kv_u32(header, arch_spec->block_count_key, block_count);
    append_kv_string(header, "gpumesh.stage_role", stage_role_to_string(assignment.role));
    append_kv_u32(header, "gpumesh.start_layer", assignment.start_layer);
    append_kv_u32(header, "gpumesh.end_layer", assignment.end_layer);
    append_kv_u32(header, "gpumesh.shard_end_layer", block_count - 1u);
    append_kv_bool(header, "gpumesh.tied_embeddings", manifest.tied_embeddings);

    for (const auto& item : selected) {
        const auto& t = *item.entry;
        append_gguf_string(header, local_tensor_name(t.name, assignment.start_layer));
        append_u32_le(header, static_cast<uint32_t>(t.shape.size()));
        for (uint64_t dim : t.shape) {
            append_u64_le(header, dim);
        }
        append_u32_le(header, item.ggml_type_id);
        append_u64_le(header, item.relative_offset);
    }

    uint64_t data_section_offset = 0u;
    if (!align_up_checked(static_cast<uint64_t>(header.size()), kShardAlignment,
                          data_section_offset)) {
        err_out = "GGUF header alignment overflow";
        return false;
    }
    const uint64_t header_pad = data_section_offset - static_cast<uint64_t>(header.size());

    std::ofstream dst(tmp_path, std::ios::binary | std::ios::trunc);
    if (!dst.is_open()) {
        err_out = "failed to open temporary shard GGUF for writing: " + tmp_path.string();
        return false;
    }

    auto cleanup_tmp = [&tmp_path]() {
        std::error_code rm_ec;
        std::filesystem::remove(tmp_path, rm_ec);
    };

    dst.write(reinterpret_cast<const char*>(header.data()),
              static_cast<std::streamsize>(header.size()));
    if (!dst.good() || !write_zeros(dst, header_pad, err_out)) {
        if (err_out.empty()) {
            err_out = "failed writing header to synthetic shard GGUF: " + tmp_path.string();
        }
        dst.close();
        cleanup_tmp();
        return false;
    }

    std::vector<uint8_t> chunk_buf(kStreamChunkBytes);
    for (const auto& item : selected) {
        const auto& t = *item.entry;
        if (!stream_copy_range(src, t.absolute_offset, t.size_bytes, dst, chunk_buf, err_out)) {
            dst.close();
            cleanup_tmp();
            return false;
        }
        uint64_t padded_size = 0u;
        if (!align_up_checked(t.size_bytes, kShardAlignment, padded_size)) {
            err_out = "tensor padding alignment overflow: " + t.name;
            dst.close();
            cleanup_tmp();
            return false;
        }
        if (!write_zeros(dst, padded_size - t.size_bytes, err_out)) {
            dst.close();
            cleanup_tmp();
            return false;
        }
    }

    dst.flush();
    if (!dst.good()) {
        err_out = "failed flushing synthetic shard GGUF: " + tmp_path.string();
        dst.close();
        cleanup_tmp();
        return false;
    }
    dst.close();

    // Atomically replace target path (remove destination first on platforms
    // where rename does not overwrite existing files).
    std::error_code rename_ec;
    std::filesystem::rename(tmp_path, target_path, rename_ec);
    if (rename_ec) {
        std::error_code rm_target_ec;
        std::filesystem::remove(target_path, rm_target_ec);
        rename_ec.clear();
        std::filesystem::rename(tmp_path, target_path, rename_ec);
        if (rename_ec) {
            cleanup_tmp();
            err_out = "failed renaming synthetic shard GGUF into place: " + rename_ec.message();
            return false;
        }
    }

    loaded_artifact_path = target_path.string();
    return true;
}

}  // namespace gpumesh
