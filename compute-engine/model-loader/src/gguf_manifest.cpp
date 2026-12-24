#include "gpumesh/gguf_manifest.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gpumesh/architecture_registry.hpp"
#include "gpumesh/sha256.hpp"

namespace gpumesh {
namespace {

constexpr uint32_t kGgufMagic = 0x46554747u;  // "GGUF" in little-endian
constexpr uint64_t kDefaultAlignment = 32u;
constexpr uint32_t kMaxArrayDepth = 8u;
constexpr uint64_t kMaxMetadataStringLen = 64ULL * 1024ULL * 1024ULL;
constexpr size_t kStreamBufferBytes = 4u * 1024u * 1024u;

enum class GgufValueType : uint32_t {
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32 = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12
};

struct GgmlTypeSpec {
    const char* name;
    uint64_t block_size;
    uint64_t type_size;
};

bool lookup_ggml_type(uint32_t type_id, GgmlTypeSpec& spec) {
    switch (type_id) {
        case 0:  spec = {"F32", 1, 4}; return true;
        case 1:  spec = {"F16", 1, 2}; return true;
        case 2:  spec = {"Q4_0", 32, 18}; return true;
        case 3:  spec = {"Q4_1", 32, 20}; return true;
        case 6:  spec = {"Q5_0", 32, 22}; return true;
        case 7:  spec = {"Q5_1", 32, 24}; return true;
        case 8:  spec = {"Q8_0", 32, 34}; return true;
        case 9:  spec = {"Q8_1", 32, 36}; return true;
        case 10: spec = {"Q2_K", 256, 84}; return true;
        case 11: spec = {"Q3_K", 256, 110}; return true;
        case 12: spec = {"Q4_K", 256, 144}; return true;
        case 13: spec = {"Q5_K", 256, 176}; return true;
        case 14: spec = {"Q6_K", 256, 210}; return true;
        case 15: spec = {"Q8_K", 256, 292}; return true;
        case 16: spec = {"IQ2_XXS", 256, 66}; return true;
        case 17: spec = {"IQ2_XS", 256, 74}; return true;
        case 18: spec = {"IQ3_XXS", 256, 98}; return true;
        case 19: spec = {"IQ1_S", 256, 50}; return true;
        case 20: spec = {"IQ4_NL", 32, 18}; return true;
        case 21: spec = {"IQ3_S", 256, 110}; return true;
        case 22: spec = {"IQ2_S", 256, 82}; return true;
        case 23: spec = {"IQ4_XS", 256, 136}; return true;
        case 24: spec = {"I8", 1, 1}; return true;
        case 25: spec = {"I16", 1, 2}; return true;
        case 26: spec = {"I32", 1, 4}; return true;
        case 27: spec = {"I64", 1, 8}; return true;
        case 28: spec = {"F64", 1, 8}; return true;
        case 29: spec = {"IQ1_M", 256, 56}; return true;
        case 30: spec = {"BF16", 1, 2}; return true;
        default: return false;
    }
}

bool ordinal_less(const std::string& a, const std::string& b) {
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const auto ca = static_cast<unsigned char>(a[i]);
        const auto cb = static_cast<unsigned char>(b[i]);
        if (ca != cb) {
            return ca < cb;
        }
    }
    return a.size() < b.size();
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

std::string extract_basename(const std::string& path) {
    const size_t pos = path.find_last_of("/\\");
    if (pos == std::string::npos) {
        return path;
    }
    return path.substr(pos + 1);
}

bool is_power_of_two(uint64_t v) {
    return v > 0 && (v & (v - 1u)) == 0;
}

class BinaryReader {
public:
    BinaryReader(std::ifstream& stream, uint64_t file_size)
        : stream_(stream), file_size_(file_size) {}

    uint64_t pos() const { return pos_; }
    uint64_t remaining() const { return (pos_ <= file_size_) ? (file_size_ - pos_) : 0; }

    bool read_bytes(uint8_t* dst, size_t count, std::string& err_out) {
        if (static_cast<uint64_t>(count) > remaining()) {
            err_out = "unexpected EOF while reading GGUF header";
            return false;
        }
        if (count == 0) {
            return true;
        }
        stream_.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(count));
        if (stream_.gcount() != static_cast<std::streamsize>(count)) {
            err_out = "short read while parsing GGUF header";
            return false;
        }
        pos_ += static_cast<uint64_t>(count);
        return true;
    }

    bool skip_bytes(uint64_t count, std::string& err_out) {
        if (count > remaining()) {
            err_out = "unexpected EOF while skipping GGUF metadata bytes";
            return false;
        }
        if (count == 0) {
            return true;
        }
        if (count > static_cast<uint64_t>(std::numeric_limits<std::streamoff>::max())) {
            err_out = "GGUF metadata skip offset out of range";
            return false;
        }
        stream_.seekg(static_cast<std::streamoff>(count), std::ios::cur);
        if (!stream_.good()) {
            err_out = "failed to seek forward while parsing GGUF metadata";
            return false;
        }
        pos_ += count;
        return true;
    }

    bool read_u8(uint8_t& out, std::string& err_out) {
        return read_bytes(&out, 1, err_out);
    }

    bool read_u16_le(uint16_t& out, std::string& err_out) {
        std::array<uint8_t, 2> b{};
        if (!read_bytes(b.data(), b.size(), err_out)) {
            return false;
        }
        out = static_cast<uint16_t>(static_cast<uint16_t>(b[0]) |
                                    (static_cast<uint16_t>(b[1]) << 8u));
        return true;
    }

    bool read_u32_le(uint32_t& out, std::string& err_out) {
        std::array<uint8_t, 4> b{};
        if (!read_bytes(b.data(), b.size(), err_out)) {
            return false;
        }
        out = static_cast<uint32_t>(b[0]) |
              (static_cast<uint32_t>(b[1]) << 8u) |
              (static_cast<uint32_t>(b[2]) << 16u) |
              (static_cast<uint32_t>(b[3]) << 24u);
        return true;
    }

    bool read_u64_le(uint64_t& out, std::string& err_out) {
        std::array<uint8_t, 8> b{};
        if (!read_bytes(b.data(), b.size(), err_out)) {
            return false;
        }
        out = static_cast<uint64_t>(b[0]) |
              (static_cast<uint64_t>(b[1]) << 8u) |
              (static_cast<uint64_t>(b[2]) << 16u) |
              (static_cast<uint64_t>(b[3]) << 24u) |
              (static_cast<uint64_t>(b[4]) << 32u) |
              (static_cast<uint64_t>(b[5]) << 40u) |
              (static_cast<uint64_t>(b[6]) << 48u) |
              (static_cast<uint64_t>(b[7]) << 56u);
        return true;
    }

    bool read_string(std::string& out, std::string& err_out) {
        uint64_t len = 0;
        if (!read_u64_le(len, err_out)) {
            return false;
        }
        if (len > kMaxMetadataStringLen || len > remaining()) {
            err_out = "invalid or excessive GGUF string length";
            return false;
        }
        out.resize(static_cast<size_t>(len));
        if (len > 0) {
            if (!read_bytes(reinterpret_cast<uint8_t*>(out.data()),
                            static_cast<size_t>(len),
                            err_out)) {
                return false;
            }
        }
        return true;
    }

    bool skip_string(std::string& err_out) {
        uint64_t len = 0;
        if (!read_u64_le(len, err_out)) {
            return false;
        }
        return skip_bytes(len, err_out);
    }

private:
    std::ifstream& stream_;
    uint64_t file_size_ = 0;
    uint64_t pos_ = 0;
};

bool fixed_value_size(uint32_t type_id, uint64_t& size_out) {
    switch (static_cast<GgufValueType>(type_id)) {
        case GgufValueType::UINT8:
        case GgufValueType::INT8:
        case GgufValueType::BOOL:
            size_out = 1;
            return true;
        case GgufValueType::UINT16:
        case GgufValueType::INT16:
            size_out = 2;
            return true;
        case GgufValueType::UINT32:
        case GgufValueType::INT32:
        case GgufValueType::FLOAT32:
            size_out = 4;
            return true;
        case GgufValueType::UINT64:
        case GgufValueType::INT64:
        case GgufValueType::FLOAT64:
            size_out = 8;
            return true;
        default:
            return false;
    }
}

bool skip_gguf_value(BinaryReader& reader,
                     uint32_t type_id,
                     uint32_t depth,
                     std::string& err_out) {
    uint64_t fixed = 0;
    if (fixed_value_size(type_id, fixed)) {
        return reader.skip_bytes(fixed, err_out);
    }

    const auto vtype = static_cast<GgufValueType>(type_id);
    if (vtype == GgufValueType::STRING) {
        return reader.skip_string(err_out);
    }
    if (vtype == GgufValueType::ARRAY) {
        if (depth >= kMaxArrayDepth) {
            err_out = "GGUF metadata array nesting depth exceeded";
            return false;
        }
        uint32_t elem_type = 0;
        uint64_t count = 0;
        if (!reader.read_u32_le(elem_type, err_out) ||
            !reader.read_u64_le(count, err_out)) {
            return false;
        }
        uint64_t elem_fixed = 0;
        if (fixed_value_size(elem_type, elem_fixed)) {
            uint64_t total_skip = 0;
            if (!checked_mul_u64(count, elem_fixed, total_skip)) {
                err_out = "GGUF array byte size overflow";
                return false;
            }
            return reader.skip_bytes(total_skip, err_out);
        }
        for (uint64_t i = 0; i < count; ++i) {
            if (!skip_gguf_value(reader, elem_type, depth + 1u, err_out)) {
                return false;
            }
        }
        return true;
    }

    err_out = "unknown GGUF metadata value type: " + std::to_string(type_id);
    return false;
}

bool read_unsigned_meta_value(BinaryReader& reader,
                              uint32_t type_id,
                              uint64_t& value_out,
                              const std::string& key,
                              std::string& err_out) {
    switch (static_cast<GgufValueType>(type_id)) {
        case GgufValueType::UINT8: {
            uint8_t v = 0;
            if (!reader.read_u8(v, err_out)) {
                return false;
            }
            value_out = v;
            return true;
        }
        case GgufValueType::UINT16: {
            uint16_t v = 0;
            if (!reader.read_u16_le(v, err_out)) {
                return false;
            }
            value_out = v;
            return true;
        }
        case GgufValueType::UINT32: {
            uint32_t v = 0;
            if (!reader.read_u32_le(v, err_out)) {
                return false;
            }
            value_out = v;
            return true;
        }
        case GgufValueType::UINT64:
            return reader.read_u64_le(value_out, err_out);
        case GgufValueType::INT32: {
            uint32_t raw = 0;
            if (!reader.read_u32_le(raw, err_out)) {
                return false;
            }
            const auto signed_v = static_cast<int32_t>(raw);
            if (signed_v <= 0) {
                err_out = "GGUF metadata key must be positive: " + key;
                return false;
            }
            value_out = static_cast<uint64_t>(signed_v);
            return true;
        }
        case GgufValueType::INT64: {
            uint64_t raw = 0;
            if (!reader.read_u64_le(raw, err_out)) {
                return false;
            }
            const auto signed_v = static_cast<int64_t>(raw);
            if (signed_v <= 0) {
                err_out = "GGUF metadata key must be positive: " + key;
                return false;
            }
            value_out = static_cast<uint64_t>(signed_v);
            return true;
        }
        default:
            err_out = "GGUF metadata key has non-integer type: " + key;
            return false;
    }
}

bool compute_tensor_size_bytes(const std::vector<uint64_t>& shape,
                               const GgmlTypeSpec& spec,
                               uint64_t& size_out,
                               std::string& err_out) {
    if (shape.empty() || shape.size() > 4) {
        err_out = "tensor rank must be between 1 and 4";
        return false;
    }
    uint64_t elements = 1;
    for (uint64_t dim : shape) {
        if (dim == 0) {
            err_out = "tensor dimension must be >= 1";
            return false;
        }
        if (!checked_mul_u64(elements, dim, elements)) {
            err_out = "tensor element count overflow";
            return false;
        }
    }
    if (shape[0] % spec.block_size != 0) {
        err_out = std::string("tensor innermost dimension is not divisible by block size for ") +
                  spec.name;
        return false;
    }
    const uint64_t blocks = elements / spec.block_size;
    if (!checked_mul_u64(blocks, spec.type_size, size_out) || size_out == 0) {
        err_out = "tensor byte size overflow or zero";
        return false;
    }
    return true;
}

bool parse_layer_index(const std::string& name, int32_t& layer_out) {
    constexpr const char* kPrefix = "blk.";
    constexpr size_t kPrefixLen = 4u;
    if (name.size() <= kPrefixLen + 2u || name.compare(0, kPrefixLen, kPrefix) != 0) {
        return false;
    }
    const size_t dot = name.find('.', kPrefixLen);
    if (dot == std::string::npos || dot == kPrefixLen || dot + 1u >= name.size()) {
        return false;
    }

    uint64_t idx = 0;
    for (size_t i = kPrefixLen; i < dot; ++i) {
        const char ch = name[i];
        if (ch < '0' || ch > '9') {
            return false;
        }
        idx = idx * 10u + static_cast<uint64_t>(ch - '0');
        if (idx > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
    }
    layer_out = static_cast<int32_t>(idx);
    return true;
}

bool ends_with(const std::string& s, const char* suffix) {
    const size_t suffix_len = std::char_traits<char>::length(suffix);
    return s.size() >= suffix_len &&
           s.compare(s.size() - suffix_len, suffix_len, suffix) == 0;
}

bool is_arch_numeric_key(const std::string& key) {
    return ends_with(key, ".block_count") ||
           ends_with(key, ".context_length") ||
           ends_with(key, ".embedding_length") ||
           ends_with(key, ".attention.head_count") ||
           ends_with(key, ".attention.head_count_kv") ||
           ends_with(key, ".attention.sliding_window");
}

bool is_integer_meta_type(uint32_t type_id) {
    switch (static_cast<GgufValueType>(type_id)) {
        case GgufValueType::UINT8:
        case GgufValueType::UINT16:
        case GgufValueType::UINT32:
        case GgufValueType::UINT64:
        case GgufValueType::INT32:
        case GgufValueType::INT64:
            return true;
        default:
            return false;
    }
}

bool assign_u32_meta(const std::unordered_map<std::string, uint64_t>& values,
                     const std::unordered_map<std::string, std::string>& errors,
                     const std::string& key,
                     uint32_t& out_val,
                     bool& out_found,
                     std::string& err_out) {
    out_found = false;
    if (const auto err_it = errors.find(key); err_it != errors.end()) {
        err_out = err_it->second;
        return false;
    }
    if (const auto val_it = values.find(key); val_it != values.end()) {
        if (val_it->second > std::numeric_limits<uint32_t>::max()) {
            err_out = "GGUF metadata key exceeds uint32_t range: " + key;
            return false;
        }
        out_val = static_cast<uint32_t>(val_it->second);
        out_found = true;
    }
    return true;
}

bool is_qkv_bias_tensor_name(const std::string& name) {
    constexpr const char* kPrefix = "blk.";
    constexpr size_t kPrefixLen = 4u;
    if (name.compare(0, kPrefixLen, kPrefix) != 0) {
        return false;
    }
    const size_t dot = name.find('.', kPrefixLen);
    if (dot == std::string::npos || dot + 1u >= name.size()) {
        return false;
    }
    const std::string suffix = name.substr(dot + 1u);
    return suffix == "attn_q.bias" ||
           suffix == "attn_k.bias" ||
           suffix == "attn_v.bias" ||
           suffix == "attn_qkv.bias";
}

void build_layers_index(ModelManifest& manifest, bool compute_digests) {
    std::map<int32_t, std::vector<const ManifestTensorEntry*>> by_layer;
    for (const auto& t : manifest.tensors) {
        if (t.layer >= 0) {
            by_layer[t.layer].push_back(&t);
        }
    }

    manifest.layers.clear();
    manifest.layers.reserve(by_layer.size());

    for (auto& [layer_idx, entries] : by_layer) {
        std::sort(entries.begin(), entries.end(),
                  [](const ManifestTensorEntry* a, const ManifestTensorEntry* b) {
                      return ordinal_less(a->name, b->name);
                  });

        ManifestLayerEntry layer_entry;
        layer_entry.layer = layer_idx;
        layer_entry.tensor_names.reserve(entries.size());

        std::string canonical;
        for (const ManifestTensorEntry* t : entries) {
            layer_entry.tensor_names.push_back(t->name);
            layer_entry.size_bytes += t->size_bytes;
            if (compute_digests) {
                canonical.append(t->name);
                canonical.push_back(':');
                canonical.append(t->sha256);
                canonical.push_back('\n');
            }
        }

        if (compute_digests) {
            layer_entry.sha256 = sha256_hex(canonical);
        }

        manifest.layers.push_back(std::move(layer_entry));
    }
}

void append_json_escaped(std::ostringstream& oss, const std::string& value) {
    constexpr char kHex[] = "0123456789abcdef";
    oss << '"';
    for (unsigned char ch : value) {
        switch (ch) {
            case '"':  oss << "\\\""; break;
            case '\\': oss << "\\\\"; break;
            case '\b': oss << "\\b"; break;
            case '\f': oss << "\\f"; break;
            case '\n': oss << "\\n"; break;
            case '\r': oss << "\\r"; break;
            case '\t': oss << "\\t"; break;
            default:
                if (ch < 0x20u) {
                    oss << "\\u00" << kHex[(ch >> 4u) & 0x0fu] << kHex[ch & 0x0fu];
                } else {
                    oss << static_cast<char>(ch);
                }
                break;
        }
    }
    oss << '"';
}

void append_tensor_json(std::ostringstream& oss,
                        const ManifestTensorEntry& t,
                        const std::string& indent) {
    const std::string inner = indent + "  ";
    oss << "{\n";
    oss << inner << "\"name\": ";
    append_json_escaped(oss, t.name);
    oss << ",\n";
    oss << inner << "\"layer\": ";
    if (t.layer < 0) {
        oss << "null";
    } else {
        oss << t.layer;
    }
    oss << ",\n";
    oss << inner << "\"shape\": [";
    for (size_t i = 0; i < t.shape.size(); ++i) {
        if (i > 0) {
            oss << ", ";
        }
        oss << t.shape[i];
    }
    oss << "],\n";
    oss << inner << "\"data_type\": ";
    append_json_escaped(oss, t.data_type);
    oss << ",\n";
    oss << inner << "\"offset\": " << t.offset << ",\n";
    oss << inner << "\"absolute_offset\": " << t.absolute_offset << ",\n";
    oss << inner << "\"size_bytes\": " << t.size_bytes << ",\n";
    oss << inner << "\"sha256\": ";
    append_json_escaped(oss, t.sha256);
    oss << '\n' << indent << '}';
}

}  // namespace

bool inspect_gguf_header(const std::string& gguf_path,
                         const std::string& model_id,
                         ModelManifest& out,
                         std::string& err_out) {
    err_out.clear();
    out = ModelManifest{};

    if (model_id.empty()) {
        err_out = "model_id must not be empty";
        return false;
    }

    const std::string filename = extract_basename(gguf_path);
    if (filename.empty()) {
        err_out = "gguf_path must include a valid filename";
        return false;
    }

    std::ifstream file(gguf_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        err_out = "failed to open GGUF file: " + gguf_path;
        return false;
    }
    const std::streampos end_pos = file.tellg();
    if (end_pos <= 0) {
        err_out = "GGUF file is empty or unreadable: " + gguf_path;
        return false;
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    file.seekg(0, std::ios::beg);
    if (!file.good()) {
        err_out = "failed to seek to start of GGUF file: " + gguf_path;
        return false;
    }

    BinaryReader reader(file, file_size);

    uint32_t magic = 0;
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t metadata_kv_count = 0;

    if (!reader.read_u32_le(magic, err_out) ||
        !reader.read_u32_le(version, err_out) ||
        !reader.read_u64_le(tensor_count, err_out) ||
        !reader.read_u64_le(metadata_kv_count, err_out)) {
        return false;
    }

    if (magic != kGgufMagic) {
        err_out = "invalid GGUF magic header";
        return false;
    }
    if (version != 2u && version != 3u) {
        err_out = "unsupported GGUF version (expected 2 or 3): " + std::to_string(version);
        return false;
    }

    bool has_architecture = false;
    std::string architecture;
    uint64_t alignment = kDefaultAlignment;
    std::unordered_map<std::string, uint64_t> arch_numeric_values;
    std::unordered_map<std::string, std::string> arch_numeric_errors;

    for (uint64_t i = 0; i < metadata_kv_count; ++i) {
        std::string key;
        uint32_t value_type = 0;
        if (!reader.read_string(key, err_out) ||
            !reader.read_u32_le(value_type, err_out)) {
            return false;
        }

        if (key == "general.architecture") {
            if (static_cast<GgufValueType>(value_type) != GgufValueType::STRING) {
                err_out = "general.architecture metadata value must be a string";
                return false;
            }
            if (!reader.read_string(architecture, err_out)) {
                return false;
            }
            has_architecture = true;
        } else if (key == "general.alignment") {
            if (!read_unsigned_meta_value(reader, value_type, alignment, key, err_out)) {
                return false;
            }
            if (!is_power_of_two(alignment)) {
                err_out = "general.alignment must be a power of two > 0";
                return false;
            }
        } else if (is_arch_numeric_key(key)) {
            if (is_integer_meta_type(value_type)) {
                uint64_t val = 0;
                std::string kv_err;
                if (read_unsigned_meta_value(reader, value_type, val, key, kv_err)) {
                    arch_numeric_values[key] = val;
                } else {
                    if (reader.pos() > file_size || kv_err.find("EOF") != std::string::npos ||
                        kv_err.find("short read") != std::string::npos) {
                        err_out = kv_err;
                        return false;
                    }
                    arch_numeric_errors[key] = kv_err;
                }
            } else {
                arch_numeric_errors[key] = "GGUF metadata key has non-integer type: " + key;
                if (!skip_gguf_value(reader, value_type, 0u, err_out)) {
                    return false;
                }
            }
        } else {
            if (!skip_gguf_value(reader, value_type, 0u, err_out)) {
                return false;
            }
        }
    }

    if (!has_architecture) {
        err_out = "missing required GGUF metadata key: general.architecture";
        return false;
    }
    const auto arch_spec = ArchitectureRegistry::lookup(architecture);
    if (!arch_spec.has_value() ||
        !ArchitectureRegistry::is_supported(architecture, /*include_stretch=*/true)) {
        err_out = "unsupported model architecture: " + architecture;
        return false;
    }

    bool has_block_count = false;
    uint32_t block_count = 0;
    uint32_t context_length = 0;
    uint32_t embedding_length = 0;
    uint32_t head_count = 0;
    uint32_t head_count_kv = 0;
    uint32_t sliding_window = 0;
    bool unused_found = false;

    if (!assign_u32_meta(arch_numeric_values, arch_numeric_errors,
                         arch_spec->block_count_key, block_count, has_block_count, err_out) ||
        !assign_u32_meta(arch_numeric_values, arch_numeric_errors,
                         arch_spec->context_length_key, context_length, unused_found, err_out) ||
        !assign_u32_meta(arch_numeric_values, arch_numeric_errors,
                         arch_spec->embedding_length_key, embedding_length, unused_found, err_out) ||
        !assign_u32_meta(arch_numeric_values, arch_numeric_errors,
                         arch_spec->head_count_key, head_count, unused_found, err_out) ||
        !assign_u32_meta(arch_numeric_values, arch_numeric_errors,
                         arch_spec->head_count_kv_key, head_count_kv, unused_found, err_out) ||
        !assign_u32_meta(arch_numeric_values, arch_numeric_errors,
                         arch_spec->sliding_window_key, sliding_window, unused_found, err_out)) {
        return false;
    }

    std::vector<ManifestTensorEntry> tensors;
    if (tensor_count > reader.remaining()) {
        err_out = "GGUF tensor_count exceeds remaining file bytes";
        return false;
    }
    tensors.reserve(static_cast<size_t>(tensor_count));
    std::unordered_set<std::string> seen_names;
    seen_names.reserve(static_cast<size_t>(tensor_count));

    bool has_qkv_bias = false;
    for (uint64_t i = 0; i < tensor_count; ++i) {
        ManifestTensorEntry entry;
        uint32_t n_dims = 0;
        uint32_t ggml_type_id = 0;

        if (!reader.read_string(entry.name, err_out) ||
            !reader.read_u32_le(n_dims, err_out)) {
            return false;
        }
        if (entry.name.empty()) {
            err_out = "encountered tensor with empty name in GGUF header";
            return false;
        }
        if (!seen_names.insert(entry.name).second) {
            err_out = "duplicate tensor name in GGUF header: " + entry.name;
            return false;
        }
        if (n_dims == 0u || n_dims > 4u) {
            err_out = "unsupported tensor rank for " + entry.name + ": " + std::to_string(n_dims);
            return false;
        }

        entry.shape.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!reader.read_u64_le(entry.shape[d], err_out)) {
                return false;
            }
        }

        if (!reader.read_u32_le(ggml_type_id, err_out) ||
            !reader.read_u64_le(entry.offset, err_out)) {
            return false;
        }

        GgmlTypeSpec spec{};
        if (!lookup_ggml_type(ggml_type_id, spec)) {
            err_out = "unsupported GGML tensor data type id " + std::to_string(ggml_type_id) +
                      " for tensor " + entry.name;
            return false;
        }
        entry.data_type = spec.name;

        if (!compute_tensor_size_bytes(entry.shape, spec, entry.size_bytes, err_out)) {
            err_out = "tensor " + entry.name + ": " + err_out;
            return false;
        }

        int32_t layer_idx = -1;
        if (parse_layer_index(entry.name, layer_idx)) {
            if (has_block_count && static_cast<uint64_t>(layer_idx) >= block_count) {
                err_out = "tensor layer index exceeds " + arch_spec->block_count_key + ": " +
                          entry.name;
                return false;
            }
            if (is_qkv_bias_tensor_name(entry.name)) {
                has_qkv_bias = true;
            }
            entry.layer = layer_idx;
        } else if (entry.name == "token_embd.weight") {
            entry.role = "FIRST";
            entry.layer = -1;
        } else if (entry.name == "output_norm.weight" || entry.name == "output.weight") {
            entry.role = "LAST";
            entry.layer = -1;
        } else {
            entry.layer = -1;
        }

        tensors.push_back(std::move(entry));
    }

    const uint64_t header_end = reader.pos();
    const uint64_t rem = header_end % alignment;
    const uint64_t pad = (rem == 0) ? 0 : (alignment - rem);
    if (pad > std::numeric_limits<uint64_t>::max() - header_end) {
        err_out = "tensor data section offset overflow";
        return false;
    }
    const uint64_t data_section_offset = header_end + pad;
    if (data_section_offset > file_size) {
        err_out = "aligned tensor data section offset exceeds file size";
        return false;
    }

    struct ByteRange {
        uint64_t start;
        uint64_t end;
        size_t index;
    };
    std::vector<ByteRange> ranges;
    ranges.reserve(tensors.size());

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto& t = tensors[i];
        if (t.offset > std::numeric_limits<uint64_t>::max() - data_section_offset) {
            err_out = "absolute offset overflow for tensor: " + t.name;
            return false;
        }
        t.absolute_offset = data_section_offset + t.offset;
        if (t.absolute_offset > file_size || t.size_bytes > file_size - t.absolute_offset) {
            err_out = "tensor byte range exceeds file size: " + t.name;
            return false;
        }
        ranges.push_back(ByteRange{t.absolute_offset, t.absolute_offset + t.size_bytes, i});
    }

    std::sort(ranges.begin(), ranges.end(),
              [](const ByteRange& a, const ByteRange& b) {
                  if (a.start != b.start) {
                      return a.start < b.start;
                  }
                  return a.end < b.end;
              });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i - 1].end > ranges[i].start) {
            err_out = "overlapping tensor byte ranges detected: " +
                      tensors[ranges[i - 1].index].name + " and " +
                      tensors[ranges[i].index].name;
            return false;
        }
    }

    out.model_id = model_id;
    out.architecture = arch_spec->name;
    out.format = "GGUF";
    out.version = 1u;
    out.gguf_version = version;
    out.alignment = alignment;
    out.tensor_data_offset = data_section_offset;
    out.block_count = block_count;
    out.context_length = context_length;
    out.embedding_length = embedding_length;
    out.head_count = head_count;
    out.head_count_kv = head_count_kv;
    out.sliding_window = sliding_window;
    out.has_qkv_bias = has_qkv_bias;
    out.architecture_spec = *arch_spec;
    out.artifact_filename = filename;
    out.artifact_size_bytes = file_size;
    out.artifact_sha256.clear();
    out.tensors = std::move(tensors);

    for (const auto& t : out.tensors) {
        if (t.name == "token_embd.weight" ||
            t.name == "output_norm.weight" ||
            t.name == "output.weight") {
            out.global_tensors[t.name] = t;
        }
    }

    if (out.global_tensors.find("token_embd.weight") == out.global_tensors.end()) {
        err_out = "missing required global tensor: token_embd.weight";
        return false;
    }
    if (out.global_tensors.find("output_norm.weight") == out.global_tensors.end()) {
        err_out = "missing required global tensor: output_norm.weight";
        return false;
    }
    out.tied_embeddings = (out.global_tensors.find("output.weight") == out.global_tensors.end());

    build_layers_index(out, false);
    if (out.layers.empty()) {
        err_out = "GGUF contains no transformer layer tensors (blk.<N>.*)";
        return false;
    }

    return true;
}

bool generate_gguf_manifest(const std::string& gguf_path,
                            const std::string& model_id,
                            ModelManifest& out,
                            std::string& err_out) {
    if (!inspect_gguf_header(gguf_path, model_id, out, err_out)) {
        return false;
    }

    std::ifstream file(gguf_path, std::ios::binary);
    if (!file.is_open()) {
        err_out = "failed to reopen GGUF file for Pass 2 hashing: " + gguf_path;
        return false;
    }

    std::vector<size_t> sorted_indices(out.tensors.size());
    for (size_t i = 0; i < sorted_indices.size(); ++i) {
        sorted_indices[i] = i;
    }
    std::sort(sorted_indices.begin(), sorted_indices.end(),
              [&out](size_t a, size_t b) {
                  return out.tensors[a].absolute_offset < out.tensors[b].absolute_offset;
              });

    Sha256 file_hasher;
    std::vector<Sha256> tensor_hashers(out.tensors.size());
    std::vector<uint8_t> buffer(kStreamBufferBytes);

    uint64_t file_pos = 0;
    size_t next_idx = 0;

    while (file.good()) {
        file.read(reinterpret_cast<char*>(buffer.data()),
                  static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = file.gcount();
        if (got > 0) {
            const auto bytes_read = static_cast<size_t>(got);
            const uint64_t chunk_start = file_pos;
            const uint64_t chunk_end = chunk_start + static_cast<uint64_t>(bytes_read);

            file_hasher.update(buffer.data(), bytes_read);

            while (next_idx < sorted_indices.size()) {
                const auto& t = out.tensors[sorted_indices[next_idx]];
                if (t.absolute_offset + t.size_bytes <= chunk_start) {
                    ++next_idx;
                } else {
                    break;
                }
            }

            for (size_t k = next_idx; k < sorted_indices.size(); ++k) {
                const size_t t_idx = sorted_indices[k];
                const auto& t = out.tensors[t_idx];
                const uint64_t t_start = t.absolute_offset;
                const uint64_t t_end = t_start + t.size_bytes;

                if (t_start >= chunk_end) {
                    break;
                }

                const uint64_t ov_start = std::max(chunk_start, t_start);
                const uint64_t ov_end = std::min(chunk_end, t_end);
                if (ov_end > ov_start) {
                    tensor_hashers[t_idx].update(
                        buffer.data() + static_cast<size_t>(ov_start - chunk_start),
                        static_cast<size_t>(ov_end - ov_start));
                }

                if (t_end <= chunk_end && k == next_idx) {
                    ++next_idx;
                }
            }

            file_pos = chunk_end;
        }
        if (file.bad()) {
            err_out = "I/O error during Pass 2 streaming hash of: " + gguf_path;
            return false;
        }
    }

    if (!file.eof() || file_pos != out.artifact_size_bytes) {
        err_out = "unexpected file size change or read error during Pass 2 hashing";
        return false;
    }

    out.artifact_sha256 = file_hasher.finalize_hex();

    for (size_t i = 0; i < out.tensors.size(); ++i) {
        out.tensors[i].sha256 = tensor_hashers[i].finalize_hex();
        auto global_it = out.global_tensors.find(out.tensors[i].name);
        if (global_it != out.global_tensors.end()) {
            global_it->second.sha256 = out.tensors[i].sha256;
        }
    }

    build_layers_index(out, true);
    return true;
}

std::string serialize_manifest_json(const ModelManifest& m) {
    std::ostringstream oss;
    oss << "{\n";
    oss << "  \"model_id\": ";
    append_json_escaped(oss, m.model_id);
    oss << ",\n";
    oss << "  \"architecture\": ";
    append_json_escaped(oss, m.architecture);
    oss << ",\n";
    oss << "  \"format\": ";
    append_json_escaped(oss, m.format);
    oss << ",\n";
    oss << "  \"version\": ";
    append_json_escaped(oss, std::to_string(m.version) + ".0.0");
    oss << ",\n";
    oss << "  \"tied_embeddings\": " << (m.tied_embeddings ? "true" : "false") << ",\n";

    oss << "  \"artifact\": {\n";
    oss << "    \"filename\": ";
    append_json_escaped(oss, m.artifact_filename);
    oss << ",\n";
    oss << "    \"size_bytes\": " << m.artifact_size_bytes << ",\n";
    oss << "    \"sha256\": ";
    append_json_escaped(oss, m.artifact_sha256);
    oss << ",\n";
    oss << "    \"gguf_version\": " << m.gguf_version << ",\n";
    oss << "    \"alignment\": " << m.alignment << ",\n";
    oss << "    \"data_section_offset\": " << m.tensor_data_offset << "\n";
    oss << "  },\n";

    // Emit global_tensors in canonical order while respecting tied_embeddings schema rule.
    oss << "  \"global_tensors\": {\n";
    std::vector<std::string> global_order;
    global_order.reserve(3);
    for (const char* key : {"token_embd.weight", "output_norm.weight", "output.weight"}) {
        if (m.tied_embeddings && std::string(key) == "output.weight") {
            continue;
        }
        if (m.global_tensors.find(key) != m.global_tensors.end()) {
            global_order.emplace_back(key);
        }
    }
    for (size_t i = 0; i < global_order.size(); ++i) {
        const auto& entry = m.global_tensors.at(global_order[i]);
        oss << "    ";
        append_json_escaped(oss, global_order[i]);
        oss << ": ";
        append_tensor_json(oss, entry, "    ");
        if (i + 1u < global_order.size()) {
            oss << ',';
        }
        oss << '\n';
    }
    oss << "  },\n";

    oss << "  \"tensors\": [\n";
    for (size_t i = 0; i < m.tensors.size(); ++i) {
        oss << "    ";
        append_tensor_json(oss, m.tensors[i], "    ");
        if (i + 1u < m.tensors.size()) {
            oss << ',';
        }
        oss << '\n';
    }
    oss << "  ],\n";

    oss << "  \"layers\": [\n";
    for (size_t i = 0; i < m.layers.size(); ++i) {
        const auto& layer = m.layers[i];
        oss << "    {\n";
        oss << "      \"layer\": " << layer.layer << ",\n";
        oss << "      \"tensor_names\": [";
        for (size_t j = 0; j < layer.tensor_names.size(); ++j) {
            if (j > 0) {
                oss << ", ";
            }
            append_json_escaped(oss, layer.tensor_names[j]);
        }
        oss << "],\n";
        oss << "      \"size_bytes\": " << layer.size_bytes << ",\n";
        oss << "      \"sha256\": ";
        append_json_escaped(oss, layer.sha256);
        oss << "\n    }";
        if (i + 1u < m.layers.size()) {
            oss << ',';
        }
        oss << '\n';
    }
    const bool has_extended_meta =
        m.block_count > 0u || m.context_length > 0u || m.embedding_length > 0u ||
        m.head_count > 0u || m.head_count_kv > 0u || m.sliding_window > 0u ||
        m.has_qkv_bias || (m.architecture_spec.has_value() && m.architecture_spec->stretch_only);
    if (has_extended_meta) {
        oss << "  ],\n";
        oss << "  \"metadata\": {\n";
        oss << "    \"block_count\": " << m.block_count << ",\n";
        oss << "    \"context_length\": " << m.context_length << ",\n";
        oss << "    \"embedding_length\": " << m.embedding_length << ",\n";
        oss << "    \"head_count\": " << m.head_count << ",\n";
        oss << "    \"head_count_kv\": " << m.head_count_kv << ",\n";
        oss << "    \"sliding_window\": " << m.sliding_window << ",\n";
        oss << "    \"has_qkv_bias\": " << (m.has_qkv_bias ? "true" : "false") << ",\n";
        oss << "    \"stretch_only\": "
            << ((m.architecture_spec.has_value() && m.architecture_spec->stretch_only) ? "true"
                                                                                       : "false")
            << "\n";
        oss << "  }\n";
    } else {
        oss << "  ]\n";
    }
    oss << "}\n";
    return oss.str();
}

}  // namespace gpumesh
