#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "gpumesh/architecture_registry.hpp"
#include "gpumesh/gguf_manifest.hpp"
#include "gpumesh/sha256.hpp"
#include "gpumesh/shard_loader.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct TempDirGuard {
    std::filesystem::path dir;
    explicit TempDirGuard(std::filesystem::path p) : dir(std::move(p)) {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
    }
    ~TempDirGuard() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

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
    append_u32_le(buf, 8u);
    append_gguf_string(buf, v);
}

void append_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 4u);
    append_u32_le(buf, v);
}

struct SyntheticTensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type;
    uint64_t size_bytes;
    uint8_t fill_seed;
};

struct KvU32 {
    std::string key;
    uint32_t value;
};

std::vector<uint8_t> make_pattern(uint64_t size, uint8_t seed) {
    std::vector<uint8_t> data(static_cast<size_t>(size));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>((static_cast<uint32_t>(seed) * 43u +
                                        static_cast<uint32_t>(i) * 19u) & 0xffu);
    }
    return data;
}

std::vector<uint8_t> build_synthetic_gguf(const std::string& architecture,
                                          uint32_t alignment,
                                          const std::vector<KvU32>& extra_u32_kvs,
                                          const std::vector<SyntheticTensorSpec>& tensors,
                                          bool arch_after_kvs = false) {
    std::vector<uint8_t> buf;
    append_u32_le(buf, 0x46554747u);  // "GGUF"
    append_u32_le(buf, 3u);           // version 3
    append_u64_le(buf, static_cast<uint64_t>(tensors.size()));
    append_u64_le(buf, 2u + static_cast<uint64_t>(extra_u32_kvs.size()));

    if (!arch_after_kvs) {
        append_kv_string(buf, "general.architecture", architecture);
        append_kv_u32(buf, "general.alignment", alignment);
    }
    for (const auto& kv : extra_u32_kvs) {
        append_kv_u32(buf, kv.key, kv.value);
    }
    if (arch_after_kvs) {
        append_kv_u32(buf, "general.alignment", alignment);
        append_kv_string(buf, "general.architecture", architecture);
    }

    std::vector<uint64_t> rel_offsets;
    rel_offsets.reserve(tensors.size());
    uint64_t rel_cursor = 0u;
    for (const auto& t : tensors) {
        append_gguf_string(buf, t.name);
        append_u32_le(buf, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) {
            append_u64_le(buf, d);
        }
        append_u32_le(buf, t.ggml_type);
        append_u64_le(buf, rel_cursor);
        rel_offsets.push_back(rel_cursor);

        const uint64_t next = rel_cursor + t.size_bytes;
        const uint64_t rem = next % alignment;
        rel_cursor = (rem == 0u) ? next : (next + (alignment - rem));
    }

    const uint64_t header_end = static_cast<uint64_t>(buf.size());
    const uint64_t rem = header_end % alignment;
    const uint64_t data_offset = (rem == 0u) ? header_end : (header_end + (alignment - rem));
    buf.resize(static_cast<size_t>(data_offset), 0u);

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto payload = make_pattern(tensors[i].size_bytes, tensors[i].fill_seed);
        const uint64_t abs_off = data_offset + rel_offsets[i];
        if (buf.size() < static_cast<size_t>(abs_off + tensors[i].size_bytes)) {
            buf.resize(static_cast<size_t>(abs_off + tensors[i].size_bytes), 0u);
        }
        std::copy(payload.begin(), payload.end(),
                  buf.begin() + static_cast<std::ptrdiff_t>(abs_off));
    }

    return buf;
}

void write_bytes(const std::filesystem::path& path, const std::vector<uint8_t>& bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    CHECK(f.is_open());
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    CHECK(f.good());
}

struct ParsedShardTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type = 0u;
    uint64_t rel_offset = 0u;
    uint64_t abs_offset = 0u;
};

struct ParsedShardGguf {
    uint32_t magic = 0u;
    uint32_t version = 0u;
    uint64_t tensor_count = 0u;
    uint64_t kv_count = 0u;
    uint64_t data_section_offset = 0u;
    std::map<std::string, std::string> str_kvs;
    std::map<std::string, uint32_t> u32_kvs;
    std::map<std::string, bool> bool_kvs;
    std::vector<ParsedShardTensor> tensors;
};

bool read_exact(std::ifstream& f, uint8_t* dst, size_t n) {
    f.read(reinterpret_cast<char*>(dst), static_cast<std::streamsize>(n));
    return f.gcount() == static_cast<std::streamsize>(n);
}

bool read_u8(std::ifstream& f, uint8_t& out) {
    return read_exact(f, &out, 1u);
}

bool read_u32_le(std::ifstream& f, uint32_t& out) {
    std::array<uint8_t, 4> b{};
    if (!read_exact(f, b.data(), b.size())) {
        return false;
    }
    out = static_cast<uint32_t>(b[0]) |
          (static_cast<uint32_t>(b[1]) << 8u) |
          (static_cast<uint32_t>(b[2]) << 16u) |
          (static_cast<uint32_t>(b[3]) << 24u);
    return true;
}

bool read_u64_le(std::ifstream& f, uint64_t& out) {
    std::array<uint8_t, 8> b{};
    if (!read_exact(f, b.data(), b.size())) {
        return false;
    }
    out = 0u;
    for (uint32_t i = 0; i < 8u; ++i) {
        out |= (static_cast<uint64_t>(b[i]) << (i * 8u));
    }
    return true;
}

bool read_gguf_string(std::ifstream& f, std::string& out) {
    uint64_t len = 0u;
    if (!read_u64_le(f, len)) {
        return false;
    }
    out.resize(static_cast<size_t>(len));
    if (len == 0u) {
        return true;
    }
    return read_exact(f, reinterpret_cast<uint8_t*>(out.data()), static_cast<size_t>(len));
}

bool parse_shard_gguf(const std::filesystem::path& path, ParsedShardGguf& out) {
    out = ParsedShardGguf{};
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        return false;
    }
    if (!read_u32_le(f, out.magic) ||
        !read_u32_le(f, out.version) ||
        !read_u64_le(f, out.tensor_count) ||
        !read_u64_le(f, out.kv_count)) {
        return false;
    }
    for (uint64_t i = 0; i < out.kv_count; ++i) {
        std::string key;
        uint32_t vtype = 0u;
        if (!read_gguf_string(f, key) || !read_u32_le(f, vtype)) {
            return false;
        }
        if (vtype == 4u) {
            uint32_t v = 0u;
            if (!read_u32_le(f, v)) {
                return false;
            }
            out.u32_kvs[key] = v;
        } else if (vtype == 7u) {
            uint8_t v = 0u;
            if (!read_u8(f, v)) {
                return false;
            }
            out.bool_kvs[key] = (v != 0u);
        } else if (vtype == 8u) {
            std::string v;
            if (!read_gguf_string(f, v)) {
                return false;
            }
            out.str_kvs[key] = std::move(v);
        } else {
            return false;
        }
    }

    out.tensors.reserve(static_cast<size_t>(out.tensor_count));
    for (uint64_t i = 0; i < out.tensor_count; ++i) {
        ParsedShardTensor t;
        uint32_t n_dims = 0u;
        if (!read_gguf_string(f, t.name) || !read_u32_le(f, n_dims)) {
            return false;
        }
        t.dims.resize(n_dims);
        for (uint32_t d = 0; d < n_dims; ++d) {
            if (!read_u64_le(f, t.dims[d])) {
                return false;
            }
        }
        if (!read_u32_le(f, t.ggml_type) || !read_u64_le(f, t.rel_offset)) {
            return false;
        }
        out.tensors.push_back(std::move(t));
    }

    const std::streampos pos = f.tellg();
    if (pos < 0) {
        return false;
    }
    const auto header_end = static_cast<uint64_t>(pos);
    const uint64_t rem = header_end % 32u;
    out.data_section_offset = (rem == 0u) ? header_end : (header_end + (32u - rem));

    for (auto& t : out.tensors) {
        t.abs_offset = out.data_section_offset + t.rel_offset;
    }
    return true;
}

std::string localize_tensor_name(const std::string& name, uint32_t start_layer) {
    if (start_layer == 0u || name.rfind("blk.", 0) != 0) {
        return name;
    }
    const size_t dot = name.find('.', 4u);
    if (dot == std::string::npos) {
        return name;
    }
    const uint64_t index = std::stoull(name.substr(4u, dot - 4u));
    return "blk." + std::to_string(index - start_layer) + name.substr(dot);
}

void verify_shard_tensors(const std::string& shard_path,
                          const gpumesh::ModelManifest& canonical,
                          const std::string& expected_arch,
                          const std::string& expected_block_count_key,
                          const std::string& expected_role,
                          uint32_t expected_start,
                          uint32_t expected_end,
                          const std::set<std::string>& expected_global_names) {
    ParsedShardGguf parsed;
    CHECK(parse_shard_gguf(shard_path, parsed));
    CHECK(parsed.magic == 0x46554747u);
    CHECK(parsed.version == 3u);
    CHECK(parsed.data_section_offset % 32u == 0u);
    CHECK(parsed.str_kvs.at("general.architecture") == expected_arch);
    CHECK(parsed.u32_kvs.at("general.alignment") == 32u);
    CHECK(parsed.u32_kvs.at(expected_block_count_key) == (expected_end - expected_start + 1u));
    CHECK(parsed.str_kvs.at("gpumesh.stage_role") == expected_role);
    CHECK(parsed.u32_kvs.at("gpumesh.start_layer") == expected_start);
    CHECK(parsed.u32_kvs.at("gpumesh.end_layer") == expected_end);
    CHECK(parsed.u32_kvs.at("gpumesh.shard_end_layer") == (expected_end - expected_start));

    std::map<std::string, const gpumesh::ManifestTensorEntry*> canonical_by_local_name;
    for (const auto& entry : canonical.tensors) {
        canonical_by_local_name[localize_tensor_name(entry.name, expected_start)] = &entry;
    }

    std::set<std::string> expected_local_names;
    for (const auto& n : expected_global_names) {
        expected_local_names.insert(localize_tensor_name(n, expected_start));
    }

    CHECK(parsed.tensors.size() == expected_local_names.size());
    std::set<std::string> actual_names;
    for (const auto& t : parsed.tensors) {
        actual_names.insert(t.name);
        CHECK(t.rel_offset % 32u == 0u);
        CHECK(t.abs_offset % 32u == 0u);

        const auto it = canonical_by_local_name.find(t.name);
        CHECK(it != canonical_by_local_name.end());
        if (it != canonical_by_local_name.end()) {
            const auto& src_t = *it->second;
            CHECK(t.dims == src_t.shape);
            std::string sha_err;
            const std::string shard_sha =
                gpumesh::sha256_file_range_hex(shard_path, t.abs_offset, src_t.size_bytes, sha_err);
            CHECK(sha_err.empty());
            CHECK(shard_sha == src_t.sha256);
        }
    }
    CHECK(actual_names == expected_local_names);
}

void test_registry_lookup_and_support() {
    const auto llama = gpumesh::ArchitectureRegistry::lookup("LLAMA");
    CHECK(llama.has_value());
    CHECK(llama->id == gpumesh::ModelArchitecture::LLAMA);
    CHECK(llama->name == "llama");
    CHECK(llama->supported_for_execution);
    CHECK(!llama->stretch_only);
    CHECK(!llama->supports_qkv_bias);
    CHECK(!llama->supports_sliding_window);
    CHECK(!llama->requires_extra_norms);
    CHECK(llama->block_count_key == "llama.block_count");
    CHECK(llama->head_count_kv_key == "llama.attention.head_count_kv");

    const auto mistral = gpumesh::ArchitectureRegistry::lookup("Mistral");
    CHECK(mistral.has_value());
    CHECK(mistral->id == gpumesh::ModelArchitecture::MISTRAL);
    CHECK(mistral->supported_for_execution);
    CHECK(!mistral->supports_qkv_bias);
    CHECK(mistral->supports_sliding_window);
    CHECK(!mistral->requires_extra_norms);
    CHECK(mistral->block_count_key == "mistral.block_count");
    CHECK(mistral->sliding_window_key == "mistral.attention.sliding_window");

    const auto qwen2 = gpumesh::ArchitectureRegistry::lookup("Qwen2");
    CHECK(qwen2.has_value());
    CHECK(qwen2->id == gpumesh::ModelArchitecture::QWEN2);
    CHECK(qwen2->supported_for_execution);
    CHECK(qwen2->supports_qkv_bias);
    CHECK(!qwen2->supports_sliding_window);
    CHECK(!qwen2->requires_extra_norms);
    CHECK(qwen2->block_count_key == "qwen2.block_count");

    const auto gemma2 = gpumesh::ArchitectureRegistry::lookup("GeMmA2");
    CHECK(gemma2.has_value());
    CHECK(gemma2->id == gpumesh::ModelArchitecture::GEMMA2);
    CHECK(!gemma2->supported_for_execution);
    CHECK(gemma2->stretch_only);
    CHECK(gemma2->supports_sliding_window);
    CHECK(gemma2->requires_extra_norms);
    CHECK(gemma2->block_count_key == "gemma2.block_count");

    CHECK(!gpumesh::ArchitectureRegistry::lookup("").has_value());
    CHECK(!gpumesh::ArchitectureRegistry::lookup("falcon").has_value());

    CHECK(gpumesh::ArchitectureRegistry::is_supported("llama"));
    CHECK(gpumesh::ArchitectureRegistry::is_supported("mistral"));
    CHECK(gpumesh::ArchitectureRegistry::is_supported("qwen2"));
    CHECK(!gpumesh::ArchitectureRegistry::is_supported("gemma2", false));
    CHECK(gpumesh::ArchitectureRegistry::is_supported("gemma2", true));
    CHECK(!gpumesh::ArchitectureRegistry::is_supported("unknown", true));

    const auto exec_names = gpumesh::ArchitectureRegistry::supported_names();
    CHECK(exec_names == (std::vector<std::string>{"llama", "mistral", "qwen2"}));
    const auto all_names = gpumesh::ArchitectureRegistry::supported_names(true);
    CHECK(all_names == (std::vector<std::string>{"llama", "mistral", "qwen2", "gemma2"}));
}

void test_mistral_manifest_and_sharding() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_arch_mistral";
    TempDirGuard guard(tmp_dir);
    const auto source_path = tmp_dir / "mistral_2l.gguf";
    const auto out_dir = tmp_dir / "shards";

    const std::vector<KvU32> kvs = {
        {"mistral.block_count", 2u},
        {"mistral.context_length", 32768u},
        {"mistral.embedding_length", 4096u},
        {"mistral.attention.head_count", 32u},
        {"mistral.attention.head_count_kv", 8u},
        {"mistral.attention.sliding_window", 4096u},
    };
    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 1u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 2u},
        {"blk.0.attn_k.weight", {32, 1}, 2u, 18u, 3u},
        {"blk.1.attn_q.weight", {32, 1}, 2u, 18u, 4u},
        {"blk.1.attn_k.weight", {32, 1}, 2u, 18u, 5u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 6u},
        {"output.weight", {32, 2}, 1u, 32u * 2u * 2u, 7u},
    };
    // Place metadata keys before general.architecture to verify order-independent parsing.
    write_bytes(source_path, build_synthetic_gguf("mistral", 32u, kvs, specs, true));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "mistral-7b-test", manifest, err));
    CHECK(err.empty());
    CHECK(manifest.architecture == "mistral");
    CHECK(manifest.block_count == 2u);
    CHECK(manifest.context_length == 32768u);
    CHECK(manifest.embedding_length == 4096u);
    CHECK(manifest.head_count == 32u);
    CHECK(manifest.head_count_kv == 8u);
    CHECK(manifest.sliding_window == 4096u);
    CHECK(!manifest.has_qkv_bias);
    CHECK(manifest.architecture_spec.has_value());
    CHECK(manifest.architecture_spec->id == gpumesh::ModelArchitecture::MISTRAL);
    CHECK(manifest.architecture_spec->supports_sliding_window);

    gpumesh::SyntheticGgufShardLoader loader;
    std::string first_shard;
    CHECK(loader.load_shard({"mistral-7b-test", "1", 0u, 0u, gpumesh::StageRole::FIRST, ""},
                            manifest, source_path.string(), out_dir.string(), first_shard, err));
    CHECK(err.empty());
    verify_shard_tensors(first_shard, manifest, "mistral", "mistral.block_count", "FIRST",
                         0u, 0u,
                         {"token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight"});

    ParsedShardGguf parsed_first;
    CHECK(parse_shard_gguf(first_shard, parsed_first));
    CHECK(parsed_first.u32_kvs.at("mistral.attention.sliding_window") == 4096u);

    std::string last_shard;
    CHECK(loader.load_shard({"mistral-7b-test", "1", 1u, 1u, gpumesh::StageRole::LAST, ""},
                            manifest, source_path.string(), out_dir.string(), last_shard, err));
    CHECK(err.empty());
    verify_shard_tensors(last_shard, manifest, "mistral", "mistral.block_count", "LAST",
                         1u, 1u,
                         {"blk.1.attn_q.weight", "blk.1.attn_k.weight",
                          "output_norm.weight", "output.weight"});
}

void test_qwen2_qkv_bias_manifest_and_sharding() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_arch_qwen2";
    TempDirGuard guard(tmp_dir);
    const auto source_path = tmp_dir / "qwen2_2l.gguf";
    const auto out_dir = tmp_dir / "shards";

    const std::vector<KvU32> kvs = {
        {"qwen2.block_count", 2u},
        {"qwen2.context_length", 32768u},
        {"qwen2.embedding_length", 3584u},
        {"qwen2.attention.head_count", 28u},
        {"qwen2.attention.head_count_kv", 4u},
    };
    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 11u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 12u},
        {"blk.0.attn_q.bias", {16}, 0u, 16u * 4u, 13u},
        {"blk.0.attn_k.bias", {16}, 0u, 16u * 4u, 14u},
        {"blk.0.attn_v.bias", {16}, 0u, 16u * 4u, 15u},
        {"blk.1.attn_q.weight", {32, 1}, 2u, 18u, 16u},
        {"blk.1.attn_q.bias", {16}, 0u, 16u * 4u, 17u},
        {"blk.1.attn_k.bias", {16}, 0u, 16u * 4u, 18u},
        {"blk.1.attn_v.bias", {16}, 0u, 16u * 4u, 19u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 20u},
        {"output.weight", {32, 2}, 1u, 32u * 2u * 2u, 21u},
    };
    write_bytes(source_path, build_synthetic_gguf("qwen2", 32u, kvs, specs));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "qwen2-7b-test", manifest, err));
    CHECK(err.empty());
    CHECK(manifest.architecture == "qwen2");
    CHECK(manifest.block_count == 2u);
    CHECK(manifest.context_length == 32768u);
    CHECK(manifest.embedding_length == 3584u);
    CHECK(manifest.head_count == 28u);
    CHECK(manifest.head_count_kv == 4u);
    CHECK(manifest.sliding_window == 0u);
    CHECK(manifest.has_qkv_bias);
    CHECK(manifest.architecture_spec.has_value());
    CHECK(manifest.architecture_spec->id == gpumesh::ModelArchitecture::QWEN2);
    CHECK(manifest.architecture_spec->supports_qkv_bias);

    gpumesh::SyntheticGgufShardLoader loader;
    std::string first_shard;
    CHECK(loader.load_shard({"qwen2-7b-test", "1", 0u, 0u, gpumesh::StageRole::FIRST, ""},
                            manifest, source_path.string(), out_dir.string(), first_shard, err));
    CHECK(err.empty());
    verify_shard_tensors(first_shard, manifest, "qwen2", "qwen2.block_count", "FIRST",
                         0u, 0u,
                         {"token_embd.weight", "blk.0.attn_q.weight",
                          "blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias"});

    std::string last_shard;
    CHECK(loader.load_shard({"qwen2-7b-test", "1", 1u, 1u, gpumesh::StageRole::LAST, ""},
                            manifest, source_path.string(), out_dir.string(), last_shard, err));
    CHECK(err.empty());
    verify_shard_tensors(last_shard, manifest, "qwen2", "qwen2.block_count", "LAST",
                         1u, 1u,
                         {"blk.1.attn_q.weight",
                          "blk.1.attn_q.bias", "blk.1.attn_k.bias", "blk.1.attn_v.bias",
                          "output_norm.weight", "output.weight"});
}

void test_gemma2_stretch_and_unknown_rejection() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_arch_stretch_unknown";
    TempDirGuard guard(tmp_dir);
    const auto gemma_path = tmp_dir / "gemma2_1l.gguf";
    const auto unknown_path = tmp_dir / "unknown_1l.gguf";
    const auto out_dir = tmp_dir / "shards";

    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 31u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 32u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 33u},
    };

    write_bytes(gemma_path, build_synthetic_gguf(
                                "gemma2", 32u,
                                {{"gemma2.block_count", 1u}, {"gemma2.attention.sliding_window", 4096u}},
                                specs));
    gpumesh::ModelManifest gemma_manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(gemma_path.string(), "gemma2-stretch", gemma_manifest, err));
    CHECK(err.empty());
    CHECK(gemma_manifest.architecture == "gemma2");
    CHECK(gemma_manifest.sliding_window == 4096u);
    CHECK(gemma_manifest.architecture_spec.has_value());
    CHECK(gemma_manifest.architecture_spec->stretch_only);
    CHECK(!gemma_manifest.architecture_spec->supported_for_execution);

    // Stretch-only architecture is rejected by SyntheticGgufShardLoader.
    gpumesh::SyntheticGgufShardLoader loader;
    std::string shard_path;
    CHECK(!loader.load_shard({"gemma2-stretch", "1", 0u, 0u, gpumesh::StageRole::SINGLE, ""},
                             gemma_manifest, gemma_path.string(), out_dir.string(), shard_path, err));
    CHECK(!err.empty());
    CHECK(shard_path.empty());

    // Unknown architecture must fail manifest inspection cleanly.
    write_bytes(unknown_path, build_synthetic_gguf("falcon", 32u, {}, specs));
    gpumesh::ModelManifest unknown_manifest;
    err.clear();
    CHECK(!gpumesh::inspect_gguf_header(unknown_path.string(), "unknown-arch", unknown_manifest, err));
    CHECK(!err.empty());
}

}  // namespace

int main() {
    test_registry_lookup_and_support();
    test_mistral_manifest_and_sharding();
    test_qwen2_qkv_bias_manifest_and_sharding();
    test_gemma2_stretch_and_unknown_rejection();

    if (g_failures != 0) {
        std::cerr << g_failures << " test check(s) failed.\n";
        return 1;
    }
    std::cout << "All architecture registry and multi-architecture GGUF unit tests passed.\n";
    return 0;
}
