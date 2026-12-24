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
#include <utility>
#include <vector>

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
    append_u32_le(buf, 8u);  // STRING
    append_gguf_string(buf, v);
}

void append_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 4u);  // UINT32
    append_u32_le(buf, v);
}

struct SyntheticTensorSpec {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ggml_type;
    uint64_t size_bytes;
    uint8_t fill_seed;
};

std::vector<uint8_t> make_pattern(uint64_t size, uint8_t seed) {
    std::vector<uint8_t> data(static_cast<size_t>(size));
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<uint8_t>((static_cast<uint32_t>(seed) * 41u +
                                        static_cast<uint32_t>(i) * 17u) & 0xffu);
    }
    return data;
}

std::vector<uint8_t> build_synthetic_gguf(
    uint32_t block_count,
    uint32_t alignment,
    const std::vector<SyntheticTensorSpec>& tensors,
    const std::string& architecture = "llama",
    const std::vector<std::pair<std::string, uint32_t>>& extra_u32_kvs = {}) {
    std::vector<uint8_t> buf;
    append_u32_le(buf, 0x46554747u);  // "GGUF"
    append_u32_le(buf, 3u);           // version 3
    append_u64_le(buf, static_cast<uint64_t>(tensors.size()));
    append_u64_le(buf, static_cast<uint64_t>(3u + extra_u32_kvs.size()));

    append_kv_string(buf, "general.architecture", architecture);
    append_kv_u32(buf, "general.alignment", alignment);
    append_kv_u32(buf, architecture + ".block_count", block_count);
    for (const auto& extra : extra_u32_kvs) {
        append_kv_u32(buf, extra.first, extra.second);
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

void verify_shard(const std::string& shard_path,
                  const gpumesh::ModelManifest& canonical,
                  const std::string& expected_role,
                  uint32_t expected_start,
                  uint32_t expected_end,
                  bool expected_tied,
                  const std::set<std::string>& expected_names,
                  const std::string& expected_arch = "llama",
                  uint32_t expected_kv_count = 8u) {
    ParsedShardGguf parsed;
    CHECK(parse_shard_gguf(shard_path, parsed));
    CHECK(parsed.magic == 0x46554747u);
    CHECK(parsed.version == 3u);
    CHECK(parsed.kv_count == expected_kv_count);
    CHECK(parsed.data_section_offset % 32u == 0u);

    CHECK(parsed.str_kvs.at("general.architecture") == expected_arch);
    CHECK(parsed.u32_kvs.at("general.alignment") == 32u);
    CHECK(parsed.u32_kvs.at(expected_arch + ".block_count") == (expected_end - expected_start + 1u));
    CHECK(parsed.str_kvs.at("gpumesh.stage_role") == expected_role);
    CHECK(parsed.u32_kvs.at("gpumesh.start_layer") == expected_start);
    CHECK(parsed.u32_kvs.at("gpumesh.end_layer") == expected_end);
    CHECK(parsed.u32_kvs.at("gpumesh.shard_end_layer") == (expected_end - expected_start));
    CHECK(parsed.bool_kvs.at("gpumesh.tied_embeddings") == expected_tied);

    std::map<std::string, const gpumesh::ManifestTensorEntry*> canonical_by_local_name;
    for (const auto& entry : canonical.tensors) {
        canonical_by_local_name[localize_tensor_name(entry.name, expected_start)] = &entry;
    }

    CHECK(parsed.tensors.size() == expected_names.size());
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
    std::set<std::string> expected_local_names;
    for (const auto& n : expected_names) {
        expected_local_names.insert(localize_tensor_name(n, expected_start));
    }
    CHECK(actual_names == expected_local_names);
}

void test_untied_four_layer_sharding() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_synthetic_gguf_loader_untied";
    TempDirGuard guard(tmp_dir);

    const auto source_path = tmp_dir / "canonical_4layer.gguf";
    const auto out_dir = tmp_dir / "shards";

    std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 4}, 1u, 32u * 4u * 2u, 1u},  // F16
    };
    uint8_t seed = 10u;
    for (uint32_t l = 0; l < 4u; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        // Intentionally use non-32-byte-multiple sizes to exercise alignment padding.
        specs.push_back({prefix + "attn_q.weight", {32, 2}, 2u, 18u * 2u, seed++});   // Q4_0 (36B)
        specs.push_back({prefix + "attn_k.weight", {32, 2}, 8u, 34u * 2u, seed++});   // Q8_0 (68B)
        specs.push_back({prefix + "attn_norm.weight", {16}, 0u, 16u * 4u, seed++});   // F32  (64B)
        specs.push_back({prefix + "ffn_gate.weight", {256, 1}, 12u, 144u, seed++});   // Q4_K (144B)
    }
    specs.push_back({"output_norm.weight", {16}, 30u, 16u * 2u, 90u});  // BF16 (32B)
    specs.push_back({"output.weight", {32, 4}, 1u, 32u * 4u * 2u, 91u});  // F16

    write_bytes(source_path, build_synthetic_gguf(4u, 32u, specs));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "llama3-4l-untied", manifest, err));
    CHECK(err.empty());
    CHECK(!manifest.tied_embeddings);
    CHECK(manifest.layers.size() == 4u);

    auto add_layer_names = [](std::set<std::string>& s, uint32_t start, uint32_t end) {
        for (uint32_t l = start; l <= end; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            s.insert(p + "attn_q.weight");
            s.insert(p + "attn_k.weight");
            s.insert(p + "attn_norm.weight");
            s.insert(p + "ffn_gate.weight");
        }
    };

    gpumesh::SyntheticGgufShardLoader loader;

    // 1. FIRST (0..1)
    {
        gpumesh::ShardAssignment a{"llama3-4l-untied", "1", 0u, 1u, gpumesh::StageRole::FIRST, ""};
        std::string shard_path;
        CHECK(loader.load_shard(a, manifest, source_path.string(), out_dir.string(), shard_path, err));
        CHECK(err.empty());
        std::set<std::string> expected{"token_embd.weight"};
        add_layer_names(expected, 0u, 1u);
        verify_shard(shard_path, manifest, "FIRST", 0u, 1u, false, expected);
    }

    // 2. MIDDLE (2..2)
    {
        gpumesh::ShardAssignment a{"llama3-4l-untied", "1", 2u, 2u, gpumesh::StageRole::MIDDLE, ""};
        std::string shard_path;
        CHECK(loader.load_shard(a, manifest, source_path.string(), out_dir.string(), shard_path, err));
        CHECK(err.empty());
        std::set<std::string> expected;
        add_layer_names(expected, 2u, 2u);
        verify_shard(shard_path, manifest, "MIDDLE", 2u, 2u, false, expected);
    }

    // 3. LAST (3..3)
    {
        gpumesh::ShardAssignment a{"llama3-4l-untied", "1", 3u, 3u, gpumesh::StageRole::LAST, ""};
        std::string shard_path;
        CHECK(loader.load_shard(a, manifest, source_path.string(), out_dir.string(), shard_path, err));
        CHECK(err.empty());
        std::set<std::string> expected{"output_norm.weight", "output.weight"};
        add_layer_names(expected, 3u, 3u);
        verify_shard(shard_path, manifest, "LAST", 3u, 3u, false, expected);
    }

    // 4. SINGLE (0..3)
    {
        gpumesh::ShardAssignment a{"llama3-4l-untied", "1", 0u, 3u, gpumesh::StageRole::SINGLE, ""};
        std::string shard_path;
        CHECK(loader.load_shard(a, manifest, source_path.string(), out_dir.string(), shard_path, err));
        CHECK(err.empty());
        std::set<std::string> expected{"token_embd.weight", "output_norm.weight", "output.weight"};
        add_layer_names(expected, 0u, 3u);
        verify_shard(shard_path, manifest, "SINGLE", 0u, 3u, false, expected);
    }

    // 5. Invalid range must fail cleanly.
    {
        gpumesh::ShardAssignment bad{"llama3-4l-untied", "1", 3u, 1u, gpumesh::StageRole::MIDDLE, ""};
        std::string shard_path;
        CHECK(!loader.load_shard(bad, manifest, source_path.string(), out_dir.string(), shard_path, err));
        CHECK(!err.empty());
        CHECK(shard_path.empty());
    }
}

void test_tied_last_shard_includes_token_embd() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_synthetic_gguf_loader_tied";
    TempDirGuard guard(tmp_dir);

    const auto source_path = tmp_dir / "canonical_2layer_tied.gguf";
    const auto out_dir = tmp_dir / "shards";

    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 5u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 6u},
        {"blk.1.attn_q.weight", {32, 1}, 2u, 18u, 7u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 8u},
    };
    write_bytes(source_path, build_synthetic_gguf(2u, 32u, specs));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "llama3-2l-tied", manifest, err));
    CHECK(err.empty());
    CHECK(manifest.tied_embeddings);

    gpumesh::SyntheticGgufShardLoader loader;
    gpumesh::ShardAssignment last_a{"llama3-2l-tied", "1", 1u, 1u, gpumesh::StageRole::LAST, ""};
    std::string shard_path;
    CHECK(loader.load_shard(last_a, manifest, source_path.string(), out_dir.string(), shard_path, err));
    CHECK(err.empty());

    const std::set<std::string> expected{"token_embd.weight", "blk.1.attn_q.weight", "output_norm.weight"};
    verify_shard(shard_path, manifest, "LAST", 1u, 1u, true, expected);
}

void test_rope_freqs_included_in_all_stages() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_synthetic_gguf_loader_rope";
    TempDirGuard guard(tmp_dir);

    const auto source_path = tmp_dir / "canonical_3layer_rope.gguf";
    const auto out_dir = tmp_dir / "shards";

    std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 1u},
        {"rope_freqs.weight", {16}, 0u, 16u * 4u, 2u},
    };
    uint8_t seed = 20u;
    for (uint32_t l = 0; l < 3u; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        specs.push_back({p + "attn_q.weight", {32, 1}, 2u, 18u, seed++});
    }
    specs.push_back({"output_norm.weight", {16}, 0u, 16u * 4u, 50u});
    specs.push_back({"output.weight", {32, 2}, 1u, 32u * 2u * 2u, 51u});

    write_bytes(source_path, build_synthetic_gguf(3u, 32u, specs));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "llama3-3l-rope", manifest, err));
    CHECK(err.empty());

    gpumesh::SyntheticGgufShardLoader loader;
    std::string shard_path;

    CHECK(loader.load_shard({"llama3-3l-rope", "1", 0u, 0u, gpumesh::StageRole::FIRST, ""},
                            manifest, source_path.string(), out_dir.string(), shard_path, err));
    verify_shard(shard_path, manifest, "FIRST", 0u, 0u, false,
                 {"token_embd.weight", "rope_freqs.weight", "blk.0.attn_q.weight"});

    CHECK(loader.load_shard({"llama3-3l-rope", "1", 1u, 1u, gpumesh::StageRole::MIDDLE, ""},
                            manifest, source_path.string(), out_dir.string(), shard_path, err));
    verify_shard(shard_path, manifest, "MIDDLE", 1u, 1u, false,
                 {"rope_freqs.weight", "blk.1.attn_q.weight"});

    CHECK(loader.load_shard({"llama3-3l-rope", "1", 2u, 2u, gpumesh::StageRole::LAST, ""},
                            manifest, source_path.string(), out_dir.string(), shard_path, err));
    verify_shard(shard_path, manifest, "LAST", 2u, 2u, false,
                 {"rope_freqs.weight", "blk.2.attn_q.weight", "output_norm.weight", "output.weight"});
}

void test_mistral_sliding_window_sharding() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_synthetic_gguf_loader_mistral";
    TempDirGuard guard(tmp_dir);
    const auto source_path = tmp_dir / "mistral_2l.gguf";
    const auto out_dir = tmp_dir / "shards";
    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 1u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 2u},
        {"blk.0.attn_k.weight", {32, 1}, 2u, 18u, 3u},
        {"blk.1.attn_q.weight", {32, 1}, 2u, 18u, 4u},
        {"blk.1.attn_k.weight", {32, 1}, 2u, 18u, 5u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 6u},
        {"output.weight", {32, 2}, 1u, 32u * 2u * 2u, 7u},
    };
    write_bytes(source_path, build_synthetic_gguf(
                               2u, 32u, specs, "mistral",
                               {{"mistral.attention.sliding_window", 4096u}}));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "mistral-2l-test", manifest, err));
    CHECK(err.empty());
    CHECK(manifest.architecture == "mistral");
    CHECK(manifest.sliding_window == 4096u);

    gpumesh::SyntheticGgufShardLoader loader;
    std::string shard_path;
    CHECK(loader.load_shard({"mistral-2l-test", "1", 0u, 0u, gpumesh::StageRole::FIRST, ""},
                            manifest, source_path.string(), out_dir.string(), shard_path, err));
    CHECK(err.empty());
    verify_shard(shard_path, manifest, "FIRST", 0u, 0u, false,
                 {"token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight"},
                 "mistral", 9u);
    ParsedShardGguf parsed_first;
    CHECK(parse_shard_gguf(shard_path, parsed_first));
    CHECK(parsed_first.u32_kvs.at("mistral.attention.sliding_window") == 4096u);

    CHECK(loader.load_shard({"mistral-2l-test", "1", 1u, 1u, gpumesh::StageRole::LAST, ""},
                            manifest, source_path.string(), out_dir.string(), shard_path, err));
    CHECK(err.empty());
    verify_shard(shard_path, manifest, "LAST", 1u, 1u, false,
                 {"blk.1.attn_q.weight", "blk.1.attn_k.weight",
                  "output_norm.weight", "output.weight"},
                 "mistral", 9u);
}

void test_qwen2_qkv_bias_sharding() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_synthetic_gguf_loader_qwen2";
    TempDirGuard guard(tmp_dir);
    const auto source_path = tmp_dir / "qwen2_2l.gguf";
    const auto out_dir = tmp_dir / "shards";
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
    write_bytes(source_path, build_synthetic_gguf(2u, 32u, specs, "qwen2"));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "qwen2-2l-test", manifest, err));
    CHECK(err.empty());
    CHECK(manifest.architecture == "qwen2");
    CHECK(manifest.has_qkv_bias);

    gpumesh::SyntheticGgufShardLoader loader;
    std::string shard_path;
    CHECK(loader.load_shard({"qwen2-2l-test", "1", 0u, 0u, gpumesh::StageRole::FIRST, ""},
                            manifest, source_path.string(), out_dir.string(), shard_path, err));
    CHECK(err.empty());
    verify_shard(shard_path, manifest, "FIRST", 0u, 0u, false,
                 {"token_embd.weight", "blk.0.attn_q.weight",
                  "blk.0.attn_q.bias", "blk.0.attn_k.bias", "blk.0.attn_v.bias"},
                 "qwen2", 8u);

    CHECK(loader.load_shard({"qwen2-2l-test", "1", 1u, 1u, gpumesh::StageRole::LAST, ""},
                            manifest, source_path.string(), out_dir.string(), shard_path, err));
    CHECK(err.empty());
    verify_shard(shard_path, manifest, "LAST", 1u, 1u, false,
                 {"blk.1.attn_q.weight",
                  "blk.1.attn_q.bias", "blk.1.attn_k.bias", "blk.1.attn_v.bias",
                  "output_norm.weight", "output.weight"},
                 "qwen2", 8u);
}

void test_gemma2_stretch_rejected() {
    const auto tmp_dir =
        std::filesystem::temp_directory_path() / "gpumesh_test_synthetic_gguf_loader_gemma2";
    TempDirGuard guard(tmp_dir);
    const auto source_path = tmp_dir / "gemma2_1l.gguf";
    const auto out_dir = tmp_dir / "shards";
    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 31u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 32u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 33u},
    };
    write_bytes(source_path, build_synthetic_gguf(
                               1u, 32u, specs, "gemma2",
                               {{"gemma2.attention.sliding_window", 4096u}}));

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(source_path.string(), "gemma2-1l-test", manifest, err));
    CHECK(err.empty());
    CHECK(manifest.architecture == "gemma2");
    CHECK(manifest.sliding_window == 4096u);
    CHECK(manifest.architecture_spec.has_value());
    CHECK(manifest.architecture_spec->stretch_only);

    gpumesh::SyntheticGgufShardLoader loader;
    std::string shard_path;
    err.clear();
    CHECK(!loader.load_shard({"gemma2-1l-test", "1", 0u, 0u, gpumesh::StageRole::SINGLE, ""},
                             manifest, source_path.string(), out_dir.string(), shard_path, err));
    CHECK(!err.empty());
    CHECK(shard_path.empty());
}

}  // namespace

int main() {
    test_untied_four_layer_sharding();
    test_tied_last_shard_includes_token_embd();
    test_rope_freqs_included_in_all_stages();
    test_mistral_sliding_window_sharding();
    test_qwen2_qkv_bias_sharding();
    test_gemma2_stretch_rejected();

    if (g_failures != 0) {
        std::cerr << g_failures << " test check(s) failed.\n";
        return 1;
    }
    std::cout << "All synthetic GGUF shard loader unit tests passed.\n";
    return 0;
}
