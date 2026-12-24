#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "gpumesh/gguf_manifest.hpp"
#include "gpumesh/sha256.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct TempFileGuard {
    std::filesystem::path path;
    explicit TempFileGuard(std::filesystem::path p) : path(std::move(p)) {}
    ~TempFileGuard() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

void append_u8(std::vector<uint8_t>& buf, uint8_t v) {
    buf.push_back(v);
}

void append_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xffu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xffu));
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
    append_u32_le(buf, 8u);  // STRING
    append_gguf_string(buf, v);
}

void append_kv_u32(std::vector<uint8_t>& buf, const std::string& k, uint32_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 4u);  // UINT32
    append_u32_le(buf, v);
}

void append_kv_u8(std::vector<uint8_t>& buf, const std::string& k, uint8_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 0u);  // UINT8
    append_u8(buf, v);
}

void append_kv_i8(std::vector<uint8_t>& buf, const std::string& k, int8_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 1u);  // INT8
    append_u8(buf, static_cast<uint8_t>(v));
}

void append_kv_u16(std::vector<uint8_t>& buf, const std::string& k, uint16_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 2u);  // UINT16
    append_u16_le(buf, v);
}

void append_kv_i16(std::vector<uint8_t>& buf, const std::string& k, int16_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 3u);  // INT16
    append_u16_le(buf, static_cast<uint16_t>(v));
}

void append_kv_i32(std::vector<uint8_t>& buf, const std::string& k, int32_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 5u);  // INT32
    append_u32_le(buf, static_cast<uint32_t>(v));
}

void append_kv_f32(std::vector<uint8_t>& buf, const std::string& k, uint32_t bits) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 6u);  // FLOAT32
    append_u32_le(buf, bits);
}

void append_kv_bool(std::vector<uint8_t>& buf, const std::string& k, bool v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 7u);  // BOOL
    append_u8(buf, v ? 1u : 0u);
}

void append_kv_u64(std::vector<uint8_t>& buf, const std::string& k, uint64_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 10u);  // UINT64
    append_u64_le(buf, v);
}

void append_kv_i64(std::vector<uint8_t>& buf, const std::string& k, int64_t v) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 11u);  // INT64
    append_u64_le(buf, static_cast<uint64_t>(v));
}

void append_kv_f64(std::vector<uint8_t>& buf, const std::string& k, uint64_t bits) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 12u);  // FLOAT64
    append_u64_le(buf, bits);
}

void append_kv_string_array(std::vector<uint8_t>& buf,
                            const std::string& k,
                            const std::vector<std::string>& items) {
    append_gguf_string(buf, k);
    append_u32_le(buf, 9u);  // ARRAY
    append_u32_le(buf, 8u);  // STRING element
    append_u64_le(buf, static_cast<uint64_t>(items.size()));
    for (const auto& item : items) {
        append_gguf_string(buf, item);
    }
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
        data[i] = static_cast<uint8_t>((static_cast<uint32_t>(seed) * 37u +
                                        static_cast<uint32_t>(i) * 13u) & 0xffu);
    }
    return data;
}

std::vector<uint8_t> build_synthetic_gguf(const std::string& architecture,
                                          uint32_t alignment,
                                          const std::vector<SyntheticTensorSpec>& tensors,
                                          bool include_all_kv_types,
                                          uint64_t& out_data_section_offset,
                                          std::vector<uint64_t>& out_rel_offsets,
                                          std::vector<std::string>& out_tensor_sha256) {
    std::vector<uint8_t> buf;
    append_u32_le(buf, 0x46554747u);  // "GGUF"
    append_u32_le(buf, 3u);           // version 3
    append_u64_le(buf, static_cast<uint64_t>(tensors.size()));

    const uint64_t kv_count = include_all_kv_types ? 14u : 2u;
    append_u64_le(buf, kv_count);

    append_kv_string(buf, "general.architecture", architecture);
    append_kv_u32(buf, "general.alignment", alignment);

    if (include_all_kv_types) {
        append_kv_u32(buf, "llama.block_count", 2u);
        append_kv_u8(buf, "test.u8", 7u);
        append_kv_i8(buf, "test.i8", -3);
        append_kv_u16(buf, "test.u16", 513u);
        append_kv_i16(buf, "test.i16", -1025);
        append_kv_i32(buf, "test.i32", -42);
        append_kv_f32(buf, "test.f32", 0x3f800000u);  // 1.0f
        append_kv_bool(buf, "test.bool", true);
        append_kv_u64(buf, "test.u64", 1234567890123ULL);
        append_kv_i64(buf, "test.i64", -9876543210LL);
        append_kv_f64(buf, "test.f64", 0x4000000000000000ULL);  // 2.0
        append_kv_string_array(buf, "test.tokens", {"<bos>", "hello", "world"});
    }

    out_rel_offsets.clear();
    out_tensor_sha256.clear();
    uint64_t rel_cursor = 0;

    for (const auto& t : tensors) {
        append_gguf_string(buf, t.name);
        append_u32_le(buf, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) {
            append_u64_le(buf, d);
        }
        append_u32_le(buf, t.ggml_type);
        append_u64_le(buf, rel_cursor);
        out_rel_offsets.push_back(rel_cursor);

        // Add alignment padding between tensors inside the data section.
        const uint64_t next = rel_cursor + t.size_bytes;
        const uint64_t rem = (alignment > 0) ? (next % alignment) : 0;
        rel_cursor = (rem == 0) ? next : (next + (alignment - rem));
    }

    const uint64_t header_end = static_cast<uint64_t>(buf.size());
    const uint64_t rem = (alignment > 0) ? (header_end % alignment) : 0;
    const uint64_t data_offset = (rem == 0) ? header_end : (header_end + (alignment - rem));
    buf.resize(static_cast<size_t>(data_offset), 0u);
    out_data_section_offset = data_offset;

    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto payload = make_pattern(tensors[i].size_bytes, tensors[i].fill_seed);
        out_tensor_sha256.push_back(gpumesh::sha256_hex(payload.data(), payload.size()));
        const uint64_t abs_off = data_offset + out_rel_offsets[i];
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

void test_sha256_nist_vectors() {
    CHECK(gpumesh::sha256_hex("") ==
          "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");

    CHECK(gpumesh::sha256_hex("abc") ==
          "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const std::string multi_block_448 =
        "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    CHECK(gpumesh::sha256_hex(multi_block_448) ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    const std::string multi_block_896 =
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
        "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    CHECK(gpumesh::sha256_hex(multi_block_896) ==
          "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");

    // Verify incremental streaming produces identical digest and finalize is idempotent.
    gpumesh::Sha256 hasher;
    for (char ch : multi_block_896) {
        const auto b = static_cast<uint8_t>(ch);
        hasher.update(&b, 1u);
    }
    const std::string first = hasher.finalize_hex();
    const std::string second = hasher.finalize_hex();
    CHECK(first == "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
    CHECK(second == first);
}

void test_untied_llama_manifest() {
    const auto tmp_path = std::filesystem::temp_directory_path() / "gpumesh_test_untied_llama.gguf";
    TempFileGuard guard(tmp_path);

    // Intentionally include unsorted layer tensor names and multiple GGML quantization types.
    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 4}, 1u, 32u * 4u * 2u, 1u},      // F16
        {"blk.0.attn_q.weight", {32, 2}, 2u, 18u * 2u, 2u},         // Q4_0
        {"blk.0.attn_k.weight", {32, 2}, 8u, 34u * 2u, 3u},         // Q8_0
        {"blk.0.attn_norm.weight", {16}, 0u, 16u * 4u, 4u},         // F32
        {"blk.1.ffn_gate.weight", {256, 1}, 12u, 144u, 5u},         // Q4_K
        {"blk.1.ffn_down.weight", {256, 1}, 14u, 210u, 6u},         // Q6_K
        {"output_norm.weight", {16}, 30u, 16u * 2u, 7u},            // BF16
        {"output.weight", {32, 4}, 1u, 32u * 4u * 2u, 8u},          // F16
    };

    uint64_t expected_data_offset = 0;
    std::vector<uint64_t> expected_rel_offsets;
    std::vector<std::string> expected_tensor_sha;
    const auto bytes = build_synthetic_gguf(
        "llama", 32u, specs, true,
        expected_data_offset, expected_rel_offsets, expected_tensor_sha);
    write_bytes(tmp_path, bytes);

    gpumesh::ModelManifest pass1;
    std::string err;
    CHECK(gpumesh::inspect_gguf_header(tmp_path.string(), "llama3-unit-untied", pass1, err));
    CHECK(err.empty());
    CHECK(pass1.model_id == "llama3-unit-untied");
    CHECK(pass1.architecture == "llama");
    CHECK(pass1.format == "GGUF");
    CHECK(pass1.gguf_version == 3u);
    CHECK(pass1.alignment == 32u);
    CHECK(pass1.tensor_data_offset == expected_data_offset);
    CHECK(!pass1.tied_embeddings);
    CHECK(pass1.artifact_filename == "gpumesh_test_untied_llama.gguf");
    CHECK(pass1.artifact_size_bytes == static_cast<uint64_t>(bytes.size()));
    CHECK(pass1.global_tensors.size() == 3u);
    CHECK(pass1.global_tensors.at("token_embd.weight").role == "FIRST");
    CHECK(pass1.global_tensors.at("output_norm.weight").role == "LAST");
    CHECK(pass1.global_tensors.at("output.weight").role == "LAST");

    gpumesh::ModelManifest manifest;
    CHECK(gpumesh::generate_gguf_manifest(tmp_path.string(), "llama3-unit-untied", manifest, err));
    CHECK(err.empty());

    const std::string expected_file_sha = gpumesh::sha256_hex(bytes.data(), bytes.size());
    CHECK(manifest.artifact_sha256 == expected_file_sha);

    std::string file_err;
    CHECK(gpumesh::sha256_file_hex(tmp_path.string(), file_err) == expected_file_sha);
    CHECK(file_err.empty());

    CHECK(manifest.tensors.size() == specs.size());
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& t = manifest.tensors[i];
        CHECK(t.name == specs[i].name);
        CHECK(t.offset == expected_rel_offsets[i]);
        CHECK(t.absolute_offset == expected_data_offset + expected_rel_offsets[i]);
        CHECK(t.size_bytes == specs[i].size_bytes);
        CHECK(t.sha256 == expected_tensor_sha[i]);

        const std::string range_sha = gpumesh::sha256_file_range_hex(
            tmp_path.string(), t.absolute_offset, t.size_bytes, file_err);
        CHECK(file_err.empty());
        CHECK(range_sha == expected_tensor_sha[i]);
    }

    CHECK(manifest.global_tensors.at("token_embd.weight").sha256 == expected_tensor_sha[0]);
    CHECK(manifest.global_tensors.at("output_norm.weight").sha256 == expected_tensor_sha[6]);
    CHECK(manifest.global_tensors.at("output.weight").sha256 == expected_tensor_sha[7]);

    // Verify canonical per-layer digest formula: sorted "<name>:<sha256>\n"
    CHECK(manifest.layers.size() == 2u);
    CHECK(manifest.layers[0].layer == 0);
    CHECK(manifest.layers[0].tensor_names.size() == 3u);
    CHECK(manifest.layers[0].tensor_names[0] == "blk.0.attn_k.weight");
    CHECK(manifest.layers[0].tensor_names[1] == "blk.0.attn_norm.weight");
    CHECK(manifest.layers[0].tensor_names[2] == "blk.0.attn_q.weight");
    CHECK(manifest.layers[0].size_bytes == specs[1].size_bytes + specs[2].size_bytes + specs[3].size_bytes);
    const std::string expected_layer0_input =
        "blk.0.attn_k.weight:" + expected_tensor_sha[2] + "\n" +
        "blk.0.attn_norm.weight:" + expected_tensor_sha[3] + "\n" +
        "blk.0.attn_q.weight:" + expected_tensor_sha[1] + "\n";
    CHECK(manifest.layers[0].sha256 == gpumesh::sha256_hex(expected_layer0_input));

    CHECK(manifest.layers[1].layer == 1);
    CHECK(manifest.layers[1].tensor_names.size() == 2u);
    CHECK(manifest.layers[1].tensor_names[0] == "blk.1.ffn_down.weight");
    CHECK(manifest.layers[1].tensor_names[1] == "blk.1.ffn_gate.weight");
    CHECK(manifest.layers[1].size_bytes == specs[4].size_bytes + specs[5].size_bytes);
    const std::string expected_layer1_input =
        "blk.1.ffn_down.weight:" + expected_tensor_sha[5] + "\n" +
        "blk.1.ffn_gate.weight:" + expected_tensor_sha[4] + "\n";
    CHECK(manifest.layers[1].sha256 == gpumesh::sha256_hex(expected_layer1_input));

    // Out-of-bounds range must fail cleanly.
    const std::string bad_range = gpumesh::sha256_file_range_hex(
        tmp_path.string(), static_cast<uint64_t>(bytes.size()), 1u, file_err);
    CHECK(bad_range.empty());
    CHECK(!file_err.empty());

    // Verify JSON structure against manifest.schema.json requirements.
    const std::string json = gpumesh::serialize_manifest_json(manifest);
    CHECK(json.find("\"model_id\": \"llama3-unit-untied\"") != std::string::npos);
    CHECK(json.find("\"architecture\": \"llama\"") != std::string::npos);
    CHECK(json.find("\"format\": \"GGUF\"") != std::string::npos);
    CHECK(json.find("\"version\": \"1.0.0\"") != std::string::npos);
    CHECK(json.find("\"tied_embeddings\": false") != std::string::npos);
    CHECK(json.find("\"data_section_offset\": " + std::to_string(expected_data_offset)) != std::string::npos);
    CHECK(json.find("\"output.weight\": {") != std::string::npos);
    CHECK(json.find("\"layer\": null") != std::string::npos);
    CHECK(json.find("\"role\"") == std::string::npos);
    CHECK(json.find(manifest.layers[0].sha256) != std::string::npos);
}

void test_tied_llama_manifest() {
    const auto tmp_path = std::filesystem::temp_directory_path() / "gpumesh_test_tied_llama.gguf";
    TempFileGuard guard(tmp_path);

    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 11u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 12u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 13u},
    };

    uint64_t data_offset = 0;
    std::vector<uint64_t> rel_offsets;
    std::vector<std::string> tensor_sha;
    const auto bytes = build_synthetic_gguf(
        "llama", 32u, specs, false, data_offset, rel_offsets, tensor_sha);
    write_bytes(tmp_path, bytes);

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(gpumesh::generate_gguf_manifest(tmp_path.string(), "llama3-unit-tied", manifest, err));
    CHECK(err.empty());
    CHECK(manifest.tied_embeddings);
    CHECK(manifest.global_tensors.size() == 2u);
    CHECK(manifest.global_tensors.find("output.weight") == manifest.global_tensors.end());

    const std::string json = gpumesh::serialize_manifest_json(manifest);
    CHECK(json.find("\"tied_embeddings\": true") != std::string::npos);
    CHECK(json.find("\"output.weight\"") == std::string::npos);
}

void test_rejects_unsupported_architecture() {
    const auto tmp_path = std::filesystem::temp_directory_path() / "gpumesh_test_falcon.gguf";
    TempFileGuard guard(tmp_path);

    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 21u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 22u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 23u},
    };

    uint64_t data_offset = 0;
    std::vector<uint64_t> rel_offsets;
    std::vector<std::string> tensor_sha;
    const auto bytes = build_synthetic_gguf(
        "falcon", 32u, specs, false, data_offset, rel_offsets, tensor_sha);
    write_bytes(tmp_path, bytes);

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(!gpumesh::inspect_gguf_header(tmp_path.string(), "falcon-bad", manifest, err));
    CHECK(!err.empty());

    err.clear();
    CHECK(!gpumesh::generate_gguf_manifest(tmp_path.string(), "falcon-bad", manifest, err));
    CHECK(!err.empty());
}

void test_rejects_invalid_alignment() {
    const auto tmp_path = std::filesystem::temp_directory_path() / "gpumesh_test_bad_align.gguf";
    TempFileGuard guard(tmp_path);

    const std::vector<SyntheticTensorSpec> specs = {
        {"token_embd.weight", {32, 2}, 1u, 32u * 2u * 2u, 31u},
        {"blk.0.attn_q.weight", {32, 1}, 2u, 18u, 32u},
        {"output_norm.weight", {16}, 0u, 16u * 4u, 33u},
    };

    uint64_t data_offset = 0;
    std::vector<uint64_t> rel_offsets;
    std::vector<std::string> tensor_sha;
    const auto bytes = build_synthetic_gguf(
        "llama", 48u, specs, false, data_offset, rel_offsets, tensor_sha);
    write_bytes(tmp_path, bytes);

    gpumesh::ModelManifest manifest;
    std::string err;
    CHECK(!gpumesh::inspect_gguf_header(tmp_path.string(), "bad-align", manifest, err));
    CHECK(!err.empty());
}

}  // namespace

int main() {
    test_sha256_nist_vectors();
    test_untied_llama_manifest();
    test_tied_llama_manifest();
    test_rejects_unsupported_architecture();
    test_rejects_invalid_alignment();

    if (g_failures != 0) {
        std::cerr << g_failures << " test check(s) failed.\n";
        return 1;
    }
    std::cout << "All GGUF manifest and SHA-256 unit tests passed.\n";
    return 0;
}
