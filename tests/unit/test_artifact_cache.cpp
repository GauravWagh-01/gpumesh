#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "gpumesh/artifact_cache.hpp"
#include "gpumesh/sha256.hpp"

namespace {

namespace fs = std::filesystem;

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

class TempDirGuard {
public:
    explicit TempDirGuard(const std::string& tag) {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = fs::temp_directory_path() /
                ("gpumesh_artifact_cache_test_" + tag + "_" + std::to_string(stamp));
        std::error_code ec;
        fs::remove_all(path_, ec);
        fs::create_directories(path_, ec);
    }

    ~TempDirGuard() {
        std::error_code ec;
        fs::remove_all(path_, ec);
    }

    TempDirGuard(const TempDirGuard&) = delete;
    TempDirGuard& operator=(const TempDirGuard&) = delete;
    TempDirGuard(TempDirGuard&&) = delete;
    TempDirGuard& operator=(TempDirGuard&&) = delete;

    [[nodiscard]] const fs::path& path() const noexcept { return path_; }
    [[nodiscard]] std::string string() const { return path_.string(); }

private:
    fs::path path_{};
};

std::vector<uint8_t> read_all_bytes(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return {};
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(ifs),
                                std::istreambuf_iterator<char>());
}

std::string read_all_text(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) {
        return {};
    }
    return std::string(std::istreambuf_iterator<char>(ifs),
                       std::istreambuf_iterator<char>());
}

bool has_tmp_files(const fs::path& dir) {
    std::error_code ec;
    if (!fs::is_directory(dir, ec) || ec) {
        return false;
    }
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        if (ec) {
            return false;
        }
        const std::string name = entry.path().filename().string();
        if (name.size() >= 4u && name.compare(name.size() - 4u, 4u, ".tmp") == 0) {
            return true;
        }
    }
    return false;
}

std::string make_wrong_hex(const std::string& valid_hex) {
    std::string wrong = valid_hex;
    if (!wrong.empty()) {
        wrong[0] = (wrong[0] == '0') ? '1' : '0';
    }
    return wrong;
}

std::vector<uint8_t> make_pattern_bytes(uint8_t seed, std::size_t size) {
    std::vector<uint8_t> data(size);
    for (std::size_t i = 0; i < size; ++i) {
        data[i] = static_cast<uint8_t>((static_cast<unsigned int>(seed) + i * 31u) & 0xFFu);
    }
    return data;
}

void test_artifact_state_names() {
    using gpumesh::ArtifactState;
    using gpumesh::to_string;

    CHECK(std::strcmp(to_string(ArtifactState::REGISTERED), "REGISTERED") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::INSPECTING), "INSPECTING") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::MANIFEST_GENERATED), "MANIFEST_GENERATED") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::AVAILABLE), "AVAILABLE") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::DOWNLOADING), "DOWNLOADING") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::VERIFYING), "VERIFYING") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::CACHED), "CACHED") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::LOADING), "LOADING") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::READY), "READY") == 0);
    CHECK(std::strcmp(to_string(ArtifactState::FAILED), "FAILED") == 0);
}

void test_install_global_tensor_happy_path() {
    TempDirGuard tmp("global_ok");
    gpumesh::ArtifactCacheManager cache(tmp.string());

    const std::string model_id = "llama-3-8b-q4";
    const std::string tensor_name = "token_embd.weight";
    const std::vector<uint8_t> bytes = make_pattern_bytes(0x11, 256);
    const std::string expected_sha = gpumesh::sha256_hex(bytes.data(), bytes.size());

    CHECK(!cache.has_global_tensor(model_id, tensor_name));

    std::string err;
    CHECK(cache.install_global_tensor(model_id, tensor_name, bytes, expected_sha, err));
    CHECK(err.empty());
    CHECK(cache.has_global_tensor(model_id, tensor_name));

    const fs::path gdir = fs::path(cache.global_dir(model_id));
    const fs::path bin_path = gdir / (tensor_name + ".bin");
    const fs::path chk_path = gdir / "checksums.json";

    CHECK(fs::is_regular_file(bin_path));
    CHECK(read_all_bytes(bin_path) == bytes);
    CHECK(!has_tmp_files(gdir));

    CHECK(fs::is_regular_file(chk_path));
    const std::string chk_text = read_all_text(chk_path);
    CHECK(chk_text.find(tensor_name) != std::string::npos);
    CHECK(chk_text.find(expected_sha) != std::string::npos);

    // Installing a second global tensor keeps the first intact.
    const std::string second_name = "output_norm.weight";
    const std::vector<uint8_t> second_bytes = make_pattern_bytes(0x42, 64);
    const std::string second_sha = gpumesh::sha256_hex(second_bytes.data(), second_bytes.size());
    CHECK(cache.install_global_tensor(model_id, second_name, second_bytes, second_sha, err));
    CHECK(err.empty());
    CHECK(cache.has_global_tensor(model_id, tensor_name));
    CHECK(cache.has_global_tensor(model_id, second_name));
    CHECK(!has_tmp_files(gdir));
}

void test_install_global_tensor_tamper_rejection() {
    TempDirGuard tmp("global_tamper");
    gpumesh::ArtifactCacheManager cache(tmp.string());

    const std::string model_id = "llama-3-8b-q4";
    const std::string tensor_name = "output.weight";
    const std::vector<uint8_t> bytes = make_pattern_bytes(0x23, 128);
    const std::string actual_sha = gpumesh::sha256_hex(bytes.data(), bytes.size());
    const std::string wrong_sha = make_wrong_hex(actual_sha);

    std::string err;
    CHECK(!cache.install_global_tensor(model_id, tensor_name, bytes, wrong_sha, err));
    CHECK(!err.empty());
    CHECK(!cache.has_global_tensor(model_id, tensor_name));

    const fs::path gdir = fs::path(cache.global_dir(model_id));
    CHECK(!fs::exists(gdir / (tensor_name + ".bin")));
    CHECK(!has_tmp_files(gdir));
}

void test_install_layer_bundle_happy_path() {
    TempDirGuard tmp("layer_ok");
    gpumesh::ArtifactCacheManager cache(tmp.string());

    const std::string model_id = "llama-3-8b-q4";
    constexpr int32_t kLayer = 0;

    const std::vector<uint8_t> attn_k = make_pattern_bytes(0x05, 48);
    const std::vector<uint8_t> attn_q = make_pattern_bytes(0x19, 64);
    const std::vector<uint8_t> ffn_down = make_pattern_bytes(0x37, 80);

    const std::string h_k = gpumesh::sha256_hex(attn_k.data(), attn_k.size());
    const std::string h_q = gpumesh::sha256_hex(attn_q.data(), attn_q.size());
    const std::string h_d = gpumesh::sha256_hex(ffn_down.data(), ffn_down.size());

    // Provide tensors intentionally unsorted to verify canonical ordinal sorting.
    const std::vector<std::pair<std::string, std::vector<uint8_t>>> tensors = {
        {"blk.0.ffn_down.weight", ffn_down},
        {"blk.0.attn_q.weight", attn_q},
        {"blk.0.attn_k.weight", attn_k},
    };
    const std::vector<std::pair<std::string, std::string>> expected_hashes = {
        {"blk.0.ffn_down.weight", h_d},
        {"blk.0.attn_q.weight", h_q},
        {"blk.0.attn_k.weight", h_k},
    };

    const std::string layer_digest =
        gpumesh::ArtifactCacheManager::compute_layer_digest(expected_hashes);

    // Confirm canonical "<name>:<hex>\n" digest format sorted by tensor name.
    const std::string canonical =
        "blk.0.attn_k.weight:" + h_k + "\n" +
        "blk.0.attn_q.weight:" + h_q + "\n" +
        "blk.0.ffn_down.weight:" + h_d + "\n";
    CHECK(layer_digest == gpumesh::sha256_hex(canonical));

    CHECK(!cache.has_layer(model_id, kLayer));

    std::string err;
    CHECK(cache.install_layer_bundle(
        model_id, kLayer, tensors, expected_hashes, layer_digest, err));
    CHECK(err.empty());
    CHECK(cache.has_layer(model_id, kLayer));

    const fs::path ldir = fs::path(cache.layer_dir(model_id, kLayer));
    CHECK(fs::is_regular_file(ldir / "tensors.bin"));
    CHECK(fs::is_regular_file(ldir / "checksums.json"));
    CHECK(!has_tmp_files(ldir));

    // Verify tensors.bin contains concatenated bytes in sorted ordinal order.
    std::vector<uint8_t> expected_bin;
    expected_bin.insert(expected_bin.end(), attn_k.begin(), attn_k.end());
    expected_bin.insert(expected_bin.end(), attn_q.begin(), attn_q.end());
    expected_bin.insert(expected_bin.end(), ffn_down.begin(), ffn_down.end());
    CHECK(read_all_bytes(ldir / "tensors.bin") == expected_bin);

    CHECK(cache.verify_cached_layer(model_id, kLayer, layer_digest, err));
    CHECK(err.empty());
}

void test_install_layer_bundle_rejections() {
    TempDirGuard tmp("layer_reject");
    gpumesh::ArtifactCacheManager cache(tmp.string());

    const std::string model_id = "llama-3-8b-q4";
    const std::vector<uint8_t> t0 = make_pattern_bytes(0x0A, 32);
    const std::vector<uint8_t> t1 = make_pattern_bytes(0x0B, 40);
    const std::string h0 = gpumesh::sha256_hex(t0.data(), t0.size());
    const std::string h1 = gpumesh::sha256_hex(t1.data(), t1.size());

    const std::vector<std::pair<std::string, std::vector<uint8_t>>> tensors = {
        {"blk.1.attn_k.weight", t0},
        {"blk.1.attn_v.weight", t1},
    };

    // Case 1: Bad per-tensor hash.
    {
        const std::vector<std::pair<std::string, std::string>> bad_hashes = {
            {"blk.1.attn_k.weight", h0},
            {"blk.1.attn_v.weight", make_wrong_hex(h1)},
        };
        const std::string bad_digest =
            gpumesh::ArtifactCacheManager::compute_layer_digest(bad_hashes);

        std::string err;
        CHECK(!cache.install_layer_bundle(
            model_id, 1, tensors, bad_hashes, bad_digest, err));
        CHECK(!err.empty());
        CHECK(!cache.has_layer(model_id, 1));
        const fs::path ldir = fs::path(cache.layer_dir(model_id, 1));
        CHECK(!fs::exists(ldir / "tensors.bin"));
        CHECK(!fs::exists(ldir / "checksums.json"));
        CHECK(!has_tmp_files(ldir));
    }

    // Case 2: Valid per-tensor hashes, bad per-layer digest.
    {
        const std::vector<std::pair<std::string, std::string>> good_hashes = {
            {"blk.1.attn_k.weight", h0},
            {"blk.1.attn_v.weight", h1},
        };
        const std::string good_digest =
            gpumesh::ArtifactCacheManager::compute_layer_digest(good_hashes);
        const std::string wrong_layer_digest = make_wrong_hex(good_digest);

        std::string err;
        CHECK(!cache.install_layer_bundle(
            model_id, 1, tensors, good_hashes, wrong_layer_digest, err));
        CHECK(!err.empty());
        CHECK(!cache.has_layer(model_id, 1));
        const fs::path ldir = fs::path(cache.layer_dir(model_id, 1));
        CHECK(!fs::exists(ldir / "tensors.bin"));
        CHECK(!fs::exists(ldir / "checksums.json"));
        CHECK(!has_tmp_files(ldir));
    }
}

void test_verify_cached_layer_detects_disk_corruption() {
    TempDirGuard tmp("layer_corrupt");
    gpumesh::ArtifactCacheManager cache(tmp.string());

    const std::string model_id = "llama-3-8b-q4";
    constexpr int32_t kLayer = 3;

    const std::vector<uint8_t> t0 = make_pattern_bytes(0x55, 64);
    const std::vector<uint8_t> t1 = make_pattern_bytes(0xAA, 64);
    const std::string h0 = gpumesh::sha256_hex(t0.data(), t0.size());
    const std::string h1 = gpumesh::sha256_hex(t1.data(), t1.size());

    const std::vector<std::pair<std::string, std::vector<uint8_t>>> tensors = {
        {"blk.3.attn_q.weight", t0},
        {"blk.3.ffn_gate.weight", t1},
    };
    const std::vector<std::pair<std::string, std::string>> hashes = {
        {"blk.3.attn_q.weight", h0},
        {"blk.3.ffn_gate.weight", h1},
    };
    const std::string digest = gpumesh::ArtifactCacheManager::compute_layer_digest(hashes);

    std::string err;
    CHECK(cache.install_layer_bundle(model_id, kLayer, tensors, hashes, digest, err));
    CHECK(cache.verify_cached_layer(model_id, kLayer, digest, err));
    CHECK(err.empty());

    // Wrong expected digest rejected even before touching disk.
    CHECK(!cache.verify_cached_layer(model_id, kLayer, make_wrong_hex(digest), err));
    CHECK(!err.empty());

    // Flip one byte in tensors.bin and confirm post-install corruption is detected.
    const fs::path bin_path = fs::path(cache.layer_dir(model_id, kLayer)) / "tensors.bin";
    std::vector<uint8_t> on_disk = read_all_bytes(bin_path);
    CHECK(on_disk.size() == t0.size() + t1.size());
    on_disk[on_disk.size() / 2u] ^= 0xFFu;
    {
        std::ofstream ofs(bin_path, std::ios::binary | std::ios::trunc);
        CHECK(static_cast<bool>(ofs));
        ofs.write(reinterpret_cast<const char*>(on_disk.data()),
                  static_cast<std::streamsize>(on_disk.size()));
        CHECK(static_cast<bool>(ofs));
    }

    CHECK(!cache.verify_cached_layer(model_id, kLayer, digest, err));
    CHECK(!err.empty());
}

void test_dynamic_layer_range_reassignment() {
    TempDirGuard tmp("layer_reassign");
    gpumesh::ArtifactCacheManager cache(tmp.string());

    const std::string model_id = "llama-3-8b-q4";

    const std::vector<uint8_t> l0_bytes = make_pattern_bytes(0x01, 72);
    const std::string l0_hash = gpumesh::sha256_hex(l0_bytes.data(), l0_bytes.size());
    const std::vector<std::pair<std::string, std::string>> l0_hashes = {
        {"blk.0.attn_q.weight", l0_hash},
    };
    const std::string l0_digest = gpumesh::ArtifactCacheManager::compute_layer_digest(l0_hashes);

    std::string err;
    CHECK(cache.install_layer_bundle(
        model_id, 0, {{"blk.0.attn_q.weight", l0_bytes}}, l0_hashes, l0_digest, err));
    CHECK(cache.has_layer(model_id, 0));
    CHECK(!cache.has_layer(model_id, 2));

    // Install layer 2 without re-touching layer 0 (dynamic layer reassignment).
    const std::vector<uint8_t> l2_bytes = make_pattern_bytes(0x02, 96);
    const std::string l2_hash = gpumesh::sha256_hex(l2_bytes.data(), l2_bytes.size());
    const std::vector<std::pair<std::string, std::string>> l2_hashes = {
        {"blk.2.attn_q.weight", l2_hash},
    };
    const std::string l2_digest = gpumesh::ArtifactCacheManager::compute_layer_digest(l2_hashes);

    CHECK(cache.install_layer_bundle(
        model_id, 2, {{"blk.2.attn_q.weight", l2_bytes}}, l2_hashes, l2_digest, err));

    CHECK(cache.has_layer(model_id, 0));
    CHECK(!cache.has_layer(model_id, 1));
    CHECK(cache.has_layer(model_id, 2));

    CHECK(cache.verify_cached_layer(model_id, 0, l0_digest, err));
    CHECK(err.empty());
    CHECK(cache.verify_cached_layer(model_id, 2, l2_digest, err));
    CHECK(err.empty());
}

} // namespace

int main() {
    test_artifact_state_names();
    test_install_global_tensor_happy_path();
    test_install_global_tensor_tamper_rejection();
    test_install_layer_bundle_happy_path();
    test_install_layer_bundle_rejections();
    test_verify_cached_layer_detects_disk_corruption();
    test_dynamic_layer_range_reassignment();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all ArtifactCacheManager unit tests passed.\n";
    return 0;
}
