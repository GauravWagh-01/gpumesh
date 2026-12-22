#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace gpumesh {

enum class ArtifactState {
    REGISTERED,
    INSPECTING,
    MANIFEST_GENERATED,
    AVAILABLE,
    DOWNLOADING,
    VERIFYING,
    CACHED,
    LOADING,
    READY,
    FAILED,
};

const char* to_string(ArtifactState state);

struct CachedTensorSpec {
    std::string name;
    std::string expected_sha256;
    uint64_t size_bytes = 0;
    bool is_global = false;
    int32_t layer = -1;
};

class ArtifactCacheManager {
public:
    explicit ArtifactCacheManager(std::string cache_root);

    bool install_global_tensor(
        const std::string& model_id,
        const std::string& tensor_name,
        const std::vector<uint8_t>& bytes,
        const std::string& expected_sha256,
        std::string& err_out);

    bool install_layer_bundle(
        const std::string& model_id,
        int32_t layer,
        const std::vector<std::pair<std::string, std::vector<uint8_t>>>& tensors,
        const std::vector<std::pair<std::string, std::string>>& expected_tensor_hashes,
        const std::string& expected_layer_digest,
        std::string& err_out);

    bool has_global_tensor(const std::string& model_id, const std::string& tensor_name) const;

    bool has_layer(const std::string& model_id, int32_t layer) const;

    bool verify_cached_layer(
        const std::string& model_id,
        int32_t layer,
        const std::string& expected_layer_digest,
        std::string& err_out) const;

    std::string layer_dir(const std::string& model_id, int32_t layer) const;

    std::string global_dir(const std::string& model_id) const;

    static std::string compute_layer_digest(
        const std::vector<std::pair<std::string, std::string>>& tensor_hashes);

private:
    std::string cache_root_;
};

} // namespace gpumesh
