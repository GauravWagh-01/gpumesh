#ifndef GPUMESH_GGUF_MANIFEST_HPP
#define GPUMESH_GGUF_MANIFEST_HPP

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace gpumesh {

struct ManifestTensorEntry {
    std::string name;
    std::string role;
    int32_t layer = -1;
    std::vector<uint64_t> shape;
    std::string data_type;
    uint64_t offset = 0;
    uint64_t absolute_offset = 0;
    uint64_t size_bytes = 0;
    std::string sha256;
};

struct ManifestLayerEntry {
    int32_t layer = 0;
    std::vector<std::string> tensor_names;
    uint64_t size_bytes = 0;
    std::string sha256;
};

struct ModelManifest {
    std::string model_id;
    std::string architecture;
    std::string format = "GGUF";
    uint32_t version = 1;
    uint32_t gguf_version = 3;
    uint64_t alignment = 32;
    uint64_t tensor_data_offset = 0;
    bool tied_embeddings = false;
    std::string artifact_filename;
    uint64_t artifact_size_bytes = 0;
    std::string artifact_sha256;
    std::map<std::string, ManifestTensorEntry> global_tensors;
    std::vector<ManifestTensorEntry> tensors;
    std::vector<ManifestLayerEntry> layers;
};

bool inspect_gguf_header(const std::string& gguf_path,
                         const std::string& model_id,
                         ModelManifest& out,
                         std::string& err_out);

bool generate_gguf_manifest(const std::string& gguf_path,
                            const std::string& model_id,
                            ModelManifest& out,
                            std::string& err_out);

std::string serialize_manifest_json(const ModelManifest& m);

}  // namespace gpumesh

#endif  // GPUMESH_GGUF_MANIFEST_HPP
