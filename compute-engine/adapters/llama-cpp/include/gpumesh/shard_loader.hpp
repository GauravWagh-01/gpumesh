#pragma once

#include <string>

#include "gpumesh/gguf_manifest.hpp"
#include "gpumesh/types.hpp"

namespace gpumesh {

// ADR-023 abstraction isolating shard materialization from the compute backend.
// Milestone 4 uses Option A (SyntheticGgufShardLoader); Milestone 7 may swap in
// Option B (DirectGgmlShardLoader) behind this interface without changing wire
// protocols or manifest.json.
class IShardLoader {
public:
    virtual ~IShardLoader() = default;

    // Reads the assigned tensor byte ranges described by `manifest` from
    // `source_gguf_path`, materializes a shard artifact under `output_dir`,
    // and writes its path into `loaded_artifact_path`. Returns false and sets
    // `err_out` on failure.
    virtual bool load_shard(const ShardAssignment& assignment,
                            const ModelManifest& manifest,
                            const std::string& source_gguf_path,
                            const std::string& output_dir,
                            std::string& loaded_artifact_path,
                            std::string& err_out) = 0;
};

// Option A (ADR-023): Assembles a minimal, valid GGUF v3 file containing only
// the tensors required for the assigned StageRole and [start_layer..end_layer].
// All tensor payloads and the data section are aligned to 32 bytes and streamed
// in bounded chunks without copying the whole model into memory.
class SyntheticGgufShardLoader final : public IShardLoader {
public:
    bool load_shard(const ShardAssignment& assignment,
                    const ModelManifest& manifest,
                    const std::string& source_gguf_path,
                    const std::string& output_dir,
                    std::string& loaded_artifact_path,
                    std::string& err_out) override;
};

}  // namespace gpumesh
