#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "gpumesh/artifact_cache.hpp"

namespace gpumesh {

struct ArtifactMtlsConfig {
    std::string host{};
    uint16_t port = 0;
    std::string ca_cert_pem_path{};
    std::string node_cert_pem_path{};
    std::string node_key_pem_path{};
    std::string expected_server_spiffe_id{};
    uint32_t timeout_ms = 5000;
};

struct ArtifactRangeResponse {
    uint16_t status_code = 0;
    std::vector<uint8_t> body{};
    std::string content_range{};
    std::string err{};
};

class ArtifactMtlsClient {
public:
    explicit ArtifactMtlsClient(ArtifactMtlsConfig config);

    [[nodiscard]] const ArtifactMtlsConfig& config() const noexcept { return config_; }

    /// Performs an HTTPS mTLS (TLS 1.3) GET request to `path`, optionally
    /// requesting an inclusive byte range `[first, second]` via `Range: bytes=<start>-<end>`.
    [[nodiscard]] bool fetch_bytes(
        const std::string& path,
        std::optional<std::pair<uint64_t, uint64_t>> byte_range,
        ArtifactRangeResponse& out_resp,
        std::string& err_out) const;

    /// Fetches `[offset, offset + length - 1]` from `path` over mTLS HTTPS and
    /// installs the verified payload into `cache` via `install_global_tensor`.
    [[nodiscard]] bool fetch_and_install_global_tensor(
        ArtifactCacheManager& cache,
        const std::string& model_id,
        const std::string& tensor_name,
        const std::string& path,
        uint64_t offset,
        uint64_t length,
        const std::string& expected_sha256,
        std::string& err_out) const;

private:
    ArtifactMtlsConfig config_{};
};

} // namespace gpumesh
