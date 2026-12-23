#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace gpumesh::daemon {

struct JoinFileConfig {
    std::string coordinator_address{};
    std::string token{};
    std::string ca_fingerprint_sha256{};
    std::string cluster_id{};
};

struct EnrollOptions {
    std::string coordinator_address{};
    std::string token{};
    std::string ca_fingerprint_sha256{};
    std::string node_name{};
    std::string platform{};
    std::filesystem::path identity_dir{};
    bool use_tls = false;
    std::string spiffe_or_cn{};
};

struct EnrollOutcome {
    std::string node_id{};
    std::string serial{};
    std::string expires_at_utc{};
    std::string ca_fingerprint_sha256{};
    std::filesystem::path identity_dir{};
};

/// Parses a join-file JSON payload produced by `POST /api/v1/nodes/enrollment-tokens`.
/// Supports `coordinatorAddress`, `token` / `joinToken` / `secret`,
/// `caFingerprintSha256`, and optional `clusterId`.
[[nodiscard]] bool parse_join_file_json(
    std::string_view json,
    JoinFileConfig& out,
    std::string& err_out);

/// Loads and parses a join-file JSON document from disk.
[[nodiscard]] bool load_join_file(
    const std::filesystem::path& path,
    JoinFileConfig& out,
    std::string& err_out);

/// Enrolls this node with the Coordinator (`POST /api/v1/nodes/enroll`),
/// optionally over TLS 1.3 with pre-token CA fingerprint pinning, verifies
/// the returned CA certificate against `opts.ca_fingerprint_sha256`, and
/// persists `node.key.pem`, `node.crt.pem`, and `ca.crt.pem` into `opts.identity_dir`.
[[nodiscard]] bool enroll_with_coordinator(
    const EnrollOptions& opts,
    EnrollOutcome& out,
    std::string& err_out);

} // namespace gpumesh::daemon
