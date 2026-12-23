#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace gpumesh::daemon {

struct NodeCsrBundle {
    std::string private_key_pem{};
    std::string csr_pem{};
};

struct NodeIdentityFiles {
    std::string private_key_pem{};
    std::string certificate_pem{};
    std::string ca_certificate_pem{};
};

/// Generates an ECDSA P-256 keypair and PKCS#10 CSR PEM on the local node.
/// If `spiffe_or_cn` contains "://", it is added as a SAN URI and `node_name`
/// is used as Subject CN; otherwise `spiffe_or_cn` (or `node_name` if empty)
/// is used as Subject CN.
[[nodiscard]] NodeCsrBundle generate_ecdsa_p256_csr(
    std::string_view node_name,
    std::string_view spiffe_or_cn);

/// Computes the lowercase 64-char SHA-256 hex digest of a PEM-encoded X.509 certificate's DER form.
[[nodiscard]] std::string cert_sha256_fingerprint_hex(std::string_view cert_pem);

/// Constant-time check that `ca_cert_pem` matches `expected_sha256_hex` (64 hex chars).
[[nodiscard]] bool verify_ca_pin(
    std::string_view ca_cert_pem,
    std::string_view expected_sha256_hex) noexcept;

/// Saves node private key, certificate, and CA certificate PEMs into `dir`.
[[nodiscard]] bool save_identity_files(
    const std::filesystem::path& dir,
    std::string_view key_pem,
    std::string_view cert_pem,
    std::string_view ca_pem,
    std::string& err_out);

/// Loads node private key, certificate, and CA certificate PEMs from `dir`.
[[nodiscard]] bool load_identity_files(
    const std::filesystem::path& dir,
    NodeIdentityFiles& out_files,
    std::string& err_out);

} // namespace gpumesh::daemon
