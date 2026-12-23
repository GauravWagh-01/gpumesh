#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_set>

#include "gpumesh/node_identity.hpp"

namespace gpumesh::daemon {

struct JoinConfig {
    std::string coordinator_address{};
    std::string token{};
    std::string ca_fingerprint_sha256{};
};

/// Parses a strict JSON object containing `coordinatorAddress`, `token`,
/// and `caFingerprintSha256` string fields (all required and non-empty).
[[nodiscard]] bool parse_join_json(
    std::string_view json,
    JoinConfig& out,
    std::string& err_out);

/// Validates join configuration and node identity inputs, builds a SPIFFE SAN URI
/// `spiffe://gpumesh/<cluster_id>/node/<node_id>` (falling back to `node_name` as CN
/// if `cluster_id` or `node_id` is empty), and generates an ECDSA P-256 keypair + CSR.
[[nodiscard]] bool prepare_enrollment(
    const JoinConfig& join,
    std::string_view node_name,
    std::string_view cluster_id,
    std::string_view node_id,
    NodeCsrBundle& out_csr,
    std::string& err_out);

/// Generation-fenced control state (v2.1 §6.1 & §7.3) with bounded command-ID
/// idempotency tracking and stale-generation drop accounting.
class GenerationFencedControlState {
public:
    static constexpr std::size_t kDefaultMaxSeenCommandIds = 4096u;

    explicit GenerationFencedControlState(
        std::size_t max_seen_command_ids = kDefaultMaxSeenCommandIds);

    /// Sets or upgrades the active `(pipeline_id, generation)`.
    /// Rejects empty `pipeline_id` and rejects downgrades (`generation <= current`)
    /// when `pipeline_id` matches the currently active pipeline.
    [[nodiscard]] bool set_active_pipeline(
        std::string_view pipeline_id,
        uint64_t generation);

    /// Validates `(pipeline_id, generation)` against active state and checks `command_id`
    /// for idempotency.
    /// - Returns `false` and increments `stale_generation_drops()` if no pipeline is active,
    ///   `pipeline_id` mismatches, or `generation != active_generation()`.
    /// - Returns `true` with `out_duplicate = true` if `command_id` was already accepted.
    /// - Returns `true` with `out_duplicate = false` for a fresh valid command.
    [[nodiscard]] bool accept_command(
        std::string_view command_id,
        std::string_view pipeline_id,
        uint64_t generation,
        bool& out_duplicate);

    [[nodiscard]] bool has_active_pipeline() const noexcept { return has_active_pipeline_; }
    [[nodiscard]] const std::string& active_pipeline_id() const noexcept { return active_pipeline_id_; }
    [[nodiscard]] uint64_t active_generation() const noexcept { return active_generation_; }
    [[nodiscard]] uint64_t stale_generation_drops() const noexcept { return stale_generation_drops_; }
    [[nodiscard]] std::size_t seen_command_count() const noexcept { return seen_command_ids_.size(); }

private:
    std::size_t max_seen_command_ids_ = kDefaultMaxSeenCommandIds;
    bool has_active_pipeline_ = false;
    std::string active_pipeline_id_{};
    uint64_t active_generation_ = 0u;
    uint64_t stale_generation_drops_ = 0u;

    std::unordered_set<std::string> seen_command_ids_{};
    std::deque<std::string> seen_command_order_{};
};

} // namespace gpumesh::daemon
