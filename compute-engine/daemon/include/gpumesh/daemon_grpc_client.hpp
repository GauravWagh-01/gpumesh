#pragma once

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gpumesh/daemon_control_client.hpp"
#include "gpumesh/daemon_enrollment.hpp"
#include "gpumesh/node_identity.hpp"

namespace gpumesh::daemon {

struct GrpcDrainCommand {
    std::string command_id{};
    uint32_t deadline_ms = 0u;
    bool force = false;
    std::string reason{};
};

struct GrpcRevocationCommand {
    std::string command_id{};
    std::vector<std::string> revoked_serials{};
    uint64_t issued_at_unix_ms = 0u;
};

struct GrpcControlCallbacks {
    std::function<void(const std::string& node_id, uint32_t heartbeat_ms, uint32_t lease_ms)> on_registered{};
    std::function<void(const GrpcDrainCommand& cmd)> on_drain{};
    std::function<void(const GrpcRevocationCommand& cmd)> on_revocation_list{};
    std::function<void(const std::string& session_id, uint64_t generation, uint32_t committed_through)> on_token_ack{};
    std::function<void(const std::string& stream_name, const std::string& error)> on_stream_error{};
};

/// Fetches the Coordinator's TLS certificate chain from `host:port`, verifies it
/// against `expected_ca_pin_sha256` (constant-time), and returns the matched CA PEM.
[[nodiscard]] bool fetch_pinned_ca_cert_pem(
    const std::string& host,
    uint16_t port,
    const std::string& expected_ca_pin_sha256,
    std::string& out_ca_pem,
    std::string& err_out,
    int timeout_ms = 10000);

/// Enrolls this node against the unified Spring Boot gRPC `NodeEnrollment.Enroll`
/// endpoint (:9444, server-auth TLS 1.3 + CA fingerprint pin) and writes
/// `node.key.pem`, `node.crt.pem`, and `ca.crt.pem` into `opts.identity_dir`.
[[nodiscard]] bool enroll_via_grpc(
    const EnrollOptions& opts,
    EnrollOutcome& out,
    std::string& err_out);

/// mTLS gRPC `NodeControl` client (:9443) for the unified Spring Boot control plane.
/// Opens bidirectional `Control` and `Tokens` streams and supports `RenewCertificate`.
class DaemonGrpcControlClient {
public:
    explicit DaemonGrpcControlClient(GrpcControlCallbacks callbacks = {});
    ~DaemonGrpcControlClient();

    DaemonGrpcControlClient(const DaemonGrpcControlClient&) = delete;
    DaemonGrpcControlClient& operator=(const DaemonGrpcControlClient&) = delete;
    DaemonGrpcControlClient(DaemonGrpcControlClient&&) = delete;
    DaemonGrpcControlClient& operator=(DaemonGrpcControlClient&&) = delete;

    [[nodiscard]] bool connect(
        const std::string& host,
        uint16_t port,
        const NodeIdentityFiles& identity,
        const std::string& ca_pin,
        std::string& err_out);

    [[nodiscard]] bool send_register(
        const ControlRegisterMessage& msg,
        std::string& err_out);

    [[nodiscard]] bool send_heartbeat(
        const ControlHeartbeatMessage& msg,
        std::string& err_out);

    [[nodiscard]] bool send_stage_failure(
        const ControlStageFailureMessage& msg,
        std::string& err_out);

    [[nodiscard]] bool send_token_event(
        const ControlTokenEventMessage& msg,
        std::string& err_out);

    [[nodiscard]] bool send_leaving(
        const ControlLeavingMessage& msg,
        std::string& err_out);

    [[nodiscard]] bool renew_certificate(
        const std::string& node_id,
        const std::string& current_serial,
        const std::string& csr_pem,
        std::string& out_client_cert_pem,
        std::string& out_ca_cert_pem,
        std::string& out_serial,
        uint64_t& out_not_after_unix_ms,
        std::string& err_out);

    void close() noexcept;
    [[nodiscard]] bool is_connected() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace gpumesh::daemon
