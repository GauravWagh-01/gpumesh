#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/wire_protocol_v2.hpp"

struct ssl_ctx_st;
struct ssl_st;

namespace gpumesh::net {

using FrameEntryV2 = gpumesh::BatchEntryV2;

enum class MtlsRole : uint8_t {
    SERVER = 0,
    CLIENT = 1,
};

struct MtlsConfig {
    std::string ca_cert_pem_path{};
    std::string node_cert_pem_path{};
    std::string node_key_pem_path{};
    std::string expected_peer_spiffe_id{};
    std::unordered_set<std::string> revoked_serials_hex{};
    bool require_tls13 = true;
};

class MtlsContext {
public:
    MtlsContext() noexcept = default;
    ~MtlsContext() noexcept;

    MtlsContext(const MtlsContext&) = delete;
    MtlsContext& operator=(const MtlsContext&) = delete;

    MtlsContext(MtlsContext&& other) noexcept;
    MtlsContext& operator=(MtlsContext&& other) noexcept;

    [[nodiscard]] static bool create(MtlsRole role,
                                     const MtlsConfig& config,
                                     MtlsContext& out_ctx,
                                     std::string& err_out);

    [[nodiscard]] bool valid() const noexcept { return ctx_ != nullptr; }
    [[nodiscard]] MtlsRole role() const noexcept { return role_; }
    [[nodiscard]] const MtlsConfig& config() const noexcept { return config_; }
    [[nodiscard]] struct ssl_ctx_st* native_handle() const noexcept { return ctx_; }

private:
    struct ssl_ctx_st* ctx_ = nullptr;
    MtlsRole role_ = MtlsRole::CLIENT;
    MtlsConfig config_{};
};

class MtlsSocket {
public:
    MtlsSocket() noexcept = default;
    MtlsSocket(TcpSocket&& tcp_sock, const MtlsContext& ctx) noexcept;
    ~MtlsSocket() noexcept;

    MtlsSocket(const MtlsSocket&) = delete;
    MtlsSocket& operator=(const MtlsSocket&) = delete;

    MtlsSocket(MtlsSocket&& other) noexcept;
    MtlsSocket& operator=(MtlsSocket&& other) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    void close() noexcept;

    [[nodiscard]] bool handshake(std::string& err_out);

    [[nodiscard]] const std::string& peer_spiffe_id() const noexcept { return peer_spiffe_id_; }
    [[nodiscard]] const std::string& peer_serial_hex() const noexcept { return peer_serial_hex_; }

    [[nodiscard]] bool send_all(const uint8_t* data, std::size_t size, std::string& err_out) noexcept;
    [[nodiscard]] bool recv_all(uint8_t* data, std::size_t size, std::string& err_out) noexcept;

    [[nodiscard]] bool send_frame_v2(const FrameHeaderV2& header,
                                     const std::vector<FrameEntryV2>& entries,
                                     const uint8_t* payload,
                                     std::size_t payload_size,
                                     std::string& err_out);

    [[nodiscard]] bool recv_frame_v2(FrameHeaderV2& out_header,
                                     std::vector<FrameEntryV2>& out_entries,
                                     std::vector<uint8_t>& out_payload,
                                     ValidationErrorV2& out_val_err,
                                     std::string& err_out);

    [[nodiscard]] bool probe_rtt_us(const std::array<uint8_t, 16>& pipeline_id,
                                    uint64_t generation_id,
                                    uint64_t& out_rtt_us,
                                    std::string& err_out);

    [[nodiscard]] bool handle_ping_send_pong(const FrameHeaderV2& ping_header,
                                             std::string& err_out);

private:
    std::unique_ptr<TcpSocket> tcp_sock_{};
    struct ssl_st* ssl_ = nullptr;
    struct ssl_ctx_st* ctx_ = nullptr;
    MtlsRole role_ = MtlsRole::CLIENT;
    MtlsConfig config_{};
    bool handshake_done_ = false;
    std::string peer_spiffe_id_{};
    std::string peer_serial_hex_{};
};

} // namespace gpumesh::net
