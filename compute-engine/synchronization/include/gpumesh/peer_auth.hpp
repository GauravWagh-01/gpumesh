#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "gpumesh/tcp_transport.hpp"

namespace gpumesh::net {

inline constexpr uint32_t kPeerAuthMagic = 0x47504D41u; // ASCII "GPMA"
inline constexpr uint16_t kPeerAuthVersion = 1u;
inline constexpr std::size_t kPeerAuthNonceSize = 32u;
inline constexpr std::size_t kPeerAuthMacSize = 32u;

enum class PeerAuthStage : uint16_t {
    CLIENT_HELLO = 1,
    SERVER_CHALLENGE = 2,
    CLIENT_AUTH = 3,
};

inline constexpr std::size_t kClientHelloSize = 8u + kPeerAuthNonceSize;                       // 40 bytes
inline constexpr std::size_t kServerChallengeSize = 8u + kPeerAuthNonceSize + kPeerAuthMacSize; // 72 bytes
inline constexpr std::size_t kClientAuthSize = 8u + kPeerAuthMacSize;                          // 40 bytes

[[nodiscard]] std::array<uint8_t, kPeerAuthMacSize> hmac_sha256(
    const uint8_t* key,
    std::size_t key_len,
    const uint8_t* data,
    std::size_t data_len);

[[nodiscard]] std::array<uint8_t, kPeerAuthMacSize> hmac_sha256(
    std::string_view key,
    std::string_view data);

[[nodiscard]] std::string hmac_sha256_hex(
    const uint8_t* key,
    std::size_t key_len,
    const uint8_t* data,
    std::size_t data_len);

[[nodiscard]] std::string hmac_sha256_hex(
    std::string_view key,
    std::string_view data);

[[nodiscard]] bool constant_time_equal(
    const uint8_t* a,
    const uint8_t* b,
    std::size_t len) noexcept;

[[nodiscard]] std::array<uint8_t, kPeerAuthNonceSize> generate_random_nonce();

[[nodiscard]] bool perform_client_auth_handshake(
    TcpSocket& sock,
    const std::string& secret,
    std::string& err_out);

[[nodiscard]] bool perform_server_auth_handshake(
    TcpSocket& sock,
    const std::string& secret,
    std::string& err_out);

} // namespace gpumesh::net
