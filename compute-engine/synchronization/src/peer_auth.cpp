#include "gpumesh/peer_auth.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <bcrypt.h>
#else
#include <fstream>
#include <random>
#endif

#include "gpumesh/sha256.hpp"
#include "gpumesh/wire_protocol.hpp"

namespace gpumesh::net {

namespace {

constexpr std::size_t kSha256BlockSize = 64u;
constexpr uint8_t kIpadByte = 0x36u;
constexpr uint8_t kOpadByte = 0x5cu;
constexpr char kHexDigits[] = "0123456789abcdef";

void secure_zero(uint8_t* ptr, std::size_t len) noexcept {
    volatile uint8_t* vptr = ptr;
    for (std::size_t i = 0u; i < len; ++i) {
        vptr[i] = 0u;
    }
}

[[nodiscard]] std::string digest_to_hex(const std::array<uint8_t, kPeerAuthMacSize>& digest) {
    std::string out;
    out.resize(digest.size() * 2u);
    for (std::size_t i = 0u; i < digest.size(); ++i) {
        out[i * 2u] = kHexDigits[(digest[i] >> 4u) & 0x0fu];
        out[i * 2u + 1u] = kHexDigits[digest[i] & 0x0fu];
    }
    return out;
}

[[nodiscard]] std::array<uint8_t, kPeerAuthMacSize> compute_server_mac(
    const std::string& secret,
    const std::array<uint8_t, kPeerAuthNonceSize>& server_nonce,
    const std::array<uint8_t, kPeerAuthNonceSize>& client_nonce) {
    std::array<uint8_t, 2u + kPeerAuthNonceSize + kPeerAuthNonceSize> msg{};
    msg[0] = static_cast<uint8_t>('S');
    msg[1] = static_cast<uint8_t>('|');
    std::copy(server_nonce.begin(), server_nonce.end(), msg.begin() + 2);
    std::copy(client_nonce.begin(),
              client_nonce.end(),
              msg.begin() + 2 + static_cast<std::ptrdiff_t>(kPeerAuthNonceSize));
    return hmac_sha256(reinterpret_cast<const uint8_t*>(secret.data()),
                       secret.size(),
                       msg.data(),
                       msg.size());
}

[[nodiscard]] std::array<uint8_t, kPeerAuthMacSize> compute_client_mac(
    const std::string& secret,
    const std::array<uint8_t, kPeerAuthNonceSize>& client_nonce,
    const std::array<uint8_t, kPeerAuthNonceSize>& server_nonce) {
    std::array<uint8_t, 2u + kPeerAuthNonceSize + kPeerAuthNonceSize> msg{};
    msg[0] = static_cast<uint8_t>('C');
    msg[1] = static_cast<uint8_t>('|');
    std::copy(client_nonce.begin(), client_nonce.end(), msg.begin() + 2);
    std::copy(server_nonce.begin(),
              server_nonce.end(),
              msg.begin() + 2 + static_cast<std::ptrdiff_t>(kPeerAuthNonceSize));
    return hmac_sha256(reinterpret_cast<const uint8_t*>(secret.data()),
                       secret.size(),
                       msg.data(),
                       msg.size());
}

void write_auth_header(uint8_t* dst, PeerAuthStage stage) noexcept {
    detail::write_le_u32(dst + 0, kPeerAuthMagic);
    detail::write_le_u16(dst + 4, kPeerAuthVersion);
    detail::write_le_u16(dst + 6, static_cast<uint16_t>(stage));
}

[[nodiscard]] bool validate_auth_header(const uint8_t* src,
                                        PeerAuthStage expected_stage,
                                        std::string& err_out) {
    const uint32_t magic = detail::read_le_u32(src + 0);
    if (magic != kPeerAuthMagic) {
        err_out = "invalid peer auth magic";
        return false;
    }
    const uint16_t version = detail::read_le_u16(src + 4);
    if (version != kPeerAuthVersion) {
        err_out = "unsupported peer auth version";
        return false;
    }
    const uint16_t stage = detail::read_le_u16(src + 6);
    if (stage != static_cast<uint16_t>(expected_stage)) {
        err_out = "unexpected peer auth handshake stage";
        return false;
    }
    return true;
}

} // namespace

std::array<uint8_t, kPeerAuthMacSize> hmac_sha256(
    const uint8_t* key,
    std::size_t key_len,
    const uint8_t* data,
    std::size_t data_len) {
    std::array<uint8_t, kSha256BlockSize> key_block{};

    if (key != nullptr && key_len > kSha256BlockSize) {
        Sha256 key_hash;
        key_hash.update(key, key_len);
        const std::array<uint8_t, kPeerAuthMacSize> hashed = key_hash.finalize();
        std::copy(hashed.begin(), hashed.end(), key_block.begin());
    } else if (key != nullptr && key_len > 0u) {
        std::copy(key, key + key_len, key_block.begin());
    }

    std::array<uint8_t, kSha256BlockSize> ipad{};
    std::array<uint8_t, kSha256BlockSize> opad{};
    for (std::size_t i = 0u; i < kSha256BlockSize; ++i) {
        ipad[i] = static_cast<uint8_t>(key_block[i] ^ kIpadByte);
        opad[i] = static_cast<uint8_t>(key_block[i] ^ kOpadByte);
    }

    Sha256 inner;
    inner.update(ipad.data(), ipad.size());
    if (data != nullptr && data_len > 0u) {
        inner.update(data, data_len);
    }
    const std::array<uint8_t, kPeerAuthMacSize> inner_digest = inner.finalize();

    Sha256 outer;
    outer.update(opad.data(), opad.size());
    outer.update(inner_digest.data(), inner_digest.size());
    const std::array<uint8_t, kPeerAuthMacSize> result = outer.finalize();

    secure_zero(key_block.data(), key_block.size());
    secure_zero(ipad.data(), ipad.size());
    secure_zero(opad.data(), opad.size());
    return result;
}

std::array<uint8_t, kPeerAuthMacSize> hmac_sha256(
    std::string_view key,
    std::string_view data) {
    return hmac_sha256(reinterpret_cast<const uint8_t*>(key.data()),
                       key.size(),
                       reinterpret_cast<const uint8_t*>(data.data()),
                       data.size());
}

std::string hmac_sha256_hex(
    const uint8_t* key,
    std::size_t key_len,
    const uint8_t* data,
    std::size_t data_len) {
    return digest_to_hex(hmac_sha256(key, key_len, data, data_len));
}

std::string hmac_sha256_hex(
    std::string_view key,
    std::string_view data) {
    return digest_to_hex(hmac_sha256(key, data));
}

bool constant_time_equal(
    const uint8_t* a,
    const uint8_t* b,
    std::size_t len) noexcept {
    if (len == 0u) {
        return true;
    }
    if (a == nullptr || b == nullptr) {
        return false;
    }
    const volatile uint8_t* va = a;
    const volatile uint8_t* vb = b;
    uint8_t diff = 0u;
    for (std::size_t i = 0u; i < len; ++i) {
        diff = static_cast<uint8_t>(diff | static_cast<uint8_t>(va[i] ^ vb[i]));
    }
    return diff == 0u;
}

std::array<uint8_t, kPeerAuthNonceSize> generate_random_nonce() {
    std::array<uint8_t, kPeerAuthNonceSize> nonce{};
#ifdef _WIN32
    const NTSTATUS status = ::BCryptGenRandom(
        nullptr,
        nonce.data(),
        static_cast<ULONG>(nonce.size()),
        BCRYPT_USE_SYSTEM_PREFERRED_RNG);
    if (status < 0) {
        throw std::runtime_error("BCryptGenRandom failed while generating peer auth nonce");
    }
#else
    std::ifstream urandom("/dev/urandom", std::ios::binary);
    if (urandom.is_open()) {
        urandom.read(reinterpret_cast<char*>(nonce.data()),
                     static_cast<std::streamsize>(nonce.size()));
        if (urandom.gcount() == static_cast<std::streamsize>(nonce.size())) {
            return nonce;
        }
    }
    std::random_device rd;
    for (std::size_t i = 0u; i < nonce.size(); i += 4u) {
        const unsigned int v = rd();
        nonce[i] = static_cast<uint8_t>(v & 0xFFu);
        nonce[i + 1u] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        nonce[i + 2u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        nonce[i + 3u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    }
#endif
    return nonce;
}

bool perform_client_auth_handshake(
    TcpSocket& sock,
    const std::string& secret,
    std::string& err_out) {
    err_out.clear();
    if (!sock.valid()) {
        err_out = "client auth socket is invalid";
        return false;
    }
    if (secret.empty()) {
        err_out = "peer auth secret must not be empty";
        return false;
    }

    std::array<uint8_t, kPeerAuthNonceSize> client_nonce{};
    try {
        client_nonce = generate_random_nonce();
    } catch (const std::exception& ex) {
        err_out = ex.what();
        return false;
    }

    std::array<uint8_t, kClientHelloSize> hello{};
    write_auth_header(hello.data(), PeerAuthStage::CLIENT_HELLO);
    std::copy(client_nonce.begin(), client_nonce.end(), hello.begin() + 8);
    if (!sock.send_all(hello.data(), hello.size())) {
        err_out = "failed to send peer auth client hello";
        return false;
    }

    std::array<uint8_t, kServerChallengeSize> challenge{};
    if (!sock.recv_all(challenge.data(), challenge.size())) {
        err_out = "failed to receive peer auth server challenge";
        return false;
    }
    if (!validate_auth_header(challenge.data(), PeerAuthStage::SERVER_CHALLENGE, err_out)) {
        return false;
    }

    std::array<uint8_t, kPeerAuthNonceSize> server_nonce{};
    std::array<uint8_t, kPeerAuthMacSize> received_server_mac{};
    std::copy(challenge.begin() + 8,
              challenge.begin() + 8 + static_cast<std::ptrdiff_t>(kPeerAuthNonceSize),
              server_nonce.begin());
    std::copy(challenge.begin() + 8 + static_cast<std::ptrdiff_t>(kPeerAuthNonceSize),
              challenge.end(),
              received_server_mac.begin());

    const std::array<uint8_t, kPeerAuthMacSize> expected_server_mac =
        compute_server_mac(secret, server_nonce, client_nonce);
    if (!constant_time_equal(received_server_mac.data(),
                             expected_server_mac.data(),
                             kPeerAuthMacSize)) {
        err_out = "peer auth server MAC verification failed";
        return false;
    }

    const std::array<uint8_t, kPeerAuthMacSize> client_mac =
        compute_client_mac(secret, client_nonce, server_nonce);

    std::array<uint8_t, kClientAuthSize> client_auth{};
    write_auth_header(client_auth.data(), PeerAuthStage::CLIENT_AUTH);
    std::copy(client_mac.begin(), client_mac.end(), client_auth.begin() + 8);
    if (!sock.send_all(client_auth.data(), client_auth.size())) {
        err_out = "failed to send peer auth client MAC";
        return false;
    }

    return true;
}

bool perform_server_auth_handshake(
    TcpSocket& sock,
    const std::string& secret,
    std::string& err_out) {
    err_out.clear();
    if (!sock.valid()) {
        err_out = "server auth socket is invalid";
        return false;
    }
    if (secret.empty()) {
        err_out = "peer auth secret must not be empty";
        return false;
    }

    std::array<uint8_t, kClientHelloSize> hello{};
    if (!sock.recv_all(hello.data(), hello.size())) {
        err_out = "failed to receive peer auth client hello";
        return false;
    }
    if (!validate_auth_header(hello.data(), PeerAuthStage::CLIENT_HELLO, err_out)) {
        return false;
    }

    std::array<uint8_t, kPeerAuthNonceSize> client_nonce{};
    std::copy(hello.begin() + 8, hello.end(), client_nonce.begin());

    std::array<uint8_t, kPeerAuthNonceSize> server_nonce{};
    try {
        server_nonce = generate_random_nonce();
    } catch (const std::exception& ex) {
        err_out = ex.what();
        return false;
    }

    const std::array<uint8_t, kPeerAuthMacSize> server_mac =
        compute_server_mac(secret, server_nonce, client_nonce);

    std::array<uint8_t, kServerChallengeSize> challenge{};
    write_auth_header(challenge.data(), PeerAuthStage::SERVER_CHALLENGE);
    std::copy(server_nonce.begin(), server_nonce.end(), challenge.begin() + 8);
    std::copy(server_mac.begin(),
              server_mac.end(),
              challenge.begin() + 8 + static_cast<std::ptrdiff_t>(kPeerAuthNonceSize));
    if (!sock.send_all(challenge.data(), challenge.size())) {
        err_out = "failed to send peer auth server challenge";
        return false;
    }

    std::array<uint8_t, kClientAuthSize> client_auth{};
    if (!sock.recv_all(client_auth.data(), client_auth.size())) {
        err_out = "failed to receive peer auth client MAC";
        return false;
    }
    if (!validate_auth_header(client_auth.data(), PeerAuthStage::CLIENT_AUTH, err_out)) {
        return false;
    }

    std::array<uint8_t, kPeerAuthMacSize> received_client_mac{};
    std::copy(client_auth.begin() + 8, client_auth.end(), received_client_mac.begin());

    const std::array<uint8_t, kPeerAuthMacSize> expected_client_mac =
        compute_client_mac(secret, client_nonce, server_nonce);
    if (!constant_time_equal(received_client_mac.data(),
                             expected_client_mac.data(),
                             kPeerAuthMacSize)) {
        err_out = "peer auth client MAC verification failed";
        return false;
    }

    return true;
}

} // namespace gpumesh::net
