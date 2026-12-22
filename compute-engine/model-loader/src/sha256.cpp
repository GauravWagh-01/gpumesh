#include "gpumesh/sha256.hpp"

#include <algorithm>
#include <fstream>
#include <vector>

namespace gpumesh {
namespace {

constexpr std::array<uint32_t, 64> kRoundConstants = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

constexpr std::array<uint32_t, 8> kInitialState = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
};

constexpr char kHexDigits[] = "0123456789abcdef";

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

inline uint32_t load_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24u) |
           (static_cast<uint32_t>(p[1]) << 16u) |
           (static_cast<uint32_t>(p[2]) << 8u) |
           static_cast<uint32_t>(p[3]);
}

inline void store_be32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24u) & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 16u) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 8u) & 0xffu);
    p[3] = static_cast<uint8_t>(v & 0xffu);
}

inline void store_be64(uint8_t* p, uint64_t v) {
    p[0] = static_cast<uint8_t>((v >> 56u) & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 48u) & 0xffu);
    p[2] = static_cast<uint8_t>((v >> 40u) & 0xffu);
    p[3] = static_cast<uint8_t>((v >> 32u) & 0xffu);
    p[4] = static_cast<uint8_t>((v >> 24u) & 0xffu);
    p[5] = static_cast<uint8_t>((v >> 16u) & 0xffu);
    p[6] = static_cast<uint8_t>((v >> 8u) & 0xffu);
    p[7] = static_cast<uint8_t>(v & 0xffu);
}

std::string to_lower_hex(const std::array<uint8_t, 32>& digest) {
    std::string out;
    out.resize(64);
    for (size_t i = 0; i < digest.size(); ++i) {
        out[i * 2] = kHexDigits[(digest[i] >> 4u) & 0x0fu];
        out[i * 2 + 1] = kHexDigits[digest[i] & 0x0fu];
    }
    return out;
}

}  // namespace

Sha256::Sha256() {
    reset();
}

void Sha256::reset() {
    state_ = kInitialState;
    buffer_.fill(0);
    buffer_len_ = 0;
    total_bytes_ = 0;
    finalized_ = false;
    digest_.fill(0);
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64]{};
    for (size_t i = 0; i < 16; ++i) {
        w[i] = load_be32(block + i * 4);
    }
    for (size_t i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7u) ^ rotr32(w[i - 15], 18u) ^ (w[i - 15] >> 3u);
        const uint32_t s1 = rotr32(w[i - 2], 17u) ^ rotr32(w[i - 2], 19u) ^ (w[i - 2] >> 10u);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }

    uint32_t a = state_[0];
    uint32_t b = state_[1];
    uint32_t c = state_[2];
    uint32_t d = state_[3];
    uint32_t e = state_[4];
    uint32_t f = state_[5];
    uint32_t g = state_[6];
    uint32_t h = state_[7];

    for (size_t i = 0; i < 64; ++i) {
        const uint32_t big_s1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t temp1 = h + big_s1 + ch + kRoundConstants[i] + w[i];
        const uint32_t big_s0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t temp2 = big_s0 + maj;

        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    state_[0] += a;
    state_[1] += b;
    state_[2] += c;
    state_[3] += d;
    state_[4] += e;
    state_[5] += f;
    state_[6] += g;
    state_[7] += h;
}

void Sha256::update(const uint8_t* data, size_t len) {
    if (finalized_ || data == nullptr || len == 0) {
        return;
    }

    total_bytes_ += static_cast<uint64_t>(len);
    size_t offset = 0;

    if (buffer_len_ > 0) {
        const size_t space = 64 - buffer_len_;
        const size_t to_copy = std::min(space, len);
        std::copy_n(data, to_copy, buffer_.data() + buffer_len_);
        buffer_len_ += to_copy;
        offset += to_copy;

        if (buffer_len_ == 64) {
            transform(buffer_.data());
            buffer_len_ = 0;
        }
    }

    while (len - offset >= 64) {
        transform(data + offset);
        offset += 64;
    }

    if (offset < len) {
        buffer_len_ = len - offset;
        std::copy_n(data + offset, buffer_len_, buffer_.data());
    }
}

std::array<uint8_t, 32> Sha256::finalize() {
    if (finalized_) {
        return digest_;
    }

    const uint64_t bit_len_hi = total_bytes_ >> 61u;
    const uint64_t bit_len_lo = total_bytes_ << 3u;
    (void)bit_len_hi;  // FIPS 180-4 message length is 64-bit; inputs >= 2 EiB are outside scope.

    buffer_[buffer_len_++] = 0x80u;
    if (buffer_len_ > 56) {
        std::fill(buffer_.data() + buffer_len_, buffer_.data() + 64, static_cast<uint8_t>(0));
        transform(buffer_.data());
        buffer_len_ = 0;
    }

    std::fill(buffer_.data() + buffer_len_, buffer_.data() + 56, static_cast<uint8_t>(0));
    store_be64(buffer_.data() + 56, bit_len_lo);
    transform(buffer_.data());

    for (size_t i = 0; i < 8; ++i) {
        store_be32(digest_.data() + i * 4, state_[i]);
    }

    finalized_ = true;
    return digest_;
}

std::string Sha256::finalize_hex() {
    return to_lower_hex(finalize());
}

std::string sha256_hex(const uint8_t* data, size_t len) {
    Sha256 hasher;
    hasher.update(data, len);
    return hasher.finalize_hex();
}

std::string sha256_hex(std::string_view input) {
    return sha256_hex(reinterpret_cast<const uint8_t*>(input.data()), input.size());
}

std::string sha256_file_range_hex(const std::string& path,
                                  uint64_t offset,
                                  uint64_t size,
                                  std::string& err_out) {
    err_out.clear();
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        err_out = "failed to open file for SHA-256 range hash: " + path;
        return {};
    }

    const std::streampos end_pos = file.tellg();
    if (end_pos < 0) {
        err_out = "failed to determine file size: " + path;
        return {};
    }
    const uint64_t file_size = static_cast<uint64_t>(end_pos);
    if (offset > file_size || size > file_size - offset) {
        err_out = "requested byte range exceeds file size for: " + path;
        return {};
    }

    if (size == 0) {
        return sha256_hex(nullptr, 0);
    }

    file.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
    if (!file.good()) {
        err_out = "failed to seek to requested offset in file: " + path;
        return {};
    }

    constexpr uint64_t kMaxChunkBytes = 4ULL * 1024ULL * 1024ULL;
    const size_t buf_size = static_cast<size_t>(std::min<uint64_t>(size, kMaxChunkBytes));
    std::vector<uint8_t> buffer(buf_size);

    Sha256 hasher;
    uint64_t remaining = size;
    while (remaining > 0) {
        const size_t to_read = static_cast<size_t>(std::min<uint64_t>(remaining, buf_size));
        file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(to_read));
        const std::streamsize got = file.gcount();
        if (got <= 0) {
            err_out = "unexpected EOF or read error while hashing range in file: " + path;
            return {};
        }
        const auto bytes_read = static_cast<size_t>(got);
        hasher.update(buffer.data(), bytes_read);
        remaining -= static_cast<uint64_t>(bytes_read);
    }

    return hasher.finalize_hex();
}

std::string sha256_file_hex(const std::string& path, std::string& err_out) {
    err_out.clear();
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) {
        err_out = "failed to open file for SHA-256 hash: " + path;
        return {};
    }

    constexpr size_t kChunkBytes = 4u * 1024u * 1024u;
    std::vector<uint8_t> buffer(kChunkBytes);
    Sha256 hasher;

    while (file.good()) {
        file.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        const std::streamsize got = file.gcount();
        if (got > 0) {
            hasher.update(buffer.data(), static_cast<size_t>(got));
        }
        if (file.bad()) {
            err_out = "I/O error while reading file for SHA-256 hash: " + path;
            return {};
        }
    }

    if (!file.eof()) {
        err_out = "stream error while reading file for SHA-256 hash: " + path;
        return {};
    }

    return hasher.finalize_hex();
}

}  // namespace gpumesh
