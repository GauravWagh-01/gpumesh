#ifndef GPUMESH_SHA256_HPP
#define GPUMESH_SHA256_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace gpumesh {

class Sha256 {
public:
    Sha256();

    void reset();
    void update(const uint8_t* data, size_t len);
    std::array<uint8_t, 32> finalize();
    std::string finalize_hex();

private:
    void transform(const uint8_t block[64]);

    std::array<uint32_t, 8> state_{};
    std::array<uint8_t, 64> buffer_{};
    size_t buffer_len_ = 0;
    uint64_t total_bytes_ = 0;
    bool finalized_ = false;
    std::array<uint8_t, 32> digest_{};
};

std::string sha256_hex(const uint8_t* data, size_t len);
std::string sha256_hex(std::string_view input);

std::string sha256_file_range_hex(const std::string& path,
                                  uint64_t offset,
                                  uint64_t size,
                                  std::string& err_out);

std::string sha256_file_hex(const std::string& path, std::string& err_out);

}  // namespace gpumesh

#endif  // GPUMESH_SHA256_HPP
