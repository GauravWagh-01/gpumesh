#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "gpumesh/types.hpp"

namespace gpumesh {

inline constexpr uint32_t kWireMagic = 0x47504D53u; // ASCII "GPMS" in little-endian: 53 4D 50 47
inline constexpr uint16_t kWireVersion = 1u;
inline constexpr std::size_t kWireHeaderSize = 54u;
inline constexpr uint64_t kMaxPayloadBytes = 256ULL * 1024ULL * 1024ULL;

enum class MessageType : uint16_t {
    ACTIVATION_DATA = 1,
    TOKEN_ID = 2,
    PREFILL_COMPLETE = 3,
    DECODE_COMPLETE = 4,
    SESSION_ERROR = 5,
    HEARTBEAT = 6,
    CANCEL = 7,
    TRANSFER_ACK = 8,
};

[[nodiscard]] inline constexpr bool is_valid_message_type(uint16_t raw) noexcept {
    return raw >= static_cast<uint16_t>(MessageType::ACTIVATION_DATA) &&
           raw <= static_cast<uint16_t>(MessageType::TRANSFER_ACK);
}

enum class ValidationError : uint8_t {
    NONE = 0,
    BUFFER_TOO_SHORT = 1,
    INVALID_MAGIC = 2,
    UNSUPPORTED_VERSION = 3,
    INVALID_MESSAGE_TYPE = 4,
    INVALID_DATA_TYPE = 5,
    PAYLOAD_TOO_LARGE = 6,
    INVALID_TOKEN_PAYLOAD = 7,
};

struct FrameHeader {
    uint32_t magic = kWireMagic;
    uint16_t version = kWireVersion;
    MessageType message_type = MessageType::HEARTBEAT;
    uint64_t session_id = 0;
    uint32_t sequence_id = 0;
    uint32_t sequence_pos = 0;
    uint16_t stage_id = 0;
    uint16_t tensor_id = 0;
    DataType data_type = DataType::FP32;
    std::array<uint32_t, 4> dims = {0, 0, 0, 0};
    uint64_t payload_length = 0;
};

namespace detail {

inline void write_le_u16(uint8_t* dst, uint16_t value) noexcept {
    dst[0] = static_cast<uint8_t>(value & 0xFFu);
    dst[1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
}

inline void write_le_u32(uint8_t* dst, uint32_t value) noexcept {
    dst[0] = static_cast<uint8_t>(value & 0xFFu);
    dst[1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

inline void write_le_u64(uint8_t* dst, uint64_t value) noexcept {
    for (std::size_t i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((value >> (i * 8u)) & 0xFFu);
    }
}

[[nodiscard]] inline uint16_t read_le_u16(const uint8_t* src) noexcept {
    return static_cast<uint16_t>(
        static_cast<uint16_t>(src[0]) |
        static_cast<uint16_t>(static_cast<uint16_t>(src[1]) << 8));
}

[[nodiscard]] inline uint32_t read_le_u32(const uint8_t* src) noexcept {
    return (static_cast<uint32_t>(src[0])) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

[[nodiscard]] inline uint64_t read_le_u64(const uint8_t* src) noexcept {
    uint64_t value = 0;
    for (std::size_t i = 0; i < 8; ++i) {
        value |= (static_cast<uint64_t>(src[i]) << (i * 8u));
    }
    return value;
}

} // namespace detail

[[nodiscard]] inline bool validate_header(const FrameHeader& header,
                                          ValidationError& out_error) noexcept {
    if (header.magic != kWireMagic) {
        out_error = ValidationError::INVALID_MAGIC;
        return false;
    }
    if (header.version != kWireVersion) {
        out_error = ValidationError::UNSUPPORTED_VERSION;
        return false;
    }
    if (!is_valid_message_type(static_cast<uint16_t>(header.message_type))) {
        out_error = ValidationError::INVALID_MESSAGE_TYPE;
        return false;
    }
    if (header.payload_length > kMaxPayloadBytes) {
        out_error = ValidationError::PAYLOAD_TOO_LARGE;
        return false;
    }
    if (header.message_type == MessageType::TOKEN_ID) {
        if (header.data_type != DataType::INT32 || header.payload_length != 4u) {
            out_error = ValidationError::INVALID_TOKEN_PAYLOAD;
            return false;
        }
    } else if (header.payload_length > 0u) {
        if (!is_valid_data_type(static_cast<uint16_t>(header.data_type))) {
            out_error = ValidationError::INVALID_DATA_TYPE;
            return false;
        }
    }

    out_error = ValidationError::NONE;
    return true;
}

inline void encode_header(const FrameHeader& header,
                          std::array<uint8_t, kWireHeaderSize>& out) noexcept {
    detail::write_le_u32(out.data() + 0, header.magic);
    detail::write_le_u16(out.data() + 4, header.version);
    detail::write_le_u16(out.data() + 6, static_cast<uint16_t>(header.message_type));
    detail::write_le_u64(out.data() + 8, header.session_id);
    detail::write_le_u32(out.data() + 16, header.sequence_id);
    detail::write_le_u32(out.data() + 20, header.sequence_pos);
    detail::write_le_u16(out.data() + 24, header.stage_id);
    detail::write_le_u16(out.data() + 26, header.tensor_id);
    detail::write_le_u16(out.data() + 28, static_cast<uint16_t>(header.data_type));
    detail::write_le_u32(out.data() + 30, header.dims[0]);
    detail::write_le_u32(out.data() + 34, header.dims[1]);
    detail::write_le_u32(out.data() + 38, header.dims[2]);
    detail::write_le_u32(out.data() + 42, header.dims[3]);
    detail::write_le_u64(out.data() + 46, header.payload_length);
}

[[nodiscard]] inline bool decode_header(const uint8_t* buffer,
                                        std::size_t size,
                                        FrameHeader& out_header,
                                        ValidationError& out_error) noexcept {
    if (buffer == nullptr || size < kWireHeaderSize) {
        out_error = ValidationError::BUFFER_TOO_SHORT;
        return false;
    }

    out_header.magic = detail::read_le_u32(buffer + 0);
    out_header.version = detail::read_le_u16(buffer + 4);
    out_header.message_type = static_cast<MessageType>(detail::read_le_u16(buffer + 6));
    out_header.session_id = detail::read_le_u64(buffer + 8);
    out_header.sequence_id = detail::read_le_u32(buffer + 16);
    out_header.sequence_pos = detail::read_le_u32(buffer + 20);
    out_header.stage_id = detail::read_le_u16(buffer + 24);
    out_header.tensor_id = detail::read_le_u16(buffer + 26);
    out_header.data_type = static_cast<DataType>(detail::read_le_u16(buffer + 28));
    out_header.dims[0] = detail::read_le_u32(buffer + 30);
    out_header.dims[1] = detail::read_le_u32(buffer + 34);
    out_header.dims[2] = detail::read_le_u32(buffer + 38);
    out_header.dims[3] = detail::read_le_u32(buffer + 42);
    out_header.payload_length = detail::read_le_u64(buffer + 46);

    return validate_header(out_header, out_error);
}

[[nodiscard]] inline std::vector<uint8_t> encode_token_frame(uint64_t session_id,
                                                             uint32_t sequence_id,
                                                             uint32_t sequence_pos,
                                                             uint16_t stage_id,
                                                             int32_t token_id) {
    FrameHeader header{};
    header.magic = kWireMagic;
    header.version = kWireVersion;
    header.message_type = MessageType::TOKEN_ID;
    header.session_id = session_id;
    header.sequence_id = sequence_id;
    header.sequence_pos = sequence_pos;
    header.stage_id = stage_id;
    header.tensor_id = 0;
    header.data_type = DataType::INT32;
    header.dims = {1u, 1u, 1u, 1u};
    header.payload_length = 4u;

    std::array<uint8_t, kWireHeaderSize> raw_header{};
    encode_header(header, raw_header);

    std::vector<uint8_t> frame(kWireHeaderSize + 4u);
    std::copy(raw_header.begin(), raw_header.end(), frame.begin());
    detail::write_le_u32(frame.data() + kWireHeaderSize, static_cast<uint32_t>(token_id));
    return frame;
}

[[nodiscard]] inline bool decode_token_payload(const std::vector<uint8_t>& payload,
                                               int32_t& out_token_id) noexcept {
    if (payload.size() != 4u) {
        return false;
    }
    out_token_id = static_cast<int32_t>(detail::read_le_u32(payload.data()));
    return true;
}

[[nodiscard]] inline std::vector<uint8_t> encode_decode_complete_frame(uint64_t session_id,
                                                                       uint32_t sequence_id,
                                                                       uint32_t sequence_pos,
                                                                       uint16_t stage_id) {
    FrameHeader header{};
    header.magic = kWireMagic;
    header.version = kWireVersion;
    header.message_type = MessageType::DECODE_COMPLETE;
    header.session_id = session_id;
    header.sequence_id = sequence_id;
    header.sequence_pos = sequence_pos;
    header.stage_id = stage_id;
    header.tensor_id = 0;
    header.data_type = DataType::INT32;
    header.dims = {0u, 0u, 0u, 0u};
    header.payload_length = 0u;

    std::array<uint8_t, kWireHeaderSize> raw_header{};
    encode_header(header, raw_header);

    return std::vector<uint8_t>(raw_header.begin(), raw_header.end());
}

[[nodiscard]] inline std::vector<uint8_t> encode_activation_frame(uint64_t session_id,
                                                                  uint32_t sequence_id,
                                                                  uint32_t sequence_pos,
                                                                  uint16_t stage_id,
                                                                  uint16_t tensor_id,
                                                                  const Tensor& tensor) {
    FrameHeader header{};
    header.magic = kWireMagic;
    header.version = kWireVersion;
    header.message_type = MessageType::ACTIVATION_DATA;
    header.session_id = session_id;
    header.sequence_id = sequence_id;
    header.sequence_pos = sequence_pos;
    header.stage_id = stage_id;
    header.tensor_id = tensor_id;
    header.data_type = tensor.data_type;
    header.dims = tensor.dims;
    header.payload_length = static_cast<uint64_t>(tensor.data.size());

    std::array<uint8_t, kWireHeaderSize> raw_header{};
    encode_header(header, raw_header);

    std::vector<uint8_t> frame(kWireHeaderSize + tensor.data.size());
    std::copy(raw_header.begin(), raw_header.end(), frame.begin());
    if (!tensor.data.empty()) {
        std::copy(tensor.data.begin(),
                  tensor.data.end(),
                  frame.begin() + static_cast<std::ptrdiff_t>(kWireHeaderSize));
    }
    return frame;
}

} // namespace gpumesh
