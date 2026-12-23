#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "gpumesh/wire_protocol.hpp"

namespace gpumesh {

inline constexpr uint32_t kWireV2Magic = kWireMagic; // 0x47504D53u ("GPMS")
inline constexpr uint16_t kWireV2Version = 2u;
inline constexpr std::size_t kWireV2HeaderSize = 64u;
inline constexpr std::size_t kWireV2EntrySize = 64u;
inline constexpr uint64_t kWireV2MaxBodyBytes = 64ULL * 1024ULL * 1024ULL;
inline constexpr std::size_t kWireV2PayloadAlignment = 64u;

enum class FrameTypeV2 : uint16_t {
    HELLO = 1,
    ACTIVATIONS = 2,
    TOKEN_ID = 3,
    DECODE_COMPLETE = 4,
    CREDIT = 5,
    PING = 6,
    PONG = 7,
    ERROR = 8,
};

enum class WireDtypeV2 : uint8_t {
    F32 = 1,
    F16 = 2,
    BF16 = 3,
};

enum class BatchPhaseV2 : uint8_t {
    PREFILL = 1,
    DECODE = 2,
};

enum EntryFlagsV2 : uint8_t {
    ENTRY_FLAG_OUTPUT_REQUESTED = 1u << 0,
    ENTRY_FLAG_TRUNCATE = 1u << 1,
    ENTRY_FLAG_SKIPPED = 1u << 2,
};

enum class ValidationErrorV2 : uint8_t {
    NONE = 0,
    BUFFER_TOO_SHORT = 1,
    INVALID_MAGIC = 2,
    UNSUPPORTED_VERSION = 3,
    INVALID_HEADER_LEN = 4,
    INVALID_FRAME_TYPE = 5,
    BODY_TOO_LARGE = 6,
    INVALID_ENTRY_LEN = 7,
    ENTRY_TABLE_OUT_OF_BOUNDS = 8,
    INVALID_DTYPE = 9,
    INVALID_PHASE = 10,
    UNALIGNED_PAYLOAD_OFFSET = 11,
    PAYLOAD_OUT_OF_BOUNDS = 12,
    OVERLAPPING_PAYLOAD = 13,
    INVALID_PAYLOAD_LENGTH = 14,
};

// GPMS v2.1 §12.1 Frame Header (64 bytes, little-endian on wire)
struct FrameHeaderV2 {
    uint32_t magic = kWireV2Magic;                                         // @0  (4B)
    uint16_t version = kWireV2Version;                                     // @4  (2B)
    uint16_t header_len = static_cast<uint16_t>(kWireV2HeaderSize);        // @6  (2B)
    FrameTypeV2 frame_type = FrameTypeV2::PING;                            // @8  (2B)
    uint16_t flags = 0;                                                    // @10 (2B)
    uint32_t body_len = 0;                                                 // @12 (4B)
    std::array<uint8_t, 16> pipeline_id{};                                 // @16 (16B)
    uint64_t pipeline_generation_id = 0;                                   // @32 (8B)
    uint64_t batch_id = 0;                                                 // @40 (8B)
    uint32_t entry_count = 0;                                              // @48 (4B)
    uint16_t entry_len = static_cast<uint16_t>(kWireV2EntrySize);          // @52 (2B)
    uint8_t stage_index = 0;                                               // @54 (1B)
    WireDtypeV2 dtype = WireDtypeV2::F32;                                  // @55 (1B)
    uint64_t link_seq = 0;                                                 // @56 (8B)
};

// GPMS v2.1 §12.1 Batch Entry (64 bytes, little-endian on wire)
struct BatchEntryV2 {
    std::array<uint8_t, 16> session_id{};  // @0  (16B)
    std::array<uint8_t, 16> turn_id{};     // @16 (16B)
    uint32_t sequence_id = 0;              // @32 (4B)
    uint32_t sequence_pos = 0;             // @36 (4B)
    uint32_t token_count = 0;              // @40 (4B)
    uint32_t token_index = 0;              // @44 (4B)
    BatchPhaseV2 phase = BatchPhaseV2::PREFILL; // @48 (1B)
    uint8_t entry_flags = 0;               // @49 (1B)
    uint16_t status = 0;                   // @50 (2B)
    uint32_t payload_offset = 0;           // @52 (4B)
    uint32_t payload_len = 0;              // @56 (4B)
    uint32_t reserved = 0;                 // @60 (4B)
};

struct FrameV2 {
    FrameHeaderV2 header{};
    std::vector<BatchEntryV2> entries{};
    std::vector<uint8_t> payload_region{};
};

[[nodiscard]] inline constexpr bool is_valid_frame_type_v2(uint16_t raw) noexcept {
    return raw >= static_cast<uint16_t>(FrameTypeV2::HELLO) &&
           raw <= static_cast<uint16_t>(FrameTypeV2::ERROR);
}

[[nodiscard]] inline constexpr bool is_valid_dtype_v2(uint8_t raw) noexcept {
    return raw >= static_cast<uint8_t>(WireDtypeV2::F32) &&
           raw <= static_cast<uint8_t>(WireDtypeV2::BF16);
}

[[nodiscard]] inline constexpr bool is_valid_phase_v2(uint8_t raw) noexcept {
    return raw == static_cast<uint8_t>(BatchPhaseV2::PREFILL) ||
           raw == static_cast<uint8_t>(BatchPhaseV2::DECODE);
}

[[nodiscard]] inline constexpr std::size_t dtype_size_bytes_v2(WireDtypeV2 dtype) noexcept {
    switch (dtype) {
        case WireDtypeV2::F32:
            return 4u;
        case WireDtypeV2::F16:
        case WireDtypeV2::BF16:
            return 2u;
    }
    return 0u;
}

[[nodiscard]] inline constexpr bool expected_activation_payload_bytes_v2(
    uint32_t token_count,
    uint32_t n_embd,
    WireDtypeV2 dtype,
    uint64_t& out_bytes) noexcept {
    const std::size_t elem_size = dtype_size_bytes_v2(dtype);
    if (elem_size == 0u) {
        out_bytes = 0u;
        return false;
    }
    const uint64_t tc = static_cast<uint64_t>(token_count);
    const uint64_t ne = static_cast<uint64_t>(n_embd);
    if (ne != 0u && tc > std::numeric_limits<uint64_t>::max() / ne) {
        out_bytes = 0u;
        return false;
    }
    const uint64_t elems = tc * ne;
    const uint64_t eb = static_cast<uint64_t>(elem_size);
    if (elems > std::numeric_limits<uint64_t>::max() / eb) {
        out_bytes = 0u;
        return false;
    }
    out_bytes = elems * eb;
    return true;
}

[[nodiscard]] inline constexpr uint32_t align_up_v2(uint32_t value) noexcept {
    const uint32_t mask = static_cast<uint32_t>(kWireV2PayloadAlignment - 1u);
    return (value + mask) & ~mask;
}

// Distinguishes GPMS v1 (54-byte header) vs v2 (64-byte header).
// Returns 1, 2, or 0 if invalid magic, unsupported version, or buffer too short.
[[nodiscard]] inline uint16_t detect_gpms_version(const uint8_t* data, std::size_t len) noexcept {
    if (data == nullptr || len < 6u) {
        return 0u;
    }
    const uint32_t magic = detail::read_le_u32(data);
    if (magic != kWireV2Magic) {
        return 0u;
    }
    const uint16_t version = detail::read_le_u16(data + 4);
    if (version == kWireVersion && len >= kWireHeaderSize) {
        return 1u;
    }
    if (version == kWireV2Version && len >= kWireV2HeaderSize) {
        return 2u;
    }
    return 0u;
}

[[nodiscard]] inline bool validate_header_v2(const FrameHeaderV2& header,
                                             ValidationErrorV2& out_error) noexcept {
    if (header.magic != kWireV2Magic) {
        out_error = ValidationErrorV2::INVALID_MAGIC;
        return false;
    }
    if (header.version != kWireV2Version) {
        out_error = ValidationErrorV2::UNSUPPORTED_VERSION;
        return false;
    }
    if (header.header_len != static_cast<uint16_t>(kWireV2HeaderSize)) {
        out_error = ValidationErrorV2::INVALID_HEADER_LEN;
        return false;
    }
    if (!is_valid_frame_type_v2(static_cast<uint16_t>(header.frame_type))) {
        out_error = ValidationErrorV2::INVALID_FRAME_TYPE;
        return false;
    }
    if (static_cast<uint64_t>(header.body_len) > kWireV2MaxBodyBytes) {
        out_error = ValidationErrorV2::BODY_TOO_LARGE;
        return false;
    }
    if (header.entry_len != static_cast<uint16_t>(kWireV2EntrySize)) {
        out_error = ValidationErrorV2::INVALID_ENTRY_LEN;
        return false;
    }
    const uint64_t entry_table_bytes =
        static_cast<uint64_t>(header.entry_count) * static_cast<uint64_t>(kWireV2EntrySize);
    if (entry_table_bytes > static_cast<uint64_t>(header.body_len)) {
        out_error = ValidationErrorV2::ENTRY_TABLE_OUT_OF_BOUNDS;
        return false;
    }
    if (!is_valid_dtype_v2(static_cast<uint8_t>(header.dtype))) {
        out_error = ValidationErrorV2::INVALID_DTYPE;
        return false;
    }
    out_error = ValidationErrorV2::NONE;
    return true;
}

inline void encode_header_v2(const FrameHeaderV2& header,
                             std::array<uint8_t, kWireV2HeaderSize>& out) noexcept {
    detail::write_le_u32(out.data() + 0, header.magic);
    detail::write_le_u16(out.data() + 4, header.version);
    detail::write_le_u16(out.data() + 6, header.header_len);
    detail::write_le_u16(out.data() + 8, static_cast<uint16_t>(header.frame_type));
    detail::write_le_u16(out.data() + 10, header.flags);
    detail::write_le_u32(out.data() + 12, header.body_len);
    std::copy(header.pipeline_id.begin(), header.pipeline_id.end(), out.data() + 16);
    detail::write_le_u64(out.data() + 32, header.pipeline_generation_id);
    detail::write_le_u64(out.data() + 40, header.batch_id);
    detail::write_le_u32(out.data() + 48, header.entry_count);
    detail::write_le_u16(out.data() + 52, header.entry_len);
    out[54] = header.stage_index;
    out[55] = static_cast<uint8_t>(header.dtype);
    detail::write_le_u64(out.data() + 56, header.link_seq);
}

[[nodiscard]] inline bool decode_header_v2(const uint8_t* buffer,
                                           std::size_t size,
                                           FrameHeaderV2& out_header,
                                           ValidationErrorV2& out_error) noexcept {
    if (buffer == nullptr || size < kWireV2HeaderSize) {
        out_error = ValidationErrorV2::BUFFER_TOO_SHORT;
        return false;
    }

    out_header.magic = detail::read_le_u32(buffer + 0);
    out_header.version = detail::read_le_u16(buffer + 4);
    out_header.header_len = detail::read_le_u16(buffer + 6);
    out_header.frame_type = static_cast<FrameTypeV2>(detail::read_le_u16(buffer + 8));
    out_header.flags = detail::read_le_u16(buffer + 10);
    out_header.body_len = detail::read_le_u32(buffer + 12);
    std::copy_n(buffer + 16, 16, out_header.pipeline_id.begin());
    out_header.pipeline_generation_id = detail::read_le_u64(buffer + 32);
    out_header.batch_id = detail::read_le_u64(buffer + 40);
    out_header.entry_count = detail::read_le_u32(buffer + 48);
    out_header.entry_len = detail::read_le_u16(buffer + 52);
    out_header.stage_index = buffer[54];
    out_header.dtype = static_cast<WireDtypeV2>(buffer[55]);
    out_header.link_seq = detail::read_le_u64(buffer + 56);

    return validate_header_v2(out_header, out_error);
}

inline void encode_entry_v2(const BatchEntryV2& entry,
                            std::array<uint8_t, kWireV2EntrySize>& out) noexcept {
    std::copy(entry.session_id.begin(), entry.session_id.end(), out.data() + 0);
    std::copy(entry.turn_id.begin(), entry.turn_id.end(), out.data() + 16);
    detail::write_le_u32(out.data() + 32, entry.sequence_id);
    detail::write_le_u32(out.data() + 36, entry.sequence_pos);
    detail::write_le_u32(out.data() + 40, entry.token_count);
    detail::write_le_u32(out.data() + 44, entry.token_index);
    out[48] = static_cast<uint8_t>(entry.phase);
    out[49] = entry.entry_flags;
    detail::write_le_u16(out.data() + 50, entry.status);
    detail::write_le_u32(out.data() + 52, entry.payload_offset);
    detail::write_le_u32(out.data() + 56, entry.payload_len);
    detail::write_le_u32(out.data() + 60, entry.reserved);
}

[[nodiscard]] inline bool decode_entry_v2(const uint8_t* buffer,
                                          std::size_t size,
                                          BatchEntryV2& out_entry,
                                          ValidationErrorV2& out_error) noexcept {
    if (buffer == nullptr || size < kWireV2EntrySize) {
        out_error = ValidationErrorV2::BUFFER_TOO_SHORT;
        return false;
    }

    std::copy_n(buffer + 0, 16, out_entry.session_id.begin());
    std::copy_n(buffer + 16, 16, out_entry.turn_id.begin());
    out_entry.sequence_id = detail::read_le_u32(buffer + 32);
    out_entry.sequence_pos = detail::read_le_u32(buffer + 36);
    out_entry.token_count = detail::read_le_u32(buffer + 40);
    out_entry.token_index = detail::read_le_u32(buffer + 44);
    out_entry.phase = static_cast<BatchPhaseV2>(buffer[48]);
    out_entry.entry_flags = buffer[49];
    out_entry.status = detail::read_le_u16(buffer + 50);
    out_entry.payload_offset = detail::read_le_u32(buffer + 52);
    out_entry.payload_len = detail::read_le_u32(buffer + 56);
    out_entry.reserved = detail::read_le_u32(buffer + 60);

    if (!is_valid_phase_v2(static_cast<uint8_t>(out_entry.phase))) {
        out_error = ValidationErrorV2::INVALID_PHASE;
        return false;
    }
    out_error = ValidationErrorV2::NONE;
    return true;
}

[[nodiscard]] inline bool validate_entries_v2(const FrameHeaderV2& header,
                                              const std::vector<BatchEntryV2>& entries,
                                              ValidationErrorV2& out_error,
                                              uint32_t expected_n_embd = 0u) {
    if (entries.size() != static_cast<std::size_t>(header.entry_count)) {
        out_error = ValidationErrorV2::ENTRY_TABLE_OUT_OF_BOUNDS;
        return false;
    }

    const uint64_t entry_table_bytes =
        static_cast<uint64_t>(header.entry_count) * static_cast<uint64_t>(kWireV2EntrySize);
    if (entry_table_bytes > static_cast<uint64_t>(header.body_len)) {
        out_error = ValidationErrorV2::ENTRY_TABLE_OUT_OF_BOUNDS;
        return false;
    }
    const uint64_t payload_region_size = static_cast<uint64_t>(header.body_len) - entry_table_bytes;
    const std::size_t elem_size = dtype_size_bytes_v2(header.dtype);
    if (elem_size == 0u) {
        out_error = ValidationErrorV2::INVALID_DTYPE;
        return false;
    }

    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(entries.size());

    for (const BatchEntryV2& entry : entries) {
        if (!is_valid_phase_v2(static_cast<uint8_t>(entry.phase))) {
            out_error = ValidationErrorV2::INVALID_PHASE;
            return false;
        }
        if ((entry.payload_offset % static_cast<uint32_t>(kWireV2PayloadAlignment)) != 0u) {
            out_error = ValidationErrorV2::UNALIGNED_PAYLOAD_OFFSET;
            return false;
        }
        const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
        const uint64_t len = static_cast<uint64_t>(entry.payload_len);
        if (offset > payload_region_size || len > payload_region_size - offset) {
            out_error = ValidationErrorV2::PAYLOAD_OUT_OF_BOUNDS;
            return false;
        }

        const bool is_skipped = (entry.entry_flags & ENTRY_FLAG_SKIPPED) != 0u;
        if (header.frame_type == FrameTypeV2::TOKEN_ID) {
            if (is_skipped) {
                if (entry.payload_len != 0u && entry.payload_len != 4u) {
                    out_error = ValidationErrorV2::INVALID_PAYLOAD_LENGTH;
                    return false;
                }
            } else if (entry.payload_len != 4u) {
                out_error = ValidationErrorV2::INVALID_PAYLOAD_LENGTH;
                return false;
            }
        } else if (header.frame_type == FrameTypeV2::ACTIVATIONS && !is_skipped) {
            if (expected_n_embd > 0u) {
                uint64_t expected_bytes = 0u;
                if (!expected_activation_payload_bytes_v2(
                        entry.token_count, expected_n_embd, header.dtype, expected_bytes) ||
                    len != expected_bytes) {
                    out_error = ValidationErrorV2::INVALID_PAYLOAD_LENGTH;
                    return false;
                }
            } else if (entry.token_count > 0u) {
                const uint64_t min_stride =
                    static_cast<uint64_t>(entry.token_count) * static_cast<uint64_t>(elem_size);
                if (len == 0u || (len % min_stride) != 0u) {
                    out_error = ValidationErrorV2::INVALID_PAYLOAD_LENGTH;
                    return false;
                }
            }
        }

        if (len > 0u) {
            spans.emplace_back(offset, offset + len);
        }
    }

    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1].second) {
            out_error = ValidationErrorV2::OVERLAPPING_PAYLOAD;
            return false;
        }
    }

    out_error = ValidationErrorV2::NONE;
    return true;
}

[[nodiscard]] inline bool encode_frame_v2(const FrameHeaderV2& header_in,
                                          const std::vector<BatchEntryV2>& entries,
                                          const std::vector<uint8_t>& payload_region,
                                          std::vector<uint8_t>& out_bytes,
                                          ValidationErrorV2& out_error,
                                          uint32_t expected_n_embd = 0u) {
    const uint64_t entry_table_bytes =
        static_cast<uint64_t>(entries.size()) * static_cast<uint64_t>(kWireV2EntrySize);
    const uint64_t total_body = entry_table_bytes + static_cast<uint64_t>(payload_region.size());
    if (entries.size() > std::numeric_limits<uint32_t>::max() ||
        total_body > kWireV2MaxBodyBytes ||
        total_body > std::numeric_limits<uint32_t>::max()) {
        out_error = ValidationErrorV2::BODY_TOO_LARGE;
        return false;
    }

    FrameHeaderV2 header = header_in;
    header.magic = kWireV2Magic;
    header.version = kWireV2Version;
    header.header_len = static_cast<uint16_t>(kWireV2HeaderSize);
    header.entry_len = static_cast<uint16_t>(kWireV2EntrySize);
    header.entry_count = static_cast<uint32_t>(entries.size());
    header.body_len = static_cast<uint32_t>(total_body);

    if (!validate_header_v2(header, out_error)) {
        return false;
    }
    if (!validate_entries_v2(header, entries, out_error, expected_n_embd)) {
        return false;
    }

    out_bytes.resize(kWireV2HeaderSize + static_cast<std::size_t>(total_body));

    std::array<uint8_t, kWireV2HeaderSize> raw_header{};
    encode_header_v2(header, raw_header);
    std::copy(raw_header.begin(), raw_header.end(), out_bytes.begin());

    std::size_t cursor = kWireV2HeaderSize;
    for (const BatchEntryV2& entry : entries) {
        std::array<uint8_t, kWireV2EntrySize> raw_entry{};
        encode_entry_v2(entry, raw_entry);
        std::copy(raw_entry.begin(),
                  raw_entry.end(),
                  out_bytes.begin() + static_cast<std::ptrdiff_t>(cursor));
        cursor += kWireV2EntrySize;
    }

    if (!payload_region.empty()) {
        std::copy(payload_region.begin(),
                  payload_region.end(),
                  out_bytes.begin() + static_cast<std::ptrdiff_t>(cursor));
    }

    out_error = ValidationErrorV2::NONE;
    return true;
}

[[nodiscard]] inline bool decode_frame_v2(const uint8_t* buffer,
                                          std::size_t size,
                                          FrameV2& out_frame,
                                          ValidationErrorV2& out_error,
                                          uint32_t expected_n_embd = 0u) {
    out_frame = FrameV2{};
    if (!decode_header_v2(buffer, size, out_frame.header, out_error)) {
        return false;
    }

    const std::size_t total_needed =
        kWireV2HeaderSize + static_cast<std::size_t>(out_frame.header.body_len);
    if (size < total_needed) {
        out_error = ValidationErrorV2::BUFFER_TOO_SHORT;
        return false;
    }

    const std::size_t entry_count = static_cast<std::size_t>(out_frame.header.entry_count);
    out_frame.entries.resize(entry_count);

    std::size_t cursor = kWireV2HeaderSize;
    for (std::size_t i = 0; i < entry_count; ++i) {
        if (!decode_entry_v2(buffer + cursor, size - cursor, out_frame.entries[i], out_error)) {
            out_frame = FrameV2{};
            return false;
        }
        cursor += kWireV2EntrySize;
    }

    if (!validate_entries_v2(out_frame.header, out_frame.entries, out_error, expected_n_embd)) {
        out_frame = FrameV2{};
        return false;
    }

    const std::size_t payload_size = total_needed - cursor;
    out_frame.payload_region.resize(payload_size);
    if (payload_size > 0u) {
        std::copy_n(buffer + cursor, payload_size, out_frame.payload_region.begin());
    }

    out_error = ValidationErrorV2::NONE;
    return true;
}

} // namespace gpumesh
