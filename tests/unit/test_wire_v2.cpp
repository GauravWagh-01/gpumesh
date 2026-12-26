#include <array>
#include <cstdint>
#include <iostream>
#include <vector>

#include "gpumesh/wire_protocol.hpp"
#include "gpumesh/wire_protocol_v2.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

static_assert(gpumesh::kWireV2HeaderSize == 64u, "GPMS v2 header must be 64 bytes");
static_assert(gpumesh::kWireV2EntrySize == 64u, "GPMS v2 entry must be 64 bytes");
static_assert(gpumesh::kWireV2Magic == 0x47504D53u, "GPMS v2 magic must be 0x47504D53");
static_assert(gpumesh::kWireV2Version == 2u, "GPMS v2 version must be 2");
static_assert(gpumesh::kWireV2MaxBodyBytes == 64ULL * 1024ULL * 1024ULL,
              "GPMS v2 max body must be 64 MiB");
static_assert(gpumesh::kWireV2PayloadAlignment == 64u,
              "GPMS v2 payload alignment must be 64 bytes");

std::array<uint8_t, 16> make_id(uint8_t seed) {
    std::array<uint8_t, 16> id{};
    for (std::size_t i = 0; i < id.size(); ++i) {
        id[i] = static_cast<uint8_t>(seed + i);
    }
    return id;
}

void test_header_roundtrip_and_little_endian() {
    gpumesh::FrameHeaderV2 header{};
    header.magic = gpumesh::kWireV2Magic;
    header.version = gpumesh::kWireV2Version;
    header.header_len = static_cast<uint16_t>(gpumesh::kWireV2HeaderSize);
    header.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
    header.flags = 0x1234u;
    header.body_len = 256u;
    header.pipeline_id = make_id(0x10u);
    header.pipeline_generation_id = 0x0102030405060708ULL;
    header.batch_id = 0x1112131415161718ULL;
    header.entry_count = 2u;
    header.entry_len = static_cast<uint16_t>(gpumesh::kWireV2EntrySize);
    header.stage_index = 3u;
    header.dtype = gpumesh::WireDtypeV2::BF16;
    header.link_seq = 0x2122232425262728ULL;

    std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw{};
    gpumesh::encode_header_v2(header, raw);

    // Magic "GPMS" (0x47504D53) in little-endian: 'S','M','P','G'
    CHECK(raw[0] == 0x53u);
    CHECK(raw[1] == 0x4Du);
    CHECK(raw[2] == 0x50u);
    CHECK(raw[3] == 0x47u);

    // Version = 2 LE @4
    CHECK(raw[4] == 0x02u);
    CHECK(raw[5] == 0x00u);

    // header_len = 64 LE @6
    CHECK(raw[6] == 64u);
    CHECK(raw[7] == 0u);

    // frame_type = ACTIVATIONS (2) LE @8
    CHECK(raw[8] == 2u);
    CHECK(raw[9] == 0u);

    // flags = 0x1234 LE @10
    CHECK(raw[10] == 0x34u);
    CHECK(raw[11] == 0x12u);

    // body_len = 256 LE @12
    CHECK(raw[12] == 0x00u);
    CHECK(raw[13] == 0x01u);
    CHECK(raw[14] == 0x00u);
    CHECK(raw[15] == 0x00u);

    // stage_index @54, dtype @55
    CHECK(raw[54] == 3u);
    CHECK(raw[55] == static_cast<uint8_t>(gpumesh::WireDtypeV2::BF16));

    gpumesh::FrameHeaderV2 decoded{};
    gpumesh::ValidationErrorV2 err = gpumesh::ValidationErrorV2::NONE;
    CHECK(gpumesh::decode_header_v2(raw.data(), raw.size(), decoded, err));
    CHECK(err == gpumesh::ValidationErrorV2::NONE);
    CHECK(decoded.magic == header.magic);
    CHECK(decoded.version == header.version);
    CHECK(decoded.header_len == header.header_len);
    CHECK(decoded.frame_type == header.frame_type);
    CHECK(decoded.flags == header.flags);
    CHECK(decoded.body_len == header.body_len);
    CHECK(decoded.pipeline_id == header.pipeline_id);
    CHECK(decoded.pipeline_generation_id == header.pipeline_generation_id);
    CHECK(decoded.batch_id == header.batch_id);
    CHECK(decoded.entry_count == header.entry_count);
    CHECK(decoded.entry_len == header.entry_len);
    CHECK(decoded.stage_index == header.stage_index);
    CHECK(decoded.dtype == header.dtype);
    CHECK(decoded.link_seq == header.link_seq);
}

void test_entry_roundtrip() {
    gpumesh::BatchEntryV2 entry{};
    entry.session_id = make_id(0x30u);
    entry.turn_id = make_id(0x50u);
    entry.sequence_id = 7u;
    entry.sequence_pos = 128u;
    entry.token_count = 16u;
    entry.token_index = 4u;
    entry.phase = gpumesh::BatchPhaseV2::DECODE;
    entry.entry_flags = gpumesh::ENTRY_FLAG_OUTPUT_REQUESTED | gpumesh::ENTRY_FLAG_TRUNCATE;
    entry.status = 0x0201u;
    entry.payload_offset = 64u;
    entry.payload_len = 512u;
    entry.reserved = 0u;

    std::array<uint8_t, gpumesh::kWireV2EntrySize> raw{};
    gpumesh::encode_entry_v2(entry, raw);

    CHECK(raw[48] == static_cast<uint8_t>(gpumesh::BatchPhaseV2::DECODE));
    CHECK(raw[49] == (gpumesh::ENTRY_FLAG_OUTPUT_REQUESTED | gpumesh::ENTRY_FLAG_TRUNCATE));
    CHECK(raw[52] == 64u);

    gpumesh::BatchEntryV2 decoded{};
    gpumesh::ValidationErrorV2 err = gpumesh::ValidationErrorV2::NONE;
    CHECK(gpumesh::decode_entry_v2(raw.data(), raw.size(), decoded, err));
    CHECK(err == gpumesh::ValidationErrorV2::NONE);
    CHECK(decoded.session_id == entry.session_id);
    CHECK(decoded.turn_id == entry.turn_id);
    CHECK(decoded.sequence_id == entry.sequence_id);
    CHECK(decoded.sequence_pos == entry.sequence_pos);
    CHECK(decoded.token_count == entry.token_count);
    CHECK(decoded.token_index == entry.token_index);
    CHECK(decoded.phase == entry.phase);
    CHECK(decoded.entry_flags == entry.entry_flags);
    CHECK(decoded.status == entry.status);
    CHECK(decoded.payload_offset == entry.payload_offset);
    CHECK(decoded.payload_len == entry.payload_len);
    CHECK(decoded.reserved == entry.reserved);
}

void test_mixed_batch_and_inv2_separation() {
    // INV-2: ACTIVATIONS, TOKEN_ID, and DECODE_COMPLETE are sent in separate frames,
    // while a single ACTIVATIONS frame can mix PREFILL and DECODE entries.
    constexpr uint32_t kNEmbd = 16u;

    // 1) Mixed PREFILL (4 tokens) + DECODE (1 token) in one ACTIVATIONS frame (F16: 2B/elem)
    gpumesh::FrameHeaderV2 act_header{};
    act_header.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
    act_header.batch_id = 42u;
    act_header.stage_index = 1u;
    act_header.dtype = gpumesh::WireDtypeV2::F16;
    act_header.link_seq = 100u;

    gpumesh::BatchEntryV2 prefill_entry{};
    prefill_entry.session_id = make_id(0x01u);
    prefill_entry.turn_id = make_id(0x11u);
    prefill_entry.sequence_id = 1u;
    prefill_entry.sequence_pos = 0u;
    prefill_entry.token_count = 4u;
    prefill_entry.phase = gpumesh::BatchPhaseV2::PREFILL;
    prefill_entry.entry_flags = gpumesh::ENTRY_FLAG_OUTPUT_REQUESTED;
    prefill_entry.payload_offset = 0u;
    prefill_entry.payload_len = 4u * kNEmbd * 2u; // 128 bytes

    gpumesh::BatchEntryV2 decode_entry{};
    decode_entry.session_id = make_id(0x02u);
    decode_entry.turn_id = make_id(0x12u);
    decode_entry.sequence_id = 2u;
    decode_entry.sequence_pos = 31u;
    decode_entry.token_count = 1u;
    decode_entry.phase = gpumesh::BatchPhaseV2::DECODE;
    decode_entry.entry_flags = gpumesh::ENTRY_FLAG_OUTPUT_REQUESTED;
    decode_entry.payload_offset = gpumesh::align_up_v2(prefill_entry.payload_len); // 128
    decode_entry.payload_len = 1u * kNEmbd * 2u; // 32 bytes

    std::vector<uint8_t> act_payload(decode_entry.payload_offset + decode_entry.payload_len, 0xABu);
    std::vector<uint8_t> act_bytes;
    gpumesh::ValidationErrorV2 err = gpumesh::ValidationErrorV2::NONE;
    CHECK(gpumesh::encode_frame_v2(
        act_header, {prefill_entry, decode_entry}, act_payload, act_bytes, err, kNEmbd));
    CHECK(err == gpumesh::ValidationErrorV2::NONE);

    gpumesh::FrameV2 decoded_act{};
    CHECK(gpumesh::decode_frame_v2(act_bytes.data(), act_bytes.size(), decoded_act, err, kNEmbd));
    CHECK(err == gpumesh::ValidationErrorV2::NONE);
    CHECK(decoded_act.entries.size() == 2u);
    CHECK(decoded_act.entries[0].phase == gpumesh::BatchPhaseV2::PREFILL);
    CHECK(decoded_act.entries[1].phase == gpumesh::BatchPhaseV2::DECODE);
    CHECK(decoded_act.entries[1].payload_offset % gpumesh::kWireV2PayloadAlignment == 0u);

    // 2) Separate TOKEN_ID frame for batch_id=42
    gpumesh::FrameHeaderV2 tok_header{};
    tok_header.frame_type = gpumesh::FrameTypeV2::TOKEN_ID;
    tok_header.batch_id = 42u;
    tok_header.link_seq = 101u;

    gpumesh::BatchEntryV2 tok_entry{};
    tok_entry.session_id = make_id(0x02u);
    tok_entry.turn_id = make_id(0x12u);
    tok_entry.sequence_id = 2u;
    tok_entry.sequence_pos = 31u;
    tok_entry.token_count = 1u;
    tok_entry.phase = gpumesh::BatchPhaseV2::DECODE;
    tok_entry.payload_offset = 0u;
    tok_entry.payload_len = 4u;

    std::vector<uint8_t> tok_payload(4u, 0u);
    gpumesh::detail::write_le_u32(tok_payload.data(), 128009u);
    std::vector<uint8_t> tok_bytes;
    CHECK(gpumesh::encode_frame_v2(tok_header, {tok_entry}, tok_payload, tok_bytes, err));
    CHECK(err == gpumesh::ValidationErrorV2::NONE);

    gpumesh::FrameV2 decoded_tok{};
    CHECK(gpumesh::decode_frame_v2(tok_bytes.data(), tok_bytes.size(), decoded_tok, err));
    CHECK(gpumesh::detail::read_le_u32(decoded_tok.payload_region.data()) == 128009u);

    // 3) Separate DECODE_COMPLETE frame for batch_id=42
    gpumesh::FrameHeaderV2 done_header{};
    done_header.frame_type = gpumesh::FrameTypeV2::DECODE_COMPLETE;
    done_header.batch_id = 42u;
    done_header.link_seq = 102u;

    gpumesh::BatchEntryV2 done_entry{};
    done_entry.session_id = make_id(0x02u);
    done_entry.turn_id = make_id(0x12u);
    done_entry.phase = gpumesh::BatchPhaseV2::DECODE;
    done_entry.payload_offset = 0u;
    done_entry.payload_len = 0u;

    std::vector<uint8_t> done_bytes;
    CHECK(gpumesh::encode_frame_v2(done_header, {done_entry}, {}, done_bytes, err));
    CHECK(err == gpumesh::ValidationErrorV2::NONE);

    gpumesh::FrameV2 decoded_done{};
    CHECK(gpumesh::decode_frame_v2(done_bytes.data(), done_bytes.size(), decoded_done, err));
    CHECK(decoded_done.header.frame_type == gpumesh::FrameTypeV2::DECODE_COMPLETE);
}

void test_validation_rejections() {
    gpumesh::ValidationErrorV2 err = gpumesh::ValidationErrorV2::NONE;

    // 1) body_len > 64 MiB
    {
        gpumesh::FrameHeaderV2 bad_hdr{};
        bad_hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        bad_hdr.body_len = static_cast<uint32_t>(gpumesh::kWireV2MaxBodyBytes + 64ULL);
        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw{};
        gpumesh::encode_header_v2(bad_hdr, raw);

        gpumesh::FrameHeaderV2 out{};
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::BODY_TOO_LARGE);
    }

    // 2) Unaligned payload_offset (not a multiple of 64)
    {
        gpumesh::FrameHeaderV2 hdr{};
        hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        hdr.dtype = gpumesh::WireDtypeV2::F32;
        hdr.entry_count = 1u;
        hdr.body_len = 64u + 64u;

        gpumesh::BatchEntryV2 e{};
        e.phase = gpumesh::BatchPhaseV2::DECODE;
        e.token_count = 1u;
        e.payload_offset = 32u; // unaligned!
        e.payload_len = 16u;

        std::vector<uint8_t> raw(gpumesh::kWireV2HeaderSize + hdr.body_len, 0u);
        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw_hdr{};
        std::array<uint8_t, gpumesh::kWireV2EntrySize> raw_ent{};
        gpumesh::encode_header_v2(hdr, raw_hdr);
        gpumesh::encode_entry_v2(e, raw_ent);
        std::copy(raw_hdr.begin(), raw_hdr.end(), raw.begin());
        std::copy(raw_ent.begin(), raw_ent.end(), raw.begin() + gpumesh::kWireV2HeaderSize);

        gpumesh::FrameV2 out{};
        CHECK(!gpumesh::decode_frame_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::UNALIGNED_PAYLOAD_OFFSET);
    }

    // 3) Overlapping payload_offset / payload_len
    {
        gpumesh::FrameHeaderV2 hdr{};
        hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        hdr.dtype = gpumesh::WireDtypeV2::F32;
        hdr.entry_count = 2u;
        hdr.body_len = 128u + 192u;

        gpumesh::BatchEntryV2 e0{};
        e0.phase = gpumesh::BatchPhaseV2::PREFILL;
        e0.token_count = 2u;
        e0.payload_offset = 0u;
        e0.payload_len = 128u; // [0, 128)

        gpumesh::BatchEntryV2 e1{};
        e1.phase = gpumesh::BatchPhaseV2::DECODE;
        e1.token_count = 1u;
        e1.payload_offset = 64u; // [64, 128) overlaps e0!
        e1.payload_len = 64u;

        std::vector<uint8_t> raw(gpumesh::kWireV2HeaderSize + hdr.body_len, 0u);
        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw_hdr{};
        std::array<uint8_t, gpumesh::kWireV2EntrySize> raw_e0{};
        std::array<uint8_t, gpumesh::kWireV2EntrySize> raw_e1{};
        gpumesh::encode_header_v2(hdr, raw_hdr);
        gpumesh::encode_entry_v2(e0, raw_e0);
        gpumesh::encode_entry_v2(e1, raw_e1);
        std::copy(raw_hdr.begin(), raw_hdr.end(), raw.begin());
        std::copy(raw_e0.begin(), raw_e0.end(), raw.begin() + 64);
        std::copy(raw_e1.begin(), raw_e1.end(), raw.begin() + 128);

        gpumesh::FrameV2 out{};
        CHECK(!gpumesh::decode_frame_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::OVERLAPPING_PAYLOAD);
    }

    // 4) TOKEN_ID with payload_len != 4
    {
        gpumesh::FrameHeaderV2 hdr{};
        hdr.frame_type = gpumesh::FrameTypeV2::TOKEN_ID;
        gpumesh::BatchEntryV2 e{};
        e.phase = gpumesh::BatchPhaseV2::DECODE;
        e.payload_offset = 0u;
        e.payload_len = 8u;

        std::vector<uint8_t> out_bytes;
        CHECK(!gpumesh::encode_frame_v2(hdr, {e}, std::vector<uint8_t>(8u, 0u), out_bytes, err));
        CHECK(err == gpumesh::ValidationErrorV2::INVALID_PAYLOAD_LENGTH);
    }

    // 5) Truncated header (< 64 bytes) and truncated frame body
    {
        gpumesh::FrameHeaderV2 hdr{};
        hdr.frame_type = gpumesh::FrameTypeV2::PING;
        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw{};
        gpumesh::encode_header_v2(hdr, raw);
        gpumesh::FrameHeaderV2 out{};
        CHECK(!gpumesh::decode_header_v2(raw.data(), gpumesh::kWireV2HeaderSize - 1u, out, err));
        CHECK(err == gpumesh::ValidationErrorV2::BUFFER_TOO_SHORT);
        CHECK(!gpumesh::decode_header_v2(nullptr, gpumesh::kWireV2HeaderSize, out, err));
        CHECK(err == gpumesh::ValidationErrorV2::BUFFER_TOO_SHORT);

        gpumesh::FrameHeaderV2 frame_hdr{};
        frame_hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        frame_hdr.dtype = gpumesh::WireDtypeV2::F32;
        frame_hdr.entry_count = 1u;
        frame_hdr.body_len = gpumesh::kWireV2EntrySize;
        gpumesh::encode_header_v2(frame_hdr, raw);
        gpumesh::FrameV2 decoded{};
        CHECK(!gpumesh::decode_frame_v2(raw.data(), raw.size(), decoded, err));
        CHECK(err == gpumesh::ValidationErrorV2::BUFFER_TOO_SHORT);
    }

    // 6) Header validation: bad magic, version, header_len, frame_type, entry_len, dtype
    {
        gpumesh::FrameHeaderV2 hdr{};
        hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw{};
        gpumesh::FrameHeaderV2 out{};

        hdr.magic = 0xDEADBEEFu;
        gpumesh::encode_header_v2(hdr, raw);
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::INVALID_MAGIC);

        hdr.magic = gpumesh::kWireV2Magic;
        hdr.version = 3u;
        gpumesh::encode_header_v2(hdr, raw);
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::UNSUPPORTED_VERSION);

        hdr.version = gpumesh::kWireV2Version;
        hdr.header_len = 32u;
        gpumesh::encode_header_v2(hdr, raw);
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::INVALID_HEADER_LEN);

        hdr.header_len = static_cast<uint16_t>(gpumesh::kWireV2HeaderSize);
        hdr.frame_type = static_cast<gpumesh::FrameTypeV2>(99u);
        gpumesh::encode_header_v2(hdr, raw);
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::INVALID_FRAME_TYPE);

        hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        hdr.entry_len = 32u;
        gpumesh::encode_header_v2(hdr, raw);
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::INVALID_ENTRY_LEN);

        hdr.entry_len = static_cast<uint16_t>(gpumesh::kWireV2EntrySize);
        hdr.entry_count = 2u;
        hdr.body_len = gpumesh::kWireV2EntrySize; // too small for 2-entry table
        gpumesh::encode_header_v2(hdr, raw);
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::ENTRY_TABLE_OUT_OF_BOUNDS);

        hdr.entry_count = 0u;
        hdr.body_len = 0u;
        hdr.dtype = static_cast<gpumesh::WireDtypeV2>(99u);
        gpumesh::encode_header_v2(hdr, raw);
        CHECK(!gpumesh::decode_header_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::INVALID_DTYPE);
    }

    // 7) Entry phase and payload bounds validation
    {
        gpumesh::FrameHeaderV2 hdr{};
        hdr.frame_type = gpumesh::FrameTypeV2::ACTIVATIONS;
        hdr.dtype = gpumesh::WireDtypeV2::F32;
        hdr.entry_count = 1u;
        hdr.body_len = 128u;

        gpumesh::BatchEntryV2 bad_phase{};
        bad_phase.token_count = 1u;
        bad_phase.phase = static_cast<gpumesh::BatchPhaseV2>(99u);
        bad_phase.payload_offset = 0u;
        bad_phase.payload_len = 64u;

        std::vector<uint8_t> raw(gpumesh::kWireV2HeaderSize + hdr.body_len, 0u);
        std::array<uint8_t, gpumesh::kWireV2HeaderSize> raw_hdr{};
        std::array<uint8_t, gpumesh::kWireV2EntrySize> raw_ent{};
        gpumesh::encode_header_v2(hdr, raw_hdr);
        gpumesh::encode_entry_v2(bad_phase, raw_ent);
        std::copy(raw_hdr.begin(), raw_hdr.end(), raw.begin());
        std::copy(raw_ent.begin(), raw_ent.end(), raw.begin() + gpumesh::kWireV2HeaderSize);

        gpumesh::FrameV2 out{};
        CHECK(!gpumesh::decode_frame_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::INVALID_PHASE);

        gpumesh::BatchEntryV2 bad_bounds{};
        bad_bounds.token_count = 1u;
        bad_bounds.phase = gpumesh::BatchPhaseV2::DECODE;
        bad_bounds.payload_offset = 64u;
        bad_bounds.payload_len = 128u; // exceeds 64-byte payload region
        gpumesh::encode_entry_v2(bad_bounds, raw_ent);
        raw.assign(gpumesh::kWireV2HeaderSize + hdr.body_len, 0u);
        std::copy(raw_hdr.begin(), raw_hdr.end(), raw.begin());
        std::copy(raw_ent.begin(), raw_ent.end(), raw.begin() + gpumesh::kWireV2HeaderSize);
        CHECK(!gpumesh::decode_frame_v2(raw.data(), raw.size(), out, err));
        CHECK(err == gpumesh::ValidationErrorV2::PAYLOAD_OUT_OF_BOUNDS);
    }
}

void test_detect_gpms_version() {
    // v1 (54-byte header)
    gpumesh::FrameHeader v1_hdr{};
    std::array<uint8_t, gpumesh::kWireHeaderSize> v1_raw{};
    gpumesh::encode_header(v1_hdr, v1_raw);
    CHECK(gpumesh::detect_gpms_version(v1_raw.data(), v1_raw.size()) == 1u);

    // v2 (64-byte header)
    gpumesh::FrameHeaderV2 v2_hdr{};
    std::array<uint8_t, gpumesh::kWireV2HeaderSize> v2_raw{};
    gpumesh::encode_header_v2(v2_hdr, v2_raw);
    CHECK(gpumesh::detect_gpms_version(v2_raw.data(), v2_raw.size()) == 2u);

    // Too short for v2 (54 bytes with version=2)
    CHECK(gpumesh::detect_gpms_version(v2_raw.data(), gpumesh::kWireHeaderSize) == 0u);

    // Too short (< 6 bytes) and null
    CHECK(gpumesh::detect_gpms_version(nullptr, 64u) == 0u);
    CHECK(gpumesh::detect_gpms_version(v2_raw.data(), 5u) == 0u);

    // Invalid magic
    v2_raw[0] = 0x00u;
    CHECK(gpumesh::detect_gpms_version(v2_raw.data(), v2_raw.size()) == 0u);
}

} // namespace

int main() {
    test_header_roundtrip_and_little_endian();
    test_entry_roundtrip();
    test_mixed_batch_and_inv2_separation();
    test_validation_rejections();
    test_detect_gpms_version();

    if (g_failures > 0) {
        std::cerr << "[FAIL] test_wire_v2 had " << g_failures << " failure(s)\n";
        return 1;
    }
    std::cout << "[PASS] GPMS v2 wire protocol tests passed\n";
    return 0;
}
