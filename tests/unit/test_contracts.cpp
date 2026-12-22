#include <array>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "gpumesh/compute_backend.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/wire_protocol.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

static_assert(gpumesh::kWireHeaderSize == 54u, "Wire header must be exactly 54 bytes");
static_assert(gpumesh::kWireMagic == 0x47504D53u, "Wire magic must match 0x47504D53");
static_assert(gpumesh::kWireVersion == 1u, "Wire version must be 1");
static_assert(gpumesh::kMaxPayloadBytes == 256ULL * 1024ULL * 1024ULL,
              "Max payload must be 256 MiB");

class DummyComputeBackend final : public gpumesh::IComputeBackend {
public:
    bool initialized = false;
    bool shard_loaded = false;
    bool kv_allocated = false;
    bool evicted = false;
    gpumesh::StageRole active_role = gpumesh::StageRole::FIRST;
    std::string active_session;

    bool initialize(gpumesh::StageRole role) override {
        active_role = role;
        initialized = true;
        return true;
    }

    bool load_model_shard(const gpumesh::ShardAssignment& shard) override {
        shard_loaded = !shard.model_id.empty() && shard.end_layer >= shard.start_layer;
        return shard_loaded;
    }

    bool allocate_kv_cache(const std::string& session_id,
                           const gpumesh::SessionConfig& config) override {
        active_session = session_id;
        kv_allocated = !session_id.empty() && config.context_length > 0;
        return kv_allocated;
    }

    gpumesh::ExecutionResult run_prefill(const gpumesh::ExecutionRequest& request) override {
        gpumesh::ExecutionResult result{};
        if (!request.payload.is_valid()) {
            result.status = gpumesh::ExecutionStatus::ERROR;
            result.error_code = 1;
            result.error_message = "invalid tensor payload";
            return result;
        }
        result.status = gpumesh::ExecutionStatus::OK;
        result.output_activation = request.payload;
        result.sampled_token_id = 128000;
        return result;
    }

    gpumesh::ExecutionResult run_decode_step(const gpumesh::ExecutionRequest& request) override {
        gpumesh::ExecutionResult result{};
        if (request.session_id != active_session) {
            result.status = gpumesh::ExecutionStatus::ERROR;
            result.error_code = 2;
            result.error_message = "unknown session";
            return result;
        }
        result.status = gpumesh::ExecutionStatus::STOP_EOS;
        result.sampled_token_id = 128001;
        return result;
    }

    void evict_session(const std::string& session_id) override {
        if (session_id == active_session) {
            active_session.clear();
            kv_allocated = false;
            evicted = true;
        }
    }
};

void test_header_layout_and_little_endian() {
    gpumesh::FrameHeader header{};
    header.magic = gpumesh::kWireMagic;
    header.version = gpumesh::kWireVersion;
    header.message_type = gpumesh::MessageType::ACTIVATION_DATA;
    header.session_id = 0x0102030405060708ULL;
    header.sequence_id = 0x11223344u;
    header.sequence_pos = 0x55667788u;
    header.stage_id = 0x0A0Bu;
    header.tensor_id = 0x0C0Du;
    header.data_type = gpumesh::DataType::FP16;
    header.dims = {1u, 16u, 4096u, 1u};
    header.payload_length = 131072ULL;

    std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
    gpumesh::encode_header(header, bytes);

    // Magic bytes: "GPMS" (0x47504D53) in little-endian => 0x53, 0x4D, 0x50, 0x47
    CHECK(bytes[0] == 0x53u);
    CHECK(bytes[1] == 0x4Du);
    CHECK(bytes[2] == 0x50u);
    CHECK(bytes[3] == 0x47u);

    // Version = 1 LE
    CHECK(bytes[4] == 0x01u);
    CHECK(bytes[5] == 0x00u);

    // MessageType = ACTIVATION_DATA (1) LE
    CHECK(bytes[6] == 0x01u);
    CHECK(bytes[7] == 0x00u);

    // Session ID LSB first at offset 8
    CHECK(bytes[8] == 0x08u);
    CHECK(bytes[15] == 0x01u);

    // Sequence ID LSB first at offset 16
    CHECK(bytes[16] == 0x44u);
    CHECK(bytes[19] == 0x11u);

    // Sequence Pos LSB first at offset 20
    CHECK(bytes[20] == 0x88u);
    CHECK(bytes[23] == 0x55u);

    // Stage ID at offset 24, Tensor ID at offset 26, DataType at offset 28
    CHECK(bytes[24] == 0x0Bu && bytes[25] == 0x0Au);
    CHECK(bytes[26] == 0x0Du && bytes[27] == 0x0Cu);
    CHECK(bytes[28] == 0x02u && bytes[29] == 0x00u);

    // dims[0] = 1 at offset 30, dims[1] = 16 at offset 34
    CHECK(bytes[30] == 0x01u && bytes[31] == 0x00u && bytes[32] == 0x00u && bytes[33] == 0x00u);
    CHECK(bytes[34] == 0x10u && bytes[35] == 0x00u && bytes[36] == 0x00u && bytes[37] == 0x00u);

    // payload_length = 131072 (0x00020000) at offset 46
    CHECK(bytes[46] == 0x00u && bytes[47] == 0x00u && bytes[48] == 0x02u && bytes[49] == 0x00u);

    gpumesh::FrameHeader decoded{};
    gpumesh::ValidationError err = gpumesh::ValidationError::BUFFER_TOO_SHORT;
    CHECK(gpumesh::decode_header(bytes.data(), bytes.size(), decoded, err));
    CHECK(err == gpumesh::ValidationError::NONE);
    CHECK(decoded.magic == header.magic);
    CHECK(decoded.version == header.version);
    CHECK(decoded.message_type == header.message_type);
    CHECK(decoded.session_id == header.session_id);
    CHECK(decoded.sequence_id == header.sequence_id);
    CHECK(decoded.sequence_pos == header.sequence_pos);
    CHECK(decoded.stage_id == header.stage_id);
    CHECK(decoded.tensor_id == header.tensor_id);
    CHECK(decoded.data_type == header.data_type);
    CHECK(decoded.dims == header.dims);
    CHECK(decoded.payload_length == header.payload_length);
}

void test_activation_round_trip() {
    gpumesh::Tensor tensor{};
    tensor.data_type = gpumesh::DataType::FP32;
    tensor.dims = {1u, 1u, 2u, 2u};
    tensor.data.resize(16u);
    for (std::size_t i = 0; i < tensor.data.size(); ++i) {
        tensor.data[i] = static_cast<uint8_t>(0xA0u + i);
    }
    CHECK(tensor.is_valid());

    const std::vector<uint8_t> frame =
        gpumesh::encode_activation_frame(42ULL, 7u, 128u, 1u, 3u, tensor);
    CHECK(frame.size() == gpumesh::kWireHeaderSize + tensor.data.size());

    gpumesh::FrameHeader decoded{};
    gpumesh::ValidationError err = gpumesh::ValidationError::BUFFER_TOO_SHORT;
    CHECK(gpumesh::decode_header(frame.data(), frame.size(), decoded, err));
    CHECK(err == gpumesh::ValidationError::NONE);
    CHECK(decoded.message_type == gpumesh::MessageType::ACTIVATION_DATA);
    CHECK(decoded.session_id == 42ULL);
    CHECK(decoded.sequence_id == 7u);
    CHECK(decoded.sequence_pos == 128u);
    CHECK(decoded.stage_id == 1u);
    CHECK(decoded.tensor_id == 3u);
    CHECK(decoded.data_type == gpumesh::DataType::FP32);
    CHECK(decoded.dims == tensor.dims);
    CHECK(decoded.payload_length == 16ULL);

    const std::vector<uint8_t> payload(frame.begin() + gpumesh::kWireHeaderSize, frame.end());
    CHECK(payload == tensor.data);
}

void test_token_round_trip() {
    const std::array<int32_t, 4> token_ids = {0, 128000, -1, std::numeric_limits<int32_t>::min()};
    for (int32_t token_id : token_ids) {
        const std::vector<uint8_t> frame =
            gpumesh::encode_token_frame(999ULL, 3u, 55u, 3u, token_id);
        CHECK(frame.size() == gpumesh::kWireHeaderSize + 4u);

        gpumesh::FrameHeader decoded{};
        gpumesh::ValidationError err = gpumesh::ValidationError::BUFFER_TOO_SHORT;
        CHECK(gpumesh::decode_header(frame.data(), frame.size(), decoded, err));
        CHECK(err == gpumesh::ValidationError::NONE);
        CHECK(decoded.message_type == gpumesh::MessageType::TOKEN_ID);
        CHECK(decoded.data_type == gpumesh::DataType::INT32);
        CHECK(decoded.payload_length == 4ULL);
        CHECK(decoded.session_id == 999ULL);
        CHECK(decoded.sequence_id == 3u);
        CHECK(decoded.sequence_pos == 55u);
        CHECK(decoded.stage_id == 3u);

        const std::vector<uint8_t> payload(frame.begin() + gpumesh::kWireHeaderSize, frame.end());
        int32_t round_tripped = 12345;
        CHECK(gpumesh::decode_token_payload(payload, round_tripped));
        CHECK(round_tripped == token_id);
    }

    int32_t dummy = 0;
    CHECK(!gpumesh::decode_token_payload({1u, 2u, 3u}, dummy));
    CHECK(!gpumesh::decode_token_payload({1u, 2u, 3u, 4u, 5u}, dummy));
}

void test_decode_complete_frame() {
    const std::vector<uint8_t> frame = gpumesh::encode_decode_complete_frame(77ULL, 2u, 100u, 3u);
    CHECK(frame.size() == gpumesh::kWireHeaderSize);

    gpumesh::FrameHeader decoded{};
    gpumesh::ValidationError err = gpumesh::ValidationError::BUFFER_TOO_SHORT;
    CHECK(gpumesh::decode_header(frame.data(), frame.size(), decoded, err));
    CHECK(err == gpumesh::ValidationError::NONE);
    CHECK(decoded.message_type == gpumesh::MessageType::DECODE_COMPLETE);
    CHECK(decoded.session_id == 77ULL);
    CHECK(decoded.sequence_id == 2u);
    CHECK(decoded.sequence_pos == 100u);
    CHECK(decoded.stage_id == 3u);
    CHECK(decoded.payload_length == 0ULL);
}

void test_validation_rejections() {
    gpumesh::FrameHeader valid{};
    valid.message_type = gpumesh::MessageType::ACTIVATION_DATA;
    valid.data_type = gpumesh::DataType::BF16;
    valid.payload_length = 8u;

    gpumesh::FrameHeader out{};
    gpumesh::ValidationError err = gpumesh::ValidationError::NONE;

    // Buffer too short
    std::array<uint8_t, gpumesh::kWireHeaderSize - 1u> short_buf{};
    CHECK(!gpumesh::decode_header(short_buf.data(), short_buf.size(), out, err));
    CHECK(err == gpumesh::ValidationError::BUFFER_TOO_SHORT);

    // Invalid magic
    {
        gpumesh::FrameHeader bad = valid;
        bad.magic = 0xDEADBEEFu;
        std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
        gpumesh::encode_header(bad, bytes);
        CHECK(!gpumesh::decode_header(bytes.data(), bytes.size(), out, err));
        CHECK(err == gpumesh::ValidationError::INVALID_MAGIC);
    }

    // Unsupported version
    {
        gpumesh::FrameHeader bad = valid;
        bad.version = 2u;
        std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
        gpumesh::encode_header(bad, bytes);
        CHECK(!gpumesh::decode_header(bytes.data(), bytes.size(), out, err));
        CHECK(err == gpumesh::ValidationError::UNSUPPORTED_VERSION);
    }

    // Invalid message type
    {
        gpumesh::FrameHeader bad = valid;
        bad.message_type = static_cast<gpumesh::MessageType>(99u);
        std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
        gpumesh::encode_header(bad, bytes);
        CHECK(!gpumesh::decode_header(bytes.data(), bytes.size(), out, err));
        CHECK(err == gpumesh::ValidationError::INVALID_MESSAGE_TYPE);
    }

    // Invalid data type when payload > 0
    {
        gpumesh::FrameHeader bad = valid;
        bad.data_type = static_cast<gpumesh::DataType>(99u);
        std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
        gpumesh::encode_header(bad, bytes);
        CHECK(!gpumesh::decode_header(bytes.data(), bytes.size(), out, err));
        CHECK(err == gpumesh::ValidationError::INVALID_DATA_TYPE);
    }

    // Oversized payload
    {
        gpumesh::FrameHeader bad = valid;
        bad.payload_length = gpumesh::kMaxPayloadBytes + 1ULL;
        std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
        gpumesh::encode_header(bad, bytes);
        CHECK(!gpumesh::decode_header(bytes.data(), bytes.size(), out, err));
        CHECK(err == gpumesh::ValidationError::PAYLOAD_TOO_LARGE);
    }

    // Wrong TOKEN_ID payload size
    {
        gpumesh::FrameHeader bad{};
        bad.message_type = gpumesh::MessageType::TOKEN_ID;
        bad.data_type = gpumesh::DataType::INT32;
        bad.payload_length = 8u;
        std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
        gpumesh::encode_header(bad, bytes);
        CHECK(!gpumesh::decode_header(bytes.data(), bytes.size(), out, err));
        CHECK(err == gpumesh::ValidationError::INVALID_TOKEN_PAYLOAD);
    }

    // Wrong TOKEN_ID data type
    {
        gpumesh::FrameHeader bad{};
        bad.message_type = gpumesh::MessageType::TOKEN_ID;
        bad.data_type = gpumesh::DataType::FP32;
        bad.payload_length = 4u;
        std::array<uint8_t, gpumesh::kWireHeaderSize> bytes{};
        gpumesh::encode_header(bad, bytes);
        CHECK(!gpumesh::decode_header(bytes.data(), bytes.size(), out, err));
        CHECK(err == gpumesh::ValidationError::INVALID_TOKEN_PAYLOAD);
    }
}

void test_tensor_validation() {
    gpumesh::Tensor empty{};
    CHECK(empty.element_count() == 0ULL);
    CHECK(empty.expected_byte_size() == 0ULL);
    CHECK(empty.is_valid());

    gpumesh::Tensor fp16_ok{};
    fp16_ok.data_type = gpumesh::DataType::FP16;
    fp16_ok.dims = {1u, 2u, 3u, 4u};
    fp16_ok.data.resize(48u);
    CHECK(fp16_ok.element_count() == 24ULL);
    CHECK(fp16_ok.expected_byte_size() == 48ULL);
    CHECK(fp16_ok.is_valid());

    fp16_ok.data.resize(47u);
    CHECK(!fp16_ok.is_valid());

    gpumesh::Tensor bad_dtype{};
    bad_dtype.data_type = static_cast<gpumesh::DataType>(77u);
    bad_dtype.dims = {1u, 1u, 1u, 1u};
    bad_dtype.data.resize(4u);
    CHECK(bad_dtype.expected_byte_size() == 0ULL);
    CHECK(!bad_dtype.is_valid());

    gpumesh::Tensor overflow{};
    overflow.data_type = gpumesh::DataType::FP32;
    overflow.dims = {std::numeric_limits<uint32_t>::max(),
                     std::numeric_limits<uint32_t>::max(),
                     2u,
                     1u};
    CHECK(overflow.element_count() == 0ULL);
    CHECK(overflow.expected_byte_size() == 0ULL);
    CHECK(!overflow.is_valid());
}

void test_compute_backend_mock() {
    DummyComputeBackend mock;
    gpumesh::IComputeBackend& backend = mock;

    CHECK(backend.initialize(gpumesh::StageRole::LAST));

    gpumesh::ShardAssignment shard{};
    shard.model_id = "llama-3.2-1b";
    shard.model_version = "v1";
    shard.start_layer = 8;
    shard.end_layer = 15;
    shard.role = gpumesh::StageRole::LAST;
    shard.manifest_path = "cache/models/llama-3.2-1b/manifest.json";
    CHECK(backend.load_model_shard(shard));

    gpumesh::SessionConfig cfg{};
    cfg.context_length = 2048;
    cfg.batch_size = 1;
    cfg.sampling.temperature = 0.7f;
    cfg.stop.max_tokens = 64;
    cfg.stop.eos_token_ids = {128001, 128009};
    CHECK(backend.allocate_kv_cache("sess-001", cfg));

    gpumesh::ExecutionRequest req{};
    req.session_id = "sess-001";
    req.sequence_pos = 0;
    req.payload.data_type = gpumesh::DataType::INT32;
    req.payload.dims = {1u, 1u, 1u, 2u};
    req.payload.data.resize(8u);

    const gpumesh::ExecutionResult prefill_res = backend.run_prefill(req);
    CHECK(prefill_res.status == gpumesh::ExecutionStatus::OK);
    CHECK(prefill_res.output_activation.has_value());
    CHECK(prefill_res.sampled_token_id == 128000);

    const gpumesh::ExecutionResult decode_res = backend.run_decode_step(req);
    CHECK(decode_res.status == gpumesh::ExecutionStatus::STOP_EOS);
    CHECK(decode_res.sampled_token_id == 128001);

    backend.evict_session("sess-001");
    CHECK(mock.evicted);
}

} // namespace

int main() {
    test_header_layout_and_little_endian();
    test_activation_round_trip();
    test_token_round_trip();
    test_decode_complete_frame();
    test_validation_rejections();
    test_tensor_validation();
    test_compute_backend_mock();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all GPUmesh v1.2-frozen C++ contract checks passed.\n";
    return 0;
}
