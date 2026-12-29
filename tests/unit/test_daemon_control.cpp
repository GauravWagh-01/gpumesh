#include <chrono>
#include <cstdint>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>

#include <openssl/bio.h>
#include <openssl/evp.h>
#include <openssl/pem.h>
#include <openssl/x509.h>

#include <variant>

#include "gpumesh/daemon_control.hpp"
#include "gpumesh/daemon_control_client.hpp"
#include "gpumesh/node_identity.hpp"

namespace {

using namespace gpumesh::daemon;

struct BioDeleter {
    void operator()(BIO* b) const noexcept { BIO_free_all(b); }
};
struct EvpPkeyDeleter {
    void operator()(EVP_PKEY* k) const noexcept { EVP_PKEY_free(k); }
};
struct EvpPkeyCtxDeleter {
    void operator()(EVP_PKEY_CTX* c) const noexcept { EVP_PKEY_CTX_free(c); }
};
struct X509Deleter {
    void operator()(X509* x) const noexcept { X509_free(x); }
};

using BioPtr = std::unique_ptr<BIO, BioDeleter>;
using EvpPkeyPtr = std::unique_ptr<EVP_PKEY, EvpPkeyDeleter>;
using EvpPkeyCtxPtr = std::unique_ptr<EVP_PKEY_CTX, EvpPkeyCtxDeleter>;
using X509Ptr = std::unique_ptr<X509, X509Deleter>;

bool generate_test_ca_cert_pem(std::string& out_ca_pem) {
    EvpPkeyCtxPtr pctx(EVP_PKEY_CTX_new_id(EVP_PKEY_EC, nullptr));
    if (!pctx || EVP_PKEY_keygen_init(pctx.get()) <= 0 ||
        EVP_PKEY_CTX_set_ec_paramgen_curve_nid(pctx.get(), NID_X9_62_prime256v1) <= 0) {
        return false;
    }
    EVP_PKEY* raw_key = nullptr;
    if (EVP_PKEY_keygen(pctx.get(), &raw_key) <= 0 || raw_key == nullptr) {
        return false;
    }
    EvpPkeyPtr key(raw_key);

    X509Ptr cert(X509_new());
    if (!cert) {
        return false;
    }
    if (X509_set_version(cert.get(), 2L) != 1 ||
        ASN1_INTEGER_set(X509_get_serialNumber(cert.get()), 1L) != 1 ||
        X509_gmtime_adj(X509_getm_notBefore(cert.get()), 0) == nullptr ||
        X509_gmtime_adj(X509_getm_notAfter(cert.get()), 3600L) == nullptr ||
        X509_set_pubkey(cert.get(), key.get()) != 1) {
        return false;
    }

    X509_NAME* name = X509_get_subject_name(cert.get());
    if (name == nullptr) {
        return false;
    }
    const unsigned char cn[] = "gpumesh-test-ca";
    if (X509_NAME_add_entry_by_txt(name, "CN", MBSTRING_UTF8, cn,
                                   static_cast<int>(sizeof(cn) - 1u), -1, 0) != 1 ||
        X509_set_issuer_name(cert.get(), name) != 1 ||
        X509_sign(cert.get(), key.get(), EVP_sha256()) <= 0) {
        return false;
    }

    BioPtr bio(BIO_new(BIO_s_mem()));
    if (!bio || PEM_write_bio_X509(bio.get(), cert.get()) != 1) {
        return false;
    }
    BUF_MEM* mem = nullptr;
    BIO_get_mem_ptr(bio.get(), &mem);
    if (mem == nullptr || mem->data == nullptr || mem->length == 0u) {
        return false;
    }
    out_ca_pem.assign(mem->data, mem->length);
    return true;
}

bool test_parse_join_json() {
    JoinConfig cfg;
    std::string err;

    const std::string valid_json = R"({
        "coordinatorAddress": "https://coord.gpumesh.local:8443",
        "token": "join-tok-abc123",
        "caFingerprintSha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
        "extra": { "nested": [1, true, null] }
    })";
    if (!parse_join_json(valid_json, cfg, err)) {
        std::cerr << "[FAIL] parse_join_json valid failed: " << err << '\n';
        return false;
    }
    if (cfg.coordinator_address != "https://coord.gpumesh.local:8443" ||
        cfg.token != "join-tok-abc123" ||
        cfg.ca_fingerprint_sha256 !=
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef") {
        std::cerr << "[FAIL] parse_join_json field mismatch\n";
        return false;
    }

    // Missing required field
    const std::string missing_token = R"({
        "coordinatorAddress": "https://coord.gpumesh.local:8443",
        "caFingerprintSha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    })";
    if (parse_join_json(missing_token, cfg, err)) {
        std::cerr << "[FAIL] parse_join_json should reject missing token\n";
        return false;
    }

    // Empty required field
    const std::string empty_fp = R"({
        "coordinatorAddress": "https://coord.gpumesh.local:8443",
        "token": "tok",
        "caFingerprintSha256": ""
    })";
    if (parse_join_json(empty_fp, cfg, err)) {
        std::cerr << "[FAIL] parse_join_json should reject empty caFingerprintSha256\n";
        return false;
    }

    // Malformed JSON
    if (parse_join_json("{invalid", cfg, err)) {
        std::cerr << "[FAIL] parse_join_json should reject malformed JSON\n";
        return false;
    }

    std::cout << "[PASS] parse_join_json valid and rejection cases\n";
    return true;
}

bool test_enrollment_and_identity_roundtrip() {
    std::string ca_pem;
    if (!generate_test_ca_cert_pem(ca_pem)) {
        std::cerr << "[FAIL] failed to generate test CA certificate\n";
        return false;
    }
    const std::string ca_fp = cert_sha256_fingerprint_hex(ca_pem);
    if (ca_fp.size() != 64u || !verify_ca_pin(ca_pem, ca_fp)) {
        std::cerr << "[FAIL] verify_ca_pin failed on valid CA fingerprint\n";
        return false;
    }
    std::string bad_fp = ca_fp;
    bad_fp[0] = (bad_fp[0] == 'a') ? 'b' : 'a';
    if (verify_ca_pin(ca_pem, bad_fp)) {
        std::cerr << "[FAIL] verify_ca_pin accepted wrong fingerprint\n";
        return false;
    }

    JoinConfig join;
    join.coordinator_address = "127.0.0.1:9443";
    join.token = "enroll-token-1";
    join.ca_fingerprint_sha256 = ca_fp;

    NodeCsrBundle csr_bundle;
    std::string err;
    if (!prepare_enrollment(join, "worker-01", "cluster-alpha", "node-001", csr_bundle, err)) {
        std::cerr << "[FAIL] prepare_enrollment failed: " << err << '\n';
        return false;
    }
    if (csr_bundle.private_key_pem.find("BEGIN PRIVATE KEY") == std::string::npos ||
        csr_bundle.csr_pem.find("BEGIN CERTIFICATE REQUEST") == std::string::npos) {
        std::cerr << "[FAIL] prepare_enrollment produced invalid PEM output\n";
        return false;
    }

    // CN fallback when cluster_id or node_id is empty
    NodeCsrBundle cn_bundle;
    if (!prepare_enrollment(join, "worker-cn-only", "", "", cn_bundle, err)) {
        std::cerr << "[FAIL] prepare_enrollment CN fallback failed: " << err << '\n';
        return false;
    }

    // Reject empty join field
    JoinConfig bad_join = join;
    bad_join.token.clear();
    if (prepare_enrollment(bad_join, "worker-01", "cluster-alpha", "node-001", csr_bundle, err)) {
        std::cerr << "[FAIL] prepare_enrollment should reject empty token\n";
        return false;
    }

    // Save / load identity files round-trip in a temporary directory
    const auto unique_tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / ("gpumesh_test_id_" + unique_tag);
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);

    const std::string fake_node_cert = ca_pem;
    if (!save_identity_files(temp_dir, csr_bundle.private_key_pem, fake_node_cert, ca_pem, err)) {
        std::cerr << "[FAIL] save_identity_files failed: " << err << '\n';
        return false;
    }

    NodeIdentityFiles loaded;
    if (!load_identity_files(temp_dir, loaded, err)) {
        std::cerr << "[FAIL] load_identity_files failed: " << err << '\n';
        std::filesystem::remove_all(temp_dir, ec);
        return false;
    }
    std::filesystem::remove_all(temp_dir, ec);

    if (loaded.private_key_pem != csr_bundle.private_key_pem ||
        loaded.certificate_pem != fake_node_cert ||
        loaded.ca_certificate_pem != ca_pem ||
        !verify_ca_pin(loaded.ca_certificate_pem, join.ca_fingerprint_sha256)) {
        std::cerr << "[FAIL] loaded identity files mismatch\n";
        return false;
    }

    std::cout << "[PASS] prepare_enrollment, verify_ca_pin, and identity file round-trip\n";
    return true;
}

bool test_generation_fenced_control_state() {
    GenerationFencedControlState state(4u);
    bool dup = false;

    // No active pipeline yet -> stale drop
    if (state.accept_command("cmd-0", "pipe-a", 1u, dup) ||
        state.stale_generation_drops() != 1u) {
        std::cerr << "[FAIL] expected drop before active pipeline is set\n";
        return false;
    }

    if (state.set_active_pipeline("", 1u)) {
        std::cerr << "[FAIL] empty pipeline_id must be rejected\n";
        return false;
    }
    if (!state.set_active_pipeline("pipe-a", 5u)) {
        std::cerr << "[FAIL] initial set_active_pipeline failed\n";
        return false;
    }

    // Downgrade / same generation rejected for same pipeline
    if (state.set_active_pipeline("pipe-a", 5u) || state.set_active_pipeline("pipe-a", 4u)) {
        std::cerr << "[FAIL] generation downgrade/same-gen should be rejected\n";
        return false;
    }

    // Stale generation and pipeline mismatch
    if (state.accept_command("cmd-1", "pipe-a", 4u, dup) ||
        state.stale_generation_drops() != 2u) {
        std::cerr << "[FAIL] stale generation should be dropped\n";
        return false;
    }
    if (state.accept_command("cmd-1", "pipe-other", 5u, dup) ||
        state.stale_generation_drops() != 3u) {
        std::cerr << "[FAIL] pipeline mismatch should be dropped\n";
        return false;
    }

    // Fresh command accepted
    if (!state.accept_command("cmd-1", "pipe-a", 5u, dup) || dup) {
        std::cerr << "[FAIL] fresh command should be accepted with dup=false\n";
        return false;
    }
    // Duplicate command_id idempotency
    if (!state.accept_command("cmd-1", "pipe-a", 5u, dup) || !dup) {
        std::cerr << "[FAIL] duplicate command_id should return true with dup=true\n";
        return false;
    }

    // Monotonic generation upgrade
    if (!state.set_active_pipeline("pipe-a", 6u) || state.active_generation() != 6u) {
        std::cerr << "[FAIL] monotonic generation upgrade failed\n";
        return false;
    }
    if (state.accept_command("cmd-2", "pipe-a", 5u, dup) ||
        state.stale_generation_drops() != 4u) {
        std::cerr << "[FAIL] old generation 5 should be rejected after upgrade to 6\n";
        return false;
    }
    if (!state.accept_command("cmd-2", "pipe-a", 6u, dup) || dup) {
        std::cerr << "[FAIL] command at new generation 6 should succeed\n";
        return false;
    }

    // Bounded seen_command_ids eviction (capacity = 4)
    for (int i = 3; i <= 7; ++i) {
        if (!state.accept_command("cmd-" + std::to_string(i), "pipe-a", 6u, dup) || dup) {
            std::cerr << "[FAIL] bounded command insert failed\n";
            return false;
        }
    }
    if (state.seen_command_count() != 4u) {
        std::cerr << "[FAIL] seen_command_count should be bounded to 4\n";
        return false;
    }

    std::cout << "[PASS] GenerationFencedControlState fencing & idempotency\n";
    return true;
}

bool test_coordinator_command_json_parsers() {
    std::string err;

    // 1. ControlCommandResultMessage round-trip with new fields & backward compatibility
    {
        ControlCommandResultMessage cr{};
        cr.node_id = "node-1";
        cr.command_id = "cmd-alloc-1";
        cr.command_type = "ALLOCATE_SESSION";
        cr.pipeline_id = "pipe-1";
        cr.pipeline_generation_id = 7u;
        cr.stage_index = 2u;
        cr.has_stage_index = true;
        cr.session_id = "sess-42";
        cr.phase = "COMMIT";
        cr.sequence_id = 99u;
        cr.has_sequence_id = true;
        cr.status = "SUCCEEDED";
        cr.progress_pct = 100u;
        cr.n_past = 12u;
        cr.timestamp_unix_ms = 1700000000000ull;

        const std::string json = build_command_result_json(cr);
        ControlCommandResultMessage parsed{};
        if (!parse_command_result_json(json, parsed, err) ||
            parsed.command_type != "ALLOCATE_SESSION" ||
            !parsed.has_stage_index || parsed.stage_index != 2u ||
            parsed.session_id != "sess-42" ||
            parsed.phase != "COMMIT" ||
            !parsed.has_sequence_id || parsed.sequence_id != 99u ||
            parsed.pipeline_generation_id != 7u ||
            parsed.n_past != 12u) {
            std::cerr << "[FAIL] CommandResult extended roundtrip failed: " << err << '\n';
            return false;
        }

        // Backward-compatible minimal CommandResult without optional fields
        const std::string legacy_json =
            R"({"type":"CommandResult","nodeId":"n1","commandId":"c1","pipelineId":"p1","pipelineGenerationId":3,"status":"FAILED","progressPct":0,"nPast":0,"errorCode":"E1","errorMessage":"bad","retryable":true,"timestampUnixMs":123})";
        ControlCommandResultMessage parsed_legacy{};
        if (!parse_command_result_json(legacy_json, parsed_legacy, err) ||
            !parsed_legacy.command_type.empty() ||
            parsed_legacy.has_stage_index ||
            parsed_legacy.has_sequence_id ||
            !parsed_legacy.retryable ||
            parsed_legacy.error_code != "E1") {
            std::cerr << "[FAIL] CommandResult legacy parse failed: " << err << '\n';
            return false;
        }
    }

    // 2. Registered
    {
        const std::string json = R"({"type":"Registered","nodeId":"node-a","heartbeatMs":2000,"leaseMs":15000})";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlRegisteredMessage>(payload)) {
            std::cerr << "[FAIL] parse Registered failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlRegisteredMessage>(payload);
        if (msg.node_id != "node-a" || msg.heartbeat_ms != 2000u || msg.lease_ms != 15000u) {
            std::cerr << "[FAIL] Registered fields mismatch\n";
            return false;
        }
    }

    // 3. AssignPipeline (multi-stage with optional dataHost/dataPort and nulls)
    {
        const std::string json = R"({
            "type":"AssignPipeline",
            "commandId":"cmd-assign-1",
            "pipelineId":"pipe-xyz",
            "generation":4,
            "modelId":"llama-3",
            "modelVersion":"1.0",
            "securityMode":"MTLS",
            "stages":[
                {"nodeId":"node-1","workerId":"w-0","role":"FIRST","stageIndex":0,"startLayer":0,"endLayer":16,"backend":"cpu","gpuLayers":0,"dataHost":"10.0.0.1","dataPort":5100},
                {"nodeId":"node-2","workerId":"w-1","role":"LAST","stageIndex":1,"startLayer":16,"endLayer":32,"backend":"cuda","gpuLayers":16,"dataHost":null,"dataPort":null}
            ]
        })";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlAssignPipelineMessage>(payload)) {
            std::cerr << "[FAIL] parse AssignPipeline failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlAssignPipelineMessage>(payload);
        if (msg.command_id != "cmd-assign-1" || msg.pipeline_id != "pipe-xyz" ||
            msg.generation != 4u || msg.model_id != "llama-3" ||
            msg.security_mode != "MTLS" || msg.stages.size() != 2u ||
            msg.stages[0].data_host != "10.0.0.1" || msg.stages[0].data_port != 5100u ||
            !msg.stages[1].data_host.empty() || msg.stages[1].data_port != 0u ||
            msg.stages[1].gpu_layers != 16u) {
            std::cerr << "[FAIL] AssignPipeline fields mismatch\n";
            return false;
        }
    }

    // 4. AllocateSession
    {
        const std::string json = R"({"type":"AllocateSession","commandId":"cmd-alloc","sessionId":"sess-1","sequenceId":7,"pipelineId":"pipe-xyz","generation":4,"nCtx":4096,"phase":"PREPARE","kvCacheDataType":"FP16"})";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlAllocateSessionMessage>(payload)) {
            std::cerr << "[FAIL] parse AllocateSession failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlAllocateSessionMessage>(payload);
        if (msg.session_id != "sess-1" || msg.sequence_id != 7u ||
            msg.n_ctx != 4096u || msg.phase != "PREPARE" ||
            msg.kv_cache_data_type != "FP16") {
            std::cerr << "[FAIL] AllocateSession fields mismatch\n";
            return false;
        }
    }

    // 5. SubmitTurn
    {
        const std::string json = R"({
            "type":"SubmitTurn",
            "commandId":"cmd-turn-1",
            "sessionId":"sess-1",
            "turnId":"turn-9",
            "pipelineId":"pipe-xyz",
            "generation":4,
            "inputTokenIds":[1,2,-3],
            "startSequencePos":5,
            "firstTokenIndex":10,
            "samplingConfig":{"temperature":0.7,"topP":0.9,"topK":40,"minP":0.05,"repeatPenalty":1.1,"repeatLastN":64,"seed":12345,"greedy":false},
            "stopConfig":{"eosTokenIds":[2,128009],"maxTokens":32,"stopSequences":["</s>","USER:"]}
        })";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlSubmitTurnMessage>(payload)) {
            std::cerr << "[FAIL] parse SubmitTurn failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlSubmitTurnMessage>(payload);
        if (msg.turn_id != "turn-9" || msg.input_token_ids.size() != 3u ||
            msg.input_token_ids[2] != -3 || msg.start_sequence_pos != 5u ||
            msg.first_token_index != 10u || msg.sampling_config.top_k != 40 ||
            msg.sampling_config.seed != 12345u || msg.sampling_config.greedy ||
            msg.stop_config.max_tokens != 32 ||
            msg.stop_config.eos_token_ids.size() != 2u ||
            msg.stop_config.stop_sequences.size() != 2u) {
            std::cerr << "[FAIL] SubmitTurn fields mismatch\n";
            return false;
        }
    }

    // 6. CancelSession with "detail":null
    {
        const std::string json = R"({"type":"CancelSession","commandId":"cmd-cancel","sessionId":"sess-1","turnId":"turn-9","generation":4,"reason":"CANCELLED","detail":null})";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlCancelSessionMessage>(payload)) {
            std::cerr << "[FAIL] parse CancelSession(null detail) failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlCancelSessionMessage>(payload);
        if (msg.reason != "CANCELLED" || !msg.detail.empty()) {
            std::cerr << "[FAIL] CancelSession fields mismatch\n";
            return false;
        }
    }

    // 7. EvictSession with "reason":null
    {
        const std::string json = R"({"type":"EvictSession","commandId":"cmd-evict","sessionId":"sess-1","generation":4,"reason":null})";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlEvictSessionMessage>(payload)) {
            std::cerr << "[FAIL] parse EvictSession(null reason) failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlEvictSessionMessage>(payload);
        if (msg.session_id != "sess-1" || !msg.reason.empty()) {
            std::cerr << "[FAIL] EvictSession fields mismatch\n";
            return false;
        }
    }

    // 8. Drain with "reason":null
    {
        const std::string json = R"({"type":"Drain","commandId":"cmd-drain","deadlineMs":5000,"force":true,"reason":null})";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlDrainMessage>(payload)) {
            std::cerr << "[FAIL] parse Drain(null reason) failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlDrainMessage>(payload);
        if (msg.deadline_ms != 5000u || !msg.force || !msg.reason.empty()) {
            std::cerr << "[FAIL] Drain fields mismatch\n";
            return false;
        }
    }

    // 9. RevocationList
    {
        const std::string json = R"({"type":"RevocationList","revokedSerials":["01ab","02cd"],"revokedNodeIds":["node-bad"]})";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlRevocationListMessage>(payload)) {
            std::cerr << "[FAIL] parse RevocationList failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlRevocationListMessage>(payload);
        if (msg.revoked_serials.size() != 2u || msg.revoked_node_ids.size() != 1u ||
            msg.revoked_node_ids[0] != "node-bad") {
            std::cerr << "[FAIL] RevocationList fields mismatch\n";
            return false;
        }
    }

    // 10. TokenAck
    {
        const std::string json = R"({"type":"TokenAck","sessionId":"sess-1","generation":4,"committedThroughIndex":12})";
        CoordinatorCommandPayload payload{};
        if (!parse_coordinator_command_json(json, payload, err) ||
            !std::holds_alternative<ControlTokenAckMessage>(payload)) {
            std::cerr << "[FAIL] parse TokenAck failed: " << err << '\n';
            return false;
        }
        const auto& msg = std::get<ControlTokenAckMessage>(payload);
        if (msg.session_id != "sess-1" || msg.generation != 4u ||
            msg.committed_through_index != 12u) {
            std::cerr << "[FAIL] TokenAck fields mismatch\n";
            return false;
        }
    }

    // 11. Reject unknown type & malformed JSON
    {
        CoordinatorCommandPayload payload{};
        if (parse_coordinator_command_json(R"({"type":"BogusCommand"})", payload, err)) {
            std::cerr << "[FAIL] should reject unknown coordinator command type\n";
            return false;
        }
        if (parse_coordinator_command_json("{not-json", payload, err)) {
            std::cerr << "[FAIL] should reject malformed JSON\n";
            return false;
        }
    }

    std::cout << "[PASS] Coordinator inbound command JSON parsers & CommandResult extensions\n";
    return true;
}

} // namespace

int main() {
    if (!test_parse_join_json()) {
        return 1;
    }
    if (!test_enrollment_and_identity_roundtrip()) {
        return 1;
    }
    if (!test_generation_fenced_control_state()) {
        return 1;
    }
    if (!test_coordinator_command_json_parsers()) {
        return 1;
    }
    return 0;
}
