#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "gpumesh/mock_backend.hpp"
#include "gpumesh/peer_auth.hpp"
#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/wire_protocol.hpp"
#include "gpumesh/worker_node.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct TokenEventRecord {
    uint64_t session_id = 0;
    uint32_t sequence_pos = 0;
    int32_t token_id = 0;
    bool is_final = false;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
};

struct FinishWaiter {
    std::mutex mutex{};
    std::condition_variable cv{};
    bool finished = false;
    uint64_t session_id = 0;
    gpumesh::ExecutionStatus status = gpumesh::ExecutionStatus::OK;
    std::string error{};

    void notify(uint64_t sid, gpumesh::ExecutionStatus st, const std::string& err) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            finished = true;
            session_id = sid;
            status = st;
            error = err;
        }
        cv.notify_all();
    }

    bool wait(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex);
        return cv.wait_for(lock, timeout, [this]() { return finished; });
    }
};

struct TokenCollector {
    std::mutex mutex{};
    std::vector<TokenEventRecord> events{};

    void record(uint64_t sid,
                uint32_t pos,
                int32_t token,
                bool is_final,
                gpumesh::ExecutionStatus status) {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back(TokenEventRecord{sid, pos, token, is_final, status});
    }

    std::vector<TokenEventRecord> snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return events;
    }
};

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "auth-sim-llama-32l";
    shard.model_version = "v1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

gpumesh::SessionConfig make_session_config(uint32_t max_tokens) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = 256;
    cfg.batch_size = 1;
    cfg.stop.max_tokens = max_tokens;
    return cfg;
}

void test_rfc4231_vectors() {
    // Test Case 1
    {
        std::array<uint8_t, 20> key{};
        key.fill(0x0bu);
        const std::string data = "Hi There";
        const std::string hex = gpumesh::net::hmac_sha256_hex(
            key.data(),
            key.size(),
            reinterpret_cast<const uint8_t*>(data.data()),
            data.size());
        CHECK(hex == "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7");
    }

    // Test Case 2
    {
        const std::string hex = gpumesh::net::hmac_sha256_hex(
            "Jefe",
            "what do ya want for nothing?");
        CHECK(hex == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843");
    }

    // Test Case 6 (key > 64 bytes -> hashed first)
    {
        std::array<uint8_t, 131> key{};
        key.fill(0xaau);
        const std::string data = "Test Using Larger Than Block-Size Key - Hash Key First";
        const std::string hex = gpumesh::net::hmac_sha256_hex(
            key.data(),
            key.size(),
            reinterpret_cast<const uint8_t*>(data.data()),
            data.size());
        CHECK(hex == "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54");
    }
}

void test_constant_time_equal() {
    const std::array<uint8_t, 8> a = {1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<uint8_t, 8> b = {1, 2, 3, 4, 5, 6, 7, 8};
    std::array<uint8_t, 8> diff_start = a;
    diff_start[0] ^= 0x01u;
    std::array<uint8_t, 8> diff_mid = a;
    diff_mid[4] ^= 0x80u;
    std::array<uint8_t, 8> diff_end = a;
    diff_end[7] ^= 0x40u;

    CHECK(gpumesh::net::constant_time_equal(a.data(), b.data(), a.size()));
    CHECK(!gpumesh::net::constant_time_equal(a.data(), diff_start.data(), a.size()));
    CHECK(!gpumesh::net::constant_time_equal(a.data(), diff_mid.data(), a.size()));
    CHECK(!gpumesh::net::constant_time_equal(a.data(), diff_end.data(), a.size()));
    CHECK(gpumesh::net::constant_time_equal(nullptr, nullptr, 0u));
    CHECK(!gpumesh::net::constant_time_equal(nullptr, a.data(), a.size()));
    CHECK(!gpumesh::net::constant_time_equal(a.data(), nullptr, a.size()));
}

void test_random_nonce() {
    const auto n1 = gpumesh::net::generate_random_nonce();
    const auto n2 = gpumesh::net::generate_random_nonce();
    const std::array<uint8_t, gpumesh::net::kPeerAuthNonceSize> zeros{};
    CHECK(n1 != zeros);
    CHECK(n2 != zeros);
    CHECK(n1 != n2);
}

void test_tcp_handshake_success() {
    gpumesh::net::TcpServer server;
    CHECK(server.bind_and_listen("127.0.0.1", 0));
    const uint16_t port = server.local_port();
    CHECK(port > 0u);

    const std::string secret = "gpumesh-shared-cluster-secret-v1";
    bool server_auth_ok = false;
    bool server_got_frame = false;
    int32_t received_token = -1;
    std::string server_err;

    std::thread server_thread([&]() {
        gpumesh::net::TcpSocket accepted = server.accept_one(3000);
        if (!accepted.valid()) {
            server_err = "accept_one failed";
            return;
        }
        accepted.set_timeouts(2000, 2000);
        server_auth_ok = gpumesh::net::perform_server_auth_handshake(accepted, secret, server_err);
        if (!server_auth_ok) {
            accepted.close();
            return;
        }
        gpumesh::FrameHeader hdr{};
        std::vector<uint8_t> payload;
        gpumesh::ValidationError verr = gpumesh::ValidationError::NONE;
        if (accepted.recv_frame(hdr, payload, verr) &&
            hdr.message_type == gpumesh::MessageType::TOKEN_ID &&
            gpumesh::decode_token_payload(payload, received_token)) {
            server_got_frame = true;
        }
        accepted.close();
    });

    gpumesh::net::TcpSocket client = gpumesh::net::TcpClient::connect("127.0.0.1", port, 2000);
    CHECK(client.valid());
    std::string client_err;
    const bool client_auth_ok = gpumesh::net::perform_client_auth_handshake(client, secret, client_err);
    CHECK(client_auth_ok);
    CHECK(client_err.empty());

    if (client_auth_ok) {
        const auto frame = gpumesh::encode_token_frame(42ULL, 1u, 7u, 3u, 999);
        CHECK(client.send_all(frame.data(), frame.size()));
    }
    client.close();
    server_thread.join();
    server.close();

    CHECK(server_auth_ok);
    CHECK(server_err.empty());
    CHECK(server_got_frame);
    CHECK(received_token == 999);
}

void test_tcp_handshake_wrong_secrets() {
    // Case A: mismatched client secret (client rejects server MAC, server closes without reading frames)
    {
        gpumesh::net::TcpServer server;
        CHECK(server.bind_and_listen("127.0.0.1", 0));
        const uint16_t port = server.local_port();

        bool server_auth_ok = true;
        bool server_read_frame = false;
        std::string server_err;

        std::thread server_thread([&]() {
            gpumesh::net::TcpSocket accepted = server.accept_one(3000);
            if (!accepted.valid()) {
                return;
            }
            accepted.set_timeouts(1500, 1500);
            server_auth_ok = gpumesh::net::perform_server_auth_handshake(accepted, "server-secret", server_err);
            if (!server_auth_ok) {
                accepted.close();
                return;
            }
            gpumesh::FrameHeader hdr{};
            std::vector<uint8_t> payload;
            gpumesh::ValidationError verr = gpumesh::ValidationError::NONE;
            server_read_frame = accepted.recv_frame(hdr, payload, verr);
            accepted.close();
        });

        gpumesh::net::TcpSocket client = gpumesh::net::TcpClient::connect("127.0.0.1", port, 2000);
        CHECK(client.valid());
        std::string client_err;
        const bool client_auth_ok = gpumesh::net::perform_client_auth_handshake(client, "wrong-client-secret", client_err);
        CHECK(!client_auth_ok);
        CHECK(!client_err.empty());

        // Attempt to sneak a frame after failed auth; server must not accept it.
        const auto frame = gpumesh::encode_token_frame(99ULL, 0u, 0u, 0u, 123);
        (void)client.send_all(frame.data(), frame.size());
        client.close();

        server_thread.join();
        server.close();

        CHECK(!server_auth_ok);
        CHECK(!server_err.empty());
        CHECK(!server_read_frame);
    }

    // Case B: rogue client sends forged ClientAuth MAC followed immediately by a valid frame;
    // server must fail handshake and reject the frame without processing it.
    {
        gpumesh::net::TcpServer server;
        CHECK(server.bind_and_listen("127.0.0.1", 0));
        const uint16_t port = server.local_port();

        bool server_auth_ok = true;
        bool server_read_frame = false;
        std::string server_err;

        std::thread server_thread([&]() {
            gpumesh::net::TcpSocket accepted = server.accept_one(3000);
            if (!accepted.valid()) {
                return;
            }
            accepted.set_timeouts(1500, 1500);
            server_auth_ok = gpumesh::net::perform_server_auth_handshake(accepted, "shared-secret", server_err);
            if (!server_auth_ok) {
                accepted.close();
                return;
            }
            gpumesh::FrameHeader hdr{};
            std::vector<uint8_t> payload;
            gpumesh::ValidationError verr = gpumesh::ValidationError::NONE;
            server_read_frame = accepted.recv_frame(hdr, payload, verr);
            accepted.close();
        });

        gpumesh::net::TcpSocket client = gpumesh::net::TcpClient::connect("127.0.0.1", port, 2000);
        CHECK(client.valid());

        // Send valid ClientHello
        std::array<uint8_t, gpumesh::net::kClientHelloSize> hello{};
        gpumesh::detail::write_le_u32(hello.data() + 0, gpumesh::net::kPeerAuthMagic);
        gpumesh::detail::write_le_u16(hello.data() + 4, gpumesh::net::kPeerAuthVersion);
        gpumesh::detail::write_le_u16(
            hello.data() + 6,
            static_cast<uint16_t>(gpumesh::net::PeerAuthStage::CLIENT_HELLO));
        const auto nonce = gpumesh::net::generate_random_nonce();
        std::copy(nonce.begin(), nonce.end(), hello.begin() + 8);
        CHECK(client.send_all(hello.data(), hello.size()));

        // Read ServerChallenge
        std::array<uint8_t, gpumesh::net::kServerChallengeSize> challenge{};
        CHECK(client.recv_all(challenge.data(), challenge.size()));

        // Send forged ClientAuth MAC (all 0xFF) followed by a valid TOKEN_ID frame.
        std::array<uint8_t, gpumesh::net::kClientAuthSize> bad_auth{};
        gpumesh::detail::write_le_u32(bad_auth.data() + 0, gpumesh::net::kPeerAuthMagic);
        gpumesh::detail::write_le_u16(bad_auth.data() + 4, gpumesh::net::kPeerAuthVersion);
        gpumesh::detail::write_le_u16(
            bad_auth.data() + 6,
            static_cast<uint16_t>(gpumesh::net::PeerAuthStage::CLIENT_AUTH));
        std::fill(bad_auth.begin() + 8, bad_auth.end(), static_cast<uint8_t>(0xFFu));
        CHECK(client.send_all(bad_auth.data(), bad_auth.size()));

        const auto frame = gpumesh::encode_token_frame(100ULL, 0u, 0u, 0u, 777);
        (void)client.send_all(frame.data(), frame.size());
        client.close();

        server_thread.join();
        server.close();

        CHECK(!server_auth_ok);
        CHECK(!server_err.empty());
        CHECK(!server_read_frame);
    }
}

void test_authenticated_four_worker_ring() {
    const std::string secret = "ring-mesh-hmac-secret-2026";
    const std::vector<int32_t> fixed = {101, 102, 103, 104, 105};
    const std::vector<int32_t> prompt = {1, 2, 3};
    const gpumesh::SessionConfig cfg = make_session_config(/*max_tokens=*/4);

    TokenCollector last_tokens;
    FinishWaiter first_done;
    FinishWaiter mid1_done;
    FinishWaiter mid2_done;
    FinishWaiter last_done;

    auto make_backend = [&]() {
        gpumesh::MockBackendConfig bcfg{};
        bcfg.hidden_size = 32;
        bcfg.vocab_size = 32000;
        bcfg.prefill_latency_ms = 0;
        bcfg.decode_latency_ms = 0;
        bcfg.fixed_token_sequence = fixed;
        return std::make_shared<gpumesh::MockComputeBackend>(bcfg);
    };

    auto make_node_cfg = [&](const std::string& id,
                             gpumesh::StageRole role,
                             uint32_t start_l,
                             uint32_t end_l,
                             FinishWaiter& waiter,
                             bool collect_tokens) {
        gpumesh::WorkerNodeConfig ncfg{};
        ncfg.worker_id = id;
        ncfg.role = role;
        ncfg.bind_host = "127.0.0.1";
        ncfg.listen_port = 0;
        ncfg.shard = make_shard(role, start_l, end_l);
        ncfg.default_session_config = cfg;
        ncfg.socket_timeout_ms = 5000;
        ncfg.peer_auth_secret = secret;
        if (collect_tokens) {
            ncfg.on_token_event = [&last_tokens](uint64_t sid,
                                                 uint32_t pos,
                                                 int32_t tok,
                                                 bool is_final,
                                                 gpumesh::ExecutionStatus st) {
                last_tokens.record(sid, pos, tok, is_final, st);
            };
        }
        ncfg.on_session_finished = [&waiter](uint64_t sid,
                                             gpumesh::ExecutionStatus st,
                                             const std::string& err) {
            waiter.notify(sid, st, err);
        };
        return ncfg;
    };

    gpumesh::WorkerNode first(make_node_cfg("first", gpumesh::StageRole::FIRST, 0, 7, first_done, false), make_backend());
    gpumesh::WorkerNode mid1(make_node_cfg("mid1", gpumesh::StageRole::MIDDLE, 8, 15, mid1_done, false), make_backend());
    gpumesh::WorkerNode mid2(make_node_cfg("mid2", gpumesh::StageRole::MIDDLE, 16, 23, mid2_done, false), make_backend());
    gpumesh::WorkerNode last(make_node_cfg("last", gpumesh::StageRole::LAST, 24, 31, last_done, true), make_backend());

    CHECK(first.start() && mid1.start() && mid2.start() && last.start());
    first.set_next_endpoint("127.0.0.1", mid1.bound_port());
    mid1.set_next_endpoint("127.0.0.1", mid2.bound_port());
    mid2.set_next_endpoint("127.0.0.1", last.bound_port());
    last.set_next_endpoint("127.0.0.1", first.bound_port());

    CHECK(first.run_session_prompt(/*session_id=*/2001ULL, prompt, cfg));

    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    CHECK(last_done.wait(kTimeout));
    CHECK(first_done.wait(kTimeout));

    first.stop();
    mid1.stop();
    mid2.stop();
    last.stop();

    CHECK(last_done.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(first_done.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

    const auto events = last_tokens.snapshot();
    CHECK(events.size() == 4u);
    const std::vector<int32_t> expected_tokens = {101, 102, 103, 104};
    const std::vector<uint32_t> expected_positions = {3u, 4u, 5u, 6u};
    for (std::size_t i = 0; i < events.size() && i < 4u; ++i) {
        CHECK(events[i].session_id == 2001ULL);
        CHECK(events[i].token_id == expected_tokens[i]);
        CHECK(events[i].sequence_pos == expected_positions[i]);
        CHECK(events[i].is_final == (i == 3u));
    }
}

void test_mismatched_secret_worker_pair() {
    const std::vector<int32_t> fixed = {101, 102, 103};
    const std::vector<int32_t> prompt = {1, 2, 3};
    const gpumesh::SessionConfig cfg = make_session_config(/*max_tokens=*/3);

    TokenCollector last_tokens;
    FinishWaiter first_done;
    FinishWaiter last_done;

    auto make_backend = [&]() {
        gpumesh::MockBackendConfig bcfg{};
        bcfg.hidden_size = 32;
        bcfg.vocab_size = 32000;
        bcfg.fixed_token_sequence = fixed;
        return std::make_shared<gpumesh::MockComputeBackend>(bcfg);
    };

    gpumesh::WorkerNodeConfig first_cfg{};
    first_cfg.worker_id = "auth-first";
    first_cfg.role = gpumesh::StageRole::FIRST;
    first_cfg.bind_host = "127.0.0.1";
    first_cfg.listen_port = 0;
    first_cfg.shard = make_shard(gpumesh::StageRole::FIRST, 0, 15);
    first_cfg.default_session_config = cfg;
    first_cfg.socket_timeout_ms = 2000;
    first_cfg.peer_auth_secret = "secret-alpha";
    first_cfg.on_session_finished = [&first_done](uint64_t sid,
                                                  gpumesh::ExecutionStatus st,
                                                  const std::string& err) {
        first_done.notify(sid, st, err);
    };

    gpumesh::WorkerNodeConfig last_cfg{};
    last_cfg.worker_id = "auth-last";
    last_cfg.role = gpumesh::StageRole::LAST;
    last_cfg.bind_host = "127.0.0.1";
    last_cfg.listen_port = 0;
    last_cfg.shard = make_shard(gpumesh::StageRole::LAST, 16, 31);
    last_cfg.default_session_config = cfg;
    last_cfg.socket_timeout_ms = 2000;
    last_cfg.peer_auth_secret = "secret-beta";
    last_cfg.on_token_event = [&last_tokens](uint64_t sid,
                                             uint32_t pos,
                                             int32_t tok,
                                             bool is_final,
                                             gpumesh::ExecutionStatus st) {
        last_tokens.record(sid, pos, tok, is_final, st);
    };
    last_cfg.on_session_finished = [&last_done](uint64_t sid,
                                                gpumesh::ExecutionStatus st,
                                                const std::string& err) {
        last_done.notify(sid, st, err);
    };

    gpumesh::WorkerNode first(first_cfg, make_backend());
    gpumesh::WorkerNode last(last_cfg, make_backend());

    CHECK(first.start() && last.start());
    first.set_next_endpoint("127.0.0.1", last.bound_port());
    last.set_next_endpoint("127.0.0.1", first.bound_port());

    CHECK(!first.run_session_prompt(/*session_id=*/2002ULL, prompt, cfg));
    CHECK(first_done.wait(std::chrono::milliseconds(3000)));
    CHECK(first_done.status == gpumesh::ExecutionStatus::ERROR);
    CHECK(last_tokens.snapshot().empty());

    first.stop();
    last.stop();
}

} // namespace

int main() {
    test_rfc4231_vectors();
    test_constant_time_equal();
    test_random_nonce();
    test_tcp_handshake_success();
    test_tcp_handshake_wrong_secrets();
    test_authenticated_four_worker_ring();
    test_mismatched_secret_worker_pair();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all GPUmesh peer auth unit tests passed.\n";
    return 0;
}
