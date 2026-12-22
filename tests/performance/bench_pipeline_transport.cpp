#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <thread>
#include <vector>

#include "gpumesh/tcp_transport.hpp"
#include "gpumesh/tensor_buffer_pool.hpp"
#include "gpumesh/wire_protocol.hpp"

namespace {

using Clock = std::chrono::steady_clock;

void require(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "[FAIL] " << message << '\n';
        std::exit(1);
    }
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) {
        return 0.0;
    }
    const double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1u);
    const auto lo = static_cast<std::size_t>(std::floor(idx));
    const auto hi = static_cast<std::size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] + frac * (sorted[hi] - sorted[lo]);
}

void write_u32_le(uint8_t* dst, uint32_t value) noexcept {
    dst[0] = static_cast<uint8_t>(value & 0xFFu);
    dst[1] = static_cast<uint8_t>((value >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((value >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((value >> 24) & 0xFFu);
}

uint32_t read_u32_le(const uint8_t* src) noexcept {
    return (static_cast<uint32_t>(src[0])) |
           (static_cast<uint32_t>(src[1]) << 8) |
           (static_cast<uint32_t>(src[2]) << 16) |
           (static_cast<uint32_t>(src[3]) << 24);
}

struct LoopbackPair {
    gpumesh::net::TcpServer server{};
    gpumesh::net::TcpSocket client{};
    gpumesh::net::TcpSocket accepted{};
};

LoopbackPair open_loopback() {
    LoopbackPair pair;
    require(pair.server.bind_and_listen("127.0.0.1", 0), "server bind_and_listen failed");
    const uint16_t port = pair.server.local_port();
    require(port > 0, "server ephemeral port must be > 0");

    std::thread acceptor([&]() {
        pair.accepted = pair.server.accept_one(3000);
    });
    pair.client = gpumesh::net::TcpClient::connect("127.0.0.1", port, 3000, 10, 10);
    acceptor.join();

    require(pair.client.valid(), "client connect failed");
    require(pair.accepted.valid(), "server accept failed");
    require(pair.client.set_nodelay(true), "client TCP_NODELAY failed");
    require(pair.accepted.set_nodelay(true), "server TCP_NODELAY failed");
    return pair;
}

void test_tensor_buffer_pool() {
    gpumesh::TensorBufferPool pool(4u, 32u * 1024u);
    {
        const auto s0 = pool.stats();
        require(s0.hits == 0 && s0.misses == 0 && s0.allocations == 0 &&
                s0.returns == 0 && s0.evictions == 0,
                "initial pool stats must be zero");
    }

    // Best-fit reuse across 3 distinct capacities.
    {
        auto b1 = pool.acquire(4096u);
        auto b2 = pool.acquire(16384u);
        auto b3 = pool.acquire(8192u);
        require(b1.size() == 4096u && b1.capacity() >= 4096u, "b1 size/capacity mismatch");
        require(b2.size() == 16384u && b2.capacity() >= 16384u, "b2 size/capacity mismatch");
        require(b3.size() == 8192u && b3.capacity() >= 8192u, "b3 size/capacity mismatch");
        b1.data()[0] = 0xAAu;
        b2.data()[0] = 0xBBu;
        b3.data()[0] = 0xCCu;
    }
    require(pool.cached_count() == 3u, "pool should hold 3 returned buffers");

    const uint8_t* ptr_before = nullptr;
    {
        // Request 6000 bytes -> best fit should be the 8192-byte buffer.
        auto best = pool.acquire(6000u);
        require(best.capacity() == 8192u, "best-fit should select 8192-byte buffer");
        require(best.size() == 6000u, "best-fit buffer size should equal requested min_bytes");
        ptr_before = best.data();

        // Move semantics check.
        gpumesh::TensorBufferPool::PooledBuffer moved(std::move(best));
        require(moved.data() == ptr_before, "moved buffer should retain storage pointer");
        require(moved.size() == 6000u, "moved buffer should retain size");
        gpumesh::TensorBufferPool::PooledBuffer moved2;
        moved2 = std::move(moved);
        require(moved2.data() == ptr_before, "move-assigned buffer should retain storage pointer");
    }
    const auto s1 = pool.stats();
    require(s1.hits == 1u && s1.misses == 3u && s1.allocations == 3u &&
            s1.returns == 4u && s1.evictions == 0u,
            "pool stats mismatch after best-fit reuse");

    // Oversized buffer eviction (> max_single_buffer_bytes).
    {
        auto big = pool.acquire(40u * 1024u);
        require(big.capacity() >= 40u * 1024u, "big buffer allocation failed");
    }
    const auto s2 = pool.stats();
    require(s2.evictions == 1u, "oversized buffer should be evicted on return");
    require(pool.cached_count() == 3u, "cached count must remain 3 after oversized eviction");

    // Max cached buffers eviction (> 4).
    {
        auto a = pool.acquire(1024u);
        auto b = pool.acquire(1024u);
        auto c = pool.acquire(1024u);
        auto d = pool.acquire(1024u);
        auto e = pool.acquire(1024u);
        (void)a;
        (void)b;
        (void)c;
        (void)d;
        (void)e;
    }
    const auto s3 = pool.stats();
    require(pool.cached_count() == 4u, "cached count must be capped at max_cached_buffers");
    require(s3.evictions == 2u, "5th cached buffer should be evicted");

    // Thread-safety smoke test.
    gpumesh::TensorBufferPool mt_pool(8u, 1024u * 1024u);
    std::vector<std::thread> threads;
    constexpr int kThreads = 4;
    constexpr int kOpsPerThread = 50;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            for (int i = 0; i < kOpsPerThread; ++i) {
                const std::size_t sz = 256u + static_cast<std::size_t>((t + i) % 8) * 512u;
                auto buf = mt_pool.acquire(sz);
                std::memset(buf.data(), static_cast<int>(t + i), sz);
                require(buf.size() == sz, "mt_pool buffer size mismatch");
            }
        });
    }
    for (auto& th : threads) {
        th.join();
    }
    const auto smt = mt_pool.stats();
    require(smt.hits + smt.misses == static_cast<std::size_t>(kThreads * kOpsPerThread),
            "mt_pool hits+misses must equal total acquires");
    require(smt.returns == static_cast<std::size_t>(kThreads * kOpsPerThread),
            "mt_pool returns must equal total acquires");
}

void test_transport_correctness() {
    gpumesh::net::TcpSocket invalid_sock;
    require(!invalid_sock.set_socket_buffers(65536u, 65536u),
            "set_socket_buffers must fail on invalid socket");

    auto pair = open_loopback();
    require(!pair.client.set_socket_buffers(0u, 65536u),
            "set_socket_buffers must reject 0 recv buffer");
    require(!pair.client.set_socket_buffers(65536u, 0u),
            "set_socket_buffers must reject 0 send buffer");
    require(pair.client.set_socket_buffers(256u * 1024u, 256u * 1024u),
            "client set_socket_buffers failed");
    require(pair.accepted.set_socket_buffers(256u * 1024u, 256u * 1024u),
            "server set_socket_buffers failed");

    // 1. Header-only frame via send_frame_view / recv_frame_into.
    gpumesh::FrameHeader hb{};
    hb.message_type = gpumesh::MessageType::HEARTBEAT;
    hb.session_id = 42u;
    hb.sequence_id = 7u;
    hb.data_type = gpumesh::DataType::INT32;
    require(pair.client.send_frame_view(hb, nullptr, 0u), "send_frame_view heartbeat failed");

    gpumesh::FrameHeader rx_hdr{};
    std::vector<uint8_t> rx_buf;
    gpumesh::ValidationError err = gpumesh::ValidationError::NONE;
    require(pair.accepted.recv_frame_into(rx_hdr, rx_buf, err), "recv_frame_into heartbeat failed");
    require(err == gpumesh::ValidationError::NONE, "heartbeat validation error");
    require(rx_hdr.message_type == gpumesh::MessageType::HEARTBEAT &&
            rx_hdr.session_id == 42u && rx_buf.empty(),
            "heartbeat header/payload mismatch");

    // 2. Repeated ACTIVATION_DATA frames verifying capacity reuse across sizes.
    constexpr std::size_t kBig = 65536u;
    constexpr std::size_t kSmall = 32768u;
    std::vector<uint8_t> tx_big(kBig, 0x5Au);
    std::vector<uint8_t> tx_small(kSmall, 0x3Cu);

    gpumesh::FrameHeader act_hdr{};
    act_hdr.message_type = gpumesh::MessageType::ACTIVATION_DATA;
    act_hdr.session_id = 99u;
    act_hdr.data_type = gpumesh::DataType::FP32;
    act_hdr.dims = {1u, 1u, 1u, static_cast<uint32_t>(kBig / 4u)};

    require(pair.client.send_frame_view(act_hdr, tx_big.data(), tx_big.size()),
            "send_frame_view big 1 failed");
    require(pair.accepted.recv_frame_into(rx_hdr, rx_buf, err),
            "recv_frame_into big 1 failed");
    const std::size_t cap_after_first = rx_buf.capacity();
    const uint8_t* ptr_after_first = rx_buf.data();
    require(rx_buf.size() == kBig && cap_after_first >= kBig, "big 1 size/capacity mismatch");
    require(std::memcmp(rx_buf.data(), tx_big.data(), kBig) == 0, "big 1 payload mismatch");

    act_hdr.dims = {1u, 1u, 1u, static_cast<uint32_t>(kSmall / 4u)};
    require(pair.client.send_frame_view(act_hdr, tx_small.data(), tx_small.size()),
            "send_frame_view small failed");
    require(pair.accepted.recv_frame_into(rx_hdr, rx_buf, err),
            "recv_frame_into small failed");
    require(rx_buf.size() == kSmall && rx_buf.capacity() == cap_after_first &&
            rx_buf.data() == ptr_after_first,
            "recv_frame_into must reuse capacity for smaller frame");
    require(std::memcmp(rx_buf.data(), tx_small.data(), kSmall) == 0, "small payload mismatch");

    act_hdr.dims = {1u, 1u, 1u, static_cast<uint32_t>(kBig / 4u)};
    require(pair.client.send_frame_view(act_hdr, tx_big.data(), tx_big.size()),
            "send_frame_view big 2 failed");
    require(pair.accepted.recv_frame_into(rx_hdr, rx_buf, err),
            "recv_frame_into big 2 failed");
    require(rx_buf.size() == kBig && rx_buf.capacity() == cap_after_first &&
            rx_buf.data() == ptr_after_first,
            "recv_frame_into must reuse capacity for same-size frame");

    // 3. Backward-compatible send_frame / recv_frame check.
    std::array<uint8_t, 4> tok_bytes{};
    write_u32_le(tok_bytes.data(), 12345u);
    std::vector<uint8_t> tok_vec(tok_bytes.begin(), tok_bytes.end());
    gpumesh::FrameHeader tok_hdr{};
    tok_hdr.message_type = gpumesh::MessageType::TOKEN_ID;
    tok_hdr.session_id = 77u;
    tok_hdr.data_type = gpumesh::DataType::INT32;
    tok_hdr.dims = {1u, 1u, 1u, 1u};
    require(pair.client.send_frame(tok_hdr, tok_vec), "send_frame compat failed");
    require(pair.accepted.recv_frame(rx_hdr, rx_buf, err), "recv_frame compat failed");
    require(rx_hdr.message_type == gpumesh::MessageType::TOKEN_ID &&
            rx_buf.size() == 4u && read_u32_le(rx_buf.data()) == 12345u,
            "compat token payload mismatch");
}

struct LatencyStats {
    int iters = 0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double mean_us = 0.0;
};

LatencyStats bench_token_ping_pong(int iters) {
    auto pair = open_loopback();
    require(pair.client.set_socket_buffers(256u * 1024u, 256u * 1024u),
            "bench client set_socket_buffers failed");
    require(pair.accepted.set_socket_buffers(256u * 1024u, 256u * 1024u),
            "bench server set_socket_buffers failed");

    constexpr int kWarmup = 20;
    const int total = kWarmup + iters;

    std::thread echo_thread([&]() {
        gpumesh::FrameHeader rx_hdr{};
        std::vector<uint8_t> rx_buf;
        rx_buf.reserve(4u);
        gpumesh::ValidationError err = gpumesh::ValidationError::NONE;
        for (int i = 0; i < total; ++i) {
            require(pair.accepted.recv_frame_into(rx_hdr, rx_buf, err),
                    "ping-pong server recv failed");
            require(pair.accepted.send_frame_view(rx_hdr, rx_buf.data(), rx_buf.size()),
                    "ping-pong server echo failed");
        }
    });

    std::vector<double> rtts_us;
    rtts_us.reserve(static_cast<std::size_t>(iters));

    gpumesh::FrameHeader tx_hdr{};
    tx_hdr.message_type = gpumesh::MessageType::TOKEN_ID;
    tx_hdr.session_id = 1001u;
    tx_hdr.data_type = gpumesh::DataType::INT32;
    tx_hdr.dims = {1u, 1u, 1u, 1u};

    gpumesh::FrameHeader rx_hdr{};
    std::vector<uint8_t> rx_buf;
    rx_buf.reserve(4u);
    gpumesh::ValidationError err = gpumesh::ValidationError::NONE;
    std::array<uint8_t, 4> token_payload{};

    for (int i = 0; i < total; ++i) {
        write_u32_le(token_payload.data(), static_cast<uint32_t>(i));
        tx_hdr.sequence_pos = static_cast<uint32_t>(i);
        const auto t0 = Clock::now();
        require(pair.client.send_frame_view(tx_hdr, token_payload.data(), token_payload.size()),
                "ping-pong client send failed");
        require(pair.client.recv_frame_into(rx_hdr, rx_buf, err),
                "ping-pong client recv failed");
        const auto t1 = Clock::now();
        require(rx_buf.size() == 4u && read_u32_le(rx_buf.data()) == static_cast<uint32_t>(i),
                "ping-pong token mismatch");
        if (i >= kWarmup) {
            const double us =
                std::chrono::duration<double, std::micro>(t1 - t0).count();
            rtts_us.push_back(us);
        }
    }

    echo_thread.join();

    std::sort(rtts_us.begin(), rtts_us.end());
    const double sum = std::accumulate(rtts_us.begin(), rtts_us.end(), 0.0);
    LatencyStats out{};
    out.iters = iters;
    out.p50_us = percentile_sorted(rtts_us, 50.0);
    out.p95_us = percentile_sorted(rtts_us, 95.0);
    out.p99_us = percentile_sorted(rtts_us, 99.0);
    out.mean_us = sum / static_cast<double>(rtts_us.size());
    return out;
}

struct ThroughputResult {
    int iters = 0;
    std::size_t payload_bytes = 0;
    double baseline_mb_s = 0.0;
    double tuned_mb_s = 0.0;
    double speedup = 0.0;
    double pool_hit_rate_pct = 0.0;
    gpumesh::PoolStats pool_stats{};
};

ThroughputResult bench_activation_64k(int iters, std::size_t payload_bytes) {
    // Source pattern to copy/send so both baseline and tuned paths do equivalent payload work.
    std::vector<uint8_t> source(payload_bytes);
    for (std::size_t i = 0; i < payload_bytes; ++i) {
        source[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xFFu);
    }

    gpumesh::FrameHeader tx_hdr{};
    tx_hdr.message_type = gpumesh::MessageType::ACTIVATION_DATA;
    tx_hdr.session_id = 2002u;
    tx_hdr.data_type = gpumesh::DataType::FP32;
    tx_hdr.dims = {1u, 1u, 1u, static_cast<uint32_t>(payload_bytes / 4u)};

    const double total_mb =
        (static_cast<double>(iters) * static_cast<double>(payload_bytes)) / 1.0e6;

    // --- Baseline: fresh std::vector allocation per frame + default socket buffers ---
    double baseline_mb_s = 0.0;
    {
        auto pair = open_loopback();
        std::atomic<uint64_t> rx_check{0};
        std::thread receiver([&]() {
            gpumesh::FrameHeader rx_hdr{};
            gpumesh::ValidationError err = gpumesh::ValidationError::NONE;
            uint64_t acc = 0;
            for (int i = 0; i < iters; ++i) {
                std::vector<uint8_t> fresh_rx;
                require(pair.accepted.recv_frame(rx_hdr, fresh_rx, err),
                        "baseline recv_frame failed");
                require(fresh_rx.size() == payload_bytes &&
                        rx_hdr.sequence_pos == static_cast<uint32_t>(i),
                        "baseline payload size/seq mismatch");
                acc ^= static_cast<uint64_t>(fresh_rx[0]) ^
                       (static_cast<uint64_t>(fresh_rx[payload_bytes / 2u]) << 8) ^
                       (static_cast<uint64_t>(fresh_rx[payload_bytes - 1u]) << 16);
            }
            rx_check.store(acc, std::memory_order_release);
        });

        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            std::vector<uint8_t> fresh_tx(payload_bytes);
            std::memcpy(fresh_tx.data(), source.data(), payload_bytes);
            tx_hdr.sequence_pos = static_cast<uint32_t>(i);
            require(pair.client.send_frame(tx_hdr, fresh_tx), "baseline send_frame failed");
        }
        receiver.join();
        const auto t1 = Clock::now();

        const uint64_t sample =
            static_cast<uint64_t>(source[0]) ^
            (static_cast<uint64_t>(source[payload_bytes / 2u]) << 8) ^
            (static_cast<uint64_t>(source[payload_bytes - 1u]) << 16);
        const uint64_t expected_check = (iters % 2 == 0) ? 0ULL : sample;
        require(rx_check.load(std::memory_order_acquire) == expected_check,
                "baseline sentinel mismatch");

        const double sec = std::chrono::duration<double>(t1 - t0).count();
        baseline_mb_s = (sec > 0.0) ? (total_mb / sec) : 0.0;
    }

    // --- Tuned: 1 MiB socket buffers + send_frame_view + recv_frame_into + TensorBufferPool ---
    gpumesh::TensorBufferPool tx_pool(8u, 4u * 1024u * 1024u);
    gpumesh::TensorBufferPool rx_pool(8u, 4u * 1024u * 1024u);
    double tuned_mb_s = 0.0;
    {
        auto pair = open_loopback();
        require(pair.client.set_socket_buffers(1024u * 1024u, 1024u * 1024u),
                "tuned client set_socket_buffers failed");
        require(pair.accepted.set_socket_buffers(1024u * 1024u, 1024u * 1024u),
                "tuned server set_socket_buffers failed");

        std::atomic<uint64_t> rx_check{0};
        std::thread receiver([&]() {
            gpumesh::FrameHeader rx_hdr{};
            gpumesh::ValidationError err = gpumesh::ValidationError::NONE;
            uint64_t acc = 0;
            for (int i = 0; i < iters; ++i) {
                auto pooled = rx_pool.acquire(payload_bytes);
                require(pair.accepted.recv_frame_into(rx_hdr, pooled.vec(), err),
                        "tuned recv_frame_into failed");
                require(pooled.size() == payload_bytes &&
                        rx_hdr.sequence_pos == static_cast<uint32_t>(i),
                        "tuned payload size/seq mismatch");
                acc ^= static_cast<uint64_t>(pooled.data()[0]) ^
                       (static_cast<uint64_t>(pooled.data()[payload_bytes / 2u]) << 8) ^
                       (static_cast<uint64_t>(pooled.data()[payload_bytes - 1u]) << 16);
            }
            rx_check.store(acc, std::memory_order_release);
        });

        const auto t0 = Clock::now();
        for (int i = 0; i < iters; ++i) {
            auto pooled = tx_pool.acquire(payload_bytes);
            std::memcpy(pooled.data(), source.data(), payload_bytes);
            tx_hdr.sequence_pos = static_cast<uint32_t>(i);
            require(pair.client.send_frame_view(tx_hdr, pooled.data(), pooled.size()),
                    "tuned send_frame_view failed");
        }
        receiver.join();
        const auto t1 = Clock::now();

        const uint64_t sample =
            static_cast<uint64_t>(source[0]) ^
            (static_cast<uint64_t>(source[payload_bytes / 2u]) << 8) ^
            (static_cast<uint64_t>(source[payload_bytes - 1u]) << 16);
        const uint64_t expected_check = (iters % 2 == 0) ? 0ULL : sample;
        require(rx_check.load(std::memory_order_acquire) == expected_check,
                "tuned sentinel mismatch");

        const double sec = std::chrono::duration<double>(t1 - t0).count();
        tuned_mb_s = (sec > 0.0) ? (total_mb / sec) : 0.0;
    }

    const auto tx_s = tx_pool.stats();
    const auto rx_s = rx_pool.stats();
    gpumesh::PoolStats combined{};
    combined.hits = tx_s.hits + rx_s.hits;
    combined.misses = tx_s.misses + rx_s.misses;
    combined.allocations = tx_s.allocations + rx_s.allocations;
    combined.returns = tx_s.returns + rx_s.returns;
    combined.evictions = tx_s.evictions + rx_s.evictions;

    const std::size_t total_acquires = combined.hits + combined.misses;
    const double hit_rate_pct =
        (total_acquires > 0u)
            ? (100.0 * static_cast<double>(combined.hits) / static_cast<double>(total_acquires))
            : 0.0;

    ThroughputResult out{};
    out.iters = iters;
    out.payload_bytes = payload_bytes;
    out.baseline_mb_s = baseline_mb_s;
    out.tuned_mb_s = tuned_mb_s;
    out.speedup = (baseline_mb_s > 0.0) ? (tuned_mb_s / baseline_mb_s) : 0.0;
    out.pool_hit_rate_pct = hit_rate_pct;
    out.pool_stats = combined;
    return out;
}

} // namespace

int main() {
    const auto wall_start = Clock::now();

    test_tensor_buffer_pool();
    test_transport_correctness();

    const auto lat = bench_token_ping_pong(500);
    const auto tp = bench_activation_64k(200, 64u * 1024u);

    const auto wall_end = Clock::now();
    const double total_ms =
        std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[PASS] TensorBufferPool & TcpSocket transport tuning correctness checks\n";
    std::cout << "[BENCH] TOKEN_ID ping-pong (" << lat.iters << " iters): "
              << "p50=" << lat.p50_us << " us, "
              << "p95=" << lat.p95_us << " us, "
              << "p99=" << lat.p99_us << " us, "
              << "mean=" << lat.mean_us << " us\n";
    std::cout << "[BENCH] ACTIVATION_DATA 64 KiB (" << tp.iters << " frames): "
              << "baseline=" << tp.baseline_mb_s << " MB/s, "
              << "tuned=" << tp.tuned_mb_s << " MB/s, "
              << "speedup=" << tp.speedup << "x, "
              << "pool_hit_rate=" << tp.pool_hit_rate_pct << "% "
              << "(hits=" << tp.pool_stats.hits
              << ", misses=" << tp.pool_stats.misses
              << ", allocs=" << tp.pool_stats.allocations
              << ", evictions=" << tp.pool_stats.evictions << ")\n";
    std::cout << "[BENCH] total_elapsed=" << total_ms << " ms\n";

    std::cout << "BENCH_JSON:{\"token_ping_pong\":{\"iters\":" << lat.iters
              << ",\"p50_us\":" << lat.p50_us
              << ",\"p95_us\":" << lat.p95_us
              << ",\"p99_us\":" << lat.p99_us
              << ",\"mean_us\":" << lat.mean_us
              << "},\"activation_64k\":{\"iters\":" << tp.iters
              << ",\"payload_bytes\":" << tp.payload_bytes
              << ",\"baseline_mb_s\":" << tp.baseline_mb_s
              << ",\"tuned_mb_s\":" << tp.tuned_mb_s
              << ",\"speedup\":" << tp.speedup
              << ",\"pool_hit_rate_pct\":" << tp.pool_hit_rate_pct
              << ",\"pool_hits\":" << tp.pool_stats.hits
              << ",\"pool_misses\":" << tp.pool_stats.misses
              << ",\"pool_allocations\":" << tp.pool_stats.allocations
              << ",\"pool_evictions\":" << tp.pool_stats.evictions
              << "},\"total_elapsed_ms\":" << total_ms << "}\n";

    return 0;
}
