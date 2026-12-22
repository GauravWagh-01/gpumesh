#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "gpumesh/mock_backend.hpp"
#include "gpumesh/types.hpp"
#include "gpumesh/worker_manager.hpp"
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

gpumesh::WorkerRecord make_worker_record(const std::string& id,
                                         uint16_t port,
                                         uint64_t last_heartbeat_ms,
                                         gpumesh::WorkerState state = gpumesh::WorkerState::AVAILABLE) {
    gpumesh::WorkerRecord rec{};
    rec.worker_id = id;
    rec.host = "127.0.0.1";
    rec.port = port;
    rec.role = gpumesh::StageRole::SINGLE;
    rec.state = state;
    rec.vram_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
    rec.ram_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    rec.last_heartbeat_ms = last_heartbeat_ms;
    return rec;
}

gpumesh::ShardAssignment make_shard(gpumesh::StageRole role,
                                    uint32_t start_layer,
                                    uint32_t end_layer) {
    gpumesh::ShardAssignment shard{};
    shard.model_id = "sim-llama-32l";
    shard.model_version = "v1";
    shard.role = role;
    shard.start_layer = start_layer;
    shard.end_layer = end_layer;
    return shard;
}

gpumesh::SessionConfig make_session_config(uint32_t max_tokens,
                                           std::vector<int32_t> eos_tokens = {}) {
    gpumesh::SessionConfig cfg{};
    cfg.context_length = 256;
    cfg.batch_size = 1;
    cfg.stop.max_tokens = max_tokens;
    cfg.stop.eos_token_ids = std::move(eos_tokens);
    return cfg;
}

void test_worker_manager_validation() {
    gpumesh::WorkerManager wm;

    CHECK(wm.register_worker(make_worker_record("w0", 5000, 1000)));
    CHECK(wm.register_worker(make_worker_record("w1", 5001, 1000)));
    CHECK(wm.register_worker(make_worker_record("w2", 5002, 1000)));
    CHECK(wm.register_worker(make_worker_record("w3", 5003, 1000)));
    CHECK(!wm.register_worker(make_worker_record("w0", 5000, 1000)));
    CHECK(wm.available_worker_count() == 4u);

    const std::vector<std::string> ids = {"w0", "w1", "w2", "w3"};
    std::string err;

    // Gap in layers (missing layer 8).
    {
        const std::vector<gpumesh::ShardAssignment> bad_gap = {
            make_shard(gpumesh::StageRole::FIRST, 0, 7),
            make_shard(gpumesh::StageRole::MIDDLE, 9, 15),
            make_shard(gpumesh::StageRole::MIDDLE, 16, 23),
            make_shard(gpumesh::StageRole::LAST, 24, 31),
        };
        CHECK(!wm.assign_pipeline("p-gap", 32, bad_gap, ids, err));
        CHECK(!err.empty());
        CHECK(wm.available_worker_count() == 4u);
    }

    // Overlap in layers (layer 7 assigned twice).
    {
        const std::vector<gpumesh::ShardAssignment> bad_overlap = {
            make_shard(gpumesh::StageRole::FIRST, 0, 7),
            make_shard(gpumesh::StageRole::MIDDLE, 7, 15),
            make_shard(gpumesh::StageRole::MIDDLE, 16, 23),
            make_shard(gpumesh::StageRole::LAST, 24, 31),
        };
        CHECK(!wm.assign_pipeline("p-overlap", 32, bad_overlap, ids, err));
        CHECK(!err.empty());
        CHECK(wm.available_worker_count() == 4u);
    }

    // Wrong role (SINGLE used in 4-worker pipeline).
    {
        const std::vector<gpumesh::ShardAssignment> bad_role = {
            make_shard(gpumesh::StageRole::SINGLE, 0, 7),
            make_shard(gpumesh::StageRole::MIDDLE, 8, 15),
            make_shard(gpumesh::StageRole::MIDDLE, 16, 23),
            make_shard(gpumesh::StageRole::LAST, 24, 31),
        };
        CHECK(!wm.assign_pipeline("p-role", 32, bad_role, ids, err));
        CHECK(!err.empty());
        CHECK(wm.available_worker_count() == 4u);
    }

    // Valid contiguous 4-worker 0..31 assignment.
    const std::vector<gpumesh::ShardAssignment> good = {
        make_shard(gpumesh::StageRole::FIRST, 0, 7),
        make_shard(gpumesh::StageRole::MIDDLE, 8, 15),
        make_shard(gpumesh::StageRole::MIDDLE, 16, 23),
        make_shard(gpumesh::StageRole::LAST, 24, 31),
    };
    CHECK(wm.assign_pipeline("p-main", 32, good, ids, err));
    CHECK(err.empty());
    CHECK(wm.available_worker_count() == 0u);

    const auto w0 = wm.get_worker("w0");
    const auto w2 = wm.get_worker("w2");
    const auto w3 = wm.get_worker("w3");
    CHECK(w0.has_value() && w0->state == gpumesh::WorkerState::BUSY &&
          w0->role == gpumesh::StageRole::FIRST &&
          w0->assigned_start_layer == 0u && w0->assigned_end_layer == 7u);
    CHECK(w2.has_value() && w2->state == gpumesh::WorkerState::BUSY &&
          w2->role == gpumesh::StageRole::MIDDLE &&
          w2->assigned_start_layer == 16u && w2->assigned_end_layer == 23u);
    CHECK(w3.has_value() && w3->state == gpumesh::WorkerState::BUSY &&
          w3->role == gpumesh::StageRole::LAST &&
          w3->assigned_start_layer == 24u && w3->assigned_end_layer == 31u);

    // Heartbeat keeps w0, w1, w3 fresh while w2 goes stale.
    CHECK(wm.heartbeat("w0", 5000, gpumesh::WorkerState::BUSY));
    CHECK(wm.heartbeat("w1", 5000, gpumesh::WorkerState::BUSY));
    CHECK(wm.heartbeat("w3", 5000, gpumesh::WorkerState::BUSY));
    CHECK(!wm.heartbeat("unknown", 5000, gpumesh::WorkerState::AVAILABLE));

    const auto not_stale_yet = wm.mark_stale_workers(5999, 5000);
    CHECK(not_stale_yet.empty());

    const auto stale = wm.mark_stale_workers(6001, 5000);
    CHECK(stale.size() == 1u && stale[0] == "w2");
    const auto w2_disconnected = wm.get_worker("w2");
    CHECK(w2_disconnected.has_value() &&
          w2_disconnected->state == gpumesh::WorkerState::DISCONNECTED);

    // Release frees non-disconnected workers (w0, w1, w3) and leaves w2 DISCONNECTED.
    wm.release_pipeline("p-main");
    CHECK(wm.available_worker_count() == 3u);
    CHECK(wm.get_worker("w0")->state == gpumesh::WorkerState::AVAILABLE);
    CHECK(wm.get_worker("w2")->state == gpumesh::WorkerState::DISCONNECTED);
    CHECK(wm.get_worker("w3")->state == gpumesh::WorkerState::AVAILABLE);

    // Single-worker validation.
    CHECK(!wm.assign_pipeline("p-single-bad",
                              16,
                              {make_shard(gpumesh::StageRole::FIRST, 0, 15)},
                              {"w0"},
                              err));
    CHECK(wm.assign_pipeline("p-single-ok",
                             16,
                             {make_shard(gpumesh::StageRole::SINGLE, 0, 15)},
                             {"w0"},
                             err));
    wm.release_pipeline("p-single-ok");
    CHECK(wm.available_worker_count() == 3u);
}

struct FourWorkerRing {
    TokenCollector last_tokens{};
    FinishWaiter first_done{};
    FinishWaiter mid1_done{};
    FinishWaiter mid2_done{};
    FinishWaiter last_done{};

    std::unique_ptr<gpumesh::WorkerNode> first;
    std::unique_ptr<gpumesh::WorkerNode> mid1;
    std::unique_ptr<gpumesh::WorkerNode> mid2;
    std::unique_ptr<gpumesh::WorkerNode> last;

    bool start(const gpumesh::SessionConfig& session_cfg,
               const std::vector<int32_t>& fixed_tokens,
               std::optional<uint32_t> mid2_fail_on_step = std::nullopt) {
        auto make_backend = [&](std::optional<uint32_t> fail_step) {
            gpumesh::MockBackendConfig bcfg{};
            bcfg.hidden_size = 32;
            bcfg.vocab_size = 32000;
            bcfg.prefill_latency_ms = 0;
            bcfg.decode_latency_ms = 0;
            bcfg.fixed_token_sequence = fixed_tokens;
            bcfg.fail_on_step = fail_step;
            bcfg.fail_error_code = 500;
            bcfg.fail_error_message = "injected MIDDLE-2 failure";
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
            ncfg.default_session_config = session_cfg;
            ncfg.socket_timeout_ms = 5000;
            if (collect_tokens) {
                ncfg.on_token_event = [this](uint64_t sid,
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

        first = std::make_unique<gpumesh::WorkerNode>(
            make_node_cfg("first", gpumesh::StageRole::FIRST, 0, 7, first_done, false),
            make_backend(std::nullopt));
        mid1 = std::make_unique<gpumesh::WorkerNode>(
            make_node_cfg("mid1", gpumesh::StageRole::MIDDLE, 8, 15, mid1_done, false),
            make_backend(std::nullopt));
        mid2 = std::make_unique<gpumesh::WorkerNode>(
            make_node_cfg("mid2", gpumesh::StageRole::MIDDLE, 16, 23, mid2_done, false),
            make_backend(mid2_fail_on_step));
        last = std::make_unique<gpumesh::WorkerNode>(
            make_node_cfg("last", gpumesh::StageRole::LAST, 24, 31, last_done, true),
            make_backend(std::nullopt));

        if (!first->start() || !mid1->start() || !mid2->start() || !last->start()) {
            return false;
        }
        if (first->bound_port() == 0u || mid1->bound_port() == 0u ||
            mid2->bound_port() == 0u || last->bound_port() == 0u) {
            return false;
        }

        // Wire closed-loop P2P ring: FIRST -> MIDDLE-1 -> MIDDLE-2 -> LAST -> FIRST.
        first->set_next_endpoint("127.0.0.1", mid1->bound_port());
        mid1->set_next_endpoint("127.0.0.1", mid2->bound_port());
        mid2->set_next_endpoint("127.0.0.1", last->bound_port());
        last->set_next_endpoint("127.0.0.1", first->bound_port());
        return true;
    }

    void stop() {
        if (first) first->stop();
        if (mid1) mid1->stop();
        if (mid2) mid2->stop();
        if (last) last->stop();
    }
};

std::vector<int32_t> test_four_worker_ring_max_tokens() {
    const std::vector<int32_t> fixed = {101, 102, 103, 104, 105};
    const std::vector<int32_t> prompt = {1, 2, 3};
    const gpumesh::SessionConfig cfg = make_session_config(/*max_tokens=*/4);

    FourWorkerRing ring;
    CHECK(ring.start(cfg, fixed));
    CHECK(ring.first->run_session_prompt(/*session_id=*/1001ULL, prompt, cfg));

    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    CHECK(ring.last_done.wait(kTimeout));
    CHECK(ring.first_done.wait(kTimeout));
    ring.stop();

    CHECK(ring.last_done.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    CHECK(ring.first_done.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);

    const auto events = ring.last_tokens.snapshot();
    CHECK(events.size() == 4u);

    const std::vector<int32_t> expected_tokens = {101, 102, 103, 104};
    const std::vector<uint32_t> expected_positions = {3u, 4u, 5u, 6u};
    std::vector<int32_t> actual_tokens;

    for (std::size_t i = 0; i < events.size() && i < 4u; ++i) {
        CHECK(events[i].session_id == 1001ULL);
        CHECK(events[i].token_id == expected_tokens[i]);
        CHECK(events[i].sequence_pos == expected_positions[i]);
        CHECK(events[i].is_final == (i == 3u));
        actual_tokens.push_back(events[i].token_id);
    }
    if (!events.empty()) {
        CHECK(events.back().status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    }

    return actual_tokens;
}

void test_four_worker_ring_eos_stop() {
    const std::vector<int32_t> fixed = {101, 102, 103, 104, 105};
    const std::vector<int32_t> prompt = {1, 2, 3};
    const gpumesh::SessionConfig cfg = make_session_config(/*max_tokens=*/10, /*eos_tokens=*/{103});

    FourWorkerRing ring;
    CHECK(ring.start(cfg, fixed));
    CHECK(ring.first->run_session_prompt(/*session_id=*/1002ULL, prompt, cfg));

    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    CHECK(ring.last_done.wait(kTimeout));
    CHECK(ring.first_done.wait(kTimeout));
    ring.stop();

    CHECK(ring.last_done.status == gpumesh::ExecutionStatus::STOP_EOS);
    CHECK(ring.first_done.status == gpumesh::ExecutionStatus::STOP_EOS);

    const auto events = ring.last_tokens.snapshot();
    CHECK(events.size() == 3u);

    const std::vector<int32_t> expected_tokens = {101, 102, 103};
    const std::vector<uint32_t> expected_positions = {3u, 4u, 5u};
    for (std::size_t i = 0; i < events.size() && i < 3u; ++i) {
        CHECK(events[i].session_id == 1002ULL);
        CHECK(events[i].token_id == expected_tokens[i]);
        CHECK(events[i].sequence_pos == expected_positions[i]);
        CHECK(events[i].is_final == (i == 2u));
    }
    if (!events.empty()) {
        CHECK(events.back().status == gpumesh::ExecutionStatus::STOP_EOS);
    }
}

void test_single_worker_parity(const std::vector<int32_t>& ring_tokens) {
    const std::vector<int32_t> fixed = {101, 102, 103, 104, 105};
    const std::vector<int32_t> prompt = {1, 2, 3};
    const gpumesh::SessionConfig cfg = make_session_config(/*max_tokens=*/4);

    gpumesh::MockBackendConfig bcfg{};
    bcfg.hidden_size = 32;
    bcfg.vocab_size = 32000;
    bcfg.fixed_token_sequence = fixed;
    auto backend = std::make_shared<gpumesh::MockComputeBackend>(bcfg);

    TokenCollector collector;
    FinishWaiter waiter;

    gpumesh::WorkerNodeConfig ncfg{};
    ncfg.worker_id = "single";
    ncfg.role = gpumesh::StageRole::SINGLE;
    ncfg.bind_host = "127.0.0.1";
    ncfg.listen_port = 0;
    ncfg.shard = make_shard(gpumesh::StageRole::SINGLE, 0, 31);
    ncfg.default_session_config = cfg;
    ncfg.on_token_event = [&collector](uint64_t sid,
                                       uint32_t pos,
                                       int32_t tok,
                                       bool is_final,
                                       gpumesh::ExecutionStatus st) {
        collector.record(sid, pos, tok, is_final, st);
    };
    ncfg.on_session_finished = [&waiter](uint64_t sid,
                                         gpumesh::ExecutionStatus st,
                                         const std::string& err) {
        waiter.notify(sid, st, err);
    };

    gpumesh::WorkerNode node(ncfg, backend);
    CHECK(node.start());
    CHECK(node.bound_port() == 0u);
    CHECK(node.run_session_prompt(/*session_id=*/1003ULL, prompt, cfg));
    CHECK(waiter.wait(std::chrono::milliseconds(5000)));
    node.stop();

    CHECK(waiter.status == gpumesh::ExecutionStatus::STOP_MAX_TOKENS);
    const auto events = collector.snapshot();
    CHECK(events.size() == 4u);

    std::vector<int32_t> single_tokens;
    for (std::size_t i = 0; i < events.size(); ++i) {
        single_tokens.push_back(events[i].token_id);
        CHECK(events[i].sequence_pos == static_cast<uint32_t>(3u + i));
        CHECK(events[i].is_final == (i == 3u));
    }
    CHECK(single_tokens == ring_tokens);
}

void test_worker_failure_propagation() {
    const std::vector<int32_t> fixed = {101, 102, 103, 104, 105};
    const std::vector<int32_t> prompt = {1, 2, 3};
    const gpumesh::SessionConfig cfg = make_session_config(/*max_tokens=*/4);

    FourWorkerRing ring;
    CHECK(ring.start(cfg, fixed, /*mid2_fail_on_step=*/2u));
    CHECK(ring.first->run_session_prompt(/*session_id=*/1004ULL, prompt, cfg));

    constexpr auto kTimeout = std::chrono::milliseconds(8000);
    CHECK(ring.mid2_done.wait(kTimeout));
    CHECK(ring.last_done.wait(kTimeout));
    ring.stop();

    CHECK(ring.mid2_done.status == gpumesh::ExecutionStatus::ERROR);
    CHECK(!ring.mid2_done.error.empty());
    CHECK(ring.last_done.status == gpumesh::ExecutionStatus::ERROR);
    CHECK(!ring.last_done.error.empty());

    const auto events = ring.last_tokens.snapshot();
    CHECK(events.size() < 4u);
}

} // namespace

int main() {
    test_worker_manager_validation();
    const std::vector<int32_t> ring_tokens = test_four_worker_ring_max_tokens();
    test_four_worker_ring_eos_stop();
    test_single_worker_parity(ring_tokens);
    test_worker_failure_propagation();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }

    std::cout << "PASSED: all GPUmesh 4-worker simulation checks passed.\n";
    return 0;
}
