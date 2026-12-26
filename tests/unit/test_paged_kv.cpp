#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <unordered_set>
#include <vector>

#include "gpumesh/batch_scheduler.hpp"
#include "gpumesh/paged_kv_allocator.hpp"

namespace {

int g_failures = 0;

void check(bool condition, const char* expr, int line) {
    if (!condition) {
        std::cerr << "[FAIL] line " << line << ": " << expr << '\n';
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

gpumesh::PagedKvConfig make_config(uint64_t total_pages) {
    gpumesh::PagedKvConfig cfg{};
    cfg.tokens_per_page = 16u;
    cfg.page_bytes = 4096u;
    cfg.total_pages = total_pages;
    cfg.low_watermark_ratio = 0.50;
    cfg.high_watermark_ratio = 0.75;
    return cfg;
}

void test_allocation_and_isolation() {
    gpumesh::PagedKvAllocator alloc(make_config(8u));
    CHECK(alloc.total_pages() == 8u);
    CHECK(alloc.used_pages() == 0u);
    CHECK(alloc.free_pages() == 8u);
    CHECK(alloc.pages_for_tokens(0u) == 0u);
    CHECK(alloc.pages_for_tokens(1u) == 1u);
    CHECK(alloc.pages_for_tokens(16u) == 1u);
    CHECK(alloc.pages_for_tokens(17u) == 2u);

    CHECK(alloc.allocate_session(100u, 32u));  // 2 pages
    CHECK(alloc.allocate_session(200u, 48u));  // 3 pages
    CHECK(alloc.used_pages() == 5u);
    CHECK(alloc.free_pages() == 3u);
    CHECK(alloc.session_pages(100u) == 2u);
    CHECK(alloc.session_pages(200u) == 3u);
    CHECK(alloc.session_bytes(100u) == 2u * 4096u);
    CHECK(!alloc.has_session(300u));

    const auto table_100 = alloc.block_table(100u);
    const auto table_200 = alloc.block_table(200u);
    CHECK(table_100.size() == 2u);
    CHECK(table_200.size() == 3u);
    for (uint32_t page : table_100) {
        CHECK(std::find(table_200.begin(), table_200.end(), page) == table_200.end());
    }
    CHECK(alloc.block_table(300u).empty());

    // Duplicate session and insufficient capacity fail cleanly without leaks.
    CHECK(!alloc.allocate_session(100u, 16u));
    CHECK(!alloc.allocate_session(300u, 64u));  // needs 4 pages, only 3 free
    CHECK(!alloc.has_session(300u));
    CHECK(alloc.used_pages() == 5u);
    CHECK(alloc.free_pages() == 3u);

    CHECK(alloc.allocate_session(300u, 48u));  // exactly 3 remaining pages
    CHECK(alloc.free_pages() == 0u);
    CHECK(!alloc.allocate_session(400u, 16u));
    CHECK(alloc.used_pages() == 8u);
}

void test_growth_and_reclamation() {
    gpumesh::PagedKvAllocator alloc(make_config(6u));
    CHECK(alloc.allocate_session(1u, 16u));  // 1 page
    CHECK(alloc.ensure_capacity(1u, 48u));   // grows to 3 pages
    CHECK(alloc.session_pages(1u) == 3u);
    CHECK(alloc.used_pages() == 3u);
    CHECK(alloc.block_table(1u).size() == 3u);

    // Growth beyond capacity must leave the block table unchanged.
    const auto before = alloc.block_table(1u);
    CHECK(!alloc.ensure_capacity(1u, 128u));  // needs 8 pages total
    CHECK(alloc.block_table(1u) == before);
    CHECK(alloc.used_pages() == 3u);
    CHECK(!alloc.ensure_capacity(999u, 16u));

    // Hold a later page so freeing session 1 leaves a reusable hole below the tail.
    CHECK(alloc.allocate_session(99u, 16u));  // page 3
    CHECK(alloc.free_session(1u));
    CHECK(!alloc.free_session(1u));
    CHECK(alloc.used_pages() == 1u);
    CHECK(alloc.free_pages() == 5u);
    CHECK(alloc.allocate_session(2u, 32u));  // reuses two freed pages
    const auto stats = alloc.stats();
    CHECK(stats.reused_pages >= 2u);
    CHECK(stats.total_frees == 3u);
    CHECK(alloc.session_pages(2u) == 2u);
    CHECK(alloc.evict_session(2u));
    CHECK(alloc.evict_session(99u));
    CHECK(alloc.used_pages() == 0u);
    CHECK(alloc.free_pages() == 6u);
    CHECK(alloc.stats().session_count == 0u);
}

void test_fragmentation_and_watermarks() {
    gpumesh::PagedKvAllocator alloc(make_config(10u));
    CHECK(alloc.below_low_watermark());
    CHECK(!alloc.above_high_watermark());

    CHECK(alloc.allocate_session(10u, 32u));  // 2 pages
    CHECK(alloc.allocate_session(20u, 32u));  // 2 pages
    CHECK(alloc.allocate_session(30u, 48u));  // 3 pages -> 7/10 = 0.70
    CHECK(!alloc.above_high_watermark());
    CHECK(alloc.allocate_session(40u, 16u));  // 8/10 = 0.80 >= high watermark
    CHECK(alloc.above_high_watermark());
    CHECK(!alloc.below_low_watermark());
    CHECK(alloc.stats().high_watermark_crossings >= 1u);

    // Free a middle session to leave a reusable hole, then keep allocating.
    CHECK(alloc.free_session(20u));
    CHECK(alloc.used_pages() == 6u);
    CHECK(alloc.stats().session_count == 3u);
    CHECK(!alloc.above_high_watermark());
    const auto reclaimed = alloc.stats();
    CHECK(reclaimed.reused_pages == 0u);

    // Reusing the reclaimed hole proves eviction frees pages for new sessions.
    CHECK(alloc.allocate_session(50u, 32u));  // 2 pages, one from reclaimed hole
    CHECK(alloc.used_pages() == 8u);
    CHECK(alloc.stats().reused_pages >= 1u);
    CHECK(alloc.above_high_watermark());
    CHECK(alloc.free_session(10u));
    CHECK(alloc.free_session(30u));
    CHECK(alloc.free_session(40u));
    CHECK(alloc.free_session(50u));
    CHECK(alloc.used_pages() == 0u);
    CHECK(alloc.free_pages() == 10u);
    CHECK(alloc.below_low_watermark());
    CHECK(alloc.stats().low_watermark_crossings >= 1u);
}

void test_scheduler_budget_integration() {
    gpumesh::BatchSchedulerConfig cfg{};
    cfg.n_batch = 32u;
    cfg.prefill_chunk_size = 4u;
    cfg.max_batch_sequences = 4u;
    cfg.pipeline_generation_id = 1u;
    cfg.kv_tokens_per_page = 16u;
    cfg.kv_page_bytes = 2048u;
    cfg.kv_total_pages = 4u;

    gpumesh::BatchScheduler scheduler(cfg);
    CHECK(scheduler.kv_total_pages() == 4u);
    CHECK(scheduler.kv_used_pages() == 0u);
    CHECK(scheduler.kv_stats().has_value());

    gpumesh::SessionConfig session{};
    session.context_length = 32u;  // 2 pages per session
    session.stop.max_tokens = 1u;
    const std::vector<int32_t> prompt = {1, 2, 3};

    CHECK(scheduler.submit_turn(1u, prompt, session));
    CHECK(scheduler.submit_turn(2u, prompt, session));
    CHECK(scheduler.kv_used_pages() == 4u);
    CHECK(scheduler.kv_used_bytes() == 4u * 2048u);
    CHECK(!scheduler.submit_turn(3u, prompt, session));  // budget full
    CHECK(scheduler.active_session_count() == 2u);

    // Evicting a session releases pages so a new one can be admitted.
    scheduler.evict_session(1u);
    CHECK(scheduler.kv_used_pages() == 2u);
    CHECK(scheduler.submit_turn(3u, prompt, session));
    CHECK(scheduler.kv_used_pages() == 4u);
    CHECK(scheduler.kv_stats()->reused_pages >= 2u);

    // Preemption also reclaims the victim's pages.
    gpumesh::PreemptedSessionInfo preempted{};
    CHECK(scheduler.preempt_for_kv_pressure(preempted));
    CHECK(preempted.session_id != 0u);
    CHECK(scheduler.kv_used_pages() == 2u);
    CHECK(scheduler.submit_turn(4u, prompt, session));
    CHECK(scheduler.kv_used_pages() == 4u);

    scheduler.evict_session(2u);
    scheduler.evict_session(3u);
    scheduler.evict_session(4u);
    CHECK(scheduler.kv_used_pages() == 0u);
    CHECK(scheduler.kv_stats()->session_count == 0u);
}

void test_edge_configs_and_watermarks() {
    // Zero total pages allocates nothing and stays in the low state.
    gpumesh::PagedKvConfig zero{};
    zero.total_pages = 0u;
    gpumesh::PagedKvAllocator empty(zero);
    CHECK(empty.total_pages() == 0u);
    CHECK(empty.used_pages() == 0u);
    CHECK(empty.free_pages() == 0u);
    CHECK(empty.below_low_watermark());
    CHECK(!empty.above_high_watermark());
    CHECK(!empty.allocate_session(1u, 16u));
    CHECK(empty.stats().session_count == 0u);

    // Physical page IDs are uint32_t: huge configs clamp to the id space.
    gpumesh::PagedKvConfig huge{};
    huge.total_pages = std::numeric_limits<uint64_t>::max();
    gpumesh::PagedKvAllocator clamped(huge);
    CHECK(clamped.total_pages() == std::numeric_limits<uint32_t>::max());
    CHECK(clamped.allocate_session(7u, 1u));
    CHECK(clamped.used_pages() == 1u);
    CHECK(clamped.free_pages() == clamped.total_pages() - 1u);

    // Zero token/byte configs fall back to 1; inverted/NAN watermarks sanitize.
    gpumesh::PagedKvConfig weird{};
    weird.total_pages = 4u;
    weird.tokens_per_page = 0u;
    weird.page_bytes = 0u;
    weird.low_watermark_ratio = 1.5;
    weird.high_watermark_ratio = -2.0;
    gpumesh::PagedKvAllocator sanitized(weird);
    CHECK(sanitized.page_bytes() == 1u);
    CHECK(sanitized.pages_for_tokens(3u) == 3u);
    CHECK(sanitized.allocate_session(1u, 1u));  // 1/4 = 0.25
    CHECK(!sanitized.above_high_watermark());
    CHECK(!sanitized.below_low_watermark());
    CHECK(sanitized.allocate_session(2u, 3u));  // 4/4 = 1.0
    CHECK(sanitized.above_high_watermark());
    sanitized.set_watermarks(std::numeric_limits<double>::quiet_NaN(),
                            std::numeric_limits<double>::quiet_NaN());
    CHECK(sanitized.above_high_watermark());
    CHECK(!sanitized.below_low_watermark());

    // High watermark 0 must not report pressure at zero usage.
    gpumesh::PagedKvConfig zero_high{};
    zero_high.total_pages = 2u;
    zero_high.low_watermark_ratio = 0.0;
    zero_high.high_watermark_ratio = 0.0;
    gpumesh::PagedKvAllocator no_pressure(zero_high);
    CHECK(!no_pressure.above_high_watermark());
    CHECK(no_pressure.below_low_watermark());
    CHECK(no_pressure.allocate_session(1u, 16u));
    CHECK(no_pressure.above_high_watermark());
    CHECK(no_pressure.stats().high_watermark_crossings >= 1u);
    CHECK(!no_pressure.allocate_session(1u, 16u));  // duplicate session
}

void test_churn_no_leaks_or_shared_pages() {
    gpumesh::PagedKvAllocator alloc(make_config(32u));
    std::vector<uint64_t> ids{};
    uint64_t next_id = 1u;

    for (int round = 0; round < 200; ++round) {
        if ((round % 3 != 0) && ids.size() < 6u) {
            const uint64_t id = next_id++;
            const uint32_t tokens = 16u * (1u + static_cast<uint32_t>(round % 4));
            if (alloc.allocate_session(id, tokens)) {
                ids.push_back(id);
            }
        } else if (!ids.empty()) {
            const uint64_t victim = ids[static_cast<std::size_t>(round) % ids.size()];
            CHECK(alloc.free_session(victim));
            ids.erase(std::find(ids.begin(), ids.end(), victim));
        }

        CHECK(alloc.used_pages() + alloc.free_pages() == alloc.total_pages());
        CHECK(alloc.used_pages() <= alloc.total_pages());
        std::unordered_set<uint32_t> seen{};
        uint64_t held = 0u;
        for (uint64_t id : ids) {
            const auto table = alloc.block_table(id);
            held += table.size();
            for (uint32_t page : table) {
                CHECK(seen.insert(page).second);
            }
        }
        CHECK(held == alloc.used_pages());
        const auto st = alloc.stats();
        CHECK(st.session_count == ids.size());
        CHECK(st.fragmentation_pct >= 0.0 && st.fragmentation_pct <= 100.0);
    }

    for (uint64_t id : ids) {
        CHECK(alloc.free_session(id));
    }
    CHECK(alloc.used_pages() == 0u);
    CHECK(alloc.free_pages() == alloc.total_pages());
    CHECK(alloc.stats().session_count == 0u);
    CHECK(alloc.stats().fragmentation_pct == 0.0);
}

void test_scheduler_edge_cases() {
    gpumesh::BatchSchedulerConfig cfg{};
    cfg.n_batch = 32u;
    cfg.prefill_chunk_size = 4u;
    cfg.max_batch_sequences = 4u;
    cfg.pipeline_generation_id = 1u;
    cfg.kv_tokens_per_page = 16u;
    cfg.kv_page_bytes = 2048u;
    cfg.kv_total_pages = 4u;

    gpumesh::BatchScheduler scheduler(cfg);
    gpumesh::SessionConfig session32{};
    session32.context_length = 32u;  // 2 pages
    session32.stop.max_tokens = 1u;
    gpumesh::SessionConfig session48{};
    session48.context_length = 48u;  // 3 pages
    session48.stop.max_tokens = 1u;
    const std::vector<int32_t> prompt = {1, 2, 3};

    // Prompt longer than context_length is rejected without KV preemption.
    bool kv_exhausted = false;
    const std::vector<int32_t> too_long(33u, 7);
    CHECK(!scheduler.submit_turn(1u, too_long, session32, {}, false, &kv_exhausted));
    CHECK(!kv_exhausted);
    CHECK(scheduler.kv_used_pages() == 0u);
    CHECK(scheduler.active_session_count() == 0u);

    CHECK(scheduler.submit_turn(1u, prompt, session32, {}, false, &kv_exhausted));
    CHECK(!kv_exhausted);
    CHECK(scheduler.submit_turn(2u, prompt, session32, {}, false, &kv_exhausted));
    CHECK(!kv_exhausted);
    CHECK(scheduler.kv_used_pages() == 4u);

    // Resubmitting an active session fails without setting kv_exhausted.
    kv_exhausted = false;
    CHECK(!scheduler.submit_turn(2u, prompt, session32, {}, false, &kv_exhausted));
    CHECK(!kv_exhausted);

    // Failed resubmit must leave the idle session unchanged (no pending work,
    // old context config, same KV pages).
    CHECK(scheduler.mark_session_idle(1u, true));
    CHECK(scheduler.mark_session_idle(2u, true));
    kv_exhausted = false;
    CHECK(!scheduler.submit_turn(1u, prompt, session48, {}, false, &kv_exhausted));
    CHECK(kv_exhausted);
    CHECK(scheduler.session_config(1u).has_value());
    CHECK(scheduler.session_config(1u)->context_length == 32u);
    CHECK(!scheduler.has_pending_work());
    CHECK(scheduler.active_session_count() == 2u);
    CHECK(scheduler.kv_used_pages() == 4u);

    // Cancel releases paged KV and removes the session.
    CHECK(scheduler.cancel_session(1u));
    CHECK(!scheduler.cancel_session(1u));
    CHECK(scheduler.kv_used_pages() == 2u);
    CHECK(scheduler.active_session_count() == 1u);
    CHECK(!scheduler.on_decode_token(1u, 3u, 9, gpumesh::ExecutionStatus::OK, 1u));

    // A new session reuses the canceled pages.
    kv_exhausted = false;
    CHECK(scheduler.submit_turn(3u, prompt, session32, {}, false, &kv_exhausted));
    CHECK(!kv_exhausted);
    CHECK(scheduler.kv_used_pages() == 4u);
    CHECK(scheduler.kv_stats()->reused_pages >= 2u);

    // Abandoned ring batches can be cleared after peer loss.
    gpumesh::ScheduledBatch batch{};
    CHECK(scheduler.next_batch(batch));
    CHECK(scheduler.inflight_batches() == 1u);
    scheduler.reset_inflight_batches();
    CHECK(scheduler.inflight_batches() == 0u);

    // Generation bump clears old sessions, releases KV, and fences credit.
    scheduler.set_pipeline_generation(2u);
    CHECK(scheduler.kv_used_pages() == 0u);
    CHECK(scheduler.active_session_count() == 0u);
    CHECK(scheduler.kv_stats()->session_count == 0u);
    CHECK(!scheduler.on_credit(batch.batch_id, 1u));
    CHECK(scheduler.stale_generation_drops() == 1u);
    CHECK(scheduler.submit_turn(4u, prompt, session32, {}, false, &kv_exhausted));
    CHECK(scheduler.kv_used_pages() == 2u);
}

} // namespace

int main() {
    test_allocation_and_isolation();
    test_growth_and_reclamation();
    test_fragmentation_and_watermarks();
    test_scheduler_budget_integration();
    test_edge_configs_and_watermarks();
    test_churn_no_leaks_or_shared_pages();
    test_scheduler_edge_cases();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "PASSED: all GPUmesh paged KV allocator checks passed.\n";
    return 0;
}
