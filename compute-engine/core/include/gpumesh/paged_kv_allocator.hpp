#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

namespace gpumesh {

struct PagedKvConfig {
    // Number of token slots stored in one fixed-size KV page.
    uint32_t tokens_per_page = 16u;
    // Bytes reserved per fixed-size page.
    uint64_t page_bytes = 1024u * 1024u;
    // Total fixed-size pages available on this worker/node.
    uint64_t total_pages = 0u;
    // Watermarks are fractions in [0, 1] of total_pages.
    double high_watermark_ratio = 0.90;
    double low_watermark_ratio = 0.70;
};

struct PagedKvStats {
    uint64_t total_pages = 0u;
    uint64_t used_pages = 0u;
    uint64_t free_pages = 0u;
    std::size_t session_count = 0u;
    uint64_t total_allocations = 0u;
    uint64_t total_frees = 0u;
    uint64_t reused_pages = 0u;
    uint64_t high_watermark_crossings = 0u;
    uint64_t low_watermark_crossings = 0u;
    double fragmentation_pct = 0.0;
};

// Fixed-size paged KV block allocator (v2-M4 Part 2, ARCHITECTURE_v2.1 §9).
//
// Each session owns a logical block table that maps token pages to physical
// page IDs. Freed pages return to a reusable pool immediately, so eviction and
// preemption reclaim capacity without fragmentation growth. The allocator is
// thread-safe. Page 0 is always a valid physical page; unused entries are never
// exposed through block_table().
class PagedKvAllocator {
public:
    explicit PagedKvAllocator(PagedKvConfig config);

    // Allocates full-context pages for a new session. Fails when the session
    // already exists or when not enough free pages are available.
    bool allocate_session(uint64_t session_id, uint32_t tokens_needed);

    // Grows an existing session's block table to hold at least total_tokens.
    // Returns false and leaves the table unchanged when capacity is insufficient.
    bool ensure_capacity(uint64_t session_id, uint32_t total_tokens);

    // Releases all pages owned by a session. Returns false for unknown sessions.
    bool free_session(uint64_t session_id);
    bool evict_session(uint64_t session_id);

    void set_watermarks(double low_watermark_ratio, double high_watermark_ratio);

    [[nodiscard]] uint32_t pages_for_tokens(uint32_t tokens) const noexcept;
    [[nodiscard]] bool has_session(uint64_t session_id) const;
    [[nodiscard]] uint64_t session_pages(uint64_t session_id) const;
    [[nodiscard]] uint64_t session_bytes(uint64_t session_id) const;
    [[nodiscard]] std::vector<uint32_t> block_table(uint64_t session_id) const;
    [[nodiscard]] uint64_t total_pages() const noexcept;
    [[nodiscard]] uint64_t used_pages() const;
    [[nodiscard]] uint64_t free_pages() const;
    [[nodiscard]] uint64_t page_bytes() const noexcept;
    [[nodiscard]] bool above_high_watermark() const;
    [[nodiscard]] bool below_low_watermark() const;
    [[nodiscard]] PagedKvStats stats() const;

private:
    struct SessionTable {
        std::vector<uint32_t> physical_pages{};
        uint64_t capacity_tokens = 0u;
    };

    uint32_t pages_needed_for_tokens_locked(uint32_t tokens) const noexcept;
    void update_watermark_locked(bool was_high, bool was_low);
    double page_usage_ratio_locked() const noexcept;
    double fragmentation_pct_locked() const noexcept;

    PagedKvConfig config_{};
    mutable std::mutex mutex_{};
    std::vector<uint32_t> free_pages_{};
    std::unordered_map<uint64_t, SessionTable> sessions_{};
    uint64_t used_pages_ = 0u;
    uint64_t next_fresh_page_ = 0u;
    uint64_t total_allocations_ = 0u;
    uint64_t total_frees_ = 0u;
    uint64_t reused_pages_ = 0u;
    uint64_t high_watermark_crossings_ = 0u;
    uint64_t low_watermark_crossings_ = 0u;
    bool was_above_high_ = false;
    bool was_below_low_ = true;
};

} // namespace gpumesh
