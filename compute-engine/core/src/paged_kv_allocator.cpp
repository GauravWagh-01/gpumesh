#include "gpumesh/paged_kv_allocator.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace gpumesh {

namespace {

double clamp_ratio(double value, double fallback) noexcept {
    if (!std::isfinite(value)) {
        return fallback;
    }
    if (value < 0.0) {
        return 0.0;
    }
    if (value > 1.0) {
        return 1.0;
    }
    return value;
}

} // namespace

PagedKvAllocator::PagedKvAllocator(PagedKvConfig config) : config_(config) {
    if (config_.tokens_per_page == 0u) {
        config_.tokens_per_page = 1u;
    }
    if (config_.page_bytes == 0u) {
        config_.page_bytes = 1u;
    }
    // Physical page IDs are uint32_t, so page 0..UINT32_MAX-1 is the hard cap.
    const uint64_t max_page_ids = static_cast<uint64_t>(std::numeric_limits<uint32_t>::max());
    if (config_.total_pages > max_page_ids) {
        config_.total_pages = max_page_ids;
    }
    config_.low_watermark_ratio = clamp_ratio(config_.low_watermark_ratio, 0.70);
    config_.high_watermark_ratio = clamp_ratio(config_.high_watermark_ratio, 0.90);
    if (config_.low_watermark_ratio > config_.high_watermark_ratio) {
        std::swap(config_.low_watermark_ratio, config_.high_watermark_ratio);
    }
    free_pages_.reserve(static_cast<std::size_t>(std::min<uint64_t>(config_.total_pages, 1024u)));
    was_below_low_ = true;
    was_above_high_ = false;
}

uint32_t PagedKvAllocator::pages_needed_for_tokens_locked(uint32_t tokens) const noexcept {
    if (tokens == 0u) {
        return 0u;
    }
    return static_cast<uint32_t>(
        (static_cast<uint64_t>(tokens) + config_.tokens_per_page - 1u) / config_.tokens_per_page);
}

uint32_t PagedKvAllocator::pages_for_tokens(uint32_t tokens) const noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    return pages_needed_for_tokens_locked(tokens);
}

double PagedKvAllocator::page_usage_ratio_locked() const noexcept {
    if (config_.total_pages == 0u) {
        return 0.0;
    }
    return static_cast<double>(used_pages_) / static_cast<double>(config_.total_pages);
}

double PagedKvAllocator::fragmentation_pct_locked() const noexcept {
    if (config_.total_pages == 0u || used_pages_ == 0u || used_pages_ >= config_.total_pages) {
        return 0.0;
    }
    // Count free pages that sit below the highest in-use logical page boundary.
    // These are reclaimed holes that remain reusable but split the free space.
    const uint64_t highest_used = next_fresh_page_;
    if (highest_used == 0u) {
        return 0.0;
    }
    uint64_t holes = 0u;
    for (uint32_t page : free_pages_) {
        if (static_cast<uint64_t>(page) < highest_used) {
            ++holes;
        }
    }
    const uint64_t free_pages = free_pages_.size() +
                                (config_.total_pages > next_fresh_page_
                                     ? config_.total_pages - next_fresh_page_
                                     : 0u);
    if (free_pages == 0u) {
        return 0.0;
    }
    return (static_cast<double>(holes) * 100.0) / static_cast<double>(free_pages);
}

void PagedKvAllocator::update_watermark_locked(bool was_high, bool was_low) {
    const double ratio = page_usage_ratio_locked();
    // Zero usage is never "above high watermark", even when high watermark is 0.
    const bool is_high = config_.total_pages > 0u && used_pages_ > 0u &&
                         ratio >= config_.high_watermark_ratio;
    const bool is_low = config_.total_pages == 0u || ratio <= config_.low_watermark_ratio;
    if (!was_high && is_high) {
        ++high_watermark_crossings_;
    }
    if (!was_low && is_low) {
        ++low_watermark_crossings_;
    }
    was_above_high_ = is_high;
    was_below_low_ = is_low;
}

bool PagedKvAllocator::allocate_session(uint64_t session_id, uint32_t tokens_needed) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (sessions_.find(session_id) != sessions_.end()) {
        return false;
    }
    const uint32_t needed = pages_needed_for_tokens_locked(tokens_needed);
    if (needed == 0u) {
        return false;
    }

    const uint64_t fresh_remaining =
        (config_.total_pages > next_fresh_page_) ? config_.total_pages - next_fresh_page_ : 0u;
    if (static_cast<uint64_t>(needed) > fresh_remaining + free_pages_.size()) {
        return false;
    }

    SessionTable table{};
    table.physical_pages.reserve(needed);
    const bool was_high = was_above_high_;
    const bool was_low = was_below_low_;
    for (uint32_t i = 0u; i < needed; ++i) {
        uint32_t page = 0u;
        if (!free_pages_.empty()) {
            // Reuse reclaimed pages first to keep the working set dense.
            page = free_pages_.front();
            free_pages_.erase(free_pages_.begin());
            ++reused_pages_;
        } else {
            page = static_cast<uint32_t>(next_fresh_page_++);
        }
        table.physical_pages.push_back(page);
        ++used_pages_;
        ++total_allocations_;
    }
    table.capacity_tokens = static_cast<uint64_t>(needed) * config_.tokens_per_page;

    const uint64_t sid = session_id;
    sessions_.emplace(sid, std::move(table));
    update_watermark_locked(was_high, was_low);
    return true;
}

bool PagedKvAllocator::ensure_capacity(uint64_t session_id, uint32_t total_tokens) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }
    SessionTable& table = it->second;
    const uint32_t needed = pages_needed_for_tokens_locked(total_tokens);
    if (needed <= table.physical_pages.size()) {
        return true;
    }

    const uint32_t extra = needed - static_cast<uint32_t>(table.physical_pages.size());
    const uint64_t fresh_remaining =
        (config_.total_pages > next_fresh_page_) ? config_.total_pages - next_fresh_page_ : 0u;
    if (static_cast<uint64_t>(extra) > fresh_remaining + free_pages_.size()) {
        return false;
    }

    const bool was_high = was_above_high_;
    const bool was_low = was_below_low_;
    std::vector<uint32_t> added{};
    added.reserve(extra);
    for (uint32_t i = 0u; i < extra; ++i) {
        uint32_t page = 0u;
        if (!free_pages_.empty()) {
            page = free_pages_.front();
            free_pages_.erase(free_pages_.begin());
            ++reused_pages_;
        } else {
            page = static_cast<uint32_t>(next_fresh_page_++);
        }
        added.push_back(page);
    }
    table.physical_pages.insert(table.physical_pages.end(), added.begin(), added.end());
    table.capacity_tokens = static_cast<uint64_t>(needed) * config_.tokens_per_page;
    used_pages_ += extra;
    total_allocations_ += extra;
    update_watermark_locked(was_high, was_low);
    return true;
}

bool PagedKvAllocator::free_session(uint64_t session_id) {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return false;
    }
    const bool was_high = was_above_high_;
    const bool was_low = was_below_low_;
    for (uint32_t page : it->second.physical_pages) {
        free_pages_.push_back(page);
        --used_pages_;
        ++total_frees_;
    }
    std::sort(free_pages_.begin(), free_pages_.end());
    // Compact the freed tail back into the fresh pool so total free capacity
    // stays exactly total_pages - used_pages and holes remain reusable.
    while (!free_pages_.empty() && next_fresh_page_ > 0u &&
           free_pages_.back() == static_cast<uint32_t>(next_fresh_page_ - 1u)) {
        free_pages_.pop_back();
        --next_fresh_page_;
    }
    sessions_.erase(it);
    update_watermark_locked(was_high, was_low);
    return true;
}

bool PagedKvAllocator::evict_session(uint64_t session_id) {
    return free_session(session_id);
}

void PagedKvAllocator::set_watermarks(double low_watermark_ratio, double high_watermark_ratio) {
    std::lock_guard<std::mutex> lock(mutex_);
    config_.low_watermark_ratio = clamp_ratio(low_watermark_ratio, 0.70);
    config_.high_watermark_ratio = clamp_ratio(high_watermark_ratio, 0.90);
    if (config_.low_watermark_ratio > config_.high_watermark_ratio) {
        std::swap(config_.low_watermark_ratio, config_.high_watermark_ratio);
    }
    const double ratio = page_usage_ratio_locked();
    was_above_high_ = config_.total_pages > 0u && used_pages_ > 0u &&
                      ratio >= config_.high_watermark_ratio;
    was_below_low_ = config_.total_pages == 0u || ratio <= config_.low_watermark_ratio;
}

bool PagedKvAllocator::has_session(uint64_t session_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return sessions_.find(session_id) != sessions_.end();
}

uint64_t PagedKvAllocator::session_pages(uint64_t session_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    return it == sessions_.end() ? 0u : static_cast<uint64_t>(it->second.physical_pages.size());
}

uint64_t PagedKvAllocator::session_bytes(uint64_t session_id) const {
    return session_pages(session_id) * config_.page_bytes;
}

std::vector<uint32_t> PagedKvAllocator::block_table(uint64_t session_id) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = sessions_.find(session_id);
    if (it == sessions_.end()) {
        return {};
    }
    return it->second.physical_pages;
}

uint64_t PagedKvAllocator::total_pages() const noexcept {
    return config_.total_pages;
}

uint64_t PagedKvAllocator::used_pages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return used_pages_;
}

uint64_t PagedKvAllocator::free_pages() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const uint64_t fresh_remaining =
        (config_.total_pages > next_fresh_page_) ? config_.total_pages - next_fresh_page_ : 0u;
    return fresh_remaining + static_cast<uint64_t>(free_pages_.size());
}

uint64_t PagedKvAllocator::page_bytes() const noexcept {
    return config_.page_bytes;
}

bool PagedKvAllocator::above_high_watermark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.total_pages > 0u && used_pages_ > 0u &&
           page_usage_ratio_locked() >= config_.high_watermark_ratio;
}

bool PagedKvAllocator::below_low_watermark() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return config_.total_pages == 0u ||
           page_usage_ratio_locked() <= config_.low_watermark_ratio;
}

PagedKvStats PagedKvAllocator::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    PagedKvStats out{};
    const uint64_t fresh_remaining =
        (config_.total_pages > next_fresh_page_) ? config_.total_pages - next_fresh_page_ : 0u;
    out.total_pages = config_.total_pages;
    out.used_pages = used_pages_;
    out.free_pages = fresh_remaining + static_cast<uint64_t>(free_pages_.size());
    out.session_count = sessions_.size();
    out.total_allocations = total_allocations_;
    out.total_frees = total_frees_;
    out.reused_pages = reused_pages_;
    out.high_watermark_crossings = high_watermark_crossings_;
    out.low_watermark_crossings = low_watermark_crossings_;
    out.fragmentation_pct = fragmentation_pct_locked();
    return out;
}

} // namespace gpumesh
