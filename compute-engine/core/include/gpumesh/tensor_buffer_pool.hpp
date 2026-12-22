#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace gpumesh {

struct PoolStats {
    std::size_t hits = 0;
    std::size_t misses = 0;
    std::size_t allocations = 0;
    std::size_t returns = 0;
    std::size_t evictions = 0;
};

class TensorBufferPool {
public:
    static constexpr std::size_t kDefaultMaxCachedBuffers = 32u;
    static constexpr std::size_t kDefaultMaxSingleBufferBytes = 64u * 1024u * 1024u;

private:
    struct State {
        explicit State(std::size_t max_cached, std::size_t max_single_bytes)
            : max_cached_buffers(max_cached),
              max_single_buffer_bytes(max_single_bytes) {
            if (max_cached_buffers > 0u) {
                free_list.reserve(max_cached_buffers);
            }
        }

        void return_buffer(std::vector<uint8_t>&& buf) noexcept {
            std::lock_guard<std::mutex> lock(mutex);
            ++stats.returns;
            const std::size_t cap = buf.capacity();
            if (cap == 0u) {
                return;
            }
            if (max_cached_buffers == 0u ||
                cap > max_single_buffer_bytes ||
                free_list.size() >= max_cached_buffers) {
                ++stats.evictions;
                return;
            }
            buf.clear();
            free_list.push_back(std::move(buf));
        }

        const std::size_t max_cached_buffers;
        const std::size_t max_single_buffer_bytes;
        mutable std::mutex mutex{};
        std::vector<std::vector<uint8_t>> free_list{};
        PoolStats stats{};
    };

public:
    class PooledBuffer {
    public:
        PooledBuffer() noexcept = default;
        ~PooledBuffer() noexcept { release(); }

        PooledBuffer(const PooledBuffer&) = delete;
        PooledBuffer& operator=(const PooledBuffer&) = delete;

        PooledBuffer(PooledBuffer&& other) noexcept
            : state_(std::move(other.state_)),
              buffer_(std::move(other.buffer_)) {
            other.state_.reset();
        }

        PooledBuffer& operator=(PooledBuffer&& other) noexcept {
            if (this != &other) {
                release();
                state_ = std::move(other.state_);
                buffer_ = std::move(other.buffer_);
                other.state_.reset();
            }
            return *this;
        }

        [[nodiscard]] uint8_t* data() noexcept { return buffer_.data(); }
        [[nodiscard]] const uint8_t* data() const noexcept { return buffer_.data(); }
        [[nodiscard]] std::size_t size() const noexcept { return buffer_.size(); }
        [[nodiscard]] std::size_t capacity() const noexcept { return buffer_.capacity(); }
        [[nodiscard]] bool empty() const noexcept { return buffer_.empty(); }

        void resize(std::size_t n) { buffer_.resize(n); }
        void reserve(std::size_t n) { buffer_.reserve(n); }
        void clear() noexcept { buffer_.clear(); }

        [[nodiscard]] std::vector<uint8_t>& vec() noexcept { return buffer_; }
        [[nodiscard]] const std::vector<uint8_t>& vec() const noexcept { return buffer_; }

        [[nodiscard]] explicit operator bool() const noexcept {
            return !state_.expired() || buffer_.capacity() > 0u;
        }

    private:
        friend class TensorBufferPool;

        PooledBuffer(std::weak_ptr<State> state, std::vector<uint8_t>&& buffer) noexcept
            : state_(std::move(state)),
              buffer_(std::move(buffer)) {}

        void release() noexcept {
            if (auto s = state_.lock()) {
                s->return_buffer(std::move(buffer_));
            }
            state_.reset();
            buffer_.clear();
        }

        std::weak_ptr<State> state_{};
        std::vector<uint8_t> buffer_{};
    };

    explicit TensorBufferPool(std::size_t max_cached_buffers = kDefaultMaxCachedBuffers,
                              std::size_t max_single_buffer_bytes = kDefaultMaxSingleBufferBytes)
        : state_(std::make_shared<State>(max_cached_buffers, max_single_buffer_bytes)) {}

    [[nodiscard]] PooledBuffer acquire(std::size_t min_bytes = 0u) {
        std::vector<uint8_t> chosen;
        bool hit = false;
        {
            std::lock_guard<std::mutex> lock(state_->mutex);
            std::size_t best_idx = state_->free_list.size();
            std::size_t best_cap = std::numeric_limits<std::size_t>::max();
            for (std::size_t i = 0; i < state_->free_list.size(); ++i) {
                const std::size_t cap = state_->free_list[i].capacity();
                if (cap >= min_bytes && cap < best_cap) {
                    best_cap = cap;
                    best_idx = i;
                }
            }
            if (best_idx < state_->free_list.size()) {
                chosen = std::move(state_->free_list[best_idx]);
                const std::size_t last_idx = state_->free_list.size() - 1u;
                if (best_idx != last_idx) {
                    state_->free_list[best_idx] = std::move(state_->free_list[last_idx]);
                }
                state_->free_list.pop_back();
                ++state_->stats.hits;
                hit = true;
            } else {
                ++state_->stats.misses;
                ++state_->stats.allocations;
            }
        }

        if (hit) {
            if (min_bytes > 0u) {
                chosen.resize(min_bytes);
            } else {
                chosen.clear();
            }
        } else if (min_bytes > 0u) {
            chosen.resize(min_bytes);
        }

        return PooledBuffer(state_, std::move(chosen));
    }

    [[nodiscard]] PoolStats stats() const noexcept {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->stats;
    }

    [[nodiscard]] std::size_t cached_count() const noexcept {
        std::lock_guard<std::mutex> lock(state_->mutex);
        return state_->free_list.size();
    }

    [[nodiscard]] std::size_t max_cached_buffers() const noexcept {
        return state_->max_cached_buffers;
    }

    [[nodiscard]] std::size_t max_single_buffer_bytes() const noexcept {
        return state_->max_single_buffer_bytes;
    }

    void clear() noexcept {
        std::lock_guard<std::mutex> lock(state_->mutex);
        state_->free_list.clear();
    }

private:
    std::shared_ptr<State> state_;
};

} // namespace gpumesh
