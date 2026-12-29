#include "gpumesh/worker_node.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <limits>
#include <utility>

#include "gpumesh/wire_protocol.hpp"

namespace gpumesh {

namespace {

constexpr uint32_t kAcceptPollTimeoutMs = 100u;
constexpr int kNextHopMaxRetries = 40;
constexpr uint32_t kNextHopRetryDelayMs = 50u;
constexpr uint64_t kMaxSessionErrorBytes = 65536u;

[[nodiscard]] std::vector<uint8_t> encode_frame_bytes(const FrameHeader& header,
                                                      const std::vector<uint8_t>& payload) {
    std::array<uint8_t, kWireHeaderSize> raw_header{};
    encode_header(header, raw_header);
    std::vector<uint8_t> frame(kWireHeaderSize + payload.size());
    std::copy(raw_header.begin(), raw_header.end(), frame.begin());
    if (!payload.empty()) {
        std::copy(payload.begin(),
                  payload.end(),
                  frame.begin() + static_cast<std::ptrdiff_t>(kWireHeaderSize));
    }
    return frame;
}

[[nodiscard]] uint16_t status_to_stop_reason(ExecutionStatus status) noexcept {
    switch (status) {
        case ExecutionStatus::STOP_EOS:
            return 1u;
        case ExecutionStatus::STOP_MAX_TOKENS:
            return 2u;
        case ExecutionStatus::ERROR:
            return 3u;
        case ExecutionStatus::OK:
            return 0u;
    }
    return 0u;
}

[[nodiscard]] std::array<uint8_t, 16> encode_u64_to_uuid(uint64_t value) noexcept {
    std::array<uint8_t, 16> out{};
    detail::write_le_u64(out.data(), value);
    return out;
}

[[nodiscard]] uint64_t decode_uuid_to_u64(const std::array<uint8_t, 16>& uuid) noexcept {
    bool tail_zero = true;
    for (std::size_t i = 8; i < uuid.size(); ++i) {
        if (uuid[i] != 0u) {
            tail_zero = false;
            break;
        }
    }
    if (tail_zero) {
        return detail::read_le_u64(uuid.data());
    }
    uint64_t hash = 14695981039346656037ull;
    for (uint8_t b : uuid) {
        hash ^= static_cast<uint64_t>(b);
        hash *= 1099511628211ull;
    }
    return hash == 0ull ? 1ull : hash;
}

[[nodiscard]] std::string normalize_serial_hex_local(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    std::size_t start = 0;
    if (raw.size() >= 2 && raw[0] == '0' && (raw[1] == 'x' || raw[1] == 'X')) {
        start = 2;
    }
    for (std::size_t i = start; i < raw.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(raw[i]);
        if (ch == ':' || ch == ' ' || ch == '-') {
            continue;
        }
        out.push_back(static_cast<char>(std::tolower(ch)));
    }
    const std::size_t first_nonzero = out.find_first_not_of('0');
    if (first_nonzero == std::string::npos) {
        return out.empty() ? std::string{} : std::string("0");
    }
    return out.substr(first_nonzero);
}

[[nodiscard]] bool is_loopback_host(const std::string& host) noexcept {
    if (host == "127.0.0.1" || host == "::1" || host == "[::1]") {
        return true;
    }
    if (host.size() == 9u) {
        constexpr char kLocalhost[] = "localhost";
        for (std::size_t i = 0u; i < 9u; ++i) {
            if (static_cast<char>(std::tolower(static_cast<unsigned char>(host[i]))) != kLocalhost[i]) {
                return false;
            }
        }
        return true;
    }
    return false;
}

[[nodiscard]] net::MtlsConfig resolve_server_tls_config(const MtlsDataPlaneConfig& mtls) {
    net::MtlsConfig cfg = mtls.server_tls;
    if (cfg.expected_peer_spiffe_id.empty() && !mtls.expected_prev_spiffe_id.empty()) {
        cfg.expected_peer_spiffe_id = mtls.expected_prev_spiffe_id;
    }
    return cfg;
}

[[nodiscard]] net::MtlsConfig resolve_client_tls_config(const MtlsDataPlaneConfig& mtls) {
    net::MtlsConfig cfg = mtls.client_tls;
    if (cfg.expected_peer_spiffe_id.empty() && !mtls.expected_next_spiffe_id.empty()) {
        cfg.expected_peer_spiffe_id = mtls.expected_next_spiffe_id;
    }
    return cfg;
}

} // namespace

WorkerNode::WorkerNode(WorkerNodeConfig config, std::shared_ptr<IComputeBackend> backend)
    : config_(std::move(config)),
      backend_(std::move(backend)),
      pipeline_generation_id_(config_.mtls.pipeline_generation_id) {}

WorkerNode::~WorkerNode() {
    stop();
}

bool WorkerNode::start() {
    if (running_.load(std::memory_order_acquire)) {
        return false;
    }
    if (!backend_) {
        return false;
    }

    const bool has_next = has_next_endpoint();
    if (config_.security_mode == DataPlaneSecurityMode::LOCAL_LOOPBACK) {
        if (!config_.bind_host.empty() && !is_loopback_host(config_.bind_host)) {
            return false;
        }
        if (config_.role != StageRole::SINGLE && !is_loopback_host(config_.bind_host)) {
            return false;
        }
        if (has_next && !is_loopback_host(config_.next_host)) {
            return false;
        }
    }

    std::shared_ptr<net::MtlsContext> srv_ctx;
    std::shared_ptr<net::MtlsContext> cli_ctx;

    if (config_.security_mode == DataPlaneSecurityMode::MTLS) {
        if (config_.mtls.pipeline_generation_id < 1u) {
            return false;
        }

        std::string tls_err;
        if (config_.role != StageRole::SINGLE) {
            auto ctx = std::make_shared<net::MtlsContext>();
            if (!net::MtlsContext::create(
                    net::MtlsRole::SERVER, resolve_server_tls_config(config_.mtls), *ctx, tls_err)) {
                return false;
            }
            srv_ctx = std::move(ctx);
        }

        if (has_next) {
            auto ctx = std::make_shared<net::MtlsContext>();
            if (!net::MtlsContext::create(
                    net::MtlsRole::CLIENT, resolve_client_tls_config(config_.mtls), *ctx, tls_err)) {
                return false;
            }
            cli_ctx = std::move(ctx);
        }
    }

    if (!backend_->initialize(config_.role)) {
        return false;
    }

    ShardAssignment shard = config_.shard;
    shard.role = config_.role;
    if (!backend_->load_model_shard(shard)) {
        return false;
    }

    if (config_.role != StageRole::SINGLE) {
        if (!server_.bind_and_listen(config_.bind_host, config_.listen_port)) {
            return false;
        }
        bound_port_.store(server_.local_port(), std::memory_order_release);
    } else {
        bound_port_.store(0u, std::memory_order_release);
    }

    if (config_.security_mode == DataPlaneSecurityMode::MTLS) {
        std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
        server_mtls_ctx_ = std::move(srv_ctx);
        client_mtls_ctx_ = std::move(cli_ctx);
        rebuild_revoked_serials_locked();
        pipeline_generation_id_.store(config_.mtls.pipeline_generation_id,
                                      std::memory_order_release);
    }

    stale_generation_drops_.store(0u, std::memory_order_release);
    protocol_errors_.store(0u, std::memory_order_release);

    if (config_.enable_continuous_batching &&
        (config_.role == StageRole::FIRST || config_.role == StageRole::SINGLE)) {
        BatchSchedulerConfig sched_cfg = config_.batch_scheduler;
        if (config_.security_mode == DataPlaneSecurityMode::MTLS ||
            sched_cfg.pipeline_generation_id == 0u) {
            sched_cfg.pipeline_generation_id =
                pipeline_generation_id_.load(std::memory_order_acquire);
        }
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        batch_scheduler_ = std::make_unique<BatchScheduler>(sched_cfg);
    } else {
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        batch_scheduler_.reset();
    }

    running_.store(true, std::memory_order_release);

    if (config_.role != StageRole::SINGLE) {
        accept_thread_ = std::thread(&WorkerNode::accept_loop, this);
    }
    if (config_.enable_continuous_batching &&
        (config_.role == StageRole::FIRST || config_.role == StageRole::SINGLE)) {
        scheduler_thread_ = std::thread(&WorkerNode::scheduler_loop, this);
    }

    return true;
}

uint16_t WorkerNode::bound_port() const noexcept {
    return bound_port_.load(std::memory_order_acquire);
}

void WorkerNode::set_next_endpoint(std::string host, uint16_t port) {
    if (config_.security_mode == DataPlaneSecurityMode::LOCAL_LOOPBACK &&
        !host.empty() &&
        port != 0u &&
        !is_loopback_host(host)) {
        return;
    }
    bool changed = false;
    {
        std::lock_guard<std::mutex> lock(next_hop_mutex_);
        if (config_.next_host != host || config_.next_port != port) {
            next_hop_socket_.close();
            if (next_hop_mtls_socket_) {
                next_hop_mtls_socket_->close();
                next_hop_mtls_socket_.reset();
            }
            next_hop_mtls_ctx_.reset();
            next_hop_link_seq_ = 1u;
            config_.next_host = std::move(host);
            config_.next_port = port;
            changed = true;
        }
    }

    if (changed &&
        config_.security_mode == DataPlaneSecurityMode::MTLS &&
        running_.load(std::memory_order_acquire) &&
        has_next_endpoint()) {
        std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
        auto ctx = std::make_shared<net::MtlsContext>();
        std::string tls_err;
        if (net::MtlsContext::create(
                net::MtlsRole::CLIENT, resolve_client_tls_config(config_.mtls), *ctx, tls_err)) {
            client_mtls_ctx_ = std::move(ctx);
        } else {
            client_mtls_ctx_.reset();
        }
    }
}

void WorkerNode::stop() {
    {
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        if (!running_.exchange(false, std::memory_order_acq_rel)) {
            return;
        }
    }
    scheduler_cv_.notify_all();

    server_.close();
    bound_port_.store(0u, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lock(next_hop_mutex_);
        next_hop_socket_.close();
        if (next_hop_mtls_socket_) {
            next_hop_mtls_socket_->close();
            next_hop_mtls_socket_.reset();
        }
        next_hop_mtls_ctx_.reset();
        next_hop_link_seq_ = 1u;
    }

    if (scheduler_thread_.joinable() &&
        scheduler_thread_.get_id() != std::this_thread::get_id()) {
        scheduler_thread_.join();
    }

    {
        std::lock_guard<std::mutex> lock(conn_mutex_);
        for (auto& sock : active_sockets_) {
            if (sock) {
                sock->close();
            }
        }
    }

    if (accept_thread_.joinable() &&
        accept_thread_.get_id() != std::this_thread::get_id()) {
        accept_thread_.join();
    }

    std::vector<std::thread> threads_to_join;
    {
        std::lock_guard<std::mutex> lock(conn_mutex_);
        threads_to_join.swap(conn_threads_);
        active_sockets_.clear();
    }

    const auto self_id = std::this_thread::get_id();
    for (auto& t : threads_to_join) {
        if (t.joinable() && t.get_id() != self_id) {
            t.join();
        }
    }

    {
        std::lock_guard<std::mutex> lock(conn_mutex_);
        active_mtls_sockets_.clear();
    }

    {
        std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
        server_mtls_ctx_.reset();
        client_mtls_ctx_.reset();
    }

    std::vector<std::shared_ptr<SessionState>> remaining_sessions;
    {
        std::lock_guard<std::mutex> lock(sessions_mutex_);
        remaining_sessions.reserve(sessions_.size());
        for (auto& entry : sessions_) {
            remaining_sessions.push_back(std::move(entry.second));
        }
        sessions_.clear();
    }
    for (auto& state : remaining_sessions) {
        if (state && state->kv_allocated && !state->finished) {
            backend_->evict_session(state->session_id_str);
            state->finished = true;
        }
    }
}

uint64_t WorkerNode::stale_generation_drops() const noexcept {
    return stale_generation_drops_.load(std::memory_order_acquire);
}

uint64_t WorkerNode::protocol_errors() const noexcept {
    return protocol_errors_.load(std::memory_order_acquire);
}

uint64_t WorkerNode::pipeline_generation_id() const noexcept {
    return pipeline_generation_id_.load(std::memory_order_acquire);
}

void WorkerNode::set_pipeline_generation(uint64_t generation_id) {
    pipeline_generation_id_.store(generation_id, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        if (batch_scheduler_) {
            batch_scheduler_->set_pipeline_generation(generation_id);
        }
    }
    // Old-generation worker sessions cannot finish; notify them once and erase
    // their state so KV and session maps do not stay occupied after the bump.
    std::vector<std::shared_ptr<SessionState>> stale;
    {
        std::lock_guard<std::mutex> lock(sessions_mutex_);
        stale.reserve(sessions_.size());
        for (const auto& kv : sessions_) {
            stale.push_back(kv.second);
        }
    }
    for (const auto& state : stale) {
        finish_session(state, ExecutionStatus::ERROR, "pipeline generation changed");
    }
    scheduler_cv_.notify_all();
}

bool WorkerNode::update_revoked_serials(
    const std::unordered_set<std::string>& revoked_serials_hex,
    std::string* err_out) {
    if (config_.security_mode != DataPlaneSecurityMode::MTLS) {
        std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
        config_.mtls.server_tls.revoked_serials_hex = revoked_serials_hex;
        config_.mtls.client_tls.revoked_serials_hex = revoked_serials_hex;
        rebuild_revoked_serials_locked();
        return true;
    }

    std::shared_ptr<net::MtlsContext> new_srv_ctx;
    std::shared_ptr<net::MtlsContext> new_cli_ctx;
    std::string local_err;
    const bool is_running = running_.load(std::memory_order_acquire);
    const bool has_next = has_next_endpoint();

    if (is_running) {
        if (config_.role != StageRole::SINGLE) {
            net::MtlsConfig server_tls = resolve_server_tls_config(config_.mtls);
            server_tls.revoked_serials_hex = revoked_serials_hex;
            auto ctx = std::make_shared<net::MtlsContext>();
            if (!net::MtlsContext::create(net::MtlsRole::SERVER, server_tls, *ctx, local_err)) {
                if (err_out != nullptr) {
                    *err_out = local_err;
                }
                return false;
            }
            new_srv_ctx = std::move(ctx);
        }

        if (has_next) {
            net::MtlsConfig client_tls = resolve_client_tls_config(config_.mtls);
            client_tls.revoked_serials_hex = revoked_serials_hex;
            auto ctx = std::make_shared<net::MtlsContext>();
            if (!net::MtlsContext::create(net::MtlsRole::CLIENT, client_tls, *ctx, local_err)) {
                if (err_out != nullptr) {
                    *err_out = local_err;
                }
                return false;
            }
            new_cli_ctx = std::move(ctx);
        }
    }

    {
        std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
        config_.mtls.server_tls.revoked_serials_hex = revoked_serials_hex;
        config_.mtls.client_tls.revoked_serials_hex = revoked_serials_hex;
        rebuild_revoked_serials_locked();
        if (is_running) {
            if (new_srv_ctx) {
                server_mtls_ctx_ = std::move(new_srv_ctx);
            }
            if (new_cli_ctx) {
                client_mtls_ctx_ = std::move(new_cli_ctx);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(next_hop_mutex_);
        if (next_hop_mtls_socket_ && is_peer_serial_revoked(next_hop_mtls_socket_->peer_serial_hex())) {
            next_hop_mtls_socket_->close();
            next_hop_mtls_socket_.reset();
            next_hop_mtls_ctx_.reset();
            next_hop_link_seq_ = 1u;
        }
    }

    return true;
}

bool WorkerNode::run_session_prompt(uint64_t session_id,
                                    const std::vector<int32_t>& prompt_tokens,
                                    const SessionConfig& config) {
    if (!running_.load(std::memory_order_acquire) || !backend_ || prompt_tokens.empty()) {
        return false;
    }

    if (config_.role != StageRole::SINGLE && config_.role != StageRole::FIRST) {
        return false;
    }

    auto state = get_or_create_session(session_id, /*sequence_id=*/0u, config, /*create_if_missing=*/true);
    if (!state) {
        return false;
    }

    ExecutionResult prefill_result;
    {
        std::lock_guard<std::mutex> lock(state->step_mutex);
        if (state->finished) {
            return false;
        }
        state->config = config;
        if (!state->kv_allocated) {
            if (!backend_->allocate_kv_cache(state->session_id_str, state->config)) {
                finish_session(state, ExecutionStatus::ERROR, "allocate_kv_cache failed");
                return false;
            }
            state->kv_allocated = true;
        }

        ExecutionRequest req{};
        req.session_id = state->session_id_str;
        req.sequence_pos = 0u;
        req.payload = make_prompt_token_tensor(prompt_tokens);

        prefill_result = backend_->run_prefill(req);
        state->prefill_done = true;
        state->next_sequence_pos = static_cast<uint32_t>(prompt_tokens.size());
    }

    if (prefill_result.status == ExecutionStatus::ERROR) {
        const std::string err = prefill_result.error_message.empty()
                                    ? "prefill execution failed"
                                    : prefill_result.error_message;
        finish_session(state, ExecutionStatus::ERROR, err);
        return false;
    }

    if (config_.role == StageRole::SINGLE) {
        ExecutionResult current = std::move(prefill_result);
        while (running_.load(std::memory_order_acquire)) {
            if (current.status == ExecutionStatus::ERROR) {
                const std::string err = current.error_message.empty()
                                            ? "decode execution failed"
                                            : current.error_message;
                finish_session(state, ExecutionStatus::ERROR, err);
                return false;
            }

            if (!current.sampled_token_id.has_value()) {
                finish_session(state, ExecutionStatus::ERROR, "SINGLE backend returned no token");
                return false;
            }

            const int32_t token_id = *current.sampled_token_id;
            const uint32_t pos = state->next_sequence_pos;
            const bool is_final = (current.status == ExecutionStatus::STOP_EOS ||
                                   current.status == ExecutionStatus::STOP_MAX_TOKENS);

            if (config_.on_token_event) {
                config_.on_token_event(session_id, pos, token_id, is_final, current.status);
            }

            if (is_final) {
                finish_session(state, current.status, "");
                return true;
            }

            ExecutionRequest decode_req{};
            decode_req.session_id = state->session_id_str;
            decode_req.sequence_pos = pos;
            decode_req.payload = make_single_token_tensor(token_id);

            {
                std::lock_guard<std::mutex> lock(state->step_mutex);
                if (state->finished) {
                    return false;
                }
                current = backend_->run_decode_step(decode_req);
                state->next_sequence_pos = pos + 1u;
            }
        }

        finish_session(state, ExecutionStatus::ERROR, "worker stopped before completion");
        return false;
    }

    // StageRole::FIRST: forward prefill activation (sequence_pos = 0) to next hop.
    if (!prefill_result.output_activation.has_value()) {
        finish_session(state, ExecutionStatus::ERROR, "FIRST prefill produced no activation");
        return false;
    }

    if (!send_activation_to_next_hop(session_id,
                                    state->sequence_id,
                                    /*sequence_pos=*/0u,
                                    /*stage_id=*/0u,
                                    /*tensor_id=*/0u,
                                    BatchPhaseV2::PREFILL,
                                    *prefill_result.output_activation)) {
        finish_session(state, ExecutionStatus::ERROR, "failed to send prefill activation to next hop");
        return false;
    }

    return true;
}

bool WorkerNode::submit_batched_turn(uint64_t session_id,
                                     const std::vector<int32_t>& prompt_tokens,
                                     const SessionConfig& config,
                                     std::array<uint8_t, 16> turn_id) {
    if (!running_.load(std::memory_order_acquire) || !backend_ || prompt_tokens.empty()) {
        return false;
    }
    if (!config_.enable_continuous_batching) {
        return false;
    }
    if (config_.role != StageRole::SINGLE && config_.role != StageRole::FIRST) {
        return false;
    }

    auto state = get_or_create_session(session_id,
                                       /*sequence_id=*/0u,
                                       config,
                                       /*create_if_missing=*/true);
    if (!state) {
        return false;
    }

    bool alloc_failed = false;
    bool allocated_here = false;
    {
        std::lock_guard<std::mutex> lock(state->step_mutex);
        if (state->finished) {
            return false;
        }
        state->config = config;
        if (!state->kv_allocated) {
            if (!backend_->allocate_kv_cache(state->session_id_str, state->config)) {
                alloc_failed = true;
            } else {
                state->kv_allocated = true;
                allocated_here = true;
            }
        }
    }

    if (alloc_failed) {
        finish_session(state, ExecutionStatus::ERROR, "allocate_kv_cache failed");
        return false;
    }

    bool submitted = false;
    std::vector<uint64_t> preempted_ids;
    {
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        if (batch_scheduler_) {
            bool kv_exhausted = false;
            submitted = batch_scheduler_->submit_turn(
                session_id, prompt_tokens, config, turn_id, false, &kv_exhausted);
            // Admission failure under KV pressure: evict victims (idle LRU
            // first) and retry until the budget fits or nothing is left.
            while (!submitted && kv_exhausted) {
                PreemptedSessionInfo preempted{};
                if (!batch_scheduler_->preempt_for_kv_pressure(preempted)) {
                    break;
                }
                if (preempted.session_id != session_id) {
                    preempted_ids.push_back(preempted.session_id);
                }
                kv_exhausted = false;
                submitted = batch_scheduler_->submit_turn(
                    session_id, prompt_tokens, config, turn_id, false, &kv_exhausted);
            }
        }
    }
    for (uint64_t preempted_id : preempted_ids) {
        auto preempted_state = get_or_create_session(
            preempted_id, 0u, config_.default_session_config, false);
        if (preempted_state) {
            finish_session(preempted_state,
                           ExecutionStatus::ERROR,
                           "preempted for KV pressure");
        }
    }
    if (!submitted) {
        if (allocated_here) {
            finish_session(state, ExecutionStatus::ERROR, "BatchScheduler::submit_turn failed");
        }
        return false;
    }

    scheduler_cv_.notify_one();
    return true;
}

bool WorkerNode::configure_batched_session(uint64_t session_id,
                                           const SessionConfig& config) {
    if (!running_.load(std::memory_order_acquire) || !backend_) {
        return false;
    }
    if (!config_.enable_continuous_batching) {
        return false;
    }
    if (config_.role != StageRole::MIDDLE && config_.role != StageRole::LAST &&
        config_.role != StageRole::SINGLE) {
        return false;
    }

    auto state = get_or_create_session(session_id,
                                       /*sequence_id=*/0u,
                                       config,
                                       /*create_if_missing=*/true);
    if (!state) {
        return false;
    }

    bool drop_kv = false;
    {
        std::lock_guard<std::mutex> lock(state->step_mutex);
        if (state->finished) {
            return false;
        }
        if (state->kv_allocated &&
            state->config.context_length != config.context_length) {
            drop_kv = true;
            state->kv_allocated = false;
            state->prefill_done = false;
            state->next_sequence_pos = 0u;
        }
        state->config = config;
    }
    if (drop_kv) {
        backend_->evict_session(state->session_id_str);
    }
    return true;
}

bool WorkerNode::cancel_batched_session(uint64_t session_id) {
    if (!config_.enable_continuous_batching) {
        return false;
    }

    bool cancelled = false;
    {
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        if (batch_scheduler_) {
            cancelled = batch_scheduler_->cancel_session(session_id);
        }
    }
    if (!cancelled) {
        return false;
    }

    scheduler_cv_.notify_all();
    auto state = get_or_create_session(session_id,
                                       /*sequence_id=*/0u,
                                       config_.default_session_config,
                                       /*create_if_missing=*/false);
    if (state) {
        finish_session(state, ExecutionStatus::ERROR, "session cancelled");
    }
    return true;
}

uint64_t WorkerNode::batch_scheduler_stale_drops() const noexcept {
    std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
    return batch_scheduler_ ? batch_scheduler_->stale_generation_drops() : 0u;
}

std::size_t WorkerNode::batch_scheduler_inflight_batches() const noexcept {
    std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
    return batch_scheduler_ ? batch_scheduler_->inflight_batches() : 0u;
}

void WorkerNode::scheduler_loop() {
    const uint32_t peer_timeout_ms =
        config_.peer_loss_timeout_ms > 0u
            ? config_.peer_loss_timeout_ms
            : std::max<uint32_t>(5000u, config_.socket_timeout_ms * 4u);
    const auto steady_now_ms = []() -> int64_t {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    last_ring_activity_ms_.store(steady_now_ms(), std::memory_order_release);

    while (running_.load(std::memory_order_acquire)) {
        ScheduledBatch batch{};
        bool has_batch = false;
        bool peer_stalled = false;
        {
            std::unique_lock<std::mutex> lock(batch_scheduler_mutex_);
            auto ready = [this, &batch, &has_batch]() {
                if (!running_.load(std::memory_order_acquire)) {
                    return true;
                }
                if (!batch_scheduler_) {
                    return false;
                }
                has_batch = batch_scheduler_->next_batch(batch);
                return has_batch;
            };
            if (!scheduler_cv_.wait_for(lock, std::chrono::milliseconds(100), ready)) {
                if (running_.load(std::memory_order_acquire) &&
                    config_.enable_continuous_batching &&
                    config_.role == StageRole::FIRST &&
                    batch_scheduler_ &&
                    batch_scheduler_->inflight_batches() > 0u) {
                    const int64_t last_activity =
                        last_ring_activity_ms_.load(std::memory_order_acquire);
                    if (steady_now_ms() - last_activity >= static_cast<int64_t>(peer_timeout_ms)) {
                        peer_stalled = true;
                    }
                }
            }
        }

        if (!running_.load(std::memory_order_acquire)) {
            break;
        }
        if (peer_stalled) {
            std::vector<uint64_t> stalled_ids;
            {
                std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
                if (batch_scheduler_) {
                    stalled_ids = batch_scheduler_->active_session_ids();
                    for (uint64_t sid : stalled_ids) {
                        batch_scheduler_->evict_session(sid);
                    }
                    // Abandoned ring batches will never return credits.
                    batch_scheduler_->reset_inflight_batches();
                }
            }
            {
                std::lock_guard<std::mutex> lock(next_hop_mutex_);
                if (next_hop_mtls_socket_) {
                    next_hop_mtls_socket_->close();
                    next_hop_mtls_socket_.reset();
                }
                next_hop_mtls_ctx_.reset();
                next_hop_link_seq_ = 1u;
            }
            for (uint64_t sid : stalled_ids) {
                auto state = get_or_create_session(
                    sid, 0u, config_.default_session_config, false);
                if (state) {
                    finish_session(state,
                                   ExecutionStatus::ERROR,
                                   "next hop unresponsive");
                }
            }
            last_ring_activity_ms_.store(steady_now_ms(), std::memory_order_release);
            scheduler_cv_.notify_all();
            continue;
        }
        if (!has_batch || batch.entries.empty()) {
            continue;
        }
        last_ring_activity_ms_.store(steady_now_ms(), std::memory_order_release);

        BatchExecutionRequest batch_req{};
        batch_req.batch_id = batch.batch_id;
        batch_req.pipeline_generation_id = batch.pipeline_generation_id;
        batch_req.entries.reserve(batch.entries.size());

        for (const ScheduledBatchEntry& se : batch.entries) {
            BatchExecutionEntry entry{};
            entry.session_id = se.session_id_str.empty()
                                   ? std::to_string(se.session_id)
                                   : se.session_id_str;
            entry.sequence_id = se.sequence_id;
            entry.sequence_pos = se.sequence_pos;
            entry.phase = se.phase;
            entry.output_requested = se.output_requested;
            entry.truncate = se.truncate;
            if (se.phase == BatchPhase::DECODE && se.tokens.size() == 1u) {
                entry.payload = make_single_token_tensor(se.tokens[0]);
            } else {
                entry.payload = make_prompt_token_tensor(se.tokens);
            }
            batch_req.entries.push_back(std::move(entry));
        }

        const BatchExecutionResult batch_res = backend_->run_batch(batch_req);
        if (!running_.load(std::memory_order_acquire)) {
            break;
        }

        if (config_.role == StageRole::SINGLE) {
            handle_single_batch_result(batch, batch_res);
        } else {
            handle_first_batch_result(batch, batch_res);
        }
    }
}

void WorkerNode::fail_scheduled_batch(const ScheduledBatch& batch,
                                      const std::string& error) {
    for (const ScheduledBatchEntry& se : batch.entries) {
        {
            std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
            if (batch_scheduler_) {
                batch_scheduler_->evict_session(se.session_id);
            }
        }
        auto state = get_or_create_session(
            se.session_id, se.sequence_id, config_.default_session_config, false);
        if (state) {
            finish_session(state, ExecutionStatus::ERROR, error);
        }
    }
    {
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        if (batch_scheduler_) {
            batch_scheduler_->on_credit(batch.batch_id, batch.pipeline_generation_id);
        }
    }
    scheduler_cv_.notify_all();
}

void WorkerNode::handle_single_batch_result(const ScheduledBatch& batch,
                                            const BatchExecutionResult& batch_res) {
    if (batch_res.status == ExecutionStatus::ERROR ||
        batch_res.entries.size() != batch.entries.size()) {
        const std::string err = batch_res.error_message.empty()
                                    ? "SINGLE batched execution failed"
                                    : batch_res.error_message;
        fail_scheduled_batch(batch, err);
        return;
    }

    for (std::size_t i = 0; i < batch.entries.size(); ++i) {
        const ScheduledBatchEntry& se = batch.entries[i];
        const BatchExecutionEntryResult& entry_res = batch_res.entries[i];
        const ExecutionResult& er = entry_res.result;

        auto state = get_or_create_session(
            se.session_id, se.sequence_id, config_.default_session_config, false);
        const uint32_t next_pos =
            (entry_res.next_sequence_pos != 0u)
                ? entry_res.next_sequence_pos
                : (se.sequence_pos + static_cast<uint32_t>(se.tokens.size()));

        if (state) {
            std::lock_guard<std::mutex> lock(state->step_mutex);
            if (!state->finished) {
                state->next_sequence_pos = next_pos;
                if (se.phase == BatchPhase::PREFILL && se.output_requested) {
                    state->prefill_done = true;
                }
            }
        }

        if (er.status == ExecutionStatus::ERROR) {
            {
                std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
                if (batch_scheduler_) {
                    batch_scheduler_->evict_session(se.session_id);
                }
            }
            const std::string err = er.error_message.empty()
                                        ? "SINGLE batched entry failed"
                                        : er.error_message;
            if (state) {
                finish_session(state, ExecutionStatus::ERROR, err);
            }
            continue;
        }

        if (!se.output_requested) {
            continue;
        }

        if (!er.sampled_token_id.has_value()) {
            {
                std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
                if (batch_scheduler_) {
                    batch_scheduler_->evict_session(se.session_id);
                }
            }
            if (state) {
                finish_session(state, ExecutionStatus::ERROR, "SINGLE backend returned no token");
            }
            continue;
        }

        const int32_t token_id = *er.sampled_token_id;
        const bool is_final = (er.status == ExecutionStatus::STOP_EOS ||
                               er.status == ExecutionStatus::STOP_MAX_TOKENS);

        if (config_.on_token_event) {
            config_.on_token_event(se.session_id, next_pos, token_id, is_final, er.status);
        }

        notify_scheduler_decode_token(
            se.session_id, next_pos, token_id, er.status, batch.pipeline_generation_id, se.turn_id);

        if (is_final && state) {
            finish_session(state, er.status, "");
        }
    }

    {
        std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
        if (batch_scheduler_) {
            batch_scheduler_->on_credit(batch.batch_id, batch.pipeline_generation_id);
        }
    }
    scheduler_cv_.notify_all();
}

void WorkerNode::handle_first_batch_result(const ScheduledBatch& batch,
                                           const BatchExecutionResult& batch_res) {
    if (batch_res.status == ExecutionStatus::ERROR ||
        batch_res.entries.size() != batch.entries.size()) {
        const std::string err = batch_res.error_message.empty()
                                    ? "FIRST batched execution failed"
                                    : batch_res.error_message;
        fail_scheduled_batch(batch, err);
        return;
    }

    std::vector<net::FrameEntryV2> out_entries;
    std::vector<const Tensor*> out_tensors;
    std::vector<std::shared_ptr<SessionState>> out_states;
    out_entries.reserve(batch.entries.size());
    out_tensors.reserve(batch.entries.size());
    out_states.reserve(batch.entries.size());

    for (std::size_t i = 0; i < batch.entries.size(); ++i) {
        const ScheduledBatchEntry& se = batch.entries[i];
        const BatchExecutionEntryResult& entry_res = batch_res.entries[i];
        const ExecutionResult& er = entry_res.result;

        auto state = get_or_create_session(
            se.session_id, se.sequence_id, config_.default_session_config, false);
        const uint32_t next_pos =
            (entry_res.next_sequence_pos != 0u)
                ? entry_res.next_sequence_pos
                : (se.sequence_pos + static_cast<uint32_t>(se.tokens.size()));

        if (state) {
            std::lock_guard<std::mutex> lock(state->step_mutex);
            if (!state->finished) {
                state->next_sequence_pos = next_pos;
                if (se.phase == BatchPhase::PREFILL && se.output_requested) {
                    state->prefill_done = true;
                }
            }
        }

        if (er.status == ExecutionStatus::ERROR || !er.output_activation.has_value()) {
            {
                std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
                if (batch_scheduler_) {
                    batch_scheduler_->evict_session(se.session_id);
                }
            }
            const std::string err = er.error_message.empty()
                                        ? "FIRST batched execution produced no activation"
                                        : er.error_message;
            if (has_next_endpoint()) {
                (void)send_error_to_next_hop(
                    se.session_id, se.sequence_id, se.sequence_pos, /*stage_id=*/0u, err, batch.batch_id);
            }
            if (state) {
                finish_session(state, ExecutionStatus::ERROR, err);
            }
            continue;
        }

        net::FrameEntryV2 fe{};
        fe.session_id = encode_u64_to_uuid(se.session_id);
        fe.turn_id = se.turn_id;
        fe.sequence_id = se.sequence_id;
        fe.sequence_pos = se.sequence_pos;
        fe.token_count = (er.output_activation->dims[1] > 0u)
                             ? er.output_activation->dims[1]
                             : static_cast<uint32_t>(se.tokens.size());
        fe.token_index = 0u;
        fe.phase = (se.phase == BatchPhase::PREFILL) ? BatchPhaseV2::PREFILL : BatchPhaseV2::DECODE;
        fe.entry_flags = 0u;
        if (se.output_requested) {
            fe.entry_flags |= ENTRY_FLAG_OUTPUT_REQUESTED;
        }
        if (se.truncate) {
            fe.entry_flags |= ENTRY_FLAG_TRUNCATE;
        }
        fe.status = 0u;
        fe.reserved = 0u;

        out_entries.push_back(fe);
        out_tensors.push_back(&(*er.output_activation));
        out_states.push_back(std::move(state));
    }

    if (out_entries.empty()) {
        {
            std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
            if (batch_scheduler_) {
                batch_scheduler_->on_credit(batch.batch_id, batch.pipeline_generation_id);
            }
        }
        scheduler_cv_.notify_all();
        return;
    }

    std::vector<uint8_t> packed_payload;
    if (!pack_v2_activations(out_entries, out_tensors, packed_payload) ||
        !send_v2_to_next_hop(FrameTypeV2::ACTIVATIONS,
                             out_entries,
                             packed_payload.data(),
                             packed_payload.size(),
                             batch.batch_id)) {
        // Peer link failed: no credit can return for any inflight batch.
        // Abandon all inflight batches and fail every active session now so
        // the scheduler cannot stay blocked or report stale inflight credits.
        std::vector<uint64_t> active_ids;
        {
            std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
            if (batch_scheduler_) {
                active_ids = batch_scheduler_->active_session_ids();
                for (uint64_t sid : active_ids) {
                    batch_scheduler_->evict_session(sid);
                }
                batch_scheduler_->reset_inflight_batches();
            }
        }
        {
            std::lock_guard<std::mutex> lock(next_hop_mutex_);
            if (next_hop_mtls_socket_) {
                next_hop_mtls_socket_->close();
                next_hop_mtls_socket_.reset();
            }
            next_hop_mtls_ctx_.reset();
            next_hop_link_seq_ = 1u;
        }
        for (std::size_t i = 0; i < out_entries.size(); ++i) {
            if (out_states[i]) {
                finish_session(out_states[i],
                               ExecutionStatus::ERROR,
                               "FIRST failed to send batched activation to next hop");
            }
        }
        for (uint64_t sid : active_ids) {
            auto state = get_or_create_session(
                sid, 0u, config_.default_session_config, false);
            if (state) {
                finish_session(state,
                               ExecutionStatus::ERROR,
                               "FIRST failed to send batched activation to next hop");
            }
        }
        last_ring_activity_ms_.store(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count(),
            std::memory_order_release);
        scheduler_cv_.notify_all();
    }
}

void WorkerNode::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        net::TcpSocket accepted = server_.accept_one(kAcceptPollTimeoutMs);
        if (!accepted.valid()) {
            continue;
        }
        accepted.set_nodelay(true);
        accepted.set_timeouts(config_.socket_timeout_ms, config_.socket_timeout_ms);

        if (config_.security_mode == DataPlaneSecurityMode::MTLS) {
            std::shared_ptr<net::MtlsContext> ctx;
            {
                std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
                ctx = server_mtls_ctx_;
            }
            if (!ctx || !ctx->valid()) {
                accepted.close();
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                continue;
            }
            auto mtls_sock = std::make_shared<net::MtlsSocket>(std::move(accepted), *ctx);
            std::lock_guard<std::mutex> lock(conn_mutex_);
            if (!running_.load(std::memory_order_acquire)) {
                mtls_sock->close();
                break;
            }
            active_mtls_sockets_.push_back(mtls_sock);
            conn_threads_.emplace_back(&WorkerNode::handle_mtls_connection, this, mtls_sock, ctx);
            continue;
        }

        auto sock_ptr = std::make_shared<net::TcpSocket>(std::move(accepted));
        std::lock_guard<std::mutex> lock(conn_mutex_);
        if (!running_.load(std::memory_order_acquire)) {
            sock_ptr->close();
            break;
        }
        active_sockets_.push_back(sock_ptr);
        conn_threads_.emplace_back(&WorkerNode::handle_connection, this, sock_ptr);
    }
}

void WorkerNode::handle_connection(std::shared_ptr<net::TcpSocket> socket) {
    while (running_.load(std::memory_order_acquire) && socket->valid()) {
        FrameHeader header{};
        std::vector<uint8_t> payload;
        ValidationError validation_error = ValidationError::NONE;

        if (!socket->recv_frame(header, payload, validation_error)) {
            break;
        }

        if (header.message_type == MessageType::HEARTBEAT ||
            header.message_type == MessageType::TRANSFER_ACK ||
            header.message_type == MessageType::PREFILL_COMPLETE) {
            continue;
        }

        if (!dispatch_frame(header, payload)) {
            break;
        }
    }

    socket->close();
}

void WorkerNode::handle_mtls_connection(std::shared_ptr<net::MtlsSocket> socket,
                                        std::shared_ptr<net::MtlsContext> /*ctx*/) {
    auto cleanup = [&]() {
        socket->close();
        std::lock_guard<std::mutex> lock(conn_mutex_);
        auto it = std::find(active_mtls_sockets_.begin(), active_mtls_sockets_.end(), socket);
        if (it != active_mtls_sockets_.end()) {
            active_mtls_sockets_.erase(it);
        }
    };

    std::string err;
    if (!socket->handshake(err)) {
        if (running_.load(std::memory_order_acquire)) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
        }
        cleanup();
        return;
    }

    uint64_t expected_link_seq = 1u;

    while (running_.load(std::memory_order_acquire) && socket->valid()) {
        FrameHeaderV2 header{};
        std::vector<net::FrameEntryV2> entries;
        std::vector<uint8_t> payload;
        ValidationErrorV2 val_err = ValidationErrorV2::NONE;

        if (!socket->recv_frame_v2(header, entries, payload, val_err, err)) {
            if (running_.load(std::memory_order_acquire) &&
                val_err != ValidationErrorV2::NONE) {
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            }
            break;
        }

        if (is_peer_serial_revoked(socket->peer_serial_hex())) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            break;
        }

        if (header.link_seq != expected_link_seq) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            break;
        }
        ++expected_link_seq;

        if (header.frame_type == FrameTypeV2::PING) {
            if (header.pipeline_id != config_.mtls.pipeline_id) {
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                break;
            }
            std::string pong_err;
            if (!socket->handle_ping_send_pong(header, pong_err)) {
                break;
            }
            continue;
        }

        if (header.frame_type == FrameTypeV2::HELLO) {
            if (header.pipeline_id != config_.mtls.pipeline_id) {
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                break;
            }
            const uint64_t current_gen = pipeline_generation_id_.load(std::memory_order_acquire);
            if (header.pipeline_generation_id != current_gen) {
                stale_generation_drops_.fetch_add(1u, std::memory_order_relaxed);
                break;
            }
            continue;
        }

        if (header.frame_type == FrameTypeV2::PONG) {
            continue;
        }

        if (!dispatch_mtls_frame(header, entries, payload)) {
            break;
        }
    }

    cleanup();
}

bool WorkerNode::dispatch_frame(const FrameHeader& header, const std::vector<uint8_t>& payload) {
    switch (header.message_type) {
        case MessageType::ACTIVATION_DATA:
            return handle_activation_frame(header, payload);
        case MessageType::TOKEN_ID:
            return handle_token_frame(header, payload);
        case MessageType::DECODE_COMPLETE:
        case MessageType::CANCEL:
        case MessageType::SESSION_ERROR:
            return handle_terminal_frame(header, payload);
        case MessageType::HEARTBEAT:
        case MessageType::PREFILL_COMPLETE:
        case MessageType::TRANSFER_ACK:
            return true;
    }
    return true;
}

bool WorkerNode::dispatch_mtls_frame(const FrameHeaderV2& header,
                                     const std::vector<net::FrameEntryV2>& entries,
                                     const std::vector<uint8_t>& payload) {
    if (header.pipeline_id != config_.mtls.pipeline_id) {
        protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const uint64_t current_gen = pipeline_generation_id_.load(std::memory_order_acquire);
    if (header.pipeline_generation_id != current_gen) {
        stale_generation_drops_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    switch (header.frame_type) {
        case FrameTypeV2::ACTIVATIONS: {
            if (entries.empty() || header.dtype != WireDtypeV2::F32) {
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (entries.size() == 1u && !config_.enable_continuous_batching) {
                const net::FrameEntryV2& entry = entries[0];
                if (entry.token_count == 0u || entry.payload_len == 0u) {
                    protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t stride = 4ull * static_cast<uint64_t>(entry.token_count);
                if ((static_cast<uint64_t>(entry.payload_len) % stride) != 0ull) {
                    protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
                const uint64_t len = static_cast<uint64_t>(entry.payload_len);
                if (offset > payload.size() || len > payload.size() - offset) {
                    protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const uint32_t hidden_dim = static_cast<uint32_t>(len / stride);
                if (hidden_dim == 0u) {
                    protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }

                Tensor activation{};
                activation.data_type = DataType::FP32;
                activation.dims = {1u, entry.token_count, hidden_dim, 1u};
                activation.data.assign(
                    payload.begin() + static_cast<std::ptrdiff_t>(offset),
                    payload.begin() + static_cast<std::ptrdiff_t>(offset + len));

                const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
                return process_activation(session_id,
                                          entry.sequence_id,
                                          entry.sequence_pos,
                                          static_cast<uint16_t>(header.stage_index),
                                          /*tensor_id=*/0u,
                                          std::move(activation));
            }
            return handle_mtls_activations_batch(header, entries, payload);
        }

        case FrameTypeV2::TOKEN_ID: {
            if (entries.empty()) {
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (entries.size() == 1u && !config_.enable_continuous_batching) {
                const net::FrameEntryV2& entry = entries[0];
                const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
                if (entry.payload_len != 4u || offset > payload.size() || 4u > payload.size() - offset) {
                    protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                    return false;
                }
                const int32_t token_id =
                    static_cast<int32_t>(detail::read_le_u32(payload.data() + offset));
                const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
                return process_token(session_id, entry.sequence_id, entry.sequence_pos, token_id);
            }
            return handle_mtls_tokens_batch(header, entries, payload);
        }

        case FrameTypeV2::DECODE_COMPLETE: {
            if (entries.empty()) {
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }
            if (entries.size() == 1u && !config_.enable_continuous_batching) {
                const net::FrameEntryV2& entry = entries[0];
                const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
                const ExecutionStatus status = stop_reason_to_status(entry.status);
                return process_terminal(session_id,
                                        entry.sequence_id,
                                        entry.sequence_pos,
                                        static_cast<uint16_t>(header.stage_index),
                                        status,
                                        /*error_msg=*/"",
                                        /*is_decode_complete=*/true,
                                        /*is_cancel=*/false,
                                        nullptr,
                                        nullptr);
            }
            return handle_mtls_decode_complete_batch(header, entries);
        }

        case FrameTypeV2::ERROR: {
            if (entries.empty()) {
                return true;
            }
            if (entries.size() == 1u && !config_.enable_continuous_batching) {
                const net::FrameEntryV2& entry = entries[0];
                const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
                std::string error_msg;
                const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
                const uint64_t len = static_cast<uint64_t>(entry.payload_len);
                if (len > 0u && offset <= payload.size() && len <= payload.size() - offset) {
                    error_msg.assign(reinterpret_cast<const char*>(payload.data() + offset),
                                     static_cast<std::size_t>(len));
                }
                if (error_msg.empty()) {
                    error_msg = "remote session error";
                }
                return process_terminal(session_id,
                                        entry.sequence_id,
                                        entry.sequence_pos,
                                        static_cast<uint16_t>(header.stage_index),
                                        ExecutionStatus::ERROR,
                                        error_msg,
                                        /*is_decode_complete=*/false,
                                        /*is_cancel=*/false,
                                        nullptr,
                                        nullptr);
            }
            return handle_mtls_error_batch(header, entries, payload);
        }

        case FrameTypeV2::CREDIT: {
            if (config_.enable_continuous_batching && config_.role == StageRole::FIRST) {
                last_ring_activity_ms_.store(
                    std::chrono::duration_cast<std::chrono::milliseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count(),
                    std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
                    if (batch_scheduler_) {
                        batch_scheduler_->on_credit(header.batch_id,
                                                    header.pipeline_generation_id);
                    }
                }
                scheduler_cv_.notify_all();
            }
            return true;
        }

        case FrameTypeV2::HELLO:
        case FrameTypeV2::PING:
        case FrameTypeV2::PONG:
            return true;
    }

    protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
    return false;
}

bool WorkerNode::handle_mtls_activations_batch(const FrameHeaderV2& header,
                                               const std::vector<net::FrameEntryV2>& entries,
                                               const std::vector<uint8_t>& payload) {
    struct ParsedActivationEntry {
        std::size_t wire_idx = 0;
        uint64_t session_id = 0;
        std::shared_ptr<SessionState> state{};
        BatchExecutionEntry exec_entry{};
    };

    std::vector<ParsedActivationEntry> parsed;
    parsed.reserve(entries.size());
    std::vector<std::size_t> valid_indices;
    valid_indices.reserve(entries.size());

    // Pass 1: validate all wire payloads before touching backend state so
    // protocol errors reject cleanly with no session or KV allocation leaks.
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const net::FrameEntryV2& entry = entries[i];
        if ((entry.entry_flags & ENTRY_FLAG_SKIPPED) != 0u) {
            continue;
        }
        if (entry.token_count == 0u || entry.payload_len == 0u) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t stride = 4ull * static_cast<uint64_t>(entry.token_count);
        if ((static_cast<uint64_t>(entry.payload_len) % stride) != 0ull) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
        const uint64_t len = static_cast<uint64_t>(entry.payload_len);
        if (offset > payload.size() || len > payload.size() - offset) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        const uint32_t hidden_dim = static_cast<uint32_t>(len / stride);
        if (hidden_dim == 0u) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        valid_indices.push_back(i);
    }

    if (config_.role != StageRole::MIDDLE && config_.role != StageRole::LAST) {
        return true;
    }

    // Pass 2: create or reuse sessions and allocate KV cache.
    for (std::size_t i : valid_indices) {
        const net::FrameEntryV2& entry = entries[i];
        const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
        const uint64_t len = static_cast<uint64_t>(entry.payload_len);
        const uint32_t hidden_dim =
            static_cast<uint32_t>(len / (4ull * static_cast<uint64_t>(entry.token_count)));

        const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
        auto state = get_or_create_session(session_id,
                                           entry.sequence_id,
                                           config_.default_session_config,
                                           /*create_if_missing=*/true);
        if (!state) {
            continue;
        }

        bool is_finished = false;
        bool alloc_failed = false;
        {
            std::lock_guard<std::mutex> lock(state->step_mutex);
            if (state->finished) {
                is_finished = true;
            } else if (!state->kv_allocated) {
                if (!backend_->allocate_kv_cache(state->session_id_str, state->config)) {
                    alloc_failed = true;
                } else {
                    state->kv_allocated = true;
                }
            }
        }
        if (is_finished) {
            continue;
        }
        if (alloc_failed) {
            const std::string err = "allocate_kv_cache failed";
            (void)send_error_to_next_hop(session_id,
                                         entry.sequence_id,
                                         entry.sequence_pos,
                                         static_cast<uint16_t>(header.stage_index + 1u),
                                         err,
                                         header.batch_id);
            finish_session(state, ExecutionStatus::ERROR, err);
            continue;
        }

        Tensor activation{};
        activation.data_type = DataType::FP32;
        activation.dims = {1u, entry.token_count, hidden_dim, 1u};
        activation.data.assign(
            payload.begin() + static_cast<std::ptrdiff_t>(offset),
            payload.begin() + static_cast<std::ptrdiff_t>(offset + len));

        ParsedActivationEntry item{};
        item.wire_idx = i;
        item.session_id = session_id;
        item.state = std::move(state);
        item.exec_entry.session_id = item.state->session_id_str;
        item.exec_entry.sequence_id = entry.sequence_id;
        item.exec_entry.sequence_pos = entry.sequence_pos;
        item.exec_entry.phase =
            (entry.phase == BatchPhaseV2::PREFILL) ? BatchPhase::PREFILL : BatchPhase::DECODE;
        item.exec_entry.output_requested =
            (entry.entry_flags & ENTRY_FLAG_OUTPUT_REQUESTED) != 0u;
        item.exec_entry.truncate = (entry.entry_flags & ENTRY_FLAG_TRUNCATE) != 0u;
        item.exec_entry.payload = std::move(activation);
        parsed.push_back(std::move(item));
    }

    if (parsed.empty()) {
        if (config_.role == StageRole::LAST) {
            (void)send_v2_to_next_hop(
                FrameTypeV2::CREDIT, {}, nullptr, 0u, header.batch_id);
        } else if (config_.role == StageRole::MIDDLE && has_next_endpoint()) {
            // §6.3 rule 3 / §8.3: forward all-SKIPPED batches with the original
            // batch_id so LAST still emits CREDIT and FIRST never stalls.
            std::vector<net::FrameEntryV2> skipped_entries;
            skipped_entries.reserve(entries.size());
            for (const net::FrameEntryV2& orig : entries) {
                net::FrameEntryV2 fwd = orig;
                fwd.entry_flags |= ENTRY_FLAG_SKIPPED;
                fwd.payload_offset = 0u;
                fwd.payload_len = 0u;
                fwd.reserved = 0u;
                skipped_entries.push_back(fwd);
            }
            if (!skipped_entries.empty()) {
                (void)send_v2_to_next_hop(
                    FrameTypeV2::ACTIVATIONS, skipped_entries, nullptr, 0u, header.batch_id);
            }
        }
        return true;
    }

    BatchExecutionRequest batch_req{};
    batch_req.batch_id = header.batch_id;
    batch_req.pipeline_generation_id = header.pipeline_generation_id;
    batch_req.entries.reserve(parsed.size());
    for (auto& item : parsed) {
        batch_req.entries.push_back(std::move(item.exec_entry));
    }

    const BatchExecutionResult batch_res = backend_->run_batch(batch_req);
    const uint16_t next_stage_id = static_cast<uint16_t>(header.stage_index + 1u);

    if (batch_res.status == ExecutionStatus::ERROR ||
        batch_res.entries.size() != parsed.size()) {
        const std::string err = batch_res.error_message.empty()
                                    ? "batched backend execution failed"
                                    : batch_res.error_message;
        for (const auto& item : parsed) {
            const net::FrameEntryV2& in_entry = entries[item.wire_idx];
            (void)send_error_to_next_hop(
                item.session_id, in_entry.sequence_id, in_entry.sequence_pos, next_stage_id, err, header.batch_id);
            finish_session(item.state, ExecutionStatus::ERROR, err);
        }
        if (config_.role == StageRole::LAST) {
            (void)send_v2_to_next_hop(
                FrameTypeV2::CREDIT, {}, nullptr, 0u, header.batch_id);
        }
        return true;
    }

    if (config_.role == StageRole::MIDDLE) {
        std::vector<net::FrameEntryV2> out_entries;
        std::vector<const Tensor*> out_tensors;
        std::vector<std::shared_ptr<SessionState>> out_states;
        out_entries.reserve(parsed.size());
        out_tensors.reserve(parsed.size());
        out_states.reserve(parsed.size());

        for (std::size_t i = 0; i < parsed.size(); ++i) {
            const auto& item = parsed[i];
            const net::FrameEntryV2& in_entry = entries[item.wire_idx];
            const BatchExecutionEntryResult& entry_res = batch_res.entries[i];
            const ExecutionResult& er = entry_res.result;

            const uint32_t next_pos =
                (entry_res.next_sequence_pos != 0u)
                    ? entry_res.next_sequence_pos
                    : (in_entry.sequence_pos + in_entry.token_count);
            {
                std::lock_guard<std::mutex> lock(item.state->step_mutex);
                if (!item.state->finished) {
                    item.state->next_sequence_pos = next_pos;
                    if (in_entry.phase == BatchPhaseV2::PREFILL &&
                        (in_entry.entry_flags & ENTRY_FLAG_OUTPUT_REQUESTED) != 0u) {
                        item.state->prefill_done = true;
                    }
                }
            }

            if (er.status == ExecutionStatus::ERROR || !er.output_activation.has_value()) {
                const std::string err = er.error_message.empty()
                                            ? "MIDDLE batched execution produced no activation"
                                            : er.error_message;
                (void)send_error_to_next_hop(
                    item.session_id, in_entry.sequence_id, in_entry.sequence_pos, next_stage_id, err, header.batch_id);
                finish_session(item.state, ExecutionStatus::ERROR, err);
                continue;
            }

            net::FrameEntryV2 out_entry = in_entry;
            out_entry.token_count = (er.output_activation->dims[1] > 0u)
                                        ? er.output_activation->dims[1]
                                        : in_entry.token_count;
            out_entry.token_index = 0u;
            out_entry.status = 0u;
            out_entry.reserved = 0u;

            out_entries.push_back(out_entry);
            out_tensors.push_back(&(*er.output_activation));
            out_states.push_back(item.state);
        }

        if (!out_entries.empty()) {
            std::vector<uint8_t> packed_payload;
            if (!pack_v2_activations(out_entries, out_tensors, packed_payload) ||
                !send_v2_to_next_hop(FrameTypeV2::ACTIVATIONS,
                                     out_entries,
                                     packed_payload.data(),
                                     packed_payload.size(),
                                     header.batch_id)) {
                for (auto& st : out_states) {
                    finish_session(st, ExecutionStatus::ERROR, "MIDDLE failed forwarding batch");
                }
                return false;
            }
        }
        return true;
    }

    // StageRole::LAST
    std::vector<net::FrameEntryV2> continuing_entries;
    std::vector<uint8_t> continuing_payload;
    std::vector<net::FrameEntryV2> stopping_entries;
    continuing_entries.reserve(parsed.size());
    stopping_entries.reserve(parsed.size());

    for (std::size_t i = 0; i < parsed.size(); ++i) {
        const auto& item = parsed[i];
        const net::FrameEntryV2& in_entry = entries[item.wire_idx];
        const BatchExecutionEntryResult& entry_res = batch_res.entries[i];
        const ExecutionResult& er = entry_res.result;

        const uint32_t next_pos =
            (entry_res.next_sequence_pos != 0u)
                ? entry_res.next_sequence_pos
                : (in_entry.sequence_pos + in_entry.token_count);
        {
            std::lock_guard<std::mutex> lock(item.state->step_mutex);
            if (!item.state->finished) {
                item.state->next_sequence_pos = next_pos;
                if (in_entry.phase == BatchPhaseV2::PREFILL &&
                    (in_entry.entry_flags & ENTRY_FLAG_OUTPUT_REQUESTED) != 0u) {
                    item.state->prefill_done = true;
                }
            }
        }

        if (er.status == ExecutionStatus::ERROR) {
            const std::string err = er.error_message.empty()
                                        ? "LAST batched execution failed"
                                        : er.error_message;
            (void)send_error_to_next_hop(
                item.session_id, in_entry.sequence_id, next_pos, next_stage_id, err, header.batch_id);
            finish_session(item.state, ExecutionStatus::ERROR, err);
            continue;
        }

        const bool output_requested =
            (in_entry.entry_flags & ENTRY_FLAG_OUTPUT_REQUESTED) != 0u;
        if (!output_requested) {
            // INV-3: non-final prefill chunks do not sample or emit tokens.
            continue;
        }

        if (!er.sampled_token_id.has_value()) {
            const std::string err = "LAST backend returned no sampled token";
            (void)send_error_to_next_hop(
                item.session_id, in_entry.sequence_id, next_pos, next_stage_id, err, header.batch_id);
            finish_session(item.state, ExecutionStatus::ERROR, err);
            continue;
        }

        const int32_t token_id = *er.sampled_token_id;
        const bool is_final = (er.status == ExecutionStatus::STOP_EOS ||
                               er.status == ExecutionStatus::STOP_MAX_TOKENS);

        if (config_.on_token_event) {
            config_.on_token_event(item.session_id, next_pos, token_id, is_final, er.status);
        }

        if (is_final) {
            net::FrameEntryV2 stop_entry{};
            stop_entry.session_id = in_entry.session_id;
            stop_entry.turn_id = in_entry.turn_id;
            stop_entry.sequence_id = in_entry.sequence_id;
            stop_entry.sequence_pos = next_pos;
            stop_entry.token_count = 0u;
            stop_entry.token_index = 0u;
            stop_entry.phase = BatchPhaseV2::DECODE;
            stop_entry.status = status_to_stop_reason(er.status);
            stop_entry.payload_offset = 0u;
            stop_entry.payload_len = 0u;
            stopping_entries.push_back(stop_entry);

            finish_session(item.state, er.status, "");
        } else {
            const uint32_t offset = align_up_v2(static_cast<uint32_t>(continuing_payload.size()));
            continuing_payload.resize(static_cast<std::size_t>(offset) + 4u, 0u);
            detail::write_le_u32(continuing_payload.data() + offset,
                                 static_cast<uint32_t>(token_id));

            net::FrameEntryV2 tok_entry{};
            tok_entry.session_id = in_entry.session_id;
            tok_entry.turn_id = in_entry.turn_id;
            tok_entry.sequence_id = in_entry.sequence_id;
            tok_entry.sequence_pos = next_pos;
            tok_entry.token_count = 1u;
            tok_entry.token_index = next_pos;
            tok_entry.phase = BatchPhaseV2::DECODE;
            tok_entry.payload_offset = offset;
            tok_entry.payload_len = 4u;
            continuing_entries.push_back(tok_entry);
        }
    }

    if (!continuing_entries.empty()) {
        if (!send_v2_to_next_hop(FrameTypeV2::TOKEN_ID,
                                 continuing_entries,
                                 continuing_payload.data(),
                                 continuing_payload.size(),
                                 header.batch_id)) {
            return false;
        }
    }

    if (!stopping_entries.empty()) {
        if (!send_v2_to_next_hop(FrameTypeV2::DECODE_COMPLETE,
                                 stopping_entries,
                                 nullptr,
                                 0u,
                                 header.batch_id)) {
            return false;
        }
    }

    // §8.3: LAST sends CREDIT{batch_id} when it finishes computing a batch.
    if (!send_v2_to_next_hop(FrameTypeV2::CREDIT, {}, nullptr, 0u, header.batch_id)) {
        return false;
    }
    return true;
}

bool WorkerNode::handle_mtls_tokens_batch(const FrameHeaderV2& header,
                                          const std::vector<net::FrameEntryV2>& entries,
                                          const std::vector<uint8_t>& payload) {
    struct ParsedToken {
        uint64_t session_id = 0;
        std::array<uint8_t, 16> turn_id{};
        uint32_t sequence_id = 0;
        uint32_t sequence_pos = 0;
        int32_t token_id = 0;
    };

    std::vector<ParsedToken> parsed;
    parsed.reserve(entries.size());

    for (const net::FrameEntryV2& entry : entries) {
        if ((entry.entry_flags & ENTRY_FLAG_SKIPPED) != 0u) {
            continue;
        }
        const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
        if (entry.payload_len != 4u || offset > payload.size() || 4u > payload.size() - offset) {
            protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        ParsedToken pt{};
        pt.session_id = decode_uuid_to_u64(entry.session_id);
        pt.turn_id = entry.turn_id;
        pt.sequence_id = entry.sequence_id;
        pt.sequence_pos = entry.sequence_pos;
        pt.token_id = static_cast<int32_t>(detail::read_le_u32(payload.data() + offset));
        parsed.push_back(pt);
    }

    if (!config_.enable_continuous_batching) {
        for (const auto& pt : parsed) {
            if (!process_token(pt.session_id, pt.sequence_id, pt.sequence_pos, pt.token_id)) {
                return false;
            }
        }
        return true;
    }

    if (config_.role == StageRole::FIRST) {
        last_ring_activity_ms_.store(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count(),
            std::memory_order_release);
        for (const auto& pt : parsed) {
            auto state = get_or_create_session(
                pt.session_id, pt.sequence_id, config_.default_session_config, false);
            if (state) {
                std::lock_guard<std::mutex> lock(state->step_mutex);
                if (!state->finished) {
                    state->next_sequence_pos = pt.sequence_pos;
                }
            }
            notify_scheduler_decode_token(pt.session_id,
                                          pt.sequence_pos,
                                          pt.token_id,
                                          ExecutionStatus::OK,
                                          header.pipeline_generation_id,
                                          pt.turn_id);
        }
        scheduler_cv_.notify_all();
    }
    return true;
}

bool WorkerNode::handle_mtls_decode_complete_batch(const FrameHeaderV2& header,
                                                   const std::vector<net::FrameEntryV2>& entries) {
    last_ring_activity_ms_.store(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count(),
        std::memory_order_release);
    if (!config_.enable_continuous_batching) {
        for (const net::FrameEntryV2& entry : entries) {
            const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
            const ExecutionStatus status = stop_reason_to_status(entry.status);
            if (!process_terminal(session_id,
                                  entry.sequence_id,
                                  entry.sequence_pos,
                                  static_cast<uint16_t>(header.stage_index),
                                  status,
                                  /*error_msg=*/"",
                                  /*is_decode_complete=*/true,
                                  /*is_cancel=*/false,
                                  nullptr,
                                  nullptr)) {
                return false;
            }
        }
        return true;
    }

    std::vector<net::FrameEntryV2> forward_entries;
    std::vector<std::pair<std::shared_ptr<SessionState>, ExecutionStatus>> to_finish;
    forward_entries.reserve(entries.size());
    to_finish.reserve(entries.size());

    for (const net::FrameEntryV2& entry : entries) {
        const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
        const ExecutionStatus status = stop_reason_to_status(entry.status);

        if (config_.role == StageRole::FIRST) {
            notify_scheduler_decode_token(session_id,
                                          entry.sequence_pos,
                                          /*token_id=*/0,
                                          status,
                                          header.pipeline_generation_id,
                                          entry.turn_id);
        }

        auto state = get_or_create_session(
            session_id, entry.sequence_id, config_.default_session_config, false);
        const bool should_forward =
            has_next_endpoint() &&
            (config_.role == StageRole::MIDDLE ||
             (config_.role == StageRole::FIRST && state != nullptr));
        if (should_forward) {
            forward_entries.push_back(entry);
        }
        if (state) {
            to_finish.emplace_back(std::move(state), status);
        }
    }

    if (!forward_entries.empty()) {
        (void)send_v2_to_next_hop(
            FrameTypeV2::DECODE_COMPLETE, forward_entries, nullptr, 0u, header.batch_id);
    }

    for (auto& [state, status] : to_finish) {
        finish_session(state, status, "");
    }

    if (config_.role == StageRole::FIRST) {
        scheduler_cv_.notify_all();
    }
    return true;
}

bool WorkerNode::handle_mtls_error_batch(const FrameHeaderV2& header,
                                         const std::vector<net::FrameEntryV2>& entries,
                                         const std::vector<uint8_t>& payload) {
    for (const net::FrameEntryV2& entry : entries) {
        const uint64_t session_id = decode_uuid_to_u64(entry.session_id);
        std::string error_msg;
        const uint64_t offset = static_cast<uint64_t>(entry.payload_offset);
        const uint64_t len = static_cast<uint64_t>(entry.payload_len);
        if (len > 0u && offset <= payload.size() && len <= payload.size() - offset) {
            error_msg.assign(reinterpret_cast<const char*>(payload.data() + offset),
                             static_cast<std::size_t>(len));
        }
        if (error_msg.empty()) {
            error_msg = "remote session error";
        }
        if (config_.enable_continuous_batching && config_.role == StageRole::FIRST) {
            std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
            if (batch_scheduler_) {
                batch_scheduler_->evict_session(session_id);
            }
        }
        if (!process_terminal(session_id,
                              entry.sequence_id,
                              entry.sequence_pos,
                              static_cast<uint16_t>(header.stage_index),
                              ExecutionStatus::ERROR,
                              error_msg,
                              /*is_decode_complete=*/false,
                              /*is_cancel=*/false,
                              nullptr,
                              nullptr)) {
            return false;
        }
    }
    if (config_.enable_continuous_batching && config_.role == StageRole::FIRST) {
        scheduler_cv_.notify_all();
    }
    return true;
}

void WorkerNode::notify_scheduler_decode_token(uint64_t session_id,
                                               uint32_t sequence_pos,
                                               int32_t token_id,
                                               ExecutionStatus status,
                                               uint64_t pipeline_generation_id,
                                               std::array<uint8_t, 16> turn_id) {
    std::lock_guard<std::mutex> lock(batch_scheduler_mutex_);
    if (batch_scheduler_) {
        batch_scheduler_->on_decode_token(
            session_id, sequence_pos, token_id, status, pipeline_generation_id, turn_id);
    }
}

bool WorkerNode::handle_activation_frame(const FrameHeader& header,
                                         const std::vector<uint8_t>& payload) {
    Tensor activation{};
    activation.data_type = header.data_type;
    activation.dims = header.dims;
    activation.data = payload;
    return process_activation(header.session_id,
                              header.sequence_id,
                              header.sequence_pos,
                              header.stage_id,
                              header.tensor_id,
                              std::move(activation));
}

bool WorkerNode::handle_token_frame(const FrameHeader& header,
                                    const std::vector<uint8_t>& payload) {
    int32_t token_id = 0;
    if (!decode_token_payload(payload, token_id)) {
        return true;
    }
    return process_token(header.session_id, header.sequence_id, header.sequence_pos, token_id);
}

bool WorkerNode::handle_terminal_frame(const FrameHeader& header,
                                       const std::vector<uint8_t>& payload) {
    ExecutionStatus status = ExecutionStatus::OK;
    std::string error_msg;
    bool is_decode_complete = false;
    bool is_cancel = false;

    if (header.message_type == MessageType::DECODE_COMPLETE) {
        status = stop_reason_to_status(header.tensor_id);
        is_decode_complete = true;
    } else if (header.message_type == MessageType::SESSION_ERROR) {
        status = ExecutionStatus::ERROR;
        if (!decode_session_error_payload(payload, error_msg)) {
            error_msg = "remote session error";
        }
    } else if (header.message_type == MessageType::CANCEL) {
        status = ExecutionStatus::ERROR;
        error_msg = "session cancelled";
        is_cancel = true;
    }

    return process_terminal(header.session_id,
                            header.sequence_id,
                            header.sequence_pos,
                            header.stage_id,
                            status,
                            error_msg,
                            is_decode_complete,
                            is_cancel,
                            &header,
                            &payload);
}

bool WorkerNode::process_activation(uint64_t session_id,
                                    uint32_t sequence_id,
                                    uint32_t sequence_pos,
                                    uint16_t stage_id,
                                    uint16_t tensor_id,
                                    Tensor activation_tensor) {
    if (config_.role != StageRole::MIDDLE && config_.role != StageRole::LAST) {
        return true;
    }

    auto state = get_or_create_session(session_id,
                                       sequence_id,
                                       config_.default_session_config,
                                       /*create_if_missing=*/true);
    if (!state) {
        return true;
    }

    ExecutionResult result;
    uint32_t out_next_pos = 0u;
    bool was_prefill = false;

    {
        std::lock_guard<std::mutex> lock(state->step_mutex);
        if (state->finished) {
            return true;
        }

        if (!state->kv_allocated) {
            if (!backend_->allocate_kv_cache(state->session_id_str, state->config)) {
                const std::string err = "allocate_kv_cache failed";
                send_error_to_next_hop(session_id, sequence_id, sequence_pos,
                                       static_cast<uint16_t>(stage_id + 1u), err);
                finish_session(state, ExecutionStatus::ERROR, err);
                return true;
            }
            state->kv_allocated = true;
        }

        const uint32_t dims1 = activation_tensor.dims[1];
        ExecutionRequest req{};
        req.session_id = state->session_id_str;
        req.sequence_pos = sequence_pos;
        req.payload = std::move(activation_tensor);

        if (sequence_pos == 0u && !state->prefill_done) {
            was_prefill = true;
            result = backend_->run_prefill(req);
            state->prefill_done = true;
            const uint32_t prompt_len = (dims1 > 0u) ? dims1 : 1u;
            state->next_sequence_pos = prompt_len;
        } else {
            result = backend_->run_decode_step(req);
            state->next_sequence_pos = sequence_pos + 1u;
        }
        out_next_pos = state->next_sequence_pos;
    }

    const uint16_t next_stage_id = static_cast<uint16_t>(stage_id + 1u);

    if (result.status == ExecutionStatus::ERROR) {
        const std::string err = result.error_message.empty()
                                    ? (was_prefill ? "prefill execution failed" : "decode execution failed")
                                    : result.error_message;
        send_error_to_next_hop(session_id, sequence_id, sequence_pos, next_stage_id, err);
        finish_session(state, ExecutionStatus::ERROR, err);
        return true;
    }

    if (config_.role == StageRole::MIDDLE) {
        if (!result.output_activation.has_value()) {
            const std::string err = "MIDDLE backend produced no activation";
            send_error_to_next_hop(session_id, sequence_id, sequence_pos, next_stage_id, err);
            finish_session(state, ExecutionStatus::ERROR, err);
            return true;
        }

        const BatchPhaseV2 out_phase = was_prefill ? BatchPhaseV2::PREFILL : BatchPhaseV2::DECODE;
        if (!send_activation_to_next_hop(session_id,
                                        sequence_id,
                                        sequence_pos,
                                        next_stage_id,
                                        tensor_id,
                                        out_phase,
                                        *result.output_activation)) {
            finish_session(state, ExecutionStatus::ERROR, "MIDDLE failed forwarding activation");
            return false;
        }
        return true;
    }

    // StageRole::LAST
    if (!result.sampled_token_id.has_value()) {
        const std::string err = "LAST backend returned no sampled token";
        send_error_to_next_hop(session_id, sequence_id, out_next_pos, next_stage_id, err);
        finish_session(state, ExecutionStatus::ERROR, err);
        return true;
    }

    const int32_t token_id = *result.sampled_token_id;
    const bool is_final = (result.status == ExecutionStatus::STOP_EOS ||
                           result.status == ExecutionStatus::STOP_MAX_TOKENS);

    if (config_.on_token_event) {
        config_.on_token_event(session_id, out_next_pos, token_id, is_final, result.status);
    }

    if (is_final) {
        send_decode_complete_to_next_hop(session_id,
                                         sequence_id,
                                         out_next_pos,
                                         next_stage_id,
                                         result.status);
        finish_session(state, result.status, "");
        return true;
    }

    if (!send_token_to_next_hop(session_id, sequence_id, out_next_pos, next_stage_id, token_id)) {
        finish_session(state, ExecutionStatus::ERROR, "LAST failed sending TOKEN_ID to FIRST");
        return false;
    }
    return true;
}

bool WorkerNode::process_token(uint64_t session_id,
                               uint32_t sequence_id,
                               uint32_t sequence_pos,
                               int32_t token_id) {
    if (config_.role != StageRole::FIRST) {
        return true;
    }

    auto state = get_or_create_session(session_id,
                                       sequence_id,
                                       config_.default_session_config,
                                       /*create_if_missing=*/false);
    if (!state) {
        return true;
    }

    ExecutionResult result;
    {
        std::lock_guard<std::mutex> lock(state->step_mutex);
        if (state->finished || !state->kv_allocated) {
            return true;
        }

        ExecutionRequest req{};
        req.session_id = state->session_id_str;
        req.sequence_pos = sequence_pos;
        req.payload = make_single_token_tensor(token_id);

        result = backend_->run_decode_step(req);
        state->next_sequence_pos = sequence_pos + 1u;
    }

    if (result.status == ExecutionStatus::ERROR || !result.output_activation.has_value()) {
        const std::string err = result.error_message.empty()
                                    ? "FIRST decode step failed"
                                    : result.error_message;
        send_error_to_next_hop(session_id, sequence_id, sequence_pos, /*stage_id=*/0u, err);
        finish_session(state, ExecutionStatus::ERROR, err);
        return true;
    }

    if (!send_activation_to_next_hop(session_id,
                                    sequence_id,
                                    sequence_pos,
                                    /*stage_id=*/0u,
                                    /*tensor_id=*/0u,
                                    BatchPhaseV2::DECODE,
                                    *result.output_activation)) {
        finish_session(state, ExecutionStatus::ERROR, "FIRST failed forwarding decode activation");
        return false;
    }
    return true;
}

bool WorkerNode::process_terminal(uint64_t session_id,
                                  uint32_t sequence_id,
                                  uint32_t sequence_pos,
                                  uint16_t stage_id,
                                  ExecutionStatus status,
                                  const std::string& error_msg,
                                  bool is_decode_complete,
                                  bool /*is_cancel*/,
                                  const FrameHeader* raw_v1_header,
                                  const std::vector<uint8_t>* raw_v1_payload) {
    auto state = get_or_create_session(session_id,
                                       sequence_id,
                                       config_.default_session_config,
                                       /*create_if_missing=*/false);

    if (config_.security_mode == DataPlaneSecurityMode::LOCAL_LOOPBACK) {
        if (config_.role == StageRole::MIDDLE &&
            has_next_endpoint() &&
            raw_v1_header != nullptr &&
            raw_v1_payload != nullptr) {
            FrameHeader fwd = *raw_v1_header;
            fwd.stage_id = static_cast<uint16_t>(stage_id + 1u);
            const std::vector<uint8_t> frame = encode_frame_bytes(fwd, *raw_v1_payload);
            (void)send_raw_to_next_hop(frame);
        }
    } else {
        const bool should_forward =
            has_next_endpoint() &&
            (config_.role == StageRole::MIDDLE ||
             (config_.role == StageRole::FIRST && is_decode_complete && state != nullptr));
        if (should_forward) {
            if (is_decode_complete) {
                (void)send_decode_complete_to_next_hop(
                    session_id, sequence_id, sequence_pos, stage_id, status);
            } else {
                (void)send_error_to_next_hop(
                    session_id, sequence_id, sequence_pos, stage_id, error_msg);
            }
        }
    }

    if (state) {
        finish_session(state, status, error_msg);
    }
    return true;
}

std::shared_ptr<WorkerNode::SessionState> WorkerNode::get_or_create_session(
    uint64_t session_id,
    uint32_t sequence_id,
    const SessionConfig& config,
    bool create_if_missing) {
    std::lock_guard<std::mutex> lock(sessions_mutex_);
    auto it = sessions_.find(session_id);
    if (it != sessions_.end()) {
        return it->second;
    }
    if (!create_if_missing) {
        return nullptr;
    }
    auto state = std::make_shared<SessionState>();
    state->session_id = session_id;
    state->session_id_str = std::to_string(session_id);
    state->sequence_id = sequence_id;
    state->config = config;
    sessions_.emplace(session_id, state);
    return state;
}

void WorkerNode::finish_session(const std::shared_ptr<SessionState>& state,
                                ExecutionStatus status,
                                const std::string& error) {
    if (!state) {
        return;
    }

    bool should_notify = false;
    {
        std::lock_guard<std::mutex> lock(state->step_mutex);
        if (!state->finished) {
            state->finished = true;
            should_notify = true;
            if (state->kv_allocated && backend_) {
                backend_->evict_session(state->session_id_str);
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(sessions_mutex_);
        auto it = sessions_.find(state->session_id);
        if (it != sessions_.end() && it->second == state) {
            sessions_.erase(it);
        }
    }

    if (should_notify && config_.on_session_finished) {
        config_.on_session_finished(state->session_id, status, error);
    }
}

bool WorkerNode::ensure_next_hop_connected_locked() {
    if (config_.security_mode != DataPlaneSecurityMode::LOCAL_LOOPBACK) {
        return false;
    }
    if (next_hop_socket_.valid()) {
        return true;
    }
    if (config_.next_host.empty() || config_.next_port == 0u || !is_loopback_host(config_.next_host)) {
        return false;
    }

    for (int attempt = 0; attempt < kNextHopMaxRetries; ++attempt) {
        if (!running_.load(std::memory_order_acquire)) {
            return false;
        }
        net::TcpSocket sock = net::TcpClient::connect(config_.next_host,
                                                      config_.next_port,
                                                      config_.socket_timeout_ms,
                                                      /*max_retries=*/0,
                                                      /*retry_delay_ms=*/0u);
        if (sock.valid()) {
            next_hop_socket_ = std::move(sock);
            return true;
        }
        if (attempt + 1 < kNextHopMaxRetries) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kNextHopRetryDelayMs));
        }
    }
    return false;
}

bool WorkerNode::ensure_next_hop_mtls_connected_locked() {
    if (next_hop_mtls_socket_ && next_hop_mtls_socket_->valid()) {
        return true;
    }
    if (config_.next_host.empty() || config_.next_port == 0u) {
        return false;
    }

    std::shared_ptr<net::MtlsContext> cli_ctx;
    {
        std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
        if (!client_mtls_ctx_ || !client_mtls_ctx_->valid()) {
            auto ctx = std::make_shared<net::MtlsContext>();
            std::string tls_err;
            if (!net::MtlsContext::create(
                    net::MtlsRole::CLIENT, resolve_client_tls_config(config_.mtls), *ctx, tls_err)) {
                return false;
            }
            client_mtls_ctx_ = std::move(ctx);
        }
        cli_ctx = client_mtls_ctx_;
    }

    for (int attempt = 0; attempt < kNextHopMaxRetries; ++attempt) {
        if (!running_.load(std::memory_order_acquire)) {
            return false;
        }
        net::TcpSocket sock = net::TcpClient::connect(config_.next_host,
                                                      config_.next_port,
                                                      config_.socket_timeout_ms,
                                                      /*max_retries=*/0,
                                                      /*retry_delay_ms=*/0u);
        if (sock.valid()) {
            sock.set_nodelay(true);
            sock.set_timeouts(config_.socket_timeout_ms, config_.socket_timeout_ms);

            auto mtls_sock = std::make_shared<net::MtlsSocket>(std::move(sock), *cli_ctx);
            std::string err;
            if (!mtls_sock->handshake(err)) {
                mtls_sock->close();
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }

            FrameHeaderV2 hello{};
            hello.frame_type = FrameTypeV2::HELLO;
            hello.pipeline_id = config_.mtls.pipeline_id;
            hello.pipeline_generation_id = pipeline_generation_id_.load(std::memory_order_acquire);
            hello.batch_id = next_batch_id_++;
            hello.stage_index = config_.mtls.stage_index;
            hello.dtype = WireDtypeV2::F32;
            hello.link_seq = 1u;

            if (!mtls_sock->send_frame_v2(hello, {}, nullptr, 0u, err)) {
                mtls_sock->close();
                protocol_errors_.fetch_add(1u, std::memory_order_relaxed);
                return false;
            }

            next_hop_mtls_ctx_ = std::move(cli_ctx);
            next_hop_mtls_socket_ = std::move(mtls_sock);
            next_hop_link_seq_ = 2u;
            return true;
        }
        if (attempt + 1 < kNextHopMaxRetries) {
            std::this_thread::sleep_for(std::chrono::milliseconds(kNextHopRetryDelayMs));
        }
    }
    return false;
}

bool WorkerNode::has_next_endpoint() {
    std::lock_guard<std::mutex> lock(next_hop_mutex_);
    return !config_.next_host.empty() && config_.next_port != 0u;
}

bool WorkerNode::send_raw_to_next_hop(const std::vector<uint8_t>& frame) {
    std::lock_guard<std::mutex> lock(next_hop_mutex_);
    if (!ensure_next_hop_connected_locked()) {
        return false;
    }
    if (!next_hop_socket_.send_all(frame.data(), frame.size())) {
        next_hop_socket_.close();
        return false;
    }
    return true;
}

bool WorkerNode::send_v2_to_next_hop(FrameTypeV2 frame_type,
                                     const std::vector<net::FrameEntryV2>& entries,
                                     const uint8_t* payload,
                                     std::size_t payload_size,
                                     std::optional<uint64_t> explicit_batch_id) {
    std::lock_guard<std::mutex> lock(next_hop_mutex_);
    if (!ensure_next_hop_mtls_connected_locked()) {
        return false;
    }

    FrameHeaderV2 header{};
    header.frame_type = frame_type;
    header.pipeline_id = config_.mtls.pipeline_id;
    header.pipeline_generation_id = pipeline_generation_id_.load(std::memory_order_acquire);
    header.batch_id = explicit_batch_id.has_value() ? *explicit_batch_id : next_batch_id_++;
    header.stage_index = config_.mtls.stage_index;
    header.dtype = WireDtypeV2::F32;
    header.link_seq = next_hop_link_seq_++;

    std::string err;
    if (!next_hop_mtls_socket_->send_frame_v2(header, entries, payload, payload_size, err)) {
        next_hop_mtls_socket_->close();
        next_hop_mtls_socket_.reset();
        next_hop_mtls_ctx_.reset();
        next_hop_link_seq_ = 1u;
        return false;
    }
    return true;
}

bool WorkerNode::send_activation_to_next_hop(uint64_t session_id,
                                             uint32_t sequence_id,
                                             uint32_t sequence_pos,
                                             uint16_t stage_id,
                                             uint16_t tensor_id,
                                             BatchPhaseV2 phase,
                                             const Tensor& activation) {
    if (config_.security_mode == DataPlaneSecurityMode::LOCAL_LOOPBACK) {
        const std::vector<uint8_t> frame = encode_activation_frame(
            session_id, sequence_id, sequence_pos, stage_id, tensor_id, activation);
        return send_raw_to_next_hop(frame);
    }

    net::FrameEntryV2 entry{};
    entry.session_id = encode_u64_to_uuid(session_id);
    entry.sequence_id = sequence_id;
    entry.sequence_pos = sequence_pos;
    entry.token_count = (activation.dims[1] > 0u) ? activation.dims[1] : 1u;
    entry.token_index = 0u;
    entry.phase = phase;
    entry.entry_flags = ENTRY_FLAG_OUTPUT_REQUESTED;
    entry.payload_offset = 0u;
    entry.payload_len = static_cast<uint32_t>(activation.data.size());

    return send_v2_to_next_hop(FrameTypeV2::ACTIVATIONS,
                               {entry},
                               activation.data.data(),
                               activation.data.size());
}

bool WorkerNode::send_token_to_next_hop(uint64_t session_id,
                                        uint32_t sequence_id,
                                        uint32_t sequence_pos,
                                        uint16_t stage_id,
                                        int32_t token_id) {
    if (config_.security_mode == DataPlaneSecurityMode::LOCAL_LOOPBACK) {
        const std::vector<uint8_t> token_frame =
            encode_token_frame(session_id, sequence_id, sequence_pos, stage_id, token_id);
        return send_raw_to_next_hop(token_frame);
    }

    std::array<uint8_t, 4> token_bytes{};
    detail::write_le_u32(token_bytes.data(), static_cast<uint32_t>(token_id));

    net::FrameEntryV2 entry{};
    entry.session_id = encode_u64_to_uuid(session_id);
    entry.sequence_id = sequence_id;
    entry.sequence_pos = sequence_pos;
    entry.token_count = 1u;
    entry.token_index = sequence_pos;
    entry.phase = BatchPhaseV2::DECODE;
    entry.payload_offset = 0u;
    entry.payload_len = 4u;

    return send_v2_to_next_hop(FrameTypeV2::TOKEN_ID,
                               {entry},
                               token_bytes.data(),
                               token_bytes.size());
}

bool WorkerNode::send_error_to_next_hop(uint64_t session_id,
                                        uint32_t sequence_id,
                                        uint32_t sequence_pos,
                                        uint16_t stage_id,
                                        const std::string& error_message,
                                        std::optional<uint64_t> explicit_batch_id) {
    if (!has_next_endpoint()) {
        return false;
    }

    const std::size_t msg_len = std::min<std::size_t>(error_message.size(),
                                                      static_cast<std::size_t>(kMaxSessionErrorBytes));
    std::vector<uint8_t> payload(error_message.begin(),
                                 error_message.begin() + static_cast<std::ptrdiff_t>(msg_len));

    if (config_.security_mode == DataPlaneSecurityMode::LOCAL_LOOPBACK) {
        FrameHeader header{};
        header.magic = kWireMagic;
        header.version = kWireVersion;
        header.message_type = MessageType::SESSION_ERROR;
        header.session_id = session_id;
        header.sequence_id = sequence_id;
        header.sequence_pos = sequence_pos;
        header.stage_id = stage_id;
        header.tensor_id = 0u;
        // wire_protocol::validate_header requires a valid DataType when payload_length > 0.
        header.data_type = payload.empty() ? static_cast<DataType>(0u) : DataType::INT32;
        header.dims = {static_cast<uint32_t>(payload.size()), 1u, 1u, 1u};
        header.payload_length = static_cast<uint64_t>(payload.size());

        return send_raw_to_next_hop(encode_frame_bytes(header, payload));
    }

    net::FrameEntryV2 entry{};
    entry.session_id = encode_u64_to_uuid(session_id);
    entry.sequence_id = sequence_id;
    entry.sequence_pos = sequence_pos;
    entry.token_count = 0u;
    entry.token_index = 0u;
    entry.phase = BatchPhaseV2::DECODE;
    entry.status = status_to_stop_reason(ExecutionStatus::ERROR);
    entry.payload_offset = 0u;
    entry.payload_len = static_cast<uint32_t>(payload.size());

    return send_v2_to_next_hop(FrameTypeV2::ERROR,
                               {entry},
                               payload.empty() ? nullptr : payload.data(),
                               payload.size(),
                               explicit_batch_id);
}

bool WorkerNode::send_decode_complete_to_next_hop(uint64_t session_id,
                                                  uint32_t sequence_id,
                                                  uint32_t sequence_pos,
                                                  uint16_t stage_id,
                                                  ExecutionStatus status) {
    if (!has_next_endpoint()) {
        return false;
    }

    if (config_.security_mode == DataPlaneSecurityMode::LOCAL_LOOPBACK) {
        std::vector<uint8_t> frame = encode_decode_complete_frame(session_id,
                                                                  sequence_id,
                                                                  sequence_pos,
                                                                  stage_id);
        // Offset 26 is tensor_id (stop reason code per PROTOCOLS.md).
        detail::write_le_u16(frame.data() + 26, status_to_stop_reason(status));
        return send_raw_to_next_hop(frame);
    }

    net::FrameEntryV2 entry{};
    entry.session_id = encode_u64_to_uuid(session_id);
    entry.sequence_id = sequence_id;
    entry.sequence_pos = sequence_pos;
    entry.token_count = 0u;
    entry.token_index = 0u;
    entry.phase = BatchPhaseV2::DECODE;
    entry.status = status_to_stop_reason(status);
    entry.payload_offset = 0u;
    entry.payload_len = 0u;

    return send_v2_to_next_hop(FrameTypeV2::DECODE_COMPLETE, {entry}, nullptr, 0u);
}

void WorkerNode::rebuild_revoked_serials_locked() {
    normalized_revoked_serials_.clear();
    for (const auto& s : config_.mtls.server_tls.revoked_serials_hex) {
        const std::string norm = normalize_serial_hex_local(s);
        if (!norm.empty()) {
            normalized_revoked_serials_.insert(norm);
        }
    }
    for (const auto& s : config_.mtls.client_tls.revoked_serials_hex) {
        const std::string norm = normalize_serial_hex_local(s);
        if (!norm.empty()) {
            normalized_revoked_serials_.insert(norm);
        }
    }
}

bool WorkerNode::is_peer_serial_revoked(const std::string& peer_serial_hex) const {
    const std::string norm = normalize_serial_hex_local(peer_serial_hex);
    if (norm.empty()) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mtls_ctx_mutex_);
    return normalized_revoked_serials_.find(norm) != normalized_revoked_serials_.end();
}

bool WorkerNode::pack_v2_activations(std::vector<net::FrameEntryV2>& entries,
                                     const std::vector<const Tensor*>& activations,
                                     std::vector<uint8_t>& out_payload) {
    out_payload.clear();
    if (entries.size() != activations.size()) {
        return false;
    }

    uint64_t cursor = 0u;
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const Tensor* t = activations[i];
        if (t == nullptr) {
            return false;
        }
        const uint64_t len = static_cast<uint64_t>(t->data.size());
        if (cursor > std::numeric_limits<uint32_t>::max() ||
            len > std::numeric_limits<uint32_t>::max() - cursor) {
            return false;
        }
        entries[i].payload_offset = static_cast<uint32_t>(cursor);
        entries[i].payload_len = static_cast<uint32_t>(len);
        const uint64_t end = cursor + len;
        if (end > std::numeric_limits<uint32_t>::max() -
                      static_cast<uint64_t>(kWireV2PayloadAlignment - 1u)) {
            return false;
        }
        cursor = static_cast<uint64_t>(align_up_v2(static_cast<uint32_t>(end)));
    }

    out_payload.assign(static_cast<std::size_t>(cursor), 0u);
    for (std::size_t i = 0; i < entries.size(); ++i) {
        const Tensor* t = activations[i];
        if (!t->data.empty()) {
            std::copy(t->data.begin(),
                      t->data.end(),
                      out_payload.begin() + static_cast<std::ptrdiff_t>(entries[i].payload_offset));
        }
    }
    return true;
}

Tensor WorkerNode::make_prompt_token_tensor(const std::vector<int32_t>& prompt_tokens) {
    Tensor tensor{};
    tensor.data_type = DataType::INT32;
    tensor.dims = {1u, static_cast<uint32_t>(prompt_tokens.size()), 1u, 1u};
    tensor.data.resize(prompt_tokens.size() * 4u);
    for (std::size_t i = 0; i < prompt_tokens.size(); ++i) {
        detail::write_le_u32(tensor.data.data() + i * 4u,
                             static_cast<uint32_t>(prompt_tokens[i]));
    }
    return tensor;
}

Tensor WorkerNode::make_single_token_tensor(int32_t token_id) {
    Tensor tensor{};
    tensor.data_type = DataType::INT32;
    tensor.dims = {1u, 1u, 1u, 1u};
    tensor.data.resize(4u);
    detail::write_le_u32(tensor.data.data(), static_cast<uint32_t>(token_id));
    return tensor;
}

bool WorkerNode::decode_session_error_payload(const std::vector<uint8_t>& payload,
                                              std::string& out_error) {
    if (payload.empty()) {
        out_error.clear();
        return false;
    }
    out_error.assign(reinterpret_cast<const char*>(payload.data()), payload.size());
    return true;
}

ExecutionStatus WorkerNode::stop_reason_to_status(uint16_t reason) noexcept {
    switch (reason) {
        case 1u:
            return ExecutionStatus::STOP_EOS;
        case 2u:
            return ExecutionStatus::STOP_MAX_TOKENS;
        case 3u:
            return ExecutionStatus::ERROR;
        default:
            return ExecutionStatus::OK;
    }
}

} // namespace gpumesh
