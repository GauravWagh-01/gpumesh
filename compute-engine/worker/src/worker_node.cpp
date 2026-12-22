#include "gpumesh/worker_node.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <utility>

#include "gpumesh/peer_auth.hpp"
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

} // namespace

WorkerNode::WorkerNode(WorkerNodeConfig config, std::shared_ptr<IComputeBackend> backend)
    : config_(std::move(config)), backend_(std::move(backend)) {}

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

    running_.store(true, std::memory_order_release);

    if (config_.role != StageRole::SINGLE) {
        accept_thread_ = std::thread(&WorkerNode::accept_loop, this);
    }

    return true;
}

uint16_t WorkerNode::bound_port() const noexcept {
    return bound_port_.load(std::memory_order_acquire);
}

void WorkerNode::set_next_endpoint(std::string host, uint16_t port) {
    std::lock_guard<std::mutex> lock(next_hop_mutex_);
    if (config_.next_host != host || config_.next_port != port) {
        next_hop_socket_.close();
        config_.next_host = std::move(host);
        config_.next_port = port;
    }
}

void WorkerNode::stop() {
    if (!running_.exchange(false, std::memory_order_acq_rel)) {
        return;
    }

    server_.close();
    bound_port_.store(0u, std::memory_order_release);

    {
        std::lock_guard<std::mutex> lock(next_hop_mutex_);
        next_hop_socket_.close();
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

    const std::vector<uint8_t> frame = encode_activation_frame(
        session_id,
        state->sequence_id,
        /*sequence_pos=*/0u,
        /*stage_id=*/0u,
        /*tensor_id=*/0u,
        *prefill_result.output_activation);

    if (!send_raw_to_next_hop(frame)) {
        finish_session(state, ExecutionStatus::ERROR, "failed to send prefill activation to next hop");
        return false;
    }

    return true;
}

void WorkerNode::accept_loop() {
    while (running_.load(std::memory_order_acquire)) {
        net::TcpSocket accepted = server_.accept_one(kAcceptPollTimeoutMs);
        if (!accepted.valid()) {
            continue;
        }
        accepted.set_nodelay(true);
        accepted.set_timeouts(config_.socket_timeout_ms, config_.socket_timeout_ms);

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
    if (!config_.peer_auth_secret.empty()) {
        std::string auth_err;
        if (!net::perform_server_auth_handshake(*socket, config_.peer_auth_secret, auth_err)) {
            socket->close();
            return;
        }
    }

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

bool WorkerNode::handle_activation_frame(const FrameHeader& header,
                                         const std::vector<uint8_t>& payload) {
    if (config_.role != StageRole::MIDDLE && config_.role != StageRole::LAST) {
        return true;
    }

    auto state = get_or_create_session(header.session_id,
                                       header.sequence_id,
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
                send_error_to_next_hop(header.session_id, header.sequence_id, header.sequence_pos,
                                       static_cast<uint16_t>(header.stage_id + 1u), err);
                finish_session(state, ExecutionStatus::ERROR, err);
                return true;
            }
            state->kv_allocated = true;
        }

        ExecutionRequest req{};
        req.session_id = state->session_id_str;
        req.sequence_pos = header.sequence_pos;
        req.payload.data_type = header.data_type;
        req.payload.dims = header.dims;
        req.payload.data = payload;

        if (header.sequence_pos == 0u && !state->prefill_done) {
            was_prefill = true;
            result = backend_->run_prefill(req);
            state->prefill_done = true;
            const uint32_t prompt_len = (header.dims[1] > 0u) ? header.dims[1] : 1u;
            state->next_sequence_pos = prompt_len;
        } else {
            result = backend_->run_decode_step(req);
            state->next_sequence_pos = header.sequence_pos + 1u;
        }
        out_next_pos = state->next_sequence_pos;
    }

    const uint16_t next_stage_id = static_cast<uint16_t>(header.stage_id + 1u);

    if (result.status == ExecutionStatus::ERROR) {
        const std::string err = result.error_message.empty()
                                    ? (was_prefill ? "prefill execution failed" : "decode execution failed")
                                    : result.error_message;
        send_error_to_next_hop(header.session_id, header.sequence_id, header.sequence_pos,
                               next_stage_id, err);
        finish_session(state, ExecutionStatus::ERROR, err);
        return true;
    }

    if (config_.role == StageRole::MIDDLE) {
        if (!result.output_activation.has_value()) {
            const std::string err = "MIDDLE backend produced no activation";
            send_error_to_next_hop(header.session_id, header.sequence_id, header.sequence_pos,
                                   next_stage_id, err);
            finish_session(state, ExecutionStatus::ERROR, err);
            return true;
        }

        const std::vector<uint8_t> out_frame = encode_activation_frame(
            header.session_id,
            header.sequence_id,
            header.sequence_pos,
            next_stage_id,
            header.tensor_id,
            *result.output_activation);

        if (!send_raw_to_next_hop(out_frame)) {
            finish_session(state, ExecutionStatus::ERROR, "MIDDLE failed forwarding activation");
            return false;
        }
        return true;
    }

    // StageRole::LAST
    if (!result.sampled_token_id.has_value()) {
        const std::string err = "LAST backend returned no sampled token";
        send_error_to_next_hop(header.session_id, header.sequence_id, out_next_pos,
                               next_stage_id, err);
        finish_session(state, ExecutionStatus::ERROR, err);
        return true;
    }

    const int32_t token_id = *result.sampled_token_id;
    const bool is_final = (result.status == ExecutionStatus::STOP_EOS ||
                           result.status == ExecutionStatus::STOP_MAX_TOKENS);

    if (config_.on_token_event) {
        config_.on_token_event(header.session_id, out_next_pos, token_id, is_final, result.status);
    }

    if (is_final) {
        send_decode_complete_to_next_hop(header.session_id,
                                         header.sequence_id,
                                         out_next_pos,
                                         next_stage_id,
                                         result.status);
        finish_session(state, result.status, "");
        return true;
    }

    const std::vector<uint8_t> token_frame = encode_token_frame(
        header.session_id,
        header.sequence_id,
        out_next_pos,
        next_stage_id,
        token_id);

    if (!send_raw_to_next_hop(token_frame)) {
        finish_session(state, ExecutionStatus::ERROR, "LAST failed sending TOKEN_ID to FIRST");
        return false;
    }
    return true;
}

bool WorkerNode::handle_token_frame(const FrameHeader& header,
                                    const std::vector<uint8_t>& payload) {
    if (config_.role != StageRole::FIRST) {
        return true;
    }

    int32_t token_id = 0;
    if (!decode_token_payload(payload, token_id)) {
        return true;
    }

    auto state = get_or_create_session(header.session_id,
                                       header.sequence_id,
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
        req.sequence_pos = header.sequence_pos;
        req.payload = make_single_token_tensor(token_id);

        result = backend_->run_decode_step(req);
        state->next_sequence_pos = header.sequence_pos + 1u;
    }

    if (result.status == ExecutionStatus::ERROR || !result.output_activation.has_value()) {
        const std::string err = result.error_message.empty()
                                    ? "FIRST decode step failed"
                                    : result.error_message;
        send_error_to_next_hop(header.session_id, header.sequence_id, header.sequence_pos,
                               /*stage_id=*/0u, err);
        finish_session(state, ExecutionStatus::ERROR, err);
        return true;
    }

    const std::vector<uint8_t> out_frame = encode_activation_frame(
        header.session_id,
        header.sequence_id,
        header.sequence_pos,
        /*stage_id=*/0u,
        /*tensor_id=*/0u,
        *result.output_activation);

    if (!send_raw_to_next_hop(out_frame)) {
        finish_session(state, ExecutionStatus::ERROR, "FIRST failed forwarding decode activation");
        return false;
    }
    return true;
}

bool WorkerNode::handle_terminal_frame(const FrameHeader& header,
                                       const std::vector<uint8_t>& payload) {
    auto state = get_or_create_session(header.session_id,
                                       header.sequence_id,
                                       config_.default_session_config,
                                       /*create_if_missing=*/false);

    if (config_.role == StageRole::MIDDLE && has_next_endpoint()) {
        FrameHeader fwd = header;
        fwd.stage_id = static_cast<uint16_t>(header.stage_id + 1u);
        const std::vector<uint8_t> frame = encode_frame_bytes(fwd, payload);
        (void)send_raw_to_next_hop(frame);
    }

    ExecutionStatus status = ExecutionStatus::OK;
    std::string error_msg;

    if (header.message_type == MessageType::DECODE_COMPLETE) {
        status = stop_reason_to_status(header.tensor_id);
    } else if (header.message_type == MessageType::SESSION_ERROR) {
        status = ExecutionStatus::ERROR;
        if (!decode_session_error_payload(payload, error_msg)) {
            error_msg = "remote session error";
        }
    } else if (header.message_type == MessageType::CANCEL) {
        status = ExecutionStatus::ERROR;
        error_msg = "session cancelled";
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
    if (next_hop_socket_.valid()) {
        return true;
    }
    if (config_.next_host.empty() || config_.next_port == 0u) {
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
            if (!config_.peer_auth_secret.empty()) {
                std::string auth_err;
                if (!net::perform_client_auth_handshake(sock, config_.peer_auth_secret, auth_err)) {
                    sock.close();
                    return false;
                }
            }
            next_hop_socket_ = std::move(sock);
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

bool WorkerNode::send_error_to_next_hop(uint64_t session_id,
                                        uint32_t sequence_id,
                                        uint32_t sequence_pos,
                                        uint16_t stage_id,
                                        const std::string& error_message) {
    if (!has_next_endpoint()) {
        return false;
    }

    const std::size_t msg_len = std::min<std::size_t>(error_message.size(),
                                                      static_cast<std::size_t>(kMaxSessionErrorBytes));
    std::vector<uint8_t> payload(error_message.begin(),
                                 error_message.begin() + static_cast<std::ptrdiff_t>(msg_len));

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

bool WorkerNode::send_decode_complete_to_next_hop(uint64_t session_id,
                                                  uint32_t sequence_id,
                                                  uint32_t sequence_pos,
                                                  uint16_t stage_id,
                                                  ExecutionStatus status) {
    if (!has_next_endpoint()) {
        return false;
    }

    std::vector<uint8_t> frame = encode_decode_complete_frame(session_id,
                                                              sequence_id,
                                                              sequence_pos,
                                                              stage_id);
    // Offset 26 is tensor_id (stop reason code per PROTOCOLS.md).
    detail::write_le_u16(frame.data() + 26, status_to_stop_reason(status));
    return send_raw_to_next_hop(frame);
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
