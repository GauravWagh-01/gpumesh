#include "gpumesh/daemon_command_dispatcher.hpp"

#include <chrono>
#include <optional>
#include <utility>
#include <variant>

namespace gpumesh::daemon {

namespace {

[[nodiscard]] uint64_t unix_now_ms() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch())
            .count());
}

[[nodiscard]] bool parse_stage_role(std::string_view raw, IpcStageRole& out) noexcept {
    if (raw == "FIRST") {
        out = IpcStageRole::FIRST;
        return true;
    }
    if (raw == "MIDDLE") {
        out = IpcStageRole::MIDDLE;
        return true;
    }
    if (raw == "LAST") {
        out = IpcStageRole::LAST;
        return true;
    }
    if (raw == "SINGLE") {
        out = IpcStageRole::SINGLE;
        return true;
    }
    return false;
}

[[nodiscard]] bool parse_allocate_phase(std::string_view raw, IpcAllocatePhase& out) noexcept {
    if (raw == "PREPARE") {
        out = IpcAllocatePhase::PREPARE;
        return true;
    }
    if (raw == "COMMIT") {
        out = IpcAllocatePhase::COMMIT;
        return true;
    }
    if (raw == "ABORT") {
        out = IpcAllocatePhase::ABORT;
        return true;
    }
    return false;
}

[[nodiscard]] IpcDataType parse_kv_data_type(std::string_view raw) noexcept {
    if (raw.empty() || raw == "FP16") {
        return IpcDataType::FP16;
    }
    if (raw == "FP32") {
        return IpcDataType::FP32;
    }
    if (raw == "BF16") {
        return IpcDataType::BF16;
    }
    if (raw == "INT32") {
        return IpcDataType::INT32;
    }
    return IpcDataType::UNSPECIFIED;
}

[[nodiscard]] IpcFinishReason map_cancel_reason(std::string_view raw) noexcept {
    if (raw.empty()) {
        return IpcFinishReason::CANCELLED;
    }
    IpcFinishReason parsed = IpcFinishReason::CANCELLED;
    if (parse_finish_reason(raw, parsed)) {
        return parsed;
    }
    if (raw == "WORKER_LOST") {
        return IpcFinishReason::FINISH_ERROR;
    }
    return IpcFinishReason::CANCELLED;
}

} // namespace

DaemonCommandDispatcher::DaemonCommandDispatcher(
    DaemonSupervisorRuntime& runtime,
    DaemonDispatcherConfig cfg,
    SendJsonFn send_fn)
    : runtime_(runtime),
      cfg_(std::move(cfg)),
      send_fn_(std::move(send_fn)) {}

bool DaemonCommandDispatcher::handle_json(std::string_view json, std::string& err_out) {
    err_out.clear();
    CoordinatorCommandPayload payload{};
    if (!parse_coordinator_command_json(json, payload, err_out)) {
        return false;
    }

    return std::visit(
        [this, &err_out](const auto& cmd) -> bool {
            using T = std::decay_t<decltype(cmd)>;
            if constexpr (std::is_same_v<T, ControlRegisteredMessage>) {
                return handle_registered(cmd);
            } else if constexpr (std::is_same_v<T, ControlAssignPipelineMessage>) {
                return handle_assign_pipeline(cmd, err_out);
            } else if constexpr (std::is_same_v<T, ControlAllocateSessionMessage>) {
                return handle_allocate_session(cmd, err_out);
            } else if constexpr (std::is_same_v<T, ControlSubmitTurnMessage>) {
                return handle_submit_turn(cmd, err_out);
            } else if constexpr (std::is_same_v<T, ControlCancelSessionMessage>) {
                return handle_cancel_session(cmd, err_out);
            } else if constexpr (std::is_same_v<T, ControlEvictSessionMessage>) {
                return handle_evict_session(cmd, err_out);
            } else if constexpr (std::is_same_v<T, ControlDrainMessage>) {
                return handle_drain(cmd, err_out);
            } else if constexpr (std::is_same_v<T, ControlRevocationListMessage>) {
                return handle_revocation_list(cmd);
            } else if constexpr (std::is_same_v<T, ControlTokenAckMessage>) {
                return handle_token_ack(cmd, err_out);
            }
        },
        payload);
}

bool DaemonCommandDispatcher::is_registered() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return registered_;
}

uint32_t DaemonCommandDispatcher::heartbeat_ms() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return heartbeat_ms_;
}

uint32_t DaemonCommandDispatcher::lease_ms() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return lease_ms_;
}

bool DaemonCommandDispatcher::draining() const noexcept {
    return draining_.load(std::memory_order_acquire);
}

std::string DaemonCommandDispatcher::last_pipeline_id() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return last_pipeline_id_;
}

uint64_t DaemonCommandDispatcher::last_generation() const noexcept {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return last_generation_;
}

std::vector<std::string> DaemonCommandDispatcher::revoked_serials() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return revoked_serials_;
}

std::vector<std::string> DaemonCommandDispatcher::revoked_node_ids() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return revoked_node_ids_;
}

bool DaemonCommandDispatcher::send_command_result(
    const ControlCommandResultMessage& res,
    std::string& err_out) {
    if (!send_fn_) {
        err_out = "command result send_fn is not configured";
        return false;
    }
    const std::string payload = build_command_result_json(res);
    return send_fn_(payload, err_out);
}

bool DaemonCommandDispatcher::handle_registered(const ControlRegisteredMessage& msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    registered_ = true;
    heartbeat_ms_ = msg.heartbeat_ms;
    lease_ms_ = msg.lease_ms;
    return true;
}

bool DaemonCommandDispatcher::handle_assign_pipeline(
    const ControlAssignPipelineMessage& msg,
    std::string& err_out) {
    std::optional<std::size_t> matched_idx;
    for (std::size_t i = 0; i < msg.stages.size(); ++i) {
        if (!cfg_.node_id.empty() && msg.stages[i].node_id == cfg_.node_id) {
            matched_idx = i;
            break;
        }
    }
    if (!matched_idx.has_value() &&
        msg.stages.size() == 1u &&
        (msg.stages[0].node_id.empty() || msg.stages[0].node_id == cfg_.node_id)) {
        matched_idx = 0u;
    }

    if (!matched_idx.has_value()) {
        err_out = "no matching stage in AssignPipeline for node_id '" + cfg_.node_id + "'";
        ControlCommandResultMessage fail_res{};
        fail_res.node_id = cfg_.node_id;
        fail_res.command_id = msg.command_id;
        fail_res.command_type = "LOAD_SHARD";
        fail_res.pipeline_id = msg.pipeline_id;
        fail_res.pipeline_generation_id = msg.generation;
        fail_res.status = "FAILED";
        fail_res.progress_pct = 0u;
        fail_res.error_code = "STAGE_NOT_FOUND";
        fail_res.error_message = err_out;
        fail_res.timestamp_unix_ms = unix_now_ms();
        std::string ignored_send_err;
        (void)send_command_result(fail_res, ignored_send_err);
        return false;
    }

    const std::size_t idx = *matched_idx;
    const ControlAssignPipelineStage& stage = msg.stages[idx];

    IpcStageRole ipc_role = IpcStageRole::UNSPECIFIED;
    if (!parse_stage_role(stage.role, ipc_role)) {
        err_out = "invalid stage role in AssignPipeline: '" + stage.role + "'";
        ControlCommandResultMessage fail_res{};
        fail_res.node_id = cfg_.node_id;
        fail_res.command_id = msg.command_id;
        fail_res.command_type = "LOAD_SHARD";
        fail_res.pipeline_id = msg.pipeline_id;
        fail_res.pipeline_generation_id = msg.generation;
        fail_res.stage_index = stage.stage_index;
        fail_res.has_stage_index = true;
        fail_res.status = "FAILED";
        fail_res.progress_pct = 0u;
        fail_res.error_code = "INVALID_STAGE_ROLE";
        fail_res.error_message = err_out;
        fail_res.timestamp_unix_ms = unix_now_ms();
        std::string ignored_send_err;
        (void)send_command_result(fail_res, ignored_send_err);
        return false;
    }

    const std::string fallback_host =
        cfg_.data_advertise_host.empty() ? std::string("127.0.0.1") : cfg_.data_advertise_host;
    const auto compute_port = [this](const ControlAssignPipelineStage& s) -> uint32_t {
        return s.data_port > 0u
            ? s.data_port
            : static_cast<uint32_t>(cfg_.default_data_port) + s.stage_index;
    };
    const auto make_peer = [&](const ControlAssignPipelineStage& peer_stage) -> PeerEndpoint {
        PeerEndpoint ep{};
        ep.node_id = peer_stage.node_id;
        ep.host = peer_stage.data_host.empty() ? fallback_host : peer_stage.data_host;
        ep.port = compute_port(peer_stage);
        return ep;
    };

    LoadShard load_cmd{};
    load_cmd.command_id = msg.command_id;
    load_cmd.pipeline_id = msg.pipeline_id;
    load_cmd.pipeline_generation_id = msg.generation;
    load_cmd.stage.node_id = stage.node_id.empty() ? cfg_.node_id : stage.node_id;
    load_cmd.stage.worker_id = stage.worker_id;
    load_cmd.stage.stage_role = ipc_role;
    load_cmd.stage.stage_index = stage.stage_index;
    load_cmd.stage.layer_start = stage.start_layer;
    load_cmd.stage.layer_end = stage.end_layer;
    load_cmd.stage.backend = stage.backend;
    load_cmd.stage.gpu_layers = stage.gpu_layers;
    load_cmd.stage.artifact_manifest_hash = msg.model_id;

    const uint32_t listen_port = compute_port(stage);
    load_cmd.transport_configuration.data_port_min = listen_port;
    load_cmd.transport_configuration.data_port_max = listen_port;

    if (msg.stages.size() > 1u) {
        const std::size_t up_idx = (idx + msg.stages.size() - 1u) % msg.stages.size();
        const std::size_t down_idx = (idx + 1u) % msg.stages.size();
        load_cmd.stage.upstream_peer = make_peer(msg.stages[up_idx]);
        load_cmd.stage.downstream_peer = make_peer(msg.stages[down_idx]);
        load_cmd.stage.first_stage_peer = make_peer(msg.stages[0]);
    }

    LoadResult load_res{};
    std::string load_err;
    const bool ok = runtime_.load_shard(load_cmd, load_res, load_err);

    if (ok) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        last_pipeline_id_ = msg.pipeline_id;
        last_generation_ = msg.generation;
        last_stage_index_ = stage.stage_index;
        has_last_stage_index_ = true;
    }

    ControlCommandResultMessage res{};
    res.node_id = cfg_.node_id;
    res.command_id = msg.command_id;
    res.command_type = "LOAD_SHARD";
    res.pipeline_id = msg.pipeline_id;
    res.pipeline_generation_id = msg.generation;
    res.stage_index = stage.stage_index;
    res.has_stage_index = true;
    res.status = ok ? "SUCCEEDED" : "FAILED";
    res.progress_pct = ok ? 100u : 0u;
    if (!ok) {
        res.error_code = !load_res.error.code.empty() ? load_res.error.code : "LOAD_SHARD_FAILED";
        res.error_message = !load_err.empty() ? load_err : load_res.error.message;
        res.retryable = load_res.error.retryable;
    }
    res.timestamp_unix_ms = unix_now_ms();
    return send_command_result(res, err_out);
}

bool DaemonCommandDispatcher::handle_allocate_session(
    const ControlAllocateSessionMessage& msg,
    std::string& err_out) {
    IpcAllocatePhase alloc_phase = IpcAllocatePhase::UNSPECIFIED;
    if (!parse_allocate_phase(msg.phase, alloc_phase)) {
        err_out = "invalid AllocateSession phase: '" + msg.phase + "'";
        ControlCommandResultMessage fail_res{};
        fail_res.node_id = cfg_.node_id;
        fail_res.command_id = msg.command_id;
        fail_res.command_type = "ALLOCATE_SESSION";
        fail_res.pipeline_id = msg.pipeline_id;
        fail_res.pipeline_generation_id = msg.generation;
        fail_res.session_id = msg.session_id;
        fail_res.phase = msg.phase;
        fail_res.sequence_id = msg.sequence_id;
        fail_res.has_sequence_id = true;
        fail_res.status = "FAILED";
        fail_res.progress_pct = 0u;
        fail_res.error_code = "INVALID_ALLOCATE_PHASE";
        fail_res.error_message = err_out;
        fail_res.timestamp_unix_ms = unix_now_ms();
        std::string ignored_send_err;
        (void)send_command_result(fail_res, ignored_send_err);
        return false;
    }

    ReserveSession reserve_cmd{};
    reserve_cmd.command_id = msg.command_id;
    reserve_cmd.allocation.session_id = msg.session_id;
    reserve_cmd.allocation.sequence_id = static_cast<uint32_t>(msg.sequence_id);
    reserve_cmd.allocation.pipeline_id = msg.pipeline_id;
    reserve_cmd.allocation.pipeline_generation_id = msg.generation;
    reserve_cmd.allocation.n_ctx = msg.n_ctx;
    reserve_cmd.allocation.phase = alloc_phase;
    reserve_cmd.allocation.kv_cache_data_type = parse_kv_data_type(msg.kv_cache_data_type);

    SessionResult sess_res{};
    std::string res_err;
    const bool ok = runtime_.reserve_session(reserve_cmd, sess_res, res_err);

    ControlCommandResultMessage res{};
    res.node_id = cfg_.node_id;
    res.command_id = msg.command_id;
    res.command_type = "ALLOCATE_SESSION";
    res.pipeline_id = msg.pipeline_id;
    res.pipeline_generation_id = msg.generation;
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        if (has_last_stage_index_) {
            res.stage_index = last_stage_index_;
            res.has_stage_index = true;
        }
    }
    res.session_id = msg.session_id;
    res.phase = msg.phase;
    res.sequence_id = msg.sequence_id;
    res.has_sequence_id = true;
    res.status = ok ? "SUCCEEDED" : "FAILED";
    res.progress_pct = ok ? 100u : 0u;
    res.n_past = sess_res.n_past;
    if (!ok) {
        res.error_code = !sess_res.error.code.empty()
            ? sess_res.error.code
            : "ALLOCATE_SESSION_FAILED";
        res.error_message = !res_err.empty() ? res_err : sess_res.error.message;
        res.retryable = sess_res.error.retryable;
    }
    res.timestamp_unix_ms = unix_now_ms();
    return send_command_result(res, err_out);
}

bool DaemonCommandDispatcher::handle_submit_turn(
    const ControlSubmitTurnMessage& msg,
    std::string& err_out) {
    if (draining()) {
        ControlCommandResultMessage res{};
        res.node_id = cfg_.node_id;
        res.command_id = msg.command_id;
        res.command_type = "SUBMIT_TURN";
        res.pipeline_id = msg.pipeline_id;
        res.pipeline_generation_id = msg.generation;
        res.session_id = msg.session_id;
        res.status = "FAILED";
        res.progress_pct = 0u;
        res.error_code = "NODE_DRAINING";
        res.error_message = "Node is draining and rejecting new turns";
        res.retryable = true;
        res.timestamp_unix_ms = unix_now_ms();
        return send_command_result(res, err_out);
    }

    SubmitTurn turn_cmd{};
    turn_cmd.session_id = msg.session_id;
    turn_cmd.turn_id = msg.turn_id;
    turn_cmd.pipeline_id = msg.pipeline_id;
    turn_cmd.pipeline_generation_id = msg.generation;
    turn_cmd.input_token_ids = msg.input_token_ids;
    turn_cmd.start_sequence_pos = msg.start_sequence_pos;
    turn_cmd.first_token_index = msg.first_token_index;
    turn_cmd.sampling_config = msg.sampling_config;
    turn_cmd.stop_config = msg.stop_config;

    std::string sub_err;
    const bool ok = runtime_.submit_turn(turn_cmd, sub_err);

    ControlCommandResultMessage res{};
    res.node_id = cfg_.node_id;
    res.command_id = msg.command_id;
    res.command_type = "SUBMIT_TURN";
    res.pipeline_id = msg.pipeline_id;
    res.pipeline_generation_id = msg.generation;
    res.session_id = msg.session_id;
    res.status = ok ? "SUCCEEDED" : "FAILED";
    res.progress_pct = ok ? 100u : 0u;
    if (!ok) {
        res.error_code = "SUBMIT_TURN_FAILED";
        res.error_message = sub_err;
    }
    res.timestamp_unix_ms = unix_now_ms();
    return send_command_result(res, err_out);
}

bool DaemonCommandDispatcher::handle_cancel_session(
    const ControlCancelSessionMessage& msg,
    std::string& err_out) {
    CancelSession cancel_cmd{};
    cancel_cmd.session_id = msg.session_id;
    cancel_cmd.turn_id = msg.turn_id;
    cancel_cmd.pipeline_generation_id = msg.generation;
    cancel_cmd.reason = map_cancel_reason(msg.reason);
    cancel_cmd.detail = msg.detail;

    std::string cancel_err;
    const bool ok = runtime_.cancel_session(cancel_cmd, cancel_err);

    ControlCommandResultMessage res{};
    res.node_id = cfg_.node_id;
    res.command_id = msg.command_id;
    res.command_type = "CANCEL_SESSION";
    res.pipeline_generation_id = msg.generation;
    res.session_id = msg.session_id;
    res.status = ok ? "SUCCEEDED" : "FAILED";
    res.progress_pct = ok ? 100u : 0u;
    if (!ok) {
        res.error_code = "CANCEL_SESSION_FAILED";
        res.error_message = cancel_err;
    }
    res.timestamp_unix_ms = unix_now_ms();
    return send_command_result(res, err_out);
}

bool DaemonCommandDispatcher::handle_evict_session(
    const ControlEvictSessionMessage& msg,
    std::string& err_out) {
    EvictSession evict_cmd{};
    evict_cmd.session_id = msg.session_id;
    evict_cmd.pipeline_generation_id = msg.generation;
    evict_cmd.reason = msg.reason;

    std::string evict_err;
    const bool ok = runtime_.evict_session(evict_cmd, evict_err);

    ControlCommandResultMessage res{};
    res.node_id = cfg_.node_id;
    res.command_id = msg.command_id;
    res.command_type = "EVICT_SESSION";
    res.pipeline_generation_id = msg.generation;
    res.session_id = msg.session_id;
    res.status = ok ? "SUCCEEDED" : "FAILED";
    res.progress_pct = ok ? 100u : 0u;
    if (!ok) {
        res.error_code = "EVICT_SESSION_FAILED";
        res.error_message = evict_err;
    }
    res.timestamp_unix_ms = unix_now_ms();
    return send_command_result(res, err_out);
}

bool DaemonCommandDispatcher::handle_drain(
    const ControlDrainMessage& msg,
    std::string& err_out) {
    draining_.store(true, std::memory_order_release);

    ControlCommandResultMessage res{};
    res.node_id = cfg_.node_id;
    res.command_id = msg.command_id;
    res.command_type = "DRAIN";
    res.status = "SUCCEEDED";
    res.progress_pct = 100u;
    res.timestamp_unix_ms = unix_now_ms();
    return send_command_result(res, err_out);
}

bool DaemonCommandDispatcher::handle_revocation_list(
    const ControlRevocationListMessage& msg) {
    std::lock_guard<std::mutex> lock(state_mutex_);
    revoked_serials_ = msg.revoked_serials;
    revoked_node_ids_ = msg.revoked_node_ids;
    return true;
}

bool DaemonCommandDispatcher::handle_token_ack(
    const ControlTokenAckMessage& msg,
    std::string& err_out) {
    TokenAck ack{};
    ack.session_id = msg.session_id;
    ack.pipeline_generation_id = msg.generation;
    ack.committed_through_index = msg.committed_through_index;
    return runtime_.send_token_ack(ack, err_out);
}

} // namespace gpumesh::daemon
