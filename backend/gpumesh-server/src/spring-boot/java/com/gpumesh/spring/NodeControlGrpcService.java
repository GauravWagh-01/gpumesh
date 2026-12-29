package com.gpumesh.spring;

import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.CachedArtifact;
import com.gpumesh.control.NodeManager.NodeCapabilities;
import com.gpumesh.control.NodeManager.NodeState;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.NodeManager.ProtocolVersions;
import com.gpumesh.control.NodeManager.ResourceSnapshot;
import com.gpumesh.control.NodeManager.WorkerStatus;
import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.v2.CommandResult;
import com.gpumesh.control.v2.ControlError;
import com.gpumesh.control.v2.CoordinatorMessage;
import com.gpumesh.control.v2.DataType;
import com.gpumesh.control.v2.Drain;
import com.gpumesh.control.v2.NodeControlGrpc;
import com.gpumesh.control.v2.NodeMessage;
import com.gpumesh.control.v2.Registered;
import com.gpumesh.control.v2.RenewRequest;
import com.gpumesh.control.v2.RenewResponse;
import com.gpumesh.control.v2.RevocationList;
import com.gpumesh.control.v2.TokenAck;
import com.gpumesh.control.v2.TokenEvent;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollmentException;
import com.gpumesh.security.NodeEnrollmentService.RenewResult;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

import com.google.protobuf.ByteString;
import io.grpc.Status;
import io.grpc.stub.StreamObserver;
import org.springframework.stereotype.Service;

/**
 * mTLS gRPC {@code NodeControl} service wired to {@link NodeManager},
 * {@link PipelineLifecycleManager}, {@link TokenEventService}, and PostgreSQL
 * node/pipeline repositories (ARCHITECTURE_v2.1 §6, §14.3, §17, §22.3).
 *
 * <p>Always derives {@code node_id} from the verified mTLS certificate SAN
 * ({@link MtlsIdentityInterceptor#PEER_NODE_ID}), never from the message body.
 * Heartbeats and resource samples remain strictly in memory; PostgreSQL is only
 * updated when a durable {@link NodeState} actually transitions.</p>
 */
@Service
public class NodeControlGrpcService extends NodeControlGrpc.NodeControlImplBase {

    private static final int HEARTBEAT_MS = 2_000;
    private static final int LEASE_MS = 15_000;

    private final NodeManager nodeManager;
    private final PipelineLifecycleManager pipelineLifecycleManager;
    private final PipelineRepository pipelineRepository;
    private final NodeRepository nodeRepository;
    private final TokenEventService tokenEventService;
    private final NodeEnrollmentService enrollmentService;
    private final ConcurrentHashMap<String, StreamObserver<CoordinatorMessage>> activeStreams =
            new ConcurrentHashMap<>();

    public NodeControlGrpcService(
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager,
            PipelineRepository pipelineRepository,
            NodeRepository nodeRepository,
            TokenEventService tokenEventService,
            NodeEnrollmentService enrollmentService
    ) {
        this.nodeManager = nodeManager;
        this.pipelineLifecycleManager = pipelineLifecycleManager;
        this.pipelineRepository = pipelineRepository;
        this.nodeRepository = nodeRepository;
        this.tokenEventService = tokenEventService;
        this.enrollmentService = enrollmentService;
    }

    /** Sends a {@code Drain} command to a connected daemon, if online. */
    public boolean sendDrain(String nodeId, int deadlineMs, boolean force, String reason) {
        CoordinatorMessage msg = CoordinatorMessage.newBuilder()
                .setCommandId(UUID.randomUUID().toString())
                .setTimestampUnixMs(System.currentTimeMillis())
                .setDrain(Drain.newBuilder()
                        .setDeadlineMs(Math.max(0, deadlineMs))
                        .setForce(force)
                        .setReason(reason == null ? "admin_drain" : reason)
                        .build())
                .build();
        return sendToNode(nodeId, msg);
    }

    /** Broadcasts the current certificate revocation list to all connected daemons. */
    public void broadcastRevocationList(Set<String> revokedSerials) {
        CoordinatorMessage msg = CoordinatorMessage.newBuilder()
                .setCommandId(UUID.randomUUID().toString())
                .setTimestampUnixMs(System.currentTimeMillis())
                .setRevocationList(RevocationList.newBuilder()
                        .addAllRevokedSerials(revokedSerials)
                        .setIssuedAtUnixMs(System.currentTimeMillis())
                        .build())
                .build();
        for (String nodeId : List.copyOf(activeStreams.keySet())) {
            sendToNode(nodeId, msg);
        }
    }

    /** Terminates a connected node's active control stream (used on revocation). */
    public boolean disconnectNode(String nodeId) {
        StreamObserver<CoordinatorMessage> observer = activeStreams.remove(nodeId);
        if (observer == null) {
            return false;
        }
        synchronized (observer) {
            try {
                observer.onError(Status.PERMISSION_DENIED
                        .withDescription("Node revoked")
                        .asRuntimeException());
            } catch (RuntimeException ignored) {
                // Stream already closed.
            }
        }
        return true;
    }

    private boolean sendToNode(String nodeId, CoordinatorMessage message) {
        StreamObserver<CoordinatorMessage> observer = activeStreams.get(nodeId);
        if (observer == null) {
            return false;
        }
        try {
            synchronized (observer) {
                observer.onNext(message);
            }
            return true;
        } catch (RuntimeException ex) {
            activeStreams.remove(nodeId, observer);
            return false;
        }
    }

    @Override
    public StreamObserver<NodeMessage> control(StreamObserver<CoordinatorMessage> responseObserver) {
        String authenticatedNodeId = MtlsIdentityInterceptor.PEER_NODE_ID.get();
        String authenticatedSerial = MtlsIdentityInterceptor.PEER_CERT_SERIAL.get();
        if (authenticatedNodeId == null || authenticatedNodeId.isBlank()) {
            responseObserver.onError(Status.UNAUTHENTICATED
                    .withDescription("Missing authenticated mTLS node identity")
                    .asRuntimeException());
            return noopObserver();
        }
        if (isRevoked(authenticatedNodeId, authenticatedSerial)) {
            responseObserver.onError(Status.PERMISSION_DENIED
                    .withDescription("Node or certificate is revoked")
                    .asRuntimeException());
            return noopObserver();
        }

        activeStreams.put(authenticatedNodeId, responseObserver);
        return new StreamObserver<>() {
            @Override
            public void onNext(NodeMessage message) {
                if (isRevoked(authenticatedNodeId, authenticatedSerial)) {
                    activeStreams.remove(authenticatedNodeId, responseObserver);
                    synchronized (responseObserver) {
                        responseObserver.onError(Status.PERMISSION_DENIED
                                .withDescription("Node or certificate is revoked")
                                .asRuntimeException());
                    }
                    return;
                }
                // §14.3: Never trust node_id from the message body; reject mismatches.
                if (!message.getNodeId().isBlank() && !authenticatedNodeId.equals(message.getNodeId())) {
                    activeStreams.remove(authenticatedNodeId, responseObserver);
                    synchronized (responseObserver) {
                        responseObserver.onError(Status.PERMISSION_DENIED
                                .withDescription("node_id in message body does not match mTLS certificate identity")
                                .asRuntimeException());
                    }
                    return;
                }
                if (message.hasRegister()) {
                    handleRegister(authenticatedNodeId, message, responseObserver);
                } else if (message.hasHeartbeat()) {
                    handleHeartbeat(authenticatedNodeId, message);
                } else if (message.hasStageFailure()) {
                    handleStageFailure(authenticatedNodeId, message);
                } else if (message.hasCommandResult()) {
                    handleCommandResult(authenticatedNodeId, message);
                } else if (message.hasLeaving()) {
                    handleLeaving(authenticatedNodeId);
                }
            }

            @Override
            public void onError(Throwable throwable) {
                activeStreams.remove(authenticatedNodeId, responseObserver);
            }

            @Override
            public void onCompleted() {
                activeStreams.remove(authenticatedNodeId, responseObserver);
                synchronized (responseObserver) {
                    responseObserver.onCompleted();
                }
            }
        };
    }

    private void handleRegister(
            String nodeId,
            NodeMessage message,
            StreamObserver<CoordinatorMessage> responseObserver
    ) {
        var reg = message.getRegister();
        String nodeName = reg.getNodeName().isBlank() ? nodeId : reg.getNodeName();
        String platform = reg.getPlatform().isBlank() ? "unknown" : reg.getPlatform();
        NodeCapabilities caps = mapCapabilities(reg);
        ProtocolVersions versions = mapProtocolVersions(reg);
        List<CachedArtifact> artifacts = mapCachedArtifacts(reg);

        NodeState previousState = nodeManager.getNode(nodeId).map(NodeView::state).orElse(null);
        NodeView view;
        try {
            view = nodeManager.registerNode(nodeId, nodeName, platform, caps, versions, artifacts);
        } catch (IllegalStateException revoked) {
            activeStreams.remove(nodeId, responseObserver);
            synchronized (responseObserver) {
                responseObserver.onError(Status.PERMISSION_DENIED
                        .withDescription(revoked.getMessage() == null ? "Node revoked" : revoked.getMessage())
                        .asRuntimeException());
            }
            return;
        }
        nodeRepository.upsertNode(
                nodeId,
                view.nodeName(),
                view.platform(),
                view.state().name(),
                view.stateChangedAt(),
                view.enrolledAt());
        if (previousState != view.state()) {
            nodeRepository.recordTransition(
                    nodeId,
                    previousState == null ? null : previousState.name(),
                    view.state().name(),
                    "registered",
                    view.stateChangedAt());
        }
        CoordinatorMessage ack = CoordinatorMessage.newBuilder()
                .setTimestampUnixMs(System.currentTimeMillis())
                .setRegistered(Registered.newBuilder()
                        .setNodeId(nodeId)
                        .setHeartbeatMs(HEARTBEAT_MS)
                        .setLeaseMs(LEASE_MS)
                        .build())
                .build();
        synchronized (responseObserver) {
            responseObserver.onNext(ack);
        }
    }

    private void handleHeartbeat(String nodeId, NodeMessage message) {
        var hb = message.getHeartbeat();
        ResourceSnapshot resources = mapResources(hb);
        List<WorkerStatus> workers = mapWorkerStatuses(hb);
        NodeState previousState = nodeManager.getNode(nodeId).map(NodeView::state).orElse(null);
        try {
            NodeView view = nodeManager.recordHeartbeat(nodeId, hb.getSeq(), resources, workers);
            // §17 / §22.3 rule 12: heartbeats live ONLY in memory; persist ONLY real state transitions.
            if (previousState != view.state()) {
                nodeRepository.updateNodeState(nodeId, view.state().name(), "heartbeat_transition", Instant.now());
            }
        } catch (RuntimeException ignored) {
            // Heartbeats for offline/unknown nodes are ignored until re-register.
        }
    }

    private void handleStageFailure(String nodeId, NodeMessage message) {
        String reason = message.getStageFailure().getReason();
        String effectiveReason = reason.isBlank() ? "stage_failure" : reason;
        // §5.3 / §15.4: a stage failure triggers pipeline recovery (generation + 1)
        // without falsely placing the node into administrative DRAINING state.
        List<PipelineRecord> failed = pipelineLifecycleManager.failPipelinesForNode(nodeId, effectiveReason);
        for (PipelineRecord record : failed) {
            pipelineRepository.savePipeline(record);
        }
    }

    private void handleLeaving(String nodeId) {
        try {
            NodeView view = nodeManager.drainNode(nodeId);
            nodeRepository.updateNodeState(nodeId, view.state().name(), "leaving", Instant.now());
        } catch (RuntimeException ignored) {
            // Leaving a node that is not tracked or already offline is a no-op.
        }
    }

    private void handleCommandResult(String nodeId, NodeMessage message) {
        CommandResult result = message.getCommandResult();
        String pipelineId = result.getPipelineId();
        if (pipelineId.isBlank()) {
            return;
        }
        try {
            if (pipelineLifecycleManager.acceptForGeneration(pipelineId, result.getPipelineGenerationId())) {
                pipelineLifecycleManager.getPipeline(pipelineId)
                        .ifPresent(pipelineRepository::savePipeline);
            }
        } catch (RuntimeException ignored) {
            // Unknown pipeline or stale generation ack is dropped.
        }
    }

    @Override
    public StreamObserver<TokenEvent> tokens(StreamObserver<TokenAck> responseObserver) {
        String authenticatedNodeId = MtlsIdentityInterceptor.PEER_NODE_ID.get();
        String authenticatedSerial = MtlsIdentityInterceptor.PEER_CERT_SERIAL.get();
        if (authenticatedNodeId == null || authenticatedNodeId.isBlank()) {
            responseObserver.onError(Status.UNAUTHENTICATED
                    .withDescription("Missing authenticated mTLS node identity")
                    .asRuntimeException());
            return new StreamObserver<>() {
                @Override
                public void onNext(TokenEvent value) {
                }

                @Override
                public void onError(Throwable t) {
                }

                @Override
                public void onCompleted() {
                }
            };
        }
        if (isRevoked(authenticatedNodeId, authenticatedSerial)) {
            responseObserver.onError(Status.PERMISSION_DENIED
                    .withDescription("Node or certificate is revoked")
                    .asRuntimeException());
            return new StreamObserver<>() {
                @Override
                public void onNext(TokenEvent value) {
                }

                @Override
                public void onError(Throwable t) {
                }

                @Override
                public void onCompleted() {
                }
            };
        }
        return new StreamObserver<>() {
            @Override
            public void onNext(TokenEvent event) {
                if (isRevoked(authenticatedNodeId, authenticatedSerial)) {
                    responseObserver.onError(Status.PERMISSION_DENIED
                            .withDescription("Node or certificate is revoked")
                            .asRuntimeException());
                    return;
                }
                try {
                    long ackIndex = tokenEventService.ingest(event);
                    int committed = ackIndex > Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) ackIndex;
                    responseObserver.onNext(TokenAck.newBuilder()
                            .setSessionId(event.getSessionId())
                            .setPipelineGenerationId(event.getPipelineGenerationId())
                            .setCommittedThroughIndex(committed)
                            .build());
                } catch (RuntimeException ex) {
                    responseObserver.onError(Status.INVALID_ARGUMENT
                            .withDescription(ex.getMessage() == null ? "invalid token event" : ex.getMessage())
                            .asRuntimeException());
                }
            }

            @Override
            public void onError(Throwable throwable) {
                // Stream cancelled by node.
            }

            @Override
            public void onCompleted() {
                responseObserver.onCompleted();
            }
        };
    }

    @Override
    public void renewCertificate(RenewRequest request, StreamObserver<RenewResponse> responseObserver) {
        String authenticatedNodeId = MtlsIdentityInterceptor.PEER_NODE_ID.get();
        String authenticatedSerial = MtlsIdentityInterceptor.PEER_CERT_SERIAL.get();
        if (authenticatedNodeId == null || authenticatedNodeId.isBlank()) {
            responseObserver.onError(Status.UNAUTHENTICATED
                    .withDescription("Missing authenticated mTLS node identity")
                    .asRuntimeException());
            return;
        }
        if (!request.getNodeId().isBlank() && !authenticatedNodeId.equals(request.getNodeId())) {
            responseObserver.onNext(RenewResponse.newBuilder()
                    .setAccepted(false)
                    .setError(ControlError.newBuilder()
                            .setCode("PERMISSION_DENIED")
                            .setMessage("node_id does not match mTLS certificate identity")
                            .setRetryable(false)
                            .build())
                    .build());
            responseObserver.onCompleted();
            return;
        }
        if (authenticatedSerial != null && !authenticatedSerial.isBlank()
                && !request.getCurrentSerial().isBlank()
                && !authenticatedSerial.equalsIgnoreCase(request.getCurrentSerial().trim())) {
            responseObserver.onNext(RenewResponse.newBuilder()
                    .setAccepted(false)
                    .setError(ControlError.newBuilder()
                            .setCode("PERMISSION_DENIED")
                            .setMessage("current_serial does not match active mTLS certificate")
                            .setRetryable(false)
                            .build())
                    .build());
            responseObserver.onCompleted();
            return;
        }
        String effectiveSerial = (authenticatedSerial != null && !authenticatedSerial.isBlank())
                ? authenticatedSerial
                : request.getCurrentSerial();
        try {
            RenewResult result = enrollmentService.renewCertificate(
                    authenticatedNodeId,
                    effectiveSerial,
                    request.getCsrPem().toStringUtf8());
            nodeRepository.upsertCertificate(result.serial(), result.nodeId(), result.notAfter());
            responseObserver.onNext(RenewResponse.newBuilder()
                    .setAccepted(true)
                    .setClientCertificatePem(ByteString.copyFromUtf8(result.clientCertPem()))
                    .setCaCertificatePem(ByteString.copyFromUtf8(result.caCertPem()))
                    .setCertificateSerial(result.serial())
                    .setNotAfterUnixMs(result.notAfter().toEpochMilli())
                    .build());
        } catch (EnrollmentException ex) {
            responseObserver.onNext(RenewResponse.newBuilder()
                    .setAccepted(false)
                    .setError(ControlError.newBuilder()
                            .setCode(ex.errorCode().name())
                            .setMessage(ex.getMessage() == null ? "renewal failed" : ex.getMessage())
                            .setRetryable(false)
                            .build())
                    .build());
        } catch (RuntimeException ex) {
            responseObserver.onNext(RenewResponse.newBuilder()
                    .setAccepted(false)
                    .setError(ControlError.newBuilder()
                            .setCode("RENEW_FAILED")
                            .setMessage(ex.getMessage() == null ? "renewal failed" : ex.getMessage())
                            .setRetryable(false)
                            .build())
                    .build());
        }
        responseObserver.onCompleted();
    }

    private boolean isRevoked(String nodeId, String certSerial) {
        if (enrollmentService.isNodeRevoked(nodeId)) {
            return true;
        }
        if (certSerial != null && !certSerial.isBlank() && enrollmentService.isCertificateRevoked(certSerial)) {
            return true;
        }
        return nodeManager.getNode(nodeId).map(NodeView::certificateRevoked).orElse(false);
    }

    private static NodeCapabilities mapCapabilities(com.gpumesh.control.v2.Register reg) {
        if (!reg.hasCapabilities()) {
            return null;
        }
        var c = reg.getCapabilities();
        List<String> dtypes = new ArrayList<>();
        for (DataType dt : c.getSupportedDataTypesList()) {
            dtypes.add(dt.name());
        }
        return new NodeCapabilities(
                c.getOs(),
                c.getArch(),
                c.getCpuCores(),
                c.getRamTotalBytes(),
                c.getRamAvailableBytes(),
                c.getGpuName(),
                c.getGpuVendor(),
                c.getComputeBackend(),
                c.getVramTotalBytes(),
                c.getVramAvailableBytes(),
                c.getNetworkBandwidthBps(),
                c.getDiskCacheTotalBytes(),
                c.getDiskCacheAvailableBytes(),
                dtypes,
                c.getMaxConcurrentSessions());
    }

    private static ProtocolVersions mapProtocolVersions(com.gpumesh.control.v2.Register reg) {
        if (!reg.hasProtocolVersions()) {
            return null;
        }
        var v = reg.getProtocolVersions();
        return new ProtocolVersions(
                v.getDaemonVersion(),
                v.getEngineVersion(),
                v.getLlamaCppCommit(),
                v.getIpcVersion(),
                v.getControlVersion(),
                v.getGpmsVersion());
    }

    private static List<CachedArtifact> mapCachedArtifacts(com.gpumesh.control.v2.Register reg) {
        if (reg.getCachedArtifactsCount() == 0) {
            return List.of();
        }
        List<CachedArtifact> out = new ArrayList<>(reg.getCachedArtifactsCount());
        for (var a : reg.getCachedArtifactsList()) {
            if (a.getModelId().isBlank()) {
                continue;
            }
            out.add(new CachedArtifact(
                    a.getModelId(),
                    a.getModelVersion(),
                    a.getManifestSha256(),
                    a.getHasGlobalTensors(),
                    a.getCachedLayersList(),
                    a.getCacheBytesUsed()));
        }
        return out;
    }

    private static ResourceSnapshot mapResources(com.gpumesh.control.v2.Heartbeat hb) {
        if (!hb.hasResources()) {
            return null;
        }
        var r = hb.getResources();
        return new ResourceSnapshot(
                r.getCpuUtilizationPct(),
                r.getRamUsedBytes(),
                r.getGpuUtilizationPct(),
                r.getVramUsedBytes(),
                r.getGpuTemperatureC(),
                r.getNetworkTxBps(),
                r.getNetworkRxBps());
    }

    private static List<WorkerStatus> mapWorkerStatuses(com.gpumesh.control.v2.Heartbeat hb) {
        if (hb.getWorkerStatusCount() == 0) {
            return List.of();
        }
        List<WorkerStatus> out = new ArrayList<>(hb.getWorkerStatusCount());
        for (var w : hb.getWorkerStatusList()) {
            if (w.getWorkerId().isBlank()) {
                continue;
            }
            out.add(new WorkerStatus(
                    w.getWorkerId(),
                    w.getPipelineId(),
                    w.getPipelineGenerationId(),
                    w.getActiveSessions(),
                    w.getQueueDepth(),
                    w.getKvUsedBytes(),
                    w.getRestartCount(),
                    w.getQuarantined()));
        }
        return out;
    }

    private static StreamObserver<NodeMessage> noopObserver() {
        return new StreamObserver<>() {
            @Override
            public void onNext(NodeMessage value) {
            }

            @Override
            public void onError(Throwable t) {
            }

            @Override
            public void onCompleted() {
            }
        };
    }
}
