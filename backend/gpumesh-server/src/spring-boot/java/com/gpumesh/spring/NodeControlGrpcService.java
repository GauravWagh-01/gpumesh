package com.gpumesh.spring;

import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.v2.CommandResult;
import com.gpumesh.control.v2.ControlError;
import com.gpumesh.control.v2.CoordinatorMessage;
import com.gpumesh.control.v2.NodeControlGrpc;
import com.gpumesh.control.v2.NodeMessage;
import com.gpumesh.control.v2.Registered;
import com.gpumesh.control.v2.RenewRequest;
import com.gpumesh.control.v2.RenewResponse;
import com.gpumesh.control.v2.TokenAck;
import com.gpumesh.control.v2.TokenEvent;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollmentException;
import com.gpumesh.security.NodeEnrollmentService.RenewResult;

import java.time.Instant;
import java.util.List;

import com.google.protobuf.ByteString;
import io.grpc.Status;
import io.grpc.stub.StreamObserver;
import org.springframework.stereotype.Service;

/**
 * mTLS gRPC {@code NodeControl} service wired to {@link NodeManager},
 * {@link PipelineLifecycleManager}, {@link TokenEventService}, and PostgreSQL
 * node/pipeline repositories (Target 4).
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

    @Override
    public StreamObserver<NodeMessage> control(StreamObserver<CoordinatorMessage> responseObserver) {
        return new StreamObserver<>() {
            private String nodeId;

            @Override
            public void onNext(NodeMessage message) {
                String id = message.getNodeId().isBlank() ? nodeId : message.getNodeId();
                if (id != null && !id.isBlank()) {
                    nodeId = id;
                }
                if (message.hasRegister()) {
                    handleRegister(id, message, responseObserver);
                } else if (message.hasHeartbeat()) {
                    handleHeartbeat(id, message);
                } else if (message.hasStageFailure()) {
                    handleStageFailure(id, message);
                } else if (message.hasCommandResult()) {
                    handleCommandResult(id, message);
                } else if (message.hasLeaving()) {
                    if (id != null && !id.isBlank()) {
                        try {
                            NodeView view = nodeManager.drainNode(id);
                            nodeRepository.updateNodeState(id, view.state().name(), "leaving", Instant.now());
                        } catch (RuntimeException ignored) {
                            // Leaving a node that is not tracked is a no-op.
                        }
                    }
                }
            }

            @Override
            public void onError(Throwable throwable) {
                // Stream cancelled by peer; nothing to clean up.
            }

            @Override
            public void onCompleted() {
                responseObserver.onCompleted();
            }
        };
    }

    private void handleRegister(
            String nodeId,
            NodeMessage message,
            StreamObserver<CoordinatorMessage> responseObserver
    ) {
        if (nodeId == null || nodeId.isBlank()) {
            responseObserver.onError(Status.INVALID_ARGUMENT
                    .withDescription("node_id is required for Register")
                    .asRuntimeException());
            return;
        }
        String nodeName = message.getRegister().getNodeName().isBlank()
                ? nodeId
                : message.getRegister().getNodeName();
        String platform = message.getRegister().getPlatform().isBlank()
                ? "unknown"
                : message.getRegister().getPlatform();
        try {
            nodeManager.registerNode(nodeId);
        } catch (RuntimeException notEnrolled) {
            nodeManager.enrollNode(nodeId, nodeName, platform);
            nodeManager.registerNode(nodeId);
        }
        NodeView view = nodeManager.requireNodeView(nodeId);
        nodeRepository.upsertNode(
                nodeId,
                view.nodeName(),
                view.platform(),
                view.state().name(),
                view.stateChangedAt(),
                view.enrolledAt());
        responseObserver.onNext(CoordinatorMessage.newBuilder()
                .setTimestampUnixMs(System.currentTimeMillis())
                .setRegistered(Registered.newBuilder()
                        .setNodeId(nodeId)
                        .setHeartbeatMs(HEARTBEAT_MS)
                        .setLeaseMs(LEASE_MS)
                        .build())
                .build());
    }

    private void handleHeartbeat(String nodeId, NodeMessage message) {
        if (nodeId == null || nodeId.isBlank()) {
            return;
        }
        try {
            NodeView view = nodeManager.recordHeartbeat(
                    nodeId,
                    message.getHeartbeat().getSeq(),
                    null,
                    List.of());
            nodeRepository.updateNodeState(nodeId, view.state().name(), "heartbeat", Instant.now());
        } catch (RuntimeException ignored) {
            // Heartbeats for offline/unknown nodes are ignored until re-register.
        }
    }

    private void handleStageFailure(String nodeId, NodeMessage message) {
        if (nodeId == null || nodeId.isBlank()) {
            return;
        }
        String reason = message.getStageFailure().getReason();
        String effectiveReason = reason.isBlank() ? "stage_failure" : reason;
        List<PipelineRecord> failed = pipelineLifecycleManager.failPipelinesForNode(nodeId, effectiveReason);
        for (PipelineRecord record : failed) {
            pipelineRepository.savePipeline(record);
        }
        try {
            NodeView view = nodeManager.drainNode(nodeId);
            nodeRepository.updateNodeState(nodeId, view.state().name(), effectiveReason, Instant.now());
        } catch (RuntimeException ignored) {
            // Node may already be offline.
        }
    }

    private void handleCommandResult(String nodeId, NodeMessage message) {
        if (nodeId == null || nodeId.isBlank()) {
            return;
        }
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
        return new StreamObserver<>() {
            @Override
            public void onNext(TokenEvent event) {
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
        String nodeId = MtlsIdentityInterceptor.PEER_NODE_ID.get();
        try {
            RenewResult result = enrollmentService.renewCertificate(
                    nodeId,
                    request.getCurrentSerial(),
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
}
