package com.gpumesh.control;

import com.gpumesh.control.JobOrchestrator.JobDispatch;
import com.gpumesh.control.JobOrchestrator.JobDispatcher;
import com.gpumesh.control.MtlsNodeControlServer.CommandResultEvent;
import com.gpumesh.control.MtlsNodeControlServer.NodeStateListener;
import com.gpumesh.control.MtlsNodeControlServer.PeerEndpoint;
import com.gpumesh.control.MtlsNodeControlServer.RemoteTokenEvent;
import com.gpumesh.control.NodeManager.NodeCapabilities;
import com.gpumesh.control.NodeManager.NodeState;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.NodeManager.WorkerStatus;
import com.gpumesh.control.PipelineLifecycleManager.AllocatePhase;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.PipelineState;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicLong;

/**
 * {@link JobDispatcher} bridging {@link JobOrchestrator} to remote daemon nodes connected over
 * {@link MtlsNodeControlServer}, orchestrating {@code AssignPipeline} ({@code LOAD_SHARD}),
 * two-phase {@code AllocateSession} ({@code PREPARE} -> {@code COMMIT}), {@code SubmitTurn},
 * {@code CancelSession}/{@code EvictSession}, and inbound {@code TokenEvent} forwarding.
 */
public final class RemoteDaemonDispatcher implements JobDispatcher, AutoCloseable {

    public static final Duration DEFAULT_COMMAND_TIMEOUT = Duration.ofSeconds(30);
    private static final long GIB = 1024L * 1024L * 1024L;
    private static final long DEFAULT_RAM_BYTES = 16L * GIB;
    private static final int DEFAULT_P2P_PORT = 5000;

    private static final class ActiveSession {
        final String sessionId;
        final String pipelineId;
        final long generation;
        final String turnId;
        final String firstNodeId;
        final List<String> nodeIds;
        final CopyOnWriteArrayList<CompletableFuture<CommandResultEvent>> pendingWaiters =
                new CopyOnWriteArrayList<>();
        volatile boolean prepared;
        volatile boolean committed;
        volatile boolean cancelled;

        ActiveSession(
                String sessionId,
                String pipelineId,
                long generation,
                String turnId,
                String firstNodeId,
                List<String> nodeIds
        ) {
            this.sessionId = sessionId;
            this.pipelineId = pipelineId;
            this.generation = generation;
            this.turnId = turnId;
            this.firstNodeId = firstNodeId;
            this.nodeIds = List.copyOf(nodeIds);
        }

        void trackWaiter(CompletableFuture<CommandResultEvent> waiter) {
            pendingWaiters.add(waiter);
        }

        void cancelWaiters() {
            for (CompletableFuture<CommandResultEvent> waiter : pendingWaiters) {
                waiter.cancel(true);
            }
            pendingWaiters.clear();
        }
    }

    private final JobOrchestrator orchestrator;
    private final MtlsNodeControlServer mtlsServer;
    private final NodeManager nodeManager;
    private final PipelineLifecycleManager pipelineLifecycleManager;
    private final TokenCommitManager tokenCommitManager;
    private final Duration commandTimeout;

    private final ConcurrentHashMap<String, String> workerToNodeId = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, ActiveSession> activeSessions = new ConcurrentHashMap<>();
    private final AtomicLong nextSequenceId = new AtomicLong(1L);
    private final NodeStateListener nodeStateListener = _ -> syncConnectedNodes();

    public RemoteDaemonDispatcher(
            JobOrchestrator orchestrator,
            MtlsNodeControlServer mtlsServer,
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager
    ) {
        this(
                orchestrator,
                mtlsServer,
                nodeManager,
                pipelineLifecycleManager,
                mtlsServer != null ? mtlsServer.tokenCommitManager() : null,
                DEFAULT_COMMAND_TIMEOUT);
    }

    public RemoteDaemonDispatcher(
            JobOrchestrator orchestrator,
            MtlsNodeControlServer mtlsServer,
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager,
            TokenCommitManager tokenCommitManager
    ) {
        this(orchestrator, mtlsServer, nodeManager, pipelineLifecycleManager, tokenCommitManager, DEFAULT_COMMAND_TIMEOUT);
    }

    public RemoteDaemonDispatcher(
            JobOrchestrator orchestrator,
            MtlsNodeControlServer mtlsServer,
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager,
            TokenCommitManager tokenCommitManager,
            Duration commandTimeout
    ) {
        this.orchestrator = Objects.requireNonNull(orchestrator, "orchestrator must not be null");
        this.mtlsServer = Objects.requireNonNull(mtlsServer, "mtlsServer must not be null");
        this.nodeManager = Objects.requireNonNull(nodeManager, "nodeManager must not be null");
        this.pipelineLifecycleManager = Objects.requireNonNull(
                pipelineLifecycleManager, "pipelineLifecycleManager must not be null");
        this.tokenCommitManager = tokenCommitManager;
        Objects.requireNonNull(commandTimeout, "commandTimeout must not be null");
        if (commandTimeout.isZero() || commandTimeout.isNegative()) {
            throw new IllegalArgumentException("commandTimeout must be positive");
        }
        this.commandTimeout = commandTimeout;

        this.mtlsServer.setTokenEventConsumer(this::onRemoteTokenEvent);
        this.mtlsServer.addNodeStateListener(this.nodeStateListener);
    }

    /** Associates a scheduler {@code workerId} with a connected mTLS {@code nodeId}. */
    public void mapWorkerToNode(String workerId, String nodeId) {
        requireNonBlank(workerId, "workerId");
        requireNonBlank(nodeId, "nodeId");
        workerToNodeId.put(workerId, nodeId);
    }

    /**
     * Synchronizes all nodes known to {@link NodeManager} into {@link JobOrchestrator#registerWorker}.
     * Connected {@link NodeState#READY} nodes become {@link WorkerState#AVAILABLE}.
     *
     * @return number of currently connected {@code AVAILABLE} workers registered
     */
    public int syncConnectedNodes() {
        int availableCount = 0;
        for (NodeView node : nodeManager.listNodes()) {
            WorkerSnapshot snapshot = toWorkerSnapshot(node);
            String backend = node.capabilities() != null ? node.capabilities().computeBackend() : null;
            orchestrator.registerWorker(snapshot, backend);
            if (snapshot.state() == WorkerState.AVAILABLE) {
                availableCount++;
            }
        }
        return availableCount;
    }

    @Override
    public void dispatch(JobDispatch dispatch) {
        Objects.requireNonNull(dispatch, "dispatch must not be null");
        PipelineAssignment assignment = dispatch.pipeline();
        List<ShardAssignment> shards = assignment.stages();
        if (shards.isEmpty()) {
            throw new IllegalStateException("Pipeline assignment has no stages");
        }

        List<StageSpec> stageSpecs = new ArrayList<>(shards.size());
        Set<String> uniqueNodeIds = new LinkedHashSet<>();
        String firstNodeId = null;

        for (ShardAssignment shard : shards) {
            String nodeId = resolveNodeId(shard.workerId());
            uniqueNodeIds.add(nodeId);
            if (shard.role() == StageRole.FIRST || shard.role() == StageRole.SINGLE || firstNodeId == null) {
                if (firstNodeId == null || shard.role() == StageRole.FIRST || shard.role() == StageRole.SINGLE) {
                    firstNodeId = nodeId;
                }
            }
            String backend = resolveBackend(nodeId);
            int gpuLayers = "cpu".equalsIgnoreCase(backend) ? 0 : shard.layerCount();
            stageSpecs.add(new StageSpec(
                    nodeId,
                    shard.workerId(),
                    shard.role(),
                    shard.stageId(),
                    shard.startLayer(),
                    shard.endLayer(),
                    backend,
                    gpuLayers));
        }

        String pipelineId = "pipe-" + dispatch.sessionId() + "-e" + assignment.pipelineEpoch();
        String assignCmdId = "cmd-assign-" + UUID.randomUUID();
        pipelineLifecycleManager.createPipeline(
                pipelineId, assignment.modelId(), assignment.modelVersion(), stageSpecs);
        PipelineRecord loading = pipelineLifecycleManager.beginLoading(pipelineId, assignCmdId);

        String turnId = "turn-" + dispatch.jobId() + "-e" + assignment.pipelineEpoch();
        List<String> nodeIds = List.copyOf(uniqueNodeIds);
        ActiveSession active = new ActiveSession(
                dispatch.sessionId(),
                pipelineId,
                loading.generation(),
                turnId,
                firstNodeId,
                nodeIds);
        activeSessions.put(dispatch.sessionId(), active);

        Thread.ofVirtual()
                .name("gpumesh-remote-dispatch-" + dispatch.sessionId())
                .start(() -> executeRemoteDispatch(dispatch, loading, active));
    }

    @Override
    public void cancel(String sessionId) {
        if (sessionId == null || sessionId.isBlank()) {
            return;
        }
        ActiveSession active = activeSessions.remove(sessionId);
        if (active == null) {
            return;
        }
        active.cancelled = true;
        active.cancelWaiters();

        try {
            pipelineLifecycleManager.abortSession(sessionId);
        } catch (RuntimeException ignored) {
            // Best-effort abort.
        }
        try {
            pipelineLifecycleManager.tombstoneTurn(sessionId, active.turnId, active.generation);
            pipelineLifecycleManager.tombstoneSession(sessionId, active.generation);
        } catch (RuntimeException ignored) {
            // Best-effort tombstoning.
        }

        mtlsServer.sendCancelSession(
                active.firstNodeId,
                "cmd-cancel-" + UUID.randomUUID(),
                sessionId,
                active.turnId,
                active.generation,
                FinishReason.CANCELLED,
                "session_cancelled");

        for (String nodeId : active.nodeIds) {
            mtlsServer.sendEvictSession(
                    nodeId,
                    "cmd-evict-" + UUID.randomUUID(),
                    sessionId,
                    active.generation,
                    "session_cancelled");
        }
    }

    @Override
    public void close() {
        mtlsServer.removeNodeStateListener(this.nodeStateListener);
        mtlsServer.setTokenEventConsumer(null);
        for (ActiveSession active : activeSessions.values()) {
            active.cancelled = true;
            active.cancelWaiters();
        }
        activeSessions.clear();
    }

    private void executeRemoteDispatch(JobDispatch dispatch, PipelineRecord loading, ActiveSession active) {
        String sessionId = dispatch.sessionId();
        String pipelineId = loading.pipelineId();
        long generation = loading.generation();

        try {
            // 1. Push AssignPipeline to all participating nodes and await LOAD_SHARD acks.
            List<CompletableFuture<CommandResultEvent>> loadFutures = new ArrayList<>(active.nodeIds.size());
            for (String nodeId : active.nodeIds) {
                if (active.cancelled) {
                    return;
                }
                String cmdId = "cmd-load-" + UUID.randomUUID();
                CompletableFuture<CommandResultEvent> waiter = mtlsServer.expectCommandResult(nodeId, cmdId);
                active.trackWaiter(waiter);
                if (!mtlsServer.sendAssignPipeline(nodeId, cmdId, loading)) {
                    waiter.cancel(true);
                    throw new IllegalStateException("Node is not connected for AssignPipeline: " + nodeId);
                }
                loadFutures.add(waiter);
            }
            awaitAllSuccess(loadFutures, "LOAD_SHARD", active);

            PipelineState stateAfterLoad = pipelineLifecycleManager.getPipeline(pipelineId)
                    .map(PipelineRecord::state)
                    .orElse(PipelineState.FAILED);
            if (stateAfterLoad != PipelineState.ACTIVE) {
                throw new IllegalStateException(
                        "Pipeline " + pipelineId + " did not reach ACTIVE after LOAD_SHARD (state=" + stateAfterLoad + ")");
            }
            if (active.cancelled) {
                return;
            }

            // 2. Two-phase AllocateSession: PREPARE barrier across all stages.
            long sequenceId = nextSequenceId.getAndIncrement();
            Instant deadline = Instant.now().plus(commandTimeout);
            pipelineLifecycleManager.prepareSession(sessionId, pipelineId, generation, sequenceId, deadline);
            active.prepared = true;

            List<CompletableFuture<CommandResultEvent>> prepareFutures = new ArrayList<>(active.nodeIds.size());
            for (String nodeId : active.nodeIds) {
                if (active.cancelled) {
                    return;
                }
                String cmdId = "cmd-prep-" + UUID.randomUUID();
                CompletableFuture<CommandResultEvent> waiter = mtlsServer.expectCommandResult(nodeId, cmdId);
                active.trackWaiter(waiter);
                if (!mtlsServer.sendAllocateSession(
                        nodeId, cmdId, sessionId, sequenceId, pipelineId, generation, AllocatePhase.PREPARE)) {
                    waiter.cancel(true);
                    throw new IllegalStateException("Node is not connected for AllocateSession PREPARE: " + nodeId);
                }
                prepareFutures.add(waiter);
            }
            awaitAllSuccess(prepareFutures, "ALLOCATE_SESSION(PREPARE)", active);
            if (active.cancelled) {
                return;
            }

            // 3. Two-phase AllocateSession: COMMIT across all stages.
            List<CompletableFuture<CommandResultEvent>> commitFutures = new ArrayList<>(active.nodeIds.size());
            for (String nodeId : active.nodeIds) {
                if (active.cancelled) {
                    return;
                }
                String cmdId = "cmd-commit-" + UUID.randomUUID();
                CompletableFuture<CommandResultEvent> waiter = mtlsServer.expectCommandResult(nodeId, cmdId);
                active.trackWaiter(waiter);
                if (!mtlsServer.sendAllocateSession(
                        nodeId, cmdId, sessionId, sequenceId, pipelineId, generation, AllocatePhase.COMMIT)) {
                    waiter.cancel(true);
                    throw new IllegalStateException("Node is not connected for AllocateSession COMMIT: " + nodeId);
                }
                commitFutures.add(waiter);
            }
            awaitAllSuccess(commitFutures, "ALLOCATE_SESSION(COMMIT)", active);

            AllocatePhase currentPhase = pipelineLifecycleManager.getSessionPhase(sessionId).orElse(null);
            if (currentPhase != AllocatePhase.COMMIT) {
                throw new IllegalStateException(
                        "Session " + sessionId + " did not reach COMMIT phase (phase=" + currentPhase + ")");
            }
            active.committed = true;
            if (active.cancelled) {
                return;
            }

            // 4. Register turn in TokenCommitManager (if configured) and push SubmitTurn to FIRST/SINGLE.
            long firstTokenIndex = 1L;
            if (tokenCommitManager != null) {
                try {
                    tokenCommitManager.createSession(sessionId, generation);
                } catch (IllegalStateException alreadyExists) {
                    tokenCommitManager.setPipelineGeneration(sessionId, generation);
                }
                firstTokenIndex = tokenCommitManager.startTurn(sessionId, active.turnId);
            }

            String submitCmdId = "cmd-turn-" + UUID.randomUUID();
            boolean sent = mtlsServer.sendSubmitTurn(
                    active.firstNodeId,
                    submitCmdId,
                    sessionId,
                    active.turnId,
                    pipelineId,
                    generation,
                    dispatch.promptTokens(),
                    dispatch.sequencePosOffset(),
                    firstTokenIndex,
                    dispatch.sampling(),
                    dispatch.stop());
            if (!sent) {
                throw new IllegalStateException("Node is not connected for SubmitTurn: " + active.firstNodeId);
            }
        } catch (Throwable ex) {
            if (!active.cancelled) {
                activeSessions.remove(sessionId, active);
                String reason = ex.getMessage() != null && !ex.getMessage().isBlank()
                        ? ex.getMessage()
                        : ex.getClass().getSimpleName();
                cleanupOnFailure(sessionId, pipelineId, active, reason);
                orchestrator.failSession(sessionId, FinishReason.ERROR, reason);
            }
        }
    }

    private void awaitAllSuccess(
            List<CompletableFuture<CommandResultEvent>> futures,
            String phaseName,
            ActiveSession active
    ) throws InterruptedException, ExecutionException, TimeoutException {
        long deadlineNs = System.nanoTime() + commandTimeout.toNanos();
        for (CompletableFuture<CommandResultEvent> future : futures) {
            if (active.cancelled) {
                return;
            }
            long remainingNs = deadlineNs - System.nanoTime();
            if (remainingNs <= 0L) {
                throw new TimeoutException(phaseName + " timed out after " + commandTimeout.toMillis() + " ms");
            }
            CommandResultEvent event = future.get(remainingNs, TimeUnit.NANOSECONDS);
            if (!event.success()) {
                throw new IllegalStateException(
                        phaseName + " failed on node " + event.nodeId()
                                + (event.errorMessage() != null ? ": " + event.errorMessage() : ""));
            }
        }
    }

    private void cleanupOnFailure(String sessionId, String pipelineId, ActiveSession active, String reason) {
        if (active.prepared && !active.committed) {
            try {
                pipelineLifecycleManager.abortSession(sessionId);
            } catch (RuntimeException ignored) {
                // Best-effort abort.
            }
            for (String nodeId : active.nodeIds) {
                try {
                    mtlsServer.sendAllocateSession(
                            nodeId,
                            "cmd-abort-" + UUID.randomUUID(),
                            sessionId,
                            0L,
                            pipelineId,
                            active.generation,
                            AllocatePhase.ABORT);
                } catch (RuntimeException ignored) {
                    // Best-effort ABORT notification.
                }
            }
        }
        Optional<PipelineRecord> pipeOpt = pipelineLifecycleManager.getPipeline(pipelineId);
        if (pipeOpt.isPresent()) {
            PipelineState state = pipeOpt.get().state();
            if (state == PipelineState.LOADING || state == PipelineState.ACTIVE) {
                try {
                    pipelineLifecycleManager.failPipeline(pipelineId, reason);
                } catch (IllegalStateException ignored) {
                    // Concurrent state transition already handled failure.
                }
            }
        }
    }

    private void onRemoteTokenEvent(RemoteTokenEvent event) {
        ActiveSession active = activeSessions.get(event.sessionId());
        if (active != null && event.generation() != active.generation) {
            return;
        }
        try {
            TokenEvent domainEvent = new TokenEvent(
                    event.tokenId(),
                    event.sequencePos(),
                    event.isFinal(),
                    event.finishReason(),
                    Instant.now());
            orchestrator.recordTokenEvent(event.sessionId(), domainEvent, event.textChunk());
        } catch (NoSuchElementException ignored) {
            // Session is not managed by JobOrchestrator.
        }
        if (event.isFinal() && active != null) {
            activeSessions.remove(event.sessionId(), active);
        }
    }

    private WorkerSnapshot toWorkerSnapshot(NodeView node) {
        String nodeId = node.nodeId();
        boolean connected = mtlsServer.isNodeConnected(nodeId);
        WorkerState workerState;
        if (!connected || node.state() == NodeState.OFFLINE || node.certificateRevoked()) {
            workerState = WorkerState.DISCONNECTED;
        } else if (node.quarantined() || node.state() == NodeState.UNHEALTHY) {
            workerState = WorkerState.ERROR;
        } else if (node.state() == NodeState.DRAINING) {
            workerState = WorkerState.MAINTENANCE;
        } else {
            workerState = WorkerState.AVAILABLE;
        }

        NodeCapabilities caps = node.capabilities();
        long ramTotal = (caps != null && caps.ramTotalBytes() > 0L) ? caps.ramTotalBytes() : DEFAULT_RAM_BYTES;
        long ramAvail = (caps != null && caps.ramTotalBytes() > 0L)
                ? (node.latestResources() != null
                        ? Math.max(0L, ramTotal - Math.min(ramTotal, node.latestResources().ramUsedBytes()))
                        : Math.min(ramTotal, caps.ramAvailableBytes()))
                : ramTotal;

        long vramTotal;
        long vramAvail;
        if (caps != null && caps.vramTotalBytes() > 0L) {
            vramTotal = caps.vramTotalBytes();
            vramAvail = node.latestResources() != null
                    ? Math.max(0L, vramTotal - Math.min(vramTotal, node.latestResources().vramUsedBytes()))
                    : (caps.vramAvailableBytes() > 0L
                            ? Math.min(vramTotal, caps.vramAvailableBytes())
                            : vramTotal);
        } else if (caps != null && caps.ramTotalBytes() > 0L) {
            vramTotal = ramTotal;
            vramAvail = ramAvail;
        } else {
            vramTotal = 0L;
            vramAvail = 0L;
        }
        long vramUsed = Math.max(0L, vramTotal - vramAvail);

        int activeSessionCount = 0;
        for (WorkerStatus ws : node.workerStatuses()) {
            activeSessionCount += ws.activeSessions();
        }
        int maxConcurrent = (caps != null && caps.maxConcurrentSessions() > 0)
                ? caps.maxConcurrentSessions()
                : Math.max(4, activeSessionCount + 1);

        PeerEndpoint endpoint = mtlsServer.getNodeDataEndpoint(nodeId).orElse(null);
        String p2pHost = (endpoint != null && endpoint.host() != null && !endpoint.host().isBlank())
                ? endpoint.host()
                : "127.0.0.1";
        int p2pPort = (endpoint != null && endpoint.port() > 0) ? endpoint.port() : DEFAULT_P2P_PORT;
        Instant lastSeen = node.lastHeartbeat() != null ? node.lastHeartbeat() : Instant.now();

        return new WorkerSnapshot(
                nodeId,
                workerState,
                vramTotal,
                vramUsed,
                ramTotal,
                ramAvail,
                activeSessionCount,
                maxConcurrent,
                p2pHost,
                p2pPort,
                lastSeen);
    }

    private String resolveNodeId(String workerId) {
        return workerToNodeId.getOrDefault(workerId, workerId);
    }

    private String resolveBackend(String nodeId) {
        return nodeManager.getNode(nodeId)
                .map(NodeView::capabilities)
                .map(NodeCapabilities::computeBackend)
                .filter(b -> b != null && !b.isBlank())
                .orElse("cpu");
    }

    private static void requireNonBlank(String value, String field) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(field + " must not be null or blank");
        }
    }
}
