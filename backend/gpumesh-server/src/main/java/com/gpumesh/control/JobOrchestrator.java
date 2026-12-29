package com.gpumesh.control;

import com.gpumesh.model.DomainTypes.ChatMessage;
import com.gpumesh.model.DomainTypes.ExecutionStatus;
import com.gpumesh.model.DomainTypes.ExecutionSummary;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerMetrics;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.scheduler.GpuPlacementPlanner;
import com.gpumesh.scheduler.KvAdmissionController;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.scheduler.PipelineScheduler.InsufficientVramException;
import com.gpumesh.scheduler.PipelineScheduler.ModelRequirements;
import com.gpumesh.telemetry.TelemetryHub;
import com.gpumesh.tokenizer.TokenizerService;

import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.Deque;
import java.util.EnumMap;
import java.util.EnumSet;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.function.Consumer;

/**
 * Thread-safe coordinator combining the worker registry, {@link PipelineScheduler},
 * {@link TelemetryHub}, and v1.2-frozen inference session state machine.
 */
public final class JobOrchestrator {

    private static final String DEFAULT_MODEL_VERSION = "1.0.0";
    private static final long MAX_DEFAULT_SAFETY_MARGIN_BYTES = 256L * 1024L * 1024L;
    private static final int DEFAULT_MAX_RECOVERY_ATTEMPTS = 2;

    private static final Set<SessionState> TERMINAL_STATES = EnumSet.of(
            SessionState.COMPLETED,
            SessionState.EVICTED,
            SessionState.ALLOCATION_FAILED,
            SessionState.PREFILL_FAILED,
            SessionState.CANCELLED,
            SessionState.EXPIRED);
    private static final Map<SessionState, Set<SessionState>> ALLOWED_TRANSITIONS = buildTransitionTable();

    /** Result returned when a raw prompt job is accepted and scheduled. */
    public record JobSubmissionResult(
            String sessionId,
            String jobId,
            SessionState state,
            PipelineAssignment pipeline
    ) {
        public JobSubmissionResult {
            requireNonBlank(sessionId, "sessionId");
            requireNonBlank(jobId, "jobId");
            Objects.requireNonNull(state, "state must not be null");
            Objects.requireNonNull(pipeline, "pipeline must not be null");
        }
    }

    /** Detokenized UTF-8 token chunk payload pushed to session stream subscribers. */
    public record TokenChunkPayload(
            String sessionId,
            int sequencePos,
            String textChunk,
            boolean isFinal,
            FinishReason finishReason
    ) {
        public TokenChunkPayload {
            requireNonBlank(sessionId, "sessionId");
            if (sequencePos < 0) {
                throw new IllegalArgumentException("sequencePos must be >= 0");
            }
            Objects.requireNonNull(textChunk, "textChunk must not be null");
            Objects.requireNonNull(finishReason, "finishReason must not be null");
        }
    }

    /** Enriched worker view merging capacity snapshot, telemetry metrics, and active role. */
    public record WorkerView(
            WorkerSnapshot snapshot,
            WorkerMetrics latestMetrics,
            StageRole assignedRole,
            String computeBackend
    ) {
        public WorkerView {
            Objects.requireNonNull(snapshot, "snapshot must not be null");
        }
    }

    /** Summary view exposing both {@link ExecutionSummary} and the current {@link SessionState}. */
    public record SessionSummaryView(
            ExecutionSummary summary,
            SessionState sessionState,
            boolean terminal
    ) {
        public SessionSummaryView {
            Objects.requireNonNull(summary, "summary must not be null");
            Objects.requireNonNull(sessionState, "sessionState must not be null");
        }
    }

    /** Optional per-job GPU selection passed down to local/worker launchers. */
    public record GpuSelection(
            String backend,
            Integer mainGpu,
            Integer gpuLayers
    ) {
        public GpuSelection {
            if (backend != null && !backend.isBlank()) {
                String normalized = backend.trim().toLowerCase(java.util.Locale.ROOT);
                if (!normalized.equals("auto") && !normalized.equals("cpu")
                        && !normalized.equals("cuda") && !normalized.equals("vulkan")) {
                    throw new IllegalArgumentException("Invalid gpuBackend: " + backend);
                }
                backend = normalized;
            } else {
                backend = null;
            }
            if (mainGpu != null && mainGpu < -1) {
                throw new IllegalArgumentException("mainGpu must be >= -1");
            }
        }
    }

    /** Prompt execution request handed to a {@link JobDispatcher} after scheduling. */
    public record JobDispatch(
            String sessionId,
            String jobId,
            String modelId,
            int[] promptTokens,
            SamplingConfig sampling,
            StopConfig stop,
            PipelineAssignment pipeline,
            int sequencePosOffset,
            GpuSelection gpuSelection
    ) {
        public JobDispatch(
                String sessionId,
                String jobId,
                String modelId,
                int[] promptTokens,
                SamplingConfig sampling,
                StopConfig stop,
                PipelineAssignment pipeline
        ) {
            this(sessionId, jobId, modelId, promptTokens, sampling, stop, pipeline, 0, null);
        }

        public JobDispatch(
                String sessionId,
                String jobId,
                String modelId,
                int[] promptTokens,
                SamplingConfig sampling,
                StopConfig stop,
                PipelineAssignment pipeline,
                int sequencePosOffset
        ) {
            this(sessionId, jobId, modelId, promptTokens, sampling, stop, pipeline, sequencePosOffset, null);
        }

        public JobDispatch {
            requireNonBlank(sessionId, "sessionId");
            requireNonBlank(jobId, "jobId");
            requireNonBlank(modelId, "modelId");
            promptTokens = promptTokens != null ? promptTokens.clone() : new int[0];
            Objects.requireNonNull(sampling, "sampling must not be null");
            Objects.requireNonNull(stop, "stop must not be null");
            Objects.requireNonNull(pipeline, "pipeline must not be null");
            if (sequencePosOffset < 0) {
                throw new IllegalArgumentException("sequencePosOffset must be >= 0");
            }
        }

        @Override
        public int[] promptTokens() {
            return promptTokens.clone();
        }
    }

    /** Result of reporting a worker failure and attempting ADR-010 session recovery. */
    public record WorkerFailureReport(
            String workerId,
            WorkerState workerState,
            List<String> affectedSessionIds,
            List<String> recoveredSessionIds,
            List<String> failedSessionIds
    ) {
        public WorkerFailureReport {
            requireNonBlank(workerId, "workerId");
            Objects.requireNonNull(workerState, "workerState must not be null");
            affectedSessionIds = List.copyOf(Objects.requireNonNull(affectedSessionIds, "affectedSessionIds must not be null"));
            recoveredSessionIds = List.copyOf(Objects.requireNonNull(recoveredSessionIds, "recoveredSessionIds must not be null"));
            failedSessionIds = List.copyOf(Objects.requireNonNull(failedSessionIds, "failedSessionIds must not be null"));
        }
    }

    /** Bridges scheduled sessions to the process or network layer that runs them on workers. */
    public interface JobDispatcher {
        void dispatch(JobDispatch dispatch);

        default void cancel(String sessionId) {
            // Optional hook for dispatchers that can stop in-flight worker work.
        }
    }
    private static final class WorkerEntry {
        private volatile WorkerSnapshot snapshot;
        private volatile String computeBackend;

        WorkerEntry(WorkerSnapshot snapshot, String computeBackend) {
            this.snapshot = snapshot;
            this.computeBackend = computeBackend;
        }
    }

    private static final class TokenSubscriber {
        private record PendingEvent(TokenChunkPayload chunk, boolean close) {
        }

        final Consumer<TokenChunkPayload> onChunk;
        final Runnable onClose;
        private final Deque<PendingEvent> pending = new ArrayDeque<>();
        private boolean activated;

        TokenSubscriber(
                Consumer<TokenChunkPayload> onChunk,
                Runnable onClose,
                List<TokenChunkPayload> replay) {
            this.onChunk = onChunk;
            this.onClose = onClose;
            for (TokenChunkPayload chunk : replay) {
                pending.add(new PendingEvent(chunk, false));
            }
        }

        /** Delivers a chunk in order, or queues it until {@link #activate()} replays past chunks. */
        synchronized void deliver(TokenChunkPayload payload) {
            deliverNowOrQueue(new PendingEvent(payload, false));
        }

        /** Signals the end of the stream after all earlier chunks. */
        synchronized void close() {
            deliverNowOrQueue(new PendingEvent(null, true));
        }

        /** Replays retained chunks and queued events, then switches to live delivery. */
        void activate() {
            synchronized (this) {
                activated = true;
                PendingEvent event;
                while ((event = pending.poll()) != null) {
                    dispatch(event);
                }
            }
        }

        private void deliverNowOrQueue(PendingEvent event) {
            if (!activated) {
                pending.add(event);
                return;
            }
            dispatch(event);
        }

        private void dispatch(PendingEvent event) {
            try {
                if (event.close()) {
                    onClose.run();
                } else {
                    onChunk.accept(event.chunk());
                }
            } catch (RuntimeException ignored) {
                // Best-effort fan-out: one failing listener must not break token ingestion.
            }
        }
    }

    private static final class SessionRecord {
        final String sessionId;
        final String jobId;
        final String modelId;
        @SuppressWarnings("unused")
        final String rawPrompt;
        final SamplingConfig sampling;
        final StopConfig stop;
        final int[] promptTokens;
        final int promptTokenCount;
        final ModelRequirements requirements;
        final int maxRecoveryAttempts;
        final Instant startedAt;
        final GpuSelection gpuSelection;
        final CopyOnWriteArrayList<TokenSubscriber> subscribers = new CopyOnWriteArrayList<>();
        final List<TokenChunkPayload> emittedChunks = new ArrayList<>();
        final List<Integer> committedTokenIds = new ArrayList<>();
        final StringBuilder generatedText = new StringBuilder();

        SessionState state = SessionState.CREATED;
        PipelineAssignment pipeline;
        Instant firstTokenAt;
        Instant completedAt;
        int generatedTokens;
        int recoveryCount;
        FinishReason finishReason = FinishReason.UNSPECIFIED;
        ExecutionSummary finalSummary;

        SessionRecord(
                String sessionId,
                String jobId,
                String modelId,
                String rawPrompt,
                SamplingConfig sampling,
                StopConfig stop,
                int[] promptTokens,
                ModelRequirements requirements,
                int maxRecoveryAttempts,
                Instant startedAt
        ) {
            this(sessionId, jobId, modelId, rawPrompt, sampling, stop, promptTokens,
                    requirements, maxRecoveryAttempts, startedAt, null);
        }

        SessionRecord(
                String sessionId,
                String jobId,
                String modelId,
                String rawPrompt,
                SamplingConfig sampling,
                StopConfig stop,
                int[] promptTokens,
                ModelRequirements requirements,
                int maxRecoveryAttempts,
                Instant startedAt,
                GpuSelection gpuSelection
        ) {
            this.sessionId = sessionId;
            this.jobId = jobId;
            this.modelId = modelId;
            this.rawPrompt = rawPrompt;
            this.sampling = sampling;
            this.stop = stop;
            this.promptTokens = promptTokens != null ? promptTokens.clone() : new int[0];
            this.promptTokenCount = this.promptTokens.length;
            this.requirements = requirements;
            this.maxRecoveryAttempts = maxRecoveryAttempts;
            this.startedAt = startedAt;
            this.gpuSelection = gpuSelection;
        }

        void transitionTo(SessionState next) {
            Set<SessionState> allowed = ALLOWED_TRANSITIONS.getOrDefault(state, Set.of());
            if (!allowed.contains(next)) {
                throw new IllegalStateException("Illegal session transition: " + state + " -> " + next);
            }
            this.state = next;
        }

        boolean isTerminal() {
            return TERMINAL_STATES.contains(state);
        }

        ExecutionSummary buildSummary(Instant effectiveCompletedAt, ExecutionStatus status, FinishReason reason) {
            Instant safeCompleted = effectiveCompletedAt.isBefore(startedAt) ? startedAt : effectiveCompletedAt;
            double prefillMs = firstTokenAt != null ? elapsedMs(startedAt, firstTokenAt) : 0.0;
            double decodeMs = firstTokenAt != null ? elapsedMs(firstTokenAt, safeCompleted) : 0.0;
            double avgTokPerSec;
            if (generatedTokens <= 0) {
                avgTokPerSec = 0.0;
            } else if (decodeMs > 0.0) {
                avgTokPerSec = generatedTokens / (decodeMs / 1000.0);
            } else {
                double totalMs = elapsedMs(startedAt, safeCompleted);
                avgTokPerSec = totalMs > 0.0 ? generatedTokens / (totalMs / 1000.0) : 0.0;
            }
            return new ExecutionSummary(
                    sessionId,
                    jobId,
                    modelId,
                    status,
                    reason,
                    promptTokenCount,
                    generatedTokens,
                    prefillMs,
                    decodeMs,
                    avgTokPerSec,
                    recoveryCount,
                    startedAt,
                    safeCompleted);
        }
    }

    private final PipelineScheduler scheduler;
    private final TelemetryHub telemetryHub;
    private final TokenizerService tokenizerService;
    private final ConcurrentHashMap<String, WorkerEntry> workers = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, SessionRecord> sessions = new ConcurrentHashMap<>();
    private volatile JobDispatcher dispatcher;
    private volatile KvAdmissionController kvAdmissionController = new KvAdmissionController();
    private volatile int defaultTotalLayers = 32;
    private volatile long defaultWeightsBytes = 1024L * 1024L * 1024L;
    private volatile long defaultGlobalsBytes = 128L * 1024L * 1024L;
    private volatile long defaultKvBytes = 256L * 1024L * 1024L;

    public JobOrchestrator() {
        this(new PipelineScheduler(), new TelemetryHub(), null);
    }

    public JobOrchestrator(PipelineScheduler scheduler, TelemetryHub telemetryHub) {
        this(scheduler, telemetryHub, null);
    }

    public JobOrchestrator(
            PipelineScheduler scheduler,
            TelemetryHub telemetryHub,
            TokenizerService tokenizerService
    ) {
        this.scheduler = Objects.requireNonNull(scheduler, "scheduler must not be null");
        this.telemetryHub = Objects.requireNonNull(telemetryHub, "telemetryHub must not be null");
        this.tokenizerService = tokenizerService;
    }

    public PipelineScheduler scheduler() {
        return scheduler;
    }

    public TelemetryHub telemetryHub() {
        return telemetryHub;
    }

    public TokenizerService tokenizerService() {
        return tokenizerService;
    }

    /** Installs the dispatcher that sends scheduled sessions to workers. */
    public void setDispatcher(JobDispatcher dispatcher) {
        this.dispatcher = dispatcher;
    }

    /** Returns the KV admission controller shared with the control-plane server. */
    public KvAdmissionController kvAdmissionController() {
        return kvAdmissionController;
    }

    /** Installs the KV admission controller that owns session KV reservations. */
    public void setKvAdmissionController(KvAdmissionController kvAdmissionController) {
        this.kvAdmissionController = Objects.requireNonNull(
                kvAdmissionController, "kvAdmissionController must not be null");
    }

    /** Plans partial GPU layer offload via {@link GpuPlacementPlanner} (§10.5). */
    public GpuPlacementPlanner.OffloadPlan planGpuPlacement(
            GpuPlacementPlanner.ModelArchitecture architecture,
            GpuPlacementPlanner.NodeGpuCapacity node,
            int assignedLayers,
            long bytesPerLayer,
            long kvReserveBytes
    ) {
        return GpuPlacementPlanner.planPartialOffload(
                architecture, node, assignedLayers, bytesPerLayer, kvReserveBytes);
    }

    private void releaseKvReservation(String sessionId) {
        KvAdmissionController controller = this.kvAdmissionController;
        if (controller == null) {
            return;
        }
        try {
            controller.releaseSession(sessionId);
        } catch (RuntimeException ignored) {
            // Releasing an untracked or already released reservation is a no-op.
        }
    }

    /** Sets the model size defaults used when a job request omits these fields. */
    public void setModelDefaults(int totalLayers, long weightsBytes, long globalsBytes, long kvBytes) {
        if (totalLayers <= 0) {
            throw new IllegalArgumentException("totalLayers must be > 0");
        }
        if (weightsBytes <= 0 || globalsBytes < 0 || kvBytes < 0) {
            throw new IllegalArgumentException("byte defaults must be valid (weights > 0, others >= 0)");
        }
        this.defaultTotalLayers = totalLayers;
        this.defaultWeightsBytes = weightsBytes;
        this.defaultGlobalsBytes = globalsBytes;
        this.defaultKvBytes = kvBytes;
    }

    public int defaultTotalLayers() {
        return defaultTotalLayers;
    }

    public long defaultWeightsBytes() {
        return defaultWeightsBytes;
    }

    public long defaultGlobalsBytes() {
        return defaultGlobalsBytes;
    }

    public long defaultKvBytes() {
        return defaultKvBytes;
    }

    /** Registers or updates a worker capacity snapshot in the coordinator registry. */
    public void registerWorker(WorkerSnapshot snapshot) {
        registerWorker(snapshot, null);
    }

    /** Registers or updates a worker capacity snapshot with optional compute backend metadata. */
    public void registerWorker(WorkerSnapshot snapshot, String computeBackend) {
        Objects.requireNonNull(snapshot, "snapshot must not be null");
        String normalizedBackend = (computeBackend == null || computeBackend.isBlank()) ? null : computeBackend;
        workers.put(snapshot.workerId(), new WorkerEntry(snapshot, normalizedBackend));
        telemetryHub.updateWorkerState(snapshot.workerId(), snapshot.state());
    }

    /** Records a worker heartbeat, optionally updating state and ingesting telemetry metrics. */
    public WorkerSnapshot recordHeartbeat(String workerId, WorkerState state, WorkerMetrics metricsOpt) {
        requireNonBlank(workerId, "workerId");
        WorkerEntry entry = workers.get(workerId);
        if (entry == null) {
            throw new NoSuchElementException("Unknown worker: " + workerId);
        }
        if (metricsOpt != null && !metricsOpt.workerId().equals(workerId)) {
            throw new IllegalArgumentException(
                    "metrics.workerId (" + metricsOpt.workerId() + ") does not match path workerId (" + workerId + ")");
        }

        WorkerSnapshot updated;
        synchronized (entry) {
            WorkerSnapshot current = entry.snapshot;
            WorkerState nextState = state != null ? state : current.state();
            if (metricsOpt != null) {
                long ramAvailable = Math.max(0L, current.ramTotalBytes() - Math.min(current.ramTotalBytes(), metricsOpt.ramUsedBytes()));
                updated = new WorkerSnapshot(
                        current.workerId(),
                        nextState,
                        metricsOpt.vramTotalBytes(),
                        metricsOpt.vramUsedBytes(),
                        current.ramTotalBytes(),
                        ramAvailable,
                        metricsOpt.activeSessions(),
                        Math.max(current.maxConcurrentSessions(), Math.max(1, metricsOpt.activeSessions())),
                        current.p2pHost(),
                        current.p2pPort(),
                        metricsOpt.recordedAt());
            } else {
                updated = new WorkerSnapshot(
                        current.workerId(),
                        nextState,
                        current.vramTotalBytes(),
                        current.vramUsedBytes(),
                        current.ramTotalBytes(),
                        current.ramAvailableBytes(),
                        current.activeSessions(),
                        current.maxConcurrentSessions(),
                        current.p2pHost(),
                        current.p2pPort(),
                        Instant.now());
            }
            entry.snapshot = updated;
        }

        if (metricsOpt != null) {
            telemetryHub.record(metricsOpt, updated.state());
        } else {
            telemetryHub.updateWorkerState(workerId, updated.state());
        }
        return updated;
    }

    /** Marks workers whose last heartbeat is older than {@code maxAge} as {@link WorkerState#DISCONNECTED}. */
    public List<String> evictStaleWorkers(Duration maxAge) {
        return sweepStaleWorkers(maxAge, Instant.now());
    }

    /**
     * Marks workers whose last heartbeat is older than {@code maxAge} relative to {@code now}
     * as {@link WorkerState#DISCONNECTED}, returning the newly disconnected worker IDs.
     */
    public List<String> sweepStaleWorkers(Duration maxAge, Instant now) {
        Objects.requireNonNull(maxAge, "maxAge must not be null");
        Objects.requireNonNull(now, "now must not be null");
        if (maxAge.isNegative()) {
            throw new IllegalArgumentException("maxAge must not be negative");
        }
        Instant cutoff = now.minus(maxAge);
        List<String> stale = new ArrayList<>();

        for (Map.Entry<String, WorkerEntry> mapEntry : workers.entrySet()) {
            WorkerEntry entry = mapEntry.getValue();
            boolean changed = false;
            synchronized (entry) {
                WorkerSnapshot current = entry.snapshot;
                if (current.state() != WorkerState.DISCONNECTED && current.lastSeen().isBefore(cutoff)) {
                    entry.snapshot = new WorkerSnapshot(
                            current.workerId(),
                            WorkerState.DISCONNECTED,
                            current.vramTotalBytes(),
                            current.vramUsedBytes(),
                            current.ramTotalBytes(),
                            current.ramAvailableBytes(),
                            current.activeSessions(),
                            current.maxConcurrentSessions(),
                            current.p2pHost(),
                            current.p2pPort(),
                            current.lastSeen());
                    changed = true;
                }
            }
            if (changed) {
                telemetryHub.updateWorkerState(mapEntry.getKey(), WorkerState.DISCONNECTED);
                stale.add(mapEntry.getKey());
            }
        }
        stale.sort(String::compareTo);
        return List.copyOf(stale);
    }

    /**
     * Validates a raw prompt submission, schedules a pipeline via {@link PipelineScheduler},
     * and transitions the session through {@code CREATED -> ALLOCATING -> PREFILLING}.
     */
    public JobSubmissionResult submitJob(
            String modelId,
            String rawPrompt,
            int totalLayers,
            long weightsBytes,
            long globalsBytes,
            long kvBytes,
            SamplingConfig sampling,
            StopConfig stop
    ) {
        return submitJob(modelId, rawPrompt, totalLayers, weightsBytes, globalsBytes, kvBytes,
                sampling, stop, null);
    }

    public JobSubmissionResult submitJob(
            String modelId,
            String rawPrompt,
            int totalLayers,
            long weightsBytes,
            long globalsBytes,
            long kvBytes,
            SamplingConfig sampling,
            StopConfig stop,
            GpuSelection gpuSelection
    ) {
        return submitJob(modelId, rawPrompt, totalLayers, weightsBytes, globalsBytes, kvBytes,
                sampling, stop, gpuSelection, List.of());
    }

    public JobSubmissionResult submitJob(
            String modelId,
            String rawPrompt,
            int totalLayers,
            long weightsBytes,
            long globalsBytes,
            long kvBytes,
            SamplingConfig sampling,
            StopConfig stop,
            GpuSelection gpuSelection,
            List<ChatMessage> messages
    ) {
        requireNonBlank(modelId, "modelId");
        requireNonBlank(rawPrompt, "prompt");
        Objects.requireNonNull(sampling, "sampling must not be null");
        Objects.requireNonNull(stop, "stop must not be null");

        long safetyMarginBytes = Math.min(MAX_DEFAULT_SAFETY_MARGIN_BYTES, Math.max(0L, weightsBytes / 16L));
        ModelRequirements requirements = new ModelRequirements(
                modelId,
                DEFAULT_MODEL_VERSION,
                totalLayers,
                weightsBytes,
                globalsBytes,
                kvBytes,
                safetyMarginBytes);

        String sessionId = "sess-" + UUID.randomUUID();
        String jobId = "job-" + UUID.randomUUID();
        Instant now = Instant.now();

        int[] promptTokens = tokenizerService != null
                ? tokenizerService.tokenizePrompt(modelId, rawPrompt, sampling, stop,
                        messages == null ? List.of() : messages)
                : new int[0];

        SessionRecord record = new SessionRecord(
                sessionId, jobId, modelId, rawPrompt, sampling, stop, promptTokens,
                requirements, DEFAULT_MAX_RECOVERY_ATTEMPTS, now, gpuSelection);
        PipelineAssignment pipeline;

        synchronized (record) {
            record.transitionTo(SessionState.ALLOCATING);
            sessions.put(sessionId, record);
            try {
                pipeline = scheduler.plan(sessionId, 0, requirements, listWorkers());
            } catch (InsufficientVramException ex) {
                record.transitionTo(SessionState.ALLOCATION_FAILED);
                record.completedAt = Instant.now();
                record.finishReason = FinishReason.ERROR;
                record.finalSummary = record.buildSummary(
                        record.completedAt, ExecutionStatus.FAILED, FinishReason.ERROR);
                throw ex;
            }
            record.pipeline = pipeline;
            record.transitionTo(SessionState.PREFILLING);
        }

        JobDispatcher activeDispatcher = this.dispatcher;
        if (activeDispatcher != null) {
            JobDispatch dispatch = new JobDispatch(
                    sessionId, jobId, modelId, promptTokens, sampling, stop, pipeline, 0, gpuSelection);
            try {
                activeDispatcher.dispatch(dispatch);
            } catch (RuntimeException ex) {
                failSession(sessionId, FinishReason.ERROR,
                        "Failed to dispatch session to workers: " + ex.getMessage());
            }
        }

        return new JobSubmissionResult(sessionId, jobId, SessionState.PREFILLING, pipeline);
    }

    /**
     * Moves a non-terminal session to a failure state, pushes a final error chunk
     * to subscribers, closes them, and records the final summary.
     */
    public void failSession(String sessionId, FinishReason reason, String errorMessage) {
        requireNonBlank(sessionId, "sessionId");
        Objects.requireNonNull(reason, "reason must not be null");
        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            return;
        }
        releaseKvReservation(sessionId);

        TokenChunkPayload payload;
        List<TokenSubscriber> notifyList;
        synchronized (record) {
            if (record.isTerminal()) {
                return;
            }
            if (record.state == SessionState.PREFILLING || record.state == SessionState.READY) {
                record.transitionTo(SessionState.PREFILL_FAILED);
            } else if (record.state == SessionState.ALLOCATING || record.state == SessionState.DECODING) {
                record.transitionTo(SessionState.WORKER_LOST);
                record.transitionTo(SessionState.RECOVERY_REQUIRED);
                record.transitionTo(SessionState.EXPIRED);
            } else if (record.state == SessionState.WORKER_LOST) {
                record.transitionTo(SessionState.RECOVERY_REQUIRED);
                record.transitionTo(SessionState.EXPIRED);
            } else {
                record.transitionTo(SessionState.EXPIRED);
            }
            record.finishReason = reason;
            record.completedAt = Instant.now();
            record.finalSummary = record.buildSummary(
                    record.completedAt, ExecutionStatus.FAILED, reason);
            payload = new TokenChunkPayload(
                    sessionId,
                    Math.max(0, record.generatedTokens),
                    "",
                    true,
                    reason);
            record.emittedChunks.add(payload);
            notifyList = new ArrayList<>(record.subscribers);
            record.subscribers.clear();
        }

        for (TokenSubscriber sub : notifyList) {
            sub.deliver(payload);
            sub.close();
        }
    }

    /**
     * Marks {@code workerId} as {@link WorkerState#ERROR}, cancels any active pipeline using it,
     * and attempts ADR-010 recovery (replaying prompt + committed tokens on remaining workers)
     * while keeping stream subscribers open.
     */
    public WorkerFailureReport reportWorkerFailure(String workerId, String reason) {
        requireNonBlank(workerId, "workerId");
        WorkerEntry entry = workers.get(workerId);
        if (entry == null) {
            throw new NoSuchElementException("Unknown worker: " + workerId);
        }

        synchronized (entry) {
            WorkerSnapshot current = entry.snapshot;
            entry.snapshot = new WorkerSnapshot(
                    current.workerId(),
                    WorkerState.ERROR,
                    current.vramTotalBytes(),
                    current.vramUsedBytes(),
                    current.ramTotalBytes(),
                    current.ramAvailableBytes(),
                    current.activeSessions(),
                    current.maxConcurrentSessions(),
                    current.p2pHost(),
                    current.p2pPort(),
                    Instant.now());
        }
        telemetryHub.updateWorkerState(workerId, WorkerState.ERROR);

        List<SessionRecord> candidates = new ArrayList<>(sessions.values());
        candidates.sort(Comparator.comparing(r -> r.sessionId));

        List<String> affectedSessionIds = new ArrayList<>();
        List<String> recoveredSessionIds = new ArrayList<>();
        List<String> failedSessionIds = new ArrayList<>();
        JobDispatcher activeDispatcher = this.dispatcher;

        for (SessionRecord record : candidates) {
            String sessionId = record.sessionId;
            boolean claimed = false;
            synchronized (record) {
                if (!record.isTerminal()
                        && record.state != SessionState.WORKER_LOST
                        && record.state != SessionState.RECOVERY_REQUIRED
                        && record.pipeline != null
                        && pipelineIncludesWorker(record.pipeline, workerId)) {
                    record.transitionTo(SessionState.WORKER_LOST);
                    record.transitionTo(SessionState.RECOVERY_REQUIRED);
                    claimed = true;
                }
            }
            if (!claimed) {
                continue;
            }

            affectedSessionIds.add(sessionId);

            if (activeDispatcher != null) {
                try {
                    activeDispatcher.cancel(sessionId);
                } catch (RuntimeException ignored) {
                    // Best-effort cancellation of failing pipeline before re-dispatch.
                }
            }

            JobDispatch recoveryDispatch = null;
            TokenChunkPayload terminalPayload = null;
            List<TokenSubscriber> notifyList = List.of();
            boolean completedInPlace = false;

            synchronized (record) {
                if (record.isTerminal() || record.state != SessionState.RECOVERY_REQUIRED) {
                    failedSessionIds.add(sessionId);
                    continue;
                }
                if (record.committedTokenIds.size() >= record.stop.maxTokens()) {
                    record.transitionTo(SessionState.DECODING);
                    record.transitionTo(SessionState.COMPLETED);
                    record.finishReason = FinishReason.MAX_TOKENS;
                    record.completedAt = Instant.now();
                    record.finalSummary = record.buildSummary(
                            record.completedAt, ExecutionStatus.COMPLETED, FinishReason.MAX_TOKENS);
                    terminalPayload = new TokenChunkPayload(
                            sessionId,
                            Math.max(0, record.generatedTokens),
                            "",
                            true,
                            FinishReason.MAX_TOKENS);
                    record.emittedChunks.add(terminalPayload);
                    notifyList = new ArrayList<>(record.subscribers);
                    record.subscribers.clear();
                    completedInPlace = true;
                } else if (record.recoveryCount < record.maxRecoveryAttempts) {
                    try {
                        PipelineAssignment newPipeline = scheduler.plan(
                                sessionId,
                                record.recoveryCount + 1,
                                record.requirements,
                                listWorkers());
                        record.transitionTo(SessionState.ALLOCATING);
                        record.pipeline = newPipeline;
                        record.recoveryCount++;
                        record.transitionTo(SessionState.PREFILLING);

                        int committedCount = record.committedTokenIds.size();
                        int[] combinedPrompt = concatPromptAndCommitted(
                                record.promptTokens, record.committedTokenIds);
                        int remainingMaxTokens = Math.max(1, record.stop.maxTokens() - committedCount);
                        StopConfig remainingStop = new StopConfig(
                                record.stop.eosTokenIds(),
                                remainingMaxTokens,
                                record.stop.stopSequences());
                        recoveryDispatch = new JobDispatch(
                                sessionId,
                                record.jobId,
                                record.modelId,
                                combinedPrompt,
                                record.sampling,
                                remainingStop,
                                newPipeline,
                                committedCount,
                                record.gpuSelection);
                    } catch (RuntimeException ex) {
                        terminalPayload = expireUnrecoverableLocked(record);
                        notifyList = new ArrayList<>(record.subscribers);
                        record.subscribers.clear();
                    }
                } else {
                    terminalPayload = expireUnrecoverableLocked(record);
                    notifyList = new ArrayList<>(record.subscribers);
                    record.subscribers.clear();
                }
            }

            if (completedInPlace) {
                releaseKvReservation(sessionId);
                deliverTerminalAndClose(notifyList, terminalPayload);
                recoveredSessionIds.add(sessionId);
                continue;
            }

            if (recoveryDispatch != null) {
                boolean dispatchSucceeded = true;
                if (activeDispatcher != null) {
                    try {
                        activeDispatcher.dispatch(recoveryDispatch);
                    } catch (RuntimeException ex) {
                        dispatchSucceeded = false;
                        synchronized (record) {
                            if (!record.isTerminal()) {
                                terminalPayload = expireUnrecoverableLocked(record);
                                notifyList = new ArrayList<>(record.subscribers);
                                record.subscribers.clear();
                            }
                        }
                        if (terminalPayload != null) {
                            deliverTerminalAndClose(notifyList, terminalPayload);
                        }
                    }
                }
                if (dispatchSucceeded) {
                    recoveredSessionIds.add(sessionId);
                } else {
                    releaseKvReservation(sessionId);
                    failedSessionIds.add(sessionId);
                }
            } else {
                if (terminalPayload != null) {
                    releaseKvReservation(sessionId);
                    deliverTerminalAndClose(notifyList, terminalPayload);
                }
                failedSessionIds.add(sessionId);
            }
        }

        return new WorkerFailureReport(
                workerId,
                WorkerState.ERROR,
                affectedSessionIds,
                recoveredSessionIds,
                failedSessionIds);
    }

    /**
     * Transitions an active session to {@link SessionState#CANCELLED}, finalizes its summary,
     * and notifies/closes all token stream subscribers.
     */
    public Optional<SessionState> cancelSession(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            return Optional.empty();
        }
        releaseKvReservation(sessionId);

        List<TokenSubscriber> toClose = List.of();
        SessionState resultingState;
        synchronized (record) {
            if (record.isTerminal()) {
                return Optional.of(record.state);
            }
            record.transitionTo(SessionState.CANCELLED);
            record.finishReason = FinishReason.CANCELLED;
            record.completedAt = Instant.now();
            record.finalSummary = record.buildSummary(
                    record.completedAt, ExecutionStatus.CANCELLED, FinishReason.CANCELLED);
            resultingState = record.state;
            toClose = new ArrayList<>(record.subscribers);
            record.subscribers.clear();
        }

        for (TokenSubscriber sub : toClose) {
            sub.close();
        }
        JobDispatcher activeDispatcher = this.dispatcher;
        if (activeDispatcher != null) {
            try {
                activeDispatcher.cancel(sessionId);
            } catch (RuntimeException ignored) {
                // Cancellation of the session already succeeded in the coordinator.
            }
        }
        return Optional.of(resultingState);
    }

    /**
     * Ingests a generated token event, detokenizing via the configured {@link TokenizerService}
     * and enforcing Coordinator-side {@link StopConfig#stopSequences()}.
     */
    public void ingestTokenEvent(String sessionId, TokenEvent event) {
        recordTokenEvent(sessionId, event, null);
    }

    /**
     * Ingests a generated token event with an optional pre-decoded UTF-8 chunk.
     */
    public void ingestTokenEvent(String sessionId, TokenEvent event, String utf8Chunk) {
        recordTokenEvent(sessionId, event, utf8Chunk);
    }

    /**
     * Records a generated token event using the configured {@link TokenizerService}
     * to detokenize {@code event.tokenId()} into UTF-8.
     */
    public void recordTokenEvent(String sessionId, TokenEvent event) {
        recordTokenEvent(sessionId, event, null);
    }

    /**
     * Records a generated token event and pushes the detokenized UTF-8 chunk to subscribers.
     * Tracks TTFT, generated token count, enforces {@link StopConfig#stopSequences()},
     * and completes the session on final token or stop-sequence match.
     */
    public void recordTokenEvent(String sessionId, TokenEvent event, String utf8Chunk) {
        requireNonBlank(sessionId, "sessionId");
        Objects.requireNonNull(event, "event must not be null");

        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            throw new NoSuchElementException("Unknown session: " + sessionId);
        }

        String resolvedChunk = utf8Chunk;
        if ((resolvedChunk == null || resolvedChunk.isEmpty()) && tokenizerService != null) {
            resolvedChunk = tokenizerService.detokenizeSingle(record.modelId, event.tokenId());
        }
        if (resolvedChunk == null) {
            resolvedChunk = "";
        }

        TokenChunkPayload payload;
        List<TokenSubscriber> notifyList;

        synchronized (record) {
            if (record.isTerminal()
                    || record.state == SessionState.WORKER_LOST
                    || record.state == SessionState.RECOVERY_REQUIRED
                    || record.state == SessionState.ALLOCATING) {
                return;
            }
            Instant effectiveTs = event.timestamp().isBefore(record.startedAt)
                    ? record.startedAt
                    : event.timestamp();

            if (record.firstTokenAt == null) {
                record.firstTokenAt = effectiveTs;
            }
            if (record.state == SessionState.PREFILLING) {
                record.transitionTo(SessionState.READY);
                record.transitionTo(SessionState.DECODING);
            } else if (record.state == SessionState.READY) {
                record.transitionTo(SessionState.DECODING);
            }

            record.generatedTokens++;
            record.committedTokenIds.add(event.tokenId());

            int prevLen = record.generatedText.length();
            record.generatedText.append(resolvedChunk);
            String fullText = record.generatedText.toString();

            int earliestStopIdx = findEarliestStopSequenceIndex(fullText, prevLen, record.stop.stopSequences());
            boolean stopMatched = earliestStopIdx >= 0;

            String emittedChunk;
            boolean effectiveFinal;
            FinishReason effectiveReason;
            if (stopMatched) {
                emittedChunk = earliestStopIdx > prevLen ? fullText.substring(prevLen, earliestStopIdx) : "";
                record.generatedText.setLength(earliestStopIdx);
                effectiveFinal = true;
                effectiveReason = FinishReason.STOP_SEQUENCE;
            } else {
                emittedChunk = resolvedChunk;
                effectiveFinal = event.isFinal();
                if (effectiveFinal) {
                    effectiveReason = event.finishReason() == FinishReason.UNSPECIFIED
                            ? FinishReason.EOS_TOKEN
                            : event.finishReason();
                } else {
                    effectiveReason = event.finishReason();
                }
            }

            payload = new TokenChunkPayload(
                    sessionId,
                    event.sequencePos(),
                    emittedChunk,
                    effectiveFinal,
                    effectiveReason);
            record.emittedChunks.add(payload);
            notifyList = new ArrayList<>(record.subscribers);

            if (effectiveFinal) {
                record.finishReason = effectiveReason;
                record.completedAt = effectiveTs;
                record.transitionTo(SessionState.COMPLETED);
                record.finalSummary = record.buildSummary(
                        record.completedAt, ExecutionStatus.COMPLETED, effectiveReason);
                record.subscribers.clear();
                releaseKvReservation(sessionId);
            }
        }

        for (TokenSubscriber sub : notifyList) {
            sub.deliver(payload);
            if (payload.isFinal()) {
                sub.close();
            }
        }
    }

    /** Returns a deterministic snapshot of all registered workers sorted by workerId. */
    public List<WorkerSnapshot> listWorkers() {
        return workers.values().stream()
                .map(entry -> entry.snapshot)
                .sorted(Comparator.comparing(WorkerSnapshot::workerId))
                .toList();
    }

    /** Returns enriched views combining worker capacity snapshots, telemetry metrics, and active roles. */
    public List<WorkerView> listWorkerViews() {
        Map<String, StageRole> activeRoles = new ConcurrentHashMap<>();
        for (SessionRecord record : sessions.values()) {
            PipelineAssignment pipeline;
            boolean active;
            synchronized (record) {
                active = !record.isTerminal();
                pipeline = record.pipeline;
            }
            if (active && pipeline != null) {
                for (ShardAssignment stage : pipeline.stages()) {
                    activeRoles.putIfAbsent(stage.workerId(), stage.role());
                }
            }
        }

        List<WorkerView> views = new ArrayList<>(workers.size());
        for (WorkerEntry entry : workers.values()) {
            WorkerSnapshot snap = entry.snapshot;
            WorkerMetrics metrics = telemetryHub.latest(snap.workerId()).orElse(null);
            views.add(new WorkerView(snap, metrics, activeRoles.get(snap.workerId()), entry.computeBackend));
        }
        views.sort(Comparator.comparing(v -> v.snapshot().workerId()));
        return List.copyOf(views);
    }

    /** Returns the count of currently non-terminal sessions. */
    public int activeSessionCount() {
        int count = 0;
        for (SessionRecord record : sessions.values()) {
            synchronized (record) {
                if (!record.isTerminal()) {
                    count++;
                }
            }
        }
        return count;
    }

    public Optional<Integer> getPromptTokenCount(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            return Optional.empty();
        }
        return Optional.of(record.promptTokenCount);
    }

    public Optional<int[]> getPromptTokens(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            return Optional.empty();
        }
        return Optional.of(record.promptTokens.clone());
    }

    public Optional<SessionState> getSessionState(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            return Optional.empty();
        }
        synchronized (record) {
            return Optional.of(record.state);
        }
    }

    public Optional<PipelineAssignment> getSessionPipeline(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            return Optional.empty();
        }
        synchronized (record) {
            return Optional.ofNullable(record.pipeline);
        }
    }

    public Optional<ExecutionSummary> getExecutionSummary(String sessionId) {
        return getSessionSummaryView(sessionId).map(SessionSummaryView::summary);
    }

    /** Returns summaries for all known sessions sorted by sessionId. */
    public List<SessionSummaryView> listSessions() {
        List<SessionSummaryView> result = new ArrayList<>(sessions.size());
        for (SessionRecord record : sessions.values()) {
            result.add(buildSessionSummaryView(record));
        }
        result.sort(Comparator.comparing(view -> view.summary().sessionId()));
        return List.copyOf(result);
    }

    public Optional<SessionSummaryView> getSessionSummaryView(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            return Optional.empty();
        }
        return Optional.of(buildSessionSummaryView(record));
    }

    private SessionSummaryView buildSessionSummaryView(SessionRecord record) {
        synchronized (record) {
            if (record.finalSummary != null) {
                return new SessionSummaryView(record.finalSummary, record.state, true);
            }
            ExecutionStatus status = switch (record.state) {
                case CREATED, ALLOCATING -> ExecutionStatus.ACCEPTED;
                case PREFILLING, READY -> ExecutionStatus.RUNNING;
                case DECODING -> ExecutionStatus.DECODE_STEP;
                case COMPLETED -> ExecutionStatus.COMPLETED;
                case CANCELLED -> ExecutionStatus.CANCELLED;
                default -> ExecutionStatus.FAILED;
            };
            ExecutionSummary live = record.buildSummary(Instant.now(), status, record.finishReason);
            return new SessionSummaryView(live, record.state, record.isTerminal());
        }
    }

    /** Subscribes to detokenized UTF-8 chunks for the given session. */
    public AutoCloseable subscribeTokens(String sessionId, Consumer<TokenChunkPayload> listener) {
        return subscribeTokens(sessionId, listener, () -> {});
    }

    /** Subscribes to token chunks with a close callback invoked when the session completes or is cancelled. */
    public AutoCloseable subscribeTokens(
            String sessionId,
            Consumer<TokenChunkPayload> listener,
            Runnable onClose
    ) {
        requireNonBlank(sessionId, "sessionId");
        Objects.requireNonNull(listener, "listener must not be null");
        Objects.requireNonNull(onClose, "onClose must not be null");

        SessionRecord record = sessions.get(sessionId);
        if (record == null) {
            throw new NoSuchElementException("Unknown session: " + sessionId);
        }

        TokenSubscriber subscriber;
        boolean alreadyTerminal;
        synchronized (record) {
            alreadyTerminal = record.isTerminal();
            subscriber = new TokenSubscriber(listener, onClose, record.emittedChunks);
            if (alreadyTerminal) {
                subscriber.close();
            } else {
                record.subscribers.add(subscriber);
            }
        }
        // Replays retained chunks plus any events queued while the lock was held.
        subscriber.activate();
        if (alreadyTerminal) {
            return () -> {};
        }
        return () -> record.subscribers.remove(subscriber);
    }

    private static int findEarliestStopSequenceIndex(
            String text,
            int prevLen,
            List<String> stopSequences
    ) {
        if (stopSequences == null || stopSequences.isEmpty()) {
            return -1;
        }
        int earliest = -1;
        for (String seq : stopSequences) {
            int startSearch = Math.max(0, prevLen - seq.length() + 1);
            int idx = text.indexOf(seq, startSearch);
            if (idx >= 0 && (earliest < 0 || idx < earliest)) {
                earliest = idx;
            }
        }
        return earliest;
    }

    private static double elapsedMs(Instant start, Instant end) {
        Duration d = Duration.between(start, end);
        if (d.isNegative()) {
            return 0.0;
        }
        return (d.getSeconds() * 1_000.0) + (d.getNano() / 1_000_000.0);
    }

    private static Map<SessionState, Set<SessionState>> buildTransitionTable() {
        EnumMap<SessionState, Set<SessionState>> table = new EnumMap<>(SessionState.class);
        table.put(SessionState.CREATED, EnumSet.of(
                SessionState.ALLOCATING,
                SessionState.CANCELLED,
                SessionState.EXPIRED,
                SessionState.EVICTED));
        table.put(SessionState.ALLOCATING, EnumSet.of(
                SessionState.PREFILLING,
                SessionState.ALLOCATION_FAILED,
                SessionState.WORKER_LOST,
                SessionState.CANCELLED,
                SessionState.EXPIRED,
                SessionState.EVICTED));
        table.put(SessionState.PREFILLING, EnumSet.of(
                SessionState.READY,
                SessionState.DECODING,
                SessionState.PREFILL_FAILED,
                SessionState.WORKER_LOST,
                SessionState.RECOVERY_REQUIRED,
                SessionState.CANCELLED,
                SessionState.EXPIRED,
                SessionState.EVICTED));
        table.put(SessionState.READY, EnumSet.of(
                SessionState.DECODING,
                SessionState.COMPLETED,
                SessionState.WORKER_LOST,
                SessionState.RECOVERY_REQUIRED,
                SessionState.CANCELLED,
                SessionState.EXPIRED,
                SessionState.EVICTED));
        table.put(SessionState.DECODING, EnumSet.of(
                SessionState.COMPLETED,
                SessionState.WORKER_LOST,
                SessionState.RECOVERY_REQUIRED,
                SessionState.CANCELLED,
                SessionState.EXPIRED,
                SessionState.EVICTED));
        table.put(SessionState.RECOVERY_REQUIRED, EnumSet.of(
                SessionState.ALLOCATING,
                SessionState.PREFILLING,
                SessionState.DECODING,
                SessionState.WORKER_LOST,
                SessionState.CANCELLED,
                SessionState.EXPIRED,
                SessionState.EVICTED));
        table.put(SessionState.WORKER_LOST, EnumSet.of(
                SessionState.RECOVERY_REQUIRED));
        for (SessionState terminal : TERMINAL_STATES) {
            table.put(terminal, EnumSet.noneOf(SessionState.class));
        }
        return Map.copyOf(table);
    }

    private static boolean pipelineIncludesWorker(PipelineAssignment pipeline, String workerId) {
        for (ShardAssignment stage : pipeline.stages()) {
            if (stage.workerId().equals(workerId)) {
                return true;
            }
        }
        return false;
    }

    private static int[] concatPromptAndCommitted(int[] promptTokens, List<Integer> committedTokenIds) {
        int baseLen = promptTokens.length;
        int[] combined = new int[baseLen + committedTokenIds.size()];
        System.arraycopy(promptTokens, 0, combined, 0, baseLen);
        for (int i = 0; i < committedTokenIds.size(); i++) {
            combined[baseLen + i] = committedTokenIds.get(i);
        }
        return combined;
    }

    private static TokenChunkPayload expireUnrecoverableLocked(SessionRecord record) {
        record.transitionTo(SessionState.EXPIRED);
        record.finishReason = FinishReason.WORKER_LOST;
        record.completedAt = Instant.now();
        record.finalSummary = record.buildSummary(
                record.completedAt, ExecutionStatus.FAILED, FinishReason.WORKER_LOST);
        TokenChunkPayload payload = new TokenChunkPayload(
                record.sessionId,
                Math.max(0, record.generatedTokens),
                "",
                true,
                FinishReason.WORKER_LOST);
        record.emittedChunks.add(payload);
        return payload;
    }

    private static void deliverTerminalAndClose(List<TokenSubscriber> notifyList, TokenChunkPayload payload) {
        for (TokenSubscriber sub : notifyList) {
            sub.deliver(payload);
            sub.close();
        }
    }

    private static String requireNonBlank(String value, String field) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(field + " must not be null or blank");
        }
        return value;
    }
}
