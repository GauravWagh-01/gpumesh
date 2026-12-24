package com.gpumesh.control;

import com.gpumesh.model.DomainTypes.StageRole;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Authoritative v2.1 pipeline lifecycle, exact-match generation fencing,
 * two-phase {@code AllocateSession} barrier, and cancellation/eviction tombstone manager
 * (§6.1, §6.3, §7.3, §9.2).
 *
 * <p>Zero external dependencies: pure JDK 25 standard library.</p>
 */
public final class PipelineLifecycleManager {

    public static final Duration DEFAULT_PREPARE_TIMEOUT = Duration.ofSeconds(30);

    /** Pipeline lifecycle states per §7.3. */
    public enum PipelineState {
        PLANNING,
        LOADING,
        ACTIVE,
        DRAINING,
        RELEASED,
        FAILED
    }

    /** Data-plane transport security mode per §14.4 (v2-M2 exit: mTLS only). */
    public enum SecurityMode {
        MTLS
    }

    /** Two-phase atomic session allocation phases per §6.1, §6.3, and §9.2. */
    public enum AllocatePhase {
        PREPARE,
        COMMIT,
        ABORT
    }

    /** Immutable assignment specification for a single pipeline stage. */
    public record StageSpec(
            String nodeId,
            String workerId,
            StageRole role,
            int stageIndex,
            int startLayer,
            int endLayer,
            String backend,
            int gpuLayers
    ) {
        public StageSpec {
            requireNonBlank(nodeId, "nodeId");
            requireNonBlank(workerId, "workerId");
            Objects.requireNonNull(role, "role must not be null");
            if (stageIndex < 0) {
                throw new IllegalArgumentException("stageIndex must be >= 0");
            }
            if (startLayer < 0) {
                throw new IllegalArgumentException("startLayer must be >= 0");
            }
            if (endLayer < startLayer) {
                throw new IllegalArgumentException("endLayer must be >= startLayer");
            }
            requireNonBlank(backend, "backend");
            if (gpuLayers < 0) {
                throw new IllegalArgumentException("gpuLayers must be >= 0");
            }
        }
    }

    /** Immutable point-in-time snapshot of a pipeline and its monotonic generation. */
    public record PipelineRecord(
            String pipelineId,
            long generation,
            String modelId,
            String modelVersion,
            PipelineState state,
            List<StageSpec> stages,
            Instant updatedAt,
            SecurityMode securityMode
    ) {
        public PipelineRecord {
            requireNonBlank(pipelineId, "pipelineId");
            if (generation < 1L) {
                throw new IllegalArgumentException("generation must be >= 1");
            }
            requireNonBlank(modelId, "modelId");
            requireNonBlank(modelVersion, "modelVersion");
            Objects.requireNonNull(state, "state must not be null");
            Objects.requireNonNull(stages, "stages must not be null");
            if (stages.isEmpty()) {
                throw new IllegalArgumentException("stages must not be empty");
            }
            stages = List.copyOf(stages);
            Objects.requireNonNull(updatedAt, "updatedAt must not be null");
            Objects.requireNonNull(securityMode, "securityMode must not be null");
        }

        public PipelineRecord(
                String pipelineId,
                long generation,
                String modelId,
                String modelVersion,
                PipelineState state,
                List<StageSpec> stages,
                Instant updatedAt
        ) {
            this(pipelineId, generation, modelId, modelVersion, state, stages, updatedAt, SecurityMode.MTLS);
        }
    }

    private record TurnTombstoneKey(String sessionId, String turnId, long generation) {
    }

    private record SessionTombstoneKey(String sessionId, long generation) {
    }

    private static final class MutablePipeline {
        PipelineRecord record;
        final Set<Integer> expectedStageIndices = new HashSet<>();
        final Set<Integer> activatedStages = new HashSet<>();
        final Set<String> seenLoadingCommandIds = new HashSet<>();
        String lastFailureReason;

        MutablePipeline(PipelineRecord record) {
            this.record = record;
            resetExpectedStages(record.stages());
        }

        void resetExpectedStages(List<StageSpec> stages) {
            expectedStageIndices.clear();
            for (StageSpec stage : stages) {
                if (!expectedStageIndices.add(stage.stageIndex())) {
                    throw new IllegalArgumentException("Duplicate stageIndex: " + stage.stageIndex());
                }
            }
            activatedStages.clear();
        }
    }

    private static final class MutableSessionAllocation {
        final String sessionId;
        final String pipelineId;
        final long generation;
        final long sequenceId;
        final Instant deadline;
        final Set<Integer> expectedStageIndices;
        final Set<Integer> preparedStages = new HashSet<>();
        AllocatePhase phase = AllocatePhase.PREPARE;

        MutableSessionAllocation(
                String sessionId,
                String pipelineId,
                long generation,
                long sequenceId,
                Instant deadline,
                Set<Integer> expectedStageIndices
        ) {
            this.sessionId = sessionId;
            this.pipelineId = pipelineId;
            this.generation = generation;
            this.sequenceId = sequenceId;
            this.deadline = deadline;
            this.expectedStageIndices = Set.copyOf(expectedStageIndices);
        }
    }

    private final Clock clock;
    private final Map<String, MutablePipeline> pipelines = new ConcurrentHashMap<>();
    private final Map<String, MutableSessionAllocation> allocations = new ConcurrentHashMap<>();
    private final Map<String, Long> lastCommittedSequenceIds = new ConcurrentHashMap<>();
    private final AtomicLong nextAutoSequenceId = new AtomicLong(1L);
    private final AtomicLong staleGenerationDropsCounter = new AtomicLong(0L);
    private final Set<TurnTombstoneKey> turnTombstones = ConcurrentHashMap.newKeySet();
    private final Set<SessionTombstoneKey> sessionTombstones = ConcurrentHashMap.newKeySet();

    public PipelineLifecycleManager() {
        this(Clock.systemUTC());
    }

    public PipelineLifecycleManager(Clock clock) {
        this.clock = Objects.requireNonNull(clock, "clock must not be null");
    }

    /** Creates a new pipeline in {@link PipelineState#PLANNING} with {@code generation = 1} and {@link SecurityMode#MTLS}. */
    public synchronized PipelineRecord createPipeline(
            String pipelineId,
            String modelId,
            String modelVersion,
            List<StageSpec> stages
    ) {
        return createPipeline(pipelineId, modelId, modelVersion, stages, SecurityMode.MTLS);
    }

    /** Creates a new pipeline in {@link PipelineState#PLANNING} with {@code generation = 1} and explicit {@link SecurityMode}. */
    public synchronized PipelineRecord createPipeline(
            String pipelineId,
            String modelId,
            String modelVersion,
            List<StageSpec> stages,
            SecurityMode securityMode
    ) {
        requireNonBlank(pipelineId, "pipelineId");
        requireNonBlank(modelId, "modelId");
        requireNonBlank(modelVersion, "modelVersion");
        Objects.requireNonNull(stages, "stages must not be null");
        Objects.requireNonNull(securityMode, "securityMode must not be null");
        if (pipelines.containsKey(pipelineId)) {
            throw new IllegalStateException("Pipeline already exists: " + pipelineId);
        }

        validateUniqueStages(stages);
        PipelineRecord record = new PipelineRecord(
                pipelineId,
                1L,
                modelId,
                modelVersion,
                PipelineState.PLANNING,
                stages,
                clock.instant(),
                securityMode);
        pipelines.put(pipelineId, new MutablePipeline(record));
        return record;
    }

    /**
     * Transitions {@code PLANNING -> LOADING}. Idempotent on {@code commandId} (§6.1).
     */
    public synchronized PipelineRecord beginLoading(String pipelineId, String commandId) {
        requireNonBlank(pipelineId, "pipelineId");
        requireNonBlank(commandId, "commandId");

        MutablePipeline mp = requireMutablePipeline(pipelineId);
        if (mp.seenLoadingCommandIds.contains(commandId)) {
            return mp.record;
        }
        if (mp.record.state() != PipelineState.PLANNING) {
            throw new IllegalStateException(
                    "Cannot beginLoading from state " + mp.record.state() + " for pipeline " + pipelineId);
        }

        mp.seenLoadingCommandIds.add(commandId);
        mp.activatedStages.clear();
        mp.record = new PipelineRecord(
                mp.record.pipelineId(),
                mp.record.generation(),
                mp.record.modelId(),
                mp.record.modelVersion(),
                PipelineState.LOADING,
                mp.record.stages(),
                clock.instant(),
                mp.record.securityMode());
        return mp.record;
    }

    /**
     * Records {@code ActivatePipeline} acknowledgement for {@code stageIndex} at {@code generation}.
     * When all stages acknowledge for the current generation, transitions {@code LOADING -> ACTIVE}.
     */
    public synchronized PipelineRecord markStageActivated(
            String pipelineId,
            int stageIndex,
            long generation
    ) {
        requireNonBlank(pipelineId, "pipelineId");
        if (stageIndex < 0) {
            throw new IllegalArgumentException("stageIndex must be >= 0");
        }

        MutablePipeline mp = requireMutablePipeline(pipelineId);
        if (!acceptForGenerationInternal(mp, generation)) {
            return mp.record;
        }

        PipelineState state = mp.record.state();
        if (state == PipelineState.ACTIVE) {
            return mp.record;
        }
        if (state != PipelineState.LOADING) {
            throw new IllegalStateException(
                    "Cannot markStageActivated in state " + state + " for pipeline " + pipelineId);
        }
        if (!mp.expectedStageIndices.contains(stageIndex)) {
            throw new IllegalArgumentException(
                    "Unknown stageIndex " + stageIndex + " for pipeline " + pipelineId);
        }

        mp.activatedStages.add(stageIndex);
        if (mp.activatedStages.size() == mp.expectedStageIndices.size()) {
            mp.record = new PipelineRecord(
                    mp.record.pipelineId(),
                    mp.record.generation(),
                    mp.record.modelId(),
                    mp.record.modelVersion(),
                    PipelineState.ACTIVE,
                    mp.record.stages(),
                    clock.instant(),
                    mp.record.securityMode());
        }
        return mp.record;
    }

    /** Transitions {@code LOADING} or {@code ACTIVE} to {@link PipelineState#FAILED}. */
    public synchronized PipelineRecord failPipeline(String pipelineId, String reason) {
        requireNonBlank(pipelineId, "pipelineId");
        requireNonBlank(reason, "reason");

        MutablePipeline mp = requireMutablePipeline(pipelineId);
        PipelineState state = mp.record.state();
        if (state != PipelineState.LOADING && state != PipelineState.ACTIVE) {
            throw new IllegalStateException(
                    "Cannot failPipeline from state " + state + " for pipeline " + pipelineId);
        }

        mp.lastFailureReason = reason;
        mp.activatedStages.clear();
        mp.record = new PipelineRecord(
                mp.record.pipelineId(),
                mp.record.generation(),
                mp.record.modelId(),
                mp.record.modelVersion(),
                PipelineState.FAILED,
                mp.record.stages(),
                clock.instant(),
                mp.record.securityMode());
        return mp.record;
    }

    /**
     * Fails all non-terminal ({@code PLANNING}, {@code LOADING}, {@code ACTIVE}, {@code DRAINING})
     * pipelines containing a stage assigned to {@code nodeId}.
     */
    public synchronized List<PipelineRecord> failPipelinesForNode(String nodeId, String reason) {
        requireNonBlank(nodeId, "nodeId");
        requireNonBlank(reason, "reason");

        Instant now = clock.instant();
        List<PipelineRecord> failed = new java.util.ArrayList<>();
        for (MutablePipeline mp : pipelines.values()) {
            PipelineState state = mp.record.state();
            if (state != PipelineState.PLANNING
                    && state != PipelineState.LOADING
                    && state != PipelineState.ACTIVE
                    && state != PipelineState.DRAINING) {
                continue;
            }
            boolean usesNode = mp.record.stages().stream()
                    .anyMatch(stage -> nodeId.equals(stage.nodeId()));
            if (!usesNode) {
                continue;
            }
            mp.lastFailureReason = reason;
            mp.activatedStages.clear();
            mp.record = new PipelineRecord(
                    mp.record.pipelineId(),
                    mp.record.generation(),
                    mp.record.modelId(),
                    mp.record.modelVersion(),
                    PipelineState.FAILED,
                    mp.record.stages(),
                    now,
                    mp.record.securityMode());
            failed.add(mp.record);
        }
        failed.sort(java.util.Comparator.comparing(PipelineRecord::pipelineId));
        return List.copyOf(failed);
    }

    /**
     * Transitions {@code LOADING/ACTIVE -> FAILED}, increments {@code generation} monotonically
     * ({@code generation + 1}), and transitions to {@code LOADING} with {@code newStages} (§7.3).
     */
    public synchronized PipelineRecord failAndRebuild(
            String pipelineId,
            String reason,
            List<StageSpec> newStages
    ) {
        requireNonBlank(pipelineId, "pipelineId");
        requireNonBlank(reason, "reason");
        Objects.requireNonNull(newStages, "newStages must not be null");
        validateUniqueStages(newStages);

        MutablePipeline mp = requireMutablePipeline(pipelineId);
        PipelineState state = mp.record.state();
        if (state != PipelineState.LOADING
                && state != PipelineState.ACTIVE
                && state != PipelineState.FAILED) {
            throw new IllegalStateException(
                    "Cannot failAndRebuild from state " + state + " for pipeline " + pipelineId);
        }

        Instant now = clock.instant();
        mp.lastFailureReason = reason;
        // Record intermediate FAILED state before advancing generation and re-entering LOADING.
        if (state != PipelineState.FAILED) {
            mp.record = new PipelineRecord(
                    mp.record.pipelineId(),
                    mp.record.generation(),
                    mp.record.modelId(),
                    mp.record.modelVersion(),
                    PipelineState.FAILED,
                    mp.record.stages(),
                    now,
                    mp.record.securityMode());
        }

        long nextGeneration = mp.record.generation() + 1L;
        mp.resetExpectedStages(newStages);
        mp.record = new PipelineRecord(
                mp.record.pipelineId(),
                nextGeneration,
                mp.record.modelId(),
                mp.record.modelVersion(),
                PipelineState.LOADING,
                newStages,
                now,
                mp.record.securityMode());
        return mp.record;
    }

    /** Transitions {@code ACTIVE -> DRAINING}. */
    public synchronized PipelineRecord drainPipeline(String pipelineId) {
        requireNonBlank(pipelineId, "pipelineId");

        MutablePipeline mp = requireMutablePipeline(pipelineId);
        if (mp.record.state() != PipelineState.ACTIVE) {
            throw new IllegalStateException(
                    "Cannot drainPipeline from state " + mp.record.state() + " for pipeline " + pipelineId);
        }

        mp.record = new PipelineRecord(
                mp.record.pipelineId(),
                mp.record.generation(),
                mp.record.modelId(),
                mp.record.modelVersion(),
                PipelineState.DRAINING,
                mp.record.stages(),
                clock.instant(),
                mp.record.securityMode());
        return mp.record;
    }

    /**
     * Transitions all {@link PipelineState#ACTIVE} pipelines containing {@code nodeId}
     * to {@link PipelineState#DRAINING}, blocking new {@code AllocateSession} calls.
     */
    public synchronized List<PipelineRecord> drainActivePipelinesForNode(String nodeId) {
        requireNonBlank(nodeId, "nodeId");
        Instant now = clock.instant();
        List<PipelineRecord> drained = new java.util.ArrayList<>();
        for (MutablePipeline mp : pipelines.values()) {
            if (mp.record.state() != PipelineState.ACTIVE) {
                continue;
            }
            boolean usesNode = mp.record.stages().stream()
                    .anyMatch(stage -> nodeId.equals(stage.nodeId()));
            if (!usesNode) {
                continue;
            }
            mp.record = new PipelineRecord(
                    mp.record.pipelineId(),
                    mp.record.generation(),
                    mp.record.modelId(),
                    mp.record.modelVersion(),
                    PipelineState.DRAINING,
                    mp.record.stages(),
                    now,
                    mp.record.securityMode());
            drained.add(mp.record);
        }
        drained.sort(java.util.Comparator.comparing(PipelineRecord::pipelineId));
        return List.copyOf(drained);
    }

    /** Alias for {@link #drainActivePipelinesForNode(String)}. */
    public synchronized List<PipelineRecord> onNodeDraining(String nodeId) {
        return drainActivePipelinesForNode(nodeId);
    }

    /** Transitions {@code DRAINING/FAILED -> RELEASED}. */
    public synchronized PipelineRecord releasePipeline(String pipelineId) {
        requireNonBlank(pipelineId, "pipelineId");

        MutablePipeline mp = requireMutablePipeline(pipelineId);
        PipelineState state = mp.record.state();
        if (state != PipelineState.DRAINING && state != PipelineState.FAILED) {
            throw new IllegalStateException(
                    "Cannot releasePipeline from state " + state + " for pipeline " + pipelineId);
        }

        mp.activatedStages.clear();
        mp.record = new PipelineRecord(
                mp.record.pipelineId(),
                mp.record.generation(),
                mp.record.modelId(),
                mp.record.modelVersion(),
                PipelineState.RELEASED,
                mp.record.stages(),
                clock.instant(),
                mp.record.securityMode());
        return mp.record;
    }

    public Optional<PipelineRecord> getPipeline(String pipelineId) {
        requireNonBlank(pipelineId, "pipelineId");
        MutablePipeline mp = pipelines.get(pipelineId);
        return mp == null ? Optional.empty() : Optional.of(mp.record);
    }

    public Optional<String> getLastFailureReason(String pipelineId) {
        requireNonBlank(pipelineId, "pipelineId");
        MutablePipeline mp = pipelines.get(pipelineId);
        return mp == null ? Optional.empty() : Optional.ofNullable(mp.lastFailureReason);
    }

    /**
     * Exact-match generation fencing (§7.3).
     *
     * @return {@code true} iff {@code generation == current.generation} and pipeline is not {@code RELEASED};
     *         otherwise increments {@link #staleGenerationDrops()} and returns {@code false}.
     */
    public synchronized boolean acceptForGeneration(String pipelineId, long generation) {
        requireNonBlank(pipelineId, "pipelineId");
        MutablePipeline mp = requireMutablePipeline(pipelineId);
        return acceptForGenerationInternal(mp, generation);
    }

    /** Total messages/acks dropped due to stale or released pipeline generation. */
    public long staleGenerationDrops() {
        return staleGenerationDropsCounter.get();
    }

    /**
     * Starts a two-phase {@code AllocateSession} {@code PREPARE} barrier with the default 30s deadline (§9.2).
     */
    public synchronized void prepareSession(String sessionId, String pipelineId, long generation) {
        prepareSession(
                sessionId,
                pipelineId,
                generation,
                nextAutoSequenceId.getAndIncrement(),
                clock.instant().plus(DEFAULT_PREPARE_TIMEOUT));
    }

    /**
     * Starts a two-phase {@code AllocateSession} {@code PREPARE} barrier with an explicit deadline (§6.3 & §9.2).
     */
    public synchronized void prepareSession(
            String sessionId,
            String pipelineId,
            long generation,
            Instant deadline
    ) {
        prepareSession(
                sessionId,
                pipelineId,
                generation,
                nextAutoSequenceId.getAndIncrement(),
                deadline);
    }

    /**
     * Starts a two-phase {@code AllocateSession} {@code PREPARE} barrier with explicit {@code sequenceId} and deadline.
     */
    public synchronized void prepareSession(
            String sessionId,
            String pipelineId,
            long generation,
            long sequenceId,
            Instant deadline
    ) {
        requireNonBlank(sessionId, "sessionId");
        requireNonBlank(pipelineId, "pipelineId");
        Objects.requireNonNull(deadline, "deadline must not be null");
        if (sequenceId < 0L) {
            throw new IllegalArgumentException("sequenceId must be >= 0");
        }

        MutablePipeline mp = requireMutablePipeline(pipelineId);
        if (!acceptForGenerationInternal(mp, generation)) {
            throw new IllegalStateException(
                    "Stale or released generation " + generation + " for pipeline " + pipelineId);
        }
        if (mp.record.state() != PipelineState.ACTIVE) {
            throw new IllegalStateException(
                    "Pipeline must be ACTIVE before allocating sessions, was " + mp.record.state());
        }

        allocations.put(sessionId, new MutableSessionAllocation(
                sessionId,
                pipelineId,
                generation,
                sequenceId,
                deadline,
                mp.expectedStageIndices));
    }

    /**
     * Records a stage's {@code PREPARE} acknowledgement for {@code sessionId}.
     *
     * @return {@code true} if accepted, {@code false} if stale generation, expired, or aborted/committed.
     */
    public synchronized boolean ackPrepare(String sessionId, int stageIndex, long generation) {
        requireNonBlank(sessionId, "sessionId");
        if (stageIndex < 0) {
            throw new IllegalArgumentException("stageIndex must be >= 0");
        }

        MutableSessionAllocation alloc = allocations.get(sessionId);
        if (alloc == null) {
            throw new NoSuchElementException("Unknown allocation session: " + sessionId);
        }
        if (alloc.generation != generation) {
            staleGenerationDropsCounter.incrementAndGet();
            return false;
        }
        MutablePipeline mp = pipelines.get(alloc.pipelineId);
        if (mp == null || !acceptForGenerationInternal(mp, generation)) {
            return false;
        }
        if (alloc.phase != AllocatePhase.PREPARE) {
            return false;
        }
        if (clock.instant().isAfter(alloc.deadline)) {
            return false;
        }
        if (!alloc.expectedStageIndices.contains(stageIndex)) {
            throw new IllegalArgumentException(
                    "Unknown stageIndex " + stageIndex + " for session " + sessionId);
        }

        alloc.preparedStages.add(stageIndex);
        return true;
    }

    /**
     * Commits {@code sessionId} iff all stages prepared, the pipeline generation is still active,
     * and the {@code PREPARE} deadline has not expired (§6.3 & §9.2).
     *
     * <p>On commit for a new {@code sequenceId}, clears any session eviction tombstone for
     * {@code (sessionId, generation)} (§6.3 rule 3).</p>
     */
    public synchronized boolean commitSession(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        MutableSessionAllocation alloc = allocations.get(sessionId);
        if (alloc == null) {
            throw new NoSuchElementException("Unknown allocation session: " + sessionId);
        }
        return commitSessionInternal(alloc, alloc.sequenceId);
    }

    /**
     * Commits {@code sessionId} for an explicit {@code sequenceId}.
     * Clears any {@code (sessionId, generation)} tombstone only when {@code sequenceId} is strictly
     * newer than the last committed {@code sequenceId} for {@code sessionId}.
     */
    public synchronized boolean commitSession(String sessionId, long sequenceId) {
        requireNonBlank(sessionId, "sessionId");
        if (sequenceId < 0L) {
            throw new IllegalArgumentException("sequenceId must be >= 0");
        }
        MutableSessionAllocation alloc = allocations.get(sessionId);
        if (alloc == null) {
            throw new NoSuchElementException("Unknown allocation session: " + sessionId);
        }
        return commitSessionInternal(alloc, sequenceId);
    }

    private boolean commitSessionInternal(MutableSessionAllocation alloc, long sequenceId) {
        if (alloc.phase != AllocatePhase.PREPARE) {
            return false;
        }
        if (clock.instant().isAfter(alloc.deadline)) {
            return false;
        }
        MutablePipeline mp = pipelines.get(alloc.pipelineId);
        if (mp == null || !acceptForGenerationInternal(mp, alloc.generation)) {
            return false;
        }
        if (mp.record.state() != PipelineState.ACTIVE) {
            return false;
        }
        if (alloc.preparedStages.size() != alloc.expectedStageIndices.size()) {
            return false;
        }

        Long previousSeq = lastCommittedSequenceIds.get(alloc.sessionId);
        boolean isNewSequenceId = previousSeq == null || sequenceId > previousSeq;
        if (isNewSequenceId) {
            lastCommittedSequenceIds.put(alloc.sessionId, sequenceId);
            sessionTombstones.remove(new SessionTombstoneKey(alloc.sessionId, alloc.generation));
        }

        alloc.phase = AllocatePhase.COMMIT;
        return true;
    }

    /** Aborts {@code sessionId} and releases any partial {@code PREPARE} reservations. */
    public synchronized void abortSession(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        MutableSessionAllocation alloc = allocations.get(sessionId);
        if (alloc == null) {
            return;
        }
        alloc.phase = AllocatePhase.ABORT;
        alloc.preparedStages.clear();
    }

    public synchronized Optional<AllocatePhase> getSessionPhase(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        MutableSessionAllocation alloc = allocations.get(sessionId);
        return alloc == null ? Optional.empty() : Optional.of(alloc.phase);
    }

    /** Tombstones only {@code (sessionId, turnId, generation)} per {@code CancelSession} (§6.3 rule 3). */
    public void tombstoneTurn(String sessionId, String turnId, long generation) {
        requireNonBlank(sessionId, "sessionId");
        requireNonBlank(turnId, "turnId");
        if (generation < 1L) {
            throw new IllegalArgumentException("generation must be >= 1");
        }
        turnTombstones.add(new TurnTombstoneKey(sessionId, turnId, generation));
    }

    public boolean isTurnTombstoned(String sessionId, String turnId, long generation) {
        requireNonBlank(sessionId, "sessionId");
        requireNonBlank(turnId, "turnId");
        if (generation < 1L) {
            return false;
        }
        return turnTombstones.contains(new TurnTombstoneKey(sessionId, turnId, generation));
    }

    /**
     * Tombstones {@code (sessionId, generation)} per {@code EvictSession} (§6.3 rule 3).
     * Cleared only on a subsequent {@link #commitSession} for a new {@code sequenceId}.
     */
    public void tombstoneSession(String sessionId, long generation) {
        requireNonBlank(sessionId, "sessionId");
        if (generation < 1L) {
            throw new IllegalArgumentException("generation must be >= 1");
        }
        sessionTombstones.add(new SessionTombstoneKey(sessionId, generation));
    }

    public boolean isSessionTombstoned(String sessionId, long generation) {
        requireNonBlank(sessionId, "sessionId");
        if (generation < 1L) {
            return false;
        }
        return sessionTombstones.contains(new SessionTombstoneKey(sessionId, generation));
    }

    private boolean acceptForGenerationInternal(MutablePipeline mp, long generation) {
        boolean accepted = mp.record.state() != PipelineState.RELEASED
                && mp.record.generation() == generation;
        if (!accepted) {
            staleGenerationDropsCounter.incrementAndGet();
        }
        return accepted;
    }

    private MutablePipeline requireMutablePipeline(String pipelineId) {
        MutablePipeline mp = pipelines.get(pipelineId);
        if (mp == null) {
            throw new NoSuchElementException("Unknown pipelineId: " + pipelineId);
        }
        return mp;
    }

    private static void validateUniqueStages(List<StageSpec> stages) {
        if (stages.isEmpty()) {
            throw new IllegalArgumentException("stages must not be empty");
        }
        Map<Integer, StageSpec> seen = new HashMap<>();
        for (StageSpec stage : stages) {
            Objects.requireNonNull(stage, "stage must not be null");
            if (seen.put(stage.stageIndex(), stage) != null) {
                throw new IllegalArgumentException("Duplicate stageIndex: " + stage.stageIndex());
            }
        }
    }

    private static void requireNonBlank(String value, String fieldName) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(fieldName + " must not be null or blank");
        }
    }
}
