package com.gpumesh.model;

import java.time.Instant;
import java.util.List;
import java.util.Objects;

/**
 * Pure Java 25 domain types aligned with GPUmesh v1.2-frozen contracts.
 *
 * <p>Zero external dependencies: mirrors enums and messages defined in
 * {@code shared/protobuf/gpumesh_control.proto} and
 * {@code docs/architecture/ARCHITECTURE_v1.2-frozen.md}.</p>
 */
public final class DomainTypes {

    private DomainTypes() {
    }

    /** Explicit pipeline stage roles (ADR-011). */
    public enum StageRole {
        FIRST,
        MIDDLE,
        LAST,
        SINGLE
    }

    /** Worker lifecycle states (v1.2-frozen Section 6). */
    public enum WorkerState {
        DISCONNECTED,
        AVAILABLE,
        INITIALIZING,
        STAGING_ARTIFACT,
        LOADING_MODEL,
        BUSY,
        SYNCHRONIZING,
        ERROR,
        MAINTENANCE;

        public boolean isActiveForTelemetry() {
            return this != DISCONNECTED && this != ERROR && this != MAINTENANCE;
        }
    }

    /** Inference session lifecycle states (v1.2-frozen Section 6). */
    public enum SessionState {
        CREATED,
        ALLOCATING,
        PREFILLING,
        READY,
        DECODING,
        COMPLETED,
        EVICTED,
        ALLOCATION_FAILED,
        PREFILL_FAILED,
        WORKER_LOST,
        RECOVERY_REQUIRED,
        CANCELLED,
        EXPIRED
    }

    /** Canonical GGUF artifact & worker cache states (v1.2-frozen Section 6). */
    public enum ArtifactState {
        REGISTERED,
        INSPECTING,
        MANIFEST_GENERATED,
        AVAILABLE,
        DOWNLOADING,
        VERIFYING,
        CACHED,
        LOADING,
        READY,
        FAILED
    }

    /** Execution status reported by workers to the Coordinator. */
    public enum ExecutionStatus {
        ACCEPTED,
        RUNNING,
        PREFILL_COMPLETE,
        DECODE_STEP,
        COMPLETED,
        CANCELLED,
        FAILED
    }

    /** Generation termination reason for TokenEvent and ExecutionSummary. */
    public enum FinishReason {
        UNSPECIFIED,
        EOS_TOKEN,
        MAX_TOKENS,
        STOP_SEQUENCE,
        CANCELLED,
        WORKER_LOST,
        ERROR
    }

    /** Sampling parameters enforced synchronously on LAST / SINGLE. */
    public record SamplingConfig(
            float temperature,
            float topP,
            int topK,
            float minP,
            float repeatPenalty,
            int repeatLastN,
            long seed,
            boolean greedy
    ) {
        public SamplingConfig {
            if (!Float.isFinite(temperature) || temperature < 0.0f) {
                throw new IllegalArgumentException("temperature must be finite and >= 0");
            }
            if (!Float.isFinite(topP) || topP <= 0.0f || topP > 1.0f) {
                throw new IllegalArgumentException("topP must be in (0, 1]");
            }
            if (topK < 0) {
                throw new IllegalArgumentException("topK must be >= 0");
            }
            if (!Float.isFinite(minP) || minP < 0.0f || minP > 1.0f) {
                throw new IllegalArgumentException("minP must be in [0, 1]");
            }
            if (!Float.isFinite(repeatPenalty) || repeatPenalty < 0.0f) {
                throw new IllegalArgumentException("repeatPenalty must be finite and >= 0");
            }
            if (repeatLastN < 0) {
                throw new IllegalArgumentException("repeatLastN must be >= 0");
            }
        }

        public static SamplingConfig greedyDefault() {
            return new SamplingConfig(0.0f, 1.0f, 0, 0.0f, 1.0f, 0, 0L, true);
        }
    }

    /** Stop criteria; EOS IDs and maxTokens run synchronously on LAST / SINGLE. */
    public record StopConfig(
            List<Integer> eosTokenIds,
            int maxTokens,
            List<String> stopSequences
    ) {
        public StopConfig {
            Objects.requireNonNull(eosTokenIds, "eosTokenIds must not be null");
            Objects.requireNonNull(stopSequences, "stopSequences must not be null");
            if (maxTokens <= 0) {
                throw new IllegalArgumentException("maxTokens must be > 0");
            }
            for (Integer eosId : eosTokenIds) {
                if (eosId == null || eosId < 0) {
                    throw new IllegalArgumentException("eosTokenIds must contain non-negative INT32 IDs");
                }
            }
            for (String stop : stopSequences) {
                if (stop == null || stop.isEmpty()) {
                    throw new IllegalArgumentException("stopSequences must not contain null or empty strings");
                }
            }
            eosTokenIds = List.copyOf(eosTokenIds);
            stopSequences = List.copyOf(stopSequences);
        }
    }

    /** Plain role/content turn passed to the Coordinator for multi-turn chat templates (ADR-013). */
    public record ChatMessage(String role, String content) {
        public ChatMessage {
            if (role == null || role.isBlank()) {
                throw new IllegalArgumentException("role must not be blank");
            }
            role = role.trim().toLowerCase(java.util.Locale.ROOT);
            if (!role.equals("user") && !role.equals("assistant") && !role.equals("system")) {
                throw new IllegalArgumentException("Invalid chat role: " + role);
            }
            Objects.requireNonNull(content, "content must not be null");
        }
    }

    /** Inclusive layer-range assignment [startLayer, endLayer] for a single pipeline stage. */
    public record ShardAssignment(
            int stageId,
            String workerId,
            String modelId,
            String modelVersion,
            StageRole role,
            int startLayer,
            int endLayer,
            boolean includesTokenEmbd,
            boolean includesOutputNorm,
            boolean includesOutputWeight,
            long estimatedVramBytes,
            long estimatedKvBytes
    ) {
        public ShardAssignment {
            if (stageId < 0) {
                throw new IllegalArgumentException("stageId must be >= 0");
            }
            requireNonBlank(workerId, "workerId");
            requireNonBlank(modelId, "modelId");
            requireNonBlank(modelVersion, "modelVersion");
            Objects.requireNonNull(role, "role must not be null");
            if (startLayer < 0) {
                throw new IllegalArgumentException("startLayer must be >= 0");
            }
            if (endLayer < startLayer) {
                throw new IllegalArgumentException("endLayer must be >= startLayer");
            }
            if (estimatedVramBytes < 0) {
                throw new IllegalArgumentException("estimatedVramBytes must be >= 0");
            }
            if (estimatedKvBytes < 0) {
                throw new IllegalArgumentException("estimatedKvBytes must be >= 0");
            }
        }

        public int layerCount() {
            return (endLayer - startLayer) + 1;
        }
    }

    /** Asynchronous generated token event reported from LAST / SINGLE to Coordinator. */
    public record TokenEvent(
            int tokenId,
            int sequencePos,
            boolean isFinal,
            FinishReason finishReason,
            Instant timestamp
    ) {
        public TokenEvent {
            if (tokenId < 0) {
                throw new IllegalArgumentException("tokenId must be a non-negative INT32");
            }
            if (sequencePos < 0) {
                throw new IllegalArgumentException("sequencePos must be >= 0");
            }
            Objects.requireNonNull(finishReason, "finishReason must not be null");
            Objects.requireNonNull(timestamp, "timestamp must not be null");
        }
    }

    /** Point-in-time worker capacity snapshot consumed by the scheduler. */
    public record WorkerSnapshot(
            String workerId,
            WorkerState state,
            long vramTotalBytes,
            long vramUsedBytes,
            long ramTotalBytes,
            long ramAvailableBytes,
            int activeSessions,
            int maxConcurrentSessions,
            String p2pHost,
            int p2pPort,
            Instant lastSeen
    ) {
        public WorkerSnapshot {
            requireNonBlank(workerId, "workerId");
            Objects.requireNonNull(state, "state must not be null");
            if (vramTotalBytes < 0 || vramUsedBytes < 0 || vramUsedBytes > vramTotalBytes) {
                throw new IllegalArgumentException("VRAM bounds must satisfy 0 <= used <= total");
            }
            if (ramTotalBytes < 0 || ramAvailableBytes < 0 || ramAvailableBytes > ramTotalBytes) {
                throw new IllegalArgumentException("RAM bounds must satisfy 0 <= available <= total");
            }
            if (activeSessions < 0) {
                throw new IllegalArgumentException("activeSessions must be >= 0");
            }
            if (maxConcurrentSessions <= 0) {
                throw new IllegalArgumentException("maxConcurrentSessions must be > 0");
            }
            requireNonBlank(p2pHost, "p2pHost");
            if (p2pPort < 1 || p2pPort > 65535) {
                throw new IllegalArgumentException("p2pPort must be in [1, 65535]");
            }
            Objects.requireNonNull(lastSeen, "lastSeen must not be null");
        }

        public long vramAvailableBytes() {
            return vramTotalBytes - vramUsedBytes;
        }

        public boolean isSchedulable() {
            return state == WorkerState.AVAILABLE && activeSessions < maxConcurrentSessions;
        }
    }

    /** High-frequency in-memory worker telemetry sample (ADR-006). */
    public record WorkerMetrics(
            String workerId,
            double cpuUtilizationPct,
            long ramUsedBytes,
            double gpuUtilizationPct,
            long vramTotalBytes,
            long vramUsedBytes,
            long networkTxBps,
            long networkRxBps,
            double throughputTokensPerSec,
            int activeSessions,
            Instant recordedAt
    ) {
        public WorkerMetrics {
            requireNonBlank(workerId, "workerId");
            validatePercent(cpuUtilizationPct, "cpuUtilizationPct");
            validatePercent(gpuUtilizationPct, "gpuUtilizationPct");
            if (ramUsedBytes < 0) {
                throw new IllegalArgumentException("ramUsedBytes must be >= 0");
            }
            if (vramTotalBytes < 0 || vramUsedBytes < 0 || vramUsedBytes > vramTotalBytes) {
                throw new IllegalArgumentException("VRAM bounds must satisfy 0 <= used <= total");
            }
            if (networkTxBps < 0 || networkRxBps < 0) {
                throw new IllegalArgumentException("network bps must be >= 0");
            }
            if (!Double.isFinite(throughputTokensPerSec) || throughputTokensPerSec < 0.0) {
                throw new IllegalArgumentException("throughputTokensPerSec must be finite and >= 0");
            }
            if (activeSessions < 0) {
                throw new IllegalArgumentException("activeSessions must be >= 0");
            }
            Objects.requireNonNull(recordedAt, "recordedAt must not be null");
        }
    }

    /** Post-run summary persisted to PostgreSQL execution_summaries. */
    public record ExecutionSummary(
            String sessionId,
            String jobId,
            String modelVersionId,
            ExecutionStatus status,
            FinishReason finishReason,
            int promptTokens,
            int generatedTokens,
            double prefillLatencyMs,
            double decodeLatencyMs,
            double avgTokensPerSec,
            int recoveryCount,
            Instant startedAt,
            Instant completedAt
    ) {
        public ExecutionSummary {
            requireNonBlank(sessionId, "sessionId");
            requireNonBlank(jobId, "jobId");
            requireNonBlank(modelVersionId, "modelVersionId");
            Objects.requireNonNull(status, "status must not be null");
            Objects.requireNonNull(finishReason, "finishReason must not be null");
            if (promptTokens < 0 || generatedTokens < 0 || recoveryCount < 0) {
                throw new IllegalArgumentException("token and recovery counts must be >= 0");
            }
            if (!Double.isFinite(prefillLatencyMs) || prefillLatencyMs < 0.0) {
                throw new IllegalArgumentException("prefillLatencyMs must be finite and >= 0");
            }
            if (!Double.isFinite(decodeLatencyMs) || decodeLatencyMs < 0.0) {
                throw new IllegalArgumentException("decodeLatencyMs must be finite and >= 0");
            }
            if (!Double.isFinite(avgTokensPerSec) || avgTokensPerSec < 0.0) {
                throw new IllegalArgumentException("avgTokensPerSec must be finite and >= 0");
            }
            Objects.requireNonNull(startedAt, "startedAt must not be null");
            Objects.requireNonNull(completedAt, "completedAt must not be null");
            if (completedAt.isBefore(startedAt)) {
                throw new IllegalArgumentException("completedAt must not be before startedAt");
            }
        }
    }

    /** Validated contiguous pipeline assignment covering layers [0, totalLayers - 1]. */
    public record PipelineAssignment(
            String sessionId,
            int pipelineEpoch,
            String modelId,
            String modelVersion,
            int totalLayers,
            List<ShardAssignment> stages,
            long estimatedTotalVramBytes
    ) {
        public PipelineAssignment {
            requireNonBlank(sessionId, "sessionId");
            if (pipelineEpoch < 0) {
                throw new IllegalArgumentException("pipelineEpoch must be >= 0");
            }
            requireNonBlank(modelId, "modelId");
            requireNonBlank(modelVersion, "modelVersion");
            if (totalLayers <= 0) {
                throw new IllegalArgumentException("totalLayers must be > 0");
            }
            Objects.requireNonNull(stages, "stages must not be null");
            if (stages.isEmpty()) {
                throw new IllegalArgumentException("stages must not be empty");
            }
            if (estimatedTotalVramBytes < 0) {
                throw new IllegalArgumentException("estimatedTotalVramBytes must be >= 0");
            }
            stages = List.copyOf(stages);
            validateTopologyAndCoverage(stages, totalLayers);
        }

        public boolean isSingleWorker() {
            return stages.size() == 1 && stages.getFirst().role() == StageRole.SINGLE;
        }
    }

    private static void validateTopologyAndCoverage(List<ShardAssignment> stages, int totalLayers) {
        if (stages.size() == 1) {
            ShardAssignment only = stages.getFirst();
            if (only.role() != StageRole.SINGLE) {
                throw new IllegalArgumentException("single-stage pipeline must use StageRole.SINGLE");
            }
            if (only.startLayer() != 0 || only.endLayer() != totalLayers - 1) {
                throw new IllegalArgumentException(
                        "SINGLE stage must cover 0.." + (totalLayers - 1) + ", got "
                                + only.startLayer() + ".." + only.endLayer());
            }
            return;
        }

        int expectedStart = 0;
        for (int i = 0; i < stages.size(); i++) {
            ShardAssignment stage = stages.get(i);
            StageRole expectedRole;
            if (i == 0) {
                expectedRole = StageRole.FIRST;
            } else if (i == stages.size() - 1) {
                expectedRole = StageRole.LAST;
            } else {
                expectedRole = StageRole.MIDDLE;
            }
            if (stage.role() != expectedRole) {
                throw new IllegalArgumentException(
                        "stage " + i + " expected role " + expectedRole + ", got " + stage.role());
            }
            if (stage.startLayer() != expectedStart) {
                throw new IllegalArgumentException(
                        "non-contiguous layer coverage at stage " + i + ": expected startLayer "
                                + expectedStart + ", got " + stage.startLayer());
            }
            expectedStart = stage.endLayer() + 1;
        }
        if (expectedStart != totalLayers) {
            throw new IllegalArgumentException(
                    "pipeline must cover exactly " + totalLayers + " layers, ended at " + expectedStart);
        }
    }

    private static void validatePercent(double value, String field) {
        if (!Double.isFinite(value) || value < 0.0 || value > 100.0) {
            throw new IllegalArgumentException(field + " must be finite and in [0, 100]");
        }
    }

    static String requireNonBlank(String value, String field) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(field + " must not be null or blank");
        }
        return value;
    }
}
