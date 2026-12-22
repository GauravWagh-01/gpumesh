package com.gpumesh.scheduler;

import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.WorkerMetrics;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;

/**
 * Resource-aware layer-wise pipeline scheduler (v1.2-frozen, ADR-011).
 *
 * <p>Strategy:
 * <ol>
 *   <li>Consider only workers with {@link WorkerSnapshot#isSchedulable()} ({@code AVAILABLE}
 *       with spare session capacity).</li>
 *   <li>If a single worker can fit the full model + global tensors + KV cache + safety margin,
 *       emit a {@link StageRole#SINGLE} assignment (no P2P ring required).</li>
 *   <li>Otherwise, construct a contiguous non-overlapping {@code FIRST -> MIDDLE* -> LAST}
 *       pipeline covering layers {@code 0..totalLayers-1} proportionally to each worker's
 *       available VRAM (after accounting for per-stage overhead).</li>
 *   <li>Reject requests when total usable VRAM across eligible workers cannot satisfy the model.</li>
 * </ol></p>
 */
public final class PipelineScheduler {

    /** Memory and layer-count requirements for scheduling a model version. */
    public record ModelRequirements(
            String modelId,
            String modelVersion,
            int totalLayers,
            long modelWeightsBytes,
            long globalTensorsBytes,
            long kvCacheBytesTotal,
            long safetyMarginBytes
    ) {
        public ModelRequirements {
            if (modelId == null || modelId.isBlank()) {
                throw new IllegalArgumentException("modelId must not be null or blank");
            }
            if (modelVersion == null || modelVersion.isBlank()) {
                throw new IllegalArgumentException("modelVersion must not be null or blank");
            }
            if (totalLayers <= 0) {
                throw new IllegalArgumentException("totalLayers must be > 0");
            }
            if (modelWeightsBytes <= 0 || globalTensorsBytes < 0
                    || kvCacheBytesTotal < 0 || safetyMarginBytes < 0) {
                throw new IllegalArgumentException("byte requirements must be valid (weights > 0, others >= 0)");
            }
        }

        public long singleWorkerRequiredBytes() {
            return Math.addExact(
                    Math.addExact(modelWeightsBytes, globalTensorsBytes),
                    Math.addExact(kvCacheBytesTotal, safetyMarginBytes));
        }

        /** Conservative ceiling bytes per transformer layer for weights alone. */
        public long weightsBytesPerLayerCeil() {
            return ceilDiv(modelWeightsBytes, totalLayers);
        }

        /** Conservative ceiling bytes per transformer layer for KV cache alone. */
        public long kvBytesPerLayerCeil() {
            return ceilDiv(kvCacheBytesTotal, totalLayers);
        }

        public long totalBytesPerLayerCeil() {
            return Math.addExact(weightsBytesPerLayerCeil(), kvBytesPerLayerCeil());
        }
    }

    /** Thrown when eligible workers cannot collectively fit the requested model. */
    public static final class InsufficientVramException extends RuntimeException {
        private static final long serialVersionUID = 1L;
        private final long requiredBytes;
        private final long availableBytes;

        public InsufficientVramException(String message, long requiredBytes, long availableBytes) {
            super(message);
            this.requiredBytes = requiredBytes;
            this.availableBytes = availableBytes;
        }

        public long requiredBytes() {
            return requiredBytes;
        }

        public long availableBytes() {
            return availableBytes;
        }
    }

    private static final double NEUTRAL_GPU_UTIL_PCT = 50.0;
    private static final double NEUTRAL_CPU_UTIL_PCT = 50.0;
    private static final double NEUTRAL_LATENCY_MS = 50.0;
    private static final double LATENCY_SCALE_MS = 100.0;

    /** Weights controlling composite worker scoring (all >= 0, at least one > 0). */
    public record SchedulingWeights(
            double vramHeadroomWeight,
            double gpuIdleWeight,
            double cpuIdleWeight,
            double sessionLoadWeight,
            double latencyPenaltyWeight
    ) {
        public SchedulingWeights {
            validateWeight(vramHeadroomWeight, "vramHeadroomWeight");
            validateWeight(gpuIdleWeight, "gpuIdleWeight");
            validateWeight(cpuIdleWeight, "cpuIdleWeight");
            validateWeight(sessionLoadWeight, "sessionLoadWeight");
            validateWeight(latencyPenaltyWeight, "latencyPenaltyWeight");
            if (vramHeadroomWeight + gpuIdleWeight + cpuIdleWeight
                    + sessionLoadWeight + latencyPenaltyWeight <= 0.0) {
                throw new IllegalArgumentException("At least one scheduling weight must be > 0");
            }
        }

        public double totalWeight() {
            return vramHeadroomWeight + gpuIdleWeight + cpuIdleWeight
                    + sessionLoadWeight + latencyPenaltyWeight;
        }

        public static SchedulingWeights defaults() {
            return new SchedulingWeights(0.35, 0.25, 0.15, 0.15, 0.10);
        }

        private static void validateWeight(double weight, String name) {
            if (!Double.isFinite(weight) || weight < 0.0) {
                throw new IllegalArgumentException(name + " must be finite and >= 0");
            }
        }
    }

    /** Deterministic composite score breakdown for a single candidate worker. */
    public record WorkerScore(
            String workerId,
            double score,
            long vramAvailableBytes,
            double gpuUtilizationPct,
            double cpuUtilizationPct,
            int activeSessions,
            double networkLatencyMs
    ) {
        public WorkerScore {
            if (workerId == null || workerId.isBlank()) {
                throw new IllegalArgumentException("workerId must not be null or blank");
            }
            if (!Double.isFinite(score)) {
                throw new IllegalArgumentException("score must be finite");
            }
            if (vramAvailableBytes < 0) {
                throw new IllegalArgumentException("vramAvailableBytes must be >= 0");
            }
            if (!Double.isFinite(gpuUtilizationPct) || gpuUtilizationPct < 0.0 || gpuUtilizationPct > 100.0) {
                throw new IllegalArgumentException("gpuUtilizationPct must be finite and in [0, 100]");
            }
            if (!Double.isFinite(cpuUtilizationPct) || cpuUtilizationPct < 0.0 || cpuUtilizationPct > 100.0) {
                throw new IllegalArgumentException("cpuUtilizationPct must be finite and in [0, 100]");
            }
            if (activeSessions < 0) {
                throw new IllegalArgumentException("activeSessions must be >= 0");
            }
            if (!Double.isFinite(networkLatencyMs) || networkLatencyMs < 0.0) {
                throw new IllegalArgumentException("networkLatencyMs must be finite and >= 0");
            }
        }
    }

    private static final Comparator<WorkerSnapshot> BY_VRAM_DESC_THEN_ID =
            Comparator.comparingLong(WorkerSnapshot::vramAvailableBytes)
                    .reversed()
                    .thenComparing(WorkerSnapshot::workerId);

    private static final Comparator<WorkerScore> BY_SCORE_DESC_THEN_ID =
            Comparator.comparingDouble(WorkerScore::score)
                    .reversed()
                    .thenComparing(WorkerScore::workerId);

    /**
     * Computes a deterministic higher-is-better composite score in {@code [0.0, 1.0]}
     * for a worker snapshot, optional live metrics, and optional network latency.
     *
     * <p>When {@code metrics} is {@code null}, neutral 50% GPU/CPU utilization defaults
     * are applied. When {@code networkLatencyMs} is negative or non-finite, a neutral
     * {@value #NEUTRAL_LATENCY_MS} ms default is applied.</p>
     */
    public WorkerScore scoreWorker(
            WorkerSnapshot snapshot,
            WorkerMetrics metrics,
            double networkLatencyMs,
            SchedulingWeights weights
    ) {
        Objects.requireNonNull(snapshot, "snapshot must not be null");
        Objects.requireNonNull(weights, "weights must not be null");

        double gpuUtil = (metrics != null) ? metrics.gpuUtilizationPct() : NEUTRAL_GPU_UTIL_PCT;
        double cpuUtil = (metrics != null) ? metrics.cpuUtilizationPct() : NEUTRAL_CPU_UTIL_PCT;
        int activeSessions = (metrics != null)
                ? Math.max(snapshot.activeSessions(), metrics.activeSessions())
                : snapshot.activeSessions();
        double latencyMs = (Double.isFinite(networkLatencyMs) && networkLatencyMs >= 0.0)
                ? networkLatencyMs
                : NEUTRAL_LATENCY_MS;

        long vramAvailable = snapshot.vramAvailableBytes();
        double vramHeadroom = snapshot.vramTotalBytes() > 0L
                ? clamp01((double) vramAvailable / snapshot.vramTotalBytes())
                : 0.0;
        double gpuIdle = clamp01((100.0 - gpuUtil) / 100.0);
        double cpuIdle = clamp01((100.0 - cpuUtil) / 100.0);
        double sessionHeadroom = clamp01(1.0 - ((double) activeSessions / snapshot.maxConcurrentSessions()));
        double latencyScore = 1.0 / (1.0 + (latencyMs / LATENCY_SCALE_MS));

        double weightedSum = (weights.vramHeadroomWeight() * vramHeadroom)
                + (weights.gpuIdleWeight() * gpuIdle)
                + (weights.cpuIdleWeight() * cpuIdle)
                + (weights.sessionLoadWeight() * sessionHeadroom)
                + (weights.latencyPenaltyWeight() * latencyScore);
        double composite = weightedSum / weights.totalWeight();

        return new WorkerScore(
                snapshot.workerId(),
                composite,
                vramAvailable,
                gpuUtil,
                cpuUtil,
                activeSessions,
                latencyMs);
    }

    /**
     * Scores and ranks all schedulable ({@code AVAILABLE} with spare session capacity)
     * candidates in descending composite score order, tie-breaking by {@code workerId}.
     */
    public List<WorkerScore> rankWorkers(
            List<WorkerSnapshot> candidates,
            Map<String, WorkerMetrics> latestMetrics,
            Map<String, Double> workerLatenciesMs,
            SchedulingWeights weights
    ) {
        Objects.requireNonNull(candidates, "candidates must not be null");
        Objects.requireNonNull(weights, "weights must not be null");
        Map<String, WorkerMetrics> metricsMap = (latestMetrics != null) ? latestMetrics : Map.of();
        Map<String, Double> latencyMap = (workerLatenciesMs != null) ? workerLatenciesMs : Map.of();

        List<WorkerScore> ranked = new ArrayList<>(candidates.size());
        for (WorkerSnapshot candidate : candidates) {
            if (candidate == null || !candidate.isSchedulable()) {
                continue;
            }
            WorkerMetrics metrics = metricsMap.get(candidate.workerId());
            Double latencyObj = latencyMap.get(candidate.workerId());
            double latencyMs = (latencyObj != null) ? latencyObj : NEUTRAL_LATENCY_MS;
            ranked.add(scoreWorker(candidate, metrics, latencyMs, weights));
        }
        ranked.sort(BY_SCORE_DESC_THEN_ID);
        return List.copyOf(ranked);
    }

    /**
     * Plans a {@link StageRole#SINGLE} or proportional multi-stage pipeline using
     * live worker metrics, network latencies, and configurable {@link SchedulingWeights}.
     *
     * <p>For {@code SINGLE} placement, the highest-scoring eligible worker that fits
     * the full model is selected. For multi-stage placement, workers are ordered by
     * descending composite score (tie-breaking by {@code workerId}) while preserving
     * contiguous non-overlapping {@code 0..totalLayers-1} coverage proportional to
     * usable VRAM.</p>
     */
    public PipelineAssignment planWithMetrics(
            String sessionId,
            int pipelineEpoch,
            ModelRequirements requirements,
            List<WorkerSnapshot> candidates,
            Map<String, WorkerMetrics> latestMetrics,
            Map<String, Double> workerLatenciesMs,
            SchedulingWeights weights
    ) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new IllegalArgumentException("sessionId must not be null or blank");
        }
        if (pipelineEpoch < 0) {
            throw new IllegalArgumentException("pipelineEpoch must be >= 0");
        }
        Objects.requireNonNull(requirements, "requirements must not be null");
        Objects.requireNonNull(candidates, "candidates must not be null");
        Objects.requireNonNull(weights, "weights must not be null");

        Map<String, WorkerSnapshot> byId = new HashMap<>(candidates.size() * 2);
        for (WorkerSnapshot candidate : candidates) {
            if (candidate != null && candidate.isSchedulable()) {
                byId.put(candidate.workerId(), candidate);
            }
        }

        List<WorkerScore> ranked = rankWorkers(candidates, latestMetrics, workerLatenciesMs, weights);
        long singleRequired = requirements.singleWorkerRequiredBytes();
        long totalAvailable = ranked.stream().mapToLong(WorkerScore::vramAvailableBytes).sum();

        if (ranked.isEmpty()) {
            throw new InsufficientVramException(
                    "No schedulable AVAILABLE workers for model " + requirements.modelId(),
                    singleRequired,
                    0L);
        }

        // 1. Prefer SINGLE placement on the highest-scoring worker that fits the entire model.
        for (WorkerScore candidateScore : ranked) {
            if (candidateScore.vramAvailableBytes() >= singleRequired) {
                ShardAssignment only = new ShardAssignment(
                        0,
                        candidateScore.workerId(),
                        requirements.modelId(),
                        requirements.modelVersion(),
                        StageRole.SINGLE,
                        0,
                        requirements.totalLayers() - 1,
                        true,
                        true,
                        true,
                        singleRequired,
                        requirements.kvCacheBytesTotal());
                return new PipelineAssignment(
                        sessionId,
                        pipelineEpoch,
                        requirements.modelId(),
                        requirements.modelVersion(),
                        requirements.totalLayers(),
                        List.of(only),
                        singleRequired);
            }
        }

        // 2. Multi-stage pipeline: order eligible workers by descending composite score
        //    (tie-broken by workerId), capped at totalLayers.
        int maxWorkers = Math.min(ranked.size(), requirements.totalLayers());
        List<WorkerSnapshot> pool = new ArrayList<>(maxWorkers);
        for (int i = 0; i < maxWorkers; i++) {
            pool.add(byId.get(ranked.get(i).workerId()));
        }

        while (pool.size() >= 2) {
            PipelineAssignment planned = tryBuildMultiStage(sessionId, pipelineEpoch, requirements, pool);
            if (planned != null) {
                return planned;
            }
            // Drop the smallest-VRAM worker (preserving score order of remaining workers) and retry.
            int smallestIdx = 0;
            long smallestVram = pool.getFirst().vramAvailableBytes();
            for (int i = 1; i < pool.size(); i++) {
                long vram = pool.get(i).vramAvailableBytes();
                if (vram < smallestVram) {
                    smallestVram = vram;
                    smallestIdx = i;
                }
            }
            pool.remove(smallestIdx);
        }

        throw new InsufficientVramException(
                "Insufficient VRAM across " + ranked.size() + " eligible worker(s) for model "
                        + requirements.modelId() + " (need at least " + singleRequired
                        + " bytes plus multi-stage overhead, available " + totalAvailable + " bytes)",
                singleRequired,
                totalAvailable);
    }

    private static double clamp01(double value) {
        if (value <= 0.0) {
            return 0.0;
        }
        return Math.min(1.0, value);
    }

    /**
     * Plans either a {@link StageRole#SINGLE} placement or a proportional multi-stage
     * {@code FIRST -> MIDDLE* -> LAST} pipeline.
     */
    public PipelineAssignment plan(
            String sessionId,
            int pipelineEpoch,
            ModelRequirements requirements,
            List<WorkerSnapshot> candidates
    ) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new IllegalArgumentException("sessionId must not be null or blank");
        }
        if (pipelineEpoch < 0) {
            throw new IllegalArgumentException("pipelineEpoch must be >= 0");
        }
        Objects.requireNonNull(requirements, "requirements must not be null");
        Objects.requireNonNull(candidates, "candidates must not be null");

        List<WorkerSnapshot> eligible = candidates.stream()
                .filter(Objects::nonNull)
                .filter(WorkerSnapshot::isSchedulable)
                .sorted(BY_VRAM_DESC_THEN_ID)
                .toList();

        long singleRequired = requirements.singleWorkerRequiredBytes();
        long totalAvailable = eligible.stream().mapToLong(WorkerSnapshot::vramAvailableBytes).sum();

        if (eligible.isEmpty()) {
            throw new InsufficientVramException(
                    "No schedulable AVAILABLE workers for model " + requirements.modelId(),
                    singleRequired,
                    0L);
        }

        // 1. Prefer SINGLE placement if the highest-VRAM eligible worker fits everything.
        WorkerSnapshot bestSingle = eligible.getFirst();
        if (bestSingle.vramAvailableBytes() >= singleRequired) {
            ShardAssignment only = new ShardAssignment(
                    0,
                    bestSingle.workerId(),
                    requirements.modelId(),
                    requirements.modelVersion(),
                    StageRole.SINGLE,
                    0,
                    requirements.totalLayers() - 1,
                    true,
                    true,
                    true,
                    singleRequired,
                    requirements.kvCacheBytesTotal());
            return new PipelineAssignment(
                    sessionId,
                    pipelineEpoch,
                    requirements.modelId(),
                    requirements.modelVersion(),
                    requirements.totalLayers(),
                    List.of(only),
                    singleRequired);
        }

        // 2. Multi-stage pipeline: cap worker count at totalLayers (each stage owns >= 1 layer).
        int maxWorkers = Math.min(eligible.size(), requirements.totalLayers());
        List<WorkerSnapshot> pool = new ArrayList<>(eligible.subList(0, maxWorkers));

        while (pool.size() >= 2) {
            // Order stages: place highest-VRAM worker at FIRST (embeddings),
            // second-highest at LAST (final norm / LM head), others in MIDDLE.
            List<WorkerSnapshot> ordered = orderForPipelineRoles(pool);
            PipelineAssignment planned = tryBuildMultiStage(sessionId, pipelineEpoch, requirements, ordered);
            if (planned != null) {
                return planned;
            }
            // Drop the smallest-VRAM worker (always at the end of pool) and retry.
            pool.removeLast();
        }

        throw new InsufficientVramException(
                "Insufficient VRAM across " + eligible.size() + " eligible worker(s) for model "
                        + requirements.modelId() + " (need at least " + singleRequired
                        + " bytes plus multi-stage overhead, available " + totalAvailable + " bytes)",
                singleRequired,
                totalAvailable);
    }

    /**
     * Arranges a VRAM-descending worker list into pipeline role order:
     * index 0 (FIRST) = largest VRAM, last index (LAST) = second-largest VRAM,
     * intermediate indices (MIDDLE) = remaining workers sorted by workerId ascending
     * for deterministic stage ordering when VRAM is homogeneous.
     */
    private static List<WorkerSnapshot> orderForPipelineRoles(List<WorkerSnapshot> descendingByVram) {
        if (descendingByVram.size() == 2) {
            return List.copyOf(descendingByVram);
        }
        WorkerSnapshot first = descendingByVram.get(0);
        WorkerSnapshot last = descendingByVram.get(1);
        List<WorkerSnapshot> middles = new ArrayList<>(descendingByVram.subList(2, descendingByVram.size()));
        middles.sort(Comparator.comparing(WorkerSnapshot::workerId));

        // If all workers have identical available VRAM, preserve natural workerId order.
        long maxVram = descendingByVram.getFirst().vramAvailableBytes();
        long minVram = descendingByVram.getLast().vramAvailableBytes();
        if (maxVram == minVram) {
            List<WorkerSnapshot> byId = new ArrayList<>(descendingByVram);
            byId.sort(Comparator.comparing(WorkerSnapshot::workerId));
            return List.copyOf(byId);
        }

        List<WorkerSnapshot> ordered = new ArrayList<>(descendingByVram.size());
        ordered.add(first);
        ordered.addAll(middles);
        ordered.add(last);
        return List.copyOf(ordered);
    }

    private static PipelineAssignment tryBuildMultiStage(
            String sessionId,
            int pipelineEpoch,
            ModelRequirements req,
            List<WorkerSnapshot> ordered
    ) {
        int n = ordered.size();
        long perLayerBytes = req.totalBytesPerLayerCeil();
        long[] overheads = new long[n];
        long[] netCapacities = new long[n];
        long[] maxLayers = new long[n];
        long totalNet = 0L;
        long maxTotalLayersPossible = 0L;

        for (int i = 0; i < n; i++) {
            boolean isFirst = (i == 0);
            boolean isLast = (i == n - 1);
            // FIRST holds token_embd.weight; LAST holds output_norm.weight (+ output.weight when untied).
            long globalOverhead = (isFirst || isLast) ? req.globalTensorsBytes() : 0L;
            overheads[i] = Math.addExact(req.safetyMarginBytes(), globalOverhead);
            long net = ordered.get(i).vramAvailableBytes() - overheads[i];
            long capLayers = net / perLayerBytes;
            if (net <= 0 || capLayers < 1) {
                return null;
            }
            netCapacities[i] = net;
            maxLayers[i] = Math.min(capLayers, req.totalLayers());
            totalNet = Math.addExact(totalNet, net);
            maxTotalLayersPossible += maxLayers[i];
        }

        if (maxTotalLayersPossible < req.totalLayers()) {
            return null;
        }

        int[] allocation = allocateProportionalLayers(req.totalLayers(), netCapacities, maxLayers, totalNet);
        if (allocation == null) {
            return null;
        }

        List<ShardAssignment> stages = new ArrayList<>(n);
        int cursor = 0;
        long totalEstimatedVram = 0L;
        for (int i = 0; i < n; i++) {
            int layers = allocation[i];
            int start = cursor;
            int end = cursor + layers - 1;
            cursor = end + 1;

            StageRole role = (i == 0) ? StageRole.FIRST
                    : (i == n - 1) ? StageRole.LAST
                    : StageRole.MIDDLE;
            long estKv = Math.multiplyExact((long) layers, req.kvBytesPerLayerCeil());
            long estVram = Math.addExact(overheads[i], Math.multiplyExact((long) layers, perLayerBytes));
            if (estVram > ordered.get(i).vramAvailableBytes()) {
                return null;
            }
            totalEstimatedVram = Math.addExact(totalEstimatedVram, estVram);

            stages.add(new ShardAssignment(
                    i,
                    ordered.get(i).workerId(),
                    req.modelId(),
                    req.modelVersion(),
                    role,
                    start,
                    end,
                    role == StageRole.FIRST,
                    role == StageRole.LAST,
                    role == StageRole.LAST,
                    estVram,
                    estKv));
        }

        if (cursor != req.totalLayers()) {
            return null;
        }

        return new PipelineAssignment(
                sessionId,
                pipelineEpoch,
                req.modelId(),
                req.modelVersion(),
                req.totalLayers(),
                stages,
                totalEstimatedVram);
    }

    /**
     * Hamilton (largest-remainder) proportional integer allocation enforcing:
     * 1 <= allocation[i] <= maxLayers[i] and sum(allocation) == totalLayers.
     */
    private static int[] allocateProportionalLayers(
            int totalLayers,
            long[] weights,
            long[] maxLayers,
            long totalWeight
    ) {
        int n = weights.length;
        int[] alloc = new int[n];
        double[] ideal = new double[n];
        double[] remainder = new double[n];
        int assigned = 0;

        for (int i = 0; i < n; i++) {
            ideal[i] = ((double) totalLayers * weights[i]) / totalWeight;
            int base = (int) Math.floor(ideal[i]);
            int clamped = (int) Math.min(maxLayers[i], Math.max(1, base));
            alloc[i] = clamped;
            remainder[i] = ideal[i] - clamped;
            assigned += clamped;
        }

        // Distribute remaining layers to workers with capacity headroom and largest positive remainder.
        while (assigned < totalLayers) {
            int bestIdx = -1;
            double bestRem = Double.NEGATIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                if (alloc[i] < maxLayers[i]) {
                    double rem = remainder[i];
                    if (rem > bestRem || (rem == bestRem && bestIdx >= 0 && weights[i] > weights[bestIdx])) {
                        bestRem = rem;
                        bestIdx = i;
                    }
                }
            }
            if (bestIdx < 0) {
                return null;
            }
            alloc[bestIdx]++;
            remainder[bestIdx] -= 1.0;
            assigned++;
        }

        // Trim surplus layers (from min-1 clamping) starting with smallest remainder.
        while (assigned > totalLayers) {
            int worstIdx = -1;
            double worstRem = Double.POSITIVE_INFINITY;
            for (int i = 0; i < n; i++) {
                if (alloc[i] > 1) {
                    double rem = remainder[i];
                    if (rem < worstRem || (rem == worstRem && worstIdx >= 0 && weights[i] < weights[worstIdx])) {
                        worstRem = rem;
                        worstIdx = i;
                    }
                }
            }
            if (worstIdx < 0) {
                return null;
            }
            alloc[worstIdx]--;
            remainder[worstIdx] += 1.0;
            assigned--;
        }

        return alloc;
    }

    private static long ceilDiv(long numerator, long denominator) {
        if (numerator == 0L) {
            return 0L;
        }
        return ((numerator - 1L) / denominator) + 1L;
    }
}
