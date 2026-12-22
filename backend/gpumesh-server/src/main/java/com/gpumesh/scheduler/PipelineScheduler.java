package com.gpumesh.scheduler;

import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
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

    private static final Comparator<WorkerSnapshot> BY_VRAM_DESC_THEN_ID =
            Comparator.comparingLong(WorkerSnapshot::vramAvailableBytes)
                    .reversed()
                    .thenComparing(WorkerSnapshot::workerId);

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
