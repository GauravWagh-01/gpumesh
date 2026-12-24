package com.gpumesh.scheduler;

import java.util.Locale;
import java.util.Objects;

/**
 * Partial GPU offload placement planner (v2-M3).
 *
 * <p>Computes how many assigned transformer layers can be offloaded to GPU VRAM
 * ({@code nGpuLayers}) after reserving safety margin and KV cache headroom, with
 * remaining layers falling back to CPU.</p>
 */
public final class GpuPlacementPlanner {

    private GpuPlacementPlanner() {
    }

    /** Supported model architecture families. */
    public enum ModelArchitecture {
        LLAMA,
        MISTRAL,
        QWEN2,
        GEMMA2;

        /** Parses an architecture name case-insensitively. */
        public static ModelArchitecture fromString(String value) {
            if (value == null || value.isBlank()) {
                throw new IllegalArgumentException("architecture must not be null or blank");
            }
            return ModelArchitecture.valueOf(value.trim().toUpperCase(Locale.ROOT));
        }
    }

    /** Execution backend available on a worker node. */
    public enum GpuBackendType {
        CUDA,
        VULKAN,
        CPU
    }

    /** Snapshot of a node's GPU memory capacity and safety margin. */
    public record NodeGpuCapacity(
            String nodeId,
            GpuBackendType backend,
            long vramTotalBytes,
            long vramFreeBytes,
            int safetyMarginPct
    ) {
        public NodeGpuCapacity {
            if (nodeId == null || nodeId.isBlank()) {
                throw new IllegalArgumentException("nodeId must not be null or blank");
            }
            Objects.requireNonNull(backend, "backend must not be null");
            if (vramTotalBytes < 0) {
                throw new IllegalArgumentException("vramTotalBytes must be >= 0");
            }
            if (vramFreeBytes < 0) {
                throw new IllegalArgumentException("vramFreeBytes must be >= 0");
            }
            if (safetyMarginPct < 0 || safetyMarginPct > 100) {
                throw new IllegalArgumentException("safetyMarginPct must be in [0, 100]");
            }
        }
    }

    /** Layer offload split computed for a node. */
    public record OffloadPlan(
            String nodeId,
            ModelArchitecture architecture,
            GpuBackendType backend,
            int assignedLayers,
            int gpuOffloadLayers,
            int cpuFallbackLayers,
            long estimatedVramUsedBytes
    ) {
        public OffloadPlan {
            if (nodeId == null || nodeId.isBlank()) {
                throw new IllegalArgumentException("nodeId must not be null or blank");
            }
            Objects.requireNonNull(architecture, "architecture must not be null");
            Objects.requireNonNull(backend, "backend must not be null");
            if (assignedLayers < 0 || gpuOffloadLayers < 0 || cpuFallbackLayers < 0) {
                throw new IllegalArgumentException("layer counts must be >= 0");
            }
            if (gpuOffloadLayers + cpuFallbackLayers != assignedLayers) {
                throw new IllegalArgumentException("gpuOffloadLayers + cpuFallbackLayers must equal assignedLayers");
            }
            if (estimatedVramUsedBytes < 0) {
                throw new IllegalArgumentException("estimatedVramUsedBytes must be >= 0");
            }
        }
    }

    /**
     * Plans partial GPU layer offload for {@code assignedLayers} on {@code node}.
     *
     * <p>Computes {@code usableVram = vramFreeBytes * (100 - safetyMarginPct) / 100 - kvReserveBytes},
     * {@code gpuOffloadLayers = clamp(usableVram / bytesPerLayer, 0, assignedLayers)}
     * (0 when {@code backend == CPU} or {@code usableVram <= 0}), and
     * {@code cpuFallbackLayers = assignedLayers - gpuOffloadLayers}.</p>
     */
    public static OffloadPlan planPartialOffload(
            ModelArchitecture arch,
            NodeGpuCapacity node,
            int assignedLayers,
            long bytesPerLayer,
            long kvReserveBytes
    ) {
        Objects.requireNonNull(arch, "arch must not be null");
        Objects.requireNonNull(node, "node must not be null");
        if (assignedLayers < 0) {
            throw new IllegalArgumentException("assignedLayers must be >= 0");
        }
        if (bytesPerLayer <= 0) {
            throw new IllegalArgumentException("bytesPerLayer must be > 0");
        }
        if (kvReserveBytes < 0) {
            throw new IllegalArgumentException("kvReserveBytes must be >= 0");
        }

        long usableVram = (node.vramFreeBytes() * (100L - node.safetyMarginPct())) / 100L - kvReserveBytes;

        int gpuOffloadLayers;
        if (node.backend() == GpuBackendType.CPU || usableVram <= 0L || assignedLayers == 0) {
            gpuOffloadLayers = 0;
        } else {
            long fitLayers = usableVram / bytesPerLayer;
            gpuOffloadLayers = (int) Math.max(0L, Math.min(fitLayers, (long) assignedLayers));
        }

        int cpuFallbackLayers = assignedLayers - gpuOffloadLayers;
        long estimatedVramUsedBytes = gpuOffloadLayers == 0
                ? 0L
                : Math.addExact(Math.multiplyExact((long) gpuOffloadLayers, bytesPerLayer), kvReserveBytes);

        return new OffloadPlan(
                node.nodeId(),
                arch,
                node.backend(),
                assignedLayers,
                gpuOffloadLayers,
                cpuFallbackLayers,
                estimatedVramUsedBytes);
    }
}
