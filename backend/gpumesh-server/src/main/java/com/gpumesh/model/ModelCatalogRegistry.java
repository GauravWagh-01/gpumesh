package com.gpumesh.model;

import java.time.Instant;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Thread-safe in-memory v2 model catalog registry with v2-M3 multi-architecture validation
 * and optional KV cache geometry metadata.
 */
public final class ModelCatalogRegistry {

    public static final List<String> SUPPORTED_ARCHITECTURES = List.of("llama", "mistral", "qwen2", "gemma2");
    private static final Set<String> SUPPORTED_ARCHITECTURE_SET = Set.copyOf(SUPPORTED_ARCHITECTURES);
    private static final Set<String> SUPPORTED_KV_DTYPES = Set.of("FP16", "FP8", "Q8_0");

    public static final int DEFAULT_KV_HEADS = 8;
    public static final int DEFAULT_HEAD_DIM = 128;
    public static final String DEFAULT_KV_DTYPE = "FP16";

    /** Returns {@code true} iff {@code arch} is one of the v2-M3 supported architectures (case-insensitive). */
    public static boolean isSupportedArchitecture(String arch) {
        if (arch == null || arch.isBlank()) {
            return false;
        }
        return SUPPORTED_ARCHITECTURE_SET.contains(arch.trim().toLowerCase(Locale.ROOT));
    }

    /**
     * Immutable metadata entry for a registered model in the v2 catalog.
     */
    public record ModelCatalogEntry(
            String modelId,
            String architecture,
            String version,
            int totalLayers,
            boolean tiedEmbeddings,
            long sizeBytes,
            String manifestSha256,
            String runtimeMode,
            Instant registeredAt,
            int kvHeads,
            int headDim,
            String kvDtype
    ) {
        public ModelCatalogEntry {
            if (modelId == null || modelId.isBlank()) {
                throw new IllegalArgumentException("modelId must not be null or blank");
            }
            if (architecture == null || architecture.isBlank()) {
                throw new IllegalArgumentException("architecture must not be null or blank");
            }
            String normalizedArch = architecture.trim().toLowerCase(Locale.ROOT);
            if (!SUPPORTED_ARCHITECTURE_SET.contains(normalizedArch)) {
                throw new IllegalArgumentException(
                        "Unsupported architecture: " + architecture + " (supported: " + SUPPORTED_ARCHITECTURES + ")");
            }
            architecture = normalizedArch;

            if (version == null || version.isBlank()) {
                throw new IllegalArgumentException("version must not be null or blank");
            }
            if (totalLayers <= 0) {
                throw new IllegalArgumentException("totalLayers must be > 0");
            }
            if (sizeBytes < 0) {
                throw new IllegalArgumentException("sizeBytes must be >= 0");
            }
            if (manifestSha256 == null || manifestSha256.isBlank()) {
                throw new IllegalArgumentException("manifestSha256 must not be null or blank");
            }
            if (runtimeMode == null || runtimeMode.isBlank()) {
                throw new IllegalArgumentException("runtimeMode must not be null or blank");
            }
            if (kvHeads <= 0) {
                throw new IllegalArgumentException("kvHeads must be > 0");
            }
            if (headDim <= 0) {
                throw new IllegalArgumentException("headDim must be > 0");
            }
            if (kvDtype == null || kvDtype.isBlank()) {
                kvDtype = DEFAULT_KV_DTYPE;
            } else {
                String normalizedDtype = kvDtype.trim().toUpperCase(Locale.ROOT);
                if (!SUPPORTED_KV_DTYPES.contains(normalizedDtype)) {
                    throw new IllegalArgumentException(
                            "Unsupported kvDtype: " + kvDtype + " (supported: " + SUPPORTED_KV_DTYPES + ")");
                }
                kvDtype = normalizedDtype;
            }
            registeredAt = registeredAt != null ? registeredAt : Instant.now();
        }

        /** Backwards-compatible 9-argument constructor using default KV geometry (8 KV heads, 128 headDim, FP16). */
        public ModelCatalogEntry(
                String modelId,
                String architecture,
                String version,
                int totalLayers,
                boolean tiedEmbeddings,
                long sizeBytes,
                String manifestSha256,
                String runtimeMode,
                Instant registeredAt
        ) {
            this(
                    modelId,
                    architecture,
                    version,
                    totalLayers,
                    tiedEmbeddings,
                    sizeBytes,
                    manifestSha256,
                    runtimeMode,
                    registeredAt,
                    DEFAULT_KV_HEADS,
                    DEFAULT_HEAD_DIM,
                    DEFAULT_KV_DTYPE);
        }
    }

    private final ConcurrentHashMap<String, ModelCatalogEntry> entries = new ConcurrentHashMap<>();

    public ModelCatalogEntry register(ModelCatalogEntry entry) {
        Objects.requireNonNull(entry, "entry must not be null");
        entries.put(entry.modelId(), entry);
        return entry;
    }

    public Optional<ModelCatalogEntry> get(String modelId) {
        if (modelId == null || modelId.isBlank()) {
            return Optional.empty();
        }
        return Optional.ofNullable(entries.get(modelId));
    }

    public List<ModelCatalogEntry> list() {
        return entries.values().stream()
                .sorted(Comparator.comparing(ModelCatalogEntry::modelId))
                .toList();
    }

    public int size() {
        return entries.size();
    }
}
