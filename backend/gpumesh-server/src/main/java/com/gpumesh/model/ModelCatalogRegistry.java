package com.gpumesh.model;

import java.time.Instant;
import java.util.Comparator;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Thread-safe in-memory v2 model catalog registry.
 */
public final class ModelCatalogRegistry {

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
            Instant registeredAt
    ) {
        public ModelCatalogEntry {
            if (modelId == null || modelId.isBlank()) {
                throw new IllegalArgumentException("modelId must not be null or blank");
            }
            if (architecture == null || architecture.isBlank()) {
                throw new IllegalArgumentException("architecture must not be null or blank");
            }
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
            registeredAt = registeredAt != null ? registeredAt : Instant.now();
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
