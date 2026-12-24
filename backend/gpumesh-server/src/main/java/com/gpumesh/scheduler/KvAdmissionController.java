package com.gpumesh.scheduler;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.locks.ReentrantLock;

/**
 * Thread-safe KV cache admission controller (v2-M3).
 *
 * <p>Reserves full-context KV cache memory at session admission time. When free
 * KV budget on a node is insufficient, evicts idle ({@code active == false})
 * sessions in oldest {@code lastActivityEpochMs} order first, while never
 * evicting active ({@code active == true}) sessions.</p>
 */
public final class KvAdmissionController {

    /** KV cache element storage precision / quantization format. */
    public enum KvDtype {
        FP16(2),
        FP8(1),
        Q8_0(1);

        private final int bytesPerElement;

        KvDtype(int bytesPerElement) {
            this.bytesPerElement = bytesPerElement;
        }

        public int bytesPerElement() {
            return bytesPerElement;
        }
    }

    /** GQA/MHA KV cache geometry for a model. */
    public record ModelKvShape(
            int numLayers,
            int numKvHeads,
            int headDim,
            KvDtype kvDtype
    ) {
        public ModelKvShape {
            if (numLayers <= 0) {
                throw new IllegalArgumentException("numLayers must be > 0");
            }
            if (numKvHeads <= 0) {
                throw new IllegalArgumentException("numKvHeads must be > 0");
            }
            if (headDim <= 0) {
                throw new IllegalArgumentException("headDim must be > 0");
            }
            Objects.requireNonNull(kvDtype, "kvDtype must not be null");
        }

        /** KV cache bytes per token across all {@code numLayers} (K + V). */
        public long bytesPerTokenAllLayers() {
            return bytesForFullContext(numLayers, 1);
        }

        /**
         * Full-context KV cache bytes for {@code layerCount} layers and {@code maxContextLen} tokens:
         * {@code 2 * layerCount * numKvHeads * headDim * maxContextLen * kvDtype.bytesPerElement()}.
         */
        public long bytesForFullContext(int layerCount, int maxContextLen) {
            if (layerCount <= 0) {
                throw new IllegalArgumentException("layerCount must be > 0");
            }
            if (maxContextLen <= 0) {
                throw new IllegalArgumentException("maxContextLen must be > 0");
            }
            long perTokenPerLayer = Math.multiplyExact(2L,
                    Math.multiplyExact((long) numKvHeads * headDim, kvDtype.bytesPerElement()));
            return Math.multiplyExact(
                    Math.multiplyExact(perTokenPerLayer, layerCount),
                    maxContextLen);
        }
    }

    /** Tracked KV reservation for a single inference session on a node. */
    public record SessionReservation(
            String sessionId,
            String nodeId,
            long reservedBytes,
            boolean active,
            long lastActivityEpochMs
    ) {
        public SessionReservation {
            if (sessionId == null || sessionId.isBlank()) {
                throw new IllegalArgumentException("sessionId must not be null or blank");
            }
            if (nodeId == null || nodeId.isBlank()) {
                throw new IllegalArgumentException("nodeId must not be null or blank");
            }
            if (reservedBytes < 0) {
                throw new IllegalArgumentException("reservedBytes must be >= 0");
            }
        }
    }

    /** Outcome of a KV admission request. */
    public enum AdmissionStatus {
        ADMITTED,
        ADMITTED_AFTER_EVICTION,
        REJECTED_INSUFFICIENT_KV
    }

    /** Result of {@link #admitSession(String, String, long, long)}. */
    public record AdmissionResult(
            AdmissionStatus status,
            long reservedBytes,
            List<String> evictedSessionIds
    ) {
        public AdmissionResult {
            Objects.requireNonNull(status, "status must not be null");
            if (reservedBytes < 0) {
                throw new IllegalArgumentException("reservedBytes must be >= 0");
            }
            evictedSessionIds = evictedSessionIds == null ? List.of() : List.copyOf(evictedSessionIds);
        }
    }

    private final ReentrantLock lock = new ReentrantLock();
    private final Map<String, Long> nodeBudgets = new HashMap<>();
    private final Map<String, SessionReservation> sessions = new HashMap<>();

    /** Sets or updates the maximum KV cache byte budget for {@code nodeId}. */
    public void setNodeKvBudget(String nodeId, long maxKvBytes) {
        if (nodeId == null || nodeId.isBlank()) {
            throw new IllegalArgumentException("nodeId must not be null or blank");
        }
        if (maxKvBytes < 0) {
            throw new IllegalArgumentException("maxKvBytes must be >= 0");
        }
        lock.lock();
        try {
            nodeBudgets.put(nodeId, maxKvBytes);
        } finally {
            lock.unlock();
        }
    }

    /**
     * Attempts to admit a session with full-context KV reservation on {@code nodeId}.
     *
     * <p>If free KV budget is insufficient, evicts idle ({@code active == false}) sessions
     * on that node in ascending {@code lastActivityEpochMs} order until enough space is
     * freed. Active ({@code active == true}) sessions are never evicted. If even evicting
     * all idle sessions cannot satisfy {@code requiredBytes}, no sessions are evicted and
     * {@link AdmissionStatus#REJECTED_INSUFFICIENT_KV} is returned.</p>
     */
    public AdmissionResult admitSession(String sessionId, String nodeId, long requiredBytes, long nowEpochMs) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new IllegalArgumentException("sessionId must not be null or blank");
        }
        if (nodeId == null || nodeId.isBlank()) {
            throw new IllegalArgumentException("nodeId must not be null or blank");
        }
        if (requiredBytes < 0) {
            throw new IllegalArgumentException("requiredBytes must be >= 0");
        }

        lock.lock();
        try {
            if (sessions.containsKey(sessionId)) {
                throw new IllegalArgumentException("session already exists: " + sessionId);
            }
            long maxKvBytes = nodeBudgets.getOrDefault(nodeId, 0L);
            if (requiredBytes > maxKvBytes) {
                return new AdmissionResult(AdmissionStatus.REJECTED_INSUFFICIENT_KV, 0L, List.of());
            }

            long reserved = reservedBytesLocked(nodeId);
            long free = maxKvBytes - reserved;
            if (free >= requiredBytes) {
                sessions.put(sessionId, new SessionReservation(sessionId, nodeId, requiredBytes, true, nowEpochMs));
                return new AdmissionResult(AdmissionStatus.ADMITTED, requiredBytes, List.of());
            }

            List<SessionReservation> idleCandidates = new ArrayList<>();
            long totalIdleBytes = 0L;
            for (SessionReservation reservation : sessions.values()) {
                if (reservation.nodeId().equals(nodeId) && !reservation.active()) {
                    idleCandidates.add(reservation);
                    totalIdleBytes += reservation.reservedBytes();
                }
            }

            if (free + totalIdleBytes < requiredBytes) {
                return new AdmissionResult(AdmissionStatus.REJECTED_INSUFFICIENT_KV, 0L, List.of());
            }

            idleCandidates.sort(Comparator
                    .comparingLong(SessionReservation::lastActivityEpochMs)
                    .thenComparing(SessionReservation::sessionId));

            List<String> evicted = new ArrayList<>();
            for (SessionReservation candidate : idleCandidates) {
                if (free >= requiredBytes) {
                    break;
                }
                sessions.remove(candidate.sessionId());
                evicted.add(candidate.sessionId());
                free += candidate.reservedBytes();
            }

            sessions.put(sessionId, new SessionReservation(sessionId, nodeId, requiredBytes, true, nowEpochMs));
            return new AdmissionResult(AdmissionStatus.ADMITTED_AFTER_EVICTION, requiredBytes, evicted);
        } finally {
            lock.unlock();
        }
    }

    /** Marks a session as idle and updates its {@code lastActivityEpochMs}. */
    public void markIdle(String sessionId, long nowEpochMs) {
        updateActiveState(sessionId, false, nowEpochMs);
    }

    /** Marks a session as active and updates its {@code lastActivityEpochMs}. */
    public void markActive(String sessionId, long nowEpochMs) {
        updateActiveState(sessionId, true, nowEpochMs);
    }

    /** Releases any KV reservation held by {@code sessionId}. */
    public void releaseSession(String sessionId) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new IllegalArgumentException("sessionId must not be null or blank");
        }
        lock.lock();
        try {
            sessions.remove(sessionId);
        } finally {
            lock.unlock();
        }
    }

    /** Returns total KV bytes currently reserved on {@code nodeId}. */
    public long reservedBytes(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            throw new IllegalArgumentException("nodeId must not be null or blank");
        }
        lock.lock();
        try {
            return reservedBytesLocked(nodeId);
        } finally {
            lock.unlock();
        }
    }

    /** Returns whether an explicit KV budget was configured for {@code nodeId}. */
    public boolean hasNodeBudget(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            throw new IllegalArgumentException("nodeId must not be null or blank");
        }
        lock.lock();
        try {
            return nodeBudgets.containsKey(nodeId);
        } finally {
            lock.unlock();
        }
    }

    /** Returns the configured KV budget for {@code nodeId}, or {@code 0} when unset. */
    public long nodeBudget(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            throw new IllegalArgumentException("nodeId must not be null or blank");
        }
        lock.lock();
        try {
            return nodeBudgets.getOrDefault(nodeId, 0L);
        } finally {
            lock.unlock();
        }
    }

    /** Returns the current KV reservation held by {@code sessionId}, if any. */
    public Optional<SessionReservation> reservation(String sessionId) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new IllegalArgumentException("sessionId must not be null or blank");
        }
        lock.lock();
        try {
            return Optional.ofNullable(sessions.get(sessionId));
        } finally {
            lock.unlock();
        }
    }

    private void updateActiveState(String sessionId, boolean active, long nowEpochMs) {
        if (sessionId == null || sessionId.isBlank()) {
            throw new IllegalArgumentException("sessionId must not be null or blank");
        }
        lock.lock();
        try {
            SessionReservation current = sessions.get(sessionId);
            if (current != null) {
                sessions.put(sessionId, new SessionReservation(
                        current.sessionId(),
                        current.nodeId(),
                        current.reservedBytes(),
                        active,
                        nowEpochMs));
            }
        } finally {
            lock.unlock();
        }
    }

    private long reservedBytesLocked(String nodeId) {
        long sum = 0L;
        for (SessionReservation reservation : sessions.values()) {
            if (reservation.nodeId().equals(nodeId)) {
                sum += reservation.reservedBytes();
            }
        }
        return sum;
    }
}
