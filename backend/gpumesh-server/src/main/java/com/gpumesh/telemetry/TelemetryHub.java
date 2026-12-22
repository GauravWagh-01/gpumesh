package com.gpumesh.telemetry;

import com.gpumesh.model.DomainTypes.WorkerMetrics;
import com.gpumesh.model.DomainTypes.WorkerState;

import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;

/**
 * Thread-safe in-memory telemetry aggregator (ADR-006).
 *
 * <p>Retains the latest {@link WorkerMetrics} sample and a bounded ring buffer of
 * recent snapshots per worker without touching PostgreSQL. Subscribers receive
 * push callbacks suitable for future WebSocket / SSE fan-out.</p>
 */
public final class TelemetryHub {

    public static final int DEFAULT_MAX_SNAPSHOTS_PER_WORKER = 60;

    /** Cluster-wide aggregate snapshot computed from the latest per-worker metrics. */
    public record ClusterSummary(
            long totalVramBytes,
            long usedVramBytes,
            int activeWorkers,
            double totalThroughputTokensPerSec,
            int totalActiveSessions,
            Instant generatedAt
    ) {
    }

    /** Push listener hook invoked on each recorded telemetry update. */
    @FunctionalInterface
    public interface TelemetryListener {
        void onMetricsUpdate(WorkerMetrics metrics, ClusterSummary summary);
    }

    private final int maxSnapshotsPerWorker;
    private final ConcurrentHashMap<String, WorkerMetrics> latestByWorker = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, WorkerState> stateByWorker = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, RingBuffer<WorkerMetrics>> historyByWorker = new ConcurrentHashMap<>();
    private final CopyOnWriteArrayList<TelemetryListener> listeners = new CopyOnWriteArrayList<>();

    public TelemetryHub() {
        this(DEFAULT_MAX_SNAPSHOTS_PER_WORKER);
    }

    public TelemetryHub(int maxSnapshotsPerWorker) {
        if (maxSnapshotsPerWorker <= 0) {
            throw new IllegalArgumentException("maxSnapshotsPerWorker must be > 0");
        }
        this.maxSnapshotsPerWorker = maxSnapshotsPerWorker;
    }

    public int maxSnapshotsPerWorker() {
        return maxSnapshotsPerWorker;
    }

    /** Records a metrics sample, keeping the worker's existing state (or defaulting to AVAILABLE). */
    public ClusterSummary record(WorkerMetrics metrics) {
        Objects.requireNonNull(metrics, "metrics must not be null");
        String workerId = metrics.workerId();
        stateByWorker.putIfAbsent(workerId, WorkerState.AVAILABLE);
        return recordInternal(metrics);
    }

    /** Records a metrics sample together with the worker's current lifecycle state. */
    public ClusterSummary record(WorkerMetrics metrics, WorkerState state) {
        Objects.requireNonNull(metrics, "metrics must not be null");
        Objects.requireNonNull(state, "state must not be null");
        stateByWorker.put(metrics.workerId(), state);
        return recordInternal(metrics);
    }

    /** Updates a worker's lifecycle state without adding a new telemetry sample. */
    public void updateWorkerState(String workerId, WorkerState state) {
        requireWorkerId(workerId);
        Objects.requireNonNull(state, "state must not be null");
        stateByWorker.put(workerId, state);
    }

    /** Removes a worker's latest sample, state, and ring-buffer history. */
    public void removeWorker(String workerId) {
        requireWorkerId(workerId);
        latestByWorker.remove(workerId);
        stateByWorker.remove(workerId);
        historyByWorker.remove(workerId);
    }

    public Optional<WorkerMetrics> latest(String workerId) {
        requireWorkerId(workerId);
        return Optional.ofNullable(latestByWorker.get(workerId));
    }

    public Optional<WorkerState> workerState(String workerId) {
        requireWorkerId(workerId);
        return Optional.ofNullable(stateByWorker.get(workerId));
    }

    public Map<String, WorkerMetrics> allLatest() {
        return Map.copyOf(new LinkedHashMap<>(latestByWorker));
    }

    /** Returns recent snapshots for the given worker in chronological (oldest to newest) order. */
    public List<WorkerMetrics> history(String workerId) {
        requireWorkerId(workerId);
        RingBuffer<WorkerMetrics> buffer = historyByWorker.get(workerId);
        return buffer == null ? List.of() : buffer.snapshot();
    }

    /** Computes the aggregate cluster summary from current in-memory worker metrics. */
    public ClusterSummary clusterSummary() {
        long totalVram = 0L;
        long usedVram = 0L;
        int activeWorkers = 0;
        double totalThroughput = 0.0;
        int totalActiveSessions = 0;

        for (Map.Entry<String, WorkerMetrics> entry : latestByWorker.entrySet()) {
            WorkerMetrics m = entry.getValue();
            WorkerState state = stateByWorker.getOrDefault(entry.getKey(), WorkerState.AVAILABLE);
            if (!state.isActiveForTelemetry()) {
                continue;
            }
            activeWorkers++;
            totalVram = Math.addExact(totalVram, m.vramTotalBytes());
            usedVram = Math.addExact(usedVram, m.vramUsedBytes());
            totalThroughput += m.throughputTokensPerSec();
            totalActiveSessions += m.activeSessions();
        }
        return new ClusterSummary(
                totalVram,
                usedVram,
                activeWorkers,
                totalThroughput,
                totalActiveSessions,
                Instant.now());
    }

    /** Subscribes a listener and returns an {@link AutoCloseable} handle to unsubscribe. */
    public AutoCloseable subscribe(TelemetryListener listener) {
        Objects.requireNonNull(listener, "listener must not be null");
        listeners.add(listener);
        return () -> unsubscribe(listener);
    }

    public boolean unsubscribe(TelemetryListener listener) {
        if (listener == null) {
            return false;
        }
        return listeners.remove(listener);
    }

    private ClusterSummary recordInternal(WorkerMetrics metrics) {
        String workerId = metrics.workerId();
        latestByWorker.put(workerId, metrics);
        RingBuffer<WorkerMetrics> buffer = historyByWorker.computeIfAbsent(
                workerId, _ -> new RingBuffer<>(maxSnapshotsPerWorker));
        buffer.add(metrics);

        ClusterSummary summary = clusterSummary();
        for (TelemetryListener listener : listeners) {
            try {
                listener.onMetricsUpdate(metrics, summary);
            } catch (RuntimeException ignored) {
                // Best-effort fan-out: one faulty subscriber must not disrupt ingestion or peers.
            }
        }
        return summary;
    }

    private static void requireWorkerId(String workerId) {
        if (workerId == null || workerId.isBlank()) {
            throw new IllegalArgumentException("workerId must not be null or blank");
        }
    }

    /** Synchronized fixed-capacity circular buffer with O(1) append and oldest-entry eviction. */
    private static final class RingBuffer<T> {
        private final Object[] elements;
        private int head = 0;
        private int size = 0;

        RingBuffer(int capacity) {
            this.elements = new Object[capacity];
        }

        synchronized void add(T item) {
            if (size < elements.length) {
                elements[(head + size) % elements.length] = item;
                size++;
            } else {
                elements[head] = item;
                head = (head + 1) % elements.length;
            }
        }

        @SuppressWarnings("unchecked")
        synchronized List<T> snapshot() {
            if (size == 0) {
                return List.of();
            }
            List<T> out = new ArrayList<>(size);
            for (int i = 0; i < size; i++) {
                out.add((T) elements[(head + i) % elements.length]);
            }
            return List.copyOf(out);
        }
    }
}
