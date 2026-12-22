package com.gpumesh;

import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.WorkerMetrics;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.scheduler.PipelineScheduler.InsufficientVramException;
import com.gpumesh.scheduler.PipelineScheduler.ModelRequirements;
import com.gpumesh.scheduler.PipelineScheduler.SchedulingWeights;
import com.gpumesh.scheduler.PipelineScheduler.WorkerScore;

import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Standalone Java 25 self-test for resource-aware & load-balanced scheduling in
 * {@link PipelineScheduler}.
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class SchedulerOptimizationTest {

    private static final long GIB = 1024L * 1024L * 1024L;
    private static final long MIB = 1024L * 1024L;
    private static final Instant NOW = Instant.parse("2026-12-22T19:00:00Z");

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=== GPUmesh Scheduler Optimization Test (Java " + System.getProperty("java.version") + ") ===");

        run("SchedulingWeights: defaults and validation", SchedulerOptimizationTest::testWeightsValidationAndDefaults);
        run("rankWorkers: deterministic ordering, tie-break, and filtering", SchedulerOptimizationTest::testRankWorkersOrderingAndFiltering);
        run("planWithMetrics: SINGLE prefers cooler/lower-load worker", SchedulerOptimizationTest::testSinglePrefersCoolerWorker);
        run("planWithMetrics: handles missing metrics and latencies gracefully", SchedulerOptimizationTest::testMissingMetricsAndLatencies);
        run("planWithMetrics: multi-stage proportional split with latency ordering", SchedulerOptimizationTest::testMultiStageLatencyOrdering);
        run("planWithMetrics: rejects when no schedulable worker exists", SchedulerOptimizationTest::testRejectsNoSchedulableWorkers);
        run("planWithMetrics: micro-benchmark (5,000 plans x 8 workers)", SchedulerOptimizationTest::testThroughputBenchmark);

        System.out.printf(Locale.ROOT, "=== Summary: %d passed, %d failed ===%n", passed, failed);
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testWeightsValidationAndDefaults() {
        SchedulingWeights defaults = SchedulingWeights.defaults();
        assertTrue(defaults.totalWeight() > 0.0, "default weights sum must be > 0");
        assertTrue(defaults.vramHeadroomWeight() > 0.0, "vramHeadroomWeight > 0");
        assertTrue(defaults.gpuIdleWeight() > 0.0, "gpuIdleWeight > 0");
        assertTrue(defaults.cpuIdleWeight() > 0.0, "cpuIdleWeight > 0");
        assertTrue(defaults.sessionLoadWeight() > 0.0, "sessionLoadWeight > 0");
        assertTrue(defaults.latencyPenaltyWeight() > 0.0, "latencyPenaltyWeight > 0");

        assertThrowsIllegalArgument(() -> new SchedulingWeights(0, 0, 0, 0, 0), "all zero weights");
        assertThrowsIllegalArgument(() -> new SchedulingWeights(-0.1, 1, 0, 0, 0), "negative vram weight");
        assertThrowsIllegalArgument(() -> new SchedulingWeights(1, Double.NaN, 0, 0, 0), "NaN weight");
        assertThrowsIllegalArgument(() -> new SchedulingWeights(1, 0, Double.POSITIVE_INFINITY, 0, 0), "Infinite weight");
        assertThrowsIllegalArgument(() -> new SchedulingWeights(0, 0, 0, -1, 1), "negative session weight");
        assertThrowsIllegalArgument(() -> new SchedulingWeights(0, 0, 0, 0, -0.01), "negative latency weight");

        SchedulingWeights singleFactor = new SchedulingWeights(0, 0, 0, 0, 1.0);
        assertEquals(1.0, singleFactor.totalWeight(), "single non-zero weight should be accepted");
    }

    private static void testRankWorkersOrderingAndFiltering() {
        PipelineScheduler scheduler = new PipelineScheduler();
        SchedulingWeights weights = SchedulingWeights.defaults();

        WorkerSnapshot alpha = worker("worker-a", WorkerState.AVAILABLE, 16 * GIB, 4 * GIB, 1, 4);
        WorkerSnapshot beta = worker("worker-b", WorkerState.AVAILABLE, 16 * GIB, 4 * GIB, 1, 4);
        WorkerSnapshot busy = worker("worker-busy", WorkerState.BUSY, 24 * GIB, 0, 0, 4);
        WorkerSnapshot full = worker("worker-full", WorkerState.AVAILABLE, 24 * GIB, 0, 4, 4);
        WorkerSnapshot offline = worker("worker-off", WorkerState.DISCONNECTED, 24 * GIB, 0, 0, 4);

        Map<String, WorkerMetrics> metrics = Map.of(
                "worker-a", metrics("worker-a", 30.0, 20.0, 16 * GIB, 4 * GIB, 1),
                "worker-b", metrics("worker-b", 30.0, 20.0, 16 * GIB, 4 * GIB, 1)
        );
        Map<String, Double> latencies = Map.of(
                "worker-a", 15.0,
                "worker-b", 15.0
        );

        List<WorkerSnapshot> candidates = Arrays.asList(beta, busy, null, full, alpha, offline);
        List<WorkerScore> ranked = scheduler.rankWorkers(candidates, metrics, latencies, weights);

        assertEquals(2, ranked.size(), "only AVAILABLE workers with spare capacity should be ranked");
        assertEquals("worker-a", ranked.get(0).workerId(), "identical scores must tie-break by workerId asc");
        assertEquals("worker-b", ranked.get(1).workerId(), "second worker after tie-break");
        assertEquals(ranked.get(0).score(), ranked.get(1).score(), "identical inputs must produce identical scores");
        assertTrue(ranked.get(0).score() > 0.0 && ranked.get(0).score() <= 1.0, "score must be in (0, 1]");
    }

    private static void testSinglePrefersCoolerWorker() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements(
                "llama-test", "v1", 16, 4 * GIB, 512 * MIB, 1 * GIB, 512 * MIB);

        // hotWorker has slightly more VRAM available, but is saturated on GPU/CPU/sessions/latency.
        WorkerSnapshot hotWorker = worker("worker-hot", WorkerState.AVAILABLE, 24 * GIB, 8 * GIB, 3, 4);
        // coolWorker also fits SINGLE cleanly, and is cool, idle, low session load, low latency.
        WorkerSnapshot coolWorker = worker("worker-cool", WorkerState.AVAILABLE, 16 * GIB, 4 * GIB, 0, 4);

        Map<String, WorkerMetrics> metrics = Map.of(
                "worker-hot", metrics("worker-hot", 95.0, 96.0, 24 * GIB, 8 * GIB, 3),
                "worker-cool", metrics("worker-cool", 10.0, 8.0, 16 * GIB, 4 * GIB, 0)
        );
        Map<String, Double> latencies = Map.of(
                "worker-hot", 180.0,
                "worker-cool", 4.0
        );

        // Existing plan() picks highest VRAM worker (backward compatible).
        PipelineAssignment legacy = scheduler.plan("sess-legacy", 0, req, List.of(hotWorker, coolWorker));
        assertTrue(legacy.isSingleWorker(), "legacy plan should be SINGLE");
        assertEquals("worker-hot", legacy.stages().getFirst().workerId(), "legacy plan preserves VRAM-first selection");

        // planWithMetrics() picks the cooler / lower-utilization / lower-session-load worker.
        PipelineAssignment optimized = scheduler.planWithMetrics(
                "sess-opt", 1, req, List.of(hotWorker, coolWorker),
                metrics, latencies, SchedulingWeights.defaults());
        assertTrue(optimized.isSingleWorker(), "optimized plan should be SINGLE");
        assertEquals("worker-cool", optimized.stages().getFirst().workerId(),
                "planWithMetrics must prefer cooler/lower-load worker when both fit SINGLE");
    }

    private static void testMissingMetricsAndLatencies() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements(
                "small-model", "v1", 8, 2 * GIB, 256 * MIB, 512 * MIB, 256 * MIB);

        WorkerSnapshot w1 = worker("worker-1", WorkerState.AVAILABLE, 16 * GIB, 2 * GIB, 0, 4);
        WorkerSnapshot w2 = worker("worker-2", WorkerState.AVAILABLE, 16 * GIB, 8 * GIB, 0, 4);

        // Completely null maps.
        PipelineAssignment withNulls = scheduler.planWithMetrics(
                "sess-null", 0, req, List.of(w2, w1), null, null, SchedulingWeights.defaults());
        assertTrue(withNulls.isSingleWorker(), "planWithMetrics should handle null maps");
        assertEquals("worker-1", withNulls.stages().getFirst().workerId(),
                "with neutral metrics, higher VRAM headroom worker wins");

        // Invalid latency values fall back to neutral default without throwing.
        WorkerScore nanScore = scheduler.scoreWorker(w1, null, Double.NaN, SchedulingWeights.defaults());
        WorkerScore negScore = scheduler.scoreWorker(w1, null, -25.0, SchedulingWeights.defaults());
        assertEquals(nanScore.score(), negScore.score(), "NaN and negative latencies should share neutral fallback");
        assertEquals(50.0, nanScore.gpuUtilizationPct(), "null metrics uses neutral 50% GPU util");
        assertEquals(50.0, nanScore.cpuUtilizationPct(), "null metrics uses neutral 50% CPU util");
        assertEquals(50.0, nanScore.networkLatencyMs(), "invalid latency uses neutral 50 ms");
    }

    private static void testMultiStageLatencyOrdering() {
        PipelineScheduler scheduler = new PipelineScheduler();
        // Force multi-stage: total 24 GiB weights + 1 GiB global + 3 GiB KV + 1 GiB safety.
        ModelRequirements req = new ModelRequirements(
                "big-model", "v1", 32, 24 * GIB, 1 * GIB, 3 * GIB, 1 * GIB);

        // Three 16 GiB workers with 12 GiB free each (none fits SINGLE alone, 3 fit comfortably).
        WorkerSnapshot slow = worker("worker-slow", WorkerState.AVAILABLE, 16 * GIB, 4 * GIB, 0, 4);
        WorkerSnapshot mid = worker("worker-mid", WorkerState.AVAILABLE, 16 * GIB, 4 * GIB, 0, 4);
        WorkerSnapshot fast = worker("worker-fast", WorkerState.AVAILABLE, 16 * GIB, 4 * GIB, 0, 4);

        Map<String, WorkerMetrics> metrics = Map.of(
                "worker-slow", metrics("worker-slow", 20.0, 20.0, 16 * GIB, 4 * GIB, 0),
                "worker-mid", metrics("worker-mid", 20.0, 20.0, 16 * GIB, 4 * GIB, 0),
                "worker-fast", metrics("worker-fast", 20.0, 20.0, 16 * GIB, 4 * GIB, 0)
        );
        Map<String, Double> latencies = Map.of(
                "worker-slow", 250.0,
                "worker-mid", 40.0,
                "worker-fast", 2.0
        );

        SchedulingWeights latencyFocused = new SchedulingWeights(0.1, 0.1, 0.0, 0.0, 0.8);
        PipelineAssignment plan = scheduler.planWithMetrics(
                "sess-multi", 2, req, List.of(slow, mid, fast),
                metrics, latencies, latencyFocused);

        assertEquals(3, plan.stages().size(), "should construct 3-stage pipeline");
        List<ShardAssignment> stages = plan.stages();
        assertEquals(StageRole.FIRST, stages.get(0).role(), "stage 0 must be FIRST");
        assertEquals(StageRole.MIDDLE, stages.get(1).role(), "stage 1 must be MIDDLE");
        assertEquals(StageRole.LAST, stages.get(2).role(), "stage 2 must be LAST");

        assertEquals("worker-fast", stages.get(0).workerId(), "lowest-latency worker placed FIRST");
        assertEquals("worker-mid", stages.get(1).workerId(), "middle-latency worker placed MIDDLE");
        assertEquals("worker-slow", stages.get(2).workerId(), "highest-latency worker placed LAST");

        // Verify contiguous non-overlapping coverage 0..31.
        int cursor = 0;
        for (ShardAssignment stage : stages) {
            assertEquals(cursor, stage.startLayer(), "stage startLayer must be contiguous");
            assertTrue(stage.endLayer() >= stage.startLayer(), "stage must own at least 1 layer");
            cursor = stage.endLayer() + 1;
        }
        assertEquals(req.totalLayers(), cursor, "pipeline must cover all 32 layers");
    }

    private static void testRejectsNoSchedulableWorkers() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements(
                "any", "v1", 8, 2 * GIB, 0, 0, 0);
        WorkerSnapshot busy = worker("worker-busy", WorkerState.BUSY, 16 * GIB, 0, 0, 4);

        boolean threw = false;
        try {
            scheduler.planWithMetrics("sess-empty", 0, req, List.of(busy), null, null, SchedulingWeights.defaults());
        } catch (InsufficientVramException expected) {
            threw = true;
            assertEquals(0L, expected.availableBytes(), "available bytes should be 0 when none are schedulable");
        }
        assertTrue(threw, "expected InsufficientVramException when no schedulable worker exists");
    }

    private static void testThroughputBenchmark() {
        PipelineScheduler scheduler = new PipelineScheduler();
        SchedulingWeights weights = SchedulingWeights.defaults();
        ModelRequirements req = new ModelRequirements(
                "bench-model", "v1", 32, 24 * GIB, 1 * GIB, 3 * GIB, 1 * GIB);

        List<WorkerSnapshot> workers = new ArrayList<>(8);
        Map<String, WorkerMetrics> metrics = new HashMap<>(16);
        Map<String, Double> latencies = new HashMap<>(16);
        for (int i = 0; i < 8; i++) {
            String id = "bench-w" + i;
            long used = (2L + i) * GIB;
            int sessions = i % 3;
            workers.add(worker(id, WorkerState.AVAILABLE, 16 * GIB, used, sessions, 4));
            metrics.put(id, metrics(id, 10.0 + i * 8.0, 15.0 + i * 7.0, 16 * GIB, used, sessions));
            latencies.put(id, 2.0 + i * 6.5);
        }

        // Warmup.
        for (int i = 0; i < 500; i++) {
            scheduler.planWithMetrics("warm-" + i, 0, req, workers, metrics, latencies, weights);
        }

        int iterations = 5_000;
        long startNs = System.nanoTime();
        int checksum = 0;
        for (int i = 0; i < iterations; i++) {
            PipelineAssignment assignment = scheduler.planWithMetrics(
                    "bench-" + i, i, req, workers, metrics, latencies, weights);
            checksum += assignment.stages().size();
        }
        long elapsedNs = System.nanoTime() - startNs;
        double elapsedSec = elapsedNs / 1_000_000_000.0;
        double plansPerSec = iterations / elapsedSec;

        assertTrue(checksum > 0, "benchmark checksum must be positive");
        System.out.printf(Locale.ROOT,
                "       benchmark: %d plans across 8 workers in %.2f ms (%.0f plans/sec)%n",
                iterations, elapsedNs / 1_000_000.0, plansPerSec);
    }

    private static WorkerSnapshot worker(
            String id,
            WorkerState state,
            long vramTotal,
            long vramUsed,
            int activeSessions,
            int maxSessions
    ) {
        return new WorkerSnapshot(
                id, state, vramTotal, vramUsed, 64 * GIB, 48 * GIB,
                activeSessions, maxSessions, "127.0.0.1", 50051, NOW);
    }

    private static WorkerMetrics metrics(
            String id,
            double cpuPct,
            double gpuPct,
            long vramTotal,
            long vramUsed,
            int activeSessions
    ) {
        return new WorkerMetrics(
                id, cpuPct, 8 * GIB, gpuPct, vramTotal, vramUsed,
                1000L, 1000L, 42.0, activeSessions, NOW);
    }

    private static void run(String name, Runnable test) {
        try {
            test.run();
            passed++;
            System.out.println("[PASS] " + name);
        } catch (Throwable t) {
            failed++;
            System.out.println("[FAIL] " + name + " -> " + t.getMessage());
            t.printStackTrace(System.out);
        }
    }

    private static void assertTrue(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }

    private static void assertEquals(Object expected, Object actual, String message) {
        if (!java.util.Objects.equals(expected, actual)) {
            throw new AssertionError(message + " (expected=" + expected + ", actual=" + actual + ")");
        }
    }

    private static void assertThrowsIllegalArgument(Runnable action, String label) {
        try {
            action.run();
        } catch (IllegalArgumentException expected) {
            return;
        }
        throw new AssertionError("Expected IllegalArgumentException for: " + label);
    }
}
