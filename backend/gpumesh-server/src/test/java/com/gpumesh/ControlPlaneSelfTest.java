package com.gpumesh;

import com.gpumesh.model.DomainTypes.ArtifactState;
import com.gpumesh.model.DomainTypes.ExecutionStatus;
import com.gpumesh.model.DomainTypes.ExecutionSummary;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerMetrics;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.scheduler.PipelineScheduler.InsufficientVramException;
import com.gpumesh.scheduler.PipelineScheduler.ModelRequirements;
import com.gpumesh.telemetry.TelemetryHub;
import com.gpumesh.telemetry.TelemetryHub.ClusterSummary;

import java.time.Instant;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Standalone Java 25 self-test for GPUmesh control-plane core modules.
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class ControlPlaneSelfTest {

    private static final long GIB = 1024L * 1024L * 1024L;
    private static final long MIB = 1024L * 1024L;

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=== GPUmesh Control Plane Self-Test (Java " + System.getProperty("java.version") + ") ===");

        run("DomainTypes: frozen enum counts", ControlPlaneSelfTest::testEnumCounts);
        run("DomainTypes: compact validation", ControlPlaneSelfTest::testDomainValidation);
        run("DomainTypes: PipelineAssignment invariants", ControlPlaneSelfTest::testPipelineAssignmentInvariants);

        run("PipelineScheduler: SINGLE worker fit", ControlPlaneSelfTest::testSingleFit);
        run("PipelineScheduler: 4-worker homogeneous split", ControlPlaneSelfTest::testFourWorkerHomogeneous);
        run("PipelineScheduler: 4-worker heterogeneous proportional split", ControlPlaneSelfTest::testFourWorkerHeterogeneous);
        run("PipelineScheduler: caps stages at totalLayers", ControlPlaneSelfTest::testStageCapAtTotalLayers);
        run("PipelineScheduler: excludes non-AVAILABLE workers", ControlPlaneSelfTest::testExcludesUnavailableWorkers);
        run("PipelineScheduler: rejects insufficient total VRAM", ControlPlaneSelfTest::testInsufficientVramRejected);

        run("TelemetryHub: updates and cluster summary", ControlPlaneSelfTest::testTelemetryUpdatesAndTotals);
        run("TelemetryHub: bounded ring eviction order", ControlPlaneSelfTest::testTelemetryRingEviction);
        run("TelemetryHub: subscriber fan-out and unsubscribe", ControlPlaneSelfTest::testTelemetrySubscribers);
        run("TelemetryHub: state filtering and removal", ControlPlaneSelfTest::testTelemetryStateAndRemoval);
        run("TelemetryHub: concurrent ingestion safety", ControlPlaneSelfTest::testTelemetryConcurrency);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testEnumCounts() {
        assertEquals(4, StageRole.values().length, "StageRole count");
        assertEquals(9, WorkerState.values().length, "WorkerState count");
        assertEquals(13, SessionState.values().length, "SessionState count");
        assertEquals(10, ArtifactState.values().length, "ArtifactState count");
        assertEquals(7, ExecutionStatus.values().length, "ExecutionStatus count");
    }

    private static void testDomainValidation() {
        Instant now = Instant.now();

        expectThrows(IllegalArgumentException.class,
                () -> new StopConfig(List.of(2), 0, List.of()), "maxTokens=0");
        expectThrows(IllegalArgumentException.class,
                () -> new StopConfig(List.of(-1), 64, List.of()), "negative EOS token");
        expectThrows(IllegalArgumentException.class,
                () -> new SamplingConfig(-0.1f, 0.9f, 40, 0.0f, 1.0f, 64, 1L, false), "negative temp");
        expectThrows(IllegalArgumentException.class,
                () -> new SamplingConfig(0.7f, 0.0f, 40, 0.0f, 1.0f, 64, 1L, false), "topP=0");
        expectThrows(IllegalArgumentException.class,
                () -> new ShardAssignment(0, "w1", "m1", "1.0", StageRole.FIRST, -1, 4, true, false, false, 10, 5),
                "negative startLayer");
        expectThrows(IllegalArgumentException.class,
                () -> new ShardAssignment(0, "w1", "m1", "1.0", StageRole.FIRST, 5, 4, true, false, false, 10, 5),
                "endLayer < startLayer");
        expectThrows(IllegalArgumentException.class,
                () -> new ShardAssignment(0, "   ", "m1", "1.0", StageRole.SINGLE, 0, 3, true, true, true, 10, 5),
                "blank workerId");
        expectThrows(IllegalArgumentException.class,
                () -> new TokenEvent(-5, 0, false, FinishReason.UNSPECIFIED, now), "negative tokenId");
        expectThrows(IllegalArgumentException.class,
                () -> new WorkerSnapshot("w1", WorkerState.AVAILABLE, 100, 101, 100, 50, 0, 1, "127.0.0.1", 5000, now),
                "vramUsed > vramTotal");
        expectThrows(IllegalArgumentException.class,
                () -> new WorkerSnapshot("w1", WorkerState.AVAILABLE, 100, 10, 100, 50, 0, 1, "127.0.0.1", 70000, now),
                "port out of range");
        expectThrows(IllegalArgumentException.class,
                () -> new WorkerMetrics("w1", 101.0, 10, 50.0, 100, 20, 0, 0, 12.0, 1, now),
                "cpuPct > 100");
        expectThrows(IllegalArgumentException.class,
                () -> new ExecutionSummary("s1", "j1", "mv1", ExecutionStatus.COMPLETED, FinishReason.EOS_TOKEN,
                        10, 20, 12.5, 45.0, 18.0, 0, now, now.minusSeconds(1)),
                "completedAt < startedAt");

        // Defensive copy check
        List<Integer> mutableEos = new ArrayList<>(List.of(2, 128009));
        StopConfig stop = new StopConfig(mutableEos, 128, List.of("</s>"));
        mutableEos.add(999);
        assertEquals(2, stop.eosTokenIds().size(), "StopConfig defensive copy");
    }

    private static void testPipelineAssignmentInvariants() {
        ShardAssignment first = new ShardAssignment(0, "w1", "llama3", "1.0", StageRole.FIRST, 0, 3, true, false, false, 100, 10);
        ShardAssignment gappedLast = new ShardAssignment(1, "w2", "llama3", "1.0", StageRole.LAST, 5, 7, false, true, true, 100, 10);
        expectThrows(IllegalArgumentException.class,
                () -> new PipelineAssignment("s1", 0, "llama3", "1.0", 8, List.of(first, gappedLast), 200),
                "layer gap rejected");

        ShardAssignment wrongRole = new ShardAssignment(1, "w2", "llama3", "1.0", StageRole.MIDDLE, 4, 7, false, true, true, 100, 10);
        expectThrows(IllegalArgumentException.class,
                () -> new PipelineAssignment("s1", 0, "llama3", "1.0", 8, List.of(first, wrongRole), 200),
                "missing LAST rejected");

        ShardAssignment validSingle = new ShardAssignment(0, "w1", "llama3", "1.0", StageRole.SINGLE, 0, 7, true, true, true, 100, 10);
        expectThrows(IllegalArgumentException.class,
                () -> new PipelineAssignment("s1", 0, "llama3", "1.0", 8, List.of(validSingle, gappedLast), 200),
                "SINGLE mixed with other stage rejected");
    }

    private static void testSingleFit() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements("llama3-8b", "1.0.0", 32, 4 * GIB, 512 * MIB, 1 * GIB, 256 * MIB);
        List<WorkerSnapshot> workers = List.of(
                worker("w-small", WorkerState.AVAILABLE, 4 * GIB, 0, 5001),
                worker("w-busy", WorkerState.BUSY, 24 * GIB, 0, 5002),
                worker("w-big", WorkerState.AVAILABLE, 12 * GIB, 1 * GIB, 5003)
        );

        PipelineAssignment plan = scheduler.plan("sess-single", 0, req, workers);
        assertTrue(plan.isSingleWorker(), "expected SINGLE placement");
        assertEquals("w-big", plan.stages().getFirst().workerId(), "expected w-big selected");
        assertEquals(0, plan.stages().getFirst().startLayer(), "startLayer");
        assertEquals(31, plan.stages().getFirst().endLayer(), "endLayer");
    }

    private static void testFourWorkerHomogeneous() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements("llama3-8b", "1.0.0", 32, 10 * GIB, 512 * MIB, 2 * GIB, 256 * MIB);
        List<WorkerSnapshot> workers = List.of(
                worker("w-4", WorkerState.AVAILABLE, 6 * GIB, 0, 5004),
                worker("w-2", WorkerState.AVAILABLE, 6 * GIB, 0, 5002),
                worker("w-1", WorkerState.AVAILABLE, 6 * GIB, 0, 5001),
                worker("w-3", WorkerState.AVAILABLE, 6 * GIB, 0, 5003)
        );

        PipelineAssignment plan = scheduler.plan("sess-homo", 0, req, workers);
        assertEquals(4, plan.stages().size(), "stage count");
        assertEquals(StageRole.FIRST, plan.stages().get(0).role(), "stage 0 role");
        assertEquals(StageRole.MIDDLE, plan.stages().get(1).role(), "stage 1 role");
        assertEquals(StageRole.MIDDLE, plan.stages().get(2).role(), "stage 2 role");
        assertEquals(StageRole.LAST, plan.stages().get(3).role(), "stage 3 role");
        assertEquals("w-1", plan.stages().get(0).workerId(), "deterministic workerId order");
        assertEquals("w-4", plan.stages().get(3).workerId(), "deterministic workerId order");

        assertContiguousCoverage(plan, 32);
        for (ShardAssignment stage : plan.stages()) {
            assertEquals(8, stage.layerCount(), "homogeneous 8 layers each for " + stage.workerId());
        }
    }

    private static void testFourWorkerHeterogeneous() {
        PipelineScheduler scheduler = new PipelineScheduler();
        // 32 layers across 4 workers with 4G, 8G, 12G, 4G VRAM (total 28G).
        ModelRequirements req = new ModelRequirements("llama3-70b-mock", "1.0.0", 32, 16 * GIB, 512 * MIB, 2 * GIB, 256 * MIB);
        List<WorkerSnapshot> workers = List.of(
                worker("w-4g-a", WorkerState.AVAILABLE, 4 * GIB, 0, 5001),
                worker("w-8g", WorkerState.AVAILABLE, 8 * GIB, 0, 5002),
                worker("w-12g", WorkerState.AVAILABLE, 12 * GIB, 0, 5003),
                worker("w-4g-b", WorkerState.AVAILABLE, 4 * GIB, 0, 5004)
        );

        PipelineAssignment plan = scheduler.plan("sess-hetero", 1, req, workers);
        assertEquals(4, plan.stages().size(), "expected all 4 workers utilized");
        assertContiguousCoverage(plan, 32);

        ShardAssignment largest = stageFor(plan, "w-12g");
        ShardAssignment medium = stageFor(plan, "w-8g");
        ShardAssignment smallA = stageFor(plan, "w-4g-a");
        ShardAssignment smallB = stageFor(plan, "w-4g-b");

        assertEquals(StageRole.FIRST, largest.role(), "12G worker assigned FIRST (embedding overhead)");
        assertEquals(StageRole.LAST, medium.role(), "8G worker assigned LAST (LM head overhead)");
        assertTrue(largest.layerCount() > medium.layerCount(),
                "12G worker (" + largest.layerCount() + ") should hold more layers than 8G (" + medium.layerCount() + ")");
        assertTrue(medium.layerCount() > smallA.layerCount(),
                "8G worker (" + medium.layerCount() + ") should hold more layers than 4G (" + smallA.layerCount() + ")");
        assertTrue(Math.abs(smallA.layerCount() - smallB.layerCount()) <= 1,
                "identical 4G workers should differ by at most 1 layer (Hamilton rounding): "
                        + smallA.layerCount() + " vs " + smallB.layerCount());
    }

    private static void testStageCapAtTotalLayers() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements("tiny-4l", "1.0.0", 4, 8 * GIB, 256 * MIB, 1 * GIB, 256 * MIB);
        List<WorkerSnapshot> workers = List.of(
                worker("w1", WorkerState.AVAILABLE, 4 * GIB, 0, 5001),
                worker("w2", WorkerState.AVAILABLE, 4 * GIB, 0, 5002),
                worker("w3", WorkerState.AVAILABLE, 4 * GIB, 0, 5003),
                worker("w4", WorkerState.AVAILABLE, 4 * GIB, 0, 5004),
                worker("w5", WorkerState.AVAILABLE, 4 * GIB, 0, 5005),
                worker("w6", WorkerState.AVAILABLE, 4 * GIB, 0, 5006)
        );
        PipelineAssignment plan = scheduler.plan("sess-cap", 0, req, workers);
        assertEquals(4, plan.stages().size(), "stages capped at totalLayers=4");
        assertContiguousCoverage(plan, 4);
    }

    private static void testExcludesUnavailableWorkers() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements("llama3-8b", "1.0.0", 8, 8 * GIB, 256 * MIB, 1 * GIB, 256 * MIB);
        Instant now = Instant.now();
        List<WorkerSnapshot> workers = List.of(
                new WorkerSnapshot("w-disc", WorkerState.DISCONNECTED, 64 * GIB, 0, 64 * GIB, 64 * GIB, 0, 2, "127.0.0.1", 5001, now),
                new WorkerSnapshot("w-full", WorkerState.AVAILABLE, 64 * GIB, 0, 64 * GIB, 64 * GIB, 2, 2, "127.0.0.1", 5002, now),
                new WorkerSnapshot("w-maint", WorkerState.MAINTENANCE, 64 * GIB, 0, 64 * GIB, 64 * GIB, 0, 2, "127.0.0.1", 5003, now),
                worker("w-ok", WorkerState.AVAILABLE, 12 * GIB, 0, 5004)
        );
        PipelineAssignment plan = scheduler.plan("sess-filter", 0, req, workers);
        assertTrue(plan.isSingleWorker(), "only w-ok eligible");
        assertEquals("w-ok", plan.stages().getFirst().workerId(), "expected w-ok");
    }

    private static void testInsufficientVramRejected() {
        PipelineScheduler scheduler = new PipelineScheduler();
        ModelRequirements req = new ModelRequirements("llama3-70b", "1.0.0", 80, 40 * GIB, 1 * GIB, 4 * GIB, 512 * MIB);
        List<WorkerSnapshot> workers = List.of(
                worker("w1", WorkerState.AVAILABLE, 8 * GIB, 2 * GIB, 5001),
                worker("w2", WorkerState.AVAILABLE, 8 * GIB, 2 * GIB, 5002)
        );

        try {
            scheduler.plan("sess-oom", 0, req, workers);
            throw new AssertionError("expected InsufficientVramException");
        } catch (InsufficientVramException ex) {
            assertTrue(ex.requiredBytes() > ex.availableBytes(), "required > available");
            assertEquals(12 * GIB, ex.availableBytes(), "reported available VRAM");
        }
    }

    private static void testTelemetryUpdatesAndTotals() {
        TelemetryHub hub = new TelemetryHub(10);
        Instant t0 = Instant.now();
        hub.record(metrics("w1", 8 * GIB, 3 * GIB, 15.5, 1, t0));
        ClusterSummary summary = hub.record(metrics("w2", 12 * GIB, 5 * GIB, 24.5, 2, t0));

        assertEquals(20 * GIB, summary.totalVramBytes(), "totalVramBytes");
        assertEquals(8 * GIB, summary.usedVramBytes(), "usedVramBytes");
        assertEquals(2, summary.activeWorkers(), "activeWorkers");
        assertClose(40.0, summary.totalThroughputTokensPerSec(), 1e-6, "totalThroughput");
        assertEquals(3, summary.totalActiveSessions(), "totalActiveSessions");
        assertEquals(5 * GIB, hub.latest("w2").orElseThrow().vramUsedBytes(), "latest w2");
    }

    private static void testTelemetryRingEviction() {
        TelemetryHub hub = new TelemetryHub(3);
        Instant base = Instant.now();
        for (int i = 1; i <= 5; i++) {
            hub.record(metrics("w1", 8 * GIB, i * GIB, i * 10.0, 1, base.plusSeconds(i)));
        }
        List<WorkerMetrics> hist = hub.history("w1");
        assertEquals(3, hist.size(), "bounded ring size");
        assertEquals(3 * GIB, hist.get(0).vramUsedBytes(), "oldest retained sample");
        assertEquals(4 * GIB, hist.get(1).vramUsedBytes(), "middle retained sample");
        assertEquals(5 * GIB, hist.get(2).vramUsedBytes(), "newest retained sample");
    }

    private static void testTelemetrySubscribers() throws Exception {
        TelemetryHub hub = new TelemetryHub(5);
        AtomicInteger goodCalls = new AtomicInteger();
        AutoCloseable goodSub = hub.subscribe((_, _) -> goodCalls.incrementAndGet());
        hub.subscribe((_, _) -> {
            throw new IllegalStateException("simulated faulty subscriber");
        });

        hub.record(metrics("w1", 8 * GIB, 2 * GIB, 12.0, 1, Instant.now()));
        assertEquals(1, goodCalls.get(), "healthy subscriber notified despite throwing sibling");

        goodSub.close();
        hub.record(metrics("w1", 8 * GIB, 3 * GIB, 14.0, 1, Instant.now()));
        assertEquals(1, goodCalls.get(), "unsubscribed listener no longer notified");
    }

    private static void testTelemetryStateAndRemoval() {
        TelemetryHub hub = new TelemetryHub(5);
        Instant now = Instant.now();
        hub.record(metrics("w1", 8 * GIB, 2 * GIB, 10.0, 1, now), WorkerState.AVAILABLE);
        hub.record(metrics("w2", 16 * GIB, 4 * GIB, 20.0, 1, now), WorkerState.DISCONNECTED);
        hub.record(metrics("w3", 8 * GIB, 1 * GIB, 5.0, 0, now), WorkerState.ERROR);

        ClusterSummary s1 = hub.clusterSummary();
        assertEquals(1, s1.activeWorkers(), "only AVAILABLE worker counted");
        assertEquals(8 * GIB, s1.totalVramBytes(), "only active VRAM summed");

        hub.removeWorker("w1");
        assertTrue(hub.latest("w1").isEmpty(), "removed worker latest cleared");
        assertTrue(hub.history("w1").isEmpty(), "removed worker history cleared");
        assertEquals(0, hub.clusterSummary().activeWorkers(), "zero active workers after removal");
    }

    private static void testTelemetryConcurrency() throws Exception {
        TelemetryHub hub = new TelemetryHub(16);
        int threads = 8;
        int samplesPerThread = 200;
        CountDownLatch start = new CountDownLatch(1);
        List<Thread> workers = new ArrayList<>();
        List<Throwable> errors = java.util.Collections.synchronizedList(new ArrayList<>());

        for (int t = 0; t < threads; t++) {
            final int id = t;
            Thread thread = Thread.ofVirtual().unstarted(() -> {
                try {
                    start.await();
                    for (int i = 0; i < samplesPerThread; i++) {
                        hub.record(metrics("w-" + id, 8 * GIB, (i % 8) * GIB, 10.0, 1, Instant.now()));
                    }
                } catch (Throwable ex) {
                    errors.add(ex);
                }
            });
            workers.add(thread);
            thread.start();
        }
        start.countDown();
        for (Thread thread : workers) {
            thread.join();
        }

        assertTrue(errors.isEmpty(), "no concurrent errors: " + errors);
        ClusterSummary summary = hub.clusterSummary();
        assertEquals(threads, summary.activeWorkers(), "all concurrent workers registered");
        assertEquals(threads * 8 * GIB, summary.totalVramBytes(), "consistent VRAM total");
        assertEquals(16, hub.history("w-0").size(), "ring buffer bounded under concurrency");
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static WorkerSnapshot worker(String id, WorkerState state, long total, long used, int port) {
        return new WorkerSnapshot(id, state, total, used, 64 * GIB, 48 * GIB, 0, 2, "127.0.0.1", port, Instant.now());
    }

    private static WorkerMetrics metrics(String id, long totalVram, long usedVram, double tokPerSec, int sessions, Instant ts) {
        return new WorkerMetrics(id, 42.0, 8 * GIB, 75.0, totalVram, usedVram, 1_000_000L, 2_000_000L, tokPerSec, sessions, ts);
    }

    private static ShardAssignment stageFor(PipelineAssignment plan, String workerId) {
        return plan.stages().stream()
                .filter(s -> s.workerId().equals(workerId))
                .findFirst()
                .orElseThrow(() -> new AssertionError("missing stage for worker " + workerId));
    }

    private static void assertContiguousCoverage(PipelineAssignment plan, int totalLayers) {
        int expected = 0;
        for (ShardAssignment stage : plan.stages()) {
            assertEquals(expected, stage.startLayer(), "contiguous startLayer on " + stage.workerId());
            assertTrue(stage.endLayer() >= stage.startLayer(), "valid layer span");
            expected = stage.endLayer() + 1;
        }
        assertEquals(totalLayers, expected, "total covered layers");
    }

    @FunctionalInterface
    private interface ThrowingRunnable {
        void run() throws Exception;
    }

    private static void run(String name, ThrowingRunnable test) {
        try {
            test.run();
            passed++;
            System.out.println("  [PASS] " + name);
        } catch (Throwable ex) {
            failed++;
            System.out.println("  [FAIL] " + name + " -> " + ex.getClass().getSimpleName() + ": " + ex.getMessage());
        }
    }

    private static void assertTrue(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }

    private static void assertEquals(Object expected, Object actual, String label) {
        if (!java.util.Objects.equals(expected, actual)) {
            throw new AssertionError(label + ": expected <" + expected + "> but got <" + actual + ">");
        }
    }

    private static void assertClose(double expected, double actual, double epsilon, String label) {
        if (Math.abs(expected - actual) > epsilon) {
            throw new AssertionError(label + ": expected <" + expected + "> (+/-" + epsilon + ") but got <" + actual + ">");
        }
    }

    private static void expectThrows(Class<? extends Throwable> type, Runnable action, String label) {
        try {
            action.run();
        } catch (Throwable ex) {
            if (type.isInstance(ex)) {
                return;
            }
            throw new AssertionError(label + ": expected " + type.getSimpleName() + " but got " + ex.getClass().getSimpleName());
        }
        throw new AssertionError(label + ": expected " + type.getSimpleName() + " but nothing was thrown");
    }
}
