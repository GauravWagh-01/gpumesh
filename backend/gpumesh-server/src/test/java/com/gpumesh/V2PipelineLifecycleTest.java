package com.gpumesh;

import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.PipelineLifecycleManager.AllocatePhase;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.PipelineState;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;
import com.gpumesh.model.DomainTypes.StageRole;

import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Standalone Java 25 self-test for {@link PipelineLifecycleManager}
 * (GPUmesh v2.1 §6.1, §6.3, §7.3, §9.2).
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class V2PipelineLifecycleTest {

    private static int passed = 0;
    private static int failed = 0;

    private static final class MutableClock extends Clock {
        private final AtomicReference<Instant> current;

        MutableClock(Instant initial) {
            this.current = new AtomicReference<>(initial);
        }

        void advance(Duration delta) {
            current.updateAndGet(t -> t.plus(delta));
        }

        @Override
        public ZoneId getZone() {
            return ZoneOffset.UTC;
        }

        @Override
        public Clock withZone(ZoneId zone) {
            return this;
        }

        @Override
        public Instant instant() {
            return current.get();
        }
    }

    public static void main(String[] args) {
        System.out.println("=== GPUmesh v2 Pipeline Lifecycle Self-Test (Java " + System.getProperty("java.version") + ") ===");

        run("Lifecycle PLANNING -> LOADING -> ACTIVE -> FAILED -> (gen+1) LOADING -> ACTIVE -> DRAINING -> RELEASED",
                V2PipelineLifecycleTest::testFullLifecycleAndRebuild);
        run("beginLoading commandId idempotency",
                V2PipelineLifecycleTest::testBeginLoadingCommandIdIdempotency);
        run("Exact-match generation fencing and staleGenerationDrops counter",
                V2PipelineLifecycleTest::testExactMatchGenerationFencing);
        run("Two-phase atomic PREPARE -> COMMIT / ABORT and 30s deadline expiry",
                V2PipelineLifecycleTest::testAtomicAllocateSessionBarrier);
        run("Turn vs session tombstones and sequenceId commit clearing",
                V2PipelineLifecycleTest::testTurnAndSessionTombstones);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static List<StageSpec> twoStages(String nodeA, String nodeB) {
        return List.of(
                new StageSpec(nodeA, "worker-0", StageRole.FIRST, 0, 0, 15, "cuda", 16),
                new StageSpec(nodeB, "worker-1", StageRole.LAST, 1, 16, 31, "cuda", 16)
        );
    }

    private static void testFullLifecycleAndRebuild() {
        MutableClock clock = new MutableClock(Instant.parse("2026-01-01T00:00:00Z"));
        PipelineLifecycleManager mgr = new PipelineLifecycleManager(clock);

        PipelineRecord created = mgr.createPipeline(
                "pipe-1", "llama-3-8b", "1.0.0", twoStages("node-a", "node-b"));
        assertEquals(PipelineState.PLANNING, created.state(), "initial state PLANNING");
        assertEquals(1L, created.generation(), "initial generation = 1");

        PipelineRecord loading = mgr.beginLoading("pipe-1", "cmd-load-1");
        assertEquals(PipelineState.LOADING, loading.state(), "PLANNING -> LOADING");
        assertEquals(1L, loading.generation(), "generation remains 1");

        PipelineRecord partial = mgr.markStageActivated("pipe-1", 0, 1L);
        assertEquals(PipelineState.LOADING, partial.state(), "remains LOADING until all stages ack");

        PipelineRecord active = mgr.markStageActivated("pipe-1", 1, 1L);
        assertEquals(PipelineState.ACTIVE, active.state(), "LOADING -> ACTIVE after all stages ack");

        PipelineRecord failedRec = mgr.failPipeline("pipe-1", "worker-1 OOM");
        assertEquals(PipelineState.FAILED, failedRec.state(), "ACTIVE -> FAILED");
        assertEquals(1L, failedRec.generation(), "generation unchanged on FAILED");

        List<StageSpec> rebuiltStages = twoStages("node-a", "node-c");
        PipelineRecord rebuilt = mgr.failAndRebuild("pipe-1", "reassign stage 1", rebuiltStages);
        assertEquals(PipelineState.LOADING, rebuilt.state(), "FAILED -> (gen+1) LOADING");
        assertEquals(2L, rebuilt.generation(), "generation incremented monotonically to 2");
        assertEquals("node-c", rebuilt.stages().get(1).nodeId(), "new stage assignment applied");

        mgr.markStageActivated("pipe-1", 0, 2L);
        PipelineRecord active2 = mgr.markStageActivated("pipe-1", 1, 2L);
        assertEquals(PipelineState.ACTIVE, active2.state(), "gen 2 LOADING -> ACTIVE");

        // Also verify direct ACTIVE -> failAndRebuild -> (gen+1) LOADING
        PipelineRecord rebuilt3 = mgr.failAndRebuild("pipe-1", "link flap", twoStages("node-d", "node-e"));
        assertEquals(PipelineState.LOADING, rebuilt3.state(), "ACTIVE -> FAILED -> LOADING");
        assertEquals(3L, rebuilt3.generation(), "generation incremented monotonically to 3");
        mgr.markStageActivated("pipe-1", 0, 3L);
        mgr.markStageActivated("pipe-1", 1, 3L);

        PipelineRecord draining = mgr.drainPipeline("pipe-1");
        assertEquals(PipelineState.DRAINING, draining.state(), "ACTIVE -> DRAINING");

        PipelineRecord released = mgr.releasePipeline("pipe-1");
        assertEquals(PipelineState.RELEASED, released.state(), "DRAINING -> RELEASED");

        // Verify FAILED -> RELEASED path as well
        mgr.createPipeline("pipe-2", "llama-3-8b", "1.0.0", twoStages("node-a", "node-b"));
        mgr.beginLoading("pipe-2", "cmd-load-2");
        mgr.failPipeline("pipe-2", "load error");
        PipelineRecord releasedFromFailed = mgr.releasePipeline("pipe-2");
        assertEquals(PipelineState.RELEASED, releasedFromFailed.state(), "FAILED -> RELEASED");
    }

    private static void testBeginLoadingCommandIdIdempotency() {
        PipelineLifecycleManager mgr = new PipelineLifecycleManager();
        mgr.createPipeline("pipe-idem", "llama-3-8b", "1.0.0", twoStages("node-a", "node-b"));

        PipelineRecord first = mgr.beginLoading("pipe-idem", "cmd-unique-1");
        assertEquals(PipelineState.LOADING, first.state(), "first beginLoading enters LOADING");

        PipelineRecord replay = mgr.beginLoading("pipe-idem", "cmd-unique-1");
        assertEquals(PipelineState.LOADING, replay.state(), "duplicate commandId is idempotent");
        assertEquals(first.generation(), replay.generation(), "generation unchanged on replay");

        boolean differentCmdRejected = false;
        try {
            mgr.beginLoading("pipe-idem", "cmd-different-2");
        } catch (IllegalStateException expected) {
            differentCmdRejected = true;
        }
        assertTrue(differentCmdRejected, "different commandId rejected when already LOADING");
    }

    private static void testExactMatchGenerationFencing() {
        PipelineLifecycleManager mgr = new PipelineLifecycleManager();
        mgr.createPipeline("pipe-fence", "llama-3-8b", "1.0.0", twoStages("node-a", "node-b"));
        mgr.beginLoading("pipe-fence", "cmd-1");
        mgr.markStageActivated("pipe-fence", 0, 1L);
        mgr.markStageActivated("pipe-fence", 1, 1L);
        mgr.failAndRebuild("pipe-fence", "rebuild", twoStages("node-a", "node-c"));
        // Current generation is now 2, state LOADING.

        assertEquals(0L, mgr.staleGenerationDrops(), "initial staleGenerationDrops = 0");

        assertTrue(!mgr.acceptForGeneration("pipe-fence", 1L), "gen - 1 rejected");
        assertEquals(1L, mgr.staleGenerationDrops(), "staleGenerationDrops incremented for gen - 1");

        assertTrue(!mgr.acceptForGeneration("pipe-fence", 3L), "gen + 1 rejected");
        assertEquals(2L, mgr.staleGenerationDrops(), "staleGenerationDrops incremented for gen + 1");

        assertTrue(mgr.acceptForGeneration("pipe-fence", 2L), "exact gen 2 accepted");
        assertEquals(2L, mgr.staleGenerationDrops(), "staleGenerationDrops unchanged on exact match");

        // Stale stage activation for gen 1 is dropped and counted
        PipelineRecord stillLoading = mgr.markStageActivated("pipe-fence", 0, 1L);
        assertEquals(PipelineState.LOADING, stillLoading.state(), "stale stage ack does not activate");
        assertEquals(3L, mgr.staleGenerationDrops(), "staleGenerationDrops incremented on stale stage ack");

        // Activate gen 2, drain, release -> RELEASED must reject all generations
        mgr.markStageActivated("pipe-fence", 0, 2L);
        mgr.markStageActivated("pipe-fence", 1, 2L);
        mgr.drainPipeline("pipe-fence");
        mgr.releasePipeline("pipe-fence");

        assertTrue(!mgr.acceptForGeneration("pipe-fence", 2L), "RELEASED pipeline rejects current gen");
        assertEquals(4L, mgr.staleGenerationDrops(), "staleGenerationDrops incremented for RELEASED pipeline");
    }

    private static void testAtomicAllocateSessionBarrier() {
        MutableClock clock = new MutableClock(Instant.parse("2026-01-01T00:00:00Z"));
        PipelineLifecycleManager mgr = new PipelineLifecycleManager(clock);
        mgr.createPipeline("pipe-alloc", "llama-3-8b", "1.0.0", twoStages("node-a", "node-b"));
        mgr.beginLoading("pipe-alloc", "cmd-1");
        mgr.markStageActivated("pipe-alloc", 0, 1L);
        mgr.markStageActivated("pipe-alloc", 1, 1L);

        // Happy path: both stages prepare before default 30s deadline -> commit succeeds
        mgr.prepareSession("sess-ok", "pipe-alloc", 1L);
        assertEquals(AllocatePhase.PREPARE, mgr.getSessionPhase("sess-ok").orElseThrow(), "phase starts PREPARE");
        assertTrue(mgr.ackPrepare("sess-ok", 0, 1L), "stage 0 ack accepted");
        assertTrue(!mgr.commitSession("sess-ok"), "commit fails while stage 1 missing");
        assertTrue(mgr.ackPrepare("sess-ok", 1, 1L), "stage 1 ack accepted");
        assertTrue(mgr.commitSession("sess-ok"), "commit succeeds once all stages prepared");
        assertEquals(AllocatePhase.COMMIT, mgr.getSessionPhase("sess-ok").orElseThrow(), "phase transitions to COMMIT");

        // Expiry path: default 30s deadline expires before commit
        mgr.prepareSession("sess-exp", "pipe-alloc", 1L);
        mgr.ackPrepare("sess-exp", 0, 1L);
        mgr.ackPrepare("sess-exp", 1, 1L);
        clock.advance(Duration.ofSeconds(31));
        assertTrue(!mgr.commitSession("sess-exp"), "commit fails after 30s deadline expiry");
        assertEquals(AllocatePhase.PREPARE, mgr.getSessionPhase("sess-exp").orElseThrow(), "expired session not committed");

        // Abort path: partial reservation cleaned up
        mgr.prepareSession("sess-abort", "pipe-alloc", 1L);
        mgr.ackPrepare("sess-abort", 0, 1L);
        mgr.abortSession("sess-abort");
        assertEquals(AllocatePhase.ABORT, mgr.getSessionPhase("sess-abort").orElseThrow(), "phase is ABORT");
        assertTrue(!mgr.ackPrepare("sess-abort", 1, 1L), "ackPrepare rejected after ABORT");
        assertTrue(!mgr.commitSession("sess-abort"), "commit fails after ABORT");
    }

    private static void testTurnAndSessionTombstones() {
        MutableClock clock = new MutableClock(Instant.parse("2026-01-01T00:00:00Z"));
        PipelineLifecycleManager mgr = new PipelineLifecycleManager(clock);
        mgr.createPipeline("pipe-tomb", "llama-3-8b", "1.0.0", twoStages("node-a", "node-b"));
        mgr.beginLoading("pipe-tomb", "cmd-1");
        mgr.markStageActivated("pipe-tomb", 0, 1L);
        mgr.markStageActivated("pipe-tomb", 1, 1L);

        // CancelSession tombstones only (sessionId, turnId, gen)
        mgr.tombstoneTurn("sess-1", "turn-1", 1L);
        assertTrue(mgr.isTurnTombstoned("sess-1", "turn-1", 1L), "turn-1 is tombstoned");
        assertTrue(!mgr.isTurnTombstoned("sess-1", "turn-2", 1L), "later turn-2 unaffected");
        assertTrue(!mgr.isTurnTombstoned("sess-1", "turn-1", 2L), "other generation unaffected");
        assertTrue(!mgr.isSessionTombstoned("sess-1", 1L), "CancelSession does not tombstone session");

        // Initial commit with sequenceId = 10
        mgr.prepareSession("sess-1", "pipe-tomb", 1L, 10L, clock.instant().plusSeconds(30));
        mgr.ackPrepare("sess-1", 0, 1L);
        mgr.ackPrepare("sess-1", 1, 1L);
        assertTrue(mgr.commitSession("sess-1", 10L), "initial commit with sequenceId 10");

        // EvictSession tombstones (sessionId, gen)
        mgr.tombstoneSession("sess-1", 1L);
        assertTrue(mgr.isSessionTombstoned("sess-1", 1L), "EvictSession tombstones (sess-1, gen 1)");
        assertTrue(!mgr.isSessionTombstoned("sess-1", 2L), "other generation not tombstoned");

        // Reusing old sequenceId = 10 must NOT clear session tombstone
        mgr.prepareSession("sess-1", "pipe-tomb", 1L, 10L, clock.instant().plusSeconds(30));
        mgr.ackPrepare("sess-1", 0, 1L);
        mgr.ackPrepare("sess-1", 1, 1L);
        assertTrue(mgr.commitSession("sess-1", 10L), "commit executes");
        assertTrue(mgr.isSessionTombstoned("sess-1", 1L), "reused sequenceId does NOT clear session tombstone");

        // New sequenceId = 11 clears (sessionId, gen) tombstone on commit
        mgr.prepareSession("sess-1", "pipe-tomb", 1L, 11L, clock.instant().plusSeconds(30));
        mgr.ackPrepare("sess-1", 0, 1L);
        mgr.ackPrepare("sess-1", 1, 1L);
        assertTrue(mgr.commitSession("sess-1", 11L), "commit with new sequenceId 11");
        assertTrue(!mgr.isSessionTombstoned("sess-1", 1L), "new sequenceId clears session tombstone");
    }

    private static void run(String name, Runnable body) {
        try {
            body.run();
            passed++;
            System.out.println("  [PASS] " + name);
        } catch (Throwable t) {
            failed++;
            System.out.println("  [FAIL] " + name + " -> " + t.getClass().getSimpleName() + ": " + t.getMessage());
            t.printStackTrace(System.out);
        }
    }

    private static void assertTrue(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }

    private static void assertEquals(Object expected, Object actual, String message) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(message + " (expected=" + expected + ", actual=" + actual + ")");
        }
    }
}
