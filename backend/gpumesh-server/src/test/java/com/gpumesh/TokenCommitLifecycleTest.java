package com.gpumesh;

import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.CommitAction;
import com.gpumesh.control.TokenCommitManager.CommitResult;
import com.gpumesh.control.TokenCommitManager.FlushResult;
import com.gpumesh.control.TokenCommitManager.PersistenceBackpressureException;
import com.gpumesh.control.TokenCommitManager.PublishedTokenEvent;
import com.gpumesh.control.TokenCommitManager.ReconnectOutcome;
import com.gpumesh.control.TokenCommitManager.ReconnectPlan;
import com.gpumesh.control.TokenCommitManager.SessionSnapshot;
import com.gpumesh.model.DomainTypes.FinishReason;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Standalone Java 25 self-test for {@link TokenCommitManager} (§15.1, §15.2).
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class TokenCommitLifecycleTest {

    private static int passed = 0;
    private static int failed = 0;

    private record PersistedBatch(
            String sessionId,
            String turnId,
            long firstTokenIndex,
            int[] tokenIds,
            String[] textChunks
    ) {
    }

    public static void main(String[] args) {
        System.out.println("=== GPUmesh Token Commit Lifecycle Self-Test (Java " + System.getProperty("java.version") + ") ===");

        run("1. Multi-turn token_index monotonicity and 1024-block reservation watermark",
                TokenCommitLifecycleTest::testMonotonicityAndReservationWatermark);
        run("2. Stale generation/turn drop, duplicate re-ack (match/mismatch), and gap reset",
                TokenCommitLifecycleTest::testCommitRulesStaleDuplicateAndGap);
        run("3. String-stop lookahead hold and rollbackUnreleased reusing lastReleased + 1",
                TokenCommitLifecycleTest::testLookaheadHoldAndRollback);
        run("4. Batch flush (32 tokens), failed-write idempotent retry, and backpressure limit",
                TokenCommitLifecycleTest::testBatchFlushRetryAndBackpressure);
        run("5. Last-Event-ID replay, malformed/mismatched 400, and RESUME_GAP after restart",
                TokenCommitLifecycleTest::testSseReconnectAndRestartResumeGap);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testMonotonicityAndReservationWatermark() {
        List<Long> reservedHistory = new ArrayList<>();
        List<PersistedBatch> batches = new ArrayList<>();
        TokenCommitManager manager = new TokenCommitManager(
                (sessionId, newReserved) -> reservedHistory.add(newReserved),
                (sessionId, turnId, firstIdx, ids, texts) ->
                        batches.add(new PersistedBatch(sessionId, turnId, firstIdx, ids, texts)));

        manager.createSession("s1", 1L);
        long firstIdxTurn1 = manager.startTurn("s1", "turn-1");
        assertEquals(1L, firstIdxTurn1, "first turn starts at token_index 1");
        assertEquals(List.of(1024L), reservedHistory, "initial 1024-block reservation at turn start");

        for (int i = 1; i <= 768; i++) {
            CommitResult res = manager.onTokenEvent("s1", "turn-1", 1L, i, 100 + i, FinishReason.UNSPECIFIED);
            assertEquals(CommitAction.COMMITTED_ACK, res.action(), "commit " + i);
            manager.releaseToken("s1", i, "t" + i);
        }
        assertEquals(1, reservedHistory.size(), "no new reservation while remaining >= 256 (1024 - 768 = 256)");

        // 769th token makes remaining = 1024 - 769 = 255 < 256 -> raises by 1024 to 2048
        CommitResult res769 = manager.onTokenEvent("s1", "turn-1", 1L, 769, 869, FinishReason.EOS_TOKEN);
        assertEquals(CommitAction.COMMITTED_ACK, res769.action(), "commit 769");
        manager.releaseToken("s1", 769, "end");
        assertEquals(List.of(1024L, 2048L), reservedHistory, "reservation raised to 2048 when < 256 ahead");

        manager.flushSession("s1");
        long firstIdxTurn2 = manager.startTurn("s1", "turn-2");
        assertEquals(770L, firstIdxTurn2, "second turn resumes monotonically at 770");

        SessionSnapshot snap = manager.snapshot("s1");
        assertEquals(769L, snap.lastCommitted(), "lastCommitted");
        assertEquals(769L, snap.lastReleased(), "lastReleased");
        assertEquals(2048L, snap.tokenIndexReserved(), "tokenIndexReserved");
        assertTrue(!batches.isEmpty(), "batches persisted");
    }

    private static void testCommitRulesStaleDuplicateAndGap() {
        TokenCommitManager manager = new TokenCommitManager(
                (s, r) -> { },
                (s, t, f, ids, texts) -> { });

        manager.createSession("s1", 1L);
        assertEquals(1L, manager.startTurn("s1", "turn-1"), "turn-1 start");

        // Stale generation
        CommitResult staleGen = manager.onTokenEvent("s1", "turn-1", 0L, 1L, 10, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DROP_STALE, staleGen.action(), "stale generation dropped");
        assertEquals(1L, staleGen.staleDropCount(), "staleDropCount=1");

        // Stale turnId
        CommitResult staleTurn = manager.onTokenEvent("s1", "other-turn", 1L, 1L, 10, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DROP_STALE, staleTurn.action(), "stale turn dropped");
        assertEquals(2L, staleTurn.staleDropCount(), "staleDropCount=2");

        // Generation bump fences old generation
        manager.setPipelineGeneration("s1", 2L);
        CommitResult oldGenAfterBump = manager.onTokenEvent("s1", "turn-1", 1L, 1L, 10, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DROP_STALE, oldGenAfterBump.action(), "old gen dropped after bump");
        assertEquals(3L, oldGenAfterBump.staleDropCount(), "staleDropCount=3");

        // Commit token 1 and 2 on gen 2
        assertEquals(CommitAction.COMMITTED_ACK,
                manager.onTokenEvent("s1", "turn-1", 2L, 1L, 10, FinishReason.UNSPECIFIED).action(),
                "commit 1");
        assertEquals(CommitAction.COMMITTED_ACK,
                manager.onTokenEvent("s1", "turn-1", 2L, 2L, 20, FinishReason.UNSPECIFIED).action(),
                "commit 2");

        // Duplicate with same tokenId
        CommitResult dupSame = manager.onTokenEvent("s1", "turn-1", 2L, 1L, 10, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DUPLICATE_ACK, dupSame.action(), "duplicate same tokenId");
        assertEquals(2L, dupSame.ackTokenIndex(), "re-acks lastCommitted");
        assertTrue(!dupSame.duplicateTokenMismatch(), "no mismatch when tokenId matches");

        // Duplicate with different tokenId
        CommitResult dupMismatch = manager.onTokenEvent("s1", "turn-1", 2L, 2L, 999, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DUPLICATE_ACK, dupMismatch.action(), "duplicate mismatched tokenId");
        assertEquals(2L, dupMismatch.ackTokenIndex(), "re-acks lastCommitted");
        assertTrue(dupMismatch.duplicateTokenMismatch(), "flags mismatch when tokenId differs");

        // Gap (> lastCommitted + 1)
        CommitResult gap = manager.onTokenEvent("s1", "turn-1", 2L, 4L, 40, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.RESET_STREAM_REQUIRED, gap.action(), "gap triggers reset");
        assertEquals(2L, gap.ackTokenIndex(), "gap acks lastCommitted");
        assertEquals(2L, manager.snapshot("s1").lastCommitted(), "gap does not commit");
    }

    private static void testLookaheadHoldAndRollback() {
        List<PersistedBatch> batches = new ArrayList<>();
        TokenCommitManager manager = new TokenCommitManager(
                (s, r) -> { },
                (s, t, f, ids, texts) -> batches.add(new PersistedBatch(s, t, f, ids, texts)));

        manager.createSession("s1", 1L);
        assertEquals(1L, manager.startTurn("s1", "turn-1"), "turn-1 start");

        for (int i = 1; i <= 4; i++) {
            assertEquals(CommitAction.COMMITTED_ACK,
                    manager.onTokenEvent("s1", "turn-1", 1L, i, 50 + i, FinishReason.UNSPECIFIED).action(),
                    "commit " + i);
        }

        // Release 1 and 2; hold 3 and 4 for string-stop lookahead
        manager.releaseToken("s1", 1L, "Hello");
        manager.releaseToken("s1", 2L, " ");
        manager.holdForStopLookahead("s1", 3L);
        manager.holdForStopLookahead("s1", 4L);

        long rolledBackTo = manager.rollbackUnreleased("s1");
        assertEquals(2L, rolledBackTo, "rollbackUnreleased returns lastReleased=2");
        assertEquals(2L, manager.snapshot("s1").lastCommitted(), "lastCommitted rolled back to 2");
        assertEquals(2L, manager.snapshot("s1").lastReleased(), "lastReleased stays 2");

        manager.completeTurn("s1", FinishReason.STOP_SEQUENCE);
        assertEquals(1, batches.size(), "only released tokens persisted");
        assertEquals(2, batches.getFirst().tokenIds().length, "only 2 released tokens in batch");

        // Next turn reuses index 3 (lastReleased + 1)
        long nextStart = manager.startTurn("s1", "turn-2");
        assertEquals(3L, nextStart, "next turn reuses lastReleased + 1 = 3");
        assertEquals(CommitAction.COMMITTED_ACK,
                manager.onTokenEvent("s1", "turn-2", 1L, 3L, 99, FinishReason.EOS_TOKEN).action(),
                "new token committed at reused index 3");
        PublishedTokenEvent released3 = manager.releaseToken("s1", 3L, "world");
        assertEquals("turn-2", released3.turnId(), "released event belongs to turn-2");
        assertEquals(3L, released3.tokenIndex(), "released event has index 3");
    }

    private static void testBatchFlushRetryAndBackpressure() {
        AtomicBoolean failWrites = new AtomicBoolean(false);
        List<PersistedBatch> batches = new ArrayList<>();
        TokenCommitManager manager = new TokenCommitManager(
                (s, r) -> { },
                (sessionId, turnId, firstIdx, ids, texts) -> {
                    if (failWrites.get()) {
                        throw new IllegalStateException("PostgreSQL unavailable");
                    }
                    batches.add(new PersistedBatch(sessionId, turnId, firstIdx, ids, texts));
                });

        manager.createSession("s1", 1L);
        manager.startTurn("s1", "turn-1");

        // Auto-flush at 32 tokens
        for (int i = 1; i <= 32; i++) {
            manager.onTokenEvent("s1", "turn-1", 1L, i, 200 + i, FinishReason.UNSPECIFIED);
            manager.releaseToken("s1", i, "w" + i);
        }
        assertEquals(1, batches.size(), "auto-flushed batch of 32");
        assertEquals(1L, batches.getFirst().firstTokenIndex(), "batch starts at 1");
        assertEquals(32, batches.getFirst().tokenIds().length, "batch size is 32");
        assertEquals(32L, manager.snapshot("s1").persistedThroughIndex(), "persistedThroughIndex=32");

        // Fail writes for 33..42, then add 43..47, then retry
        failWrites.set(true);
        for (int i = 33; i <= 42; i++) {
            manager.onTokenEvent("s1", "turn-1", 1L, i, 200 + i, FinishReason.UNSPECIFIED);
            manager.releaseToken("s1", i, "w" + i);
        }
        FlushResult failedFlush = manager.flushSession("s1");
        assertTrue(!failedFlush.success(), "flush reports failure when DB down");
        assertEquals(32L, manager.snapshot("s1").persistedThroughIndex(), "persistedThroughIndex unchanged on failure");
        assertEquals(1, batches.size(), "no new batch persisted on failure");

        for (int i = 43; i <= 47; i++) {
            manager.onTokenEvent("s1", "turn-1", 1L, i, 200 + i, FinishReason.UNSPECIFIED);
            manager.releaseToken("s1", i, "w" + i);
        }

        failWrites.set(false);
        FlushResult retryFlush = manager.flushSession("s1");
        assertTrue(retryFlush.success(), "retry flush succeeds");
        assertEquals(15, retryFlush.persistedCount(), "persisted 15 remaining tokens (33..47)");
        assertEquals(47L, manager.snapshot("s1").persistedThroughIndex(), "persistedThroughIndex=47");
        assertEquals(2, batches.size(), "second batch persisted");
        assertEquals(33L, batches.get(1).firstTokenIndex(), "retry batch starts at exact persistedThroughIndex + 1");
        assertEquals(15, batches.get(1).tokenIds().length, "retry batch length=15");

        // Backpressure limit check with bounded buffer=4
        AtomicBoolean bpFail = new AtomicBoolean(true);
        TokenCommitManager bounded = new TokenCommitManager(
                (s, r) -> { },
                (s, t, f, ids, texts) -> {
                    if (bpFail.get()) {
                        throw new IllegalStateException("DB down");
                    }
                },
                2,
                4);
        bounded.createSession("bp", 1L);
        bounded.startTurn("bp", "t1");
        for (int i = 1; i <= 4; i++) {
            bounded.onTokenEvent("bp", "t1", 1L, i, i, FinishReason.UNSPECIFIED);
            bounded.releaseToken("bp", i, "x");
        }
        expectThrows(PersistenceBackpressureException.class,
                () -> bounded.startTurn("bp", "t2"),
                "new turn rejected with PersistenceBackpressureException when buffer full");
        bounded.onTokenEvent("bp", "t1", 1L, 5, 5, FinishReason.UNSPECIFIED);
        expectThrows(PersistenceBackpressureException.class,
                () -> bounded.releaseToken("bp", 5, "x"),
                "release rejected with PersistenceBackpressureException when buffer full");

        bpFail.set(false);
        assertTrue(bounded.flushSession("bp").success(), "flush clears backpressure");
        assertEquals(5L, bounded.startTurn("bp", "t2"), "new turn allowed once buffer drains");
    }

    private static void testSseReconnectAndRestartResumeGap() {
        TokenCommitManager manager = new TokenCommitManager(
                (s, r) -> { },
                (s, t, f, ids, texts) -> { });

        manager.createSession("s1", 1L);
        manager.startTurn("s1", "turn-1");

        String[] words = {"One", " ", "two", " ", "three"};
        for (int i = 1; i <= words.length; i++) {
            FinishReason fr = (i == words.length) ? FinishReason.EOS_TOKEN : FinishReason.UNSPECIFIED;
            manager.onTokenEvent("s1", "turn-1", 1L, i, 300 + i, fr);
            manager.releaseToken("s1", i, words[i - 1]);
        }

        // Malformed and mismatched Last-Event-ID -> IllegalArgumentException (HTTP 400)
        expectThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("s1", null), "null Last-Event-ID");
        expectThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("s1", "badformat"), "missing colon");
        expectThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("s1", "s1:"), "missing index");
        expectThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("s1", ":2"), "missing sessionId");
        expectThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("s1", "s1:abc"), "non-numeric index");
        expectThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("s1", "s1:-1"), "negative index");
        expectThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("s1", "other-session:2"), "mismatched sessionId");

        // Valid replay from Last-Event-ID: s1:2 -> events 3, 4, 5 + turnFinished
        ReconnectPlan replay = manager.resolveReconnect("s1", "s1:2");
        assertEquals(ReconnectOutcome.REPLAY, replay.outcome(), "replay outcome");
        assertEquals(3, replay.replayEvents().size(), "replays 3 events (> 2)");
        assertEquals(3L, replay.replayEvents().get(0).tokenIndex(), "first replayed index=3");
        assertEquals("two", replay.replayEvents().get(0).text(), "first replayed text");
        assertEquals(5L, replay.replayEvents().get(2).tokenIndex(), "last replayed index=5");
        assertTrue(replay.turnFinished(), "turnFinished=true");
        assertEquals(FinishReason.EOS_TOKEN, replay.finishReason(), "finishReason=EOS_TOKEN");

        // N > lastReleased -> RESUME_GAP
        ReconnectPlan futureGap = manager.resolveReconnect("s1", "s1:99");
        assertEquals(ReconnectOutcome.RESUME_GAP, futureGap.outcome(), "N > lastReleased triggers RESUME_GAP");

        // Coordinator restart advances persistedThroughIndex/lastReleased/lastCommitted to persistedReservedIndex
        manager.resetAfterCoordinatorRestart("s1", 1024L);
        SessionSnapshot afterRestart = manager.snapshot("s1");
        assertEquals(1024L, afterRestart.persistedThroughIndex(), "persistedThroughIndex=1024 after restart");
        assertEquals(1024L, afterRestart.lastReleased(), "lastReleased=1024 after restart");
        assertEquals(1024L, afterRestart.lastCommitted(), "lastCommitted=1024 after restart");
        assertEquals(1025L, manager.startTurn("s1", "turn-2"), "numbering resumes above reservation (1025)");

        // Client reconnecting with old pre-restart N=3 -> RESUME_GAP
        ReconnectPlan staleClientGap = manager.resolveReconnect("s1", "s1:3");
        assertEquals(ReconnectOutcome.RESUME_GAP, staleClientGap.outcome(),
                "pre-restart Last-Event-ID predating retained history triggers RESUME_GAP");
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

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
