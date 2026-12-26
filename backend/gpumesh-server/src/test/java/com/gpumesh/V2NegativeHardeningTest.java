package com.gpumesh;

import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.PipelineState;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.CommitAction;
import com.gpumesh.control.TokenCommitManager.CommitResult;
import com.gpumesh.control.TokenCommitManager.ReconnectOutcome;
import com.gpumesh.control.TokenCommitManager.ReconnectPlan;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollmentException;
import com.gpumesh.security.NodeEnrollmentService.ErrorCode;
import com.gpumesh.security.NodeEnrollmentService.JoinCode;

import java.security.KeyPair;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.util.List;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Standalone Java 25 negative/security-hardening suite for GPUmesh v2.1 (Target 5B).
 *
 * <p>Covers enrollment token replay/expiry/rate-limit lockout, TokenCommitManager
 * stale-generation/duplicate/malformed-reconnect rejection, and
 * PipelineLifecycleManager generation fencing + duplicate command handling.
 * Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class V2NegativeHardeningTest {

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

    private static final class NoOpPersisters
            implements TokenCommitManager.ReservationPersister, TokenCommitManager.BatchPersister {
        @Override
        public void persistReservation(String sessionId, long newReservedIndex) {
        }

        @Override
        public void persistBatch(
                String sessionId,
                String turnId,
                long firstTokenIndex,
                int[] tokenIds,
                String[] textChunks
        ) {
        }
    }

    private V2NegativeHardeningTest() {
    }

    public static void main(String[] args) {
        System.out.println("=== GPUmesh v2.1 Negative Hardening Test (Java " + System.getProperty("java.version") + ") ===");

        run("NodeEnrollmentService: token replay, expiry, rate-limit lockout and cooldown release",
                V2NegativeHardeningTest::testEnrollmentNegativePaths);
        run("TokenCommitManager: stale generation, wrong turn, duplicate mismatch, malformed reconnect",
                V2NegativeHardeningTest::testTokenCommitManagerNegativePaths);
        run("PipelineLifecycleManager: duplicate commandId, stale generation fencing and rebuild",
                V2NegativeHardeningTest::testPipelineLifecycleNegativePaths);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testEnrollmentNegativePaths() {
        MutableClock clock = new MutableClock(Instant.parse("2026-12-26T00:00:00Z"));
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-negative-ca");
        NodeEnrollmentService service = new NodeEnrollmentService(
                ca, "cluster-neg", "127.0.0.1:9444", clock, 10, Duration.ofMinutes(1));

        KeyPair keys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String csr = ClusterCertificateAuthority.createPkcs10Csr(keys, "neg-node", null);

        JoinCode joinCode = service.mintEnrollmentToken("admin", Duration.ofMinutes(15));
        service.enroll(joinCode.token(), "neg-node", "linux", csr, joinCode.caFingerprintSha256());

        EnrollmentException replay = assertThrowsEnrollment(() ->
                service.enroll(joinCode.token(), "neg-node", "linux", csr, joinCode.caFingerprintSha256()));
        assertEquals(ErrorCode.TOKEN_ALREADY_USED, replay.errorCode(), "replayed token rejected");

        JoinCode expiring = service.mintEnrollmentToken("admin", Duration.ofMinutes(5));
        clock.advance(Duration.ofMinutes(6));
        EnrollmentException expired = assertThrowsEnrollment(() ->
                service.enroll(expiring.token(), "neg-node-2", "linux", csr, expiring.caFingerprintSha256()));
        assertEquals(ErrorCode.TOKEN_EXPIRED, expired.errorCode(), "expired token rejected");

        // Rate-limit lockout: 3 failed attempts in a 1-minute window block the next attempt,
        // even with a valid token, until the window advances.
        MutableClock rlClock = new MutableClock(Instant.parse("2026-12-26T00:00:00Z"));
        NodeEnrollmentService limited = new NodeEnrollmentService(
                ca, "cluster-neg", "127.0.0.1:9444", rlClock, 3, Duration.ofMinutes(1));
        JoinCode valid = limited.mintEnrollmentToken("admin", Duration.ofMinutes(15));
        for (int i = 0; i < 3; i++) {
            int attempt = i;
            EnrollmentException bad = assertThrowsEnrollment(() ->
                    limited.enroll("bad-token-" + attempt, "neg-node", "linux", csr, valid.caFingerprintSha256()));
            assertEquals(ErrorCode.INVALID_TOKEN, bad.errorCode(), "unknown token rejected");
        }
        EnrollmentException locked = assertThrowsEnrollment(() ->
                limited.enroll(valid.token(), "neg-node", "linux", csr, valid.caFingerprintSha256()));
        assertEquals(ErrorCode.RATE_LIMITED, locked.errorCode(), "rate-limit lockout rejects valid token");

        rlClock.advance(Duration.ofSeconds(61));
        JoinCode afterCooldown = limited.mintEnrollmentToken("admin", Duration.ofMinutes(15));
        assertEquals(true, !limited.enroll(
                afterCooldown.token(), "neg-node", "linux", csr, afterCooldown.caFingerprintSha256())
                .clientCertPem().isBlank(), "enrollment succeeds after rate-limit window");
    }

    private static void testTokenCommitManagerNegativePaths() {
        NoOpPersisters persisters = new NoOpPersisters();
        TokenCommitManager manager = new TokenCommitManager(persisters, persisters, 32, 8);
        manager.createSession("neg-session", 4L);

        assertThrows(IllegalStateException.class,
                () -> manager.createSession("neg-session", 4L), "duplicate session rejected");
        assertThrows(IllegalArgumentException.class,
                () -> manager.startTurn("neg-session", " "), "blank turnId rejected");
        assertThrows(IllegalArgumentException.class,
                () -> manager.onTokenEvent("neg-session", "turn-1", 4L, 0L, 10, FinishReason.UNSPECIFIED),
                "tokenIndex <= 0 rejected");
        assertThrows(IllegalArgumentException.class,
                () -> manager.onTokenEvent("neg-session", "turn-1", 4L, 1L, -1, FinishReason.UNSPECIFIED),
                "negative tokenId rejected");

        assertEquals(1L, manager.startTurn("neg-session", "turn-1"), "turn starts at index 1");

        CommitResult staleGen = manager.onTokenEvent(
                "neg-session", "turn-1", 3L, 1L, 42, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DROP_STALE, staleGen.action(), "stale generation dropped");
        assertEquals(1L, staleGen.staleDropCount(), "stale drop count increments");
        assertEquals(0L, staleGen.ackTokenIndex(), "stale gen does not advance committed index");

        CommitResult wrongTurn = manager.onTokenEvent(
                "neg-session", "turn-other", 4L, 1L, 42, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DROP_STALE, wrongTurn.action(), "wrong turn id dropped");
        assertEquals(2L, wrongTurn.staleDropCount(), "wrong turn increments stale drop count");

        CommitResult committed = manager.onTokenEvent(
                "neg-session", "turn-1", 4L, 1L, 42, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.COMMITTED_ACK, committed.action(), "valid token committed");
        assertEquals(1L, committed.ackTokenIndex(), "committed ack at index 1");

        CommitResult dupSame = manager.onTokenEvent(
                "neg-session", "turn-1", 4L, 1L, 42, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DUPLICATE_ACK, dupSame.action(), "duplicate token acked");
        assertEquals(false, dupSame.duplicateTokenMismatch(), "identical duplicate has no mismatch");

        CommitResult dupMismatch = manager.onTokenEvent(
                "neg-session", "turn-1", 4L, 1L, 43, FinishReason.UNSPECIFIED);
        assertEquals(CommitAction.DUPLICATE_ACK, dupMismatch.action(), "conflicting duplicate acked");
        assertEquals(true, dupMismatch.duplicateTokenMismatch(), "conflicting duplicate flagged");

        assertThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("neg-session", "malformed"),
                "malformed Last-Event-ID rejected");
        assertThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("neg-session", "other-session:1"),
                "mismatched Last-Event-ID session rejected");
        assertThrows(IllegalArgumentException.class,
                () -> manager.resolveReconnect("neg-session", "neg-session:-1"),
                "negative Last-Event-ID rejected");

        ReconnectPlan gap = manager.resolveReconnect("neg-session", "neg-session:999");
        assertEquals(ReconnectOutcome.RESUME_GAP, gap.outcome(), "future Last-Event-ID requests reset");
    }

    private static void testPipelineLifecycleNegativePaths() {
        PipelineLifecycleManager manager = new PipelineLifecycleManager();
        List<StageSpec> stages = List.of(
                new StageSpec("node-a", "worker-0", StageRole.FIRST, 0, 0, 15, "cuda", 16),
                new StageSpec("node-b", "worker-1", StageRole.LAST, 1, 16, 31, "cuda", 16)
        );
        PipelineRecord created = manager.createPipeline("neg-pipe", "llama-3-8b", "1.0.0", stages);
        assertEquals(PipelineState.PLANNING, created.state(), "pipeline starts PLANNING");

        assertThrows(NoSuchElementException.class,
                () -> manager.beginLoading("missing-pipe", "cmd-missing"),
                "beginLoading unknown pipeline rejected");

        PipelineRecord loading = manager.beginLoading("neg-pipe", "cmd-dup-1");
        assertEquals(PipelineState.LOADING, loading.state(), "beginLoading enters LOADING");
        PipelineRecord replay = manager.beginLoading("neg-pipe", "cmd-dup-1");
        assertEquals(1L, replay.generation(), "idempotent duplicate commandId does not bump generation");
        assertThrows(IllegalStateException.class,
                () -> manager.beginLoading("neg-pipe", "cmd-other-2"),
                "conflicting commandId while LOADING rejected");

        assertEquals(false, manager.acceptForGeneration("neg-pipe", 0L), "generation 0 rejected");
        assertEquals(false, manager.acceptForGeneration("neg-pipe", 2L), "future generation rejected");
        assertEquals(2L, manager.staleGenerationDrops(), "stale drop counter tracks both rejects");

        PipelineRecord staleAck = manager.markStageActivated("neg-pipe", 0, 0L);
        assertEquals(PipelineState.LOADING, staleAck.state(), "stale stage ack does not activate");
        assertEquals(3L, manager.staleGenerationDrops(), "stale stage ack counted");

        manager.markStageActivated("neg-pipe", 0, 1L);
        manager.markStageActivated("neg-pipe", 1, 1L);
        PipelineRecord rebuilt = manager.failAndRebuild("neg-pipe", "worker loss", stages);
        assertEquals(2L, rebuilt.generation(), "rebuild bumps generation to 2");
        assertEquals(false, manager.acceptForGeneration("neg-pipe", 1L), "old generation fenced after rebuild");
        assertEquals(true, manager.acceptForGeneration("neg-pipe", 2L), "new generation accepted");
    }

    @FunctionalInterface
    private interface EnrollmentCall {
        void execute();
    }

    @FunctionalInterface
    private interface VoidCall {
        void execute();
    }

    private static EnrollmentException assertThrowsEnrollment(EnrollmentCall call) {
        try {
            call.execute();
        } catch (EnrollmentException ex) {
            return ex;
        }
        throw new AssertionError("expected EnrollmentException");
    }

    private static void assertThrows(Class<? extends Throwable> expected, VoidCall call, String message) {
        try {
            call.execute();
        } catch (Throwable t) {
            if (expected.isInstance(t)) {
                return;
            }
            throw new AssertionError(message + " (unexpected " + t.getClass().getSimpleName() + ": " + t.getMessage() + ")", t);
        }
        throw new AssertionError(message + " (no exception thrown)");
    }

    @FunctionalInterface
    private interface TestCase {
        void execute() throws Exception;
    }

    private static void run(String name, TestCase test) {
        try {
            test.execute();
            passed++;
            System.out.println("[PASS] " + name);
        } catch (Throwable t) {
            failed++;
            System.out.println("[FAIL] " + name + " -> " + t.getClass().getSimpleName() + ": " + t.getMessage());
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
