package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.security.ControlPlaneAuth;
import com.gpumesh.security.ControlPlaneAuth.AuthConfig;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Objects;

/**
 * Standalone Java 25 security and remote-worker test suite for GPUmesh (v1.2-frozen).
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class RemoteWorkerSecurityTest {

    private static final long GIB = 1024L * 1024L * 1024L;
    private static final String BEARER_TOKEN = "gpumesh-test-token-2026";
    private static final String HMAC_KEY = "gpumesh-manifest-secret-key";

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws Exception {
        System.out.println("=== GPUmesh Remote Worker Security Test (Java " + System.getProperty("java.version") + ") ===");

        run("RFC 4231 Test Case 2 HMAC-SHA256 vector matches", RemoteWorkerSecurityTest::testRfc4231Case2);
        run("Manifest sign, verify, and tamper rejection", RemoteWorkerSecurityTest::testManifestSignVerifyTamper);
        run("Bearer token extraction and constant-time equality", RemoteWorkerSecurityTest::testBearerExtractionAndEquality);
        run("HTTP Bearer auth enforces 401 vs 200 while keeping /api/v1/health open", RemoteWorkerSecurityTest::testHttpBearerAuth);
        run("POST /api/v1/workers/sweep-stale disconnects stale workers and keeps fresh workers", RemoteWorkerSecurityTest::testSweepStaleWorkersEndpoint);
        run("GET /api/v1/sessions returns active and completed session summaries", RemoteWorkerSecurityTest::testListSessionsEndpoint);
        run("POST /api/v1/manifests/sign matches ControlPlaneAuth and returns 503 when unconfigured", RemoteWorkerSecurityTest::testSignManifestEndpoint);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testRfc4231Case2() {
        byte[] key = "Jefe".getBytes(StandardCharsets.UTF_8);
        byte[] data = "what do ya want for nothing?".getBytes(StandardCharsets.UTF_8);
        String expected = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
        String actual = ControlPlaneAuth.hmacSha256Hex(key, data);
        assertEquals(expected, actual, "RFC 4231 Case 2 HMAC-SHA256");
    }

    private static void testManifestSignVerifyTamper() {
        byte[] key = HMAC_KEY.getBytes(StandardCharsets.UTF_8);
        byte[] manifest = "{\"modelId\":\"llama3-8b\",\"version\":\"1.0.0\",\"layers\":32}".getBytes(StandardCharsets.UTF_8);
        String sig = ControlPlaneAuth.signManifest(key, manifest);
        assertTrue(ControlPlaneAuth.verifyManifest(key, manifest, sig), "valid signature verifies");
        assertTrue(ControlPlaneAuth.verifyManifest(key, manifest, sig.toUpperCase(java.util.Locale.ROOT)), "uppercase hex verifies");

        byte[] tampered = "{\"modelId\":\"llama3-8b\",\"version\":\"1.0.1\",\"layers\":32}".getBytes(StandardCharsets.UTF_8);
        assertTrue(!ControlPlaneAuth.verifyManifest(key, tampered, sig), "tampered payload rejected");
        assertTrue(!ControlPlaneAuth.verifyManifest(key, manifest, "00".repeat(32)), "wrong signature rejected");
        assertTrue(!ControlPlaneAuth.verifyManifest("wrong-key".getBytes(StandardCharsets.UTF_8), manifest, sig), "wrong key rejected");
    }

    private static void testBearerExtractionAndEquality() {
        assertEquals("abc123", ControlPlaneAuth.extractBearerToken("Bearer abc123"), "standard Bearer");
        assertEquals("abc123", ControlPlaneAuth.extractBearerToken("bearer abc123"), "lowercase bearer");
        assertEquals("abc123", ControlPlaneAuth.extractBearerToken("BEARER   abc123  "), "uppercase with spaces");
        assertNull(ControlPlaneAuth.extractBearerToken(null), "null header");
        assertNull(ControlPlaneAuth.extractBearerToken(""), "empty header");
        assertNull(ControlPlaneAuth.extractBearerToken("Bearer "), "blank token");
        assertNull(ControlPlaneAuth.extractBearerToken("Bearer   "), "whitespace token");
        assertNull(ControlPlaneAuth.extractBearerToken("Basic abc123"), "wrong scheme");
        assertNull(ControlPlaneAuth.extractBearerToken("abc123"), "missing scheme");

        assertTrue(ControlPlaneAuth.constantTimeEquals("secret", "secret"), "equal strings");
        assertTrue(!ControlPlaneAuth.constantTimeEquals("secret", "secreT"), "case mismatch");
        assertTrue(!ControlPlaneAuth.constantTimeEquals("secret", "secret2"), "length mismatch");
        assertTrue(!ControlPlaneAuth.constantTimeEquals(null, "secret"), "null lhs");
        assertTrue(!ControlPlaneAuth.constantTimeEquals("secret", null), "null rhs");
    }

    private static void testHttpBearerAuth() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator, "127.0.0.1", 0, new AuthConfig(BEARER_TOKEN, HMAC_KEY));
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            HttpResponse<String> health = client.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/health")).GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, health.statusCode(), "health stays unauthenticated");

            HttpResponse<String> missing = client.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/workers")).GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(401, missing.statusCode(), "missing token returns 401");
            assertEquals("{\"error\":\"unauthorized\"}", missing.body(), "401 json body");

            HttpResponse<String> wrong = client.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/workers"))
                            .header("Authorization", "Bearer wrong-token")
                            .GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(401, wrong.statusCode(), "wrong token returns 401");

            HttpResponse<String> ok = client.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/workers"))
                            .header("Authorization", "Bearer " + BEARER_TOKEN)
                            .GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, ok.statusCode(), "valid token returns 200");
        } finally {
            server.stop();
        }
    }

    private static void testSweepStaleWorkersEndpoint() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        Instant now = Instant.now();
        orchestrator.registerWorker(new WorkerSnapshot(
                "w-stale", WorkerState.AVAILABLE,
                8L * GIB, 1L * GIB, 32L * GIB, 24L * GIB,
                0, 2, "127.0.0.1", 5001, now.minusSeconds(30)));
        orchestrator.registerWorker(new WorkerSnapshot(
                "w-fresh", WorkerState.AVAILABLE,
                8L * GIB, 1L * GIB, 32L * GIB, 24L * GIB,
                0, 2, "127.0.0.1", 5002, now));

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            HttpResponse<String> resp = client.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/workers/sweep-stale"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString("{\"maxAgeMs\":15000}", StandardCharsets.UTF_8))
                            .build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, resp.statusCode(), "sweep-stale status");
            assertContains(resp.body(), "\"staleWorkers\":[\"w-stale\"]", "stale worker listed");
            assertContains(resp.body(), "\"count\":1", "stale count is 1");

            WorkerState staleState = workerState(orchestrator, "w-stale");
            WorkerState freshState = workerState(orchestrator, "w-fresh");
            assertEquals(WorkerState.DISCONNECTED, staleState, "w-stale disconnected");
            assertEquals(WorkerState.AVAILABLE, freshState, "w-fresh remains available");
        } finally {
            server.stop();
        }
    }

    private static void testListSessionsEndpoint() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        Instant now = Instant.now();
        for (int i = 1; i <= 2; i++) {
            orchestrator.registerWorker(new WorkerSnapshot(
                    "w-" + i, WorkerState.AVAILABLE,
                    16L * GIB, 1L * GIB, 32L * GIB, 24L * GIB,
                    0, 4, "127.0.0.1", 5000 + i, now));
        }

        var active = orchestrator.submitJob(
                "llama3-8b", "Active prompt", 32,
                8L * GIB, 256L * 1024L * 1024L, 512L * 1024L * 1024L,
                SamplingConfig.greedyDefault(), new StopConfig(List.of(2), 64, List.of()));
        var completed = orchestrator.submitJob(
                "llama3-8b", "Done prompt", 32,
                8L * GIB, 256L * 1024L * 1024L, 512L * 1024L * 1024L,
                SamplingConfig.greedyDefault(), new StopConfig(List.of(2), 64, List.of()));
        orchestrator.recordTokenEvent(
                completed.sessionId(),
                new TokenEvent(0, 2, true, FinishReason.EOS_TOKEN, Instant.now()),
                "done");

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            HttpResponse<String> resp = client.send(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/sessions")).GET().build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, resp.statusCode(), "GET /api/v1/sessions status");
            assertContains(resp.body(), "\"sessions\":[", "sessions array present");
            assertContains(resp.body(), active.sessionId(), "active session present");
            assertContains(resp.body(), "\"sessionState\":\"PREFILLING\"", "active session state");
            assertContains(resp.body(), completed.sessionId(), "completed session present");
            assertContains(resp.body(), "\"sessionState\":\"COMPLETED\"", "completed session state");
        } finally {
            server.stop();
        }
    }

    private static void testSignManifestEndpoint() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();

        CoordinatorHttpServer configured = new CoordinatorHttpServer(
                orchestrator, "127.0.0.1", 0, new AuthConfig(null, HMAC_KEY));
        configured.start();
        String configuredUrl = "http://127.0.0.1:" + configured.boundPort();

        CoordinatorHttpServer unconfigured = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        unconfigured.start();
        String unconfiguredUrl = "http://127.0.0.1:" + unconfigured.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            String rawJson = "{\"modelId\":\"llama3-8b\",\"shards\":2}";
            String expectedRawHex = ControlPlaneAuth.hmacSha256Hex(
                    HMAC_KEY.getBytes(StandardCharsets.UTF_8),
                    rawJson.getBytes(StandardCharsets.UTF_8));
            HttpResponse<String> rawResp = client.send(
                    HttpRequest.newBuilder(URI.create(configuredUrl + "/api/v1/manifests/sign"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(rawJson, StandardCharsets.UTF_8))
                            .build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, rawResp.statusCode(), "sign raw JSON status");
            assertContains(rawResp.body(), "\"hmacSha256\":\"" + expectedRawHex + "\"", "raw JSON HMAC matches");
            assertContains(rawResp.body(), "\"algorithm\":\"HMAC-SHA256\"", "algorithm field");

            String manifestText = "model=llama3-8b;v=1.0.0";
            String wrappedJson = "{\"manifest\":\"" + manifestText + "\"}";
            String expectedWrappedHex = ControlPlaneAuth.hmacSha256Hex(
                    HMAC_KEY.getBytes(StandardCharsets.UTF_8),
                    manifestText.getBytes(StandardCharsets.UTF_8));
            HttpResponse<String> wrappedResp = client.send(
                    HttpRequest.newBuilder(URI.create(configuredUrl + "/api/v1/manifests/sign"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(wrappedJson, StandardCharsets.UTF_8))
                            .build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(200, wrappedResp.statusCode(), "sign wrapped manifest status");
            assertContains(wrappedResp.body(), "\"hmacSha256\":\"" + expectedWrappedHex + "\"", "wrapped manifest HMAC matches");

            HttpResponse<String> disabledResp = client.send(
                    HttpRequest.newBuilder(URI.create(unconfiguredUrl + "/api/v1/manifests/sign"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString(rawJson, StandardCharsets.UTF_8))
                            .build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            assertEquals(503, disabledResp.statusCode(), "unconfigured signing returns 503");
        } finally {
            configured.stop();
            unconfigured.stop();
        }
    }

    private static WorkerState workerState(JobOrchestrator orchestrator, String workerId) {
        return orchestrator.listWorkers().stream()
                .filter(w -> w.workerId().equals(workerId))
                .findFirst()
                .orElseThrow()
                .state();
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
            System.out.println("  [FAIL] " + name + " -> " + ex.getMessage());
        }
    }

    private static void assertEquals(Object expected, Object actual, String message) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(message + ": expected <" + expected + "> but got <" + actual + ">");
        }
    }

    private static void assertTrue(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message + ": expected true");
        }
    }

    private static void assertNull(Object actual, String message) {
        if (actual != null) {
            throw new AssertionError(message + ": expected null but got <" + actual + ">");
        }
    }

    private static void assertContains(String haystack, String needle, String message) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(message + ": expected <" + haystack + "> to contain <" + needle + ">");
        }
    }
}
