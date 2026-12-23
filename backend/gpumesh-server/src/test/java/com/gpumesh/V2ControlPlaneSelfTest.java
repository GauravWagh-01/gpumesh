package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.EnrollmentTokenResult;
import com.gpumesh.control.NodeManager.EnrollmentTokenView;
import com.gpumesh.control.NodeManager.NodeState;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.model.ModelCatalogRegistry;

import java.io.IOException;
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
 * Standalone Java 25 self-test for the GPUmesh v2.1 (v2-M1) control plane:
 * ModelCatalogRegistry, NodeManager, and v2 HTTP endpoints in CoordinatorHttpServer.
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class V2ControlPlaneSelfTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws IOException {
        System.out.println("=== GPUmesh v2 Control Plane Self-Test (Java " + System.getProperty("java.version") + ") ===");

        JobOrchestrator orchestrator = new JobOrchestrator();
        ModelCatalogRegistry modelCatalog = new ModelCatalogRegistry();
        NodeManager nodeManager = new NodeManager();
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator,
                "127.0.0.1",
                0,
                null,
                modelCatalog,
                nodeManager);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build()) {

            run("Model catalog register, list, get, and 404 via HTTP",
                    () -> testModelCatalogHttp(client, baseUrl, modelCatalog));
            run("Enrollment token SHA-256 hashing, single-use, and expiry",
                    () -> testEnrollmentTokens(client, baseUrl, nodeManager));
            run("Node state machine: OFFLINE->READY, 6s->UNHEALTHY, 3x heartbeat->READY, 30s->OFFLINE",
                    () -> testNodeStateMachine(nodeManager));
            run("Node admin HTTP endpoints: list, get, 404, drain (202), resume, revoke",
                    () -> testNodeAdminHttp(client, baseUrl, nodeManager));
        } finally {
            server.stop();
        }

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testModelCatalogHttp(
            HttpClient client,
            String baseUrl,
            ModelCatalogRegistry catalog
    ) throws Exception {
        HttpResponse<String> emptyResp = get(client, baseUrl + "/api/v1/models");
        assertEquals(200, emptyResp.statusCode(), "initial GET /api/v1/models");
        assertContains(emptyResp.body(), "\"models\":[]", "empty models array");

        String registerPayload = "{"
                + "\"modelId\":\"llama-3-8b-q4\","
                + "\"architecture\":\"llama\","
                + "\"version\":\"1.0.0\","
                + "\"totalLayers\":32,"
                + "\"tiedEmbeddings\":false,"
                + "\"sizeBytes\":4831838208,"
                + "\"manifestSha256\":\"abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789\","
                + "\"runtimeMode\":\"V2_DAEMON\""
                + "}";
        HttpResponse<String> postResp = post(client, baseUrl + "/api/v1/models", registerPayload);
        assertEquals(201, postResp.statusCode(), "POST /api/v1/models");
        assertContains(postResp.body(), "\"modelId\":\"llama-3-8b-q4\"", "registered modelId");
        assertContains(postResp.body(), "\"totalLayers\":32", "registered totalLayers");
        assertEquals(1, catalog.size(), "catalog size after register");

        HttpResponse<String> listResp = get(client, baseUrl + "/api/v1/models");
        assertEquals(200, listResp.statusCode(), "GET /api/v1/models");
        assertContains(listResp.body(), "\"modelId\":\"llama-3-8b-q4\"", "listed modelId");

        HttpResponse<String> getResp = get(client, baseUrl + "/api/v1/models/llama-3-8b-q4");
        assertEquals(200, getResp.statusCode(), "GET /api/v1/models/{id}");
        assertContains(getResp.body(), "\"architecture\":\"llama\"", "fetched architecture");

        HttpResponse<String> missingResp = get(client, baseUrl + "/api/v1/models/does-not-exist");
        assertEquals(404, missingResp.statusCode(), "GET /api/v1/models/does-not-exist");
    }

    private static void testEnrollmentTokens(
            HttpClient client,
            String baseUrl,
            NodeManager nodeManager
    ) throws Exception {
        Instant t0 = Instant.parse("2026-01-01T00:00:00Z");
        EnrollmentTokenResult issued = nodeManager.createEnrollmentToken("admin-1", Duration.ofMinutes(15), t0);
        assertTrue(!issued.rawSecret().isBlank(), "rawSecret must not be blank");
        assertEquals(NodeManager.sha256Hex(issued.rawSecret()), issued.tokenHashSha256(), "SHA-256 hash matches rawSecret");
        assertTrue(!issued.rawSecret().equals(issued.tokenHashSha256()), "stored hash differs from rawSecret");

        EnrollmentTokenView stored = nodeManager.getEnrollmentToken(issued.tokenId()).orElseThrow();
        assertEquals(issued.tokenHashSha256(), stored.tokenHashSha256(), "stored token hash");
        assertTrue(!stored.used(), "new token is unused");

        NodeView enrolled = nodeManager.consumeEnrollmentToken(
                issued.rawSecret(),
                "node-enroll-1",
                "gpu-box-1",
                "windows-x86_64",
                t0.plusSeconds(30));
        assertEquals(NodeState.OFFLINE, enrolled.state(), "enrolled node starts OFFLINE");

        boolean secondUseFailed = false;
        try {
            nodeManager.consumeEnrollmentToken(
                    issued.rawSecret(),
                    "node-enroll-2",
                    "gpu-box-2",
                    "linux-x86_64",
                    t0.plusSeconds(40));
        } catch (IllegalStateException expected) {
            secondUseFailed = true;
        }
        assertTrue(secondUseFailed, "single-use token rejects second consumption");

        EnrollmentTokenResult expiring = nodeManager.createEnrollmentToken("admin-1", Duration.ofSeconds(10), t0);
        boolean expiredFailed = false;
        try {
            nodeManager.consumeEnrollmentToken(
                    expiring.rawSecret(),
                    "node-expired",
                    "gpu-box-3",
                    "linux-x86_64",
                    t0.plusSeconds(11));
        } catch (IllegalStateException expected) {
            expiredFailed = true;
        }
        assertTrue(expiredFailed, "expired token is rejected");

        boolean invalidFailed = false;
        try {
            nodeManager.consumeEnrollmentToken(
                    "not-a-valid-secret",
                    "node-bad",
                    "gpu-box-4",
                    "linux-x86_64",
                    t0);
        } catch (IllegalArgumentException expected) {
            invalidFailed = true;
        }
        assertTrue(invalidFailed, "unknown secret is rejected");

        HttpResponse<String> httpTokenResp = post(
                client,
                baseUrl + "/api/v1/nodes/enrollment-tokens",
                "{\"createdBy\":\"ops-admin\",\"ttlSeconds\":900}");
        assertEquals(201, httpTokenResp.statusCode(), "POST /api/v1/nodes/enrollment-tokens");
        assertContains(httpTokenResp.body(), "\"tokenId\":\"", "response includes tokenId");
        assertContains(httpTokenResp.body(), "\"secret\":\"", "response includes one-time secret");
    }

    private static void testNodeStateMachine(NodeManager nodeManager) {
        Instant t0 = Instant.parse("2026-01-01T01:00:00Z");
        EnrollmentTokenResult token = nodeManager.createEnrollmentToken("admin", null, t0);
        NodeView enrolled = nodeManager.consumeEnrollmentToken(
                token.rawSecret(), "node-sm-1", "sm-host", "linux-x86_64", t0);
        assertEquals(NodeState.OFFLINE, enrolled.state(), "initial state OFFLINE");

        NodeView ready = nodeManager.registerNode("node-sm-1", t0.plusSeconds(1));
        assertEquals(NodeState.READY, ready.state(), "OFFLINE -> READY on register");
        assertEquals(0, ready.consecutiveGoodHeartbeats(), "reset consecutiveGoodHeartbeats on register");

        // > 6s silence -> UNHEALTHY
        List<String> unhealthySweep = nodeManager.sweepNodeHealth(t0.plusSeconds(8));
        assertTrue(unhealthySweep.contains("node-sm-1"), "sweep marks node-sm-1 UNHEALTHY after >6s");
        assertEquals(NodeState.UNHEALTHY, nodeManager.getNode("node-sm-1").orElseThrow().state(), "state is UNHEALTHY");

        // Anti-flapping: requires 3 consecutive good heartbeats to return to READY
        NodeView hb1 = nodeManager.recordHeartbeat("node-sm-1", t0.plusSeconds(10));
        assertEquals(NodeState.UNHEALTHY, hb1.state(), "1st heartbeat keeps UNHEALTHY");
        assertEquals(1, hb1.consecutiveGoodHeartbeats(), "1st heartbeat count");

        NodeView hb2 = nodeManager.recordHeartbeat("node-sm-1", t0.plusSeconds(12));
        assertEquals(NodeState.UNHEALTHY, hb2.state(), "2nd heartbeat keeps UNHEALTHY");
        assertEquals(2, hb2.consecutiveGoodHeartbeats(), "2nd heartbeat count");

        NodeView hb3 = nodeManager.recordHeartbeat("node-sm-1", t0.plusSeconds(14));
        assertEquals(NodeState.READY, hb3.state(), "3rd consecutive heartbeat restores READY");
        assertEquals(0, hb3.consecutiveGoodHeartbeats(), "consecutiveGoodHeartbeats reset on READY");

        // > 30s silence -> OFFLINE
        List<String> offlineSweep = nodeManager.sweepNodeHealth(t0.plusSeconds(45));
        assertTrue(offlineSweep.contains("node-sm-1"), "sweep marks node-sm-1 OFFLINE after >30s");
        assertEquals(NodeState.OFFLINE, nodeManager.getNode("node-sm-1").orElseThrow().state(), "state is OFFLINE");
    }

    private static void testNodeAdminHttp(
            HttpClient client,
            String baseUrl,
            NodeManager nodeManager
    ) throws Exception {
        Instant t0 = Instant.parse("2026-01-01T02:00:00Z");
        EnrollmentTokenResult token = nodeManager.createEnrollmentToken("admin", Duration.ofMinutes(15), t0);
        nodeManager.consumeEnrollmentToken(token.rawSecret(), "node-http-1", "http-host", "windows-x86_64", t0);
        nodeManager.registerNode("node-http-1", t0.plusSeconds(1));

        HttpResponse<String> listResp = get(client, baseUrl + "/api/v1/nodes");
        assertEquals(200, listResp.statusCode(), "GET /api/v1/nodes");
        assertContains(listResp.body(), "\"nodeId\":\"node-http-1\"", "listed nodeId");

        HttpResponse<String> getResp = get(client, baseUrl + "/api/v1/nodes/node-http-1");
        assertEquals(200, getResp.statusCode(), "GET /api/v1/nodes/{id}");
        assertContains(getResp.body(), "\"state\":\"READY\"", "node state READY");

        HttpResponse<String> missingResp = get(client, baseUrl + "/api/v1/nodes/unknown-node");
        assertEquals(404, missingResp.statusCode(), "GET /api/v1/nodes/unknown-node");

        HttpResponse<String> drainResp = post(
                client,
                baseUrl + "/api/v1/nodes/node-http-1/drain",
                "{\"deadlineSeconds\":45,\"force\":true}");
        assertEquals(202, drainResp.statusCode(), "POST /api/v1/nodes/{id}/drain returns 202");
        assertContains(drainResp.body(), "\"state\":\"DRAINING\"", "node state DRAINING");
        assertContains(drainResp.body(), "\"drainDeadlineSeconds\":45", "drain deadline");

        HttpResponse<String> resumeResp = post(client, baseUrl + "/api/v1/nodes/node-http-1/resume", "{}");
        assertEquals(200, resumeResp.statusCode(), "POST /api/v1/nodes/{id}/resume");
        assertContains(resumeResp.body(), "\"state\":\"READY\"", "node state READY after resume");

        HttpResponse<String> revokeResp = post(client, baseUrl + "/api/v1/nodes/node-http-1/revoke", "{}");
        assertEquals(200, revokeResp.statusCode(), "POST /api/v1/nodes/{id}/revoke");
        assertContains(revokeResp.body(), "\"state\":\"OFFLINE\"", "node state OFFLINE after revoke");
        assertContains(revokeResp.body(), "\"certificateRevoked\":true", "certificateRevoked flag true");

        HttpResponse<String> resumeRevokedResp = post(client, baseUrl + "/api/v1/nodes/node-http-1/resume", "{}");
        assertEquals(409, resumeRevokedResp.statusCode(), "resume on revoked node returns 409");
    }

    private static HttpResponse<String> get(HttpClient client, String url) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .GET()
                .timeout(Duration.ofSeconds(5))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> post(HttpClient client, String url, String json) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json, StandardCharsets.UTF_8))
                .timeout(Duration.ofSeconds(5))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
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

    private static void assertContains(String haystack, String needle, String message) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(message + " (missing '" + needle + "' in: " + haystack + ")");
        }
    }
}
