package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.EnrollmentTokenResult;
import com.gpumesh.control.NodeManager.EnrollmentTokenView;
import com.gpumesh.control.NodeManager.NodeCapabilities;
import com.gpumesh.control.NodeManager.NodeState;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.NodeManager.ProtocolVersions;
import com.gpumesh.control.NodeManager.ResourceSnapshot;
import com.gpumesh.control.NodeManager.WorkerStatus;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.WorkerMetrics;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.model.ModelCatalogRegistry;
import com.gpumesh.security.ClusterCertificateAuthority;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.security.KeyPair;
import java.security.cert.X509Certificate;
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
            run("Node enrollment-tokens -> enroll with CSR -> revoke lifecycle",
                    () -> testNodeEnrollmentAndRevokeHttp(client, baseUrl, server));
            run("Session messages Idempotency-Key (400, 202, replay) and Last-Event-ID SSE resume",
                    () -> testSessionMessagesAndStreamResume(client, baseUrl, server));
            run("v2 sessions create, get, list, validation, and DELETE eviction",
                    () -> testCreateListGetDeleteSessions(client, baseUrl));
            run("Cluster status, topology, metrics, and capabilities endpoints",
                    () -> testClusterEndpoints(client, baseUrl, server));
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

    private static void testNodeEnrollmentAndRevokeHttp(
            HttpClient client,
            String baseUrl,
            CoordinatorHttpServer server
    ) throws Exception {
        HttpResponse<String> tokenResp = post(
                client,
                baseUrl + "/api/v1/nodes/enrollment-tokens",
                "{\"createdBy\":\"admin-cert\",\"ttlSeconds\":900}");
        assertEquals(201, tokenResp.statusCode(), "POST /api/v1/nodes/enrollment-tokens");
        String joinToken = extractJsonString(tokenResp.body(), "token");
        String caFingerprint = extractJsonString(tokenResp.body(), "caFingerprintSha256");
        assertTrue(joinToken != null && !joinToken.isBlank(), "join token present");
        assertEquals(server.clusterCa().caFingerprintSha256(), caFingerprint, "caFingerprintSha256 matches server CA");

        KeyPair nodeKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String csrPem = ClusterCertificateAuthority.createPkcs10Csr(nodeKeys, "gpu-enrolled-1", null);
        String enrollBody = "{"
                + "\"token\":\"" + escapeJson(joinToken) + "\","
                + "\"csrPem\":\"" + escapeJson(csrPem) + "\","
                + "\"nodeName\":\"gpu-enrolled-1\","
                + "\"platform\":\"windows-x86_64\""
                + "}";

        HttpResponse<String> enrollResp = post(client, baseUrl + "/api/v1/nodes/enroll", enrollBody);
        assertEquals(200, enrollResp.statusCode(), "POST /api/v1/nodes/enroll");
        String nodeId = extractJsonString(enrollResp.body(), "nodeId");
        String certPem = extractJsonString(enrollResp.body(), "certificatePem");
        String caCertPem = extractJsonString(enrollResp.body(), "caCertificatePem");
        assertTrue(nodeId != null && !nodeId.isBlank(), "enrolled nodeId present");
        assertContains(enrollResp.body(), "\"expiresAtUtc\":\"", "expiresAtUtc present");
        X509Certificate parsedCert = ClusterCertificateAuthority.parseCertificatePem(certPem);
        parsedCert.verify(server.clusterCa().caCertificate().getPublicKey());
        assertEquals(server.clusterCa().caCertificatePem().trim(), caCertPem.trim(), "caCertificatePem matches");
        assertTrue(server.nodeManager().getNode(nodeId).isPresent(), "enrolled node registered in NodeManager");

        // Reusing single-use token returns 403
        HttpResponse<String> reuseResp = post(client, baseUrl + "/api/v1/nodes/enroll", enrollBody);
        assertEquals(403, reuseResp.statusCode(), "reused enrollment token returns 403");

        // Unknown token returns 401
        String badTokenBody = "{"
                + "\"token\":\"bogus-token-value\","
                + "\"csrPem\":\"" + escapeJson(csrPem) + "\","
                + "\"nodeName\":\"gpu-enrolled-bad\","
                + "\"platform\":\"linux-x86_64\""
                + "}";
        HttpResponse<String> badResp = post(client, baseUrl + "/api/v1/nodes/enroll", badTokenBody);
        assertEquals(401, badResp.statusCode(), "invalid enrollment token returns 401");

        // Revoke via HTTP revokes in both NodeManager and NodeEnrollmentService
        HttpResponse<String> revokeResp = post(client, baseUrl + "/api/v1/nodes/" + nodeId + "/revoke", "{}");
        assertEquals(200, revokeResp.statusCode(), "POST /api/v1/nodes/{id}/revoke");
        assertContains(revokeResp.body(), "\"certificateRevoked\":true", "NodeManager certificateRevoked");
        assertTrue(server.nodeEnrollmentService().isNodeRevoked(nodeId), "NodeEnrollmentService node revoked");
    }

    private static void testSessionMessagesAndStreamResume(
            HttpClient client,
            String baseUrl,
            CoordinatorHttpServer server
    ) throws Exception {
        String sessionId = "sess-v2-msg-1";
        String msgUrl = baseUrl + "/api/v1/sessions/" + sessionId + "/messages";

        // Missing Idempotency-Key -> 400
        HttpResponse<String> missingKeyResp = post(client, msgUrl, "{\"prompt\":\"hello\"}");
        assertEquals(400, missingKeyResp.statusCode(), "missing Idempotency-Key returns 400");

        // Valid request -> 202 ACCEPTED
        HttpRequest req1 = HttpRequest.newBuilder(URI.create(msgUrl))
                .header("Content-Type", "application/json")
                .header("Idempotency-Key", "idem-key-1")
                .POST(HttpRequest.BodyPublishers.ofString("{\"prompt\":\"hello world\"}", StandardCharsets.UTF_8))
                .timeout(Duration.ofSeconds(5))
                .build();
        HttpResponse<String> resp1 = client.send(req1, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        assertEquals(202, resp1.statusCode(), "POST /messages returns 202");
        assertContains(resp1.body(), "\"status\":\"ACCEPTED\"", "status ACCEPTED");
        assertContains(resp1.body(), "\"sessionId\":\"" + sessionId + "\"", "sessionId matches");
        String turnId1 = extractJsonString(resp1.body(), "turnId");
        assertTrue(turnId1 != null && !turnId1.isBlank(), "turnId present");

        // Idempotent replay with same Idempotency-Key returns identical turnId and 202
        HttpResponse<String> resp2 = client.send(req1, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        assertEquals(202, resp2.statusCode(), "idempotent replay returns 202");
        assertEquals(turnId1, extractJsonString(resp2.body(), "turnId"), "idempotent replay returns same turnId");

        // Publish tokens via TokenCommitManager and verify Last-Event-ID SSE replay & RESUME_GAP
        TokenCommitManager tcm = server.tokenCommitManager();
        tcm.onTokenEvent(sessionId, turnId1, 1L, 1L, 10, FinishReason.UNSPECIFIED);
        tcm.releaseToken(sessionId, 1L, "Hello");
        tcm.onTokenEvent(sessionId, turnId1, 1L, 2L, 11, FinishReason.EOS_TOKEN);
        tcm.releaseToken(sessionId, 2L, "!");

        HttpRequest replayReq = HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/sessions/" + sessionId + "/stream"))
                .header("Last-Event-ID", sessionId + ":1")
                .GET()
                .timeout(Duration.ofSeconds(5))
                .build();
        HttpResponse<String> replayResp = client.send(replayReq, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        assertEquals(200, replayResp.statusCode(), "SSE replay returns 200");
        assertContains(replayResp.body(), "id: " + sessionId + ":2", "replays event > 1");
        assertContains(replayResp.body(), "\"text\":\"!\"", "replays token 2 text");
        assertTrue(!replayResp.body().contains("id: " + sessionId + ":1"), "does not replay already-seen event 1");

        // Last-Event-ID ahead of lastReleased triggers event: reset (RESUME_GAP)
        HttpRequest gapReq = HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/sessions/" + sessionId + "/stream"))
                .header("Last-Event-ID", sessionId + ":99")
                .GET()
                .timeout(Duration.ofSeconds(5))
                .build();
        HttpResponse<String> gapResp = client.send(gapReq, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
        assertEquals(200, gapResp.statusCode(), "SSE gap returns 200");
        assertContains(gapResp.body(), "event: reset", "emits event: reset");
        assertContains(gapResp.body(), "\"reason\":\"RESUME_GAP\"", "emits RESUME_GAP reason");
    }

    private static void testCreateListGetDeleteSessions(
            HttpClient client,
            String baseUrl
    ) throws Exception {
        // Validation errors -> 400
        HttpResponse<String> blankModel = post(client, baseUrl + "/api/v1/sessions", "{\"modelId\":\"  \"}");
        assertEquals(400, blankModel.statusCode(), "blank modelId returns 400");

        HttpResponse<String> badCtx = post(client, baseUrl + "/api/v1/sessions",
                "{\"modelId\":\"llama-3-8b-q4\",\"nCtx\":0}");
        assertEquals(400, badCtx.statusCode(), "nCtx <= 0 returns 400");

        // Create session -> 201
        HttpResponse<String> createResp = post(client, baseUrl + "/api/v1/sessions",
                "{\"modelId\":\"llama-3-8b-q4\",\"nCtx\":8192,"
                        + "\"samplingConfig\":{\"temperature\":0.2,\"greedy\":false},"
                        + "\"stopConfig\":{\"maxTokens\":64,\"eosTokenIds\":[2]}}");
        assertEquals(201, createResp.statusCode(), "POST /api/v1/sessions returns 201");
        String sessionId = extractJsonString(createResp.body(), "sessionId");
        assertTrue(sessionId != null && sessionId.startsWith("sess-"), "created sessionId");
        assertContains(createResp.body(), "\"modelId\":\"llama-3-8b-q4\"", "created modelId");
        assertContains(createResp.body(), "\"nCtx\":8192", "created nCtx");
        assertContains(createResp.body(), "\"state\":\"CREATED\"", "created state");
        assertContains(createResp.body(), "\"sessionState\":\"CREATED\"", "created sessionState");

        // GET /api/v1/sessions/{id} before any turn is dispatched -> 200 CREATED
        HttpResponse<String> getResp = get(client, baseUrl + "/api/v1/sessions/" + sessionId);
        assertEquals(200, getResp.statusCode(), "GET /api/v1/sessions/{id} returns 200");
        assertContains(getResp.body(), "\"sessionId\":\"" + sessionId + "\"", "summary sessionId");
        assertContains(getResp.body(), "\"sessionState\":\"CREATED\"", "summary CREATED state");
        assertContains(getResp.body(), "\"nCtx\":8192", "summary nCtx");

        // GET /api/v1/sessions includes newly created v2 session
        HttpResponse<String> listResp = get(client, baseUrl + "/api/v1/sessions");
        assertEquals(200, listResp.statusCode(), "GET /api/v1/sessions returns 200");
        assertContains(listResp.body(), "\"sessionId\":\"" + sessionId + "\"", "list includes v2 session");

        // DELETE /api/v1/sessions/{id} -> 200 EVICTED
        HttpResponse<String> deleteResp = delete(client, baseUrl + "/api/v1/sessions/" + sessionId);
        assertEquals(200, deleteResp.statusCode(), "DELETE /api/v1/sessions/{id} returns 200");
        assertContains(deleteResp.body(), "\"sessionId\":\"" + sessionId + "\"", "deleted sessionId");
        assertContains(deleteResp.body(), "\"state\":\"EVICTED\"", "deleted state EVICTED");
        assertContains(deleteResp.body(), "\"sessionState\":\"EVICTED\"", "deleted sessionState EVICTED");

        // Subsequent GET & DELETE -> 404
        HttpResponse<String> getAfterDelete = get(client, baseUrl + "/api/v1/sessions/" + sessionId);
        assertEquals(404, getAfterDelete.statusCode(), "GET after DELETE returns 404");

        HttpResponse<String> deleteMissing = delete(client, baseUrl + "/api/v1/sessions/does-not-exist");
        assertEquals(404, deleteMissing.statusCode(), "DELETE unknown session returns 404");
    }

    private static void testClusterEndpoints(
            HttpClient client,
            String baseUrl,
            CoordinatorHttpServer server
    ) throws Exception {
        NodeManager nm = server.nodeManager();
        JobOrchestrator orch = server.orchestrator();
        long gib = 1024L * 1024L * 1024L;
        Instant now = Instant.now();

        NodeCapabilities caps1 = new NodeCapabilities(
                "windows", "x86_64", 16, 32L * gib, 24L * gib,
                "NVIDIA RTX 4090", "NVIDIA", "CUDA",
                24L * gib, 20L * gib, 10_000_000_000L, 100L * gib, 80L * gib,
                List.of("F16", "Q4_K_M"), 4);
        ProtocolVersions vers1 = new ProtocolVersions("2.1.0", "0.1.0", "892a853fd8", 1, 1, 2);
        nm.registerNode("cluster-node-1", "win-gpu-1", "windows-x86_64", caps1, vers1, List.of(), now);
        nm.recordHeartbeat("cluster-node-1", 1L,
                new ResourceSnapshot(25.0, 8L * gib, 60.0, 4L * gib, 55.0, 1024L, 2048L),
                List.of(new WorkerStatus("cw-1", "pipe-1", 1L, 1, 0, 512L * 1024L * 1024L, 0, false)),
                now);

        nm.registerNode("cluster-node-2", "linux-gpu-2", "linux-x86_64", null, vers1, List.of(), now);
        nm.drainNode("cluster-node-2", 60, false, now);

        orch.registerWorker(new WorkerSnapshot(
                "cw-1", WorkerState.AVAILABLE, 24L * gib, 4L * gib, 32L * gib, 24L * gib,
                0, 4, "127.0.0.1", 5101, now), "CUDA");
        orch.recordHeartbeat("cw-1", WorkerState.AVAILABLE, new WorkerMetrics(
                "cw-1", 30.0, 8L * gib, 70.0, 24L * gib, 4L * gib,
                5000L, 9000L, 42.5, 1, now));

        var job = orch.submitJob(
                "llama-3-8b-q4", "Cluster topology check", 32,
                8L * gib, 256L * 1024L * 1024L, 512L * 1024L * 1024L,
                SamplingConfig.greedyDefault(), new StopConfig(List.of(2), 32, List.of()));

        HttpResponse<String> statusResp = get(client, baseUrl + "/api/v1/cluster/status");
        assertEquals(200, statusResp.statusCode(), "GET /api/v1/cluster/status");
        assertContains(statusResp.body(), "\"status\":\"ok\"", "cluster status ok");
        assertContains(statusResp.body(), "\"nodeCountsByState\":{", "nodeCountsByState present");
        assertContains(statusResp.body(), "\"READY\":", "READY count present");
        assertContains(statusResp.body(), "\"DRAINING\":", "DRAINING count present");
        assertContains(statusResp.body(), "\"totalWorkers\":1", "totalWorkers=1");
        assertContains(statusResp.body(), "\"registeredModels\":1", "registeredModels=1");
        assertContains(statusResp.body(), "\"activeSessions\":", "activeSessions present");

        HttpResponse<String> topoResp = get(client, baseUrl + "/api/v1/cluster/topology");
        assertEquals(200, topoResp.statusCode(), "GET /api/v1/cluster/topology");
        assertContains(topoResp.body(), "\"nodeId\":\"cluster-node-1\"", "topology node-1");
        assertContains(topoResp.body(), "\"schedulable\":true", "topology node-1 schedulable");
        assertContains(topoResp.body(), "\"workerId\":\"cw-1\"", "topology worker cw-1");
        assertContains(topoResp.body(), "\"sessionId\":\"" + job.sessionId() + "\"", "topology active pipeline");

        HttpResponse<String> metricsResp = get(client, baseUrl + "/api/v1/cluster/metrics");
        assertEquals(200, metricsResp.statusCode(), "GET /api/v1/cluster/metrics");
        assertContains(metricsResp.body(), "\"totalVramBytes\":" + (24L * gib), "metrics totalVramBytes");
        assertContains(metricsResp.body(), "\"usedVramBytes\":" + (4L * gib), "metrics usedVramBytes");
        assertContains(metricsResp.body(), "\"averageGpuUtilizationPct\":70.0", "metrics avgGpu");
        assertContains(metricsResp.body(), "\"averageCpuUtilizationPct\":30.0", "metrics avgCpu");
        assertContains(metricsResp.body(), "\"aggregateNetworkTxBps\":5000", "metrics aggTx");
        assertContains(metricsResp.body(), "\"aggregateNetworkRxBps\":9000", "metrics aggRx");
        assertContains(metricsResp.body(), "\"totalThroughputTokensPerSec\":42.5", "metrics throughput");

        HttpResponse<String> capsResp = get(client, baseUrl + "/api/v1/cluster/capabilities");
        assertEquals(200, capsResp.statusCode(), "GET /api/v1/cluster/capabilities");
        assertContains(capsResp.body(), "\"gpuName\":\"NVIDIA RTX 4090\"", "capabilities gpuName");
        assertContains(capsResp.body(), "\"computeBackend\":\"CUDA\"", "capabilities computeBackend");
        assertContains(capsResp.body(), "\"workerId\":\"cw-1\"", "capabilities worker cw-1");

        HttpResponse<String> badMethod = post(client, baseUrl + "/api/v1/cluster/status", "{}");
        assertEquals(405, badMethod.statusCode(), "POST /api/v1/cluster/status returns 405");
    }

    private static String extractJsonString(String json, String key) {
        String marker = "\"" + key + "\":\"";
        int start = json.indexOf(marker);
        if (start < 0) {
            return null;
        }
        start += marker.length();
        StringBuilder sb = new StringBuilder();
        boolean escaped = false;
        for (int i = start; i < json.length(); i++) {
            char c = json.charAt(i);
            if (escaped) {
                switch (c) {
                    case 'n' -> sb.append('\n');
                    case 'r' -> sb.append('\r');
                    case 't' -> sb.append('\t');
                    case '"' -> sb.append('"');
                    case '\\' -> sb.append('\\');
                    default -> sb.append(c);
                }
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                return sb.toString();
            } else {
                sb.append(c);
            }
        }
        return null;
    }

    private static String escapeJson(String s) {
        return s.replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\r", "\\r")
                .replace("\n", "\\n");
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

    private static HttpResponse<String> delete(HttpClient client, String url) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .DELETE()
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
