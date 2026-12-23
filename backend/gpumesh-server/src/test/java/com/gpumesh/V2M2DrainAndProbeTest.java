package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.LinkProbeMetric;
import com.gpumesh.control.NodeManager.NodeState;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.PipelineState;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.ModelCatalogRegistry;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.ControlPlaneAuth.AuthConfig;

import java.io.IOException;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.security.KeyPair;
import java.time.Duration;
import java.util.List;
import java.util.Objects;

/**
 * Standalone Java 25 self-test for v2-M2: Node Drain + Pipeline Draining,
 * Certificate Rotation + Revocation, and Peer Link Probe Matrix.
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class V2M2DrainAndProbeTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws IOException {
        System.out.println("=== GPUmesh v2-M2 Drain, Rotate & Link Probe Test (Java "
                + System.getProperty("java.version") + ") ===");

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

            run("POST /api/v1/nodes/{id}/drain marks node DRAINING, drains active pipeline, and blocks AllocateSession",
                    () -> testNodeDrainDrainsPipelineAndBlocksAllocateSession(client, baseUrl, server, nodeManager));
            run("POST /api/v1/nodes/{id}/rotate issues new cert serial and revokes old serial in NodeEnrollmentService",
                    () -> testNodeCertificateRotationAndRevocation(client, baseUrl, server, nodeManager));
            run("POST /api/v1/nodes/{id}/probes + GET /api/v1/cluster/links records and returns peer metrics",
                    () -> testLinkProbeMatrixHttp(client, baseUrl, nodeManager));
            run("Bearer auth enforced on v2-M2 drain, rotate, probes, and cluster/links endpoints",
                    () -> testAuthEnforcementOnV2M2Endpoints(client));
        } finally {
            server.stop();
        }

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testNodeDrainDrainsPipelineAndBlocksAllocateSession(
            HttpClient client,
            String baseUrl,
            CoordinatorHttpServer server,
            NodeManager nodeManager
    ) throws Exception {
        nodeManager.enrollNode("node-drain-a", "gpu-drain-a", "linux-x86_64");
        nodeManager.registerNode("node-drain-a");
        nodeManager.enrollNode("node-drain-b", "gpu-drain-b", "linux-x86_64");
        nodeManager.registerNode("node-drain-b");
        nodeManager.enrollNode("node-other-c", "gpu-other-c", "linux-x86_64");
        nodeManager.registerNode("node-other-c");

        PipelineLifecycleManager plm = server.pipelineLifecycleManager();
        List<StageSpec> stagesAB = List.of(
                new StageSpec("node-drain-a", "worker-a", StageRole.FIRST, 0, 0, 15, "cuda", 16),
                new StageSpec("node-drain-b", "worker-b", StageRole.LAST, 1, 16, 31, "cuda", 16));
        plm.createPipeline("pipe-ab", "llama-3-8b", "1.0.0", stagesAB);
        plm.beginLoading("pipe-ab", "cmd-ab-1");
        plm.markStageActivated("pipe-ab", 0, 1L);
        PipelineRecord activeAB = plm.markStageActivated("pipe-ab", 1, 1L);
        assertEquals(PipelineState.ACTIVE, activeAB.state(), "pipe-ab should be ACTIVE");

        List<StageSpec> stagesC = List.of(
                new StageSpec("node-other-c", "worker-c", StageRole.SINGLE, 0, 0, 31, "cuda", 32));
        plm.createPipeline("pipe-c", "llama-3-8b", "1.0.0", stagesC);
        plm.beginLoading("pipe-c", "cmd-c-1");
        PipelineRecord activeC = plm.markStageActivated("pipe-c", 0, 1L);
        assertEquals(PipelineState.ACTIVE, activeC.state(), "pipe-c should be ACTIVE");

        HttpResponse<String> drainResp = post(
                client,
                baseUrl + "/api/v1/nodes/node-drain-a/drain",
                "{\"deadlineSeconds\":60,\"force\":false}");
        assertEquals(202, drainResp.statusCode(), "POST /api/v1/nodes/node-drain-a/drain");
        assertContains(drainResp.body(), "\"state\":\"DRAINING\"", "node state DRAINING");

        NodeView drainedView = nodeManager.requireNodeView("node-drain-a");
        assertEquals(NodeState.DRAINING, drainedView.state(), "NodeManager state is DRAINING");
        assertTrue(!drainedView.isSchedulable(), "draining node is not schedulable");

        PipelineRecord afterDrainAB = plm.getPipeline("pipe-ab").orElseThrow();
        assertEquals(PipelineState.DRAINING, afterDrainAB.state(), "pipe-ab transitioned to DRAINING");

        PipelineRecord afterDrainC = plm.getPipeline("pipe-c").orElseThrow();
        assertEquals(PipelineState.ACTIVE, afterDrainC.state(), "unrelated pipe-c remains ACTIVE");

        boolean blocked = false;
        try {
            plm.prepareSession("sess-blocked-1", "pipe-ab", 1L);
        } catch (IllegalStateException ex) {
            blocked = true;
        }
        assertTrue(blocked, "AllocateSession (prepareSession) must be blocked on DRAINING pipeline");

        NodeView undrained = nodeManager.undrainNode("node-drain-a");
        assertEquals(NodeState.READY, undrained.state(), "undrainNode restores READY");
        assertTrue(undrained.isSchedulable(), "undrained node is schedulable again");
    }

    private static void testNodeCertificateRotationAndRevocation(
            HttpClient client,
            String baseUrl,
            CoordinatorHttpServer server,
            NodeManager nodeManager
    ) throws Exception {
        HttpResponse<String> tokenResp = post(
                client,
                baseUrl + "/api/v1/nodes/enrollment-tokens",
                "{\"createdBy\":\"v2m2-test\",\"ttlSeconds\":900}");
        assertEquals(201, tokenResp.statusCode(), "POST /api/v1/nodes/enrollment-tokens");
        String joinToken = extractJsonString(tokenResp.body(), "token");
        assertTrue(joinToken != null && !joinToken.isBlank(), "join token present");

        KeyPair initialKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String initialCsr = ClusterCertificateAuthority.createPkcs10Csr(initialKeys, "gpu-rotate-1", null);
        String enrollBody = "{"
                + "\"token\":\"" + escapeJson(joinToken) + "\","
                + "\"csrPem\":\"" + escapeJson(initialCsr) + "\","
                + "\"nodeName\":\"gpu-rotate-1\","
                + "\"platform\":\"linux-x86_64\""
                + "}";
        HttpResponse<String> enrollResp = post(client, baseUrl + "/api/v1/nodes/enroll", enrollBody);
        assertEquals(200, enrollResp.statusCode(), "POST /api/v1/nodes/enroll");
        String nodeId = extractJsonString(enrollResp.body(), "nodeId");
        String oldSerial = extractJsonString(enrollResp.body(), "serial");
        assertTrue(nodeId != null && !nodeId.isBlank(), "enrolled nodeId");
        assertTrue(oldSerial != null && !oldSerial.isBlank(), "initial serial");
        assertEquals(oldSerial, nodeManager.requireNodeView(nodeId).activeCertSerial(),
                "NodeManager tracks initial cert serial");

        KeyPair rotatedKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String spiffeSan = "spiffe://gpumesh/gpumesh-local/node/" + nodeId;
        String rotateCsr = ClusterCertificateAuthority.createPkcs10Csr(rotatedKeys, "gpu-rotate-1", spiffeSan);
        HttpResponse<String> rotateResp = post(
                client,
                baseUrl + "/api/v1/nodes/" + nodeId + "/rotate",
                "{\"csrPem\":\"" + escapeJson(rotateCsr) + "\"}");
        assertEquals(200, rotateResp.statusCode(), "POST /api/v1/nodes/{id}/rotate");

        String newSerial = extractJsonString(rotateResp.body(), "serial");
        String newCertPem = extractJsonString(rotateResp.body(), "certificatePem");
        String caCertPem = extractJsonString(rotateResp.body(), "caCertificatePem");
        assertTrue(newSerial != null && !newSerial.isBlank(), "new serial present");
        assertTrue(!oldSerial.equals(newSerial), "rotated serial differs from old serial");
        assertContains(rotateResp.body(), "\"previousSerialRevoked\":true", "previousSerialRevoked true");
        assertContains(rotateResp.body(), "\"expiresAtUtc\":\"", "expiresAtUtc present");
        assertTrue(newCertPem != null && newCertPem.contains("BEGIN CERTIFICATE"), "new certificatePem valid");
        assertTrue(caCertPem != null && caCertPem.contains("BEGIN CERTIFICATE"), "caCertificatePem valid");

        assertTrue(server.nodeEnrollmentService().isCertificateRevoked(oldSerial),
                "old serial must be revoked in NodeEnrollmentService");
        assertTrue(!server.nodeEnrollmentService().isCertificateRevoked(newSerial),
                "new serial must not be revoked");
        assertEquals(newSerial, nodeManager.requireNodeView(nodeId).activeCertSerial(),
                "NodeManager updated activeCertSerial");
    }

    private static void testLinkProbeMatrixHttp(
            HttpClient client,
            String baseUrl,
            NodeManager nodeManager
    ) throws Exception {
        String probe1 = "{\"targetNodeId\":\"node-b\",\"rttMs\":1.45,\"bandwidthMbps\":9400.5,\"packetLossPct\":0.01}";
        HttpResponse<String> resp1 = post(client, baseUrl + "/api/v1/nodes/node-a/probes", probe1);
        assertEquals(200, resp1.statusCode(), "POST /api/v1/nodes/node-a/probes");
        assertContains(resp1.body(), "\"sourceNodeId\":\"node-a\"", "sourceNodeId node-a");
        assertContains(resp1.body(), "\"targetNodeId\":\"node-b\"", "targetNodeId node-b");
        assertContains(resp1.body(), "\"rttMs\":1.45", "rttMs 1.45");
        assertContains(resp1.body(), "\"bandwidthMbps\":9400.5", "bandwidthMbps 9400.5");

        String probe2 = "{\"targetNodeId\":\"node-a\",\"rttMs\":1.52,\"bandwidthMbps\":9250.0,\"packetLossPct\":0.0}";
        HttpResponse<String> resp2 = post(client, baseUrl + "/api/v1/nodes/node-b/probes", probe2);
        assertEquals(200, resp2.statusCode(), "POST /api/v1/nodes/node-b/probes");

        List<LinkProbeMetric> fromA = nodeManager.getLinkProbesFrom("node-a");
        assertEquals(1, fromA.size(), "getLinkProbesFrom(node-a) size");
        assertEquals("node-b", fromA.getFirst().targetNodeId(), "fromA target");

        HttpResponse<String> linksResp = get(client, baseUrl + "/api/v1/cluster/links");
        assertEquals(200, linksResp.statusCode(), "GET /api/v1/cluster/links");
        assertContains(linksResp.body(), "\"sourceNodeId\":\"node-a\"", "links includes node-a");
        assertContains(linksResp.body(), "\"sourceNodeId\":\"node-b\"", "links includes node-b");
        assertContains(linksResp.body(), "\"bandwidthMbps\":9400.5", "links includes bandwidthMbps");
        assertContains(linksResp.body(), "\"measuredAtUtc\":\"", "links includes measuredAtUtc");
    }

    private static void testAuthEnforcementOnV2M2Endpoints(HttpClient client) throws Exception {
        NodeManager nm = new NodeManager();
        nm.enrollNode("auth-node-1", "auth-host", "linux-x86_64");
        nm.registerNode("auth-node-1");

        CoordinatorHttpServer authedServer = new CoordinatorHttpServer(
                new JobOrchestrator(),
                "127.0.0.1",
                0,
                new AuthConfig("secret-v2m2-token", null),
                new ModelCatalogRegistry(),
                nm);
        authedServer.start();
        String url = "http://127.0.0.1:" + authedServer.boundPort();
        try {
            assertEquals(401, post(client, url + "/api/v1/nodes/auth-node-1/drain", "{}").statusCode(),
                    "unauthenticated drain returns 401");
            assertEquals(401, post(client, url + "/api/v1/nodes/auth-node-1/rotate", "{}").statusCode(),
                    "unauthenticated rotate returns 401");
            assertEquals(401, post(client, url + "/api/v1/nodes/auth-node-1/probes",
                    "{\"targetNodeId\":\"n2\",\"rttMs\":1.0,\"bandwidthMbps\":1000.0}").statusCode(),
                    "unauthenticated probes returns 401");
            assertEquals(401, get(client, url + "/api/v1/cluster/links").statusCode(),
                    "unauthenticated cluster/links returns 401");

            HttpResponse<String> authedDrain = postWithBearer(
                    client, url + "/api/v1/nodes/auth-node-1/drain", "{}", "secret-v2m2-token");
            assertEquals(202, authedDrain.statusCode(), "authenticated drain returns 202");
        } finally {
            authedServer.stop();
        }
    }

    private static HttpResponse<String> get(HttpClient client, String url)
            throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .GET()
                .timeout(Duration.ofSeconds(5))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> post(HttpClient client, String url, String body)
            throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                .timeout(Duration.ofSeconds(5))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> postWithBearer(
            HttpClient client,
            String url,
            String body,
            String bearerToken
    ) throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .header("Content-Type", "application/json")
                .header("Authorization", "Bearer " + bearerToken)
                .POST(HttpRequest.BodyPublishers.ofString(body, StandardCharsets.UTF_8))
                .timeout(Duration.ofSeconds(5))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static String extractJsonString(String json, String key) {
        String needle = "\"" + key + "\":\"";
        int start = json.indexOf(needle);
        if (start < 0) {
            return null;
        }
        int idx = start + needle.length();
        StringBuilder sb = new StringBuilder();
        boolean escaped = false;
        while (idx < json.length()) {
            char c = json.charAt(idx++);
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

    private static String escapeJson(String raw) {
        return raw.replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\r", "\\r")
                .replace("\n", "\\n");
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
        } catch (Throwable t) {
            failed++;
            System.out.println("  [FAIL] " + name + " -> " + t.getClass().getSimpleName() + ": " + t.getMessage());
            t.printStackTrace(System.out);
        }
    }

    private static void assertTrue(boolean condition, String msg) {
        if (!condition) {
            throw new AssertionError(msg);
        }
    }

    private static void assertEquals(Object expected, Object actual, String msg) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(msg + ": expected <" + expected + "> but was <" + actual + ">");
        }
    }

    private static void assertContains(String haystack, String needle, String msg) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(msg + ": expected substring <" + needle + "> in <" + haystack + ">");
        }
    }
}
