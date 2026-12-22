package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerState;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

/**
 * Standalone Java 25 HTTP/SSE self-test for the GPUmesh control plane.
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class HttpControlPlaneSelfTest {

    private static final long GIB = 1024L * 1024L * 1024L;

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) throws IOException {
        System.out.println("=== GPUmesh HTTP Control Plane Self-Test (Java " + System.getProperty("java.version") + ") ===");

        JobOrchestrator orchestrator = new JobOrchestrator();
        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build()) {

            run("GET /api/v1/health returns ok and 1.2-frozen", () -> testHealth(client, baseUrl));
            run("GET /api/v1/workers initially empty", () -> testEmptyWorkers(client, baseUrl));
            run("POST /api/v1/workers/register registers 4 workers", () -> testRegisterFourWorkers(client, baseUrl));
            run("POST /api/v1/workers/{id}/heartbeat updates worker state and metrics", () -> testHeartbeat(client, baseUrl, orchestrator));
            run("POST /api/v1/jobs accepts .NET 10 PromptSubmissionRequest", () -> testSubmitJobAndValidation(client, baseUrl));
            run("Token events update summary TTFT/counts and stream over SSE", () -> testTokensAndSummaryAndSse(client, baseUrl, orchestrator));
            run("POST /api/v1/sessions/{id}/cancel handles active and unknown sessions", () -> testCancelSession(client, baseUrl, orchestrator));
            run("GET /api/v1/telemetry/stream emits valid cluster summary SSE frame", () -> testTelemetrySse(client, baseUrl));
            run("Invalid methods return 405 and unknown paths return 404", () -> testErrors(client, baseUrl));
        } finally {
            server.stop();
        }

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testHealth(HttpClient client, String baseUrl) throws Exception {
        HttpResponse<String> resp = get(client, baseUrl + "/api/v1/health");
        assertEquals(200, resp.statusCode(), "health status");
        assertContains(resp.body(), "\"status\":\"ok\"", "health ok status");
        assertContains(resp.body(), "\"specVersion\":\"1.2-frozen\"", "health specVersion");
        assertContains(resp.headers().firstValue("Content-Type").orElse(""), "application/json", "json content type");
    }

    private static void testEmptyWorkers(HttpClient client, String baseUrl) throws Exception {
        HttpResponse<String> resp = get(client, baseUrl + "/api/v1/workers");
        assertEquals(200, resp.statusCode(), "empty workers status");
        assertEquals("[]", resp.body(), "empty workers array");
    }

    private static void testRegisterFourWorkers(HttpClient client, String baseUrl) throws Exception {
        for (int i = 1; i <= 4; i++) {
            String json = "{"
                    + "\"workerId\":\"w-" + i + "\","
                    + "\"state\":\"AVAILABLE\","
                    + "\"vramTotalBytes\":" + (8L * GIB) + ","
                    + "\"vramUsedBytes\":" + (1L * GIB) + ","
                    + "\"ramTotalBytes\":" + (32L * GIB) + ","
                    + "\"ramAvailableBytes\":" + (24L * GIB) + ","
                    + "\"activeSessions\":0,"
                    + "\"maxConcurrentSessions\":2,"
                    + "\"p2pHost\":\"127.0.0.1\","
                    + "\"p2pPort\":" + (5000 + i) + ","
                    + "\"computeBackend\":\"CUDA\""
                    + "}";
            HttpResponse<String> resp = post(client, baseUrl + "/api/v1/workers/register", json);
            assertEquals(201, resp.statusCode(), "register worker w-" + i);
            assertContains(resp.body(), "\"workerId\":\"w-" + i + "\"", "workerId echo");
            assertContains(resp.body(), "\"state\":\"AVAILABLE\"", "UPPER_SNAKE_CASE state");
        }

        HttpResponse<String> listResp = get(client, baseUrl + "/api/v1/workers");
        assertEquals(200, listResp.statusCode(), "list workers status");
        for (int i = 1; i <= 4; i++) {
            assertContains(listResp.body(), "\"workerId\":\"w-" + i + "\"", "listed w-" + i);
        }
        assertContains(listResp.body(), "\"state\":\"AVAILABLE\"", "listed enum casing");
        assertContains(listResp.body(), "\"vramAvailableBytes\":" + (7L * GIB), "computed vramAvailableBytes");
    }

    private static void testHeartbeat(HttpClient client, String baseUrl, JobOrchestrator orchestrator) throws Exception {
        String hbJson = "{"
                + "\"state\":\"BUSY\","
                + "\"metrics\":{"
                + "\"cpuUtilizationPct\":37.5,"
                + "\"ramUsedBytes\":" + (10L * GIB) + ","
                + "\"gpuUtilizationPct\":82.0,"
                + "\"vramTotalBytes\":" + (8L * GIB) + ","
                + "\"vramUsedBytes\":" + (2L * GIB) + ","
                + "\"networkTxBps\":1024000,"
                + "\"networkRxBps\":2048000,"
                + "\"throughputTokensPerSec\":24.5,"
                + "\"activeSessions\":1"
                + "}}";
        HttpResponse<String> resp = post(client, baseUrl + "/api/v1/workers/w-4/heartbeat", hbJson);
        assertEquals(200, resp.statusCode(), "heartbeat status");
        assertContains(resp.body(), "\"state\":\"BUSY\"", "updated BUSY state");
        assertContains(resp.body(), "\"gpuUtilizationPct\":82.0", "updated gpuUtilizationPct");

        // Restore w-4 to AVAILABLE for scheduling tests.
        String restoreJson = "{\"state\":\"AVAILABLE\",\"metrics\":{"
                + "\"cpuUtilizationPct\":10.0,\"ramUsedBytes\":" + (8L * GIB) + ","
                + "\"gpuUtilizationPct\":12.0,\"vramTotalBytes\":" + (8L * GIB) + ","
                + "\"vramUsedBytes\":" + (1L * GIB) + ",\"networkTxBps\":100,\"networkRxBps\":200,"
                + "\"throughputTokensPerSec\":0.0,\"activeSessions\":0}}";
        HttpResponse<String> restoreResp = post(client, baseUrl + "/api/v1/workers/w-4/heartbeat", restoreJson);
        assertEquals(200, restoreResp.statusCode(), "restore heartbeat status");
        assertEquals(WorkerState.AVAILABLE, orchestrator.listWorkers().stream()
                .filter(w -> w.workerId().equals("w-4")).findFirst().orElseThrow().state(), "w-4 restored");

        HttpResponse<String> unknownResp = post(client, baseUrl + "/api/v1/workers/no-such/heartbeat", "{}");
        assertEquals(404, unknownResp.statusCode(), "unknown worker heartbeat 404");
    }

    private static void testSubmitJobAndValidation(HttpClient client, String baseUrl) throws Exception {
        String validRequest = "{"
                + "\"prompt\":\"Explain distributed pipeline parallelism.\","
                + "\"modelId\":\"llama3-8b\","
                + "\"samplingConfig\":{\"temperature\":0.7,\"topP\":0.9,\"topK\":40,\"minP\":0.0,\"repeatPenalty\":1.0,\"repeatLastN\":64,\"seed\":42,\"greedy\":false},"
                + "\"stopConfig\":{\"maxTokens\":128,\"eosTokenIds\":[2,128009],\"stopSequences\":[\"</s>\"]},"
                + "\"totalLayers\":32,"
                + "\"weightsBytes\":" + (10L * GIB) + ","
                + "\"globalsBytes\":" + (256L * 1024L * 1024L) + ","
                + "\"kvBytes\":" + (1L * GIB)
                + "}";
        HttpResponse<String> resp = post(client, baseUrl + "/api/v1/jobs", validRequest);
        assertEquals(201, resp.statusCode(), "submit job 201");
        assertContains(resp.body(), "\"sessionId\":\"sess-", "sessionId present");
        assertContains(resp.body(), "\"jobId\":\"job-", "jobId present");
        assertContains(resp.body(), "\"state\":\"PREFILLING\"", "state PREFILLING");
        assertContains(resp.body(), "\"sessionState\":\"PREFILLING\"", "sessionState PREFILLING");

        String blankPrompt = "{"
                + "\"prompt\":\"   \","
                + "\"modelId\":\"llama3-8b\","
                + "\"samplingConfig\":{\"temperature\":0.0,\"topP\":1.0,\"topK\":0,\"minP\":0.0,\"repeatPenalty\":1.0,\"repeatLastN\":0,\"seed\":0,\"greedy\":true},"
                + "\"stopConfig\":{\"maxTokens\":32,\"eosTokenIds\":[2]}"
                + "}";
        HttpResponse<String> blankResp = post(client, baseUrl + "/api/v1/jobs", blankPrompt);
        assertEquals(400, blankResp.statusCode(), "blank prompt 400");

        String hugeModel = "{"
                + "\"prompt\":\"hello\","
                + "\"modelId\":\"llama3-405b\","
                + "\"samplingConfig\":{\"temperature\":0.0,\"topP\":1.0,\"topK\":0,\"minP\":0.0,\"repeatPenalty\":1.0,\"repeatLastN\":0,\"seed\":0,\"greedy\":true},"
                + "\"stopConfig\":{\"maxTokens\":32,\"eosTokenIds\":[2]},"
                + "\"totalLayers\":80,"
                + "\"weightsBytes\":" + (200L * GIB) + ","
                + "\"globalsBytes\":" + (2L * GIB) + ","
                + "\"kvBytes\":" + (16L * GIB)
                + "}";
        HttpResponse<String> oomResp = post(client, baseUrl + "/api/v1/jobs", hugeModel);
        assertEquals(503, oomResp.statusCode(), "insufficient VRAM 503");
    }

    private static void testTokensAndSummaryAndSse(HttpClient client, String baseUrl, JobOrchestrator orchestrator) throws Exception {
        String jobReq = "{"
                + "\"prompt\":\"Say hello world\","
                + "\"modelId\":\"llama3-8b\","
                + "\"samplingConfig\":{\"temperature\":0.0,\"topP\":1.0,\"topK\":0,\"minP\":0.0,\"repeatPenalty\":1.0,\"repeatLastN\":0,\"seed\":0,\"greedy\":true},"
                + "\"stopConfig\":{\"maxTokens\":16,\"eosTokenIds\":[2]}"
                + "}";
        HttpResponse<String> createResp = post(client, baseUrl + "/api/v1/jobs", jobReq);
        assertEquals(201, createResp.statusCode(), "create stream job 201");
        String sessionId = extractJsonStringField(createResp.body(), "sessionId");

        // Open token SSE stream asynchronously before emitting tokens.
        HttpRequest sseReq = HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/sessions/" + sessionId + "/stream"))
                .timeout(Duration.ofSeconds(5))
                .GET()
                .build();
        CompletableFuture<String> firstFrameFuture = client.sendAsync(sseReq, HttpResponse.BodyHandlers.ofInputStream())
                .thenApply(resp -> {
                    assertEquals(200, resp.statusCode(), "token stream 200");
                    try (InputStream in = resp.body();
                         BufferedReader reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
                        String line;
                        StringBuilder frames = new StringBuilder();
                        while ((line = reader.readLine()) != null) {
                            if (line.startsWith("data: ")) {
                                frames.append(line).append('\n');
                                if (line.contains("\"isFinal\":true")) {
                                    break;
                                }
                            }
                        }
                        return frames.toString();
                    } catch (IOException ex) {
                        throw new RuntimeException(ex);
                    }
                });

        // Give virtual thread a brief moment to register subscriber.
        Thread.sleep(50);

        Instant t1 = Instant.now().plusMillis(25);
        Instant t2 = t1.plusMillis(10);
        Instant t3 = t2.plusMillis(10);
        orchestrator.recordTokenEvent(sessionId, new TokenEvent(101, 0, false, FinishReason.UNSPECIFIED, t1), "Hello");
        orchestrator.recordTokenEvent(sessionId, new TokenEvent(102, 1, false, FinishReason.UNSPECIFIED, t2), " world");
        orchestrator.recordTokenEvent(sessionId, new TokenEvent(2, 2, true, FinishReason.EOS_TOKEN, t3), "!");

        String frames = firstFrameFuture.get(3, TimeUnit.SECONDS);
        assertContains(frames, "\"textChunk\":\"Hello\"", "SSE chunk 1");
        assertContains(frames, "\"textChunk\":\"!\"", "SSE final chunk");
        assertContains(frames, "\"isFinal\":true", "SSE isFinal flag");
        assertContains(frames, "\"finishReason\":\"EOS_TOKEN\"", "SSE finishReason");

        assertEquals(SessionState.COMPLETED, orchestrator.getSessionState(sessionId).orElseThrow(), "session completed");

        HttpResponse<String> sumResp = get(client, baseUrl + "/api/v1/sessions/" + sessionId + "/summary");
        assertEquals(200, sumResp.statusCode(), "summary 200");
        assertContains(sumResp.body(), "\"generatedTokens\":3", "exact generatedTokens=3");
        assertContains(sumResp.body(), "\"status\":\"COMPLETED\"", "summary COMPLETED status");
        assertContains(sumResp.body(), "\"sessionState\":\"COMPLETED\"", "summary COMPLETED sessionState");
        assertContains(sumResp.body(), "\"finishReason\":\"EOS_TOKEN\"", "summary EOS_TOKEN");
        double ttft = extractJsonNumberField(sumResp.body(), "prefillDurationMs");
        assertTrue(ttft > 0.0, "TTFT prefillDurationMs must be > 0, got " + ttft);
    }

    private static void testCancelSession(HttpClient client, String baseUrl, JobOrchestrator orchestrator) throws Exception {
        String jobReq = "{"
                + "\"prompt\":\"Long running prompt\","
                + "\"modelId\":\"llama3-8b\","
                + "\"samplingConfig\":{\"temperature\":0.0,\"topP\":1.0,\"topK\":0,\"minP\":0.0,\"repeatPenalty\":1.0,\"repeatLastN\":0,\"seed\":0,\"greedy\":true},"
                + "\"stopConfig\":{\"maxTokens\":512,\"eosTokenIds\":[2]}"
                + "}";
        HttpResponse<String> createResp = post(client, baseUrl + "/api/v1/jobs", jobReq);
        assertEquals(201, createResp.statusCode(), "create cancelable job 201");
        String sessionId = extractJsonStringField(createResp.body(), "sessionId");

        HttpResponse<String> cancelResp = post(client, baseUrl + "/api/v1/sessions/" + sessionId + "/cancel", "");
        assertEquals(200, cancelResp.statusCode(), "cancel active session 200");
        assertContains(cancelResp.body(), "\"state\":\"CANCELLED\"", "cancelled state");
        assertEquals(SessionState.CANCELLED, orchestrator.getSessionState(sessionId).orElseThrow(), "orchestrator cancelled");

        HttpResponse<String> unknownCancel = post(client, baseUrl + "/api/v1/sessions/sess-unknown/cancel", "");
        assertEquals(404, unknownCancel.statusCode(), "cancel unknown session 404");
    }

    private static void testTelemetrySse(HttpClient client, String baseUrl) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/telemetry/stream"))
                .timeout(Duration.ofSeconds(5))
                .GET()
                .build();
        HttpResponse<InputStream> resp = client.send(req, HttpResponse.BodyHandlers.ofInputStream());
        assertEquals(200, resp.statusCode(), "telemetry SSE 200");
        assertContains(resp.headers().firstValue("Content-Type").orElse(""), "text/event-stream", "SSE content type");

        String dataLine = null;
        try (InputStream in = resp.body();
             BufferedReader reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("data: ")) {
                    dataLine = line;
                    break;
                }
            }
        }
        assertTrue(dataLine != null, "received telemetry SSE data line");
        assertContains(dataLine, "\"totalWorkers\":4", "telemetry totalWorkers=4");
        assertContains(dataLine, "\"totalVramBytes\":" + (32L * GIB), "telemetry totalVramBytes");
    }

    private static void testErrors(HttpClient client, String baseUrl) throws Exception {
        HttpResponse<String> wrongMethod = post(client, baseUrl + "/api/v1/health", "{}");
        assertEquals(405, wrongMethod.statusCode(), "POST /health 405");

        HttpResponse<String> notFound = get(client, baseUrl + "/api/v1/does-not-exist");
        assertEquals(404, notFound.statusCode(), "unknown path 404");

        HttpResponse<String> missingSummary = get(client, baseUrl + "/api/v1/sessions/missing/summary");
        assertEquals(404, missingSummary.statusCode(), "missing summary 404");
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static HttpResponse<String> get(HttpClient client, String url) throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .timeout(Duration.ofSeconds(5))
                .GET()
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> post(HttpClient client, String url, String json) throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .timeout(Duration.ofSeconds(5))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json, StandardCharsets.UTF_8))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static String extractJsonStringField(String json, String fieldName) {
        String key = "\"" + fieldName + "\":\"";
        int idx = json.indexOf(key);
        if (idx < 0) {
            throw new AssertionError("Missing string field '" + fieldName + "' in JSON: " + json);
        }
        int start = idx + key.length();
        int end = json.indexOf('"', start);
        if (end < 0) {
            throw new AssertionError("Unterminated string field '" + fieldName + "' in JSON: " + json);
        }
        return json.substring(start, end);
    }

    private static double extractJsonNumberField(String json, String fieldName) {
        String key = "\"" + fieldName + "\":";
        int idx = json.indexOf(key);
        if (idx < 0) {
            throw new AssertionError("Missing number field '" + fieldName + "' in JSON: " + json);
        }
        int start = idx + key.length();
        int end = start;
        while (end < json.length()) {
            char c = json.charAt(end);
            if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == 'e' || c == 'E' || c == '+') {
                end++;
            } else {
                break;
            }
        }
        return Double.parseDouble(json.substring(start, end));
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
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(label + ": expected <" + expected + "> but got <" + actual + ">");
        }
    }

    private static void assertContains(String haystack, String needle, String label) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(label + ": expected to contain <" + needle + "> in <" + haystack + ">");
        }
    }
}
