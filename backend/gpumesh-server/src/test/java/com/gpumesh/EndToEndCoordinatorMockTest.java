package com.gpumesh;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;

/**
 * Automated end-to-end test for the Coordinator chain in mock mode.
 *
 * <p>Starts {@link CoordinatorMain} as a real child JVM ({@code --mode mock --port 0}),
 * waits for its health endpoint, submits a raw prompt job over REST, consumes the streamed
 * UTF-8 token chunks over SSE, and checks the final session summary and worker list. The
 * child JVM starts one mock C++ worker process per pipeline stage, so this test covers
 * desktop-facing HTTP/SSE -> Coordinator -> 4 C++ workers -> Coordinator -> SSE.</p>
 *
 * <p>Run from the project root after building the mock worker:
 * {@code java -cp backend/gpumesh-server/target/local-classes com.gpumesh.EndToEndCoordinatorMockTest}</p>
 */
public final class EndToEndCoordinatorMockTest {

    private static final String MOCK_WORKER_RELATIVE = "compute-engine/build/gpumesh_mock_worker.exe";
    private static final String SIDECAR_RELATIVE =
            "backend/gpumesh-server/native-tokenizer/build/gpumesh_tokenizer_sidecar.exe";
    private static final String MODEL_RELATIVE = "models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf";

    private static int passed = 0;
    private static int failed = 0;

    private EndToEndCoordinatorMockTest() {
    }

    public static void main(String[] args) throws Exception {
        System.out.println("=== GPUmesh Coordinator End-to-End Mock Test (Java "
                + System.getProperty("java.version") + ") ===");

        Path projectRoot = findProjectRoot();
        Path mockWorker = projectRoot.resolve(MOCK_WORKER_RELATIVE);
        if (!Files.isRegularFile(mockWorker)) {
            System.out.println("[FAIL] Mock worker not found: " + mockWorker);
            System.exit(1);
            return;
        }
        Path sidecar = projectRoot.resolve(SIDECAR_RELATIVE);
        Path model = projectRoot.resolve(MODEL_RELATIVE);

        Process coordinator = startCoordinator(projectRoot, mockWorker, sidecar, model);
        List<String> outputLines = new ArrayList<>();
        try {
            String baseUrl = waitForBaseUrl(coordinator, outputLines);
            System.out.println("Coordinator ready at " + baseUrl);

            try (HttpClient client = HttpClient.newBuilder()
                    .connectTimeout(Duration.ofSeconds(5))
                    .build()) {
                run("GET /api/v1/health reports 1.2-frozen", () -> testHealth(client, baseUrl));
                run("Coordinator registered 4 mock workers", () -> testWorkers(client, baseUrl));
                run("POST /api/v1/jobs -> SSE UTF-8 chunks -> COMPLETED/MAX_TOKENS",
                        () -> testJobChain(client, baseUrl));
            }
        } finally {
            stopProcessTree(coordinator);
        }

        if (failed > 0) {
            System.out.println("--- Coordinator output ---");
            for (String line : outputLines) {
                System.out.println(line);
            }
        }
        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static Process startCoordinator(
            Path projectRoot,
            Path mockWorker,
            Path sidecar,
            Path model) throws IOException {
        String javaExe = Path.of(System.getProperty("java.home"), "bin", "java.exe").toString();
        List<String> command = new ArrayList<>(List.of(
                javaExe,
                "-cp", System.getProperty("java.class.path"),
                "com.gpumesh.CoordinatorMain",
                "--mode", "mock",
                "--port", "0",
                "--workers", "4",
                "--total-layers", "4",
                "--mock-worker", mockWorker.toString(),
                "--sidecar", sidecar.toString(),
                "--model", model.toString()));
        ProcessBuilder pb = new ProcessBuilder(command);
        pb.directory(projectRoot.toFile());
        pb.redirectErrorStream(true);
        return pb.start();
    }

    private static String waitForBaseUrl(Process coordinator, List<String> outputLines) throws Exception {
        CompletableFuture<String> urlFuture = new CompletableFuture<>();
        Thread readerThread = Thread.ofVirtual().name("coordinator-e2e-output").start(() -> {
            try (BufferedReader reader = new BufferedReader(
                    new InputStreamReader(coordinator.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = reader.readLine()) != null) {
                    synchronized (outputLines) {
                        outputLines.add(line);
                    }
                    int idx = line.indexOf("http://127.0.0.1:");
                    if (idx >= 0 && !urlFuture.isDone()) {
                        String url = line.substring(idx).trim();
                        int end = url.indexOf(' ');
                        urlFuture.complete(end >= 0 ? url.substring(0, end) : url);
                    }
                }
            } catch (IOException ignored) {
                // Process exit ends the stream.
            }
            urlFuture.completeExceptionally(new IllegalStateException("Coordinator exited before printing its URL"));
        });
        try {
            return urlFuture.get(20, TimeUnit.SECONDS);
        } catch (java.util.concurrent.TimeoutException ex) {
            stopProcessTree(coordinator);
            throw new AssertionError("Timed out waiting for Coordinator URL. Output: " + snapshot(outputLines));
        } catch (java.util.concurrent.ExecutionException ex) {
            throw new AssertionError("Coordinator failed to start: " + ex.getCause().getMessage()
                    + ". Output: " + snapshot(outputLines));
        } finally {
            if (!coordinator.isAlive()) {
                readerThread.join(1000);
            }
        }
    }

    private static void testHealth(HttpClient client, String baseUrl) throws Exception {
        HttpResponse<String> resp = get(client, baseUrl + "/api/v1/health");
        assertEquals(200, resp.statusCode(), "health status");
        assertContains(resp.body(), "\"status\":\"ok\"", "health ok");
        assertContains(resp.body(), "\"specVersion\":\"1.2-frozen\"", "spec version");
    }

    private static void testWorkers(HttpClient client, String baseUrl) throws Exception {
        HttpResponse<String> resp = get(client, baseUrl + "/api/v1/workers");
        assertEquals(200, resp.statusCode(), "workers status");
        for (int i = 1; i <= 4; i++) {
            assertContains(resp.body(), "\"workerId\":\"w-" + i + "\"", "worker w-" + i);
        }
        assertContains(resp.body(), "\"state\":\"AVAILABLE\"", "worker AVAILABLE");
    }

    private static void testJobChain(HttpClient client, String baseUrl) throws Exception {
        String request = "{"
                + "\"prompt\":\"The capital of France is\","
                + "\"modelId\":\"llama-3.2-1b-instruct\","
                + "\"samplingConfig\":{\"temperature\":0.0,\"topP\":1.0,\"topK\":0,"
                + "\"minP\":0.0,\"repeatPenalty\":1.0,\"repeatLastN\":0,\"seed\":0,\"greedy\":true},"
                + "\"stopConfig\":{\"maxTokens\":8,\"eosTokenIds\":[128001,128009]}"
                + "}";
        HttpResponse<String> createResp = post(client, baseUrl + "/api/v1/jobs", request);
        assertEquals(201, createResp.statusCode(), "submit job status");
        String sessionId = extractJsonStringField(createResp.body(), "sessionId");
        String jobId = extractJsonStringField(createResp.body(), "jobId");
        assertTrue(sessionId.startsWith("sess-"), "sessionId prefix: " + sessionId);
        assertTrue(jobId.startsWith("job-"), "jobId prefix: " + jobId);

        HttpRequest sseReq = HttpRequest.newBuilder(
                        URI.create(baseUrl + "/api/v1/sessions/" + sessionId + "/stream"))
                .timeout(Duration.ofSeconds(30))
                .header("Accept", "text/event-stream")
                .GET()
                .build();
        CompletableFuture<List<String>> framesFuture = client
                .sendAsync(sseReq, HttpResponse.BodyHandlers.ofInputStream())
                .thenApply(resp -> {
                    assertEquals(200, resp.statusCode(), "SSE status");
                    assertContains(resp.headers().firstValue("Content-Type").orElse(""),
                            "text/event-stream", "SSE content type");
                    List<String> frames = new ArrayList<>();
                    try (InputStream in = resp.body();
                         BufferedReader reader = new BufferedReader(
                                 new InputStreamReader(in, StandardCharsets.UTF_8))) {
                        String line;
                        while ((line = reader.readLine()) != null) {
                            if (!line.startsWith("data: ")) {
                                continue;
                            }
                            String json = line.substring(6).trim();
                            if (json.isEmpty()) {
                                continue;
                            }
                            frames.add(json);
                            if (json.contains("\"isFinal\":true")) {
                                break;
                            }
                        }
                    } catch (IOException ex) {
                        throw new RuntimeException(ex);
                    }
                    return frames;
                });

        List<String> frames = framesFuture.get(30, TimeUnit.SECONDS);
        assertTrue(!frames.isEmpty(), "received at least one SSE token frame");
        assertContains(frames.get(frames.size() - 1), "\"isFinal\":true", "final frame flag");
        assertContains(frames.get(frames.size() - 1), "\"finishReason\":\"MAX_TOKENS\"",
                "final frame finish reason");

        StringBuilder streamed = new StringBuilder();
        for (String frame : frames) {
            assertContains(frame, "\"sessionId\":\"" + sessionId + "\"", "frame sessionId");
            String chunk = extractJsonStringField(frame, "textChunk");
            streamed.append(chunk);
        }
        String streamedText = streamed.toString();
        assertTrue(!streamedText.isEmpty(), "streamed UTF-8 text must not be empty");
        assertTrue(streamedText.getBytes(StandardCharsets.UTF_8).length > 0, "streamed text is UTF-8");

        HttpResponse<String> summaryResp = get(client, baseUrl + "/api/v1/sessions/" + sessionId + "/summary");
        assertEquals(200, summaryResp.statusCode(), "summary status");
        assertContains(summaryResp.body(), "\"status\":\"COMPLETED\"", "summary COMPLETED");
        assertContains(summaryResp.body(), "\"sessionState\":\"COMPLETED\"", "session COMPLETED");
        assertContains(summaryResp.body(), "\"finishReason\":\"MAX_TOKENS\"", "summary MAX_TOKENS");
        assertContains(summaryResp.body(), "\"generatedTokens\":8", "summary generatedTokens=8");
        double promptTokens = extractJsonNumberField(summaryResp.body(), "promptTokens");
        assertTrue(promptTokens > 0, "promptTokens must be > 0, got " + promptTokens);

        HttpResponse<String> sessionsResp = get(client, baseUrl + "/api/v1/sessions");
        assertEquals(200, sessionsResp.statusCode(), "sessions status");
        assertContains(sessionsResp.body(), "\"sessionId\":\"" + sessionId + "\"", "session listed");

        HttpResponse<String> workersResp = get(client, baseUrl + "/api/v1/workers");
        assertContains(workersResp.body(), "\"state\":\"AVAILABLE\"", "workers released after job");
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static Path findProjectRoot() {
        Path start = Path.of("").toAbsolutePath().normalize();
        Path current = start;
        while (current != null) {
            if (Files.isRegularFile(current.resolve(MOCK_WORKER_RELATIVE))) {
                return current;
            }
            current = current.getParent();
        }
        return start;
    }

    private static void stopProcessTree(Process process) {
        if (process == null) {
            return;
        }
        process.descendants().forEach(ProcessHandle::destroyForcibly);
        process.destroyForcibly();
        try {
            process.waitFor(5, TimeUnit.SECONDS);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
        // Reap any workers that outlived the Coordinator during shutdown.
        process.descendants().forEach(ProcessHandle::destroyForcibly);
    }

    private static String snapshot(List<String> lines) {
        synchronized (lines) {
            return String.join(" | ", lines);
        }
    }

    private static HttpResponse<String> get(HttpClient client, String url)
            throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .timeout(Duration.ofSeconds(10))
                .GET()
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> post(HttpClient client, String url, String json)
            throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .timeout(Duration.ofSeconds(10))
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
        int end = start;
        StringBuilder value = new StringBuilder();
        while (end < json.length()) {
            char c = json.charAt(end);
            if (c == '"') {
                break;
            }
            if (c == '\\' && end + 1 < json.length()) {
                char next = json.charAt(end + 1);
                switch (next) {
                    case 'n' -> value.append('\n');
                    case 'r' -> value.append('\r');
                    case 't' -> value.append('\t');
                    case '"' -> value.append('"');
                    case '\\' -> value.append('\\');
                    case 'u' -> {
                        if (end + 5 < json.length()) {
                            value.append((char) Integer.parseInt(json.substring(end + 2, end + 6), 16));
                            end += 4;
                        }
                    }
                    default -> value.append(next);
                }
                end += 2;
                continue;
            }
            value.append(c);
            end++;
        }
        if (end >= json.length()) {
            throw new AssertionError("Unterminated string field '" + fieldName + "' in JSON: " + json);
        }
        return value.toString();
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
