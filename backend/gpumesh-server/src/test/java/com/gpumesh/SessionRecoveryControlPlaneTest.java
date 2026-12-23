package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.JobOrchestrator.JobDispatch;
import com.gpumesh.control.JobOrchestrator.JobDispatcher;
import com.gpumesh.control.JobOrchestrator.JobSubmissionResult;
import com.gpumesh.control.JobOrchestrator.TokenChunkPayload;
import com.gpumesh.control.JobOrchestrator.WorkerFailureReport;
import com.gpumesh.control.LocalWorkerPipeline;
import com.gpumesh.model.DomainTypes.ExecutionStatus;
import com.gpumesh.model.DomainTypes.ExecutionSummary;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.telemetry.TelemetryHub;
import com.gpumesh.tokenizer.ByteTokenizerService;
import com.gpumesh.tokenizer.TokenizerService;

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
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Standalone Java 25 self-test for ADR-010 session recovery across
 * {@link JobOrchestrator}, {@link LocalWorkerPipeline}, {@link CoordinatorHttpServer},
 * and live {@code gpumesh_mock_worker.exe} processes.
 */
public final class SessionRecoveryControlPlaneTest {

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;
    private static final String MOCK_WORKER_RELATIVE = "compute-engine/build/gpumesh_mock_worker.exe";

    private static int passed = 0;
    private static int failed = 0;

    private SessionRecoveryControlPlaneTest() {
    }

    public static void main(String[] args) {
        System.out.println("=== GPUmesh Session Recovery Control Plane Test (Java "
                + System.getProperty("java.version") + ") ===");

        run("Mid-decode worker failure recovers with prompt+committed tokens and unbroken SSE",
                SessionRecoveryControlPlaneTest::testMidDecodeRecoveryWithMockDispatcher);
        run("Exhausted VRAM capacity transitions RECOVERY_REQUIRED -> EXPIRED and closes SSE",
                SessionRecoveryControlPlaneTest::testExhaustedCapacityRecoveryFailure);
        run("Exhausted recovery attempts (max=2) transitions RECOVERY_REQUIRED -> EXPIRED",
                SessionRecoveryControlPlaneTest::testExhaustedAttemptsRecoveryFailure);
        run("HTTP POST /api/v1/workers/{id}/failure and GET /api/v1/sessions/{id}",
                SessionRecoveryControlPlaneTest::testHttpFailureAndSessionEndpoints);
        run("Live C++ gpumesh_mock_worker.exe mid-decode kill recovers and completes",
                SessionRecoveryControlPlaneTest::testLiveCppMockWorkerRecovery);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testMidDecodeRecoveryWithMockDispatcher() throws Exception {
        Map<Integer, String> vocab = Map.of(
                100, "The",
                101, " quick",
                102, " brown",
                103, " fox",
                104, "!"
        );
        TokenizerService stubTokenizer = stubTokenizer(new int[]{10, 11, 12}, vocab);
        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), stubTokenizer);
        registerWorkers(orchestrator, 4, 6L * GIB);

        List<JobDispatch> dispatches = new CopyOnWriteArrayList<>();
        List<String> cancelledSessions = new CopyOnWriteArrayList<>();
        orchestrator.setDispatcher(new JobDispatcher() {
            @Override
            public void dispatch(JobDispatch dispatch) {
                dispatches.add(dispatch);
            }

            @Override
            public void cancel(String sessionId) {
                cancelledSessions.add(sessionId);
            }
        });

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            JobSubmissionResult sub = orchestrator.submitJob(
                    "llama3-8b",
                    "Tell me a story",
                    32,
                    10L * GIB,
                    256L * MIB,
                    1L * GIB,
                    SamplingConfig.greedyDefault(),
                    new StopConfig(List.of(2), 5, List.of()));
            String sessionId = sub.sessionId();

            assertEquals(1, dispatches.size(), "initial dispatch count");
            JobDispatch initialDispatch = dispatches.getFirst();
            assertEquals(0, initialDispatch.sequencePosOffset(), "initial sequencePosOffset");
            assertArrayEquals(new int[]{10, 11, 12}, initialDispatch.promptTokens(), "initial promptTokens");
            assertEquals(5, initialDispatch.stop().maxTokens(), "initial maxTokens");
            assertTrue(pipelineHasWorker(initialDispatch.pipeline(), "w-3"), "initial pipeline includes w-3");

            HttpRequest sseReq = HttpRequest.newBuilder(
                            URI.create(baseUrl + "/api/v1/sessions/" + sessionId + "/stream"))
                    .timeout(Duration.ofSeconds(10))
                    .GET()
                    .build();
            CompletableFuture<List<String>> sseFuture = client
                    .sendAsync(sseReq, HttpResponse.BodyHandlers.ofInputStream())
                    .thenApply(resp -> {
                        assertEquals(200, resp.statusCode(), "SSE 200");
                        return readSseDataLines(resp.body());
                    });

            Thread.sleep(50);

            Instant t0 = Instant.now().plusMillis(10);
            orchestrator.recordTokenEvent(sessionId, new TokenEvent(100, 0, false, FinishReason.UNSPECIFIED, t0));
            orchestrator.recordTokenEvent(sessionId, new TokenEvent(101, 1, false, FinishReason.UNSPECIFIED, t0.plusMillis(5)));
            assertEquals(SessionState.DECODING, orchestrator.getSessionState(sessionId).orElseThrow(),
                    "state is DECODING before failure");

            WorkerFailureReport report = orchestrator.reportWorkerFailure("w-3", "simulated crash");
            assertEquals("w-3", report.workerId(), "report workerId");
            assertEquals(WorkerState.ERROR, report.workerState(), "report workerState");
            assertEquals(List.of(sessionId), report.affectedSessionIds(), "affected sessions");
            assertEquals(List.of(sessionId), report.recoveredSessionIds(), "recovered sessions");
            assertEquals(List.of(), report.failedSessionIds(), "failed sessions empty");
            assertEquals(List.of(sessionId), cancelledSessions, "old dispatch cancelled before re-dispatch");

            assertEquals(2, dispatches.size(), "recovery dispatch issued");
            JobDispatch recoveryDispatch = dispatches.get(1);
            assertEquals(1, recoveryDispatch.pipeline().pipelineEpoch(), "recovery pipelineEpoch");
            assertTrue(!pipelineHasWorker(recoveryDispatch.pipeline(), "w-3"),
                    "replacement pipeline excludes failed w-3");
            assertEquals(2, recoveryDispatch.sequencePosOffset(), "recovery sequencePosOffset == 2");
            assertArrayEquals(new int[]{10, 11, 12, 100, 101},
                    recoveryDispatch.promptTokens(),
                    "recovery promptTokens = prompt + 2 committed tokens");
            assertEquals(3, recoveryDispatch.stop().maxTokens(), "recovery remaining maxTokens == 3");

            orchestrator.recordTokenEvent(sessionId,
                    new TokenEvent(102, 2, false, FinishReason.UNSPECIFIED, t0.plusMillis(15)));
            orchestrator.recordTokenEvent(sessionId,
                    new TokenEvent(103, 3, false, FinishReason.UNSPECIFIED, t0.plusMillis(20)));
            orchestrator.recordTokenEvent(sessionId,
                    new TokenEvent(104, 4, true, FinishReason.MAX_TOKENS, t0.plusMillis(25)));

            List<String> frames = sseFuture.get(5, TimeUnit.SECONDS);
            assertEquals(5, frames.size(), "SSE received all 5 token frames");
            for (int i = 0; i < 5; i++) {
                assertContains(frames.get(i), "\"sequencePos\":" + i, "ordered sequencePos " + i);
            }
            assertContains(frames.get(4), "\"isFinal\":true", "final SSE frame");
            assertContains(frames.get(4), "\"finishReason\":\"MAX_TOKENS\"", "final SSE MAX_TOKENS");

            assertEquals(SessionState.COMPLETED, orchestrator.getSessionState(sessionId).orElseThrow(),
                    "recovered session COMPLETED");
            ExecutionSummary summary = orchestrator.getExecutionSummary(sessionId).orElseThrow();
            assertEquals(1, summary.recoveryCount(), "recoveryCount == 1");
            assertEquals(5, summary.generatedTokens(), "generatedTokens == 5");
            assertEquals(FinishReason.MAX_TOKENS, summary.finishReason(), "finishReason MAX_TOKENS");
        } finally {
            server.stop();
        }
    }

    private static void testExhaustedCapacityRecoveryFailure() throws Exception {
        TokenizerService stubTokenizer = stubTokenizer(new int[]{1, 2}, Map.of(50, "hello"));
        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), stubTokenizer);
        // 4 workers x 4 GiB = 16 GiB total. 12 GiB model fits 4 workers, NOT 3 workers (12 GiB < 12 + overhead).
        registerWorkers(orchestrator, 4, 4L * GIB);

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            JobSubmissionResult sub = orchestrator.submitJob(
                    "llama3-13b",
                    "Capacity test",
                    32,
                    12L * GIB,
                    256L * MIB,
                    1L * GIB,
                    SamplingConfig.greedyDefault(),
                    new StopConfig(List.of(2), 16, List.of()));
            String sessionId = sub.sessionId();

            HttpRequest sseReq = HttpRequest.newBuilder(
                            URI.create(baseUrl + "/api/v1/sessions/" + sessionId + "/stream"))
                    .timeout(Duration.ofSeconds(5))
                    .GET()
                    .build();
            CompletableFuture<List<String>> sseFuture = client
                    .sendAsync(sseReq, HttpResponse.BodyHandlers.ofInputStream())
                    .thenApply(resp -> readSseDataLines(resp.body()));

            Thread.sleep(50);

            orchestrator.recordTokenEvent(sessionId,
                    new TokenEvent(50, 0, false, FinishReason.UNSPECIFIED, Instant.now().plusMillis(10)));

            WorkerFailureReport report = orchestrator.reportWorkerFailure("w-2", "vram exhausted");
            assertEquals(List.of(sessionId), report.affectedSessionIds(), "affected session");
            assertEquals(List.of(), report.recoveredSessionIds(), "no recovered sessions");
            assertEquals(List.of(sessionId), report.failedSessionIds(), "failed session recorded");

            assertEquals(SessionState.EXPIRED, orchestrator.getSessionState(sessionId).orElseThrow(),
                    "session EXPIRED after capacity failure");
            ExecutionSummary summary = orchestrator.getExecutionSummary(sessionId).orElseThrow();
            assertEquals(ExecutionStatus.FAILED, summary.status(), "FAILED execution status");
            assertEquals(FinishReason.WORKER_LOST, summary.finishReason(), "WORKER_LOST finish reason");

            List<String> frames = sseFuture.get(5, TimeUnit.SECONDS);
            assertEquals(2, frames.size(), "initial chunk + terminal WORKER_LOST chunk");
            assertContains(frames.get(1), "\"isFinal\":true", "terminal SSE isFinal");
            assertContains(frames.get(1), "\"finishReason\":\"WORKER_LOST\"", "terminal SSE WORKER_LOST");
        } finally {
            server.stop();
        }
    }

    private static void testExhaustedAttemptsRecoveryFailure() {
        TokenizerService stubTokenizer = stubTokenizer(new int[]{1, 2}, Map.of(60, "a", 61, "b", 62, "c"));
        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), stubTokenizer);
        registerWorkers(orchestrator, 5, 8L * GIB);

        JobSubmissionResult sub = orchestrator.submitJob(
                "llama3-8b",
                "Attempts test",
                32,
                10L * GIB,
                256L * MIB,
                1L * GIB,
                SamplingConfig.greedyDefault(),
                new StopConfig(List.of(2), 16, List.of()));
        String sessionId = sub.sessionId();

        // Fail 1st active worker -> recovers (recoveryCount = 1).
        String firstVictim = orchestrator.getSessionPipeline(sessionId).orElseThrow().stages().getFirst().workerId();
        WorkerFailureReport r1 = orchestrator.reportWorkerFailure(firstVictim, "fail 1");
        assertEquals(List.of(sessionId), r1.recoveredSessionIds(), "1st failure recovers");
        assertEquals(SessionState.PREFILLING, orchestrator.getSessionState(sessionId).orElseThrow(), "PREFILLING after r1");

        // Emit 1 token, fail 2nd active worker -> recovers (recoveryCount = 2).
        orchestrator.recordTokenEvent(sessionId,
                new TokenEvent(60, 0, false, FinishReason.UNSPECIFIED, Instant.now().plusMillis(10)));
        String secondVictim = orchestrator.getSessionPipeline(sessionId).orElseThrow().stages().getFirst().workerId();
        WorkerFailureReport r2 = orchestrator.reportWorkerFailure(secondVictim, "fail 2");
        assertEquals(List.of(sessionId), r2.recoveredSessionIds(), "2nd failure recovers");

        // Fail 3rd active worker -> maxRecoveryAttempts (2) exhausted -> EXPIRED.
        String thirdVictim = orchestrator.getSessionPipeline(sessionId).orElseThrow().stages().getFirst().workerId();
        WorkerFailureReport r3 = orchestrator.reportWorkerFailure(thirdVictim, "fail 3");
        assertEquals(List.of(sessionId), r3.failedSessionIds(), "3rd failure exhausts attempts");
        assertEquals(SessionState.EXPIRED, orchestrator.getSessionState(sessionId).orElseThrow(),
                "EXPIRED when recovery attempts exhausted");
        ExecutionSummary summary = orchestrator.getExecutionSummary(sessionId).orElseThrow();
        assertEquals(2, summary.recoveryCount(), "recoveryCount == 2");
        assertEquals(FinishReason.WORKER_LOST, summary.finishReason(), "finishReason WORKER_LOST");
    }

    private static void testHttpFailureAndSessionEndpoints() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        registerWorkers(orchestrator, 4, 8L * GIB);

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            String jobReq = "{"
                    + "\"prompt\":\"Explain recovery\","
                    + "\"modelId\":\"llama3-8b\","
                    + "\"samplingConfig\":{\"temperature\":0.0,\"topP\":1.0,\"topK\":0,"
                    + "\"minP\":0.0,\"repeatPenalty\":1.0,\"repeatLastN\":0,\"seed\":0,\"greedy\":true},"
                    + "\"stopConfig\":{\"maxTokens\":16,\"eosTokenIds\":[2]},"
                    + "\"totalLayers\":32,"
                    + "\"weightsBytes\":" + (10L * GIB) + ","
                    + "\"globalsBytes\":" + (256L * MIB) + ","
                    + "\"kvBytes\":" + (1L * GIB)
                    + "}";
            HttpResponse<String> submitResp = post(client, baseUrl + "/api/v1/jobs", jobReq);
            assertEquals(201, submitResp.statusCode(), "submit job 201");
            String sessionId = extractJsonStringField(submitResp.body(), "sessionId");

            HttpResponse<String> failResp = post(
                    client, baseUrl + "/api/v1/workers/w-2/failure", "{\"reason\":\"gpu hang\"}");
            assertEquals(200, failResp.statusCode(), "POST /workers/w-2/failure 200");
            assertContains(failResp.body(), "\"workerId\":\"w-2\"", "failure report workerId");
            assertContains(failResp.body(), "\"workerState\":\"ERROR\"", "failure report ERROR state");
            assertContains(failResp.body(), "\"affectedSessionIds\":[\"" + sessionId + "\"]", "affectedSessionIds");
            assertContains(failResp.body(), "\"recoveredSessionIds\":[\"" + sessionId + "\"]", "recoveredSessionIds");
            assertContains(failResp.body(), "\"failedSessionIds\":[]", "failedSessionIds empty");

            HttpResponse<String> unknownWorkerResp = post(
                    client, baseUrl + "/api/v1/workers/w-missing/failure", "{}");
            assertEquals(404, unknownWorkerResp.statusCode(), "unknown worker failure 404");

            HttpResponse<String> sessionResp = get(client, baseUrl + "/api/v1/sessions/" + sessionId);
            assertEquals(200, sessionResp.statusCode(), "GET /sessions/{id} 200");
            assertContains(sessionResp.body(), "\"sessionId\":\"" + sessionId + "\"", "sessionId in view");
            assertContains(sessionResp.body(), "\"sessionState\":\"PREFILLING\"", "sessionState in view");
            assertContains(sessionResp.body(), "\"recoveryCount\":1", "recoveryCount in view");

            HttpResponse<String> unknownSessionResp = get(client, baseUrl + "/api/v1/sessions/sess-unknown");
            assertEquals(404, unknownSessionResp.statusCode(), "unknown session 404");
        } finally {
            server.stop();
        }
    }

    private static void testLiveCppMockWorkerRecovery() throws Exception {
        Path projectRoot = findProjectRoot();
        Path mockWorker = projectRoot.resolve(MOCK_WORKER_RELATIVE);
        if (!Files.isRegularFile(mockWorker)) {
            System.out.println("  [SKIP] Mock worker not found: " + mockWorker);
            return;
        }

        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), new ByteTokenizerService());
        int totalLayers = 4;
        long weightsBytes = 8L * GIB;
        long globalsBytes = 128L * MIB;
        long kvBytes = 128L * MIB;
        orchestrator.setModelDefaults(totalLayers, weightsBytes, globalsBytes, kvBytes);

        LocalWorkerPipeline.Config cfg = new LocalWorkerPipeline.Config(
                LocalWorkerPipeline.Mode.MOCK,
                mockWorker,
                null,
                5,
                totalLayers,
                weightsBytes,
                globalsBytes,
                kvBytes,
                1,
                null);
        LocalWorkerPipeline pipeline = new LocalWorkerPipeline(cfg, orchestrator, projectRoot);
        pipeline.registerWorkers();
        orchestrator.setDispatcher(pipeline);

        try {
            int maxTokens = 500;
            JobSubmissionResult sub = orchestrator.submitJob(
                    "mock-llama",
                    "Distributed recovery over TCP ring",
                    totalLayers,
                    weightsBytes,
                    globalsBytes,
                    kvBytes,
                    SamplingConfig.greedyDefault(),
                    new StopConfig(List.of(), maxTokens, List.of()));
            String sessionId = sub.sessionId();

            PipelineAssignment initialPipeline = orchestrator.getSessionPipeline(sessionId).orElseThrow();
            assertEquals(4, initialPipeline.stages().size(), "initial 4 stages out of 5 workers");
            String victimWorkerId = initialPipeline.stages().get(2).workerId();

            List<TokenChunkPayload> chunks = Collections.synchronizedList(new ArrayList<>());
            CountDownLatch sessionClosed = new CountDownLatch(1);
            AtomicBoolean killTriggered = new AtomicBoolean(false);
            AtomicBoolean killed = new AtomicBoolean(false);

            try (AutoCloseable _ = orchestrator.subscribeTokens(
                    sessionId,
                    chunk -> {
                        chunks.add(chunk);
                        if (chunks.size() >= 2 && killTriggered.compareAndSet(false, true)) {
                            killed.set(pipeline.terminateWorkerProcess(sessionId, victimWorkerId));
                        }
                    },
                    sessionClosed::countDown)) {

                assertTrue(sessionClosed.await(20, TimeUnit.SECONDS),
                        "timed out waiting for recovered live session to complete");
                assertTrue(killed.get(), "killed live mock worker process " + victimWorkerId);
            }

            assertEquals(SessionState.COMPLETED, orchestrator.getSessionState(sessionId).orElseThrow(),
                    "live session COMPLETED after worker kill");

            ExecutionSummary summary = orchestrator.getExecutionSummary(sessionId).orElseThrow();
            assertTrue(summary.recoveryCount() >= 1,
                    "live recoveryCount >= 1, got " + summary.recoveryCount());
            assertEquals(maxTokens, summary.generatedTokens(), "live generatedTokens == maxTokens");
            assertEquals(FinishReason.MAX_TOKENS, summary.finishReason(), "live finishReason MAX_TOKENS");

            assertEquals(maxTokens, chunks.size(), "received all " + maxTokens + " chunks across recovery");
            int promptTokenCount = orchestrator.getPromptTokenCount(sessionId).orElseThrow();
            assertTrue(chunks.getFirst().sequencePos() >= promptTokenCount,
                    "first sequencePos >= promptTokenCount (" + promptTokenCount + "), got "
                            + chunks.getFirst().sequencePos());
            for (int i = 1; i < chunks.size(); i++) {
                assertTrue(chunks.get(i).sequencePos() > chunks.get(i - 1).sequencePos(),
                        "strictly increasing sequencePos at " + i + ": "
                                + chunks.get(i - 1).sequencePos() + " -> " + chunks.get(i).sequencePos());
            }
            assertTrue(chunks.getLast().isFinal(), "final chunk marked isFinal");

            WorkerState victimState = orchestrator.listWorkers().stream()
                    .filter(w -> w.workerId().equals(victimWorkerId))
                    .findFirst()
                    .orElseThrow()
                    .state();
            assertEquals(WorkerState.ERROR, victimState, "killed worker marked ERROR");

            PipelineAssignment finalPipeline = orchestrator.getSessionPipeline(sessionId).orElseThrow();
            assertTrue(!pipelineHasWorker(finalPipeline, victimWorkerId),
                    "final pipeline excludes killed worker " + victimWorkerId);
        } finally {
            pipeline.close();
        }
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static void registerWorkers(JobOrchestrator orchestrator, int count, long vramTotalBytes) {
        Instant now = Instant.now();
        for (int i = 1; i <= count; i++) {
            orchestrator.registerWorker(new WorkerSnapshot(
                    "w-" + i,
                    WorkerState.AVAILABLE,
                    vramTotalBytes,
                    0L,
                    64L * GIB,
                    48L * GIB,
                    0,
                    2,
                    "127.0.0.1",
                    5000 + i,
                    now), "MOCK");
        }
    }

    private static TokenizerService stubTokenizer(int[] promptTokens, Map<Integer, String> vocab) {
        return new TokenizerService() {
            @Override
            public int[] tokenize(String modelId, String rawPrompt, boolean addSpecial) {
                return promptTokens.clone();
            }

            @Override
            public String detokenize(String modelId, int[] tokenIds) {
                StringBuilder sb = new StringBuilder();
                for (int id : tokenIds) {
                    sb.append(vocab.getOrDefault(id, ""));
                }
                return sb.toString();
            }
        };
    }

    private static boolean pipelineHasWorker(PipelineAssignment pipeline, String workerId) {
        for (ShardAssignment stage : pipeline.stages()) {
            if (stage.workerId().equals(workerId)) {
                return true;
            }
        }
        return false;
    }

    private static Path findProjectRoot() {
        Path current = Path.of("").toAbsolutePath().normalize();
        while (current != null) {
            if (Files.isRegularFile(current.resolve(MOCK_WORKER_RELATIVE))) {
                return current;
            }
            current = current.getParent();
        }
        return Path.of("").toAbsolutePath().normalize();
    }

    private static List<String> readSseDataLines(InputStream body) {
        List<String> frames = new ArrayList<>();
        try (InputStream in = body;
             BufferedReader reader = new BufferedReader(new InputStreamReader(in, StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (line.startsWith("data: ")) {
                    frames.add(line.substring("data: ".length()).trim());
                }
            }
        } catch (IOException ex) {
            throw new RuntimeException(ex);
        }
        return frames;
    }

    private static HttpResponse<String> get(HttpClient client, String url)
            throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .timeout(Duration.ofSeconds(5))
                .GET()
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> post(HttpClient client, String url, String json)
            throws IOException, InterruptedException {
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
            ex.printStackTrace(System.out);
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

    private static void assertArrayEquals(int[] expected, int[] actual, String label) {
        if (!java.util.Arrays.equals(expected, actual)) {
            throw new AssertionError(label + ": expected " + java.util.Arrays.toString(expected)
                    + " but got " + java.util.Arrays.toString(actual));
        }
    }

    private static void assertContains(String haystack, String needle, String label) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(label + ": expected to contain <" + needle + "> in <" + haystack + ">");
        }
    }
}
