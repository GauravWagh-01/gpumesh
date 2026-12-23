package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.JobOrchestrator.JobDispatch;
import com.gpumesh.control.JobOrchestrator.JobDispatcher;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.CommitAction;
import com.gpumesh.control.TokenCommitManager.CommitResult;
import com.gpumesh.control.TokenCommitManager.FlushResult;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.telemetry.TelemetryHub;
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
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Standalone Java 25 invariant verification suite for GPUmesh v2.1 (v2-M1 exit gate).
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class V2InvariantSelfTest {

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;

    private static int passed = 0;
    private static int failed = 0;

    private V2InvariantSelfTest() {
    }

    public static void main(String[] args) {
        System.out.println("=== GPUmesh v2 Invariant Self-Test (Java " + System.getProperty("java.version") + ") ===");

        run("End-to-end v2 sessions -> messages -> TokenCommitManager SSE stream -> Last-Event-ID replay",
                V2InvariantSelfTest::testEndToEndV2SessionStreamAndReconnect);
        run("INV-1/INV-2: maxTokens and eosTokenIds stop boundaries and finish reason reporting",
                V2InvariantSelfTest::testStopBoundariesAndFinishReasons);
        run("INV-4: Signed int32 token IDs preserved through TokenCommitManager",
                V2InvariantSelfTest::testSignedInt32TokenIds);
        run("INV-6: Coordinator-side tokenization (raw prompt on REST, tokenized in Coordinator)",
                V2InvariantSelfTest::testCoordinatorSideTokenization);
        run("INV-9: Session-level recovery preserves committed tokens and recoveryCount",
                V2InvariantSelfTest::testSessionLevelRecoveryPreservesTokens);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testEndToEndV2SessionStreamAndReconnect() throws Exception {
        Map<Integer, String> vocab = Map.of(
                100, "Hello",
                101, " from",
                102, " GPUmesh",
                103, "!",
                104, " Turn",
                105, " two"
        );
        TokenizerService tokenizer = stubTokenizer(new int[]{1, 2, 3}, vocab);
        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), tokenizer);
        registerWorkers(orchestrator, 4, 8L * GIB);

        CountDownLatch turn2Release = new CountDownLatch(1);
        AtomicInteger dispatchSeq = new AtomicInteger(0);
        orchestrator.setDispatcher(dispatch -> {
            int turnNum = dispatchSeq.incrementAndGet();
            Thread.ofVirtual().name("mock-v2-worker-" + turnNum).start(() -> {
                try {
                    Instant t0 = Instant.now().plusMillis(5);
                    if (turnNum == 1) {
                        Thread.sleep(25);
                        orchestrator.recordTokenEvent(dispatch.sessionId(),
                                new TokenEvent(100, 0, false, FinishReason.UNSPECIFIED, t0));
                        orchestrator.recordTokenEvent(dispatch.sessionId(),
                                new TokenEvent(101, 1, false, FinishReason.UNSPECIFIED, t0.plusMillis(5)));
                        orchestrator.recordTokenEvent(dispatch.sessionId(),
                                new TokenEvent(102, 2, false, FinishReason.UNSPECIFIED, t0.plusMillis(10)));
                        orchestrator.recordTokenEvent(dispatch.sessionId(),
                                new TokenEvent(103, 3, true, FinishReason.MAX_TOKENS, t0.plusMillis(15)));
                    } else {
                        turn2Release.await(5, TimeUnit.SECONDS);
                        orchestrator.recordTokenEvent(dispatch.sessionId(),
                                new TokenEvent(104, 0, false, FinishReason.UNSPECIFIED, t0));
                        orchestrator.recordTokenEvent(dispatch.sessionId(),
                                new TokenEvent(105, 1, true, FinishReason.EOS_TOKEN, t0.plusMillis(5)));
                    }
                } catch (InterruptedException ex) {
                    Thread.currentThread().interrupt();
                }
            });
        });

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            String createBody = "{"
                    + "\"modelId\":\"llama-3.2-1b-instruct\","
                    + "\"nCtx\":4096,"
                    + "\"samplingConfig\":{\"temperature\":0.0,\"greedy\":true},"
                    + "\"stopConfig\":{\"maxTokens\":4,\"eosTokenIds\":[105]},"
                    + "\"totalLayers\":16,"
                    + "\"weightsBytes\":" + (4L * GIB) + ","
                    + "\"globalsBytes\":" + (128L * MIB) + ","
                    + "\"kvBytes\":" + (256L * MIB)
                    + "}";
            HttpResponse<String> createResp = post(client, baseUrl + "/api/v1/sessions", createBody, null);
            assertEquals(201, createResp.statusCode(), "POST /api/v1/sessions 201");
            String sessionId = extractJsonString(createResp.body(), "sessionId");
            assertTrue(sessionId != null && !sessionId.isBlank(), "sessionId generated");
            assertContains(createResp.body(), "\"sessionState\":\"CREATED\"", "initial CREATED state");

            HttpResponse<String> msg1Resp = post(client,
                    baseUrl + "/api/v1/sessions/" + sessionId + "/messages",
                    "{\"prompt\":\"Say hello\"}",
                    "v2-e2e-k1");
            assertEquals(202, msg1Resp.statusCode(), "turn 1 accepted 202");
            String turn1Id = extractJsonString(msg1Resp.body(), "turnId");
            assertContains(msg1Resp.body(), "\"nextTokenIndex\":1", "turn 1 starts at tokenIndex 1");

            // Stream turn 1 live and verify id: <sessionId>:<N>, event: token, event: complete
            HttpResponse<String> stream1 = getSse(client, baseUrl + "/api/v1/sessions/" + sessionId + "/stream", null);
            assertEquals(200, stream1.statusCode(), "SSE stream 200");
            String body1 = stream1.body();
            for (int i = 1; i <= 4; i++) {
                assertContains(body1, "event: token", "event: token present for " + i);
                assertContains(body1, "id: " + sessionId + ":" + i, "id: <sessionId>:" + i);
            }
            assertContains(body1, "\"text\":\"Hello\"", "token 1 text");
            assertContains(body1, "\"text\":\"!\"", "token 4 text");
            assertContains(body1, "event: complete", "event: complete emitted");
            assertContains(body1, "\"turnId\":\"" + turn1Id + "\"", "complete includes turnId");
            assertContains(body1, "\"finishReason\":\"MAX_TOKENS\"", "complete includes MAX_TOKENS");

            // Last-Event-ID reconnect replays only > 2 + event: complete
            HttpResponse<String> replayResp = getSse(
                    client, baseUrl + "/api/v1/sessions/" + sessionId + "/stream", sessionId + ":2");
            assertEquals(200, replayResp.statusCode(), "reconnect replay 200");
            assertTrue(!replayResp.body().contains("id: " + sessionId + ":1"), "does not replay token 1");
            assertTrue(!replayResp.body().contains("id: " + sessionId + ":2"), "does not replay token 2");
            assertContains(replayResp.body(), "id: " + sessionId + ":3", "replays token 3");
            assertContains(replayResp.body(), "id: " + sessionId + ":4", "replays token 4");
            assertContains(replayResp.body(), "event: complete", "replays event: complete");

            // Invalid / mismatched Last-Event-ID -> 400
            HttpResponse<String> badIdResp = getSse(
                    client, baseUrl + "/api/v1/sessions/" + sessionId + "/stream", "other-session:1");
            assertEquals(400, badIdResp.statusCode(), "mismatched Last-Event-ID returns 400");

            // RESUME_GAP -> event: reset
            HttpResponse<String> gapResp = getSse(
                    client, baseUrl + "/api/v1/sessions/" + sessionId + "/stream", sessionId + ":50");
            assertEquals(200, gapResp.statusCode(), "gap replay 200");
            assertContains(gapResp.body(), "event: reset", "gap emits event: reset");
            assertContains(gapResp.body(), "\"reason\":\"RESUME_GAP\"", "gap emits RESUME_GAP");

            // Turn 2 starts monotonically at index 5, and concurrent active turn returns 409
            HttpResponse<String> msg2Resp = post(client,
                    baseUrl + "/api/v1/sessions/" + sessionId + "/messages",
                    "{\"prompt\":\"Continue\",\"stopConfig\":{\"maxTokens\":4,\"eosTokenIds\":[105]}}",
                    "v2-e2e-k2");
            assertEquals(202, msg2Resp.statusCode(), "turn 2 accepted 202");
            assertContains(msg2Resp.body(), "\"nextTokenIndex\":5", "turn 2 resumes monotonically at 5");

            HttpResponse<String> concurrentResp = post(client,
                    baseUrl + "/api/v1/sessions/" + sessionId + "/messages",
                    "{\"prompt\":\"Should conflict\"}",
                    "v2-e2e-k2-conflict");
            assertEquals(409, concurrentResp.statusCode(), "single active turn enforced with 409");

            turn2Release.countDown();
            HttpResponse<String> stream2 = getSse(
                    client, baseUrl + "/api/v1/sessions/" + sessionId + "/stream", sessionId + ":4");
            assertEquals(200, stream2.statusCode(), "turn 2 SSE stream 200");
            assertContains(stream2.body(), "id: " + sessionId + ":5", "turn 2 token 5");
            assertContains(stream2.body(), "id: " + sessionId + ":6", "turn 2 token 6");
            assertContains(stream2.body(), "\"finishReason\":\"EOS_TOKEN\"", "turn 2 EOS_TOKEN");

            // Evict session via DELETE
            HttpResponse<String> delResp = delete(client, baseUrl + "/api/v1/sessions/" + sessionId);
            assertEquals(200, delResp.statusCode(), "DELETE session 200");
            assertContains(delResp.body(), "\"sessionState\":\"EVICTED\"", "DELETE EVICTED");
        } finally {
            server.stop();
        }
    }

    private static void testStopBoundariesAndFinishReasons() throws Exception {
        Map<Integer, String> vocab = Map.of(
                10, "A",
                11, "B",
                12, "C",
                13, "D",
                2, ""
        );
        TokenizerService tokenizer = stubTokenizer(new int[]{1, 2}, vocab);
        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), tokenizer);
        registerWorkers(orchestrator, 2, 8L * GIB);

        orchestrator.setDispatcher(dispatch -> {
            int maxTokens = dispatch.stop().maxTokens();
            List<Integer> eosIds = dispatch.stop().eosTokenIds();
            Instant t0 = Instant.now().plusMillis(5);
            int[] candidateTokens = eosIds.contains(2) && maxTokens > 3
                    ? new int[]{10, 2, 11, 12}
                    : new int[]{10, 11, 12, 13};
            int emitted = 0;
            for (int i = 0; i < candidateTokens.length; i++) {
                int tok = candidateTokens[i];
                boolean hitEos = eosIds.contains(tok);
                boolean hitMax = (emitted + 1) >= maxTokens;
                boolean isFinal = hitEos || hitMax;
                FinishReason reason = hitEos
                        ? FinishReason.EOS_TOKEN
                        : (hitMax ? FinishReason.MAX_TOKENS : FinishReason.UNSPECIFIED);
                orchestrator.recordTokenEvent(
                        dispatch.sessionId(),
                        new TokenEvent(tok, i, isFinal, reason, t0.plusMillis(i * 5L)));
                emitted++;
                if (isFinal) {
                    // Attempt an extra post-stop token to confirm coordinator discards anything after stop.
                    orchestrator.recordTokenEvent(
                            dispatch.sessionId(),
                            new TokenEvent(13, i + 1, true, FinishReason.MAX_TOKENS, t0.plusMillis((i + 1) * 5L)));
                    break;
                }
            }
        });

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            // Case 1: maxTokens = 3 -> stops at 3 with MAX_TOKENS
            HttpResponse<String> s1 = post(client, baseUrl + "/api/v1/sessions",
                    "{\"modelId\":\"llama-3.2-1b\",\"stopConfig\":{\"maxTokens\":3,\"eosTokenIds\":[999]},"
                            + "\"totalLayers\":16,\"weightsBytes\":" + (4L * GIB) + "}",
                    null);
            String s1Id = extractJsonString(s1.body(), "sessionId");
            post(client, baseUrl + "/api/v1/sessions/" + s1Id + "/messages",
                    "{\"prompt\":\"Max tokens test\"}", "stop-max-1");

            HttpResponse<String> stream1 = getSse(client, baseUrl + "/api/v1/sessions/" + s1Id + "/stream", null);
            assertContains(stream1.body(), "id: " + s1Id + ":3", "stopped at 3rd token");
            assertTrue(!stream1.body().contains("id: " + s1Id + ":4"), "no 4th token emitted past maxTokens");
            assertContains(stream1.body(), "\"finishReason\":\"MAX_TOKENS\"", "MAX_TOKENS reported");

            HttpResponse<String> sum1 = get(client, baseUrl + "/api/v1/sessions/" + s1Id);
            assertContains(sum1.body(), "\"generatedTokens\":3", "summary generatedTokens == 3");
            assertContains(sum1.body(), "\"finishReason\":\"MAX_TOKENS\"", "summary finishReason == MAX_TOKENS");

            // Case 2: eosTokenIds = [2] stops before maxTokens = 16 with EOS_TOKEN
            HttpResponse<String> s2 = post(client, baseUrl + "/api/v1/sessions",
                    "{\"modelId\":\"llama-3.2-1b\",\"stopConfig\":{\"maxTokens\":16,\"eosTokenIds\":[2]},"
                            + "\"totalLayers\":16,\"weightsBytes\":" + (4L * GIB) + "}",
                    null);
            String s2Id = extractJsonString(s2.body(), "sessionId");
            post(client, baseUrl + "/api/v1/sessions/" + s2Id + "/messages",
                    "{\"prompt\":\"EOS test\"}", "stop-eos-1");

            HttpResponse<String> stream2 = getSse(client, baseUrl + "/api/v1/sessions/" + s2Id + "/stream", null);
            assertContains(stream2.body(), "id: " + s2Id + ":2", "stopped at 2nd token (EOS)");
            assertTrue(!stream2.body().contains("id: " + s2Id + ":3"), "no 3rd token emitted past EOS");
            assertContains(stream2.body(), "\"finishReason\":\"EOS_TOKEN\"", "EOS_TOKEN reported");

            HttpResponse<String> sum2 = get(client, baseUrl + "/api/v1/sessions/" + s2Id);
            assertContains(sum2.body(), "\"generatedTokens\":2", "summary generatedTokens == 2");
            assertContains(sum2.body(), "\"finishReason\":\"EOS_TOKEN\"", "summary finishReason == EOS_TOKEN");
        } finally {
            server.stop();
        }
    }

    private static void testSignedInt32TokenIds() {
        List<int[]> persistedBatches = new ArrayList<>();
        TokenCommitManager manager = new TokenCommitManager(
                (_, _) -> { },
                (_, _, _, tokenIds, _) -> persistedBatches.add(tokenIds.clone()));

        manager.createSession("inv4-sess", 1L);
        manager.startTurn("inv4-sess", "turn-inv4");

        int[] expectedIds = new int[]{0, 1, 128001, 128009, Integer.MAX_VALUE};
        for (int i = 0; i < expectedIds.length; i++) {
            long idx = i + 1L;
            FinishReason fr = (i == expectedIds.length - 1) ? FinishReason.EOS_TOKEN : FinishReason.UNSPECIFIED;
            CommitResult res = manager.onTokenEvent("inv4-sess", "turn-inv4", 1L, idx, expectedIds[i], fr);
            assertEquals(CommitAction.COMMITTED_ACK, res.action(), "committed signed int32 token " + expectedIds[i]);
            manager.releaseToken("inv4-sess", idx, "t" + i);
        }

        // Duplicate with mismatched int32 value flags mismatch
        CommitResult mismatch = manager.onTokenEvent(
                "inv4-sess", "turn-inv4", 1L, 5L, Integer.MAX_VALUE - 1, FinishReason.EOS_TOKEN);
        assertEquals(CommitAction.DUPLICATE_ACK, mismatch.action(), "duplicate check");
        assertTrue(mismatch.duplicateTokenMismatch(), "int32 mismatch flagged");

        // Negative int32 token ID rejected
        boolean negativeRejected = false;
        try {
            manager.onTokenEvent("inv4-sess", "turn-inv4", 1L, 6L, -1, FinishReason.UNSPECIFIED);
        } catch (IllegalArgumentException expected) {
            negativeRejected = true;
        }
        assertTrue(negativeRejected, "negative tokenId rejected");

        FlushResult flush = manager.flushSession("inv4-sess");
        assertTrue(flush.success(), "flush succeeded");
        assertEquals(1, persistedBatches.size(), "one batch persisted");
        assertArrayEquals(expectedIds, persistedBatches.getFirst(), "signed int32 tokenIds preserved bit-for-bit");
    }

    private static void testCoordinatorSideTokenization() throws Exception {
        List<String> tokenizedInputs = new CopyOnWriteArrayList<>();
        List<JobDispatch> dispatches = new CopyOnWriteArrayList<>();
        Map<Integer, String> vocab = Map.of(
                501, "café",
                502, " ok"
        );
        TokenizerService recordingTokenizer = new TokenizerService() {
            @Override
            public int[] tokenize(String modelId, String rawPrompt, boolean addSpecial) {
                tokenizedInputs.add(modelId + "|" + addSpecial + "|" + rawPrompt);
                return new int[]{42, 43, 44, 45};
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

        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), recordingTokenizer);
        registerWorkers(orchestrator, 2, 8L * GIB);
        orchestrator.setDispatcher(dispatch -> {
            dispatches.add(dispatch);
            Instant t0 = Instant.now().plusMillis(5);
            orchestrator.recordTokenEvent(dispatch.sessionId(),
                    new TokenEvent(501, 0, false, FinishReason.UNSPECIFIED, t0));
            orchestrator.recordTokenEvent(dispatch.sessionId(),
                    new TokenEvent(502, 1, true, FinishReason.EOS_TOKEN, t0.plusMillis(5)));
        });

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            String rawPrompt = "Explain GPUmesh café UTF-8";
            HttpResponse<String> sessResp = post(client, baseUrl + "/api/v1/sessions",
                    "{\"modelId\":\"llama-3.2-1b\",\"totalLayers\":16,\"weightsBytes\":" + (4L * GIB) + "}",
                    null);
            String sessionId = extractJsonString(sessResp.body(), "sessionId");

            // Client sends ONLY raw prompt text over REST; Coordinator tokenizes before dispatch
            HttpResponse<String> msgResp = post(client,
                    baseUrl + "/api/v1/sessions/" + sessionId + "/messages",
                    "{\"prompt\":\"" + rawPrompt + "\"}",
                    "inv6-key-1");
            assertEquals(202, msgResp.statusCode(), "raw prompt message accepted");

            assertEquals(1, tokenizedInputs.size(), "TokenizerService invoked once inside Coordinator");
            assertEquals("llama-3.2-1b|true|" + rawPrompt, tokenizedInputs.getFirst(),
                    "exact raw prompt and addSpecial=true passed to Coordinator tokenizer");
            assertEquals(1, dispatches.size(), "one JobDispatch issued");
            assertArrayEquals(new int[]{42, 43, 44, 45}, dispatches.getFirst().promptTokens(),
                    "workers received int[] promptTokens, not raw text");

            HttpResponse<String> streamResp = getSse(client, baseUrl + "/api/v1/sessions/" + sessionId + "/stream", null);
            assertContains(streamResp.body(), "\"text\":\"café\"", "Coordinator detokenized UTF-8 token 501");
            assertContains(streamResp.body(), "\"text\":\" ok\"", "Coordinator detokenized UTF-8 token 502");
        } finally {
            server.stop();
        }
    }

    private static void testSessionLevelRecoveryPreservesTokens() throws Exception {
        Map<Integer, String> vocab = Map.of(
                200, "First",
                201, " second",
                202, " third",
                203, " fourth"
        );
        TokenizerService tokenizer = stubTokenizer(new int[]{7, 8, 9}, vocab);
        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), tokenizer);
        registerWorkers(orchestrator, 4, 6L * GIB);

        List<JobDispatch> dispatches = new CopyOnWriteArrayList<>();
        orchestrator.setDispatcher(new JobDispatcher() {
            @Override
            public void dispatch(JobDispatch dispatch) {
                dispatches.add(dispatch);
            }
        });

        CoordinatorHttpServer server = new CoordinatorHttpServer(orchestrator, "127.0.0.1", 0);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder().connectTimeout(Duration.ofSeconds(5)).build()) {
            String createBody = "{"
                    + "\"modelId\":\"llama3-8b\","
                    + "\"totalLayers\":32,"
                    + "\"weightsBytes\":" + (10L * GIB) + ","
                    + "\"globalsBytes\":" + (256L * MIB) + ","
                    + "\"kvBytes\":" + (1L * GIB) + ","
                    + "\"stopConfig\":{\"maxTokens\":4,\"eosTokenIds\":[2]}"
                    + "}";
            HttpResponse<String> sessResp = post(client, baseUrl + "/api/v1/sessions", createBody, null);
            String v2SessionId = extractJsonString(sessResp.body(), "sessionId");

            HttpResponse<String> msgResp = post(client,
                    baseUrl + "/api/v1/sessions/" + v2SessionId + "/messages",
                    "{\"prompt\":\"Recover cleanly\"}",
                    "inv9-key-1");
            assertEquals(202, msgResp.statusCode(), "POST /messages 202");
            String orchSessionId = extractJsonString(msgResp.body(), "orchestratorSessionId");
            assertTrue(orchSessionId != null && !orchSessionId.isBlank(), "orchestratorSessionId present");
            assertEquals(1, dispatches.size(), "initial dispatch issued");

            CompletableFuture<HttpResponse<String>> sseFuture = client.sendAsync(
                    HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/sessions/" + v2SessionId + "/stream"))
                            .GET()
                            .timeout(Duration.ofSeconds(10))
                            .build(),
                    HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            Thread.sleep(50);

            Instant t0 = Instant.now().plusMillis(10);
            orchestrator.recordTokenEvent(orchSessionId,
                    new TokenEvent(200, 0, false, FinishReason.UNSPECIFIED, t0));
            orchestrator.recordTokenEvent(orchSessionId,
                    new TokenEvent(201, 1, false, FinishReason.UNSPECIFIED, t0.plusMillis(5)));

            // Fail a worker in the active pipeline via HTTP
            PipelineAssignment initialPipeline = orchestrator.getSessionPipeline(orchSessionId).orElseThrow();
            String victimWorkerId = initialPipeline.stages().getLast().workerId();
            HttpResponse<String> failResp = post(client,
                    baseUrl + "/api/v1/workers/" + victimWorkerId + "/failure",
                    "{\"reason\":\"simulated node crash\"}",
                    null);
            assertEquals(200, failResp.statusCode(), "POST /workers/{id}/failure 200");
            assertContains(failResp.body(), "\"recoveredSessionIds\":[\"" + orchSessionId + "\"]",
                    "orchestrator session recovered");

            assertEquals(2, dispatches.size(), "recovery dispatch issued");
            JobDispatch recoveryDispatch = dispatches.get(1);
            assertEquals(1, recoveryDispatch.pipeline().pipelineEpoch(), "recovery pipelineEpoch == 1");
            assertTrue(!pipelineHasWorker(recoveryDispatch.pipeline(), victimWorkerId),
                    "replacement pipeline excludes failed worker");
            assertEquals(2, recoveryDispatch.sequencePosOffset(), "recovery sequencePosOffset == 2");
            assertArrayEquals(new int[]{7, 8, 9, 200, 201}, recoveryDispatch.promptTokens(),
                    "recovery replay includes prompt + 2 committed tokens");

            orchestrator.recordTokenEvent(orchSessionId,
                    new TokenEvent(202, 2, false, FinishReason.UNSPECIFIED, t0.plusMillis(15)));
            orchestrator.recordTokenEvent(orchSessionId,
                    new TokenEvent(203, 3, true, FinishReason.MAX_TOKENS, t0.plusMillis(20)));

            HttpResponse<String> streamResp = sseFuture.get(5, TimeUnit.SECONDS);
            assertEquals(200, streamResp.statusCode(), "SSE completed 200");
            for (int i = 1; i <= 4; i++) {
                assertContains(streamResp.body(), "id: " + v2SessionId + ":" + i, "monotonic tokenIndex " + i);
            }
            assertContains(streamResp.body(), "event: complete", "complete emitted after recovery");
            assertContains(streamResp.body(), "\"finishReason\":\"MAX_TOKENS\"", "MAX_TOKENS after recovery");

            HttpResponse<String> summaryResp = get(client, baseUrl + "/api/v1/sessions/" + v2SessionId);
            assertEquals(200, summaryResp.statusCode(), "GET /api/v1/sessions/{id} 200");
            assertContains(summaryResp.body(), "\"recoveryCount\":1", "recoveryCount == 1");
            assertContains(summaryResp.body(), "\"generatedTokens\":4", "generatedTokens == 4");
            assertContains(summaryResp.body(), "\"sessionState\":\"COMPLETED\"", "sessionState COMPLETED");
        } finally {
            server.stop();
        }
    }

    // -----------------------------------------------------------------------
    // Helpers
    // -----------------------------------------------------------------------

    private static void registerWorkers(JobOrchestrator orchestrator, int count, long vramBytes) {
        Instant now = Instant.now();
        for (int i = 1; i <= count; i++) {
            orchestrator.registerWorker(new WorkerSnapshot(
                    "w-" + i,
                    WorkerState.AVAILABLE,
                    vramBytes,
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

    private static HttpResponse<String> get(HttpClient client, String url) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .GET()
                .timeout(Duration.ofSeconds(5))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> getSse(HttpClient client, String url, String lastEventId) throws Exception {
        HttpRequest.Builder builder = HttpRequest.newBuilder(URI.create(url))
                .header("Accept", "text/event-stream")
                .GET()
                .timeout(Duration.ofSeconds(8));
        if (lastEventId != null) {
            builder.header("Last-Event-ID", lastEventId);
        }
        return client.send(builder.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> post(
            HttpClient client,
            String url,
            String json,
            String idempotencyKey
    ) throws Exception {
        HttpRequest.Builder builder = HttpRequest.newBuilder(URI.create(url))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json, StandardCharsets.UTF_8))
                .timeout(Duration.ofSeconds(5));
        if (idempotencyKey != null) {
            builder.header("Idempotency-Key", idempotencyKey);
        }
        return client.send(builder.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> delete(HttpClient client, String url) throws Exception {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .DELETE()
                .timeout(Duration.ofSeconds(5))
                .build();
        return client.send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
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

    private static void assertArrayEquals(int[] expected, int[] actual, String message) {
        if (!Arrays.equals(expected, actual)) {
            throw new AssertionError(message + " (expected=" + Arrays.toString(expected)
                    + ", actual=" + Arrays.toString(actual) + ")");
        }
    }

    private static void assertContains(String haystack, String needle, String message) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(message + " (missing '" + needle + "' in: " + haystack + ")");
        }
    }
}
