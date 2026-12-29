package com.gpumesh;

import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.JobOrchestrator.JobSubmissionResult;
import com.gpumesh.control.JobOrchestrator.TokenChunkPayload;
import com.gpumesh.model.DomainTypes.ExecutionStatus;
import com.gpumesh.model.DomainTypes.ExecutionSummary;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.telemetry.TelemetryHub;
import com.gpumesh.tokenizer.SidecarTokenizerService;
import com.gpumesh.tokenizer.TokenizerService;

import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Standalone Java 25 test suite for Milestone 5 Coordinator-side tokenization,
 * UTF-8 detokenization, stop-sequence enforcement, and the live C++ llama.cpp sidecar.
 */
public final class TokenizerControlPlaneTest {

    private static final long GIB = 1024L * 1024L * 1024L;
    private static final long MIB = 1024L * 1024L;

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=== GPUmesh Tokenizer Control Plane Test (Java " + System.getProperty("java.version") + ") ===");

        run("Pure Java: stub TokenizerService prompt count, detokenization, and stopSequences",
                TokenizerControlPlaneTest::testPureJavaStubTokenizer);
        run("Pure Java: cross-token split stop sequence trimming and completion",
                TokenizerControlPlaneTest::testCrossTokenSplitStopSequence);
        run("Live C++ Sidecar: tokenize, detokenize round-trip, and end-to-end JobOrchestrator session",
                TokenizerControlPlaneTest::testLiveCppSidecar);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testPureJavaStubTokenizer() throws Exception {
        Map<Integer, String> vocab = Map.of(
                201, " Paris",
                202, " is",
                203, " niceSTOP",
                204, " ignored"
        );
        TokenizerService stub = new TokenizerService() {
            @Override
            public int[] tokenize(String modelId, String rawPrompt, boolean addSpecial) {
                assertEquals("llama-3.2-1b", modelId, "modelId passed to tokenize");
                assertTrue(addSpecial, "addSpecial=true expected for prompt tokenization");
                return new int[]{101, 102, 103, 104, 105};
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

        JobOrchestrator orchestrator = new JobOrchestrator(new PipelineScheduler(), new TelemetryHub(), stub);
        registerWorker(orchestrator, "w-stub-1");

        JobSubmissionResult sub = orchestrator.submitJob(
                "llama-3.2-1b",
                "The capital of France is",
                16,
                2L * GIB,
                256L * MIB,
                512L * MIB,
                SamplingConfig.greedyDefault(),
                new StopConfig(List.of(2), 32, List.of("STOP")));

        assertEquals(SessionState.PREFILLING, sub.state(), "initial state PREFILLING");
        assertEquals(5, orchestrator.getPromptTokenCount(sub.sessionId()).orElseThrow(), "promptTokenCount");
        assertArrayEquals(new int[]{101, 102, 103, 104, 105},
                orchestrator.getPromptTokens(sub.sessionId()).orElseThrow(), "promptTokens");

        List<TokenChunkPayload> received = new ArrayList<>();
        AtomicBoolean closed = new AtomicBoolean(false);
        try (AutoCloseable _ = orchestrator.subscribeTokens(sub.sessionId(), received::add, () -> closed.set(true))) {
            Instant t1 = Instant.now().plusMillis(10);
            Instant t2 = t1.plusMillis(10);
            Instant t3 = t2.plusMillis(10);
            Instant t4 = t3.plusMillis(10);

            orchestrator.ingestTokenEvent(sub.sessionId(), new TokenEvent(201, 0, false, FinishReason.UNSPECIFIED, t1));
            orchestrator.ingestTokenEvent(sub.sessionId(), new TokenEvent(202, 1, false, FinishReason.UNSPECIFIED, t2), "");
            orchestrator.ingestTokenEvent(sub.sessionId(), new TokenEvent(203, 2, false, FinishReason.UNSPECIFIED, t3));
            // Must be ignored because STOP already terminated the session.
            orchestrator.ingestTokenEvent(sub.sessionId(), new TokenEvent(204, 3, true, FinishReason.EOS_TOKEN, t4));
        }

        assertEquals(3, received.size(), "exact chunk count before stop");
        assertTrue(closed.get(), "subscriber closed on stop sequence");

        StringBuilder fullText = new StringBuilder();
        for (TokenChunkPayload chunk : received) {
            fullText.append(chunk.textChunk());
        }
        assertEquals(" Paris is nice", fullText.toString(), "detokenized text with trimmed stop sequence");
        assertEquals(" nice", received.get(2).textChunk(), "final chunk trimmed");
        assertTrue(received.get(2).isFinal(), "final chunk marked isFinal");
        assertEquals(FinishReason.STOP_SEQUENCE, received.get(2).finishReason(), "final chunk finishReason");
        assertEquals(SessionState.COMPLETED, orchestrator.getSessionState(sub.sessionId()).orElseThrow(),
                "session state COMPLETED");

        ExecutionSummary summary = orchestrator.getExecutionSummary(sub.sessionId()).orElseThrow();
        assertEquals(5, summary.promptTokens(), "ExecutionSummary promptTokens");
        assertEquals(3, summary.generatedTokens(), "ExecutionSummary generatedTokens");
        assertEquals(ExecutionStatus.COMPLETED, summary.status(), "ExecutionSummary status");
        assertEquals(FinishReason.STOP_SEQUENCE, summary.finishReason(), "ExecutionSummary finishReason");
    }

    private static void testCrossTokenSplitStopSequence() throws Exception {
        Map<Integer, String> vocab = Map.of(
                301, "Hello ",
                302, "ST",
                303, "OP!"
        );
        TokenizerService stub = new TokenizerService() {
            @Override
            public int[] tokenize(String modelId, String rawPrompt, boolean addSpecial) {
                return new int[]{1, 2, 3};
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

        JobOrchestrator orchestrator = new JobOrchestrator(new PipelineScheduler(), new TelemetryHub(), stub);
        registerWorker(orchestrator, "w-split-1");

        JobSubmissionResult sub = orchestrator.submitJob(
                "llama-3.2-1b",
                "Greet",
                16,
                2L * GIB,
                256L * MIB,
                512L * MIB,
                SamplingConfig.greedyDefault(),
                new StopConfig(List.of(2), 16, List.of("STOP")));

        List<TokenChunkPayload> received = new ArrayList<>();
        try (AutoCloseable _ = orchestrator.subscribeTokens(sub.sessionId(), received::add)) {
            Instant base = Instant.now().plusMillis(5);
            orchestrator.ingestTokenEvent(sub.sessionId(), new TokenEvent(301, 0, false, FinishReason.UNSPECIFIED, base));
            orchestrator.ingestTokenEvent(sub.sessionId(), new TokenEvent(302, 1, false, FinishReason.UNSPECIFIED, base.plusMillis(5)));
            orchestrator.ingestTokenEvent(sub.sessionId(), new TokenEvent(303, 2, false, FinishReason.UNSPECIFIED, base.plusMillis(10)));
        }

        assertEquals(3, received.size(), "3 chunks emitted");
        assertEquals("", received.get(2).textChunk(), "no suffix emitted after already-streamed prefix");
        assertTrue(received.get(2).isFinal(), "final flag set on split stop match");
        assertEquals(FinishReason.STOP_SEQUENCE, received.get(2).finishReason(), "STOP_SEQUENCE reason");
        assertEquals(SessionState.COMPLETED, orchestrator.getSessionState(sub.sessionId()).orElseThrow(),
                "session completed on split stop");
    }

    private static void testLiveCppSidecar() throws Exception {
        Path repoRoot = findRepoRoot();
        String sidecarOverride = System.getProperty("gpumesh.sidecar.exe");
        Path sidecarExe = (sidecarOverride != null && !sidecarOverride.isBlank())
                ? Path.of(sidecarOverride.trim())
                : repoRoot.resolve("backend/gpumesh-server/native-tokenizer/build/gpumesh_tokenizer_sidecar.exe");
        Path modelGguf = repoRoot.resolve("models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf");

        if (!Files.isRegularFile(sidecarExe) || !Files.isRegularFile(modelGguf)) {
            System.out.println("  [SKIP] Live C++ sidecar binary or test GGUF not found ("
                    + sidecarExe + ", " + modelGguf + ")");
            return;
        }

        SidecarTokenizerService closedSidecar;
        try (SidecarTokenizerService sidecar = new SidecarTokenizerService(sidecarExe, modelGguf)) {
            closedSidecar = sidecar;
            assertTrue(sidecar.isNativeSidecar(), "isNativeSidecar must be true");
            sidecar.ping();

            String prompt = "The capital of France is";
            int[] promptTokens = sidecar.tokenize("Llama-3.2-1B", prompt, true);
            assertTrue(promptTokens.length >= 5, "expected >= 5 tokens for prompt, got " + promptTokens.length);
            for (int tok : promptTokens) {
                assertTrue(tok >= 0, "token ID must be non-negative INT32, got " + tok);
            }

            String roundTrip = sidecar.detokenize("Llama-3.2-1B", promptTokens);
            assertEquals(prompt, roundTrip, "tokenize -> detokenize round-trip");

            int[] templatePromptTokens = sidecar.tokenizePrompt("Llama-3.2-1B", prompt);
            assertTrue(templatePromptTokens.length > promptTokens.length,
                    "Coordinator prompt tokens must include the model chat template, got "
                            + templatePromptTokens.length + " vs raw " + promptTokens.length);
            assertEquals(promptTokens[0], templatePromptTokens[0], "template prompt preserves BOS token");
            assertTrue(templatePromptTokens[1] != promptTokens[0],
                    "template prompt must not emit a duplicate BOS token");

            // Embedded NUL in chat text is rejected by the sidecar; tokenizePrompt falls back cleanly.
            int[] rawNulTokens = sidecar.tokenize("Llama-3.2-1B", "hello\0world", true);
            int[] nulFallbackTokens = sidecar.tokenizePrompt("Llama-3.2-1B", "hello\0world");
            assertArrayEquals(rawNulTokens, nulFallbackTokens,
                    "embedded NUL prompt falls back cleanly without truncation");

            int[] completionTokens = sidecar.tokenize("Llama-3.2-1B", " Paris.", false);
            assertTrue(completionTokens.length >= 2, "expected >= 2 completion tokens for ' Paris.'");
            assertEquals(" Paris.", sidecar.detokenize("Llama-3.2-1B", completionTokens), "completion round-trip");

            JobOrchestrator orchestrator = new JobOrchestrator(new PipelineScheduler(), new TelemetryHub(), sidecar);
            registerWorker(orchestrator, "w-live-1");

            SamplingConfig jobSampling = SamplingConfig.greedyDefault();
            StopConfig jobStop = new StopConfig(List.of(128009), 32, List.of("."));
            int[] guidedPromptTokens = sidecar.tokenizePrompt("Llama-3.2-1B", prompt, jobSampling, jobStop);
            assertTrue(guidedPromptTokens.length > templatePromptTokens.length,
                    "guided prompt tokens must include Coordinator style/length system guidance");

            List<com.gpumesh.model.DomainTypes.ChatMessage> multiTurn = List.of(
                    new com.gpumesh.model.DomainTypes.ChatMessage("user", "My name is Alex."),
                    new com.gpumesh.model.DomainTypes.ChatMessage("assistant", "Nice to meet you, Alex!"),
                    new com.gpumesh.model.DomainTypes.ChatMessage("user", prompt));
            int[] multiTurnTokens = sidecar.tokenizePrompt("Llama-3.2-1B", prompt, jobSampling, jobStop, multiTurn);
            assertTrue(multiTurnTokens.length > guidedPromptTokens.length,
                    "multi-turn prompt tokens must include prior conversation history");

            JobSubmissionResult sub = orchestrator.submitJob(
                    "Llama-3.2-1B",
                    prompt,
                    16,
                    2L * GIB,
                    256L * MIB,
                    512L * MIB,
                    jobSampling,
                    jobStop);

            assertEquals(guidedPromptTokens.length,
                    orchestrator.getPromptTokenCount(sub.sessionId()).orElseThrow(),
                    "live promptTokenCount matches sidecar guided chat-template output");

            List<TokenChunkPayload> chunks = new ArrayList<>();
            AtomicBoolean streamClosed = new AtomicBoolean(false);
            try (AutoCloseable _ = orchestrator.subscribeTokens(sub.sessionId(), chunks::add, () -> streamClosed.set(true))) {
                Instant ts = Instant.now().plusMillis(10);
                for (int i = 0; i < completionTokens.length; i++) {
                    orchestrator.ingestTokenEvent(
                            sub.sessionId(),
                            new TokenEvent(completionTokens[i], i, false, FinishReason.UNSPECIFIED, ts.plusMillis(i * 5L)));
                }
            }

            assertTrue(streamClosed.get(), "live SSE/subscriber closed on stop sequence '.'");
            assertEquals(SessionState.COMPLETED, orchestrator.getSessionState(sub.sessionId()).orElseThrow(),
                    "live session completed");

            StringBuilder combined = new StringBuilder();
            for (TokenChunkPayload chunk : chunks) {
                combined.append(chunk.textChunk());
            }
            assertEquals(" Paris", combined.toString(), "live detokenized completion trimmed at '.'");
            assertEquals(FinishReason.STOP_SEQUENCE, chunks.getLast().finishReason(), "live finishReason");

            ExecutionSummary summary = orchestrator.getExecutionSummary(sub.sessionId()).orElseThrow();
            assertEquals(guidedPromptTokens.length, summary.promptTokens(), "live ExecutionSummary promptTokens");
            assertEquals(completionTokens.length, summary.generatedTokens(), "live ExecutionSummary generatedTokens");
            assertEquals(ExecutionStatus.COMPLETED, summary.status(), "live ExecutionSummary status");
        }

        boolean threwClosed = false;
        try {
            closedSidecar.tokenizePrompt("Llama-3.2-1B", "after close");
        } catch (IllegalStateException ex) {
            threwClosed = ex.getMessage() != null && ex.getMessage().contains("closed");
        }
        assertTrue(threwClosed, "tokenizePrompt on closed sidecar throws IllegalStateException");
    }

    private static void registerWorker(JobOrchestrator orchestrator, String workerId) {
        orchestrator.registerWorker(new WorkerSnapshot(
                workerId,
                WorkerState.AVAILABLE,
                16L * GIB,
                1L * GIB,
                64L * GIB,
                48L * GIB,
                0,
                4,
                "127.0.0.1",
                5001,
                Instant.now()), "CUDA");
    }

    private static Path findRepoRoot() {
        Path cursor = Path.of("").toAbsolutePath().normalize();
        while (cursor != null) {
            if (Files.isDirectory(cursor.resolve("backend/gpumesh-server"))
                    && Files.isDirectory(cursor.resolve("compute-engine"))) {
                return cursor;
            }
            cursor = cursor.getParent();
        }
        return Path.of("").toAbsolutePath().normalize();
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

    private static void assertArrayEquals(int[] expected, int[] actual, String label) {
        if (!Arrays.equals(expected, actual)) {
            throw new AssertionError(label + ": expected " + Arrays.toString(expected)
                    + " but got " + Arrays.toString(actual));
        }
    }
}
