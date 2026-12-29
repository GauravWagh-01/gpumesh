package com.gpumesh.control;

import com.gpumesh.control.JobOrchestrator.JobDispatch;
import com.gpumesh.control.JobOrchestrator.JobDispatcher;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStreamReader;
import java.net.ServerSocket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Local worker pipeline dispatcher for the GPUmesh Coordinator.
 *
 * <p>Registers {@code N} logical worker slots in the {@link JobOrchestrator}, lets
 * {@code PipelineScheduler} plan the stage layout, then starts one C++ worker process
 * per pipeline stage. The FIRST (or SINGLE) worker receives the tokenized prompt on
 * its command line; every worker reports generated tokens on stdout
 * ({@code TOKEN session=.. pos=.. token=.. final=.. status=..}) and the pipeline
 * supervisor feeds them into {@link JobOrchestrator#recordTokenEvent}.</p>
 */
public final class LocalWorkerPipeline implements JobDispatcher, AutoCloseable {

    public enum Mode {
        MOCK,
        LLAMA
    }

    public record Config(
            Mode mode,
            Path workerExecutable,
            Path modelPath,
            int workerCount,
            int totalLayers,
            long weightsBytes,
            long globalsBytes,
            long kvBytes,
            int threads,
            Path shardRoot,
            String gpuBackend,
            int mainGpu,
            int gpuLayers
    ) {
        public Config(
                Mode mode,
                Path workerExecutable,
                Path modelPath,
                int workerCount,
                int totalLayers,
                long weightsBytes,
                long globalsBytes,
                long kvBytes,
                int threads,
                Path shardRoot
        ) {
            this(mode, workerExecutable, modelPath, workerCount, totalLayers, weightsBytes,
                    globalsBytes, kvBytes, threads, shardRoot, "auto", -1, -1);
        }

        public Config {
            Objects.requireNonNull(mode, "mode must not be null");
            Objects.requireNonNull(workerExecutable, "workerExecutable must not be null");
            if (workerCount <= 0) {
                throw new IllegalArgumentException("workerCount must be > 0");
            }
            if (totalLayers <= 0) {
                throw new IllegalArgumentException("totalLayers must be > 0");
            }
            if (weightsBytes <= 0 || globalsBytes < 0 || kvBytes < 0) {
                throw new IllegalArgumentException("byte sizes must be valid");
            }
            if (mode == Mode.LLAMA) {
                Objects.requireNonNull(modelPath, "modelPath must not be null for LLAMA mode");
                if (threads <= 0) {
                    throw new IllegalArgumentException("threads must be > 0");
                }
                Objects.requireNonNull(shardRoot, "shardRoot must not be null for LLAMA mode");
            }
            gpuBackend = (gpuBackend == null || gpuBackend.isBlank()) ? "auto" : gpuBackend.trim().toLowerCase(java.util.Locale.ROOT);
        }
    }

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;
    private static final long RAM_TOTAL_BYTES = 16L * GIB;
    private static final long RAM_AVAILABLE_BYTES = 12L * GIB;
    private static final int DEFAULT_BASE_PORT = 5000;
    private static final int MAX_DIAGNOSTIC_LINES = 24;
    private static final long WORKER_EXIT_GRACE_MS = 1500L;

    private static final class RunningSession {
        final String sessionId;
        final long numericSessionId;
        final int sequencePosOffset;
        final List<String> stageWorkerIds;
        final AtomicBoolean failureReported = new AtomicBoolean(false);
        final AtomicBoolean finished = new AtomicBoolean(false);
        final AtomicInteger readersDone = new AtomicInteger(0);
        final List<Process> processes = new ArrayList<>();
        final Map<Process, String> processWorkerIds = new ConcurrentHashMap<>();
        final List<Path> tempDirs = new ArrayList<>();
        final List<String> diagnostics = new ArrayList<>();
        volatile int expectedProcesses;
        volatile boolean cancelled;

        RunningSession(String sessionId, long numericSessionId, int sequencePosOffset, List<String> stageWorkerIds) {
            this.sessionId = sessionId;
            this.numericSessionId = numericSessionId;
            this.sequencePosOffset = sequencePosOffset;
            this.stageWorkerIds = List.copyOf(stageWorkerIds);
        }
    }

    private final Config config;
    private final JobOrchestrator orchestrator;
    private final Path workingDirectory;
    private final AtomicLong nextSessionNumber = new AtomicLong(1000L);
    private final ConcurrentHashMap<String, RunningSession> running = new ConcurrentHashMap<>();

    public LocalWorkerPipeline(Config config, JobOrchestrator orchestrator, Path workingDirectory) {
        this.config = Objects.requireNonNull(config, "config must not be null");
        this.orchestrator = Objects.requireNonNull(orchestrator, "orchestrator must not be null");
        this.workingDirectory = workingDirectory;
    }

    /**
     * Registers {@code workerCount} logical AVAILABLE workers sized so the scheduler
     * produces the requested number of stages for the configured model.
     */
    public void registerWorkers() {
        long safetyMargin = Math.min(256L * MIB, Math.max(0L, config.weightsBytes() / 16L));
        long singleRequired = config.weightsBytes() + config.globalsBytes() + config.kvBytes() + safetyMargin;

        long vramAvailable;
        if (config.workerCount() == 1) {
            vramAvailable = singleRequired + 256L * MIB;
        } else {
            // Each worker fits less than the full model, and together they fit every layer.
            vramAvailable = (long) Math.ceil(singleRequired * 0.6);
        }
        long vramUsed = 0L;
        long vramTotal = vramAvailable + vramUsed;
        String backend = config.mode() == Mode.LLAMA ? "llama.cpp (CPU)" : "mock";

        for (int i = 1; i <= config.workerCount(); i++) {
            String workerId = "w-" + i;
            WorkerSnapshot snapshot = new WorkerSnapshot(
                    workerId,
                    WorkerState.AVAILABLE,
                    vramTotal,
                    vramUsed,
                    RAM_TOTAL_BYTES,
                    RAM_AVAILABLE_BYTES,
                    0,
                    Math.max(2, config.workerCount()),
                    "127.0.0.1",
                    DEFAULT_BASE_PORT + i,
                    Instant.now());
            orchestrator.registerWorker(snapshot, backend);
        }
    }

    @Override
    public void dispatch(JobDispatch dispatch) {
        Objects.requireNonNull(dispatch, "dispatch must not be null");
        List<ShardAssignment> stages = dispatch.pipeline().stages();
        if (stages.isEmpty()) {
            throw new IllegalStateException("Scheduler returned an empty pipeline");
        }

        int stageCount = stages.size();
        List<Integer> ports = stageCount > 1 ? allocateFreePorts(stageCount) : List.of();
        long numericId = nextSessionNumber.getAndIncrement();
        List<String> stageWorkerIds = new ArrayList<>(stageCount);
        for (ShardAssignment stage : stages) {
            stageWorkerIds.add(stage.workerId());
        }
        RunningSession run = new RunningSession(
                dispatch.sessionId(),
                numericId,
                dispatch.sequencePosOffset(),
                stageWorkerIds);
        run.expectedProcesses = stageCount;
        running.put(dispatch.sessionId(), run);

        try {
            // Start downstream stages first so their P2P listeners exist before FIRST prefill.
            for (int i = stageCount - 1; i >= 0; i--) {
                ShardAssignment stage = stages.get(i);
                List<String> command = buildWorkerCommand(dispatch, stage, i, stages, ports, numericId, run);
                ProcessBuilder pb = new ProcessBuilder(command);
                pb.redirectErrorStream(true);
                prependRuntimeDirs(pb);
                if (workingDirectory != null) {
                    pb.directory(workingDirectory.toFile());
                }
                Process process = pb.start();
                synchronized (run.processes) {
                    if (run.cancelled) {
                        process.destroyForcibly();
                        return;
                    }
                    run.processes.add(process);
                    run.processWorkerIds.put(process, stage.workerId());
                }
                final String workerId = stage.workerId();
                Thread.ofVirtual()
                        .name("gpumesh-worker-" + workerId + "-" + numericId)
                        .start(() -> pumpOutput(run, process, workerId));
            }
        } catch (IOException ex) {
            cleanup(run, true);
            running.remove(dispatch.sessionId(), run);
            throw new IllegalStateException("Failed to start worker process: " + ex.getMessage(), ex);
        }
    }

    private List<String> buildWorkerCommand(
            JobDispatch dispatch,
            ShardAssignment stage,
            int stageIndex,
            List<ShardAssignment> stages,
            List<Integer> ports,
            long numericId,
            RunningSession run
    ) {
        List<String> cmd = new ArrayList<>();
        cmd.add(config.workerExecutable().toAbsolutePath().toString());
        cmd.add("--id");
        cmd.add(stage.workerId());
        cmd.add("--role");
        cmd.add(stage.role().name());
        cmd.add("--start-layer");
        cmd.add(Integer.toString(stage.startLayer()));
        cmd.add("--end-layer");
        cmd.add(Integer.toString(stage.endLayer()));
        cmd.add("--max-tokens");
        cmd.add(Integer.toString(dispatch.stop().maxTokens()));

        int eosLimit = Math.min(dispatch.stop().eosTokenIds().size(), 8);
        for (int i = 0; i < eosLimit; i++) {
            cmd.add("--eos-token");
            cmd.add(Integer.toString(dispatch.stop().eosTokenIds().get(i)));
        }

        int stageCount = stages.size();
        if (stageCount > 1) {
            int nextIndex = (stageIndex + 1) % stageCount;
            cmd.add("--host");
            cmd.add("127.0.0.1");
            cmd.add("--port");
            cmd.add(Integer.toString(ports.get(stageIndex)));
            cmd.add("--next-host");
            cmd.add("127.0.0.1");
            cmd.add("--next-port");
            cmd.add(Integer.toString(ports.get(nextIndex)));
        }

        int[] promptTokens = dispatch.promptTokens();
        if (stage.role() == StageRole.FIRST || stage.role() == StageRole.SINGLE) {
            cmd.add("--session-id");
            cmd.add(Long.toString(numericId));
            cmd.add("--prompt-tokens");
            cmd.add(joinCsv(promptTokens));
        }

        if (config.mode() == Mode.MOCK) {
            cmd.add("--hidden-size");
            cmd.add("64");
        } else {
            Path shardDir = config.shardRoot()
                    .toAbsolutePath()
                    .resolve("session-" + numericId + "-stage-" + stageIndex);
            run.tempDirs.add(shardDir);
            cmd.add("--model");
            cmd.add(config.modelPath().toAbsolutePath().toString());
            cmd.add("--shard-dir");
            cmd.add(shardDir.toString());
            cmd.add("--threads");
            cmd.add(Integer.toString(config.threads()));
            JobOrchestrator.GpuSelection gpuSel = dispatch.gpuSelection();
            String effectiveBackend = (gpuSel != null && gpuSel.backend() != null)
                    ? gpuSel.backend()
                    : config.gpuBackend();
            int effectiveMainGpu = (gpuSel != null && gpuSel.mainGpu() != null)
                    ? gpuSel.mainGpu()
                    : config.mainGpu();
            int effectiveGpuLayers = (gpuSel != null && gpuSel.gpuLayers() != null)
                    ? gpuSel.gpuLayers()
                    : config.gpuLayers();
            cmd.add("--gpu-backend");
            cmd.add(effectiveBackend);
            cmd.add("--main-gpu");
            cmd.add(Integer.toString(effectiveMainGpu));
            cmd.add("--gpu-layers");
            cmd.add(Integer.toString(effectiveGpuLayers));
            int contextLength = Math.max(512, promptTokens.length + dispatch.stop().maxTokens() + 16);
            cmd.add("--context-length");
            cmd.add(Integer.toString(contextLength));
            float effectiveTemp = dispatch.sampling().greedy() ? 0.0f : dispatch.sampling().temperature();
            cmd.add("--temperature");
            cmd.add(Float.toString(effectiveTemp));
            cmd.add("--top-p");
            cmd.add(Float.toString(dispatch.sampling().topP()));
            cmd.add("--top-k");
            cmd.add(Integer.toString(dispatch.sampling().topK()));
            cmd.add("--repeat-penalty");
            cmd.add(Float.toString(dispatch.sampling().repeatPenalty()));
            cmd.add("--seed");
            cmd.add(Long.toString(dispatch.sampling().seed()));
        }

        cmd.add("--auto-exit-after-session");
        return cmd;
    }

    private void pumpOutput(RunningSession run, Process process, String workerId) {
        try (BufferedReader reader = new BufferedReader(
                new InputStreamReader(process.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = reader.readLine()) != null) {
                handleWorkerLine(run, workerId, line);
            }
        } catch (IOException ignored) {
            // Process was stopped; exit handling below reports incomplete sessions.
        } finally {
            try {
                if (process.isAlive() && !process.waitFor(5, java.util.concurrent.TimeUnit.SECONDS)) {
                    process.destroyForcibly();
                }
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
            }
            run.readersDone.incrementAndGet();
            handleReaderFinished(run, process, workerId);
        }
    }

    /** Adds MinGW/MSYS2 runtime folders to PATH on Windows so llama.cpp workers load their DLLs. */
    private static void prependRuntimeDirs(ProcessBuilder pb) {
        List<String> runtimeDirs = List.of(
                "C:\\msys64\\ucrt64\\bin",
                "C:\\msys64\\mingw64\\bin");
        StringBuilder prefix = new StringBuilder();
        for (String dir : runtimeDirs) {
            if (Files.isDirectory(Path.of(dir))) {
                prefix.append(dir).append(java.io.File.pathSeparator);
            }
        }
        if (prefix.length() == 0) {
            return;
        }
        String existingPath = pb.environment().get("PATH");
        pb.environment().put("PATH", prefix + (existingPath == null ? "" : existingPath));
    }

    private void handleWorkerLine(RunningSession run, String workerId, String line) {
        if (run.cancelled || run.failureReported.get()) {
            return;
        }
        if (line.startsWith("TOKEN ")) {
            Map<String, String> fields = parseFields(line.substring("TOKEN ".length()));
            String sessionField = fields.get("session");
            if (sessionField == null || !sessionField.equals(Long.toString(run.numericSessionId))) {
                return;
            }
            int tokenId;
            int pos;
            try {
                tokenId = Integer.parseInt(fields.getOrDefault("token", "-1"));
                pos = Integer.parseInt(fields.getOrDefault("pos", "0"));
            } catch (NumberFormatException ex) {
                return;
            }
            if (tokenId < 0 || pos < 0) {
                return;
            }
            int adjustedPos = pos + run.sequencePosOffset;
            boolean isFinal = "1".equals(fields.getOrDefault("final", "0"));
            String status = fields.getOrDefault("status", "OK");
            FinishReason finishReason = isFinal ? mapFinishReason(status) : FinishReason.UNSPECIFIED;
            try {
                orchestrator.recordTokenEvent(
                        run.sessionId,
                        new TokenEvent(tokenId, adjustedPos, isFinal, finishReason, Instant.now()));
            } catch (RuntimeException ex) {
                recordDiagnostic(run, "Token ingest failed: " + ex.getMessage());
            }
            boolean effectiveIsFinal = isFinal
                    || orchestrator.getSessionState(run.sessionId).orElse(null) == SessionState.COMPLETED;
            if (effectiveIsFinal) {
                scheduleCleanup(run, WORKER_EXIT_GRACE_MS);
            }
            return;
        }

        if (line.startsWith("DONE ")) {
            Map<String, String> fields = parseFields(line.substring("DONE ".length()));
            String sessionField = fields.get("session");
            if (sessionField == null || !sessionField.equals(Long.toString(run.numericSessionId))) {
                return;
            }
            String status = fields.getOrDefault("status", "OK");
            String error = fields.getOrDefault("error", "");
            if ("ERROR".equals(status) && run.failureReported.compareAndSet(false, true)) {
                String failedWorkerId = findDeadWorkerId(run);
                if (failedWorkerId == null) {
                    failedWorkerId = workerId;
                }
                String msg = error.isBlank() ? "Worker pipeline reported ERROR" : "Worker pipeline error: " + error;
                reportFailureOrFallback(run, failedWorkerId, msg);
                scheduleCleanup(run, 50L);
            } else if (!"ERROR".equals(status)) {
                scheduleCleanup(run, WORKER_EXIT_GRACE_MS);
            }
            return;
        }

        if (line.startsWith("READY ")) {
            return;
        }

        recordDiagnostic(run, line);
    }

    private void handleReaderFinished(RunningSession run, Process process, String workerId) {
        if (run.cancelled || run.failureReported.get() || run.finished.get()) {
            return;
        }
        SessionState state = orchestrator.getSessionState(run.sessionId).orElse(null);
        if (state == null || state == SessionState.COMPLETED || state == SessionState.CANCELLED
                || state == SessionState.PREFILL_FAILED || state == SessionState.WORKER_LOST
                || state == SessionState.ALLOCATION_FAILED || state == SessionState.EVICTED
                || state == SessionState.EXPIRED) {
            return;
        }
        String failedWorkerId = run.processWorkerIds.getOrDefault(process, workerId);
        if (failedWorkerId == null && !run.stageWorkerIds.isEmpty()) {
            failedWorkerId = run.stageWorkerIds.getFirst();
        }
        String detail = snapshotDiagnostics(run);
        int exitCode = process.isAlive() ? -1 : process.exitValue();
        if (run.failureReported.compareAndSet(false, true)) {
            String message = "Worker " + failedWorkerId + " exited before the session completed"
                    + (exitCode >= 0 ? " (exit code " + exitCode + ")" : "")
                    + (detail.isEmpty() ? "" : ": " + detail);
            reportFailureOrFallback(run, failedWorkerId, message);
        }
        scheduleCleanup(run, 0L);
    }

    private String findDeadWorkerId(RunningSession run) {
        synchronized (run.processes) {
            for (Process p : run.processes) {
                if (!p.isAlive()) {
                    String mapped = run.processWorkerIds.get(p);
                    if (mapped != null) {
                        return mapped;
                    }
                }
            }
        }
        return null;
    }

    private void reportFailureOrFallback(RunningSession run, String failedWorkerId, String message) {
        if (failedWorkerId != null) {
            try {
                orchestrator.reportWorkerFailure(failedWorkerId, message);
                return;
            } catch (RuntimeException ex) {
                recordDiagnostic(run, "Worker failure recovery failed: " + ex.getMessage());
            }
        }
        orchestrator.failSession(run.sessionId, FinishReason.WORKER_LOST, message);
    }

    private void scheduleCleanup(RunningSession run, long graceMs) {
        if (!run.finished.compareAndSet(false, true)) {
            return;
        }
        Thread.ofVirtual().name("gpumesh-cleanup-" + run.numericSessionId).start(() -> {
            if (graceMs > 0L) {
                try {
                    Thread.sleep(graceMs);
                } catch (InterruptedException ex) {
                    Thread.currentThread().interrupt();
                }
            }
            cleanup(run, false);
            running.remove(run.sessionId, run);
        });
    }

    private void cleanup(RunningSession run, boolean force) {
        List<Process> copy;
        synchronized (run.processes) {
            copy = new ArrayList<>(run.processes);
        }
        for (Process p : copy) {
            try {
                if (!p.isAlive()) {
                    continue;
                }
                if (force) {
                    p.destroyForcibly();
                } else if (!p.waitFor(400, java.util.concurrent.TimeUnit.MILLISECONDS)) {
                    p.destroyForcibly();
                }
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
                p.destroyForcibly();
            } catch (RuntimeException ignored) {
                // Best-effort process cleanup.
            }
        }
        for (Path dir : run.tempDirs) {
            deleteRecursively(dir);
        }
    }

    private static void deleteRecursively(Path root) {
        if (root == null || !Files.exists(root)) {
            return;
        }
        try (var paths = Files.walk(root)) {
            paths.sorted(Comparator.reverseOrder()).forEach(path -> {
                try {
                    Files.deleteIfExists(path);
                } catch (IOException ignored) {
                    // Best-effort cleanup of temporary shard files.
                }
            });
        } catch (IOException ignored) {
            // Best-effort cleanup.
        }
    }

    @Override
    public void cancel(String sessionId) {
        RunningSession run = running.remove(sessionId);
        if (run == null) {
            return;
        }
        run.cancelled = true;
        run.finished.set(true);
        cleanup(run, true);
    }

    /** Forcibly terminates the live worker process for {@code workerId} in {@code sessionId}. */
    public boolean terminateWorkerProcess(String sessionId, String workerId) {
        RunningSession run = running.get(sessionId);
        if (run == null || workerId == null || workerId.isBlank()) {
            return false;
        }
        synchronized (run.processes) {
            for (Map.Entry<Process, String> entry : run.processWorkerIds.entrySet()) {
                if (workerId.equals(entry.getValue())) {
                    Process process = entry.getKey();
                    if (process.isAlive()) {
                        process.destroyForcibly();
                        return true;
                    }
                }
            }
        }
        return false;
    }

    @Override
    public void close() {
        for (String sessionId : new ArrayList<>(running.keySet())) {
            cancel(sessionId);
        }
    }

    private void recordDiagnostic(RunningSession run, String line) {
        synchronized (run.diagnostics) {
            if (run.diagnostics.size() >= MAX_DIAGNOSTIC_LINES) {
                run.diagnostics.removeFirst();
            }
            run.diagnostics.add(line);
        }
    }

    private static String snapshotDiagnostics(RunningSession run) {
        synchronized (run.diagnostics) {
            return String.join(" | ", run.diagnostics);
        }
    }

    private static FinishReason mapFinishReason(String status) {
        return switch (status.toUpperCase(Locale.ROOT)) {
            case "STOP_EOS" -> FinishReason.EOS_TOKEN;
            case "STOP_MAX_TOKENS" -> FinishReason.MAX_TOKENS;
            case "ERROR" -> FinishReason.ERROR;
            default -> FinishReason.UNSPECIFIED;
        };
    }

    private static Map<String, String> parseFields(String text) {
        Map<String, String> fields = new LinkedHashMap<>();
        int errorIndex = text.indexOf("error=");
        String head = errorIndex >= 0 ? text.substring(0, errorIndex) : text;
        for (String part : head.trim().split("\\s+")) {
            int eq = part.indexOf('=');
            if (eq > 0) {
                fields.put(part.substring(0, eq), part.substring(eq + 1));
            }
        }
        if (errorIndex >= 0) {
            fields.put("error", text.substring(errorIndex + "error=".length()).trim());
        } else {
            fields.putIfAbsent("error", "");
        }
        return fields;
    }

    private static String joinCsv(int[] tokens) {
        if (tokens.length == 0) {
            return "";
        }
        StringBuilder sb = new StringBuilder(tokens.length * 6);
        for (int i = 0; i < tokens.length; i++) {
            if (i > 0) {
                sb.append(',');
            }
            sb.append(tokens[i]);
        }
        return sb.toString();
    }

    private static List<Integer> allocateFreePorts(int count) {
        List<ServerSocket> sockets = new ArrayList<>(count);
        List<Integer> ports = new ArrayList<>(count);
        try {
            for (int i = 0; i < count; i++) {
                ServerSocket socket = new ServerSocket(0, 1,
                        java.net.InetAddress.getLoopbackAddress());
                sockets.add(socket);
                ports.add(socket.getLocalPort());
            }
        } catch (IOException ex) {
            throw new IllegalStateException("Failed to allocate local P2P ports: " + ex.getMessage(), ex);
        } finally {
            for (ServerSocket socket : sockets) {
                try {
                    socket.close();
                } catch (IOException ignored) {
                    // Best-effort close.
                }
            }
        }
        return ports;
    }
}
