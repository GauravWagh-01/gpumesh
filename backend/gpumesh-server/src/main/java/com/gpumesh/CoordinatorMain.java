package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.LocalWorkerPipeline;
import com.gpumesh.control.MtlsNodeControlServer;
import com.gpumesh.control.RemoteDaemonDispatcher;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.ControlPlaneAuth.AuthConfig;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.tokenizer.ByteTokenizerService;
import com.gpumesh.tokenizer.SidecarTokenizerService;
import com.gpumesh.tokenizer.TokenizerService;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.CountDownLatch;

/**
 * Runnable entry point for the GPUmesh Coordinator (v1.2-frozen).
 *
 * <p>Starts the HTTP/SSE control plane, owns prompt tokenization through the native
 * llama.cpp tokenizer sidecar, registers logical workers, and launches a local C++
 * worker pipeline per submitted job (mock backend or live llama.cpp).</p>
 *
 * <pre>
 *   java -cp target/local-classes com.gpumesh.CoordinatorMain --mode mock
 *   java -cp target/local-classes com.gpumesh.CoordinatorMain --mode llama --workers 4
 * </pre>
 */
public final class CoordinatorMain {

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;
    private static final String DEFAULT_MODEL =
            "models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf";
    private static final String DEFAULT_SIDECAR =
            "backend/gpumesh-server/native-tokenizer/build/gpumesh_tokenizer_sidecar.exe";
    private static final String DEFAULT_MOCK_WORKER =
            "compute-engine/build/gpumesh_mock_worker.exe";
    private static final String DEFAULT_LLAMA_WORKER =
            "compute-engine/build/gpumesh_llama_worker.exe";

    private enum DispatchMode {
        LOCAL,
        REMOTE
    }

    private static final class Options {
        String host = "127.0.0.1";
        int port = 8080;
        LocalWorkerPipeline.Mode mode = LocalWorkerPipeline.Mode.MOCK;
        DispatchMode dispatchMode = DispatchMode.LOCAL;
        int workers = 1;
        int totalLayers = -1;
        int threads = Math.max(1, Math.min(6, Runtime.getRuntime().availableProcessors()));
        String gpuBackend = "auto";
        int mainGpu = -1;
        int gpuLayers = -1;
        Path modelPath = Path.of(DEFAULT_MODEL);
        Path sidecarPath = Path.of(DEFAULT_SIDECAR);
        Path mockWorkerPath = Path.of(DEFAULT_MOCK_WORKER);
        Path llamaWorkerPath = Path.of(DEFAULT_LLAMA_WORKER);
        String bearerToken = System.getenv("GPUMESH_BEARER_TOKEN");
        String manifestKey = System.getenv("GPUMESH_MANIFEST_KEY");
        Path caDir = envPathOrNull("GPUMESH_CA_DIR");
        int mtlsPort = -1;
        boolean help = false;
    }

    private CoordinatorMain() {
    }

    public static void main(String[] args) throws Exception {
        Options options;
        try {
            options = parseArgs(args);
        } catch (IllegalArgumentException ex) {
            System.err.println("Argument error: " + ex.getMessage());
            printUsage();
            System.exit(2);
            return;
        }
        if (options.help) {
            printUsage();
            return;
        }

        Path projectRoot = Path.of("").toAbsolutePath();
        Path modelPath = options.modelPath.toAbsolutePath().normalize();
        boolean llamaMode = options.mode == LocalWorkerPipeline.Mode.LLAMA;
        boolean remoteDispatch = options.dispatchMode == DispatchMode.REMOTE;

        if (!remoteDispatch) {
            if (llamaMode) {
                if (!Files.isRegularFile(options.llamaWorkerPath)) {
                    fail("Live llama.cpp worker executable not found: " + options.llamaWorkerPath
                            + " (build compute-engine with -DGPUMESH_ENABLE_LLAMA_CPP=ON)");
                    return;
                }
                if (!Files.isRegularFile(modelPath)) {
                    fail("GGUF model file not found: " + modelPath);
                    return;
                }
            } else if (!Files.isRegularFile(options.mockWorkerPath)) {
                fail("Mock worker executable not found: " + options.mockWorkerPath
                        + " (build compute-engine first)");
                return;
            }
        }

        TokenizerService tokenizer;
        String tokenizerInfo;
        Path sidecar = options.sidecarPath.toAbsolutePath().normalize();
        if (Files.isRegularFile(sidecar) && Files.isRegularFile(modelPath)) {
            tokenizer = new SidecarTokenizerService(sidecar, modelPath);
            tokenizerInfo = "llama.cpp tokenizer sidecar (" + modelPath.getFileName() + ")";
        } else if (!llamaMode || remoteDispatch) {
            tokenizer = new ByteTokenizerService();
            tokenizerInfo = "byte fallback (sidecar or model not found)";
        } else {
            fail("Tokenizer sidecar not found: " + sidecar + " (required for --mode llama)");
            return;
        }

        int totalLayers = options.totalLayers > 0
                ? options.totalLayers
                : (llamaMode ? 16 : 4);
        long weightsBytes = (llamaMode && Files.isRegularFile(modelPath)) ? Files.size(modelPath) : 8L * GIB;
        long globalsBytes = 128L * MIB;
        long kvBytes = 128L * MIB;

        JobOrchestrator orchestrator = new JobOrchestrator(
                new com.gpumesh.scheduler.PipelineScheduler(),
                new com.gpumesh.telemetry.TelemetryHub(),
                tokenizer);
        orchestrator.setModelDefaults(totalLayers, weightsBytes, globalsBytes, kvBytes);

        Path shardRoot = null;
        Path workerExecutable = null;
        LocalWorkerPipeline pipeline = null;
        if (!remoteDispatch) {
            if (llamaMode) {
                shardRoot = Files.createTempDirectory("gpumesh-shards");
            }
            workerExecutable = llamaMode
                    ? options.llamaWorkerPath.toAbsolutePath().normalize()
                    : options.mockWorkerPath.toAbsolutePath().normalize();
            LocalWorkerPipeline.Config pipelineConfig = new LocalWorkerPipeline.Config(
                    options.mode,
                    workerExecutable,
                    llamaMode ? modelPath : null,
                    options.workers,
                    totalLayers,
                    weightsBytes,
                    globalsBytes,
                    kvBytes,
                    options.threads,
                    shardRoot,
                    options.gpuBackend,
                    options.mainGpu,
                    options.gpuLayers);
            pipeline = new LocalWorkerPipeline(pipelineConfig, orchestrator, projectRoot);
            pipeline.registerWorkers();
            orchestrator.setDispatcher(pipeline);
        }

        AuthConfig authConfig = new AuthConfig(options.bearerToken, options.manifestKey);
        Path caDirResolved = options.caDir != null ? options.caDir.toAbsolutePath().normalize() : null;
        ClusterCertificateAuthority clusterCa = caDirResolved != null
                ? ClusterCertificateAuthority.loadOrCreate(caDirResolved, "gpumesh-ca")
                : ClusterCertificateAuthority.createSelfSigned("gpumesh-ca");
        String clusterId = "gpumesh-local";
        NodeEnrollmentService enrollmentService = new NodeEnrollmentService(
                clusterCa, clusterId, options.host + ":" + options.port);
        TokenCommitManager tokenCommitManager = new TokenCommitManager(
                (_, _) -> {},
                (_, _, _, _, _) -> {});
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator,
                options.host,
                options.port,
                authConfig,
                null,
                null,
                clusterCa,
                enrollmentService,
                tokenCommitManager);
        server.start();

        MtlsNodeControlServer mtlsServer = null;
        RemoteDaemonDispatcher remoteDispatcher = null;
        if (options.mtlsPort >= 0) {
            mtlsServer = new MtlsNodeControlServer(
                    options.host,
                    options.mtlsPort,
                    clusterCa,
                    enrollmentService,
                    server.nodeManager(),
                    server.pipelineLifecycleManager(),
                    server.tokenCommitManager(),
                    orchestrator,
                    clusterId);
            mtlsServer.start();
            server.setMtlsNodeControlServer(mtlsServer);
            if (remoteDispatch) {
                remoteDispatcher = new RemoteDaemonDispatcher(
                        orchestrator,
                        mtlsServer,
                        server.nodeManager(),
                        server.pipelineLifecycleManager(),
                        server.tokenCommitManager());
                remoteDispatcher.syncConnectedNodes();
                orchestrator.setDispatcher(remoteDispatcher);
            }
        }
        final LocalWorkerPipeline pipelineForHook = pipeline;
        final RemoteDaemonDispatcher remoteForHook = remoteDispatcher;
        final MtlsNodeControlServer mtlsForHook = mtlsServer;

        Path shardRootForHook = shardRoot;
        Thread shutdownHook = new Thread(() -> {
            if (pipelineForHook != null) {
                try {
                    pipelineForHook.close();
                } catch (RuntimeException ignored) {
                    // Best-effort shutdown.
                }
            }
            if (remoteForHook != null) {
                try {
                    remoteForHook.close();
                } catch (RuntimeException ignored) {
                    // Best-effort shutdown.
                }
            }
            if (mtlsForHook != null) {
                mtlsForHook.close();
            }
            server.stop();
            tokenizer.close();
            if (shardRootForHook != null) {
                try (var paths = Files.walk(shardRootForHook)) {
                    paths.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                        try {
                            Files.deleteIfExists(p);
                        } catch (IOException ignored) {
                            // Best-effort temp cleanup.
                        }
                    });
                } catch (IOException ignored) {
                    // Best-effort temp cleanup.
                }
            }
        }, "gpumesh-shutdown");
        Runtime.getRuntime().addShutdownHook(shutdownHook);

        System.out.println("GPUmesh Coordinator " + CoordinatorHttpServer.SPEC_VERSION + " started");
        System.out.println("  URL:       http://" + options.host + ":" + server.boundPort());
        System.out.println("  Dispatch:  " + options.dispatchMode.name().toLowerCase(Locale.ROOT));
        System.out.println("  Mode:      " + options.mode.name().toLowerCase(Locale.ROOT)
                + " (" + options.workers + " worker(s), " + totalLayers + " layer(s))");
        System.out.println("  Tokenizer: " + tokenizerInfo);
        if (workerExecutable != null) {
            System.out.println("  Worker:    " + workerExecutable);
        }
        System.out.println("  Auth:      " + (authConfig.isBearerAuthEnabled()
                ? "bearer token enabled" : "disabled (local open mode)"));
        if (mtlsServer != null) {
            System.out.println("  mTLS:      " + options.host + ":" + mtlsServer.boundPort());
        }
        System.out.println("  CA pin:    " + clusterCa.caFingerprintSha256());
        System.out.println("  CA dir:    " + (caDirResolved != null ? caDirResolved : "in-memory (ephemeral)"));
        System.out.flush();

        new CountDownLatch(1).await();
    }

    private static Options parseArgs(String[] args) {
        Options options = new Options();
        for (int i = 0; i < args.length; i++) {
            String flag = args[i];
            switch (flag) {
                case "--help", "-h" -> options.help = true;
                case "--host" -> options.host = value(args, ++i, flag);
                case "--port" -> options.port = parseInt(value(args, ++i, flag), flag);
                case "--mode" -> {
                    String mode = value(args, ++i, flag).toLowerCase(Locale.ROOT);
                    options.mode = switch (mode) {
                        case "mock" -> LocalWorkerPipeline.Mode.MOCK;
                        case "llama", "llama.cpp", "llamacpp" -> LocalWorkerPipeline.Mode.LLAMA;
                        default -> throw new IllegalArgumentException("Invalid --mode value: " + mode);
                    };
                }
                case "--dispatch" -> {
                    String dispatch = value(args, ++i, flag).toLowerCase(Locale.ROOT);
                    options.dispatchMode = switch (dispatch) {
                        case "local" -> DispatchMode.LOCAL;
                        case "remote" -> DispatchMode.REMOTE;
                        default -> throw new IllegalArgumentException("Invalid --dispatch value: " + dispatch);
                    };
                }
                case "--workers" -> options.workers = parseInt(value(args, ++i, flag), flag);
                case "--total-layers" -> options.totalLayers = parseInt(value(args, ++i, flag), flag);
                case "--threads" -> options.threads = parseInt(value(args, ++i, flag), flag);
                case "--gpu-backend" -> {
                    String b = value(args, ++i, flag).toLowerCase(Locale.ROOT);
                    if (!b.equals("auto") && !b.equals("cpu") && !b.equals("cuda") && !b.equals("vulkan")) {
                        throw new IllegalArgumentException("Invalid --gpu-backend value: " + b);
                    }
                    options.gpuBackend = b;
                }
                case "--main-gpu" -> options.mainGpu = parseInt(value(args, ++i, flag), flag);
                case "--gpu-layers" -> options.gpuLayers = parseInt(value(args, ++i, flag), flag);
                case "--model" -> options.modelPath = Path.of(value(args, ++i, flag));
                case "--sidecar" -> options.sidecarPath = Path.of(value(args, ++i, flag));
                case "--mock-worker" -> options.mockWorkerPath = Path.of(value(args, ++i, flag));
                case "--llama-worker" -> options.llamaWorkerPath = Path.of(value(args, ++i, flag));
                case "--bearer-token" -> options.bearerToken = value(args, ++i, flag);
                case "--manifest-key" -> options.manifestKey = value(args, ++i, flag);
                case "--ca-dir" -> {
                    String rawCaDir = value(args, ++i, flag);
                    if (rawCaDir.isBlank()) {
                        throw new IllegalArgumentException("--ca-dir must not be blank");
                    }
                    options.caDir = Path.of(rawCaDir.trim());
                }
                case "--mtls-port" -> options.mtlsPort = parseInt(value(args, ++i, flag), flag);
                default -> throw new IllegalArgumentException("Unknown option: " + flag);
            }
        }
        if (options.port < 0 || options.port > 65535) {
            throw new IllegalArgumentException("--port must be in [0, 65535]");
        }
        if (options.mtlsPort < -1 || options.mtlsPort > 65535) {
            throw new IllegalArgumentException("--mtls-port must be in [0, 65535]");
        }
        if (options.dispatchMode == DispatchMode.REMOTE && options.mtlsPort < 0) {
            throw new IllegalArgumentException("--dispatch remote requires --mtls-port >= 0");
        }
        if (options.workers <= 0) {
            throw new IllegalArgumentException("--workers must be > 0");
        }
        if (options.threads <= 0) {
            throw new IllegalArgumentException("--threads must be > 0");
        }
        if (options.host == null || options.host.isBlank()) {
            throw new IllegalArgumentException("--host must not be blank");
        }
        return options;
    }

    private static Path envPathOrNull(String envName) {
        String raw = System.getenv(envName);
        if (raw == null || raw.isBlank()) {
            return null;
        }
        return Path.of(raw.trim());
    }

    private static String value(String[] args, int index, String flag) {
        if (index >= args.length) {
            throw new IllegalArgumentException("Missing value for " + flag);
        }
        return args[index];
    }

    private static int parseInt(String raw, String flag) {
        try {
            return Integer.parseInt(raw);
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException("Invalid integer for " + flag + ": " + raw);
        }
    }

    private static void fail(String message) {
        System.err.println("ERROR: " + message);
    }

    private static void printUsage() {
        List<String> lines = new ArrayList<>(List.of(
                "Usage: java -cp target/local-classes com.gpumesh.CoordinatorMain [options]",
                "",
                "Options:",
                "  --host <addr>            Bind address (default 127.0.0.1)",
                "  --port <port>            HTTP port (default 8080; 0 picks a free port)",
                "  --mode <mock|llama>      Worker backend (default mock)",
                "  --dispatch <local|remote> Job dispatcher mode (default local; remote requires --mtls-port)",
                "  --workers <n>            Number of pipeline stages/workers (default 1; use 4 for pipeline)",
                "  --total-layers <n>       Model layer count (default 4 mock, 16 llama)",
                "  --threads <n>            Worker CPU threads for llama mode (default auto, up to 6)",
                "  --gpu-backend <mode>     auto|cpu|cuda|vulkan (default auto)",
                "  --main-gpu <idx>         Primary GPU index (-1 = auto; e.g. 1 for discrete GPU)",
                "  --gpu-layers <n>         Layers to offload (-1 = all, 0 = CPU only)",
                "  --model <path>           GGUF model for tokenizer/llama workers",
                "  --sidecar <path>         gpumesh_tokenizer_sidecar executable",
                "  --mock-worker <path>     gpumesh_mock_worker executable",
                "  --llama-worker <path>    gpumesh_llama_worker executable",
                "  --bearer-token <token>   Require Authorization: Bearer on /api/v1/*",
                "  --manifest-key <key>     Enable HMAC manifest signing",
                "  --ca-dir <path>          Persistent Cluster CA directory (default: ephemeral in-memory)",
                "  --mtls-port <port>       Start mTLS node control server on port (0 picks a free port)",
                "  --help                   Show this help",
                "",
                "Environment: GPUMESH_BEARER_TOKEN, GPUMESH_MANIFEST_KEY, GPUMESH_CA_DIR"));
        for (String line : lines) {
            System.out.println(line);
        }
    }
}
