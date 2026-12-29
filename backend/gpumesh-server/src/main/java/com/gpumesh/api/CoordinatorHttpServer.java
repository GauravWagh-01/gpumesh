package com.gpumesh.api;

import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.JobOrchestrator.JobSubmissionResult;
import com.gpumesh.control.JobOrchestrator.SessionSummaryView;
import com.gpumesh.control.JobOrchestrator.TokenChunkPayload;
import com.gpumesh.control.JobOrchestrator.WorkerFailureReport;
import com.gpumesh.control.JobOrchestrator.WorkerView;
import com.gpumesh.control.MtlsNodeControlServer;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.CachedArtifact;
import com.gpumesh.control.NodeManager.EnrollmentTokenResult;
import com.gpumesh.control.NodeManager.LinkProbeMetric;
import com.gpumesh.control.NodeManager.NodeCapabilities;
import com.gpumesh.control.NodeManager.NodeStateTransition;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.NodeManager.ProtocolVersions;
import com.gpumesh.control.NodeManager.ResourceSnapshot;
import com.gpumesh.control.NodeManager.WorkerStatus;
import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.PublishedTokenEvent;
import com.gpumesh.control.TokenCommitManager.ReconnectOutcome;
import com.gpumesh.control.TokenCommitManager.ReconnectPlan;
import com.gpumesh.control.TokenCommitManager.SessionSnapshot;
import com.gpumesh.model.DomainTypes.ChatMessage;
import com.gpumesh.model.DomainTypes.ExecutionSummary;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.ShardAssignment;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.WorkerMetrics;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.model.ModelCatalogRegistry;
import com.gpumesh.model.ModelCatalogRegistry.ModelCatalogEntry;
import com.gpumesh.scheduler.GpuPlacementPlanner;
import com.gpumesh.scheduler.GpuPlacementPlanner.GpuBackendType;
import com.gpumesh.scheduler.GpuPlacementPlanner.ModelArchitecture;
import com.gpumesh.scheduler.GpuPlacementPlanner.NodeGpuCapacity;
import com.gpumesh.scheduler.GpuPlacementPlanner.OffloadPlan;
import com.gpumesh.scheduler.KvAdmissionController;
import com.gpumesh.scheduler.KvAdmissionController.AdmissionResult;
import com.gpumesh.scheduler.KvAdmissionController.AdmissionStatus;
import com.gpumesh.scheduler.KvAdmissionController.KvDtype;
import com.gpumesh.scheduler.KvAdmissionController.ModelKvShape;
import com.gpumesh.scheduler.PipelineScheduler.InsufficientVramException;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.ControlPlaneAuth;
import com.gpumesh.security.ControlPlaneAuth.AuthConfig;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollResult;
import com.gpumesh.security.NodeEnrollmentService.EnrollmentException;
import com.gpumesh.security.NodeEnrollmentService.JoinCode;
import com.gpumesh.security.NodeEnrollmentService.RenewResult;
import com.gpumesh.telemetry.TelemetryHub.ClusterSummary;
import com.sun.net.httpserver.Headers;
import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.URLDecoder;
import java.nio.charset.StandardCharsets;
import java.security.KeyPair;
import java.security.cert.X509Certificate;
import java.time.Duration;
import java.time.Instant;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Pure JDK 25 HTTP/SSE control-plane server for GPUmesh (v1.2-frozen).
 *
 * <p>Zero external dependencies: uses {@link HttpServer}, virtual threads, and a compact
 * RFC 8259 JSON parser/serializer aligned with {@code GPUmesh.Network} (camelCase fields,
 * UPPER_SNAKE_CASE enums).</p>
 */
public final class CoordinatorHttpServer {

    public static final String SPEC_VERSION = "1.2-frozen";
    private static final String JSON_CONTENT_TYPE = "application/json; charset=utf-8";
    private static final String SSE_CONTENT_TYPE = "text/event-stream; charset=utf-8";
    private static final int MAX_BODY_BYTES = 4 * 1024 * 1024;
    private static final int SSE_QUEUE_CAPACITY = 256;
    private static final String SSE_CLOSE_SENTINEL = "\0CLOSE\0";

    private static final int DEFAULT_MAX_TOKENS = 256;
    private static final int DEFAULT_P2P_PORT = 5000;
    private static final long DEFAULT_SWEEP_MAX_AGE_MS = 15_000L;
    private static final String DEFAULT_CLUSTER_ID = "gpumesh-local";

    /** Callback used by {@code POST /api/v1/nodes/enrollment-tokens} to mint one-time join codes. */
    @FunctionalInterface
    public interface EnrollmentTokenIssuer {
        JoinCodePayload issue();
    }

    /** Bootstrap join-code payload returned by {@code POST /api/v1/nodes/enrollment-tokens} (§14.2). */
    public record JoinCodePayload(
            String coordinatorAddress,
            String token,
            String caFingerprintSha256,
            Instant expiresAt
    ) {
        public JoinCodePayload {
            if (coordinatorAddress == null || coordinatorAddress.isBlank()) {
                throw new IllegalArgumentException("coordinatorAddress must not be null or blank");
            }
            if (token == null || token.isBlank()) {
                throw new IllegalArgumentException("token must not be null or blank");
            }
            if (caFingerprintSha256 == null || caFingerprintSha256.isBlank()) {
                throw new IllegalArgumentException("caFingerprintSha256 must not be null or blank");
            }
            Objects.requireNonNull(expiresAt, "expiresAt must not be null");
        }
    }

    private final JobOrchestrator orchestrator;
    private final String bindHost;
    private final int requestedPort;
    private final AuthConfig authConfig;
    private final AtomicBoolean running = new AtomicBoolean(false);

    private volatile ModelCatalogRegistry modelCatalog;
    private volatile NodeManager nodeManager;
    private volatile EnrollmentTokenIssuer enrollmentTokenIssuer;
    private volatile boolean useNodeManagerEnrollmentFallback;
    private volatile ClusterCertificateAuthority clusterCa;
    private volatile NodeEnrollmentService nodeEnrollmentService;
    private volatile TokenCommitManager tokenCommitManager;
    private volatile PipelineLifecycleManager pipelineLifecycleManager;
    private volatile MtlsNodeControlServer mtlsNodeControlServer;
    private final KvAdmissionController kvAdmissionController = new KvAdmissionController();
    private final AtomicLong totalKvEvictions = new AtomicLong(0L);
    private final ConcurrentHashMap<String, String> modelManifests = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, String> messageIdempotencyResponses = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, V2SessionRecord> v2Sessions = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, String> orchestratorToV2SessionId = new ConcurrentHashMap<>();

    private volatile HttpServer server;
    private volatile ExecutorService executor;

    public CoordinatorHttpServer(JobOrchestrator orchestrator, String bindHost, int port) {
        this(orchestrator, bindHost, port, null, null, null, null, false);
    }

    public CoordinatorHttpServer(
            JobOrchestrator orchestrator,
            String bindHost,
            int port,
            AuthConfig authConfig
    ) {
        this(orchestrator, bindHost, port, authConfig, null, null, null, false);
    }

    public CoordinatorHttpServer(
            JobOrchestrator orchestrator,
            String bindHost,
            int port,
            AuthConfig authConfig,
            ModelCatalogRegistry modelCatalog,
            NodeManager nodeManager
    ) {
        this(orchestrator, bindHost, port, authConfig, modelCatalog, nodeManager, null, true);
    }

    public CoordinatorHttpServer(
            JobOrchestrator orchestrator,
            String bindHost,
            int port,
            AuthConfig authConfig,
            ModelCatalogRegistry modelCatalog,
            NodeManager nodeManager,
            ClusterCertificateAuthority clusterCa,
            NodeEnrollmentService nodeEnrollmentService,
            TokenCommitManager tokenCommitManager
    ) {
        this(orchestrator, bindHost, port, authConfig, modelCatalog, nodeManager, null, true,
                clusterCa, nodeEnrollmentService, tokenCommitManager);
    }

    private CoordinatorHttpServer(
            JobOrchestrator orchestrator,
            String bindHost,
            int port,
            AuthConfig authConfig,
            ModelCatalogRegistry modelCatalog,
            NodeManager nodeManager,
            EnrollmentTokenIssuer enrollmentTokenIssuer,
            boolean useNodeManagerEnrollmentFallback
    ) {
        this(orchestrator, bindHost, port, authConfig, modelCatalog, nodeManager,
                enrollmentTokenIssuer, useNodeManagerEnrollmentFallback, null, null, null);
    }

    private CoordinatorHttpServer(
            JobOrchestrator orchestrator,
            String bindHost,
            int port,
            AuthConfig authConfig,
            ModelCatalogRegistry modelCatalog,
            NodeManager nodeManager,
            EnrollmentTokenIssuer enrollmentTokenIssuer,
            boolean useNodeManagerEnrollmentFallback,
            ClusterCertificateAuthority clusterCa,
            NodeEnrollmentService nodeEnrollmentService,
            TokenCommitManager tokenCommitManager
    ) {
        this.orchestrator = Objects.requireNonNull(orchestrator, "orchestrator must not be null");
        if (bindHost == null || bindHost.isBlank()) {
            throw new IllegalArgumentException("bindHost must not be null or blank");
        }
        if (port < 0 || port > 65535) {
            throw new IllegalArgumentException("port must be in [0, 65535]");
        }
        this.bindHost = bindHost;
        this.requestedPort = port;
        this.authConfig = authConfig != null ? authConfig : AuthConfig.disabled();
        this.modelCatalog = modelCatalog != null ? modelCatalog : new ModelCatalogRegistry();
        this.nodeManager = nodeManager != null ? nodeManager : new NodeManager();
        this.enrollmentTokenIssuer = enrollmentTokenIssuer;
        this.useNodeManagerEnrollmentFallback = useNodeManagerEnrollmentFallback;
        this.clusterCa = clusterCa != null ? clusterCa : ClusterCertificateAuthority.createSelfSigned("gpumesh-ca");
        this.nodeEnrollmentService = nodeEnrollmentService != null
                ? nodeEnrollmentService
                : new NodeEnrollmentService(this.clusterCa, DEFAULT_CLUSTER_ID, bindHost + ":" + requestedPort);
        this.tokenCommitManager = tokenCommitManager != null
                ? tokenCommitManager
                : new TokenCommitManager(
                        (_, _) -> {},
                        (_, _, _, _, _) -> {});
        this.pipelineLifecycleManager = new PipelineLifecycleManager();
        this.orchestrator.setKvAdmissionController(this.kvAdmissionController);
    }

    public JobOrchestrator orchestrator() {
        return orchestrator;
    }

    public ModelCatalogRegistry modelCatalog() {
        return modelCatalog;
    }

    public NodeManager nodeManager() {
        return nodeManager;
    }

    public ClusterCertificateAuthority clusterCa() {
        return clusterCa;
    }

    public NodeEnrollmentService nodeEnrollmentService() {
        return nodeEnrollmentService;
    }

    public TokenCommitManager tokenCommitManager() {
        return tokenCommitManager;
    }

    public void setTokenCommitManager(TokenCommitManager tokenCommitManager) {
        this.tokenCommitManager = Objects.requireNonNull(tokenCommitManager, "tokenCommitManager must not be null");
    }

    public PipelineLifecycleManager pipelineLifecycleManager() {
        return pipelineLifecycleManager;
    }

    public void setPipelineLifecycleManager(PipelineLifecycleManager pipelineLifecycleManager) {
        this.pipelineLifecycleManager = Objects.requireNonNull(
                pipelineLifecycleManager, "pipelineLifecycleManager must not be null");
    }

    public MtlsNodeControlServer mtlsNodeControlServer() {
        return mtlsNodeControlServer;
    }

    public KvAdmissionController kvAdmissionController() {
        return kvAdmissionController;
    }

    public void setMtlsNodeControlServer(MtlsNodeControlServer mtlsNodeControlServer) {
        this.mtlsNodeControlServer = Objects.requireNonNull(
                mtlsNodeControlServer, "mtlsNodeControlServer must not be null");
    }

    public void setNodeEnrollmentService(
            ClusterCertificateAuthority clusterCa,
            NodeEnrollmentService nodeEnrollmentService
    ) {
        this.clusterCa = Objects.requireNonNull(clusterCa, "clusterCa must not be null");
        this.nodeEnrollmentService = Objects.requireNonNull(nodeEnrollmentService, "nodeEnrollmentService must not be null");
    }

    public synchronized void start() throws IOException {
        if (running.get()) {
            return;
        }
        HttpServer httpServer = HttpServer.create(new InetSocketAddress(bindHost, requestedPort), 0);
        ExecutorService vtExecutor = Executors.newVirtualThreadPerTaskExecutor();
        httpServer.setExecutor(vtExecutor);
        httpServer.createContext("/", this::dispatch);
        this.server = httpServer;
        this.executor = vtExecutor;
        running.set(true);
        httpServer.start();
    }

    public int boundPort() {
        HttpServer httpServer = this.server;
        if (httpServer == null) {
            throw new IllegalStateException("Server has not been started");
        }
        return httpServer.getAddress().getPort();
    }

    public synchronized void stop() {
        if (!running.compareAndSet(true, false)) {
            return;
        }
        HttpServer httpServer = this.server;
        ExecutorService vtExecutor = this.executor;
        this.server = null;
        this.executor = null;
        if (httpServer != null) {
            httpServer.stop(0);
        }
        if (vtExecutor != null) {
            vtExecutor.shutdownNow();
            try {
                vtExecutor.awaitTermination(2, TimeUnit.SECONDS);
            } catch (InterruptedException ex) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private void dispatch(HttpExchange exchange) throws IOException {
        String method = exchange.getRequestMethod().toUpperCase(java.util.Locale.ROOT);
        String rawPath = exchange.getRequestURI().getRawPath();
        String path = rawPath == null ? "/" : rawPath;

        try {
            if ("/api/v1/health".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleHealth(exchange);
                return;
            }

            if (path.startsWith("/api/v1/") && authConfig.isBearerAuthEnabled()) {
                String authHeader = exchange.getRequestHeaders().getFirst("Authorization");
                String token = ControlPlaneAuth.extractBearerToken(authHeader);
                if (token == null || !ControlPlaneAuth.constantTimeEquals(token, authConfig.bearerToken())) {
                    sendJson(exchange, 401, "{\"error\":\"unauthorized\"}");
                    return;
                }
            }

            if ("/api/v1/workers".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleListWorkers(exchange);
                return;
            }

            if ("/api/v1/workers/register".equals(path)) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleRegisterWorker(exchange);
                return;
            }

            if ("/api/v1/workers/sweep-stale".equals(path)) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleSweepStaleWorkers(exchange);
                return;
            }

            if ("/api/v1/sessions".equals(path)) {
                if ("GET".equals(method)) {
                    handleListSessions(exchange);
                    return;
                }
                if ("POST".equals(method)) {
                    handleCreateSession(exchange);
                    return;
                }
                sendMethodNotAllowed(exchange, "GET, POST");
                return;
            }

            if ("/api/v1/manifests/sign".equals(path)) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleSignManifest(exchange);
                return;
            }

            if ("/api/v1/jobs".equals(path)) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleSubmitJob(exchange);
                return;
            }

            if ("/api/v1/telemetry/stream".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleTelemetryStream(exchange);
                return;
            }

            String workerId = matchSingleSegment(path, "/api/v1/workers/", "/heartbeat");
            if (workerId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleHeartbeat(exchange, workerId);
                return;
            }

            String failedWorkerId = matchSingleSegment(path, "/api/v1/workers/", "/failure");
            if (failedWorkerId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleWorkerFailure(exchange, failedWorkerId);
                return;
            }

            String cancelSessionId = matchSingleSegment(path, "/api/v1/sessions/", "/cancel");
            if (cancelSessionId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleCancelSession(exchange, cancelSessionId);
                return;
            }

            String summarySessionId = matchSingleSegment(path, "/api/v1/sessions/", "/summary");
            if (summarySessionId != null) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleSessionSummary(exchange, summarySessionId);
                return;
            }

            String streamSessionId = matchSingleSegment(path, "/api/v1/sessions/", "/stream");
            if (streamSessionId != null) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleSessionStream(exchange, streamSessionId);
                return;
            }

            String messagesSessionId = matchSingleSegment(path, "/api/v1/sessions/", "/messages");
            if (messagesSessionId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleSessionMessage(exchange, messagesSessionId);
                return;
            }

            String sessionId = matchSingleSegment(path, "/api/v1/sessions/", "");
            if (sessionId != null) {
                if ("GET".equals(method)) {
                    handleSessionSummary(exchange, sessionId);
                    return;
                }
                if ("DELETE".equals(method)) {
                    handleDeleteSession(exchange, sessionId);
                    return;
                }
                sendMethodNotAllowed(exchange, "GET, DELETE");
                return;
            }

            if ("/api/v1/cluster/status".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleClusterStatus(exchange);
                return;
            }

            if ("/api/v1/cluster/topology".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleClusterTopology(exchange);
                return;
            }

            if ("/api/v1/cluster/metrics".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleClusterMetrics(exchange);
                return;
            }

            if ("/api/v1/cluster/capabilities".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleClusterCapabilities(exchange);
                return;
            }

            if ("/api/v1/cluster/links".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleClusterLinks(exchange);
                return;
            }

            if ("/api/v1/cluster/placement-plan".equals(path)) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleClusterPlacementPlan(exchange);
                return;
            }

            if ("/api/v1/models".equals(path)) {
                if ("GET".equals(method)) {
                    handleListModels(exchange);
                    return;
                }
                if ("POST".equals(method)) {
                    handleRegisterModel(exchange);
                    return;
                }
                sendMethodNotAllowed(exchange, "GET, POST");
                return;
            }

            String manifestModelId = matchSingleSegment(path, "/api/v1/models/", "/manifest");
            if (manifestModelId != null) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleGetModelManifest(exchange, manifestModelId);
                return;
            }

            String modelId = matchSingleSegment(path, "/api/v1/models/", "");
            if (modelId != null) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleGetModel(exchange, modelId);
                return;
            }

            if ("/api/v1/nodes".equals(path)) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleListNodes(exchange);
                return;
            }

            if ("/api/v1/nodes/enrollment-tokens".equals(path)) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleCreateEnrollmentToken(exchange);
                return;
            }

            if ("/api/v1/nodes/enroll".equals(path)) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleEnrollNode(exchange);
                return;
            }

            String drainNodeId = matchSingleSegment(path, "/api/v1/nodes/", "/drain");
            if (drainNodeId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleDrainNode(exchange, drainNodeId);
                return;
            }

            String resumeNodeId = matchSingleSegment(path, "/api/v1/nodes/", "/resume");
            if (resumeNodeId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleResumeNode(exchange, resumeNodeId);
                return;
            }

            String revokeNodeId = matchSingleSegment(path, "/api/v1/nodes/", "/revoke");
            if (revokeNodeId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleRevokeNode(exchange, revokeNodeId);
                return;
            }

            String rotateNodeId = matchSingleSegment(path, "/api/v1/nodes/", "/rotate");
            if (rotateNodeId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleRotateNode(exchange, rotateNodeId);
                return;
            }

            String probesNodeId = matchSingleSegment(path, "/api/v1/nodes/", "/probes");
            if (probesNodeId != null) {
                if (!"POST".equals(method)) {
                    sendMethodNotAllowed(exchange, "POST");
                    return;
                }
                handleRecordNodeProbe(exchange, probesNodeId);
                return;
            }

            String nodeId = matchSingleSegment(path, "/api/v1/nodes/", "");
            if (nodeId != null) {
                if (!"GET".equals(method)) {
                    sendMethodNotAllowed(exchange, "GET");
                    return;
                }
                handleGetNode(exchange, nodeId);
                return;
            }

            sendError(exchange, 404, "NOT_FOUND", "Unknown path: " + path);
        } catch (EnrollmentException ex) {
            int status = switch (ex.errorCode()) {
                case INVALID_TOKEN, TOKEN_EXPIRED, INVALID_CA_FINGERPRINT -> 401;
                case TOKEN_ALREADY_USED, PERMISSION_DENIED -> 403;
                case INVALID_CSR -> 400;
                case RATE_LIMITED -> 429;
                case NOT_FOUND -> 404;
            };
            sendError(exchange, status, ex.errorCode().name(), ex.getMessage());
        } catch (InsufficientVramException ex) {
            sendError(exchange, 503, "INSUFFICIENT_VRAM", ex.getMessage());
        } catch (NoSuchElementException ex) {
            sendError(exchange, 404, "NOT_FOUND", ex.getMessage());
        } catch (IllegalStateException ex) {
            sendError(exchange, 409, "CONFLICT", ex.getMessage());
        } catch (IllegalArgumentException | JsonParseException ex) {
            sendError(exchange, 400, "BAD_REQUEST", ex.getMessage());
        } catch (Exception ex) {
            sendError(exchange, 500, "INTERNAL_ERROR", ex.getMessage() == null ? ex.getClass().getSimpleName() : ex.getMessage());
        } finally {
            exchange.close();
        }
    }

    private void handleHealth(HttpExchange exchange) throws IOException {
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("status", "ok")
                .field("specVersion", SPEC_VERSION)
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleListWorkers(HttpExchange exchange) throws IOException {
        List<WorkerView> views = orchestrator.listWorkerViews();
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (WorkerView view : views) {
            writeWorkerJson(w, view);
        }
        w.endArray();
        sendJson(exchange, 200, w.toString());
    }

    private void handleRegisterWorker(HttpExchange exchange) throws IOException {
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String workerId = requireString(body, "workerId");
        WorkerState state = optionalEnum(body, "state", WorkerState.class, WorkerState.AVAILABLE);

        long vramTotal = optionalLong(body, "vramTotalBytes", 0L);
        long vramUsed;
        if (body.containsKey("vramUsedBytes") && body.get("vramUsedBytes") != null) {
            vramUsed = requireLong(body, "vramUsedBytes");
        } else if (body.containsKey("vramAvailableBytes") && body.get("vramAvailableBytes") != null) {
            long vramAvail = requireLong(body, "vramAvailableBytes");
            vramUsed = Math.max(0L, vramTotal - vramAvail);
        } else {
            vramUsed = 0L;
        }

        long ramTotal = optionalLong(body, "ramTotalBytes", 0L);
        long ramAvailable;
        if (body.containsKey("ramAvailableBytes") && body.get("ramAvailableBytes") != null) {
            ramAvailable = requireLong(body, "ramAvailableBytes");
        } else if (body.containsKey("ramUsedBytes") && body.get("ramUsedBytes") != null) {
            long ramUsed = requireLong(body, "ramUsedBytes");
            ramAvailable = Math.max(0L, ramTotal - ramUsed);
        } else {
            ramAvailable = ramTotal;
        }

        int activeSessions = optionalInt(body, "activeSessions", 0);
        int maxConcurrent = optionalInt(body, "maxConcurrentSessions", Math.max(1, activeSessions));
        if (maxConcurrent <= 0) {
            maxConcurrent = 1;
        }

        String host = optionalString(body, "p2pHost");
        if (host == null || host.isBlank()) {
            host = optionalString(body, "hostname");
        }
        if (host == null || host.isBlank()) {
            throw new IllegalArgumentException("p2pHost or hostname is required");
        }
        int p2pPort = optionalInt(body, "p2pPort", DEFAULT_P2P_PORT);

        Instant lastSeen = optionalInstant(body, "lastSeen");
        if (lastSeen == null) {
            lastSeen = optionalInstant(body, "lastHeartbeatUtc");
        }
        if (lastSeen == null) {
            lastSeen = Instant.now();
        }

        String computeBackend = optionalString(body, "computeBackend");
        WorkerSnapshot snapshot = new WorkerSnapshot(
                workerId,
                state,
                vramTotal,
                vramUsed,
                ramTotal,
                ramAvailable,
                activeSessions,
                maxConcurrent,
                host,
                p2pPort,
                lastSeen);
        orchestrator.registerWorker(snapshot, computeBackend);

        WorkerView view = orchestrator.listWorkerViews().stream()
                .filter(v -> v.snapshot().workerId().equals(workerId))
                .findFirst()
                .orElse(new WorkerView(snapshot, null, null, computeBackend));

        JsonWriter w = new JsonWriter();
        writeWorkerJson(w, view);
        sendJson(exchange, 201, w.toString());
    }

    private void handleHeartbeat(HttpExchange exchange, String workerId) throws IOException {
        String raw = readBodyUtf8(exchange);
        Map<String, Object> body = raw.isBlank() ? Map.of() : requireJsonObject(raw);

        WorkerState state = optionalEnum(body, "state", WorkerState.class, null);
        WorkerMetrics metrics = parseOptionalMetrics(workerId, body);
        WorkerSnapshot updated = orchestrator.recordHeartbeat(workerId, state, metrics);

        WorkerView view = orchestrator.listWorkerViews().stream()
                .filter(v -> v.snapshot().workerId().equals(workerId))
                .findFirst()
                .orElse(new WorkerView(updated, metrics, null, null));

        JsonWriter w = new JsonWriter();
        writeWorkerJson(w, view);
        sendJson(exchange, 200, w.toString());
    }

    private void handleWorkerFailure(HttpExchange exchange, String workerId) throws IOException {
        String raw = readBodyUtf8(exchange);
        Map<String, Object> body = raw.isBlank() ? Map.of() : requireJsonObject(raw);
        String reason = optionalString(body, "reason");
        WorkerFailureReport report = orchestrator.reportWorkerFailure(workerId, reason);

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("workerId", report.workerId())
                .field("workerState", report.workerState().name())
                .fieldRaw("affectedSessionIds", serializeStringArray(report.affectedSessionIds()))
                .fieldRaw("recoveredSessionIds", serializeStringArray(report.recoveredSessionIds()))
                .fieldRaw("failedSessionIds", serializeStringArray(report.failedSessionIds()))
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleSubmitJob(HttpExchange exchange) throws IOException {
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String prompt = requireString(body, "prompt");
        String modelId = requireString(body, "modelId");

        SamplingConfig sampling = parseSamplingConfig(body);
        StopConfig stop = parseStopConfig(body);
        String gpuBackend = optionalString(body, "gpuBackend");
        Integer mainGpu = body.containsKey("mainGpu") && body.get("mainGpu") != null
                ? optionalInt(body, "mainGpu", -1)
                : null;
        Integer gpuLayers = body.containsKey("gpuLayers") && body.get("gpuLayers") != null
                ? optionalInt(body, "gpuLayers", -1)
                : null;
        JobOrchestrator.GpuSelection gpuSelection = (gpuBackend != null || mainGpu != null || gpuLayers != null)
                ? new JobOrchestrator.GpuSelection(gpuBackend, mainGpu, gpuLayers)
                : null;
        List<ChatMessage> messages = parseMessages(body);

        int totalLayers = optionalInt(body, "totalLayers", orchestrator.defaultTotalLayers());
        long weightsBytes = optionalLong(body, "weightsBytes", orchestrator.defaultWeightsBytes());
        long globalsBytes = optionalLong(body, "globalsBytes", orchestrator.defaultGlobalsBytes());
        long kvBytes = optionalLong(body, "kvBytes", orchestrator.defaultKvBytes());

        JobSubmissionResult result = orchestrator.submitJob(
                modelId,
                prompt,
                totalLayers,
                weightsBytes,
                globalsBytes,
                kvBytes,
                sampling,
                stop,
                gpuSelection,
                messages);

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("sessionId", result.sessionId())
                .field("jobId", result.jobId())
                .field("state", result.state().name())
                .field("sessionState", result.state().name())
                .endObject();
        sendJson(exchange, 201, w.toString());
    }

    private void handleCreateSession(HttpExchange exchange) throws IOException {
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String modelId = requireString(body, "modelId");

        int nCtx = optionalInt(body, "nCtx", 4096);
        if (nCtx <= 0) {
            throw new IllegalArgumentException("Field 'nCtx' must be > 0");
        }

        String requestedSessionId = optionalString(body, "sessionId");
        if (body.containsKey("sessionId") && (requestedSessionId == null || requestedSessionId.isBlank())) {
            throw new IllegalArgumentException("Field 'sessionId' must not be blank");
        }
        String sessionId = (requestedSessionId != null && !requestedSessionId.isBlank())
                ? requestedSessionId
                : "sess-" + UUID.randomUUID();
        // Duplicate sessionId must fail with 409 CONFLICT before KV admission can evict or reject.
        if (v2Sessions.containsKey(sessionId)) {
            throw new IllegalStateException("Session already exists: " + sessionId);
        }

        SamplingConfig samplingConfig = parseSamplingConfig(body);
        StopConfig stopConfig = parseStopConfig(body);
        int totalLayers = optionalInt(body, "totalLayers", orchestrator.defaultTotalLayers());
        if (totalLayers <= 0) {
            throw new IllegalArgumentException("Field 'totalLayers' must be > 0");
        }
        long weightsBytes = optionalLong(body, "weightsBytes", orchestrator.defaultWeightsBytes());
        if (weightsBytes <= 0) {
            throw new IllegalArgumentException("Field 'weightsBytes' must be > 0");
        }
        long globalsBytes = optionalLong(body, "globalsBytes", orchestrator.defaultGlobalsBytes());
        long kvBytes = optionalLong(body, "kvBytes", orchestrator.defaultKvBytes());
        if (globalsBytes < 0 || kvBytes < 0) {
            throw new IllegalArgumentException("Byte sizes must be >= 0");
        }

        Instant createdAt = Instant.now();
        V2SessionRecord record = new V2SessionRecord(
                sessionId,
                modelId,
                nCtx,
                samplingConfig,
                stopConfig,
                totalLayers,
                weightsBytes,
                globalsBytes,
                kvBytes,
                createdAt);
        KvAdmissionOutcome kvOutcome = admitKvForSession(
                sessionId, modelId, totalLayers, nCtx, kvBytes, body, createdAt);
        if (!kvOutcome.admitted()) {
            sendKvRejection(exchange, modelId, kvOutcome.requiredBytes(), kvOutcome.candidateNodeIds());
            return;
        }
        if (v2Sessions.putIfAbsent(sessionId, record) != null) {
            kvAdmissionController.releaseSession(sessionId);
            throw new IllegalStateException("Session already exists: " + sessionId);
        }
        record.kvNodeId = kvOutcome.reservedBytes() > 0L ? kvOutcome.nodeId() : null;
        record.kvReservedBytes = kvOutcome.reservedBytes();
        try {
            tokenCommitManager.createSession(sessionId, 1L);
        } catch (RuntimeException ex) {
            v2Sessions.remove(sessionId, record);
            kvAdmissionController.releaseSession(sessionId);
            throw ex;
        }
        for (String evictedId : kvOutcome.evictedSessionIds()) {
            evictV2SessionForKv(evictedId);
        }
        if (!kvOutcome.evictedSessionIds().isEmpty()) {
            totalKvEvictions.addAndGet(kvOutcome.evictedSessionIds().size());
        }

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("sessionId", sessionId)
                .field("modelId", modelId)
                .field("nCtx", nCtx)
                .field("state", "CREATED")
                .field("sessionState", "CREATED")
                .field("createdAtUtc", createdAt.toString());
        if (kvOutcome.nodeId() != null) {
            w.field("kvNodeId", kvOutcome.nodeId())
                    .field("kvReservedBytes", kvOutcome.reservedBytes())
                    .fieldRaw("kvEvictedSessionIds", serializeStringArray(kvOutcome.evictedSessionIds()));
        }
        if (kvOutcome.placement() != null) {
            OffloadPlan placement = kvOutcome.placement();
            JsonWriter planJson = new JsonWriter();
            planJson.beginObject()
                    .field("nodeId", placement.nodeId())
                    .field("architecture", placement.architecture().name())
                    .field("backend", placement.backend().name())
                    .field("assignedLayers", placement.assignedLayers())
                    .field("gpuOffloadLayers", placement.gpuOffloadLayers())
                    .field("cpuFallbackLayers", placement.cpuFallbackLayers())
                    .field("estimatedVramUsedBytes", placement.estimatedVramUsedBytes())
                    .endObject();
            w.fieldRaw("placement", planJson.toString());
        }
        w.endObject();
        sendJson(exchange, 201, w.toString());
    }

    private record KvAdmissionOutcome(
            boolean admitted,
            String nodeId,
            long reservedBytes,
            long requiredBytes,
            List<String> evictedSessionIds,
            List<String> candidateNodeIds,
            OffloadPlan placement
    ) {
    }

    private KvAdmissionOutcome admitKvForSession(
            String sessionId,
            String modelId,
            int requestedTotalLayers,
            int nCtx,
            long fallbackKvBytes,
            Map<String, Object> body,
            Instant now
    ) {
        ModelCatalogEntry entry = modelCatalog.get(modelId).orElse(null);
        int layers = entry != null ? entry.totalLayers() : requestedTotalLayers;
        int kvHeads = body.containsKey("kvHeads")
                ? requireInt(body, "kvHeads")
                : (entry != null ? entry.kvHeads() : 0);
        int headDim = body.containsKey("headDim")
                ? requireInt(body, "headDim")
                : (entry != null ? entry.headDim() : 0);
        String rawKvDtype = optionalString(body, "kvDtype");
        if (rawKvDtype == null || rawKvDtype.isBlank()) {
            rawKvDtype = entry != null ? entry.kvDtype() : null;
        }
        long requiredBytes;
        if (kvHeads > 0 && headDim > 0 && rawKvDtype != null && !rawKvDtype.isBlank()) {
            KvDtype dtype;
            try {
                dtype = KvDtype.valueOf(rawKvDtype.trim().toUpperCase(Locale.ROOT));
            } catch (IllegalArgumentException ex) {
                throw new IllegalArgumentException("Unsupported kvDtype: " + rawKvDtype);
            }
            requiredBytes = new ModelKvShape(layers, kvHeads, headDim, dtype)
                    .bytesForFullContext(layers, nCtx);
        } else {
            requiredBytes = Math.max(0L, fallbackKvBytes);
        }

        String requestedNodeId = optionalString(body, "nodeId");
        List<NodeView> schedulable = nodeManager.listNodes().stream()
                .filter(NodeView::isSchedulable)
                .toList();
        List<NodeView> candidates;
        if (requestedNodeId != null && !requestedNodeId.isBlank()) {
            NodeView node = nodeManager.listNodes().stream()
                    .filter(n -> n.nodeId().equals(requestedNodeId))
                    .findFirst()
                    .orElseThrow(() -> new NoSuchElementException("Unknown node: " + requestedNodeId));
            if (!node.isSchedulable()) {
                throw new IllegalStateException("Node is not schedulable: " + requestedNodeId);
            }
            candidates = List.of(node);
        } else {
            candidates = schedulable.stream()
                    .sorted(Comparator.comparingLong(
                                    (NodeView node) -> freeKvBytesForNode(node))
                            .reversed()
                            .thenComparing(NodeView::nodeId))
                    .toList();
        }
        if (candidates.isEmpty()) {
            // No schedulable node: keep v1.2-style session creation working without KV placement.
            return new KvAdmissionOutcome(true, null, 0L, requiredBytes, List.of(), List.of(), null);
        }

        List<String> candidateIds = candidates.stream().map(NodeView::nodeId).toList();
        long nowMs = now.toEpochMilli();
        NodeView unmeteredNode = null;
        int meteredCandidates = 0;
        for (NodeView node : candidates) {
            String nodeId = node.nodeId();
            if (!kvAdmissionController.hasNodeBudget(nodeId)) {
                long derivedBudget = deriveNodeKvBudget(node);
                if (derivedBudget <= 0L) {
                    // READY node with zero/unknown memory: fallback only when no metered node exists.
                    if (unmeteredNode == null) {
                        unmeteredNode = node;
                    }
                    continue;
                }
                kvAdmissionController.setNodeKvBudget(nodeId, derivedBudget);
            }
            meteredCandidates++;
            AdmissionResult result = kvAdmissionController.admitSession(
                    sessionId, nodeId, requiredBytes, nowMs);
            if (result.status() == AdmissionStatus.REJECTED_INSUFFICIENT_KV) {
                continue;
            }
            OffloadPlan placement = computeSessionPlacement(entry, node, layers, requiredBytes, body);
            return new KvAdmissionOutcome(
                    true,
                    nodeId,
                    result.reservedBytes(),
                    requiredBytes,
                    result.evictedSessionIds(),
                    candidateIds,
                    placement);
        }
        if (meteredCandidates == 0 && unmeteredNode != null) {
            // Allow the session through on the unmetered READY node only when no metered node exists.
            return new KvAdmissionOutcome(
                    true, unmeteredNode.nodeId(), 0L, requiredBytes, List.of(), candidateIds, null);
        }
        return new KvAdmissionOutcome(false, null, 0L, requiredBytes, List.of(), candidateIds, null);
    }

    private long deriveNodeKvBudget(NodeView node) {
        NodeCapabilities caps = node.capabilities();
        if (caps == null) {
            return 0L;
        }
        if (caps.vramAvailableBytes() > 0L) {
            return caps.vramAvailableBytes();
        }
        return Math.max(0L, caps.ramAvailableBytes());
    }

    private long freeKvBytesForNode(NodeView node) {
        String nodeId = node.nodeId();
        long budget = kvAdmissionController.hasNodeBudget(nodeId)
                ? kvAdmissionController.nodeBudget(nodeId)
                : deriveNodeKvBudget(node);
        return Math.max(0L, budget - kvAdmissionController.reservedBytes(nodeId));
    }

    private OffloadPlan computeSessionPlacement(
            ModelCatalogEntry entry,
            NodeView node,
            int assignedLayers,
            long kvReserveBytes,
            Map<String, Object> body
    ) {
        NodeCapabilities caps = node.capabilities();
        if (caps == null || caps.computeBackend() == null || caps.computeBackend().isBlank()) {
            return null;
        }
        long bytesPerLayer;
        if (entry != null && entry.sizeBytes() > 0L && entry.totalLayers() > 0) {
            bytesPerLayer = Math.max(1L, (entry.sizeBytes() + entry.totalLayers() - 1L) / entry.totalLayers());
        } else if (body.containsKey("bytesPerLayer")) {
            bytesPerLayer = requireLong(body, "bytesPerLayer");
        } else {
            return null;
        }
        if (bytesPerLayer <= 0L) {
            return null;
        }
        int safetyMarginPct = optionalInt(body, "safetyMarginPct", 10);
        if (safetyMarginPct < 0 || safetyMarginPct > 100) {
            throw new IllegalArgumentException("safetyMarginPct must be in [0, 100]");
        }
        ModelArchitecture architecture = entry != null
                ? ModelArchitecture.fromString(entry.architecture())
                : ModelArchitecture.LLAMA;
        GpuBackendType backend = resolveGpuBackend(caps.computeBackend());
        NodeGpuCapacity capacity = new NodeGpuCapacity(
                node.nodeId(), backend, caps.vramTotalBytes(), caps.vramAvailableBytes(), safetyMarginPct);
        return orchestrator.planGpuPlacement(
                architecture, capacity, assignedLayers, bytesPerLayer, kvReserveBytes);
    }

    private void evictV2SessionForKv(String evictedId) {
        // §9.3 rule 1: free the idle session's KV reservation while keeping the
        // session record usable so its next turn can re-prefill lazily.
        V2SessionRecord v2 = v2Sessions.get(evictedId);
        if (v2 == null) {
            return;
        }
        String orchSessionId;
        synchronized (v2.streamLock) {
            orchSessionId = v2.activeOrchestratorSessionId;
            if (v2.turnLive) {
                finishTurnLocked(v2, v2.activeTurnId, FinishReason.CANCELLED, orchSessionId, null);
            }
            v2.kvNodeId = null;
            v2.kvReservedBytes = 0L;
            v2.state = "EVICTED";
        }
        if (orchSessionId != null) {
            orchestrator.cancelSession(orchSessionId);
        }
        orchestratorToV2SessionId.values().removeIf(evictedId::equals);
    }

    private static void sendKvRejection(
            HttpExchange exchange,
            String modelId,
            long requiredBytes,
            List<String> nodeIds
    ) throws IOException {
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("error", "REJECTED_INSUFFICIENT_KV")
                .field("message", "Insufficient KV cache capacity for model " + modelId
                        + " (requiredBytes=" + requiredBytes + ")")
                .field("modelId", modelId)
                .field("requiredBytes", requiredBytes)
                .fieldRaw("nodes", serializeStringArray(nodeIds))
                .endObject();
        sendJson(exchange, 409, w.toString());
    }

    private void handleDeleteSession(HttpExchange exchange, String sessionId) throws IOException {
        V2SessionRecord v2Session = v2Sessions.remove(sessionId);
        if (v2Session != null) {
            String orchSessionId;
            synchronized (v2Session.streamLock) {
                orchSessionId = v2Session.activeOrchestratorSessionId;
                if (v2Session.turnLive) {
                    finishTurnLocked(v2Session, v2Session.activeTurnId, FinishReason.CANCELLED, orchSessionId, null);
                }
                v2Session.state = "EVICTED";
                for (V2StreamSubscriber sub : v2Session.streamSubscribers) {
                    sub.offerClose();
                }
                v2Session.streamSubscribers.clear();
            }
            if (orchSessionId != null) {
                orchestrator.cancelSession(orchSessionId);
            }
            kvAdmissionController.releaseSession(sessionId);
            orchestratorToV2SessionId.values().removeIf(sessionId::equals);
            JsonWriter w = new JsonWriter();
            w.beginObject()
                    .field("sessionId", sessionId)
                    .field("state", "EVICTED")
                    .field("sessionState", "EVICTED")
                    .endObject();
            sendJson(exchange, 200, w.toString());
            return;
        }

        boolean knownInOrchestrator = orchestrator.getSessionState(sessionId).isPresent();
        boolean knownInTokenCommit = isTrackedByTokenCommitManager(sessionId);
        if (!knownInOrchestrator && !knownInTokenCommit) {
            sendError(exchange, 404, "NOT_FOUND", "Unknown session: " + sessionId);
            return;
        }
        if (knownInOrchestrator) {
            orchestrator.cancelSession(sessionId);
        }
        kvAdmissionController.releaseSession(sessionId);
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("sessionId", sessionId)
                .field("state", "EVICTED")
                .field("sessionState", "EVICTED")
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleCancelSession(HttpExchange exchange, String sessionId) throws IOException {
        V2SessionRecord v2Session = v2Sessions.get(sessionId);
        if (v2Session != null) {
            String orchSessionId;
            synchronized (v2Session.streamLock) {
                orchSessionId = v2Session.activeOrchestratorSessionId;
                if (v2Session.turnLive) {
                    finishTurnLocked(v2Session, v2Session.activeTurnId, FinishReason.CANCELLED, orchSessionId, null);
                }
                v2Session.state = "CANCELLED";
            }
            if (orchSessionId != null) {
                orchestrator.cancelSession(orchSessionId);
            }
            kvAdmissionController.releaseSession(sessionId);
            JsonWriter w = new JsonWriter();
            w.beginObject()
                    .field("sessionId", sessionId)
                    .field("state", "CANCELLED")
                    .field("sessionState", "CANCELLED")
                    .endObject();
            sendJson(exchange, 200, w.toString());
            return;
        }

        Optional<SessionState> stateOpt = orchestrator.cancelSession(sessionId);
        if (stateOpt.isEmpty()) {
            sendError(exchange, 404, "NOT_FOUND", "Unknown session: " + sessionId);
            return;
        }
        kvAdmissionController.releaseSession(sessionId);
        String stateName = stateOpt.get().name();
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("sessionId", sessionId)
                .field("state", stateName)
                .field("sessionState", stateName)
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleSweepStaleWorkers(HttpExchange exchange) throws IOException {
        String raw = readBodyUtf8(exchange);
        Map<String, Object> body = raw.isBlank() ? Map.of() : requireJsonObject(raw);
        long maxAgeMs = optionalLong(body, "maxAgeMs", DEFAULT_SWEEP_MAX_AGE_MS);
        if (maxAgeMs < 0L) {
            throw new IllegalArgumentException("Field 'maxAgeMs' must be >= 0");
        }
        List<String> staleWorkers = orchestrator.sweepStaleWorkers(Duration.ofMillis(maxAgeMs), Instant.now());

        JsonWriter w = new JsonWriter();
        w.beginObject();
        w.fieldRaw("staleWorkers", serializeStringArray(staleWorkers));
        w.field("count", staleWorkers.size());
        w.endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleListSessions(HttpExchange exchange) throws IOException {
        List<SessionSummaryView> orchSessions = orchestrator.listSessions();
        List<String> serializedEntries = new ArrayList<>();

        for (V2SessionRecord v2 : v2Sessions.values().stream()
                .sorted(java.util.Comparator.comparing(r -> r.sessionId))
                .toList()) {
            JsonWriter entryWriter = new JsonWriter();
            writeV2SessionSummaryJson(entryWriter, v2);
            serializedEntries.add(entryWriter.toString());
        }
        for (SessionSummaryView view : orchSessions) {
            if (orchestratorToV2SessionId.containsKey(view.summary().sessionId())) {
                continue;
            }
            JsonWriter entryWriter = new JsonWriter();
            writeSessionSummaryJson(entryWriter, view);
            serializedEntries.add(entryWriter.toString());
        }

        StringBuilder arrayJson = new StringBuilder("[");
        for (int i = 0; i < serializedEntries.size(); i++) {
            if (i > 0) {
                arrayJson.append(',');
            }
            arrayJson.append(serializedEntries.get(i));
        }
        arrayJson.append(']');

        JsonWriter w = new JsonWriter();
        w.beginObject();
        w.fieldRaw("sessions", arrayJson.toString());
        w.endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleSignManifest(HttpExchange exchange) throws IOException {
        if (!authConfig.isManifestSigningEnabled()) {
            sendError(exchange, 503, "SIGNING_DISABLED", "Manifest HMAC key is not configured");
            return;
        }
        String raw = readBodyUtf8(exchange);
        if (raw.isBlank()) {
            throw new IllegalArgumentException("Request body must not be blank");
        }
        byte[] payloadBytes;
        Object parsed = tryParseJson(raw);
        if (parsed instanceof Map<?, ?> map && map.get("manifest") instanceof String manifestStr) {
            payloadBytes = manifestStr.getBytes(StandardCharsets.UTF_8);
        } else {
            payloadBytes = raw.getBytes(StandardCharsets.UTF_8);
        }
        byte[] keyBytes = authConfig.manifestHmacKey().getBytes(StandardCharsets.UTF_8);
        String hmacHex = ControlPlaneAuth.signManifest(keyBytes, payloadBytes);

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("hmacSha256", hmacHex)
                .field("algorithm", "HMAC-SHA256")
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleSessionSummary(HttpExchange exchange, String sessionId) throws IOException {
        V2SessionRecord v2Session = v2Sessions.get(sessionId);
        if (v2Session != null) {
            JsonWriter w = new JsonWriter();
            writeV2SessionSummaryJson(w, v2Session);
            sendJson(exchange, 200, w.toString());
            return;
        }
        Optional<SessionSummaryView> summaryOpt = orchestrator.getSessionSummaryView(sessionId);
        if (summaryOpt.isEmpty()) {
            sendError(exchange, 404, "NOT_FOUND", "Unknown session: " + sessionId);
            return;
        }
        JsonWriter w = new JsonWriter();
        writeSessionSummaryJson(w, summaryOpt.get());
        sendJson(exchange, 200, w.toString());
    }

    private void writeV2SessionSummaryJson(JsonWriter w, V2SessionRecord v2) {
        String orchId;
        String currentState;
        String currentTurnId;
        long lastTokenIdx;
        int basePromptTokens;
        int baseGeneratedTokens;
        int baseRecoveryCount;
        FinishReason recordedFinishReason;
        Instant completedAt;

        synchronized (v2.streamLock) {
            orchId = v2.activeOrchestratorSessionId;
            currentState = v2.state;
            currentTurnId = v2.activeTurnId;
            lastTokenIdx = v2.lastTokenIndex;
            basePromptTokens = v2.cumulativePromptTokens;
            baseGeneratedTokens = v2.cumulativeGeneratedTokens;
            baseRecoveryCount = v2.cumulativeRecoveryCount;
            recordedFinishReason = v2.lastFinishReason;
            completedAt = v2.lastCompletedAtUtc;
        }

        Optional<SessionSummaryView> orchSummaryOpt = orchId != null
                ? orchestrator.getSessionSummaryView(orchId)
                : Optional.empty();
        SessionSnapshot commitSnap = isTrackedByTokenCommitManager(v2.sessionId)
                ? tokenCommitManager.snapshot(v2.sessionId)
                : null;

        if (orchSummaryOpt.isPresent()) {
            SessionSummaryView view = orchSummaryOpt.get();
            ExecutionSummary s = view.summary();
            boolean rolledUp = v2.activeTurnMetricsRolledUpFor(orchId);
            int totalPromptTokens = rolledUp ? basePromptTokens : basePromptTokens + s.promptTokens();
            int totalGeneratedTokens = rolledUp ? baseGeneratedTokens : baseGeneratedTokens + s.generatedTokens();
            int totalRecoveryCount = rolledUp ? baseRecoveryCount : baseRecoveryCount + s.recoveryCount();
            FinishReason effectiveFinish = s.finishReason() != FinishReason.UNSPECIFIED
                    ? s.finishReason()
                    : recordedFinishReason;
            String finishReason = effectiveFinish == FinishReason.UNSPECIFIED ? null : effectiveFinish.name();
            String sessionStateName = view.sessionState().name();
            w.beginObject()
                    .field("sessionId", v2.sessionId)
                    .field("jobId", s.jobId())
                    .field("modelId", v2.modelId)
                    .field("nCtx", v2.nCtx)
                    .field("status", s.status().name())
                    .field("state", sessionStateName)
                    .field("sessionState", sessionStateName)
                    .fieldNullable("turnId", currentTurnId)
                    .field("promptTokens", totalPromptTokens)
                    .field("generatedTokens", totalGeneratedTokens)
                    .field("prefillDurationMs", s.prefillLatencyMs())
                    .field("decodeDurationMs", s.decodeLatencyMs())
                    .field("tokensPerSecond", s.avgTokensPerSec())
                    .field("recoveryCount", totalRecoveryCount)
                    .field("lastTokenIndex", commitSnap != null ? commitSnap.lastReleased() : lastTokenIdx)
                    .fieldNullable("finishReason", finishReason)
                    .fieldNullable("errorCode", null)
                    .fieldNullable("errorMessage", null)
                    .field("createdAtUtc", v2.createdAtUtc.toString())
                    .field("startedAtUtc", s.startedAt().toString())
                    .fieldNullable("completedAtUtc", view.terminal() ? s.completedAt().toString() : null)
                    .endObject();
            return;
        }

        String finishReason = recordedFinishReason == FinishReason.UNSPECIFIED ? null : recordedFinishReason.name();
        String statusName = switch (currentState) {
            case "COMPLETED" -> "COMPLETED";
            case "CANCELLED" -> "CANCELLED";
            case "FAILED", "EVICTED" -> "FAILED";
            case "GENERATING" -> "RUNNING";
            default -> "ACCEPTED";
        };
        w.beginObject()
                .field("sessionId", v2.sessionId)
                .fieldNullable("jobId", null)
                .field("modelId", v2.modelId)
                .field("nCtx", v2.nCtx)
                .field("status", statusName)
                .field("state", currentState)
                .field("sessionState", currentState)
                .fieldNullable("turnId", currentTurnId)
                .field("promptTokens", basePromptTokens)
                .field("generatedTokens", baseGeneratedTokens)
                .field("prefillDurationMs", 0.0)
                .field("decodeDurationMs", 0.0)
                .field("tokensPerSecond", 0.0)
                .field("recoveryCount", baseRecoveryCount)
                .field("lastTokenIndex", commitSnap != null ? commitSnap.lastReleased() : lastTokenIdx)
                .fieldNullable("finishReason", finishReason)
                .fieldNullable("errorCode", null)
                .fieldNullable("errorMessage", null)
                .field("createdAtUtc", v2.createdAtUtc.toString())
                .field("startedAtUtc", v2.createdAtUtc.toString())
                .fieldNullable("completedAtUtc", completedAt == null ? null : completedAt.toString())
                .endObject();
    }

    private void handleListModels(HttpExchange exchange) throws IOException {
        JsonWriter w = new JsonWriter();
        w.beginObject().fieldRaw("models", serializeModelsArray(modelCatalog.list())).endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleRegisterModel(HttpExchange exchange) throws IOException {
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String modelId = requireString(body, "modelId");

        String modelVersion = optionalString(body, "modelVersion");
        if (modelVersion == null || modelVersion.isBlank()) {
            modelVersion = optionalString(body, "version");
        }
        if (modelVersion == null || modelVersion.isBlank()) {
            modelVersion = "1.0.0";
        }

        String architecture = optionalString(body, "architecture");
        if (architecture == null) {
            architecture = "llama";
        } else if (architecture.isBlank()) {
            throw new IllegalArgumentException("Field 'architecture' must not be blank");
        }

        int numLayers = body.containsKey("numLayers")
                ? requireInt(body, "numLayers")
                : requireInt(body, "totalLayers");
        boolean tiedEmbeddings = optionalBoolean(body, "tiedEmbeddings", false);
        long sizeBytes = optionalLong(body, "sizeBytes", 0L);

        String manifestJson = extractManifestJson(body);
        String manifestSha256 = optionalString(body, "manifestSha256");
        if (manifestSha256 == null || manifestSha256.isBlank()) {
            manifestSha256 = "0".repeat(64);
        }
        String runtimeMode = optionalString(body, "runtimeMode");
        if (runtimeMode == null || runtimeMode.isBlank()) {
            runtimeMode = "V2_DAEMON";
        }
        Instant registeredAt = optionalInstant(body, "registeredAt");
        if (registeredAt == null) {
            registeredAt = Instant.now();
        }
        int kvHeads = optionalInt(body, "kvHeads", ModelCatalogRegistry.DEFAULT_KV_HEADS);
        int headDim = optionalInt(body, "headDim", ModelCatalogRegistry.DEFAULT_HEAD_DIM);
        String kvDtype = optionalString(body, "kvDtype");
        if (kvDtype == null || kvDtype.isBlank()) {
            kvDtype = ModelCatalogRegistry.DEFAULT_KV_DTYPE;
        }

        ModelCatalogEntry entry = modelCatalog.register(new ModelCatalogEntry(
                modelId,
                architecture,
                modelVersion,
                numLayers,
                tiedEmbeddings,
                sizeBytes,
                manifestSha256,
                runtimeMode,
                registeredAt,
                kvHeads,
                headDim,
                kvDtype));
        if (manifestJson != null && !manifestJson.isBlank()) {
            modelManifests.put(modelId, manifestJson);
        }

        JsonWriter w = new JsonWriter();
        writeModelJson(w, entry);
        sendJson(exchange, 201, w.toString());
    }

    private void handleGetModel(HttpExchange exchange, String modelId) throws IOException {
        ModelCatalogEntry entry = modelCatalog.get(modelId)
                .orElseThrow(() -> new NoSuchElementException("Unknown model: " + modelId));
        JsonWriter w = new JsonWriter();
        writeModelJson(w, entry);
        sendJson(exchange, 200, w.toString());
    }

    private void handleGetModelManifest(HttpExchange exchange, String modelId) throws IOException {
        String manifestJson = modelManifests.get(modelId);
        if (manifestJson == null) {
            throw new NoSuchElementException("Manifest not found for model: " + modelId);
        }
        sendJson(exchange, 200, manifestJson);
    }

    private void handleListNodes(HttpExchange exchange) throws IOException {
        List<NodeView> views = nodeManager.listNodes();
        JsonWriter w = new JsonWriter();
        w.beginObject().fieldRaw("nodes", serializeNodesArray(views)).endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleGetNode(HttpExchange exchange, String nodeId) throws IOException {
        NodeView view = nodeManager.requireNodeView(nodeId);
        List<NodeStateTransition> transitions = nodeManager.getTransitions(nodeId);
        JsonWriter w = new JsonWriter();
        writeNodeJson(w, view, transitions);
        sendJson(exchange, 200, w.toString());
    }

    private void handleCreateEnrollmentToken(HttpExchange exchange) throws IOException {
        EnrollmentTokenIssuer issuer = this.enrollmentTokenIssuer;
        if (issuer != null) {
            JoinCodePayload payload = issuer.issue();
            JsonWriter w = new JsonWriter();
            w.beginObject()
                    .field("coordinatorAddress", payload.coordinatorAddress())
                    .field("token", payload.token())
                    .field("joinToken", payload.token())
                    .field("caFingerprintSha256", payload.caFingerprintSha256())
                    .field("clusterId", DEFAULT_CLUSTER_ID)
                    .field("expiresAt", payload.expiresAt().toString())
                    .field("expiresAtUtc", payload.expiresAt().toString())
                    .endObject();
            sendJson(exchange, 201, w.toString());
            return;
        }
        String raw = readBodyUtf8(exchange);
        Map<String, Object> body = raw.isBlank() ? Map.of() : requireJsonObject(raw);
        String createdBy = optionalString(body, "createdBy");
        if (createdBy == null || createdBy.isBlank()) {
            createdBy = "coordinator";
        }
        long ttlSeconds = optionalLong(body, "ttlSeconds", NodeEnrollmentService.DEFAULT_TOKEN_TTL.toSeconds());
        JoinCode joinCode = nodeEnrollmentService.mintEnrollmentToken(createdBy, Duration.ofSeconds(ttlSeconds));
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("coordinatorAddress", joinCode.coordinatorAddress())
                .field("token", joinCode.token())
                .field("joinToken", joinCode.token())
                .field("caFingerprintSha256", joinCode.caFingerprintSha256())
                .field("clusterId", DEFAULT_CLUSTER_ID)
                .field("expiresAt", joinCode.expiresAt().toString())
                .field("expiresAtUtc", joinCode.expiresAt().toString());
        if (useNodeManagerEnrollmentFallback) {
            EnrollmentTokenResult issued = nodeManager.createEnrollmentToken(createdBy, Duration.ofSeconds(ttlSeconds));
            w.field("tokenId", issued.tokenId())
                    .field("secret", joinCode.token())
                    .field("createdBy", issued.createdBy())
                    .field("createdAtUtc", issued.createdAt().toString());
        }
        w.endObject();
        sendJson(exchange, 201, w.toString());
    }

    private void handleEnrollNode(HttpExchange exchange) throws IOException {
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String token = requireString(body, "token");
        String csrPem = requireString(body, "csrPem");
        String nodeName = requireString(body, "nodeName");
        String platform = requireString(body, "platform");
        String caFingerprint = optionalString(body, "caFingerprintSha256");
        if (caFingerprint == null || caFingerprint.isBlank()) {
            caFingerprint = clusterCa.caFingerprintSha256();
        }
        EnrollResult result = nodeEnrollmentService.enroll(token, nodeName, platform, csrPem, caFingerprint);
        nodeManager.enrollNode(result.nodeId(), nodeName, platform);
        nodeManager.rotateNodeCertificate(result.nodeId(), result.serial(), result.clientCertPem());
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("nodeId", result.nodeId())
                .field("certificatePem", result.clientCertPem())
                .field("caCertificatePem", result.caCertPem())
                .field("serial", result.serial())
                .field("expiresAtUtc", result.notAfter().toString())
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleDrainNode(HttpExchange exchange, String nodeId) throws IOException {
        String raw = readBodyUtf8(exchange);
        Map<String, Object> body = raw.isBlank() ? Map.of() : requireJsonObject(raw);
        int deadlineSeconds = optionalInt(body, "deadlineSeconds", 120);
        boolean force = optionalBoolean(body, "force", false);
        NodeView updated = nodeManager.drainNode(nodeId, deadlineSeconds, force);
        pipelineLifecycleManager.drainActivePipelinesForNode(nodeId);
        MtlsNodeControlServer mtls = this.mtlsNodeControlServer;
        if (mtls != null) {
            mtls.sendDrain(nodeId, "drain-" + UUID.randomUUID(), deadlineSeconds * 1000L, force, "admin_drain");
        }
        JsonWriter w = new JsonWriter();
        writeNodeJson(w, updated, null);
        sendJson(exchange, 202, w.toString());
    }

    private void handleResumeNode(HttpExchange exchange, String nodeId) throws IOException {
        NodeView updated = nodeManager.resumeNode(nodeId);
        JsonWriter w = new JsonWriter();
        writeNodeJson(w, updated, null);
        sendJson(exchange, 200, w.toString());
    }

    private void handleRevokeNode(HttpExchange exchange, String nodeId) throws IOException {
        NodeView updated = nodeManager.revokeNode(nodeId);
        nodeEnrollmentService.revokeNode(nodeId);
        MtlsNodeControlServer mtls = this.mtlsNodeControlServer;
        if (mtls != null) {
            mtls.revokeNodeAndBroadcast(nodeId, "admin_revoke");
        }
        JsonWriter w = new JsonWriter();
        writeNodeJson(w, updated, null);
        sendJson(exchange, 200, w.toString());
    }

    private void handleRotateNode(HttpExchange exchange, String nodeId) throws IOException {
        NodeView node = nodeManager.requireNodeView(nodeId);
        if (node.certificateRevoked()) {
            throw new IllegalStateException("Node certificate is revoked: " + nodeId);
        }
        String raw = readBodyUtf8(exchange);
        Map<String, Object> body = raw.isBlank() ? Map.of() : requireJsonObject(raw);
        String csrPem = optionalString(body, "csrPem");
        if (csrPem == null || csrPem.isBlank()) {
            KeyPair generated = ClusterCertificateAuthority.generateEcP256KeyPair();
            String spiffeUri = "spiffe://gpumesh/" + DEFAULT_CLUSTER_ID + "/node/" + nodeId;
            csrPem = ClusterCertificateAuthority.createPkcs10Csr(generated, node.nodeName(), spiffeUri);
        }

        String previousSerial = node.activeCertSerial();
        String newSerial;
        String newCertPem;
        String caCertPem;
        Instant expiresAt;
        boolean previousSerialRevoked = false;

        if (previousSerial != null && !previousSerial.isBlank()) {
            try {
                RenewResult renewed = nodeEnrollmentService.renewCertificate(nodeId, previousSerial, csrPem);
                nodeEnrollmentService.revokeCertificate(previousSerial);
                previousSerialRevoked = nodeEnrollmentService.isCertificateRevoked(previousSerial);
                newSerial = renewed.serial();
                newCertPem = renewed.clientCertPem();
                caCertPem = renewed.caCertPem();
                expiresAt = renewed.notAfter();
            } catch (EnrollmentException ex) {
                if (ex.errorCode() != NodeEnrollmentService.ErrorCode.NOT_FOUND) {
                    throw ex;
                }
                ClusterCertificateAuthority.ParsedCsr parsed = ClusterCertificateAuthority.parseAndVerifyCsr(csrPem);
                X509Certificate cert = clusterCa.signNodeCertificate(
                        parsed.publicKey(),
                        node.nodeName(),
                        DEFAULT_CLUSTER_ID,
                        nodeId);
                newSerial = ClusterCertificateAuthority.formatSerialHex(cert.getSerialNumber());
                newCertPem = ClusterCertificateAuthority.toPem(cert);
                caCertPem = clusterCa.caCertificatePem();
                expiresAt = cert.getNotAfter().toInstant();
            }
        } else {
            ClusterCertificateAuthority.ParsedCsr parsed = ClusterCertificateAuthority.parseAndVerifyCsr(csrPem);
            X509Certificate cert = clusterCa.signNodeCertificate(
                    parsed.publicKey(),
                    node.nodeName(),
                    DEFAULT_CLUSTER_ID,
                    nodeId);
            newSerial = ClusterCertificateAuthority.formatSerialHex(cert.getSerialNumber());
            newCertPem = ClusterCertificateAuthority.toPem(cert);
            caCertPem = clusterCa.caCertificatePem();
            expiresAt = cert.getNotAfter().toInstant();
        }

        nodeManager.rotateNodeCertificate(nodeId, newSerial, newCertPem);
        MtlsNodeControlServer mtls = this.mtlsNodeControlServer;
        if (mtls != null && previousSerialRevoked) {
            mtls.broadcastCurrentRevocationList();
        }
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("nodeId", nodeId)
                .field("serial", newSerial)
                .field("previousSerialRevoked", previousSerialRevoked)
                .fieldNullable("previousSerial", previousSerial)
                .field("certificatePem", newCertPem)
                .field("caCertificatePem", caCertPem)
                .field("expiresAtUtc", expiresAt.toString())
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleRecordNodeProbe(HttpExchange exchange, String nodeId) throws IOException {
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String targetNodeId = requireString(body, "targetNodeId");
        double rttMs = requireDouble(body, "rttMs");
        double bandwidthMbps = requireDouble(body, "bandwidthMbps");
        double packetLossPct = optionalDouble(body, "packetLossPct", 0.0);
        Instant measuredAtUtc = Instant.now();
        String rawMeasured = optionalString(body, "measuredAtUtc");
        if (rawMeasured != null && !rawMeasured.isBlank()) {
            try {
                measuredAtUtc = Instant.parse(rawMeasured.trim());
            } catch (DateTimeParseException ex) {
                throw new IllegalArgumentException("Invalid measuredAtUtc timestamp: " + rawMeasured);
            }
        }
        LinkProbeMetric metric = nodeManager.recordLinkProbe(new LinkProbeMetric(
                nodeId,
                targetNodeId,
                rttMs,
                bandwidthMbps,
                packetLossPct,
                measuredAtUtc));
        JsonWriter w = new JsonWriter();
        writeLinkProbeJson(w, metric);
        sendJson(exchange, 200, w.toString());
    }

    private void handleClusterLinks(HttpExchange exchange) throws IOException {
        List<LinkProbeMetric> links = nodeManager.getLinkProbes();
        JsonWriter arr = new JsonWriter();
        arr.beginArray();
        for (LinkProbeMetric metric : links) {
            writeLinkProbeJson(arr, metric);
        }
        arr.endArray();
        JsonWriter w = new JsonWriter();
        w.beginObject().fieldRaw("links", arr.toString()).endObject();
        sendJson(exchange, 200, w.toString());
    }

    private static void writeLinkProbeJson(JsonWriter w, LinkProbeMetric metric) {
        w.beginObject()
                .field("sourceNodeId", metric.sourceNodeId())
                .field("targetNodeId", metric.targetNodeId())
                .field("rttMs", metric.rttMs())
                .field("bandwidthMbps", metric.bandwidthMbps())
                .field("packetLossPct", metric.packetLossPct())
                .field("measuredAtUtc", metric.measuredAtUtc().toString())
                .endObject();
    }

    private static String serializeModelsArray(List<ModelCatalogEntry> entries) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (ModelCatalogEntry entry : entries) {
            writeModelJson(w, entry);
        }
        w.endArray();
        return w.toString();
    }

    private static void writeModelJson(JsonWriter w, ModelCatalogEntry entry) {
        w.beginObject()
                .field("modelId", entry.modelId())
                .field("modelVersion", entry.version())
                .field("version", entry.version())
                .field("architecture", entry.architecture())
                .field("numLayers", entry.totalLayers())
                .field("totalLayers", entry.totalLayers())
                .field("tiedEmbeddings", entry.tiedEmbeddings())
                .field("sizeBytes", entry.sizeBytes())
                .field("manifestSha256", entry.manifestSha256())
                .field("runtimeMode", entry.runtimeMode())
                .field("kvHeads", entry.kvHeads())
                .field("headDim", entry.headDim())
                .field("kvDtype", entry.kvDtype())
                .field("registeredAt", entry.registeredAt().toString())
                .field("registeredAtUtc", entry.registeredAt().toString())
                .endObject();
    }

    private static String serializeNodesArray(List<NodeView> nodes) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (NodeView view : nodes) {
            writeNodeJson(w, view, null);
        }
        w.endArray();
        return w.toString();
    }

    private static void writeNodeJson(JsonWriter w, NodeView view, List<NodeStateTransition> transitions) {
        w.beginObject()
                .field("nodeId", view.nodeId())
                .field("name", view.nodeName())
                .field("nodeName", view.nodeName())
                .field("platform", view.platform())
                .field("state", view.state().name())
                .field("transientState", view.transientState().name())
                .field("schedulable", view.isSchedulable())
                .field("revoked", view.certificateRevoked())
                .field("certificateRevoked", view.certificateRevoked())
                .field("quarantined", view.quarantined())
                .field("enrolledAt", view.enrolledAt().toString())
                .field("enrolledAtUtc", view.enrolledAt().toString())
                .field("stateChangedAt", view.stateChangedAt().toString())
                .field("stateChangedAtUtc", view.stateChangedAt().toString())
                .fieldNullable("lastHeartbeatAt", view.lastHeartbeat() == null ? null : view.lastHeartbeat().toString())
                .fieldNullable("lastHeartbeatUtc", view.lastHeartbeat() == null ? null : view.lastHeartbeat().toString())
                .field("lastHeartbeatSeq", view.lastHeartbeatSeq())
                .field("consecutiveGoodHeartbeats", view.consecutiveGoodHeartbeats())
                .field("drainDeadlineSeconds", view.drainDeadlineSeconds())
                .field("drainForce", view.drainForce())
                .fieldNullable("activeCertSerial", view.activeCertSerial())
                .fieldRaw("capabilities", serializeCapabilities(view.capabilities()))
                .fieldRaw("protocolVersions", serializeProtocolVersions(view.protocolVersions()))
                .fieldRaw("cachedArtifacts", serializeCachedArtifacts(view.cachedArtifacts()))
                .fieldRaw("latestResources", serializeResources(view.latestResources()))
                .fieldRaw("workers", serializeWorkerStatuses(view.workerStatuses()));
        if (transitions != null) {
            w.fieldRaw("stateTransitions", serializeStateTransitions(transitions));
        }
        w.endObject();
    }

    private static String serializeCapabilities(NodeCapabilities caps) {
        if (caps == null) {
            return "null";
        }
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .fieldNullable("os", caps.os())
                .fieldNullable("arch", caps.arch())
                .field("cpuCores", caps.cpuCores())
                .field("ramTotalBytes", caps.ramTotalBytes())
                .field("ramAvailableBytes", caps.ramAvailableBytes())
                .fieldNullable("gpuName", caps.gpuName())
                .fieldNullable("gpuVendor", caps.gpuVendor())
                .fieldNullable("computeBackend", caps.computeBackend())
                .field("vramTotalBytes", caps.vramTotalBytes())
                .field("vramAvailableBytes", caps.vramAvailableBytes())
                .field("networkBandwidthBps", caps.networkBandwidthBps())
                .field("diskCacheTotalBytes", caps.diskCacheTotalBytes())
                .field("diskCacheAvailableBytes", caps.diskCacheAvailableBytes())
                .fieldRaw("supportedDataTypes", serializeStringArray(caps.supportedDataTypes()))
                .field("maxConcurrentSessions", caps.maxConcurrentSessions())
                .endObject();
        return w.toString();
    }

    private static String serializeProtocolVersions(ProtocolVersions v) {
        if (v == null) {
            return "null";
        }
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .fieldNullable("daemonVersion", v.daemonVersion())
                .fieldNullable("engineVersion", v.engineVersion())
                .fieldNullable("llamaCppCommit", v.llamaCppCommit())
                .field("ipcVersion", v.ipcVersion())
                .field("controlVersion", v.controlVersion())
                .field("gpmsVersion", v.gpmsVersion())
                .endObject();
        return w.toString();
    }

    private static String serializeCachedArtifacts(List<CachedArtifact> artifacts) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (CachedArtifact a : artifacts) {
            JsonWriter layers = new JsonWriter();
            layers.beginArray();
            for (Integer layer : a.cachedLayers()) {
                layers.intValue(layer);
            }
            layers.endArray();
            w.beginObject()
                    .field("modelId", a.modelId())
                    .fieldNullable("modelVersion", a.modelVersion())
                    .fieldNullable("manifestSha256", a.manifestSha256())
                    .field("hasGlobalTensors", a.hasGlobalTensors())
                    .fieldRaw("cachedLayers", layers.toString())
                    .field("cacheBytesUsed", a.cacheBytesUsed())
                    .endObject();
        }
        w.endArray();
        return w.toString();
    }

    private static String serializeResources(ResourceSnapshot r) {
        if (r == null) {
            return "null";
        }
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("cpuUtilizationPct", r.cpuUtilizationPct())
                .field("ramUsedBytes", r.ramUsedBytes())
                .field("gpuUtilizationPct", r.gpuUtilizationPct())
                .field("vramUsedBytes", r.vramUsedBytes())
                .field("gpuTemperatureC", r.gpuTemperatureC())
                .field("networkTxBps", r.networkTxBps())
                .field("networkRxBps", r.networkRxBps())
                .endObject();
        return w.toString();
    }

    private static String serializeWorkerStatuses(List<WorkerStatus> statuses) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (WorkerStatus ws : statuses) {
            w.beginObject()
                    .field("workerId", ws.workerId())
                    .fieldNullable("pipelineId", ws.pipelineId())
                    .field("pipelineGenerationId", ws.pipelineGenerationId())
                    .field("activeSessions", ws.activeSessions())
                    .field("queueDepth", ws.queueDepth())
                    .field("kvUsedBytes", ws.kvUsedBytes())
                    .field("restartCount", ws.restartCount())
                    .field("quarantined", ws.quarantined())
                    .endObject();
        }
        w.endArray();
        return w.toString();
    }

    private static String serializeStateTransitions(List<NodeStateTransition> transitions) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (NodeStateTransition t : transitions) {
            w.beginObject()
                    .field("id", t.id())
                    .field("nodeId", t.nodeId())
                    .fieldNullable("fromState", t.fromState() == null ? null : t.fromState().name())
                    .field("toState", t.toState().name())
                    .fieldNullable("reason", t.reason())
                    .field("at", t.at().toString())
                    .endObject();
        }
        w.endArray();
        return w.toString();
    }

    private static String extractManifestJson(Map<String, Object> body) {
        Object rawJson = body.get("manifestJson");
        if (rawJson instanceof String str) {
            return str;
        }
        if (rawJson != null) {
            throw new IllegalArgumentException("Field 'manifestJson' must be a string");
        }
        Object manifestObj = body.get("manifest");
        if (manifestObj == null) {
            return null;
        }
        if (manifestObj instanceof String str) {
            return str;
        }
        JsonWriter w = new JsonWriter();
        writeDynamicJson(w, manifestObj);
        return w.toString();
    }

    private static void writeDynamicJson(JsonWriter w, Object value) {
        switch (value) {
            case null -> w.nullValue();
            case Map<?, ?> map -> {
                w.beginObject();
                for (Map.Entry<?, ?> entry : map.entrySet()) {
                    w.keyOnly(String.valueOf(entry.getKey()));
                    writeDynamicJsonValue(w, entry.getValue());
                }
                w.endObject();
            }
            case List<?> list -> {
                w.beginArray();
                for (Object item : list) {
                    writeDynamicJson(w, item);
                }
                w.endArray();
            }
            case String s -> w.stringValue(s);
            case Long l -> w.longValue(l);
            case Integer i -> w.intValue(i);
            case Number n -> w.doubleValue(n.doubleValue());
            case Boolean b -> w.booleanValue(b);
            default -> w.stringValue(String.valueOf(value));
        }
    }

    private static void writeDynamicJsonValue(JsonWriter w, Object value) {
        switch (value) {
            case null -> w.rawValue("null");
            case Map<?, ?> _, List<?> _ -> {
                JsonWriter nested = new JsonWriter();
                writeDynamicJson(nested, value);
                w.rawValue(nested.toString());
            }
            case String s -> w.rawString(s);
            case Long l -> w.rawValue(Long.toString(l));
            case Integer i -> w.rawValue(Integer.toString(i));
            case Number n -> w.rawValue(Double.isFinite(n.doubleValue()) ? Double.toString(n.doubleValue()) : "0.0");
            case Boolean b -> w.rawValue(Boolean.toString(b));
            default -> w.rawString(String.valueOf(value));
        }
    }

    private static String serializeSessionsArray(List<SessionSummaryView> sessions) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (SessionSummaryView view : sessions) {
            writeSessionSummaryJson(w, view);
        }
        w.endArray();
        return w.toString();
    }

    private static void writeSessionSummaryJson(JsonWriter w, SessionSummaryView view) {
        ExecutionSummary s = view.summary();
        String finishReason = s.finishReason() == FinishReason.UNSPECIFIED ? null : s.finishReason().name();
        w.beginObject()
                .field("sessionId", s.sessionId())
                .field("jobId", s.jobId())
                .field("modelId", s.modelVersionId())
                .field("status", s.status().name())
                .field("sessionState", view.sessionState().name())
                .field("promptTokens", s.promptTokens())
                .field("generatedTokens", s.generatedTokens())
                .field("prefillDurationMs", s.prefillLatencyMs())
                .field("decodeDurationMs", s.decodeLatencyMs())
                .field("tokensPerSecond", s.avgTokensPerSec())
                .field("recoveryCount", s.recoveryCount())
                .fieldNullable("finishReason", finishReason)
                .fieldNullable("errorCode", null)
                .fieldNullable("errorMessage", null)
                .field("startedAtUtc", s.startedAt().toString())
                .fieldNullable("completedAtUtc", view.terminal() ? s.completedAt().toString() : null)
                .endObject();
    }

    private static String serializeStringArray(List<String> values) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (String value : values) {
            w.stringValue(value);
        }
        w.endArray();
        return w.toString();
    }

    private static Object tryParseJson(String raw) {
        try {
            return new JsonParser(raw).parse();
        } catch (JsonParseException ex) {
            return null;
        }
    }

    private void handleTelemetryStream(HttpExchange exchange) throws IOException {
        Headers headers = exchange.getResponseHeaders();
        headers.set("Content-Type", SSE_CONTENT_TYPE);
        headers.set("Cache-Control", "no-cache");
        headers.set("Connection", "keep-alive");
        exchange.sendResponseHeaders(200, 0);

        BlockingQueue<String> queue = new LinkedBlockingQueue<>(SSE_QUEUE_CAPACITY);
        AutoCloseable sub = orchestrator.telemetryHub().subscribe((_, summary) ->
                enqueueBounded(queue, serializeClusterSummary(summary)));

        try (OutputStream out = exchange.getResponseBody()) {
            writeSseFrame(out, serializeClusterSummary(orchestrator.telemetryHub().clusterSummary()));
            while (running.get() && !Thread.currentThread().isInterrupted()) {
                String json = queue.poll(500, TimeUnit.MILLISECONDS);
                if (json == null) {
                    continue;
                }
                writeSseFrame(out, json);
            }
        } catch (IOException | InterruptedException ex) {
            if (ex instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
        } finally {
            closeQuietly(sub);
        }
    }

    private void handleSessionMessage(HttpExchange exchange, String sessionId) throws IOException {
        String idempotencyKey = exchange.getRequestHeaders().getFirst("Idempotency-Key");
        if (idempotencyKey == null || idempotencyKey.isBlank()) {
            throw new IllegalArgumentException("Idempotency-Key header is required");
        }
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String prompt = requireString(body, "prompt");
        String requestedTurnId = optionalString(body, "turnId");

        String dedupKey = sessionId + "\0" + idempotencyKey.trim();
        String existingJson = messageIdempotencyResponses.get(dedupKey);
        if (existingJson != null) {
            sendJson(exchange, 202, existingJson);
            return;
        }

        String turnId = (requestedTurnId != null && !requestedTurnId.isBlank())
                ? requestedTurnId
                : "turn-" + UUID.randomUUID();

        V2SessionRecord v2Session = v2Sessions.get(sessionId);
        if (v2Session == null) {
            if (isTrackedByTokenCommitManager(sessionId)) {
                SessionSnapshot snap = tokenCommitManager.snapshot(sessionId);
                if (snap.currentTurnId() != null && !snap.turnFinished()) {
                    throw new IllegalStateException("Session already has an active turn: " + snap.currentTurnId());
                }
            }
            ensureTokenCommitSession(sessionId);
            long nextTokenIndex = tokenCommitManager.startTurn(sessionId, turnId);

            JsonWriter w = new JsonWriter();
            w.beginObject()
                    .field("sessionId", sessionId)
                    .field("turnId", turnId)
                    .field("status", "ACCEPTED")
                    .field("nextTokenIndex", nextTokenIndex)
                    .field("promptLength", prompt.length())
                    .endObject();
            String responseJson = w.toString();
            String raced = messageIdempotencyResponses.putIfAbsent(dedupKey, responseJson);
            sendJson(exchange, 202, raced != null ? raced : responseJson);
            return;
        }

        SamplingConfig effectiveSampling = (body.containsKey("samplingConfig") || body.containsKey("sampling"))
                ? parseSamplingConfig(body)
                : v2Session.samplingConfig;
        StopConfig effectiveStop = (body.containsKey("stopConfig") || body.containsKey("stop"))
                ? parseStopConfig(body)
                : v2Session.stopConfig;
        boolean dispatchRequested = optionalBoolean(body, "dispatch", false);

        long nextTokenIndex;
        long generation;
        String previousState;
        synchronized (v2Session.streamLock) {
            String rechecked = messageIdempotencyResponses.get(dedupKey);
            if (rechecked != null) {
                sendJson(exchange, 202, rechecked);
                return;
            }
            if (v2Session.turnLive) {
                throw new IllegalStateException("Session already has an active turn: " + v2Session.activeTurnId);
            }
            previousState = v2Session.state;
            ensureTokenCommitSession(sessionId);
            nextTokenIndex = tokenCommitManager.startTurn(sessionId, turnId);
            generation = tokenCommitManager.snapshot(sessionId).pipelineGeneration();
            if (v2Session.kvNodeId != null) {
                kvAdmissionController.markActive(sessionId, System.currentTimeMillis());
            }
            v2Session.activeTurnId = turnId;
            v2Session.turnLive = true;
            v2Session.state = "GENERATING";
            v2Session.activeOrchestratorSessionId = null;
        }

        boolean hasAvailableWorker = orchestrator.listWorkerViews().stream()
                .anyMatch(v -> v.snapshot().state() == WorkerState.AVAILABLE);
        String orchSessionId = null;
        if (hasAvailableWorker || dispatchRequested) {
            JobSubmissionResult sub;
            try {
                sub = orchestrator.submitJob(
                        v2Session.modelId,
                        prompt,
                        v2Session.totalLayers,
                        v2Session.weightsBytes,
                        v2Session.globalsBytes,
                        v2Session.kvBytes,
                        effectiveSampling,
                        effectiveStop);
            } catch (RuntimeException ex) {
                synchronized (v2Session.streamLock) {
                    if (turnId.equals(v2Session.activeTurnId)) {
                        v2Session.turnLive = false;
                        v2Session.state = previousState;
                        if (isTrackedByTokenCommitManager(sessionId)) {
                            tokenCommitManager.completeTurn(sessionId, FinishReason.ERROR);
                        }
                    }
                }
                throw ex;
            }

            orchSessionId = sub.sessionId();
            orchestratorToV2SessionId.put(orchSessionId, sessionId);
            synchronized (v2Session.streamLock) {
                if (turnId.equals(v2Session.activeTurnId)) {
                    v2Session.activeOrchestratorSessionId = orchSessionId;
                }
            }

            final String boundOrchId = orchSessionId;
            final AtomicLong tokenCounter = new AtomicLong(nextTokenIndex);
            final AtomicBoolean turnClosed = new AtomicBoolean(false);
            orchestrator.subscribeTokens(
                    boundOrchId,
                    chunk -> {
                        synchronized (v2Session.streamLock) {
                            if (turnClosed.get() || !v2Session.turnLive || !turnId.equals(v2Session.activeTurnId)) {
                                return;
                            }
                            long idx = tokenCounter.getAndIncrement();
                            FinishReason fr = chunk.isFinal()
                                    ? (chunk.finishReason() == FinishReason.UNSPECIFIED
                                            ? FinishReason.EOS_TOKEN
                                            : chunk.finishReason())
                                    : FinishReason.UNSPECIFIED;
                            int tokenId = Math.max(0, chunk.sequencePos());
                            tokenCommitManager.onTokenEvent(sessionId, turnId, generation, idx, tokenId, fr);
                            PublishedTokenEvent ev = tokenCommitManager.releaseToken(sessionId, idx, chunk.textChunk());
                            v2Session.lastTokenIndex = idx;
                            for (V2StreamSubscriber subListener : v2Session.streamSubscribers) {
                                subListener.offerToken(ev);
                            }
                            if (chunk.isFinal()) {
                                finishTurnLocked(v2Session, turnId, fr, boundOrchId, turnClosed);
                            }
                        }
                    },
                    () -> {
                        synchronized (v2Session.streamLock) {
                            if (!turnClosed.get() && v2Session.turnLive && turnId.equals(v2Session.activeTurnId)) {
                                FinishReason fr = orchestrator.getSessionSummaryView(boundOrchId)
                                        .map(v -> v.summary().finishReason())
                                        .filter(r -> r != FinishReason.UNSPECIFIED)
                                        .orElse(FinishReason.CANCELLED);
                                finishTurnLocked(v2Session, turnId, fr, boundOrchId, turnClosed);
                            }
                        }
                    });
        }

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("sessionId", sessionId)
                .field("turnId", turnId)
                .field("status", "ACCEPTED")
                .field("nextTokenIndex", nextTokenIndex)
                .field("promptLength", prompt.length());
        if (orchSessionId != null) {
            w.field("orchestratorSessionId", orchSessionId);
        }
        w.endObject();
        String responseJson = w.toString();
        String raced = messageIdempotencyResponses.putIfAbsent(dedupKey, responseJson);
        sendJson(exchange, 202, raced != null ? raced : responseJson);
    }

    private void finishTurnLocked(
            V2SessionRecord v2,
            String turnId,
            FinishReason finishReason,
            String orchSessionId,
            AtomicBoolean turnClosed
    ) {
        if (turnClosed != null && !turnClosed.compareAndSet(false, true)) {
            return;
        }
        if (orchSessionId != null && !v2.rolledUpOrchestratorSessions.contains(orchSessionId)) {
            orchestrator.getSessionSummaryView(orchSessionId).ifPresent(view -> {
                ExecutionSummary s = view.summary();
                v2.cumulativePromptTokens += s.promptTokens();
                v2.cumulativeGeneratedTokens += s.generatedTokens();
                v2.cumulativeRecoveryCount += s.recoveryCount();
                v2.rolledUpOrchestratorSessions.add(orchSessionId);
            });
        }
        FinishReason effectiveFinish = finishReason == null || finishReason == FinishReason.UNSPECIFIED
                ? FinishReason.EOS_TOKEN
                : finishReason;
        if (isTrackedByTokenCommitManager(v2.sessionId)) {
            tokenCommitManager.completeTurn(v2.sessionId, effectiveFinish);
        }
        v2.turnLive = false;
        v2.lastFinishReason = effectiveFinish;
        v2.lastCompletedAtUtc = Instant.now();
        v2.state = switch (effectiveFinish) {
            case CANCELLED -> "CANCELLED";
            case ERROR, WORKER_LOST -> "FAILED";
            default -> "COMPLETED";
        };
        if (v2.kvNodeId != null) {
            if (effectiveFinish == FinishReason.CANCELLED
                    || effectiveFinish == FinishReason.ERROR
                    || effectiveFinish == FinishReason.WORKER_LOST) {
                kvAdmissionController.releaseSession(v2.sessionId);
            } else {
                kvAdmissionController.markIdle(v2.sessionId, System.currentTimeMillis());
            }
        }
        for (V2StreamSubscriber sub : v2.streamSubscribers) {
            sub.offerComplete(turnId, effectiveFinish, v2.lastTokenIndex);
        }
    }

    private boolean isTrackedByTokenCommitManager(String sessionId) {
        try {
            tokenCommitManager.snapshot(sessionId);
            return true;
        } catch (IllegalArgumentException ex) {
            return false;
        }
    }

    private void ensureTokenCommitSession(String sessionId) {
        if (!isTrackedByTokenCommitManager(sessionId)) {
            try {
                tokenCommitManager.createSession(sessionId, 1L);
            } catch (IllegalStateException ignored) {
                // Created concurrently.
            }
        }
    }

    private void handleSessionStream(HttpExchange exchange, String sessionId) throws IOException {
        V2SessionRecord v2Session = v2Sessions.get(sessionId);
        boolean trackedByOrchestrator = orchestrator.getSessionState(sessionId).isPresent();
        boolean trackedByTokenCommit = isTrackedByTokenCommitManager(sessionId);
        if (v2Session == null && !trackedByOrchestrator && !trackedByTokenCommit) {
            sendError(exchange, 404, "NOT_FOUND", "Unknown session: " + sessionId);
            return;
        }

        String lastEventId = exchange.getRequestHeaders().getFirst("Last-Event-ID");
        if (v2Session != null) {
            String effectiveLastEventId = (lastEventId != null && !lastEventId.isBlank())
                    ? lastEventId
                    : (sessionId + ":0");
            ReconnectPlan plan;
            V2StreamSubscriber subscriber = null;
            long lastTokenIndex;
            synchronized (v2Session.streamLock) {
                plan = tokenCommitManager.resolveReconnect(sessionId, effectiveLastEventId);
                lastTokenIndex = v2Session.lastTokenIndex;
                if (plan.outcome() != ReconnectOutcome.RESUME_GAP && v2Session.turnLive) {
                    long minSkipIndex = parseLastEventIndex(effectiveLastEventId);
                    for (PublishedTokenEvent ev : plan.replayEvents()) {
                        minSkipIndex = Math.max(minSkipIndex, ev.tokenIndex());
                    }
                    subscriber = new V2StreamSubscriber(minSkipIndex);
                    v2Session.streamSubscribers.add(subscriber);
                }
            }

            Headers headers = exchange.getResponseHeaders();
            headers.set("Content-Type", SSE_CONTENT_TYPE);
            headers.set("Cache-Control", "no-cache");
            headers.set("Connection", "keep-alive");
            exchange.sendResponseHeaders(200, 0);

            try (OutputStream out = exchange.getResponseBody()) {
                if (plan.outcome() == ReconnectOutcome.RESUME_GAP) {
                    JsonWriter resetJson = new JsonWriter();
                    resetJson.beginObject()
                            .field("turnId", plan.currentTurnId() == null ? "" : plan.currentTurnId())
                            .field("reason", "RESUME_GAP")
                            .endObject();
                    writeSseEvent(out, "reset", null, resetJson.toString());
                    return;
                }
                for (PublishedTokenEvent ev : plan.replayEvents()) {
                    writePublishedTokenSse(out, ev);
                    lastTokenIndex = Math.max(lastTokenIndex, ev.tokenIndex());
                }
                if (subscriber == null) {
                    if (plan.turnFinished()) {
                        writeCompleteSse(out, plan.currentTurnId(), plan.finishReason(), lastTokenIndex);
                    }
                    return;
                }
                while (running.get() && !Thread.currentThread().isInterrupted()) {
                    V2StreamFrame frame = subscriber.queue.poll(500, TimeUnit.MILLISECONDS);
                    if (frame == null) {
                        continue;
                    }
                    if ("close".equals(frame.eventName)) {
                        break;
                    }
                    writeSseEvent(out, frame.eventName, frame.id, frame.json);
                    if ("complete".equals(frame.eventName)) {
                        break;
                    }
                }
            } catch (IOException | InterruptedException ex) {
                if (ex instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
            } finally {
                if (subscriber != null) {
                    v2Session.streamSubscribers.remove(subscriber);
                }
            }
            return;
        }

        if (trackedByTokenCommit && lastEventId != null && !lastEventId.isBlank()) {
            ReconnectPlan plan = tokenCommitManager.resolveReconnect(sessionId, lastEventId);
            Headers headers = exchange.getResponseHeaders();
            headers.set("Content-Type", SSE_CONTENT_TYPE);
            headers.set("Cache-Control", "no-cache");
            headers.set("Connection", "keep-alive");
            exchange.sendResponseHeaders(200, 0);

            try (OutputStream out = exchange.getResponseBody()) {
                if (plan.outcome() == ReconnectOutcome.RESUME_GAP) {
                    JsonWriter resetJson = new JsonWriter();
                    resetJson.beginObject()
                            .field("turnId", plan.currentTurnId() == null ? "" : plan.currentTurnId())
                            .field("reason", "RESUME_GAP")
                            .endObject();
                    writeSseEvent(out, "reset", null, resetJson.toString());
                    return;
                }
                long lastTokenIndex = 0L;
                for (PublishedTokenEvent ev : plan.replayEvents()) {
                    writePublishedTokenSse(out, ev);
                    lastTokenIndex = Math.max(lastTokenIndex, ev.tokenIndex());
                }
                if (trackedByOrchestrator && !plan.turnFinished()) {
                    streamLiveOrchestratorTokens(out, sessionId);
                } else if (plan.turnFinished()) {
                    writeCompleteSse(out, plan.currentTurnId(), plan.finishReason(), lastTokenIndex);
                }
            } catch (IOException | InterruptedException ex) {
                if (ex instanceof InterruptedException) {
                    Thread.currentThread().interrupt();
                }
            }
            return;
        }

        if (!trackedByOrchestrator) {
            ReconnectPlan plan = tokenCommitManager.resolveReconnect(sessionId, sessionId + ":0");
            Headers headers = exchange.getResponseHeaders();
            headers.set("Content-Type", SSE_CONTENT_TYPE);
            headers.set("Cache-Control", "no-cache");
            headers.set("Connection", "keep-alive");
            exchange.sendResponseHeaders(200, 0);
            try (OutputStream out = exchange.getResponseBody()) {
                long lastTokenIndex = 0L;
                for (PublishedTokenEvent ev : plan.replayEvents()) {
                    writePublishedTokenSse(out, ev);
                    lastTokenIndex = Math.max(lastTokenIndex, ev.tokenIndex());
                }
                if (plan.turnFinished()) {
                    writeCompleteSse(out, plan.currentTurnId(), plan.finishReason(), lastTokenIndex);
                }
            }
            return;
        }

        Headers headers = exchange.getResponseHeaders();
        headers.set("Content-Type", SSE_CONTENT_TYPE);
        headers.set("Cache-Control", "no-cache");
        headers.set("Connection", "keep-alive");
        exchange.sendResponseHeaders(200, 0);

        try (OutputStream out = exchange.getResponseBody()) {
            streamLiveOrchestratorTokens(out, sessionId);
        } catch (IOException | InterruptedException ex) {
            if (ex instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
        }
    }

    private static void writePublishedTokenSse(OutputStream out, PublishedTokenEvent ev) throws IOException {
        JsonWriter evJson = new JsonWriter();
        evJson.beginObject()
                .field("sessionId", ev.sessionId())
                .field("turnId", ev.turnId())
                .field("tokenIndex", ev.tokenIndex())
                .field("text", ev.text())
                .field("token", ev.text())
                .endObject();
        writeSseEvent(out, "token", ev.sessionId() + ":" + ev.tokenIndex(), evJson.toString());
    }

    private static void writeCompleteSse(
            OutputStream out,
            String turnId,
            FinishReason finishReason,
            long lastTokenIndex
    ) throws IOException {
        String reasonName = finishReason == null || finishReason == FinishReason.UNSPECIFIED
                ? FinishReason.EOS_TOKEN.name()
                : finishReason.name();
        JsonWriter completeJson = new JsonWriter();
        completeJson.beginObject()
                .field("turnId", turnId == null ? "" : turnId)
                .field("finishReason", reasonName)
                .field("lastTokenIndex", lastTokenIndex)
                .endObject();
        writeSseEvent(out, "complete", null, completeJson.toString());
    }

    private static long parseLastEventIndex(String lastEventId) {
        int colonIdx = lastEventId.lastIndexOf(':');
        if (colonIdx < 0 || colonIdx >= lastEventId.length() - 1) {
            return 0L;
        }
        return Long.parseLong(lastEventId.substring(colonIdx + 1).trim());
    }

    private void streamLiveOrchestratorTokens(OutputStream out, String sessionId)
            throws IOException, InterruptedException {
        BlockingQueue<String> queue = new LinkedBlockingQueue<>(SSE_QUEUE_CAPACITY);
        AutoCloseable sub = orchestrator.subscribeTokens(
                sessionId,
                chunk -> enqueueBounded(queue, serializeTokenChunk(chunk)),
                () -> enqueueBounded(queue, SSE_CLOSE_SENTINEL));

        try {
            while (running.get() && !Thread.currentThread().isInterrupted()) {
                String item = queue.poll(500, TimeUnit.MILLISECONDS);
                if (item == null) {
                    continue;
                }
                if (SSE_CLOSE_SENTINEL.equals(item)) {
                    break;
                }
                writeSseFrame(out, item);
            }
        } finally {
            closeQuietly(sub);
        }
    }

    private void handleClusterStatus(HttpExchange exchange) throws IOException {
        List<NodeView> nodes = nodeManager.listNodes();
        int ready = 0;
        int unhealthy = 0;
        int offline = 0;
        int draining = 0;
        int schedulable = 0;
        for (NodeView node : nodes) {
            switch (node.state()) {
                case READY -> ready++;
                case UNHEALTHY -> unhealthy++;
                case OFFLINE -> offline++;
                case DRAINING -> draining++;
            }
            if (node.isSchedulable()) {
                schedulable++;
            }
        }

        List<WorkerView> workers = orchestrator.listWorkerViews();
        int totalWorkers = workers.size();
        int availableWorkers = 0;
        int busyWorkers = 0;
        for (WorkerView view : workers) {
            WorkerState ws = view.snapshot().state();
            if (ws == WorkerState.AVAILABLE) {
                availableWorkers++;
            } else if (ws == WorkerState.BUSY) {
                busyWorkers++;
            }
        }

        int activeSessions = countActiveSessions();
        int registeredModels = modelCatalog.size();
        String health = unhealthy > 0
                ? "DEGRADED"
                : ((schedulable > 0 || availableWorkers > 0 || busyWorkers > 0) ? "HEALTHY" : "IDLE");

        JsonWriter counts = new JsonWriter();
        counts.beginObject()
                .field("READY", ready)
                .field("UNHEALTHY", unhealthy)
                .field("OFFLINE", offline)
                .field("DRAINING", draining)
                .endObject();

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("status", "ok")
                .field("health", health)
                .field("specVersion", SPEC_VERSION)
                .field("totalNodes", nodes.size())
                .field("schedulableNodes", schedulable)
                .fieldRaw("nodeCountsByState", counts.toString())
                .field("totalWorkers", totalWorkers)
                .field("availableWorkers", availableWorkers)
                .field("busyWorkers", busyWorkers)
                .field("activeSessions", activeSessions)
                .field("registeredModels", registeredModels)
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleClusterTopology(HttpExchange exchange) throws IOException {
        List<NodeView> nodes = nodeManager.listNodes();
        JsonWriter nodesArray = new JsonWriter();
        nodesArray.beginArray();
        for (NodeView node : nodes) {
            nodesArray.beginObject()
                    .field("nodeId", node.nodeId())
                    .field("name", node.nodeName())
                    .field("platform", node.platform())
                    .field("state", node.state().name())
                    .field("schedulable", node.isSchedulable())
                    .fieldRaw("workers", serializeWorkerStatuses(node.workerStatuses()))
                    .endObject();
        }
        nodesArray.endArray();

        List<WorkerView> workers = orchestrator.listWorkerViews();

        JsonWriter pipelinesArray = new JsonWriter();
        pipelinesArray.beginArray();
        JsonWriter activeSessionsArray = new JsonWriter();
        activeSessionsArray.beginArray();

        for (SessionSummaryView sView : orchestrator.listSessions()) {
            String orchSessionId = sView.summary().sessionId();
            String displaySessionId = orchestratorToV2SessionId.getOrDefault(orchSessionId, orchSessionId);
            if (!sView.terminal()) {
                activeSessionsArray.beginObject()
                        .field("sessionId", displaySessionId)
                        .field("modelId", sView.summary().modelVersionId())
                        .field("sessionState", sView.sessionState().name())
                        .endObject();
            }
            Optional<PipelineAssignment> pipeOpt = orchestrator.getSessionPipeline(orchSessionId);
            if (pipeOpt.isPresent() && !sView.terminal()) {
                PipelineAssignment pipe = pipeOpt.get();
                JsonWriter stagesArr = new JsonWriter();
                stagesArr.beginArray();
                for (ShardAssignment stage : pipe.stages()) {
                    stagesArr.beginObject()
                            .field("stageId", stage.stageId())
                            .field("workerId", stage.workerId())
                            .field("role", stage.role().name())
                            .field("startLayer", stage.startLayer())
                            .field("endLayer", stage.endLayer())
                            .field("estimatedVramBytes", stage.estimatedVramBytes())
                            .field("estimatedKvBytes", stage.estimatedKvBytes())
                            .endObject();
                }
                stagesArr.endArray();

                pipelinesArray.beginObject()
                        .field("sessionId", displaySessionId)
                        .field("sessionState", sView.sessionState().name())
                        .field("pipelineEpoch", pipe.pipelineEpoch())
                        .field("modelId", pipe.modelId())
                        .field("totalLayers", pipe.totalLayers())
                        .field("estimatedTotalVramBytes", pipe.estimatedTotalVramBytes())
                        .fieldRaw("stages", stagesArr.toString())
                        .endObject();
            }
        }
        for (V2SessionRecord v2 : v2Sessions.values()) {
            String orchId;
            String state;
            synchronized (v2.streamLock) {
                orchId = v2.activeOrchestratorSessionId;
                state = v2.state;
            }
            if (orchId == null && !"COMPLETED".equals(state) && !"CANCELLED".equals(state)
                    && !"FAILED".equals(state) && !"EVICTED".equals(state)) {
                activeSessionsArray.beginObject()
                        .field("sessionId", v2.sessionId)
                        .field("modelId", v2.modelId)
                        .field("sessionState", state)
                        .endObject();
            }
        }
        pipelinesArray.endArray();
        activeSessionsArray.endArray();

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .fieldRaw("nodes", nodesArray.toString())
                .fieldRaw("workers", serializeWorkersArray(workers))
                .fieldRaw("pipelines", pipelinesArray.toString())
                .fieldRaw("activeSessions", activeSessionsArray.toString())
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleClusterMetrics(HttpExchange exchange) throws IOException {
        ClusterSummary summary = orchestrator.telemetryHub().clusterSummary();
        sendJson(exchange, 200, serializeClusterSummary(summary));
    }

    private void handleClusterCapabilities(HttpExchange exchange) throws IOException {
        List<NodeView> nodes = nodeManager.listNodes();
        List<WorkerView> workers = orchestrator.listWorkerViews();

        long totalVram = 0L;
        long availableVram = 0L;
        int kvTrackedNodes = 0;
        long totalKvReservedBytes = 0L;
        JsonWriter nodesArr = new JsonWriter();
        nodesArr.beginArray();
        for (NodeView node : nodes) {
            NodeCapabilities caps = node.capabilities();
            if (caps != null) {
                totalVram += caps.vramTotalBytes();
                availableVram += caps.vramAvailableBytes();
            }
            long nodeKvReserved = kvAdmissionController.reservedBytes(node.nodeId());
            if (nodeKvReserved > 0L) {
                kvTrackedNodes++;
                totalKvReservedBytes += nodeKvReserved;
            }
            nodesArr.beginObject()
                    .field("nodeId", node.nodeId())
                    .field("name", node.nodeName())
                    .field("platform", node.platform())
                    .field("state", node.state().name())
                    .field("schedulable", node.isSchedulable())
                    .fieldRaw("capabilities", serializeCapabilities(caps))
                    .fieldRaw("protocolVersions", serializeProtocolVersions(node.protocolVersions()))
                    .fieldRaw("cachedArtifacts", serializeCachedArtifacts(node.cachedArtifacts()))
                    .endObject();
        }
        nodesArr.endArray();

        if (totalVram == 0L) {
            for (WorkerView view : workers) {
                totalVram += view.snapshot().vramTotalBytes();
                availableVram += view.snapshot().vramAvailableBytes();
            }
        }

        JsonWriter kvSummary = new JsonWriter();
        kvSummary.beginObject()
                .field("trackedNodes", kvTrackedNodes)
                .field("totalReservedBytes", totalKvReservedBytes)
                .field("totalEvictions", totalKvEvictions.get())
                .endObject();

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("totalNodeCount", nodes.size())
                .field("totalWorkerCount", workers.size())
                .field("totalVramBytes", totalVram)
                .field("availableVramBytes", availableVram)
                .fieldRaw("supportedArchitectures", serializeStringArray(ModelCatalogRegistry.SUPPORTED_ARCHITECTURES))
                .fieldRaw("kvAdmission", kvSummary.toString())
                .fieldRaw("nodes", nodesArr.toString())
                .fieldRaw("workers", serializeWorkersArray(workers))
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private void handleClusterPlacementPlan(HttpExchange exchange) throws IOException {
        Map<String, Object> body = requireJsonObject(readBodyUtf8(exchange));
        String modelId = optionalString(body, "modelId");
        ModelCatalogEntry modelEntry = null;
        if (modelId != null && !modelId.isBlank()) {
            modelEntry = modelCatalog.get(modelId)
                    .orElseThrow(() -> new NoSuchElementException("Unknown model: " + modelId));
        }

        String rawArch = optionalString(body, "architecture");
        if (rawArch == null || rawArch.isBlank()) {
            if (modelEntry == null) {
                throw new IllegalArgumentException("Field 'architecture' or registered 'modelId' is required");
            }
            rawArch = modelEntry.architecture();
        }
        ModelArchitecture architecture = ModelArchitecture.fromString(rawArch);

        int totalLayers;
        if (body.containsKey("totalLayers")) {
            totalLayers = requireInt(body, "totalLayers");
        } else if (body.containsKey("numLayers")) {
            totalLayers = requireInt(body, "numLayers");
        } else if (modelEntry != null) {
            totalLayers = modelEntry.totalLayers();
        } else {
            throw new IllegalArgumentException("Field 'totalLayers' or registered 'modelId' is required");
        }
        if (totalLayers <= 0) {
            throw new IllegalArgumentException("totalLayers must be > 0");
        }

        long bytesPerLayer;
        if (body.containsKey("bytesPerLayer")) {
            bytesPerLayer = requireLong(body, "bytesPerLayer");
        } else if (modelEntry != null && modelEntry.sizeBytes() > 0L) {
            bytesPerLayer = Math.max(1L, (modelEntry.sizeBytes() + totalLayers - 1L) / totalLayers);
        } else {
            throw new IllegalArgumentException("Field 'bytesPerLayer' must be > 0");
        }
        if (bytesPerLayer <= 0L) {
            throw new IllegalArgumentException("bytesPerLayer must be > 0");
        }

        int contextLength = optionalInt(body, "contextLength", 4096);
        int kvHeads = body.containsKey("kvHeads")
                ? requireInt(body, "kvHeads")
                : (modelEntry != null ? modelEntry.kvHeads() : ModelCatalogRegistry.DEFAULT_KV_HEADS);
        int headDim = body.containsKey("headDim")
                ? requireInt(body, "headDim")
                : (modelEntry != null ? modelEntry.headDim() : ModelCatalogRegistry.DEFAULT_HEAD_DIM);
        String rawKvDtype = optionalString(body, "kvDtype");
        if (rawKvDtype == null || rawKvDtype.isBlank()) {
            rawKvDtype = modelEntry != null ? modelEntry.kvDtype() : ModelCatalogRegistry.DEFAULT_KV_DTYPE;
        }
        KvDtype kvDtype;
        try {
            kvDtype = KvDtype.valueOf(rawKvDtype.trim().toUpperCase(Locale.ROOT));
        } catch (IllegalArgumentException ex) {
            throw new IllegalArgumentException("Unsupported kvDtype: " + rawKvDtype);
        }
        int safetyMarginPct = optionalInt(body, "safetyMarginPct", 10);
        if (safetyMarginPct < 0 || safetyMarginPct > 100) {
            throw new IllegalArgumentException("safetyMarginPct must be in [0, 100]");
        }

        ModelKvShape kvShape = new ModelKvShape(totalLayers, kvHeads, headDim, kvDtype);
        List<NodeView> readyNodes = nodeManager.listNodes().stream()
                .filter(NodeView::isSchedulable)
                .toList();

        int nodeCount = readyNodes.size();
        int totalGpuOffloadLayers = 0;
        int totalCpuFallbackLayers = 0;
        long kvReservePerNodeBytes = 0L;

        JsonWriter plansArr = new JsonWriter();
        plansArr.beginArray();
        if (nodeCount > 0) {
            int baseLayers = totalLayers / nodeCount;
            int remainder = totalLayers % nodeCount;
            int maxLayersPerNode = Math.max(1, baseLayers + (remainder > 0 ? 1 : 0));
            kvReservePerNodeBytes = kvShape.bytesForFullContext(maxLayersPerNode, contextLength);

            for (int i = 0; i < nodeCount; i++) {
                NodeView node = readyNodes.get(i);
                int assignedLayers = baseLayers + (i < remainder ? 1 : 0);
                long nodeKvReserve = assignedLayers > 0
                        ? kvShape.bytesForFullContext(assignedLayers, contextLength)
                        : 0L;

                NodeCapabilities caps = node.capabilities();
                GpuBackendType backend = resolveGpuBackend(caps == null ? null : caps.computeBackend());
                long vramTotal = caps != null ? caps.vramTotalBytes() : 0L;
                long vramFree = caps != null ? caps.vramAvailableBytes() : 0L;

                NodeGpuCapacity capacity = new NodeGpuCapacity(
                        node.nodeId(),
                        backend,
                        vramTotal,
                        vramFree,
                        safetyMarginPct);
                OffloadPlan plan = GpuPlacementPlanner.planPartialOffload(
                        architecture,
                        capacity,
                        assignedLayers,
                        bytesPerLayer,
                        nodeKvReserve);

                totalGpuOffloadLayers += plan.gpuOffloadLayers();
                totalCpuFallbackLayers += plan.cpuFallbackLayers();

                plansArr.beginObject()
                        .field("nodeId", plan.nodeId())
                        .field("architecture", plan.architecture().name())
                        .field("backend", plan.backend().name())
                        .field("assignedLayers", plan.assignedLayers())
                        .field("gpuOffloadLayers", plan.gpuOffloadLayers())
                        .field("cpuFallbackLayers", plan.cpuFallbackLayers())
                        .field("kvReserveBytes", nodeKvReserve)
                        .field("estimatedVramUsedBytes", plan.estimatedVramUsedBytes())
                        .endObject();
            }
        }
        plansArr.endArray();

        boolean feasible = nodeCount > 0 && (totalGpuOffloadLayers + totalCpuFallbackLayers == totalLayers);

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .fieldNullable("modelId", (modelId == null || modelId.isBlank()) ? null : modelId)
                .field("architecture", architecture.name().toLowerCase(Locale.ROOT))
                .field("totalLayers", totalLayers)
                .field("bytesPerLayer", bytesPerLayer)
                .field("contextLength", contextLength)
                .field("kvHeads", kvHeads)
                .field("headDim", headDim)
                .field("kvDtype", kvDtype.name())
                .field("safetyMarginPct", safetyMarginPct)
                .field("kvReservePerNodeBytes", kvReservePerNodeBytes)
                .field("totalGpuOffloadLayers", totalGpuOffloadLayers)
                .field("totalCpuFallbackLayers", totalCpuFallbackLayers)
                .field("feasible", feasible)
                .fieldRaw("plans", plansArr.toString())
                .endObject();
        sendJson(exchange, 200, w.toString());
    }

    private static GpuBackendType resolveGpuBackend(String computeBackend) {
        if (computeBackend == null || computeBackend.isBlank()) {
            return GpuBackendType.CPU;
        }
        return switch (computeBackend.trim().toUpperCase(Locale.ROOT)) {
            case "CUDA" -> GpuBackendType.CUDA;
            case "VULKAN" -> GpuBackendType.VULKAN;
            default -> GpuBackendType.CPU;
        };
    }

    private int countActiveSessions() {
        int active = orchestrator.activeSessionCount();
        for (V2SessionRecord v2 : v2Sessions.values()) {
            String orchId;
            String state;
            boolean live;
            synchronized (v2.streamLock) {
                orchId = v2.activeOrchestratorSessionId;
                state = v2.state;
                live = v2.turnLive;
            }
            if (orchId == null && (live || "CREATED".equals(state))) {
                active++;
            }
        }
        return active;
    }

    private String serializeClusterSummary(ClusterSummary summary) {
        List<WorkerView> views = orchestrator.listWorkerViews();
        int totalWorkers = views.size();
        int availableWorkers = 0;
        int busyWorkers = 0;
        double sumGpu = 0.0;
        double sumCpu = 0.0;
        int metricsCount = 0;
        long aggTx = 0L;
        long aggRx = 0L;
        long totalVram = 0L;
        long usedVram = 0L;

        for (WorkerView view : views) {
            WorkerSnapshot snap = view.snapshot();
            totalVram += snap.vramTotalBytes();
            usedVram += snap.vramUsedBytes();
            if (snap.state() == WorkerState.AVAILABLE) {
                availableWorkers++;
            } else if (snap.state() == WorkerState.BUSY) {
                busyWorkers++;
            }
            WorkerMetrics m = view.latestMetrics();
            if (m != null) {
                sumGpu += m.gpuUtilizationPct();
                sumCpu += m.cpuUtilizationPct();
                aggTx += m.networkTxBps();
                aggRx += m.networkRxBps();
                metricsCount++;
            }
        }
        if (totalVram == 0L && summary.totalVramBytes() > 0L) {
            totalVram = summary.totalVramBytes();
            usedVram = summary.usedVramBytes();
        }

        double avgGpu = metricsCount > 0 ? sumGpu / metricsCount : 0.0;
        double avgCpu = metricsCount > 0 ? sumCpu / metricsCount : 0.0;
        int activeSessions = countActiveSessions();

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("capturedAtUtc", summary.generatedAt().toString())
                .field("generatedAtUtc", summary.generatedAt().toString())
                .field("totalWorkers", totalWorkers)
                .field("availableWorkers", availableWorkers)
                .field("busyWorkers", busyWorkers)
                .field("activeSessions", activeSessions)
                .field("totalActiveSessions", summary.totalActiveSessions())
                .field("totalVramBytes", totalVram)
                .field("usedVramBytes", usedVram)
                .field("averageGpuUtilizationPct", avgGpu)
                .field("averageCpuUtilizationPct", avgCpu)
                .field("aggregateNetworkTxBps", aggTx)
                .field("aggregateNetworkRxBps", aggRx)
                .field("activeWorkers", summary.activeWorkers())
                .field("totalThroughputTokensPerSec", summary.totalThroughputTokensPerSec())
                .fieldRaw("workers", serializeWorkersArray(views))
                .endObject();
        return w.toString();
    }

    private static final class V2StreamFrame {
        final String eventName;
        final String id;
        final String json;

        V2StreamFrame(String eventName, String id, String json) {
            this.eventName = eventName;
            this.id = id;
            this.json = json;
        }
    }

    private static final class V2StreamSubscriber {
        final long minSkipIndex;
        final BlockingQueue<V2StreamFrame> queue = new LinkedBlockingQueue<>(SSE_QUEUE_CAPACITY);

        V2StreamSubscriber(long minSkipIndex) {
            this.minSkipIndex = minSkipIndex;
        }

        void offerToken(PublishedTokenEvent ev) {
            if (ev.tokenIndex() <= minSkipIndex) {
                return;
            }
            JsonWriter w = new JsonWriter();
            w.beginObject()
                    .field("sessionId", ev.sessionId())
                    .field("turnId", ev.turnId())
                    .field("tokenIndex", ev.tokenIndex())
                    .field("text", ev.text())
                    .field("token", ev.text())
                    .endObject();
            enqueueFrame(new V2StreamFrame("token", ev.sessionId() + ":" + ev.tokenIndex(), w.toString()));
        }

        void offerComplete(String turnId, FinishReason finishReason, long lastTokenIndex) {
            String reasonName = finishReason == null || finishReason == FinishReason.UNSPECIFIED
                    ? FinishReason.EOS_TOKEN.name()
                    : finishReason.name();
            JsonWriter w = new JsonWriter();
            w.beginObject()
                    .field("turnId", turnId == null ? "" : turnId)
                    .field("finishReason", reasonName)
                    .field("lastTokenIndex", lastTokenIndex)
                    .endObject();
            enqueueFrame(new V2StreamFrame("complete", null, w.toString()));
        }

        void offerClose() {
            enqueueFrame(new V2StreamFrame("close", null, ""));
        }

        private void enqueueFrame(V2StreamFrame frame) {
            while (!queue.offer(frame)) {
                queue.poll();
            }
        }
    }

    private static final class V2SessionRecord {
        final String sessionId;
        final String modelId;
        final int nCtx;
        final SamplingConfig samplingConfig;
        final StopConfig stopConfig;
        final int totalLayers;
        final long weightsBytes;
        final long globalsBytes;
        final long kvBytes;
        final Instant createdAtUtc;
        final Object streamLock = new Object();
        final CopyOnWriteArrayList<V2StreamSubscriber> streamSubscribers = new CopyOnWriteArrayList<>();
        final java.util.Set<String> rolledUpOrchestratorSessions = new java.util.HashSet<>();

        volatile String kvNodeId;
        volatile long kvReservedBytes;
        String state = "CREATED";
        String activeTurnId;
        String activeOrchestratorSessionId;
        boolean turnLive;
        long lastTokenIndex;
        int cumulativePromptTokens;
        int cumulativeGeneratedTokens;
        int cumulativeRecoveryCount;
        FinishReason lastFinishReason = FinishReason.UNSPECIFIED;
        Instant lastCompletedAtUtc;

        V2SessionRecord(
                String sessionId,
                String modelId,
                int nCtx,
                SamplingConfig samplingConfig,
                StopConfig stopConfig,
                int totalLayers,
                long weightsBytes,
                long globalsBytes,
                long kvBytes,
                Instant createdAtUtc
        ) {
            this.sessionId = sessionId;
            this.modelId = modelId;
            this.nCtx = nCtx;
            this.samplingConfig = samplingConfig;
            this.stopConfig = stopConfig;
            this.totalLayers = totalLayers;
            this.weightsBytes = weightsBytes;
            this.globalsBytes = globalsBytes;
            this.kvBytes = kvBytes;
            this.createdAtUtc = createdAtUtc;
        }

        boolean activeTurnMetricsRolledUpFor(String orchSessionId) {
            synchronized (streamLock) {
                return rolledUpOrchestratorSessions.contains(orchSessionId);
            }
        }
    }

    private static String serializeWorkersArray(List<WorkerView> views) {
        JsonWriter w = new JsonWriter();
        w.beginArray();
        for (WorkerView view : views) {
            writeWorkerJson(w, view);
        }
        w.endArray();
        return w.toString();
    }

    private static void writeWorkerJson(JsonWriter w, WorkerView view) {
        WorkerSnapshot snap = view.snapshot();
        WorkerMetrics m = view.latestMetrics();
        long ramUsed = m != null ? m.ramUsedBytes() : Math.max(0L, snap.ramTotalBytes() - snap.ramAvailableBytes());
        double cpuPct = m != null ? m.cpuUtilizationPct() : 0.0;
        double gpuPct = m != null ? m.gpuUtilizationPct() : 0.0;
        long txBps = m != null ? m.networkTxBps() : 0L;
        long rxBps = m != null ? m.networkRxBps() : 0L;

        w.beginObject()
                .field("workerId", snap.workerId())
                .field("hostname", snap.p2pHost())
                .field("state", snap.state().name())
                .fieldNullable("assignedRole", view.assignedRole() == null ? null : view.assignedRole().name())
                .fieldNullable("computeBackend", view.computeBackend())
                .field("vramTotalBytes", snap.vramTotalBytes())
                .field("vramAvailableBytes", snap.vramAvailableBytes())
                .field("ramTotalBytes", snap.ramTotalBytes())
                .field("ramAvailableBytes", snap.ramAvailableBytes())
                .field("cpuUtilizationPct", cpuPct)
                .field("gpuUtilizationPct", gpuPct)
                .field("vramUsedBytes", snap.vramUsedBytes())
                .field("ramUsedBytes", ramUsed)
                .field("networkTxBps", txBps)
                .field("networkRxBps", rxBps)
                .field("activeSessions", snap.activeSessions())
                .field("lastHeartbeatUtc", snap.lastSeen().toString())
                .endObject();
    }

    private static String serializeTokenChunk(TokenChunkPayload chunk) {
        String finishReason = chunk.finishReason() == FinishReason.UNSPECIFIED ? null : chunk.finishReason().name();
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("sessionId", chunk.sessionId())
                .field("sequencePos", chunk.sequencePos())
                .field("textChunk", chunk.textChunk())
                .field("isFinal", chunk.isFinal())
                .fieldNullable("finishReason", finishReason)
                .endObject();
        return w.toString();
    }

    private static SamplingConfig parseSamplingConfig(Map<String, Object> root) {
        Map<String, Object> cfg = optionalObject(root, "samplingConfig");
        if (cfg == null) {
            cfg = optionalObject(root, "sampling");
        }
        if (cfg == null) {
            return SamplingConfig.greedyDefault();
        }
        float temperature = (float) optionalDouble(cfg, "temperature", 0.7);
        float topP = (float) optionalDouble(cfg, "topP", 0.9);
        int topK = optionalInt(cfg, "topK", 40);
        float minP = (float) optionalDouble(cfg, "minP", 0.0);
        float repeatPenalty = (float) optionalDouble(cfg, "repeatPenalty", 1.0);
        int repeatLastN = optionalInt(cfg, "repeatLastN", 64);
        long seed = optionalLong(cfg, "seed", 0L);
        boolean greedy = optionalBoolean(cfg, "greedy", false);
        return new SamplingConfig(temperature, topP, topK, minP, repeatPenalty, repeatLastN, seed, greedy);
    }

    private static StopConfig parseStopConfig(Map<String, Object> root) {
        Map<String, Object> cfg = optionalObject(root, "stopConfig");
        if (cfg == null) {
            cfg = optionalObject(root, "stop");
        }
        if (cfg == null) {
            return new StopConfig(List.of(), DEFAULT_MAX_TOKENS, List.of());
        }
        int maxTokens = optionalInt(cfg, "maxTokens", DEFAULT_MAX_TOKENS);
        List<Integer> eosTokenIds = optionalIntList(cfg, "eosTokenIds");
        List<String> stopSequences = optionalStringList(cfg, "stopSequences");
        return new StopConfig(eosTokenIds, maxTokens, stopSequences);
    }

    private static WorkerMetrics parseOptionalMetrics(String workerId, Map<String, Object> body) {
        Map<String, Object> m = optionalObject(body, "metrics");
        if (m == null) {
            boolean hasFlatMetric = body.containsKey("cpuUtilizationPct")
                    || body.containsKey("gpuUtilizationPct")
                    || body.containsKey("vramTotalBytes")
                    || body.containsKey("vramUsedBytes")
                    || body.containsKey("throughputTokensPerSec")
                    || body.containsKey("networkTxBps")
                    || body.containsKey("networkRxBps");
            if (!hasFlatMetric) {
                return null;
            }
            m = body;
        }
        double cpuPct = optionalDouble(m, "cpuUtilizationPct", 0.0);
        long ramUsed = optionalLong(m, "ramUsedBytes", 0L);
        double gpuPct = optionalDouble(m, "gpuUtilizationPct", 0.0);
        long vramTotal = optionalLong(m, "vramTotalBytes", 0L);
        long vramUsed = optionalLong(m, "vramUsedBytes", 0L);
        long txBps = optionalLong(m, "networkTxBps", 0L);
        long rxBps = optionalLong(m, "networkRxBps", 0L);
        double tokPerSec = optionalDouble(m, "throughputTokensPerSec", 0.0);
        int activeSessions = optionalInt(m, "activeSessions", 0);
        Instant recordedAt = optionalInstant(m, "recordedAt");
        if (recordedAt == null) {
            recordedAt = optionalInstant(m, "lastHeartbeatUtc");
        }
        if (recordedAt == null) {
            recordedAt = Instant.now();
        }
        return new WorkerMetrics(
                workerId,
                cpuPct,
                ramUsed,
                gpuPct,
                vramTotal,
                vramUsed,
                txBps,
                rxBps,
                tokPerSec,
                activeSessions,
                recordedAt);
    }

    private static String matchSingleSegment(String path, String prefix, String suffix) {
        if (!path.startsWith(prefix) || !path.endsWith(suffix)) {
            return null;
        }
        int start = prefix.length();
        int end = path.length() - suffix.length();
        if (end <= start) {
            return null;
        }
        String rawSegment = path.substring(start, end);
        if (rawSegment.indexOf('/') >= 0) {
            return null;
        }
        return URLDecoder.decode(rawSegment, StandardCharsets.UTF_8);
    }

    private static void enqueueBounded(BlockingQueue<String> queue, String item) {
        while (!queue.offer(item)) {
            queue.poll();
        }
    }

    private static void writeSseFrame(OutputStream out, String jsonPayload) throws IOException {
        byte[] bytes = ("data: " + jsonPayload + "\n\n").getBytes(StandardCharsets.UTF_8);
        out.write(bytes);
        out.flush();
    }

    private static void writeSseEvent(OutputStream out, String eventName, String id, String jsonPayload) throws IOException {
        StringBuilder sb = new StringBuilder();
        if (eventName != null && !eventName.isBlank()) {
            sb.append("event: ").append(eventName).append('\n');
        }
        if (id != null && !id.isBlank()) {
            sb.append("id: ").append(id).append('\n');
        }
        sb.append("data: ").append(jsonPayload).append("\n\n");
        out.write(sb.toString().getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    private static void closeQuietly(AutoCloseable closeable) {
        try {
            closeable.close();
        } catch (Exception ignored) {
            // Best-effort cleanup.
        }
    }

    private static String readBodyUtf8(HttpExchange exchange) throws IOException {
        try (InputStream in = exchange.getRequestBody();
             ByteArrayOutputStream out = new ByteArrayOutputStream()) {
            byte[] buffer = new byte[4096];
            int total = 0;
            int read;
            while ((read = in.read(buffer)) != -1) {
                total += read;
                if (total > MAX_BODY_BYTES) {
                    throw new IllegalArgumentException("Request body exceeds maximum size of " + MAX_BODY_BYTES + " bytes");
                }
                out.write(buffer, 0, read);
            }
            return out.toString(StandardCharsets.UTF_8);
        }
    }

    private static void sendMethodNotAllowed(HttpExchange exchange, String allowed) throws IOException {
        exchange.getResponseHeaders().set("Allow", allowed);
        sendError(exchange, 405, "METHOD_NOT_ALLOWED", "Method " + exchange.getRequestMethod() + " not allowed");
    }

    private static void sendError(HttpExchange exchange, int status, String code, String message) throws IOException {
        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("error", code)
                .field("message", message == null ? code : message)
                .endObject();
        sendJson(exchange, status, w.toString());
    }

    private static void sendJson(HttpExchange exchange, int status, String json) throws IOException {
        byte[] bytes = json.getBytes(StandardCharsets.UTF_8);
        exchange.getResponseHeaders().set("Content-Type", JSON_CONTENT_TYPE);
        exchange.sendResponseHeaders(status, bytes.length);
        try (OutputStream out = exchange.getResponseBody()) {
            out.write(bytes);
        }
    }

    // -----------------------------------------------------------------------
    // JSON value extraction helpers
    // -----------------------------------------------------------------------

    @SuppressWarnings("unchecked")
    private static Map<String, Object> requireJsonObject(String raw) {
        if (raw == null || raw.isBlank()) {
            throw new IllegalArgumentException("Request body must be a JSON object");
        }
        Object parsed = new JsonParser(raw).parse();
        if (!(parsed instanceof Map<?, ?> map)) {
            throw new IllegalArgumentException("Expected JSON object at root");
        }
        return (Map<String, Object>) map;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> optionalObject(Map<String, Object> map, String key) {
        Object value = map.get(key);
        if (value == null) {
            return null;
        }
        if (!(value instanceof Map<?, ?> nested)) {
            throw new IllegalArgumentException("Field '" + key + "' must be a JSON object");
        }
        return (Map<String, Object>) nested;
    }

    private static String requireString(Map<String, Object> map, String key) {
        Object value = map.get(key);
        if (!(value instanceof String str) || str.isBlank()) {
            throw new IllegalArgumentException("Field '" + key + "' must be a non-blank string");
        }
        return str;
    }

    private static String optionalString(Map<String, Object> map, String key) {
        Object value = map.get(key);
        if (value == null) {
            return null;
        }
        if (!(value instanceof String str)) {
            throw new IllegalArgumentException("Field '" + key + "' must be a string");
        }
        return str;
    }

    private static long requireLong(Map<String, Object> map, String key) {
        Object value = map.get(key);
        if (!(value instanceof Number num)) {
            throw new IllegalArgumentException("Field '" + key + "' must be a number");
        }
        if (value instanceof Long l) {
            return l;
        }
        double d = num.doubleValue();
        if (!Double.isFinite(d) || d != Math.rint(d)) {
            throw new IllegalArgumentException("Field '" + key + "' must be an integer");
        }
        return (long) d;
    }

    private static long optionalLong(Map<String, Object> map, String key, long fallback) {
        Object value = map.get(key);
        if (value == null) {
            return fallback;
        }
        return requireLong(map, key);
    }

    private static int requireInt(Map<String, Object> map, String key) {
        long l = requireLong(map, key);
        if (l < Integer.MIN_VALUE || l > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Field '" + key + "' out of int32 range");
        }
        return (int) l;
    }

    private static int optionalInt(Map<String, Object> map, String key, int fallback) {
        Object value = map.get(key);
        if (value == null) {
            return fallback;
        }
        long l = requireLong(map, key);
        if (l < Integer.MIN_VALUE || l > Integer.MAX_VALUE) {
            throw new IllegalArgumentException("Field '" + key + "' out of int32 range");
        }
        return (int) l;
    }

    private static double requireDouble(Map<String, Object> map, String key) {
        Object value = map.get(key);
        if (value == null) {
            throw new IllegalArgumentException("Missing required field: " + key);
        }
        if (!(value instanceof Number num)) {
            throw new IllegalArgumentException("Field '" + key + "' must be a number");
        }
        double d = num.doubleValue();
        if (!Double.isFinite(d)) {
            throw new IllegalArgumentException("Field '" + key + "' must be finite");
        }
        return d;
    }

    private static double optionalDouble(Map<String, Object> map, String key, double fallback) {
        Object value = map.get(key);
        if (value == null) {
            return fallback;
        }
        if (!(value instanceof Number num)) {
            throw new IllegalArgumentException("Field '" + key + "' must be a number");
        }
        double d = num.doubleValue();
        if (!Double.isFinite(d)) {
            throw new IllegalArgumentException("Field '" + key + "' must be finite");
        }
        return d;
    }

    private static boolean optionalBoolean(Map<String, Object> map, String key, boolean fallback) {
        Object value = map.get(key);
        if (value == null) {
            return fallback;
        }
        if (!(value instanceof Boolean b)) {
            throw new IllegalArgumentException("Field '" + key + "' must be a boolean");
        }
        return b;
    }

    private static <E extends Enum<E>> E optionalEnum(Map<String, Object> map, String key, Class<E> enumType, E fallback) {
        String raw = optionalString(map, key);
        if (raw == null || raw.isBlank()) {
            return fallback;
        }
        try {
            return Enum.valueOf(enumType, raw.toUpperCase(java.util.Locale.ROOT));
        } catch (IllegalArgumentException ex) {
            throw new IllegalArgumentException("Invalid " + enumType.getSimpleName() + " value for '" + key + "': " + raw);
        }
    }

    private static Instant optionalInstant(Map<String, Object> map, String key) {
        String raw = optionalString(map, key);
        if (raw == null || raw.isBlank()) {
            return null;
        }
        try {
            return Instant.parse(raw);
        } catch (DateTimeParseException ex) {
            throw new IllegalArgumentException("Invalid ISO-8601 instant for '" + key + "': " + raw);
        }
    }

    private static List<Integer> optionalIntList(Map<String, Object> map, String key) {
        Object value = map.get(key);
        if (value == null) {
            return List.of();
        }
        if (!(value instanceof List<?> list)) {
            throw new IllegalArgumentException("Field '" + key + "' must be an array");
        }
        List<Integer> out = new ArrayList<>(list.size());
        for (Object item : list) {
            if (!(item instanceof Number num)) {
                throw new IllegalArgumentException("Field '" + key + "' must contain integers");
            }
            long l = (item instanceof Long lv) ? lv : (long) num.doubleValue();
            if (l < Integer.MIN_VALUE || l > Integer.MAX_VALUE) {
                throw new IllegalArgumentException("Field '" + key + "' element out of int32 range");
            }
            out.add((int) l);
        }
        return out;
    }

    private static List<ChatMessage> parseMessages(Map<String, Object> root) {
        Object value = root.get("messages");
        if (value == null) {
            return List.of();
        }
        if (!(value instanceof List<?> list)) {
            throw new IllegalArgumentException("Field 'messages' must be an array");
        }
        List<ChatMessage> out = new ArrayList<>(list.size());
        for (Object item : list) {
            if (!(item instanceof Map<?, ?> map)) {
                throw new IllegalArgumentException("Field 'messages' must contain objects");
            }
            Object roleObj = map.get("role");
            Object contentObj = map.get("content");
            if (!(roleObj instanceof String role) || !(contentObj instanceof String content)) {
                throw new IllegalArgumentException("Each message must contain string 'role' and 'content'");
            }
            if (!role.isBlank() && !content.isEmpty()) {
                out.add(new ChatMessage(role, content));
            }
        }
        return out;
    }

    private static List<String> optionalStringList(Map<String, Object> map, String key) {
        Object value = map.get(key);
        if (value == null) {
            return List.of();
        }
        if (!(value instanceof List<?> list)) {
            throw new IllegalArgumentException("Field '" + key + "' must be an array");
        }
        List<String> out = new ArrayList<>(list.size());
        for (Object item : list) {
            if (!(item instanceof String s)) {
                throw new IllegalArgumentException("Field '" + key + "' must contain strings");
            }
            out.add(s);
        }
        return out;
    }

    // -----------------------------------------------------------------------
    // Compact RFC 8259 JSON serializer
    // -----------------------------------------------------------------------

    private static final class JsonWriter {
        private final StringBuilder sb = new StringBuilder(128);
        private boolean needsComma = false;

        JsonWriter beginObject() {
            commaIfNeeded();
            sb.append('{');
            needsComma = false;
            return this;
        }

        JsonWriter endObject() {
            sb.append('}');
            needsComma = true;
            return this;
        }

        JsonWriter beginArray() {
            commaIfNeeded();
            sb.append('[');
            needsComma = false;
            return this;
        }

        JsonWriter endArray() {
            sb.append(']');
            needsComma = true;
            return this;
        }

        JsonWriter stringValue(String value) {
            commaIfNeeded();
            writeString(value);
            needsComma = true;
            return this;
        }

        JsonWriter intValue(int value) {
            commaIfNeeded();
            sb.append(value);
            needsComma = true;
            return this;
        }

        JsonWriter longValue(long value) {
            commaIfNeeded();
            sb.append(value);
            needsComma = true;
            return this;
        }

        JsonWriter doubleValue(double value) {
            commaIfNeeded();
            sb.append(Double.isFinite(value) ? Double.toString(value) : "0.0");
            needsComma = true;
            return this;
        }

        JsonWriter booleanValue(boolean value) {
            commaIfNeeded();
            sb.append(value);
            needsComma = true;
            return this;
        }

        JsonWriter nullValue() {
            commaIfNeeded();
            sb.append("null");
            needsComma = true;
            return this;
        }

        JsonWriter keyOnly(String name) {
            writeKey(name);
            return this;
        }

        JsonWriter rawValue(String raw) {
            sb.append(raw);
            needsComma = true;
            return this;
        }

        JsonWriter rawString(String value) {
            writeString(value);
            needsComma = true;
            return this;
        }

        JsonWriter field(String name, String value) {
            writeKey(name);
            writeString(value);
            needsComma = true;
            return this;
        }

        JsonWriter fieldNullable(String name, String value) {
            writeKey(name);
            if (value == null) {
                sb.append("null");
            } else {
                writeString(value);
            }
            needsComma = true;
            return this;
        }

        JsonWriter field(String name, long value) {
            writeKey(name);
            sb.append(value);
            needsComma = true;
            return this;
        }

        JsonWriter field(String name, int value) {
            writeKey(name);
            sb.append(value);
            needsComma = true;
            return this;
        }

        JsonWriter field(String name, double value) {
            writeKey(name);
            sb.append(Double.isFinite(value) ? Double.toString(value) : "0.0");
            needsComma = true;
            return this;
        }

        JsonWriter field(String name, boolean value) {
            writeKey(name);
            sb.append(value);
            needsComma = true;
            return this;
        }

        JsonWriter fieldRaw(String name, String rawJson) {
            writeKey(name);
            sb.append(rawJson);
            needsComma = true;
            return this;
        }

        private void writeKey(String name) {
            commaIfNeeded();
            writeString(name);
            sb.append(':');
        }

        private void commaIfNeeded() {
            if (needsComma) {
                sb.append(',');
            }
        }

        private void writeString(String value) {
            sb.append('"');
            for (int i = 0; i < value.length(); i++) {
                char c = value.charAt(i);
                switch (c) {
                    case '"' -> sb.append("\\\"");
                    case '\\' -> sb.append("\\\\");
                    case '\b' -> sb.append("\\b");
                    case '\f' -> sb.append("\\f");
                    case '\n' -> sb.append("\\n");
                    case '\r' -> sb.append("\\r");
                    case '\t' -> sb.append("\\t");
                    default -> {
                        if (c < 0x20) {
                            sb.append(String.format(java.util.Locale.ROOT, "\\u%04x", (int) c));
                        } else {
                            sb.append(c);
                        }
                    }
                }
            }
            sb.append('"');
        }

        @Override
        public String toString() {
            return sb.toString();
        }
    }

    // -----------------------------------------------------------------------
    // Minimal RFC 8259 recursive-descent JSON parser
    // -----------------------------------------------------------------------

    private static final class JsonParseException extends RuntimeException {
        private static final long serialVersionUID = 1L;

        JsonParseException(String message) {
            super(message);
        }
    }

    private static final class JsonParser {
        private static final int MAX_DEPTH = 64;
        private final String input;
        private int pos = 0;

        JsonParser(String input) {
            this.input = input;
        }

        Object parse() {
            skipWhitespace();
            Object value = parseValue(0);
            skipWhitespace();
            if (pos != input.length()) {
                throw new JsonParseException("Unexpected trailing character at index " + pos);
            }
            return value;
        }

        private Object parseValue(int depth) {
            if (depth > MAX_DEPTH) {
                throw new JsonParseException("JSON nesting exceeds maximum depth of " + MAX_DEPTH);
            }
            skipWhitespace();
            if (pos >= input.length()) {
                throw new JsonParseException("Unexpected end of JSON input");
            }
            char c = input.charAt(pos);
            return switch (c) {
                case '{' -> parseObject(depth + 1);
                case '[' -> parseArray(depth + 1);
                case '"' -> parseString();
                case 't' -> parseLiteral("true", Boolean.TRUE);
                case 'f' -> parseLiteral("false", Boolean.FALSE);
                case 'n' -> parseLiteral("null", null);
                default -> {
                    if (c == '-' || (c >= '0' && c <= '9')) {
                        yield parseNumber();
                    }
                    throw new JsonParseException("Unexpected character '" + c + "' at index " + pos);
                }
            };
        }

        private Map<String, Object> parseObject(int depth) {
            expect('{');
            Map<String, Object> map = new LinkedHashMap<>();
            skipWhitespace();
            if (peek('}')) {
                pos++;
                return map;
            }
            while (true) {
                skipWhitespace();
                if (!peek('"')) {
                    throw new JsonParseException("Expected string key at index " + pos);
                }
                String key = parseString();
                skipWhitespace();
                expect(':');
                Object value = parseValue(depth);
                map.put(key, value);
                skipWhitespace();
                if (peek('}')) {
                    pos++;
                    return map;
                }
                expect(',');
            }
        }

        private List<Object> parseArray(int depth) {
            expect('[');
            List<Object> list = new ArrayList<>();
            skipWhitespace();
            if (peek(']')) {
                pos++;
                return list;
            }
            while (true) {
                list.add(parseValue(depth));
                skipWhitespace();
                if (peek(']')) {
                    pos++;
                    return list;
                }
                expect(',');
            }
        }

        private String parseString() {
            expect('"');
            StringBuilder sb = new StringBuilder();
            while (pos < input.length()) {
                char c = input.charAt(pos++);
                if (c == '"') {
                    return sb.toString();
                }
                if (c < 0x20) {
                    throw new JsonParseException("Unescaped control character in string at index " + (pos - 1));
                }
                if (c == '\\') {
                    if (pos >= input.length()) {
                        throw new JsonParseException("Unterminated escape sequence");
                    }
                    char esc = input.charAt(pos++);
                    switch (esc) {
                        case '"' -> sb.append('"');
                        case '\\' -> sb.append('\\');
                        case '/' -> sb.append('/');
                        case 'b' -> sb.append('\b');
                        case 'f' -> sb.append('\f');
                        case 'n' -> sb.append('\n');
                        case 'r' -> sb.append('\r');
                        case 't' -> sb.append('\t');
                        case 'u' -> sb.append(parseUnicodeEscape());
                        default -> throw new JsonParseException("Invalid escape '\\" + esc + "' at index " + (pos - 1));
                    }
                } else {
                    sb.append(c);
                }
            }
            throw new JsonParseException("Unterminated JSON string");
        }

        private char parseUnicodeEscape() {
            if (pos + 4 > input.length()) {
                throw new JsonParseException("Truncated \\u escape at index " + pos);
            }
            int code = 0;
            for (int i = 0; i < 4; i++) {
                int digit = Character.digit(input.charAt(pos + i), 16);
                if (digit < 0) {
                    throw new JsonParseException("Invalid hex digit in \\u escape at index " + (pos + i));
                }
                code = (code << 4) | digit;
            }
            pos += 4;
            return (char) code;
        }

        private Number parseNumber() {
            int start = pos;
            if (peek('-')) {
                pos++;
            }
            if (pos >= input.length()) {
                throw new JsonParseException("Invalid number at index " + start);
            }
            if (peek('0')) {
                pos++;
            } else if (isDigit(input.charAt(pos))) {
                while (pos < input.length() && isDigit(input.charAt(pos))) {
                    pos++;
                }
            } else {
                throw new JsonParseException("Invalid number at index " + start);
            }

            boolean isFloat = false;
            if (pos < input.length() && peek('.')) {
                isFloat = true;
                pos++;
                if (pos >= input.length() || !isDigit(input.charAt(pos))) {
                    throw new JsonParseException("Invalid fractional number at index " + start);
                }
                while (pos < input.length() && isDigit(input.charAt(pos))) {
                    pos++;
                }
            }
            if (pos < input.length() && (peek('e') || peek('E'))) {
                isFloat = true;
                pos++;
                if (pos < input.length() && (peek('+') || peek('-'))) {
                    pos++;
                }
                if (pos >= input.length() || !isDigit(input.charAt(pos))) {
                    throw new JsonParseException("Invalid exponent in number at index " + start);
                }
                while (pos < input.length() && isDigit(input.charAt(pos))) {
                    pos++;
                }
            }

            String token = input.substring(start, pos);
            try {
                if (!isFloat) {
                    return Long.parseLong(token);
                }
            } catch (NumberFormatException ignored) {
                // Fall through to double parsing for very large integer tokens.
            }
            try {
                return Double.parseDouble(token);
            } catch (NumberFormatException ex) {
                throw new JsonParseException("Invalid number '" + token + "' at index " + start);
            }
        }

        private Object parseLiteral(String literal, Object value) {
            if (!input.startsWith(literal, pos)) {
                throw new JsonParseException("Expected '" + literal + "' at index " + pos);
            }
            pos += literal.length();
            return value;
        }

        private void skipWhitespace() {
            while (pos < input.length()) {
                char c = input.charAt(pos);
                if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
                    pos++;
                } else {
                    break;
                }
            }
        }

        private boolean peek(char expected) {
            return pos < input.length() && input.charAt(pos) == expected;
        }

        private void expect(char expected) {
            if (pos >= input.length() || input.charAt(pos) != expected) {
                throw new JsonParseException("Expected '" + expected + "' at index " + pos);
            }
            pos++;
        }

        private static boolean isDigit(char c) {
            return c >= '0' && c <= '9';
        }
    }
}
