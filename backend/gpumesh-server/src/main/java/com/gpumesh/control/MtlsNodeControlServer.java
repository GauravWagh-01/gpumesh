package com.gpumesh.control;

import com.gpumesh.control.NodeManager.CachedArtifact;
import com.gpumesh.control.NodeManager.LinkProbeMetric;
import com.gpumesh.control.NodeManager.NodeCapabilities;
import com.gpumesh.control.NodeManager.NodeState;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.NodeManager.ProtocolVersions;
import com.gpumesh.control.NodeManager.ResourceSnapshot;
import com.gpumesh.control.NodeManager.WorkerStatus;
import com.gpumesh.control.PipelineLifecycleManager.AllocatePhase;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.PipelineState;
import com.gpumesh.control.PipelineLifecycleManager.SecurityMode;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;
import com.gpumesh.control.TokenCommitManager.CommitAction;
import com.gpumesh.control.TokenCommitManager.CommitResult;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollmentException;
import com.gpumesh.security.NodeEnrollmentService.ErrorCode;
import com.gpumesh.security.NodeEnrollmentService.RenewResult;

import javax.net.ssl.KeyManagerFactory;
import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLEngine;
import javax.net.ssl.SSLServerSocket;
import javax.net.ssl.SSLSession;
import javax.net.ssl.SSLSocket;
import javax.net.ssl.TrustManager;
import javax.net.ssl.TrustManagerFactory;
import javax.net.ssl.X509ExtendedTrustManager;
import javax.net.ssl.X509TrustManager;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.KeyPair;
import java.security.KeyStore;
import java.security.SecureRandom;
import java.security.cert.Certificate;
import java.security.cert.CertificateException;
import java.security.cert.X509Certificate;
import java.time.Duration;
import java.time.Instant;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Pure JDK 25 TLS 1.3 mTLS bidirectional node control-plane server for GPUmesh v2.1.
 *
 * <p>Uses 4-byte little-endian {@code uint32} length-prefixed UTF-8 JSON frames
 * (max frame {@code 4 MiB}) matching INV-8 and the C++ daemon control client,
 * enforces SPIFFE SAN identity + certificate/node revocation on every connection,
 * and dispatches inbound node messages onto {@link NodeManager},
 * {@link PipelineLifecycleManager}, {@link TokenCommitManager}, and {@link JobOrchestrator}.</p>
 */
public final class MtlsNodeControlServer implements AutoCloseable {

    public static final int MAX_FRAME_BYTES = 4 * 1024 * 1024;
    public static final int DEFAULT_HEARTBEAT_MS = 2_000;
    public static final int DEFAULT_LEASE_MS = 15_000;

    /** Data-plane peer endpoint advertised by or inferred for a connected node. */
    public record PeerEndpoint(String host, int port) {
        public PeerEndpoint {
            requireNonBlank(host, "host");
            if (port < 0 || port > 65535) {
                throw new IllegalArgumentException("port must be in [0, 65535]");
            }
        }
    }

    /** Inbound {@code CommandResult} payload delivered to listeners and awaiters. */
    public record CommandResultEvent(
            String nodeId,
            String commandId,
            String commandType,
            String pipelineId,
            long generation,
            int stageIndex,
            String sessionId,
            AllocatePhase phase,
            boolean success,
            String errorMessage
    ) {
    }

    /** Listener notified for every inbound {@code CommandResult} frame. */
    @FunctionalInterface
    public interface CommandResultListener {
        void onCommandResult(CommandResultEvent event);
    }

    /** Inbound {@code TokenEvent} payload forwarded to control-plane consumers. */
    public record RemoteTokenEvent(
            String nodeId,
            String sessionId,
            String turnId,
            long generation,
            long tokenIndex,
            int tokenId,
            int sequencePos,
            boolean isFinal,
            FinishReason finishReason,
            String textChunk
    ) {
    }

    /** Consumer notified when an inbound {@code TokenEvent} is committed. */
    @FunctionalInterface
    public interface TokenEventConsumer {
        void onTokenEvent(RemoteTokenEvent event);
    }

    /** Listener notified when a node registers, heartbeats, leaves, or disconnects. */
    @FunctionalInterface
    public interface NodeStateListener {
        void onNodeUpdated(String nodeId);
    }

    private static final String TLS_PROTOCOL = "TLSv1.3";
    private static final String SPIFFE_PREFIX = "spiffe://gpumesh/";
    private static final String SPIFFE_NODE_MARKER = "/node/";

    private final String bindHost;
    private final int requestedPort;
    private final ClusterCertificateAuthority ca;
    private final KeyPair serverKey;
    private final X509Certificate serverCert;
    private final NodeEnrollmentService enrollmentService;
    private final NodeManager nodeManager;
    private final PipelineLifecycleManager pipelineLifecycleManager;
    private final TokenCommitManager tokenCommitManager;
    private final JobOrchestrator jobOrchestrator;
    private final String expectedClusterId;

    private final AtomicBoolean running = new AtomicBoolean(false);
    private final AtomicBoolean closed = new AtomicBoolean(false);
    private final ConcurrentHashMap<String, NodeConnection> connections = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, PeerEndpoint> nodeDataEndpoints = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, CompletableFuture<CommandResultEvent>> commandWaiters = new ConcurrentHashMap<>();
    private final CopyOnWriteArrayList<CommandResultListener> commandResultListeners = new CopyOnWriteArrayList<>();
    private final CopyOnWriteArrayList<NodeStateListener> nodeStateListeners = new CopyOnWriteArrayList<>();
    private volatile TokenEventConsumer tokenEventConsumer;
    private final Set<String> trackedRevokedNodeIds = ConcurrentHashMap.newKeySet();
    private final Set<String> trackedRevokedSerials = ConcurrentHashMap.newKeySet();

    private volatile SSLServerSocket serverSocket;
    private volatile ExecutorService executor;

    public MtlsNodeControlServer(
            String bindHost,
            int port,
            ClusterCertificateAuthority ca,
            KeyPair serverKey,
            X509Certificate serverCert,
            NodeEnrollmentService enrollmentService,
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager,
            TokenCommitManager tokenCommitManager,
            JobOrchestrator jobOrchestrator
    ) {
        this(bindHost, port, ca, serverKey, serverCert, enrollmentService, nodeManager,
                pipelineLifecycleManager, tokenCommitManager, jobOrchestrator, null);
    }

    public MtlsNodeControlServer(
            String bindHost,
            int port,
            ClusterCertificateAuthority ca,
            KeyPair serverKey,
            X509Certificate serverCert,
            NodeEnrollmentService enrollmentService,
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager,
            TokenCommitManager tokenCommitManager,
            JobOrchestrator jobOrchestrator,
            String clusterId
    ) {
        if (bindHost == null || bindHost.isBlank()) {
            throw new IllegalArgumentException("bindHost must not be null or blank");
        }
        if (port < 0 || port > 65535) {
            throw new IllegalArgumentException("port must be in [0, 65535]");
        }
        this.bindHost = bindHost.trim();
        this.requestedPort = port;
        this.ca = Objects.requireNonNull(ca, "ca must not be null");
        this.serverKey = Objects.requireNonNull(serverKey, "serverKey must not be null");
        this.serverCert = Objects.requireNonNull(serverCert, "serverCert must not be null");
        this.enrollmentService = Objects.requireNonNull(enrollmentService, "enrollmentService must not be null");
        this.nodeManager = Objects.requireNonNull(nodeManager, "nodeManager must not be null");
        this.pipelineLifecycleManager = pipelineLifecycleManager;
        this.tokenCommitManager = tokenCommitManager;
        this.jobOrchestrator = jobOrchestrator;
        this.expectedClusterId = (clusterId == null || clusterId.isBlank()) ? null : clusterId.trim();
    }

    /** Convenience constructor that generates an ephemeral ECDSA P-256 server cert signed by {@code ca}. */
    public MtlsNodeControlServer(
            String bindHost,
            int port,
            ClusterCertificateAuthority ca,
            NodeEnrollmentService enrollmentService,
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager,
            TokenCommitManager tokenCommitManager,
            JobOrchestrator jobOrchestrator,
            String clusterId
    ) {
        this(
                bindHost,
                port,
                Objects.requireNonNull(ca, "ca must not be null"),
                ClusterCertificateAuthority.generateEcP256KeyPair(),
                enrollmentService,
                nodeManager,
                pipelineLifecycleManager,
                tokenCommitManager,
                jobOrchestrator,
                clusterId);
    }

    private MtlsNodeControlServer(
            String bindHost,
            int port,
            ClusterCertificateAuthority ca,
            KeyPair generatedServerKey,
            NodeEnrollmentService enrollmentService,
            NodeManager nodeManager,
            PipelineLifecycleManager pipelineLifecycleManager,
            TokenCommitManager tokenCommitManager,
            JobOrchestrator jobOrchestrator,
            String clusterId
    ) {
        this(
                bindHost,
                port,
                ca,
                generatedServerKey,
                ca.signServerCertificate(
                        generatedServerKey.getPublic(),
                        "gpumesh-coordinator",
                        Duration.ofDays(30),
                        List.of("localhost", bindHost),
                        isIpLiteral(bindHost) ? List.of(bindHost, "127.0.0.1") : List.of("127.0.0.1")),
                enrollmentService,
                nodeManager,
                pipelineLifecycleManager,
                tokenCommitManager,
                jobOrchestrator,
                clusterId);
    }

    /** Starts listening for TLS 1.3 mTLS node control connections on virtual threads. */
    public void start() throws IOException {
        if (closed.get()) {
            throw new IllegalStateException("MtlsNodeControlServer is closed");
        }
        if (!running.compareAndSet(false, true)) {
            return;
        }

        try {
            SSLContext sslContext = buildServerSslContext();
            SSLServerSocket ss = (SSLServerSocket) sslContext.getServerSocketFactory()
                    .createServerSocket(requestedPort, 64, InetAddress.getByName(bindHost));
            ss.setEnabledProtocols(new String[]{TLS_PROTOCOL});
            ss.setNeedClientAuth(true);

            ExecutorService exec = Executors.newVirtualThreadPerTaskExecutor();
            this.serverSocket = ss;
            this.executor = exec;
            exec.submit(() -> acceptLoop(ss, exec));
        } catch (IOException | RuntimeException ex) {
            running.set(false);
            closeQuietly(this.serverSocket);
            this.serverSocket = null;
            if (this.executor != null) {
                this.executor.close();
                this.executor = null;
            }
            if (ex instanceof IOException io) {
                throw io;
            }
            throw (RuntimeException) ex;
        }
    }

    /** Returns the bound TCP port, or {@code -1} if not started. */
    public int boundPort() {
        SSLServerSocket ss = this.serverSocket;
        return ss == null ? -1 : ss.getLocalPort();
    }

    /** Returns whether {@code nodeId} currently has an active mTLS control stream. */
    public boolean isNodeConnected(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            return false;
        }
        NodeConnection conn = connections.get(nodeId);
        return conn != null && !conn.isClosed();
    }

    /** Returns the count of currently connected node control streams. */
    public int connectedNodeCount() {
        return connections.size();
    }

    /** Disconnects an active node stream and invalidates its TLS session. */
    public boolean disconnectNode(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            return false;
        }
        NodeConnection conn = connections.remove(nodeId);
        if (conn == null) {
            return false;
        }
        nodeDataEndpoints.remove(nodeId);
        failPendingWaitersForNode(nodeId, "Node disconnected: " + nodeId);
        conn.close();
        notifyNodeStateListeners(nodeId);
        return true;
    }

    /** Returns the tracked data-plane endpoint for {@code nodeId}, if connected and known. */
    public Optional<PeerEndpoint> getNodeDataEndpoint(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            return Optional.empty();
        }
        return Optional.ofNullable(nodeDataEndpoints.get(nodeId));
    }

    public TokenCommitManager tokenCommitManager() {
        return tokenCommitManager;
    }

    public void addCommandResultListener(CommandResultListener listener) {
        commandResultListeners.add(Objects.requireNonNull(listener, "listener must not be null"));
    }

    public void removeCommandResultListener(CommandResultListener listener) {
        if (listener != null) {
            commandResultListeners.remove(listener);
        }
    }

    public void setTokenEventConsumer(TokenEventConsumer consumer) {
        this.tokenEventConsumer = consumer;
    }

    public void addNodeStateListener(NodeStateListener listener) {
        nodeStateListeners.add(Objects.requireNonNull(listener, "listener must not be null"));
    }

    public void removeNodeStateListener(NodeStateListener listener) {
        if (listener != null) {
            nodeStateListeners.remove(listener);
        }
    }

    /** Registers a future completed when {@code commandId} receives a {@code CommandResult} from {@code nodeId}. */
    public CompletableFuture<CommandResultEvent> expectCommandResult(String nodeId, String commandId) {
        requireNonBlank(nodeId, "nodeId");
        requireNonBlank(commandId, "commandId");
        String key = waiterKey(nodeId, commandId);
        CompletableFuture<CommandResultEvent> future = new CompletableFuture<>();
        CompletableFuture<CommandResultEvent> existing = commandWaiters.putIfAbsent(key, future);
        if (existing != null) {
            return existing;
        }
        future.whenComplete((_, _) -> commandWaiters.remove(key, future));
        return future;
    }

    /** Registers a future completed when {@code commandId} receives a {@code CommandResult} from any node. */
    public CompletableFuture<CommandResultEvent> expectCommandResult(String commandId) {
        return expectCommandResult("*", commandId);
    }

    /** Pushes a raw JSON frame to a connected node stream. */
    public boolean sendCommand(String nodeId, String jsonPayload) {
        requireNonBlank(nodeId, "nodeId");
        requireNonBlank(jsonPayload, "jsonPayload");
        NodeConnection conn = connections.get(nodeId);
        if (conn == null || conn.isClosed()) {
            return false;
        }
        try {
            conn.sendFrame(jsonPayload);
            return true;
        } catch (IOException ex) {
            connections.remove(nodeId, conn);
            conn.close();
            return false;
        }
    }

    /** Sends an {@code AssignPipeline} command using a {@link PipelineRecord}. */
    public boolean sendAssignPipeline(String nodeId, String commandId, PipelineRecord pipeline) {
        return sendAssignPipeline(nodeId, commandId, pipeline, null);
    }

    /** Sends an {@code AssignPipeline} command using a {@link PipelineRecord} and optional per-node data endpoints. */
    public boolean sendAssignPipeline(
            String nodeId,
            String commandId,
            PipelineRecord pipeline,
            Map<String, PeerEndpoint> stageEndpoints
    ) {
        Objects.requireNonNull(pipeline, "pipeline must not be null");
        return sendAssignPipeline(
                nodeId,
                commandId,
                pipeline.pipelineId(),
                pipeline.generation(),
                pipeline.modelId(),
                pipeline.modelVersion(),
                pipeline.stages(),
                pipeline.securityMode(),
                stageEndpoints);
    }

    /** Sends an {@code AssignPipeline} command to {@code nodeId} with default {@link SecurityMode#MTLS}. */
    public boolean sendAssignPipeline(
            String nodeId,
            String commandId,
            String pipelineId,
            long generation,
            String modelId,
            String modelVersion,
            List<StageSpec> stages
    ) {
        return sendAssignPipeline(
                nodeId,
                commandId,
                pipelineId,
                generation,
                modelId,
                modelVersion,
                stages,
                SecurityMode.MTLS,
                null);
    }

    /** Sends an {@code AssignPipeline} command to {@code nodeId} with explicit {@link SecurityMode}. */
    public boolean sendAssignPipeline(
            String nodeId,
            String commandId,
            String pipelineId,
            long generation,
            String modelId,
            String modelVersion,
            List<StageSpec> stages,
            SecurityMode securityMode
    ) {
        return sendAssignPipeline(
                nodeId,
                commandId,
                pipelineId,
                generation,
                modelId,
                modelVersion,
                stages,
                securityMode,
                null);
    }

    /** Sends an {@code AssignPipeline} command to {@code nodeId} with explicit {@link SecurityMode} and optional stage endpoints. */
    public boolean sendAssignPipeline(
            String nodeId,
            String commandId,
            String pipelineId,
            long generation,
            String modelId,
            String modelVersion,
            List<StageSpec> stages,
            SecurityMode securityMode,
            Map<String, PeerEndpoint> stageEndpoints
    ) {
        requireNonBlank(commandId, "commandId");
        requireNonBlank(pipelineId, "pipelineId");
        requireNonBlank(modelId, "modelId");
        requireNonBlank(modelVersion, "modelVersion");
        Objects.requireNonNull(stages, "stages must not be null");
        Objects.requireNonNull(securityMode, "securityMode must not be null");

        JsonWriter stagesJson = new JsonWriter();
        stagesJson.beginArray();
        for (StageSpec stage : stages) {
            stagesJson.beginObject()
                    .field("nodeId", stage.nodeId())
                    .field("workerId", stage.workerId())
                    .field("role", stage.role().name())
                    .field("stageIndex", stage.stageIndex())
                    .field("startLayer", stage.startLayer())
                    .field("endLayer", stage.endLayer())
                    .field("backend", stage.backend())
                    .field("gpuLayers", stage.gpuLayers());
            PeerEndpoint endpoint = stageEndpoints != null ? stageEndpoints.get(stage.nodeId()) : null;
            if (endpoint == null) {
                endpoint = nodeDataEndpoints.get(stage.nodeId());
            }
            if (endpoint != null) {
                if (endpoint.host() != null && !endpoint.host().isBlank()) {
                    stagesJson.field("dataHost", endpoint.host());
                }
                if (endpoint.port() > 0) {
                    stagesJson.field("dataPort", endpoint.port());
                }
            }
            stagesJson.endObject();
        }
        stagesJson.endArray();

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "AssignPipeline")
                .field("commandId", commandId)
                .field("pipelineId", pipelineId)
                .field("generation", generation)
                .field("modelId", modelId)
                .field("modelVersion", modelVersion)
                .field("securityMode", securityMode.name())
                .fieldRaw("stages", stagesJson.toString())
                .endObject();
        return sendCommand(nodeId, w.toString());
    }

    /** Sends an {@code AllocateSession} command with default {@code nCtx=4096} and {@code FP16}. */
    public boolean sendAllocateSession(
            String nodeId,
            String commandId,
            String sessionId,
            long sequenceId,
            String pipelineId,
            long generation,
            AllocatePhase phase
    ) {
        return sendAllocateSession(nodeId, commandId, sessionId, sequenceId, pipelineId, generation, 4096, phase, "FP16");
    }

    /** Sends an {@code AllocateSession} command to {@code nodeId}. */
    public boolean sendAllocateSession(
            String nodeId,
            String commandId,
            String sessionId,
            long sequenceId,
            String pipelineId,
            long generation,
            int nCtx,
            AllocatePhase phase,
            String kvCacheDataType
    ) {
        requireNonBlank(commandId, "commandId");
        requireNonBlank(sessionId, "sessionId");
        requireNonBlank(pipelineId, "pipelineId");
        Objects.requireNonNull(phase, "phase must not be null");

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "AllocateSession")
                .field("commandId", commandId)
                .field("sessionId", sessionId)
                .field("sequenceId", sequenceId)
                .field("pipelineId", pipelineId)
                .field("generation", generation)
                .field("nCtx", nCtx)
                .field("phase", phase.name())
                .field("kvCacheDataType", (kvCacheDataType == null || kvCacheDataType.isBlank()) ? "FP16" : kvCacheDataType)
                .endObject();
        return sendCommand(nodeId, w.toString());
    }

    /** Sends a {@code SubmitTurn} command to {@code nodeId}. */
    public boolean sendSubmitTurn(
            String nodeId,
            String commandId,
            String sessionId,
            String turnId,
            String pipelineId,
            long generation,
            int[] inputTokenIds,
            int startSequencePos,
            long firstTokenIndex,
            SamplingConfig sampling,
            StopConfig stop
    ) {
        requireNonBlank(commandId, "commandId");
        requireNonBlank(sessionId, "sessionId");
        requireNonBlank(turnId, "turnId");
        requireNonBlank(pipelineId, "pipelineId");
        Objects.requireNonNull(sampling, "sampling must not be null");
        Objects.requireNonNull(stop, "stop must not be null");

        JsonWriter tokensArr = new JsonWriter();
        tokensArr.beginArray();
        if (inputTokenIds != null) {
            for (int tok : inputTokenIds) {
                tokensArr.intValue(tok);
            }
        }
        tokensArr.endArray();

        JsonWriter eosArr = new JsonWriter();
        eosArr.beginArray();
        for (int eos : stop.eosTokenIds()) {
            eosArr.intValue(eos);
        }
        eosArr.endArray();

        JsonWriter stopsArr = new JsonWriter();
        stopsArr.beginArray();
        for (String seq : stop.stopSequences()) {
            stopsArr.stringValue(seq);
        }
        stopsArr.endArray();

        JsonWriter samplingJson = new JsonWriter();
        samplingJson.beginObject()
                .field("temperature", sampling.temperature())
                .field("topP", sampling.topP())
                .field("topK", sampling.topK())
                .field("minP", sampling.minP())
                .field("repeatPenalty", sampling.repeatPenalty())
                .field("repeatLastN", sampling.repeatLastN())
                .field("seed", sampling.seed())
                .field("greedy", sampling.greedy())
                .endObject();

        JsonWriter stopJson = new JsonWriter();
        stopJson.beginObject()
                .fieldRaw("eosTokenIds", eosArr.toString())
                .field("maxTokens", stop.maxTokens())
                .fieldRaw("stopSequences", stopsArr.toString())
                .endObject();

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "SubmitTurn")
                .field("commandId", commandId)
                .field("sessionId", sessionId)
                .field("turnId", turnId)
                .field("pipelineId", pipelineId)
                .field("generation", generation)
                .fieldRaw("inputTokenIds", tokensArr.toString())
                .field("startSequencePos", startSequencePos)
                .field("firstTokenIndex", firstTokenIndex)
                .fieldRaw("samplingConfig", samplingJson.toString())
                .fieldRaw("stopConfig", stopJson.toString())
                .endObject();
        return sendCommand(nodeId, w.toString());
    }

    /** Sends a {@code CancelSession} command to {@code nodeId}. */
    public boolean sendCancelSession(
            String nodeId,
            String commandId,
            String sessionId,
            String turnId,
            long generation,
            FinishReason reason,
            String detail
    ) {
        requireNonBlank(commandId, "commandId");
        requireNonBlank(sessionId, "sessionId");
        requireNonBlank(turnId, "turnId");
        FinishReason effectiveReason = reason == null ? FinishReason.CANCELLED : reason;

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "CancelSession")
                .field("commandId", commandId)
                .field("sessionId", sessionId)
                .field("turnId", turnId)
                .field("generation", generation)
                .field("reason", effectiveReason.name())
                .fieldNullable("detail", detail)
                .endObject();
        return sendCommand(nodeId, w.toString());
    }

    /** Sends an {@code EvictSession} command to {@code nodeId}. */
    public boolean sendEvictSession(
            String nodeId,
            String commandId,
            String sessionId,
            long generation,
            String reason
    ) {
        requireNonBlank(commandId, "commandId");
        requireNonBlank(sessionId, "sessionId");

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "EvictSession")
                .field("commandId", commandId)
                .field("sessionId", sessionId)
                .field("generation", generation)
                .fieldNullable("reason", reason)
                .endObject();
        return sendCommand(nodeId, w.toString());
    }

    /** Sends a {@code Drain} command to {@code nodeId}. */
    public boolean sendDrain(
            String nodeId,
            String commandId,
            long deadlineMs,
            boolean force,
            String reason
    ) {
        requireNonBlank(commandId, "commandId");
        if (deadlineMs < 0L) {
            throw new IllegalArgumentException("deadlineMs must be >= 0");
        }

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "Drain")
                .field("commandId", commandId)
                .field("deadlineMs", deadlineMs)
                .field("force", force)
                .fieldNullable("reason", reason)
                .endObject();
        return sendCommand(nodeId, w.toString());
    }

    /** Sends a {@code ProbePeer} command to {@code nodeId}. */
    public boolean sendProbePeer(
            String nodeId,
            String commandId,
            String targetNodeId,
            String targetHost,
            int targetPort
    ) {
        requireNonBlank(commandId, "commandId");
        requireNonBlank(targetNodeId, "targetNodeId");
        requireNonBlank(targetHost, "targetHost");
        if (targetPort <= 0 || targetPort > 65535) {
            throw new IllegalArgumentException("targetPort must be in [1, 65535]");
        }

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "ProbePeer")
                .field("commandId", commandId)
                .field("targetNodeId", targetNodeId)
                .field("targetHost", targetHost)
                .field("targetPort", targetPort)
                .endObject();
        return sendCommand(nodeId, w.toString());
    }

    /** Sends a {@code RevocationList} frame to a single connected node. */
    public boolean sendRevocationList(
            String nodeId,
            Collection<String> revokedSerials,
            Collection<String> revokedNodeIds
    ) {
        return sendCommand(nodeId, buildRevocationListJson(revokedSerials, revokedNodeIds));
    }

    /** Broadcasts a {@code RevocationList} frame to all currently connected nodes. */
    public int broadcastRevocationList(
            Collection<String> revokedSerials,
            Collection<String> revokedNodeIds
    ) {
        String payload = buildRevocationListJson(revokedSerials, revokedNodeIds);
        int sent = 0;
        for (NodeConnection conn : new ArrayList<>(connections.values())) {
            if (!conn.isClosed() && sendCommand(conn.nodeId, payload)) {
                sent++;
            }
        }
        return sent;
    }

    /** Broadcasts the current authoritative revocation state from {@link NodeEnrollmentService} and {@link NodeManager}. */
    public int broadcastCurrentRevocationList() {
        return broadcastCurrentRevocationListExcluding(null);
    }

    /**
     * Revokes {@code nodeId}, closes its mTLS stream, fails any pipelines referencing it,
     * and broadcasts the updated {@code RevocationList} to remaining connected nodes (§14.3).
     */
    public List<PipelineRecord> revokeNodeAndBroadcast(String nodeId, String reason) {
        requireNonBlank(nodeId, "nodeId");
        String effectiveReason = (reason == null || reason.isBlank()) ? "node_revoked" : reason;

        NodeConnection active = connections.get(nodeId);
        if (active != null && active.certSerialHex != null && !active.certSerialHex.isBlank()) {
            trackedRevokedSerials.add(active.certSerialHex);
        }
        trackedRevokedNodeIds.add(nodeId);

        enrollmentService.revokeNode(nodeId);
        if (nodeManager.getNode(nodeId).isPresent()) {
            nodeManager.revokeNode(nodeId);
        }
        disconnectNode(nodeId);

        List<PipelineRecord> failedPipelines = pipelineLifecycleManager != null
                ? pipelineLifecycleManager.failPipelinesForNode(nodeId, effectiveReason)
                : List.of();

        broadcastCurrentRevocationListExcluding(nodeId);
        return failedPipelines;
    }

    @Override
    public void close() {
        if (!closed.compareAndSet(false, true)) {
            return;
        }
        running.set(false);
        closeQuietly(this.serverSocket);
        this.serverSocket = null;
        for (NodeConnection conn : new ArrayList<>(connections.values())) {
            connections.remove(conn.nodeId, conn);
            nodeDataEndpoints.remove(conn.nodeId);
            conn.close();
        }
        for (CompletableFuture<CommandResultEvent> waiter : commandWaiters.values()) {
            waiter.completeExceptionally(new IllegalStateException("MtlsNodeControlServer closed"));
        }
        commandWaiters.clear();
        ExecutorService exec = this.executor;
        this.executor = null;
        if (exec != null) {
            exec.close();
        }
    }

    private void acceptLoop(SSLServerSocket ss, ExecutorService exec) {
        while (running.get() && !ss.isClosed()) {
            try {
                SSLSocket clientSocket = (SSLSocket) ss.accept();
                exec.submit(() -> handleConnection(clientSocket));
            } catch (IOException ex) {
                if (!running.get() || ss.isClosed()) {
                    break;
                }
            }
        }
    }

    private void handleConnection(SSLSocket socket) {
        String authenticatedNodeId = null;
        NodeConnection conn = null;
        try {
            socket.setEnabledProtocols(new String[]{TLS_PROTOCOL});
            socket.setNeedClientAuth(true);
            socket.startHandshake();

            SSLSession session = socket.getSession();
            if (!TLS_PROTOCOL.equals(session.getProtocol())) {
                session.invalidate();
                closeQuietly(socket);
                return;
            }

            Certificate[] peerCerts = session.getPeerCertificates();
            if (peerCerts == null || peerCerts.length == 0 || !(peerCerts[0] instanceof X509Certificate leafCert)) {
                session.invalidate();
                closeQuietly(socket);
                return;
            }

            authenticatedNodeId = extractAuthenticatedNodeId(leafCert);
            String serialHex = ClusterCertificateAuthority.formatSerialHex(leafCert.getSerialNumber());
            boolean nodeRevokedInManager = nodeManager.getNode(authenticatedNodeId)
                    .map(NodeView::certificateRevoked)
                    .orElse(false);

            if (authenticatedNodeId == null
                    || authenticatedNodeId.isBlank()
                    || enrollmentService.isCertificateRevoked(serialHex)
                    || enrollmentService.isNodeRevoked(authenticatedNodeId)
                    || nodeRevokedInManager) {
                session.invalidate();
                closeQuietly(socket);
                return;
            }

            conn = new NodeConnection(authenticatedNodeId, serialHex, socket, session);
            NodeConnection previous = connections.put(authenticatedNodeId, conn);
            if (previous != null && previous != conn) {
                previous.close();
            }

            InputStream in = socket.getInputStream();
            while (running.get() && !conn.isClosed()) {
                String json = readFrame(in);
                if (json == null) {
                    break;
                }
                boolean keepOpen = dispatchInboundMessage(conn, json);
                if (!keepOpen) {
                    break;
                }
            }
        } catch (IOException | RuntimeException ignored) {
            if (conn == null) {
                invalidateQuietly(socket);
            }
        } finally {
            if (conn != null) {
                if (connections.remove(authenticatedNodeId, conn)) {
                    nodeDataEndpoints.remove(authenticatedNodeId);
                    failPendingWaitersForNode(authenticatedNodeId, "Node stream closed: " + authenticatedNodeId);
                    notifyNodeStateListeners(authenticatedNodeId);
                }
                conn.close();
            } else {
                closeQuietly(socket);
            }
        }
    }

    private boolean dispatchInboundMessage(NodeConnection conn, String json) throws IOException {
        Map<String, Object> root = requireJsonObject(json);
        String type = requireString(root, "type");
        return switch (type) {
            case "Register" -> {
                handleRegister(conn, root);
                yield true;
            }
            case "Heartbeat" -> {
                handleHeartbeat(conn, root);
                yield true;
            }
            case "CommandResult" -> {
                handleCommandResult(conn, root);
                yield true;
            }
            case "StageFailure" -> {
                handleStageFailure(conn, root);
                yield true;
            }
            case "TokenEvent" -> {
                handleTokenEvent(conn, root);
                yield true;
            }
            case "RenewCertificate" -> {
                handleRenewCertificate(conn, root);
                yield true;
            }
            case "ProbeResult" -> {
                handleProbeResult(conn, root);
                yield true;
            }
            case "Leaving" -> {
                handleLeaving(conn);
                yield false;
            }
            default -> throw new IllegalArgumentException("Unsupported message type: " + type);
        };
    }

    private void handleRegister(NodeConnection conn, Map<String, Object> root) throws IOException {
        NodeCapabilities caps = parseCapabilities(optionalObject(root, "capabilities"));
        if (caps == null) {
            caps = parseTopLevelCapabilities(root);
        }
        ProtocolVersions versions = parseProtocolVersions(optionalObject(root, "protocolVersions"));
        List<CachedArtifact> artifacts = parseCachedArtifacts(root.get("cachedArtifacts"));

        String nodeName = firstNonBlank(
                optionalString(root, "nodeName"),
                optionalString(root, "name"),
                conn.nodeId);
        String platform = firstNonBlank(
                optionalString(root, "platform"),
                caps != null ? caps.os() : null,
                "unknown");

        String remoteHost = conn.socket.getInetAddress() != null
                ? conn.socket.getInetAddress().getHostAddress()
                : null;
        String dataHost = firstNonBlank(
                optionalString(root, "dataAdvertiseHost"),
                optionalString(root, "dataHost"),
                remoteHost);
        int dataPort = optionalInt(root, "dataPort", 0);
        if (dataPort < 0 || dataPort > 65535) {
            throw new IllegalArgumentException("Field 'dataPort' must be in [0, 65535]");
        }
        if (dataHost != null && !dataHost.isBlank()) {
            PeerEndpoint endpoint = new PeerEndpoint(dataHost.trim(), dataPort);
            conn.dataHost = endpoint.host();
            conn.dataPort = endpoint.port();
            nodeDataEndpoints.put(conn.nodeId, endpoint);
        }

        nodeManager.registerNode(conn.nodeId, nodeName, platform, caps, versions, artifacts);

        JsonWriter reply = new JsonWriter();
        reply.beginObject()
                .field("type", "Registered")
                .field("nodeId", conn.nodeId)
                .field("heartbeatMs", DEFAULT_HEARTBEAT_MS)
                .field("leaseMs", DEFAULT_LEASE_MS)
                .endObject();
        conn.sendFrame(reply.toString());
        notifyNodeStateListeners(conn.nodeId);
    }

    private void handleHeartbeat(NodeConnection conn, Map<String, Object> root) {
        long seq = optionalLong(root, "seq", 0L);
        ResourceSnapshot resources = parseResources(optionalObject(root, "resources"));
        Object rawWorkers = root.containsKey("workers") ? root.get("workers") : root.get("workerStatus");
        List<WorkerStatus> workers = parseWorkerStatuses(rawWorkers);
        nodeManager.recordHeartbeat(conn.nodeId, seq, resources, workers);
        notifyNodeStateListeners(conn.nodeId);
    }

    private void handleCommandResult(NodeConnection conn, Map<String, Object> root) {
        String commandId = optionalString(root, "commandId");
        String commandType = firstNonBlank(
                optionalString(root, "commandType"),
                optionalString(root, "command"),
                optionalString(root, "action"));
        String pipelineId = optionalString(root, "pipelineId");
        long generation = firstPresentLong(root, "generation", "pipelineGenerationId", 0L);
        int stageIndex = optionalInt(root, "stageIndex", 0);
        String sessionId = optionalString(root, "sessionId");
        String phase = optionalString(root, "phase");
        boolean success = parseCommandSuccess(root);
        String errorMessage = parseCommandError(root);

        boolean isAllocateSession = "ALLOCATE_SESSION".equalsIgnoreCase(commandType)
                || (commandType == null && ((sessionId != null && !sessionId.isBlank()) || (phase != null && !phase.isBlank())));
        boolean isLoadShard = "LOAD_SHARD".equalsIgnoreCase(commandType)
                || "ASSIGN_PIPELINE".equalsIgnoreCase(commandType)
                || "ACTIVATE_PIPELINE".equalsIgnoreCase(commandType)
                || (commandType == null && !isAllocateSession && pipelineId != null && !pipelineId.isBlank());
        AllocatePhase allocPhase = (phase != null && !phase.isBlank())
                ? parseAllocatePhase(phase)
                : (isAllocateSession ? AllocatePhase.PREPARE : null);

        if (pipelineLifecycleManager != null) {
            if (isAllocateSession && sessionId != null && !sessionId.isBlank()) {
                if (!success || allocPhase == AllocatePhase.ABORT) {
                    pipelineLifecycleManager.abortSession(sessionId);
                } else if (allocPhase == AllocatePhase.PREPARE) {
                    try {
                        pipelineLifecycleManager.ackPrepare(sessionId, stageIndex, generation);
                    } catch (NoSuchElementException | IllegalArgumentException | IllegalStateException ignored) {
                        // Stale or unknown session allocation is ignored on the stream.
                    }
                } else if (allocPhase == AllocatePhase.COMMIT) {
                    try {
                        if (root.containsKey("sequenceId") && root.get("sequenceId") != null) {
                            long sequenceId = requireLong(root, "sequenceId");
                            pipelineLifecycleManager.commitSession(sessionId, sequenceId);
                        } else {
                            pipelineLifecycleManager.commitSession(sessionId);
                        }
                    } catch (NoSuchElementException | IllegalArgumentException | IllegalStateException ignored) {
                        // Stale, expired, or already-committed session is ignored.
                    }
                }
            } else if (isLoadShard && pipelineId != null && !pipelineId.isBlank()) {
                if (success) {
                    try {
                        pipelineLifecycleManager.markStageActivated(pipelineId, stageIndex, generation);
                    } catch (NoSuchElementException | IllegalArgumentException | IllegalStateException ignored) {
                        // Ignore unknown/already-failed/out-of-state stage acks.
                    }
                } else {
                    String reason = firstNonBlank(errorMessage,
                            commandId != null ? "command_failed:" + commandId : "load_shard_failed");
                    failPipelineIfActiveAtGeneration(pipelineId, generation, reason);
                }
            }
        }

        CommandResultEvent event = new CommandResultEvent(
                conn.nodeId,
                commandId,
                commandType,
                pipelineId,
                generation,
                stageIndex,
                sessionId,
                allocPhase,
                success,
                errorMessage);

        if (commandId != null && !commandId.isBlank()) {
            CompletableFuture<CommandResultEvent> specificWaiter =
                    commandWaiters.remove(waiterKey(conn.nodeId, commandId));
            if (specificWaiter != null) {
                specificWaiter.complete(event);
            }
            CompletableFuture<CommandResultEvent> wildcardWaiter =
                    commandWaiters.remove(waiterKey("*", commandId));
            if (wildcardWaiter != null) {
                wildcardWaiter.complete(event);
            }
        }
        for (CommandResultListener listener : commandResultListeners) {
            try {
                listener.onCommandResult(event);
            } catch (RuntimeException ignored) {
                // Listener failures must not break inbound mTLS stream processing.
            }
        }
    }

    private void handleStageFailure(NodeConnection conn, Map<String, Object> root) {
        String pipelineId = optionalString(root, "pipelineId");
        long generation = firstPresentLong(root, "generation", "pipelineGenerationId", 0L);
        int stageIndex = optionalInt(root, "stageIndex", -1);
        String workerId = optionalString(root, "workerId");
        String reason = firstNonBlank(optionalString(root, "reason"), "stage_failure");
        int exitCode = optionalInt(root, "exitCode", -1);
        boolean quarantined = optionalBoolean(root, "quarantined", false);
        List<String> affectedSessionIds = optionalStringList(root, "affectedSessionIds");

        String effectiveWorkerId = workerId;
        if ((effectiveWorkerId == null || effectiveWorkerId.isBlank())
                && pipelineLifecycleManager != null
                && pipelineId != null
                && !pipelineId.isBlank()) {
            Optional<PipelineRecord> pipeOpt = pipelineLifecycleManager.getPipeline(pipelineId);
            if (pipeOpt.isPresent()) {
                for (StageSpec stage : pipeOpt.get().stages()) {
                    if (stage.stageIndex() == stageIndex) {
                        effectiveWorkerId = stage.workerId();
                        break;
                    }
                }
            }
        }
        if (effectiveWorkerId == null || effectiveWorkerId.isBlank()) {
            effectiveWorkerId = conn.nodeId;
        }

        if (pipelineLifecycleManager != null && pipelineId != null && !pipelineId.isBlank()) {
            String fullReason = reason + " (stage=" + stageIndex + ", exitCode=" + exitCode + ")";
            failPipelineIfActiveAtGeneration(pipelineId, generation, fullReason);
        }

        if (quarantined) {
            Optional<NodeView> nodeOpt = nodeManager.getNode(conn.nodeId);
            if (nodeOpt.isPresent()) {
                NodeView view = nodeOpt.get();
                if (!view.certificateRevoked() && view.state() != NodeState.OFFLINE) {
                    WorkerStatus qStatus = new WorkerStatus(
                            effectiveWorkerId,
                            pipelineId,
                            Math.max(0L, generation),
                            affectedSessionIds.size(),
                            0,
                            0L,
                            0,
                            true);
                    nodeManager.recordHeartbeat(
                            conn.nodeId,
                            Math.max(0L, view.lastHeartbeatSeq()),
                            null,
                            List.of(qStatus));
                }
            }
        }

        if (jobOrchestrator != null) {
            try {
                jobOrchestrator.reportWorkerFailure(effectiveWorkerId, reason);
            } catch (NoSuchElementException ignored) {
                // Worker may not have an active JobOrchestrator entry if this node only hosts v2 pipelines.
            }
        }
    }

    private void handleTokenEvent(NodeConnection conn, Map<String, Object> root) throws IOException {
        String sessionId = requireString(root, "sessionId");
        String turnId = requireString(root, "turnId");
        long generation = firstPresentLong(root, "generation", "pipelineGenerationId", 0L);
        long tokenIndex = requireLong(root, "tokenIndex");
        int tokenId = requireInt(root, "tokenId");
        FinishReason finishReason = parseFinishReason(optionalString(root, "finishReason"));

        long committedThroughIndex = 0L;
        boolean shouldForward = true;
        if (tokenCommitManager != null) {
            CommitResult res = tokenCommitManager.onTokenEvent(
                    sessionId,
                    turnId,
                    generation,
                    tokenIndex,
                    tokenId,
                    finishReason);
            committedThroughIndex = res.ackTokenIndex();
            shouldForward = res.action() == CommitAction.COMMITTED_ACK;
        }

        TokenEventConsumer consumer = this.tokenEventConsumer;
        if (shouldForward && consumer != null) {
            int sequencePos = root.containsKey("sequencePos") && root.get("sequencePos") != null
                    ? optionalInt(root, "sequencePos", 0)
                    : (int) Math.max(0L, tokenIndex - 1L);
            boolean isFinal = root.containsKey("isFinal") && root.get("isFinal") != null
                    ? optionalBoolean(root, "isFinal", false)
                    : finishReason != FinishReason.UNSPECIFIED;
            String textChunk = root.containsKey("textChunk")
                    ? optionalString(root, "textChunk")
                    : optionalString(root, "text");
            try {
                consumer.onTokenEvent(new RemoteTokenEvent(
                        conn.nodeId,
                        sessionId,
                        turnId,
                        generation,
                        tokenIndex,
                        tokenId,
                        sequencePos,
                        isFinal,
                        finishReason,
                        textChunk));
            } catch (RuntimeException ignored) {
                // Consumer failures must not prevent TokenAck delivery.
            }
        }

        JsonWriter ack = new JsonWriter();
        ack.beginObject()
                .field("type", "TokenAck")
                .field("sessionId", sessionId)
                .field("generation", generation)
                .field("committedThroughIndex", committedThroughIndex)
                .endObject();
        conn.sendFrame(ack.toString());
    }

    private void handleLeaving(NodeConnection conn) {
        Optional<NodeView> existing = nodeManager.getNode(conn.nodeId);
        if (existing.isPresent()) {
            NodeView view = existing.get();
            if (!view.certificateRevoked() && view.state() != NodeState.OFFLINE) {
                nodeManager.enrollNode(conn.nodeId, view.nodeName(), view.platform());
            }
        }
        notifyNodeStateListeners(conn.nodeId);
    }

    private void handleRenewCertificate(NodeConnection conn, Map<String, Object> root) throws IOException {
        String commandId = optionalString(root, "commandId");
        String claimedNodeId = optionalString(root, "nodeId");
        if (claimedNodeId != null && !claimedNodeId.isBlank() && !conn.nodeId.equals(claimedNodeId)) {
            sendRenewError(conn, commandId, ErrorCode.PERMISSION_DENIED,
                    "nodeId in RenewCertificate does not match authenticated mTLS identity");
            return;
        }

        String currentSerial = conn.certSerialHex;
        boolean revokedInManager = nodeManager.getNode(conn.nodeId)
                .map(NodeView::certificateRevoked)
                .orElse(false);
        if (revokedInManager
                || enrollmentService.isNodeRevoked(conn.nodeId)
                || enrollmentService.isCertificateRevoked(currentSerial)) {
            sendRenewError(conn, commandId, ErrorCode.PERMISSION_DENIED,
                    "Node or certificate is revoked");
            return;
        }

        String csrPem;
        try {
            csrPem = optionalString(root, "csrPem");
        } catch (IllegalArgumentException ex) {
            sendRenewError(conn, commandId, ErrorCode.INVALID_CSR, ex.getMessage());
            return;
        }
        if (csrPem == null || csrPem.isBlank()) {
            sendRenewError(conn, commandId, ErrorCode.INVALID_CSR, "Missing csrPem");
            return;
        }

        RenewResult renewed;
        try {
            renewed = enrollmentService.renewCertificate(conn.nodeId, currentSerial, csrPem);
        } catch (EnrollmentException ex) {
            sendRenewError(conn, commandId, ex.errorCode(), ex.getMessage());
            return;
        }

        enrollmentService.revokeCertificate(currentSerial);
        trackedRevokedSerials.add(currentSerial);
        if (nodeManager.getNode(conn.nodeId).isPresent()) {
            nodeManager.rotateNodeCertificate(conn.nodeId, renewed.serial(), renewed.clientCertPem());
        }
        conn.certSerialHex = renewed.serial();

        JsonWriter reply = new JsonWriter();
        reply.beginObject()
                .field("type", "CertificateRenewed")
                .field("success", true)
                .field("nodeId", conn.nodeId)
                .field("serial", renewed.serial())
                .field("previousSerial", currentSerial)
                .field("certificatePem", renewed.clientCertPem())
                .field("caCertificatePem", renewed.caCertPem())
                .field("expiresAtUtc", renewed.notAfter().toString());
        if (commandId != null && !commandId.isBlank()) {
            reply.field("commandId", commandId);
        }
        reply.endObject();
        conn.sendFrame(reply.toString());

        broadcastCurrentRevocationListExcluding(conn.nodeId);
    }

    private static void sendRenewError(
            NodeConnection conn,
            String commandId,
            ErrorCode errorCode,
            String errorMessage
    ) throws IOException {
        JsonWriter reply = new JsonWriter();
        reply.beginObject()
                .field("type", "CertificateRenewed")
                .field("success", false)
                .field("nodeId", conn.nodeId)
                .field("errorCode", errorCode.name())
                .fieldNullable("errorMessage", errorMessage);
        if (commandId != null && !commandId.isBlank()) {
            reply.field("commandId", commandId);
        }
        reply.endObject();
        conn.sendFrame(reply.toString());
    }

    private void handleProbeResult(NodeConnection conn, Map<String, Object> root) {
        String targetNodeId = requireString(root, "targetNodeId");
        double rttMs = requireDouble(root, "rttMs");
        double bandwidthMbps = requireDouble(root, "bandwidthMbps");
        double packetLossPct = optionalDouble(root, "packetLossPct", 0.0);
        Instant measuredAtUtc = Instant.now();
        String rawMeasured = optionalString(root, "measuredAtUtc");
        if (rawMeasured != null && !rawMeasured.isBlank()) {
            try {
                measuredAtUtc = Instant.parse(rawMeasured.trim());
            } catch (DateTimeParseException ex) {
                throw new IllegalArgumentException("Invalid measuredAtUtc timestamp: " + rawMeasured);
            }
        }
        nodeManager.recordLinkProbe(new LinkProbeMetric(
                conn.nodeId,
                targetNodeId,
                rttMs,
                bandwidthMbps,
                packetLossPct,
                measuredAtUtc));
    }

    private int broadcastCurrentRevocationListExcluding(String excludeNodeId) {
        Set<String> serials = new TreeSet<>(enrollmentService.revokedSerials());
        serials.addAll(trackedRevokedSerials);

        Set<String> nodeIds = new TreeSet<>(trackedRevokedNodeIds);
        for (NodeView view : nodeManager.listNodes()) {
            if (view.certificateRevoked() || enrollmentService.isNodeRevoked(view.nodeId())) {
                nodeIds.add(view.nodeId());
            }
        }

        String payload = buildRevocationListJson(serials, nodeIds);
        int sent = 0;
        for (NodeConnection conn : new ArrayList<>(connections.values())) {
            if (excludeNodeId != null && excludeNodeId.equals(conn.nodeId)) {
                continue;
            }
            if (!conn.isClosed() && sendCommand(conn.nodeId, payload)) {
                sent++;
            }
        }
        return sent;
    }

    private static String buildRevocationListJson(
            Collection<String> revokedSerials,
            Collection<String> revokedNodeIds
    ) {
        JsonWriter serialsArr = new JsonWriter();
        serialsArr.beginArray();
        if (revokedSerials != null) {
            for (String s : new TreeSet<>(filterNonBlank(revokedSerials))) {
                serialsArr.stringValue(s);
            }
        }
        serialsArr.endArray();

        JsonWriter nodesArr = new JsonWriter();
        nodesArr.beginArray();
        if (revokedNodeIds != null) {
            for (String id : new TreeSet<>(filterNonBlank(revokedNodeIds))) {
                nodesArr.stringValue(id);
            }
        }
        nodesArr.endArray();

        JsonWriter w = new JsonWriter();
        w.beginObject()
                .field("type", "RevocationList")
                .fieldRaw("revokedSerials", serialsArr.toString())
                .fieldRaw("revokedNodeIds", nodesArr.toString())
                .endObject();
        return w.toString();
    }

    private static List<String> filterNonBlank(Collection<String> items) {
        List<String> out = new ArrayList<>();
        for (String item : items) {
            if (item != null && !item.isBlank()) {
                out.add(item);
            }
        }
        return out;
    }

    private void failPipelineIfActiveAtGeneration(String pipelineId, long generation, String reason) {
        Optional<PipelineRecord> pipeOpt = pipelineLifecycleManager.getPipeline(pipelineId);
        if (pipeOpt.isEmpty()) {
            return;
        }
        PipelineRecord record = pipeOpt.get();
        if (generation > 0L && !pipelineLifecycleManager.acceptForGeneration(pipelineId, generation)) {
            return;
        }
        if (record.state() == PipelineState.LOADING || record.state() == PipelineState.ACTIVE) {
            try {
                pipelineLifecycleManager.failPipeline(pipelineId, reason);
            } catch (IllegalStateException ignored) {
                // Concurrent transition already moved pipeline out of LOADING/ACTIVE.
            }
        }
    }

    private SSLContext buildServerSslContext() {
        try {
            char[] emptyPass = new char[0];
            KeyStore identityStore = KeyStore.getInstance("PKCS12");
            identityStore.load(null, emptyPass);
            identityStore.setKeyEntry(
                    "identity",
                    serverKey.getPrivate(),
                    emptyPass,
                    new Certificate[]{serverCert, ca.caCertificate()});

            KeyManagerFactory kmf = KeyManagerFactory.getInstance(KeyManagerFactory.getDefaultAlgorithm());
            kmf.init(identityStore, emptyPass);

            KeyStore trustStore = KeyStore.getInstance("PKCS12");
            trustStore.load(null, emptyPass);
            trustStore.setCertificateEntry("cluster-ca", ca.caCertificate());

            TrustManagerFactory tmf = TrustManagerFactory.getInstance(TrustManagerFactory.getDefaultAlgorithm());
            tmf.init(trustStore);

            X509TrustManager delegate = findX509TrustManager(tmf.getTrustManagers());
            X509ExtendedTrustManager trustManager = new RevocationCheckingTrustManager(delegate);

            SSLContext ctx = SSLContext.getInstance(TLS_PROTOCOL);
            ctx.init(kmf.getKeyManagers(), new TrustManager[]{trustManager}, new SecureRandom());
            return ctx;
        } catch (GeneralSecurityException | IOException ex) {
            throw new IllegalStateException("Failed to build TLS 1.3 server SSLContext", ex);
        }
    }

    private String extractAuthenticatedNodeId(X509Certificate cert) {
        if (cert == null) {
            return null;
        }
        if (expectedClusterId == null) {
            return ClusterCertificateAuthority.extractSpiffeNodeId(cert);
        }
        try {
            Collection<List<?>> sans = cert.getSubjectAlternativeNames();
            if (sans == null) {
                return null;
            }
            String expectedPrefix = SPIFFE_PREFIX + expectedClusterId + SPIFFE_NODE_MARKER;
            for (List<?> entry : sans) {
                if (entry.size() >= 2 && Integer.valueOf(6).equals(entry.get(0)) && entry.get(1) instanceof String uri) {
                    if (uri.startsWith(expectedPrefix)) {
                        String nodeId = uri.substring(expectedPrefix.length());
                        if (!nodeId.isEmpty() && nodeId.indexOf('/') < 0) {
                            return nodeId;
                        }
                    }
                }
            }
            return null;
        } catch (GeneralSecurityException ex) {
            return null;
        }
    }

    private static X509TrustManager findX509TrustManager(TrustManager[] managers) {
        for (TrustManager tm : managers) {
            if (tm instanceof X509TrustManager x509) {
                return x509;
            }
        }
        throw new IllegalStateException("No X509TrustManager available");
    }

    private final class RevocationCheckingTrustManager extends X509ExtendedTrustManager {
        private final X509TrustManager delegate;

        RevocationCheckingTrustManager(X509TrustManager delegate) {
            this.delegate = delegate;
        }

        @Override
        public void checkClientTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            delegate.checkClientTrusted(chain, authType);
            verifyClientChain(chain);
        }

        @Override
        public void checkServerTrusted(X509Certificate[] chain, String authType) throws CertificateException {
            delegate.checkServerTrusted(chain, authType);
            verifyChainNotRevoked(chain);
        }

        @Override
        public void checkClientTrusted(X509Certificate[] chain, String authType, Socket socket) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkClientTrusted(chain, authType, socket);
            } else {
                delegate.checkClientTrusted(chain, authType);
            }
            verifyClientChain(chain);
        }

        @Override
        public void checkServerTrusted(X509Certificate[] chain, String authType, Socket socket) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkServerTrusted(chain, authType, socket);
            } else {
                delegate.checkServerTrusted(chain, authType);
            }
            verifyChainNotRevoked(chain);
        }

        @Override
        public void checkClientTrusted(X509Certificate[] chain, String authType, SSLEngine engine) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkClientTrusted(chain, authType, engine);
            } else {
                delegate.checkClientTrusted(chain, authType);
            }
            verifyClientChain(chain);
        }

        @Override
        public void checkServerTrusted(X509Certificate[] chain, String authType, SSLEngine engine) throws CertificateException {
            if (delegate instanceof X509ExtendedTrustManager ext) {
                ext.checkServerTrusted(chain, authType, engine);
            } else {
                delegate.checkServerTrusted(chain, authType);
            }
            verifyChainNotRevoked(chain);
        }

        @Override
        public X509Certificate[] getAcceptedIssuers() {
            return delegate.getAcceptedIssuers();
        }

        private void verifyChainNotRevoked(X509Certificate[] chain) throws CertificateException {
            if (chain == null || chain.length == 0) {
                throw new CertificateException("Empty certificate chain");
            }
            for (X509Certificate cert : chain) {
                String serialHex = ClusterCertificateAuthority.formatSerialHex(cert.getSerialNumber());
                if (enrollmentService.isCertificateRevoked(serialHex)) {
                    throw new CertificateException("Certificate serial is revoked: " + serialHex);
                }
            }
        }

        private void verifyClientChain(X509Certificate[] chain) throws CertificateException {
            verifyChainNotRevoked(chain);
            String nodeId = extractAuthenticatedNodeId(chain[0]);
            if (nodeId == null || nodeId.isBlank()) {
                throw new CertificateException("Client certificate missing matching SPIFFE node SAN");
            }
            if (enrollmentService.isNodeRevoked(nodeId)) {
                throw new CertificateException("Node is revoked: " + nodeId);
            }
            boolean managerRevoked = nodeManager.getNode(nodeId)
                    .map(NodeView::certificateRevoked)
                    .orElse(false);
            if (managerRevoked) {
                throw new CertificateException("Node is marked revoked in NodeManager: " + nodeId);
            }
        }
    }

    private static final class NodeConnection {
        final String nodeId;
        volatile String certSerialHex;
        volatile String dataHost;
        volatile int dataPort;
        final SSLSocket socket;
        final SSLSession session;
        final OutputStream out;
        final Object writeLock = new Object();
        final AtomicBoolean closed = new AtomicBoolean(false);

        NodeConnection(String nodeId, String certSerialHex, SSLSocket socket, SSLSession session) throws IOException {
            this.nodeId = nodeId;
            this.certSerialHex = certSerialHex;
            this.socket = socket;
            this.session = session;
            this.out = socket.getOutputStream();
        }

        boolean isClosed() {
            return closed.get() || socket.isClosed();
        }

        void sendFrame(String jsonPayload) throws IOException {
            byte[] payload = jsonPayload.getBytes(StandardCharsets.UTF_8);
            if (payload.length == 0 || payload.length > MAX_FRAME_BYTES) {
                throw new IllegalArgumentException("Frame length out of bounds: " + payload.length);
            }
            int len = payload.length;
            byte[] header = new byte[]{
                    (byte) (len & 0xFF),
                    (byte) ((len >>> 8) & 0xFF),
                    (byte) ((len >>> 16) & 0xFF),
                    (byte) ((len >>> 24) & 0xFF)
            };
            synchronized (writeLock) {
                if (isClosed()) {
                    throw new IOException("Connection closed for node " + nodeId);
                }
                out.write(header);
                out.write(payload);
                out.flush();
            }
        }

        void close() {
            if (!closed.compareAndSet(false, true)) {
                return;
            }
            try {
                session.invalidate();
            } catch (RuntimeException ignored) {
                // Best-effort session invalidation.
            }
            closeQuietly(socket);
        }
    }

    /** Reads one 4-byte LE uint32 length-prefixed UTF-8 JSON frame; returns {@code null} on clean EOF. */
    private static String readFrame(InputStream in) throws IOException {
        byte[] header = new byte[4];
        int firstByte = in.read();
        if (firstByte < 0) {
            return null;
        }
        header[0] = (byte) firstByte;
        readFully(in, header, 1, 3);

        long length = (header[0] & 0xFFL)
                | ((header[1] & 0xFFL) << 8)
                | ((header[2] & 0xFFL) << 16)
                | ((header[3] & 0xFFL) << 24);
        if (length <= 0L || length > MAX_FRAME_BYTES) {
            throw new IOException("Invalid control frame length: " + length);
        }
        byte[] payload = new byte[(int) length];
        readFully(in, payload, 0, payload.length);
        return new String(payload, StandardCharsets.UTF_8);
    }

    private static void readFully(InputStream in, byte[] buf, int off, int len) throws IOException {
        int remaining = len;
        int offset = off;
        while (remaining > 0) {
            int n = in.read(buf, offset, remaining);
            if (n < 0) {
                throw new EOFException("Unexpected EOF while reading framed control message");
            }
            offset += n;
            remaining -= n;
        }
    }

    private static NodeCapabilities parseTopLevelCapabilities(Map<String, Object> root) {
        boolean hasAny = root.containsKey("cpuCores")
                || root.containsKey("ramTotalBytes")
                || root.containsKey("vramTotalBytes")
                || root.containsKey("computeBackend")
                || root.containsKey("maxConcurrentSessions");
        if (!hasAny) {
            return null;
        }
        long ramTotal = optionalLong(root, "ramTotalBytes", 0L);
        long vramTotal = optionalLong(root, "vramTotalBytes", 0L);
        return new NodeCapabilities(
                optionalString(root, "platform"),
                null,
                optionalInt(root, "cpuCores", 0),
                ramTotal,
                ramTotal,
                null,
                null,
                optionalString(root, "computeBackend"),
                vramTotal,
                vramTotal,
                0L,
                0L,
                0L,
                List.of(),
                optionalInt(root, "maxConcurrentSessions", 0));
    }

    private static NodeCapabilities parseCapabilities(Map<String, Object> m) {
        if (m == null) {
            return null;
        }
        return new NodeCapabilities(
                optionalString(m, "os"),
                optionalString(m, "arch"),
                optionalInt(m, "cpuCores", 0),
                optionalLong(m, "ramTotalBytes", 0L),
                optionalLong(m, "ramAvailableBytes", 0L),
                optionalString(m, "gpuName"),
                optionalString(m, "gpuVendor"),
                optionalString(m, "computeBackend"),
                optionalLong(m, "vramTotalBytes", 0L),
                optionalLong(m, "vramAvailableBytes", 0L),
                optionalLong(m, "networkBandwidthBps", 0L),
                optionalLong(m, "diskCacheTotalBytes", 0L),
                optionalLong(m, "diskCacheAvailableBytes", 0L),
                optionalStringList(m, "supportedDataTypes"),
                optionalInt(m, "maxConcurrentSessions", 0));
    }

    private static ProtocolVersions parseProtocolVersions(Map<String, Object> m) {
        if (m == null) {
            return null;
        }
        return new ProtocolVersions(
                optionalString(m, "daemonVersion"),
                optionalString(m, "engineVersion"),
                optionalString(m, "llamaCppCommit"),
                optionalInt(m, "ipcVersion", 0),
                optionalInt(m, "controlVersion", 0),
                optionalInt(m, "gpmsVersion", 0));
    }

    private static List<CachedArtifact> parseCachedArtifacts(Object raw) {
        if (raw == null) {
            return List.of();
        }
        if (!(raw instanceof List<?> list)) {
            throw new IllegalArgumentException("Field 'cachedArtifacts' must be an array");
        }
        List<CachedArtifact> artifacts = new ArrayList<>(list.size());
        for (Object item : list) {
            Map<String, Object> obj = asJsonObject(item, "cachedArtifacts[]");
            artifacts.add(new CachedArtifact(
                    requireString(obj, "modelId"),
                    optionalString(obj, "modelVersion"),
                    optionalString(obj, "manifestSha256"),
                    optionalBoolean(obj, "hasGlobalTensors", false),
                    optionalIntList(obj, "cachedLayers"),
                    optionalLong(obj, "cacheBytesUsed", 0L)));
        }
        return artifacts;
    }

    private static ResourceSnapshot parseResources(Map<String, Object> m) {
        if (m == null) {
            return null;
        }
        return new ResourceSnapshot(
                optionalDouble(m, "cpuUtilizationPct", 0.0),
                optionalLong(m, "ramUsedBytes", 0L),
                optionalDouble(m, "gpuUtilizationPct", 0.0),
                optionalLong(m, "vramUsedBytes", 0L),
                optionalDouble(m, "gpuTemperatureC", 0.0),
                optionalLong(m, "networkTxBps", 0L),
                optionalLong(m, "networkRxBps", 0L));
    }

    private static List<WorkerStatus> parseWorkerStatuses(Object raw) {
        if (raw == null) {
            return List.of();
        }
        if (!(raw instanceof List<?> list)) {
            throw new IllegalArgumentException("Field 'workers' must be an array");
        }
        List<WorkerStatus> workers = new ArrayList<>(list.size());
        for (Object item : list) {
            Map<String, Object> obj = asJsonObject(item, "workers[]");
            long genId = firstPresentLong(obj, "pipelineGenerationId", "generation", 0L);
            workers.add(new WorkerStatus(
                    requireString(obj, "workerId"),
                    optionalString(obj, "pipelineId"),
                    genId,
                    optionalInt(obj, "activeSessions", 0),
                    optionalInt(obj, "queueDepth", 0),
                    optionalLong(obj, "kvUsedBytes", 0L),
                    optionalInt(obj, "restartCount", 0),
                    optionalBoolean(obj, "quarantined", false)));
        }
        return workers;
    }

    private static boolean parseCommandSuccess(Map<String, Object> root) {
        if (root.containsKey("success") && root.get("success") != null) {
            return optionalBoolean(root, "success", false);
        }
        String status = optionalString(root, "status");
        if (status != null) {
            String upper = status.toUpperCase(Locale.ROOT);
            return "SUCCEEDED".equals(upper) || "COMMAND_STATUS_SUCCEEDED".equals(upper) || "OK".equals(upper);
        }
        return false;
    }

    private static String parseCommandError(Map<String, Object> root) {
        String msg = optionalString(root, "errorMessage");
        if (msg != null && !msg.isBlank()) {
            return msg;
        }
        Map<String, Object> err = optionalObject(root, "error");
        if (err != null) {
            return optionalString(err, "message");
        }
        return null;
    }

    private static AllocatePhase parseAllocatePhase(String raw) {
        if (raw == null || raw.isBlank()) {
            return AllocatePhase.PREPARE;
        }
        String norm = raw.trim().toUpperCase(Locale.ROOT);
        if (norm.startsWith("ALLOCATE_PHASE_")) {
            norm = norm.substring("ALLOCATE_PHASE_".length());
        }
        return AllocatePhase.valueOf(norm);
    }

    private static FinishReason parseFinishReason(String raw) {
        if (raw == null || raw.isBlank()) {
            return FinishReason.UNSPECIFIED;
        }
        String norm = raw.trim().toUpperCase(Locale.ROOT);
        if (norm.startsWith("FINISH_REASON_")) {
            norm = norm.substring("FINISH_REASON_".length());
        }
        return switch (norm) {
            case "NONE", "UNSPECIFIED" -> FinishReason.UNSPECIFIED;
            case "STOP_EOS", "EOS_TOKEN" -> FinishReason.EOS_TOKEN;
            case "STOP_MAX_TOKENS", "MAX_TOKENS" -> FinishReason.MAX_TOKENS;
            case "STOP_SEQUENCE" -> FinishReason.STOP_SEQUENCE;
            case "CANCELLED" -> FinishReason.CANCELLED;
            case "WORKER_LOST" -> FinishReason.WORKER_LOST;
            case "ERROR" -> FinishReason.ERROR;
            default -> FinishReason.valueOf(norm);
        };
    }

    private static boolean isIpLiteral(String host) {
        if (host.indexOf(':') >= 0) {
            return true;
        }
        for (int i = 0; i < host.length(); i++) {
            char c = host.charAt(i);
            if ((c < '0' || c > '9') && c != '.') {
                return false;
            }
        }
        return true;
    }

    private static void invalidateQuietly(SSLSocket socket) {
        try {
            socket.getSession().invalidate();
        } catch (RuntimeException ignored) {
            // Best-effort cleanup.
        }
    }

    private static void closeQuietly(AutoCloseable closeable) {
        if (closeable == null) {
            return;
        }
        try {
            closeable.close();
        } catch (Exception ignored) {
            // Best-effort cleanup.
        }
    }

    private static String firstNonBlank(String... values) {
        for (String v : values) {
            if (v != null && !v.isBlank()) {
                return v;
            }
        }
        return null;
    }

    private static long firstPresentLong(Map<String, Object> map, String primary, String secondary, long fallback) {
        if (map.containsKey(primary) && map.get(primary) != null) {
            return requireLong(map, primary);
        }
        if (map.containsKey(secondary) && map.get(secondary) != null) {
            return requireLong(map, secondary);
        }
        return fallback;
    }

    private static String waiterKey(String nodeId, String commandId) {
        return nodeId + "\0" + commandId;
    }

    private void failPendingWaitersForNode(String nodeId, String reason) {
        String prefix = nodeId + "\0";
        for (Map.Entry<String, CompletableFuture<CommandResultEvent>> entry : commandWaiters.entrySet()) {
            if (entry.getKey().startsWith(prefix)) {
                CompletableFuture<CommandResultEvent> removed = commandWaiters.remove(entry.getKey());
                if (removed != null) {
                    removed.completeExceptionally(new IllegalStateException(reason));
                }
            }
        }
    }

    private void notifyNodeStateListeners(String nodeId) {
        for (NodeStateListener listener : nodeStateListeners) {
            try {
                listener.onNodeUpdated(nodeId);
            } catch (RuntimeException ignored) {
                // Listener failures must not break inbound mTLS stream processing.
            }
        }
    }

    private static void requireNonBlank(String value, String field) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(field + " must not be null or blank");
        }
    }

    // -----------------------------------------------------------------------
    // JSON value extraction helpers
    // -----------------------------------------------------------------------

    @SuppressWarnings("unchecked")
    private static Map<String, Object> requireJsonObject(String raw) {
        if (raw == null || raw.isBlank()) {
            throw new IllegalArgumentException("Frame payload must be a JSON object");
        }
        Object parsed = new JsonParser(raw).parse();
        if (!(parsed instanceof Map<?, ?> map)) {
            throw new IllegalArgumentException("Expected JSON object at root");
        }
        return (Map<String, Object>) map;
    }

    @SuppressWarnings("unchecked")
    private static Map<String, Object> asJsonObject(Object value, String name) {
        if (!(value instanceof Map<?, ?> map)) {
            throw new IllegalArgumentException("Field '" + name + "' must be a JSON object");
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
        return requireInt(map, key);
    }

    private static double requireDouble(Map<String, Object> map, String key) {
        Object value = map.get(key);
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
                            sb.append(String.format(Locale.ROOT, "\\u%04x", (int) c));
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
