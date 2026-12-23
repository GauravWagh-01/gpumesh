package com.gpumesh.control;

import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Base64;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.List;
import java.util.Map;
import java.util.NoSuchElementException;
import java.util.Objects;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Authoritative v2 node lifecycle, in-memory heartbeat telemetry, and bootstrap enrollment manager (§14.2, §15.3, §17).
 *
 * <p>{@code NodeManager} is the sole writer of v2 {@link NodeState} transitions.
 * Heartbeats and resource snapshots live strictly in memory and are never persisted.</p>
 */
public final class NodeManager {

    public static final Duration DEFAULT_ENROLLMENT_TTL = Duration.ofMinutes(15);
    public static final Duration UNHEALTHY_SILENCE_THRESHOLD = Duration.ofSeconds(6);
    public static final Duration OFFLINE_SILENCE_THRESHOLD = Duration.ofSeconds(30);
    public static final int RECOVERY_HEARTBEATS_REQUIRED = 3;

    private static final int SECRET_BYTES = 32;
    private static final HexFormat LOWER_HEX = HexFormat.of();
    private static final Base64.Encoder URL_ENCODER = Base64.getUrlEncoder().withoutPadding();

    /** Persisted v2 node states per §15.3 and §17. */
    public enum NodeState {
        OFFLINE,
        READY,
        UNHEALTHY,
        DRAINING
    }

    /** Transient in-memory registration/enrollment phases per §15.3. */
    public enum TransientState {
        NONE,
        ENROLLING,
        REGISTERING
    }

    /** Hardware and runtime capabilities advertised by a node daemon at Register. */
    public record NodeCapabilities(
            String os,
            String arch,
            int cpuCores,
            long ramTotalBytes,
            long ramAvailableBytes,
            String gpuName,
            String gpuVendor,
            String computeBackend,
            long vramTotalBytes,
            long vramAvailableBytes,
            long networkBandwidthBps,
            long diskCacheTotalBytes,
            long diskCacheAvailableBytes,
            List<String> supportedDataTypes,
            int maxConcurrentSessions
    ) {
        public NodeCapabilities {
            if (cpuCores < 0) {
                throw new IllegalArgumentException("cpuCores must be >= 0");
            }
            if (ramTotalBytes < 0 || ramAvailableBytes < 0) {
                throw new IllegalArgumentException("RAM bytes must be >= 0");
            }
            if (vramTotalBytes < 0 || vramAvailableBytes < 0) {
                throw new IllegalArgumentException("VRAM bytes must be >= 0");
            }
            if (networkBandwidthBps < 0) {
                throw new IllegalArgumentException("networkBandwidthBps must be >= 0");
            }
            if (diskCacheTotalBytes < 0 || diskCacheAvailableBytes < 0) {
                throw new IllegalArgumentException("disk cache bytes must be >= 0");
            }
            if (maxConcurrentSessions < 0) {
                throw new IllegalArgumentException("maxConcurrentSessions must be >= 0");
            }
            supportedDataTypes = supportedDataTypes == null ? List.of() : List.copyOf(supportedDataTypes);
        }
    }

    /** Protocol and runtime versions reported by a node daemon at Register (§19.5). */
    public record ProtocolVersions(
            String daemonVersion,
            String engineVersion,
            String llamaCppCommit,
            int ipcVersion,
            int controlVersion,
            int gpmsVersion
    ) {
    }

    /** Cached model artifact summary reported by a node daemon at Register. */
    public record CachedArtifact(
            String modelId,
            String modelVersion,
            String manifestSha256,
            boolean hasGlobalTensors,
            List<Integer> cachedLayers,
            long cacheBytesUsed
    ) {
        public CachedArtifact {
            requireNonBlank(modelId, "modelId");
            if (cacheBytesUsed < 0) {
                throw new IllegalArgumentException("cacheBytesUsed must be >= 0");
            }
            cachedLayers = cachedLayers == null ? List.of() : List.copyOf(cachedLayers);
        }
    }

    /** Live resource utilization snapshot piggybacked on Heartbeat (in-memory only). */
    public record ResourceSnapshot(
            double cpuUtilizationPct,
            long ramUsedBytes,
            double gpuUtilizationPct,
            long vramUsedBytes,
            double gpuTemperatureC,
            long networkTxBps,
            long networkRxBps
    ) {
        public ResourceSnapshot {
            if (!Double.isFinite(cpuUtilizationPct) || cpuUtilizationPct < 0.0) {
                throw new IllegalArgumentException("cpuUtilizationPct must be finite and >= 0");
            }
            if (ramUsedBytes < 0) {
                throw new IllegalArgumentException("ramUsedBytes must be >= 0");
            }
            if (!Double.isFinite(gpuUtilizationPct) || gpuUtilizationPct < 0.0) {
                throw new IllegalArgumentException("gpuUtilizationPct must be finite and >= 0");
            }
            if (vramUsedBytes < 0) {
                throw new IllegalArgumentException("vramUsedBytes must be >= 0");
            }
            if (!Double.isFinite(gpuTemperatureC)) {
                throw new IllegalArgumentException("gpuTemperatureC must be finite");
            }
            if (networkTxBps < 0 || networkRxBps < 0) {
                throw new IllegalArgumentException("network bps must be >= 0");
            }
        }
    }

    /** Per-worker status reported inside Heartbeat. */
    public record WorkerStatus(
            String workerId,
            String pipelineId,
            long pipelineGenerationId,
            int activeSessions,
            int queueDepth,
            long kvUsedBytes,
            int restartCount,
            boolean quarantined
    ) {
        public WorkerStatus {
            requireNonBlank(workerId, "workerId");
            if (activeSessions < 0 || queueDepth < 0 || kvUsedBytes < 0 || restartCount < 0) {
                throw new IllegalArgumentException("WorkerStatus counts/bytes must be >= 0");
            }
        }
    }

    /** Directed peer link probe telemetry between two nodes (v2-M2). */
    public record LinkProbeMetric(
            String sourceNodeId,
            String targetNodeId,
            double rttMs,
            double bandwidthMbps,
            double packetLossPct,
            Instant measuredAtUtc
    ) {
        public LinkProbeMetric {
            requireNonBlank(sourceNodeId, "sourceNodeId");
            requireNonBlank(targetNodeId, "targetNodeId");
            if (!Double.isFinite(rttMs) || rttMs < 0.0) {
                throw new IllegalArgumentException("rttMs must be finite and >= 0");
            }
            if (!Double.isFinite(bandwidthMbps) || bandwidthMbps < 0.0) {
                throw new IllegalArgumentException("bandwidthMbps must be finite and >= 0");
            }
            if (!Double.isFinite(packetLossPct) || packetLossPct < 0.0 || packetLossPct > 100.0) {
                throw new IllegalArgumentException("packetLossPct must be finite and in [0, 100]");
            }
            Objects.requireNonNull(measuredAtUtc, "measuredAtUtc must not be null");
        }
    }

    private record LinkProbeKey(String sourceNodeId, String targetNodeId) {
    }

    /** Audit record for every persisted node state transition (§17). */
    public record NodeStateTransition(
            long id,
            String nodeId,
            NodeState fromState,
            NodeState toState,
            String reason,
            Instant at
    ) {
    }

    /** Immutable snapshot of a managed node's current state and in-memory telemetry. */
    public record NodeView(
            String nodeId,
            String nodeName,
            String platform,
            NodeState state,
            TransientState transientState,
            Instant enrolledAt,
            Instant stateChangedAt,
            Instant lastHeartbeat,
            long lastHeartbeatSeq,
            int consecutiveGoodHeartbeats,
            boolean certificateRevoked,
            boolean quarantined,
            int drainDeadlineSeconds,
            boolean drainForce,
            NodeCapabilities capabilities,
            ProtocolVersions protocolVersions,
            List<CachedArtifact> cachedArtifacts,
            ResourceSnapshot latestResources,
            List<WorkerStatus> workerStatuses,
            String activeCertSerial
    ) {
        public NodeView {
            cachedArtifacts = cachedArtifacts == null ? List.of() : List.copyOf(cachedArtifacts);
            workerStatuses = workerStatuses == null ? List.of() : List.copyOf(workerStatuses);
            transientState = transientState == null ? TransientState.NONE : transientState;
        }

        public NodeView(
                String nodeId,
                String nodeName,
                String platform,
                NodeState state,
                TransientState transientState,
                Instant enrolledAt,
                Instant stateChangedAt,
                Instant lastHeartbeat,
                long lastHeartbeatSeq,
                int consecutiveGoodHeartbeats,
                boolean certificateRevoked,
                boolean quarantined,
                int drainDeadlineSeconds,
                boolean drainForce,
                NodeCapabilities capabilities,
                ProtocolVersions protocolVersions,
                List<CachedArtifact> cachedArtifacts,
                ResourceSnapshot latestResources,
                List<WorkerStatus> workerStatuses
        ) {
            this(
                    nodeId,
                    nodeName,
                    platform,
                    state,
                    transientState,
                    enrolledAt,
                    stateChangedAt,
                    lastHeartbeat,
                    lastHeartbeatSeq,
                    consecutiveGoodHeartbeats,
                    certificateRevoked,
                    quarantined,
                    drainDeadlineSeconds,
                    drainForce,
                    capabilities,
                    protocolVersions,
                    cachedArtifacts,
                    latestResources,
                    workerStatuses,
                    null);
        }

        public NodeView(
                String nodeId,
                String nodeName,
                String platform,
                NodeState state,
                Instant enrolledAt,
                Instant stateChangedAt,
                Instant lastHeartbeat,
                int consecutiveGoodHeartbeats,
                boolean certificateRevoked,
                int drainDeadlineSeconds,
                boolean drainForce
        ) {
            this(
                    nodeId,
                    nodeName,
                    platform,
                    state,
                    TransientState.NONE,
                    enrolledAt,
                    stateChangedAt,
                    lastHeartbeat,
                    0L,
                    consecutiveGoodHeartbeats,
                    certificateRevoked,
                    false,
                    drainDeadlineSeconds,
                    drainForce,
                    null,
                    null,
                    List.of(),
                    null,
                    List.of(),
                    null);
        }

        /** Whether this node is eligible for pipeline placement (§15.3). */
        public boolean isSchedulable() {
            return state == NodeState.READY && !certificateRevoked;
        }

        /** Alias for {@link #certificateRevoked()}. */
        public boolean revoked() {
            return certificateRevoked;
        }

        /** Alias for {@link #nodeName()}. */
        public String name() {
            return nodeName;
        }

        /** Alias for {@link #lastHeartbeat()}. */
        public Instant lastHeartbeatAt() {
            return lastHeartbeat;
        }
    }

    /** Result of issuing a single-use bootstrap enrollment token (§14.2). */
    public record EnrollmentTokenResult(
            String tokenId,
            String rawSecret,
            String tokenHashSha256,
            String createdBy,
            Instant createdAt,
            Instant expiresAt
    ) {
    }

    /** Read-only view of a stored enrollment token (never exposes the raw secret). */
    public record EnrollmentTokenView(
            String tokenId,
            String tokenHashSha256,
            String createdBy,
            Instant createdAt,
            Instant expiresAt,
            boolean used,
            Instant usedAt,
            String usedByNodeId
    ) {
    }

    private static final class MutableNode {
        final String nodeId;
        String nodeName;
        String platform;
        final Instant enrolledAt;
        NodeState state;
        TransientState transientState;
        Instant stateChangedAt;
        Instant lastHeartbeat;
        boolean lastHeartbeatFromExplicitInstant;
        long lastHeartbeatSeq;
        int consecutiveGoodHeartbeats;
        boolean certificateRevoked;
        boolean quarantined;
        int drainDeadlineSeconds;
        boolean drainForce;
        NodeCapabilities capabilities;
        ProtocolVersions protocolVersions;
        List<CachedArtifact> cachedArtifacts = List.of();
        ResourceSnapshot latestResources;
        List<WorkerStatus> workerStatuses = List.of();
        String activeCertSerial;
        String activeCertPem;
        final List<NodeStateTransition> transitions = new ArrayList<>();

        MutableNode(String nodeId, String nodeName, String platform, Instant enrolledAt) {
            this.nodeId = nodeId;
            this.nodeName = nodeName;
            this.platform = platform;
            this.enrolledAt = enrolledAt;
            this.state = NodeState.OFFLINE;
            this.transientState = TransientState.NONE;
            this.stateChangedAt = enrolledAt;
        }

        synchronized NodeView toView() {
            return new NodeView(
                    nodeId,
                    nodeName,
                    platform,
                    state,
                    transientState,
                    enrolledAt,
                    stateChangedAt,
                    lastHeartbeat,
                    lastHeartbeatSeq,
                    consecutiveGoodHeartbeats,
                    certificateRevoked,
                    quarantined,
                    drainDeadlineSeconds,
                    drainForce,
                    capabilities,
                    protocolVersions,
                    cachedArtifacts,
                    latestResources,
                    workerStatuses,
                    activeCertSerial);
        }

        synchronized List<NodeStateTransition> transitionsSnapshot() {
            return List.copyOf(transitions);
        }
    }

    private static final class MutableEnrollmentToken {
        final String tokenId;
        final String tokenHashSha256;
        final String createdBy;
        final Instant createdAt;
        final Instant expiresAt;
        boolean used;
        Instant usedAt;
        String usedByNodeId;

        MutableEnrollmentToken(
                String tokenId,
                String tokenHashSha256,
                String createdBy,
                Instant createdAt,
                Instant expiresAt
        ) {
            this.tokenId = tokenId;
            this.tokenHashSha256 = tokenHashSha256;
            this.createdBy = createdBy;
            this.createdAt = createdAt;
            this.expiresAt = expiresAt;
        }

        synchronized EnrollmentTokenView toView() {
            return new EnrollmentTokenView(
                    tokenId,
                    tokenHashSha256,
                    createdBy,
                    createdAt,
                    expiresAt,
                    used,
                    usedAt,
                    usedByNodeId);
        }
    }

    private final Duration unhealthyAfter;
    private final Duration offlineAfter;
    private final int recoveryConsecutiveHeartbeats;
    private final Clock clock;
    private final boolean usingSystemClock;

    private final SecureRandom secureRandom = new SecureRandom();
    private final AtomicLong transitionIdSeq = new AtomicLong(1L);
    private final AtomicLong syntheticHbSeq = new AtomicLong(1L);
    private final ConcurrentHashMap<String, MutableNode> nodes = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<LinkProbeKey, LinkProbeMetric> linkProbes = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, MutableEnrollmentToken> tokensByHash = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, MutableEnrollmentToken> tokensById = new ConcurrentHashMap<>();

    public NodeManager() {
        this(UNHEALTHY_SILENCE_THRESHOLD, OFFLINE_SILENCE_THRESHOLD, RECOVERY_HEARTBEATS_REQUIRED, Clock.systemUTC(), true);
    }

    public NodeManager(Duration unhealthyAfter, Duration offlineAfter, int recoveryConsecutiveHeartbeats) {
        this(unhealthyAfter, offlineAfter, recoveryConsecutiveHeartbeats, Clock.systemUTC(), true);
    }

    public NodeManager(
            Duration unhealthyAfter,
            Duration offlineAfter,
            int recoveryConsecutiveHeartbeats,
            Clock clock
    ) {
        this(unhealthyAfter, offlineAfter, recoveryConsecutiveHeartbeats, clock, false);
    }

    private NodeManager(
            Duration unhealthyAfter,
            Duration offlineAfter,
            int recoveryConsecutiveHeartbeats,
            Clock clock,
            boolean usingSystemClock
    ) {
        Objects.requireNonNull(unhealthyAfter, "unhealthyAfter must not be null");
        Objects.requireNonNull(offlineAfter, "offlineAfter must not be null");
        Objects.requireNonNull(clock, "clock must not be null");
        if (unhealthyAfter.isZero() || unhealthyAfter.isNegative()) {
            throw new IllegalArgumentException("unhealthyAfter must be positive");
        }
        if (offlineAfter.compareTo(unhealthyAfter) < 0) {
            throw new IllegalArgumentException("offlineAfter must be >= unhealthyAfter");
        }
        if (recoveryConsecutiveHeartbeats < 1) {
            throw new IllegalArgumentException("recoveryConsecutiveHeartbeats must be >= 1");
        }
        this.unhealthyAfter = unhealthyAfter;
        this.offlineAfter = offlineAfter;
        this.recoveryConsecutiveHeartbeats = recoveryConsecutiveHeartbeats;
        this.clock = clock;
        this.usingSystemClock = usingSystemClock;
    }

    public Duration unhealthyAfter() {
        return unhealthyAfter;
    }

    public Duration offlineAfter() {
        return offlineAfter;
    }

    public int recoveryConsecutiveHeartbeats() {
        return recoveryConsecutiveHeartbeats;
    }

    public EnrollmentTokenResult createEnrollmentToken(String createdBy, Duration ttl) {
        return createEnrollmentToken(createdBy, ttl, clock.instant());
    }

    public EnrollmentTokenResult createEnrollmentToken(String createdBy, Duration ttl, Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        String actor = (createdBy == null || createdBy.isBlank()) ? "admin" : createdBy.trim();
        Duration effectiveTtl = ttl != null ? ttl : DEFAULT_ENROLLMENT_TTL;
        if (effectiveTtl.isZero() || effectiveTtl.isNegative()) {
            throw new IllegalArgumentException("ttl must be positive");
        }

        byte[] secretBytes = new byte[SECRET_BYTES];
        secureRandom.nextBytes(secretBytes);
        String rawSecret = URL_ENCODER.encodeToString(secretBytes);
        String hash = sha256Hex(rawSecret);
        String tokenId = UUID.randomUUID().toString();
        Instant expiresAt = now.plus(effectiveTtl);

        MutableEnrollmentToken record = new MutableEnrollmentToken(tokenId, hash, actor, now, expiresAt);
        tokensByHash.put(hash, record);
        tokensById.put(tokenId, record);
        return new EnrollmentTokenResult(tokenId, rawSecret, hash, actor, now, expiresAt);
    }

    public NodeView consumeEnrollmentToken(String rawSecret, String nodeId, String nodeName, String platform) {
        return consumeEnrollmentToken(rawSecret, nodeId, nodeName, platform, clock.instant());
    }

    public synchronized NodeView consumeEnrollmentToken(
            String rawSecret,
            String nodeId,
            String nodeName,
            String platform,
            Instant now
    ) {
        Objects.requireNonNull(now, "now must not be null");
        if (rawSecret == null || rawSecret.isBlank()) {
            throw new IllegalArgumentException("rawSecret must not be null or blank");
        }
        requireNonBlank(nodeId, "nodeId");
        requireNonBlank(nodeName, "nodeName");
        requireNonBlank(platform, "platform");

        String hash = sha256Hex(rawSecret);
        MutableEnrollmentToken token = tokensByHash.get(hash);
        if (token == null) {
            throw new IllegalArgumentException("Invalid enrollment token");
        }
        synchronized (token) {
            if (token.used) {
                throw new IllegalStateException("Enrollment token has already been used");
            }
            if (now.isAfter(token.expiresAt)) {
                throw new IllegalStateException("Enrollment token has expired");
            }
            token.used = true;
            token.usedAt = now;
            token.usedByNodeId = nodeId;
        }

        return enrollNodeInternal(nodeId, nodeName, platform, now, "enrollment_token_consumed");
    }

    /** Creates or re-enrolls a node in {@link NodeState#OFFLINE} (§17). */
    public NodeView enrollNode(String nodeId, String name, String platform) {
        return enrollNodeInternal(nodeId, name, platform, clock.instant(), "enrolled");
    }

    public NodeView enrollNode(String nodeId, String name, String platform, Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        return enrollNodeInternal(nodeId, name, platform, now, "enrolled");
    }

    private NodeView enrollNodeInternal(String nodeId, String name, String platform, Instant now, String reason) {
        requireNonBlank(nodeId, "nodeId");
        requireNonBlank(name, "name");
        requireNonBlank(platform, "platform");

        MutableNode existing = nodes.get(nodeId);
        if (existing == null) {
            MutableNode created = new MutableNode(nodeId, name, platform, now);
            created.transientState = TransientState.ENROLLING;
            recordTransition(created, null, NodeState.OFFLINE, reason, now);
            created.transientState = TransientState.NONE;
            MutableNode raced = nodes.putIfAbsent(nodeId, created);
            if (raced == null) {
                return created.toView();
            }
            existing = raced;
        }

        synchronized (existing) {
            if (existing.certificateRevoked) {
                throw new IllegalStateException("Node certificate is revoked: " + nodeId);
            }
            existing.nodeName = name;
            existing.platform = platform;
            existing.transientState = TransientState.ENROLLING;
            if (existing.state != NodeState.OFFLINE) {
                recordTransition(existing, existing.state, NodeState.OFFLINE, reason, now);
            }
            existing.transientState = TransientState.NONE;
            return existing.toView();
        }
    }

    public NodeView registerNode(String nodeId) {
        return registerExistingNode(nodeId, clock.instant(), false);
    }

    public NodeView registerNode(String nodeId, Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        return registerExistingNode(nodeId, now, true);
    }

    private NodeView registerExistingNode(String nodeId, Instant now, boolean explicitTimestamp) {
        MutableNode node = requireNode(nodeId);
        synchronized (node) {
            if (node.certificateRevoked) {
                throw new IllegalStateException("Node certificate is revoked: " + nodeId);
            }
            node.transientState = TransientState.REGISTERING;
            if (node.state != NodeState.DRAINING && node.state != NodeState.READY) {
                recordTransition(node, node.state, NodeState.READY, "registered", now);
            }
            node.transientState = TransientState.NONE;
            node.consecutiveGoodHeartbeats = 0;
            node.quarantined = false;
            node.lastHeartbeat = now;
            node.lastHeartbeatFromExplicitInstant = explicitTimestamp && usingSystemClock;
            return node.toView();
        }
    }

    /**
     * Registers a node with capabilities, protocol versions, and cached artifacts,
     * transitioning {@code OFFLINE -> READY} (unless revoked).
     */
    public NodeView registerNode(
            String nodeId,
            String name,
            String platform,
            NodeCapabilities caps,
            ProtocolVersions versions,
            List<CachedArtifact> artifacts
    ) {
        return registerNodeInternal(nodeId, name, platform, caps, versions, artifacts, clock.instant(), false);
    }

    public NodeView registerNode(
            String nodeId,
            String name,
            String platform,
            NodeCapabilities caps,
            ProtocolVersions versions,
            List<CachedArtifact> artifacts,
            Instant now
    ) {
        Objects.requireNonNull(now, "now must not be null");
        return registerNodeInternal(nodeId, name, platform, caps, versions, artifacts, now, true);
    }

    private NodeView registerNodeInternal(
            String nodeId,
            String name,
            String platform,
            NodeCapabilities caps,
            ProtocolVersions versions,
            List<CachedArtifact> artifacts,
            Instant now,
            boolean explicitTimestamp
    ) {
        requireNonBlank(nodeId, "nodeId");
        MutableNode node = nodes.get(nodeId);
        if (node == null) {
            requireNonBlank(name, "name");
            requireNonBlank(platform, "platform");
            MutableNode created = new MutableNode(nodeId, name, platform, now);
            recordTransition(created, null, NodeState.OFFLINE, "auto_enrolled", now);
            MutableNode raced = nodes.putIfAbsent(nodeId, created);
            node = raced != null ? raced : created;
        }

        synchronized (node) {
            if (node.certificateRevoked) {
                throw new IllegalStateException("Node certificate is revoked: " + nodeId);
            }
            if (name != null && !name.isBlank()) {
                node.nodeName = name;
            }
            if (platform != null && !platform.isBlank()) {
                node.platform = platform;
            }
            node.transientState = TransientState.REGISTERING;
            node.capabilities = caps;
            node.protocolVersions = versions;
            node.cachedArtifacts = artifacts == null ? List.of() : List.copyOf(artifacts);
            if (node.state != NodeState.DRAINING && node.state != NodeState.READY) {
                recordTransition(node, node.state, NodeState.READY, "registered", now);
            }
            node.transientState = TransientState.NONE;
            node.consecutiveGoodHeartbeats = 0;
            node.quarantined = false;
            node.lastHeartbeat = now;
            node.lastHeartbeatFromExplicitInstant = explicitTimestamp && usingSystemClock;
            return node.toView();
        }
    }

    public NodeView recordHeartbeat(String nodeId, Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        return recordHeartbeatInternal(nodeId, syntheticHbSeq.getAndIncrement(), null, List.of(), now, true);
    }

    /**
     * Records an in-memory heartbeat with resource telemetry and worker status (§15.3, §17).
     * Rejects nodes that are {@link NodeState#OFFLINE} or have a revoked certificate.
     */
    public NodeView recordHeartbeat(
            String nodeId,
            long seq,
            ResourceSnapshot resources,
            List<WorkerStatus> workers
    ) {
        return recordHeartbeatInternal(nodeId, seq, resources, workers, clock.instant(), false);
    }

    public NodeView recordHeartbeat(
            String nodeId,
            long seq,
            ResourceSnapshot resources,
            List<WorkerStatus> workers,
            Instant now
    ) {
        Objects.requireNonNull(now, "now must not be null");
        return recordHeartbeatInternal(nodeId, seq, resources, workers, now, true);
    }

    private NodeView recordHeartbeatInternal(
            String nodeId,
            long seq,
            ResourceSnapshot resources,
            List<WorkerStatus> workers,
            Instant now,
            boolean explicitTimestamp
    ) {
        if (seq < 0) {
            throw new IllegalArgumentException("seq must be >= 0");
        }
        MutableNode node = requireNode(nodeId);
        List<WorkerStatus> safeWorkers = workers == null ? List.of() : List.copyOf(workers);
        boolean anyQuarantined = safeWorkers.stream().anyMatch(WorkerStatus::quarantined);

        synchronized (node) {
            if (node.certificateRevoked) {
                throw new IllegalStateException("Node certificate is revoked: " + nodeId);
            }
            if (node.state == NodeState.OFFLINE) {
                throw new IllegalStateException("Cannot accept heartbeat for OFFLINE node (re-register required): " + nodeId);
            }
            node.lastHeartbeatSeq = seq;
            node.lastHeartbeat = now;
            node.lastHeartbeatFromExplicitInstant = explicitTimestamp && usingSystemClock;
            if (resources != null) {
                node.latestResources = resources;
            }
            node.workerStatuses = safeWorkers;

            if (anyQuarantined) {
                node.quarantined = true;
                node.consecutiveGoodHeartbeats = 0;
                if (node.state == NodeState.READY) {
                    recordTransition(node, NodeState.READY, NodeState.UNHEALTHY, "worker_quarantined", now);
                }
                return node.toView();
            }

            if (node.state == NodeState.UNHEALTHY && !node.quarantined) {
                node.consecutiveGoodHeartbeats++;
                if (node.consecutiveGoodHeartbeats >= recoveryConsecutiveHeartbeats) {
                    recordTransition(
                            node,
                            NodeState.UNHEALTHY,
                            NodeState.READY,
                            "recovered_after_" + recoveryConsecutiveHeartbeats + "_heartbeats",
                            now);
                    node.consecutiveGoodHeartbeats = 0;
                }
            } else if (node.state == NodeState.READY) {
                node.consecutiveGoodHeartbeats = 0;
            } else {
                node.consecutiveGoodHeartbeats = 0;
            }
            return node.toView();
        }
    }

    /**
     * Evaluates heartbeat staleness across all nodes at {@code now} (§15.3):
     * {@code READY -> UNHEALTHY} after {@code unhealthyAfter}, and
     * {@code UNHEALTHY -> OFFLINE} after {@code offlineAfter}.
     */
    public List<NodeStateTransition> evaluateHealth(Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        List<NodeStateTransition> transitions = new ArrayList<>();
        for (MutableNode node : nodes.values()) {
            synchronized (node) {
                if (node.lastHeartbeat == null
                        || node.state == NodeState.OFFLINE
                        || node.state == NodeState.DRAINING) {
                    continue;
                }
                Duration silence = Duration.between(node.lastHeartbeat, now);
                if (node.state == NodeState.READY && silence.compareTo(unhealthyAfter) > 0) {
                    transitions.add(recordTransition(
                            node,
                            NodeState.READY,
                            NodeState.UNHEALTHY,
                            "heartbeat_timeout_unhealthy",
                            now));
                    node.consecutiveGoodHeartbeats = 0;
                }
                if (node.state == NodeState.UNHEALTHY && silence.compareTo(offlineAfter) > 0) {
                    transitions.add(recordTransition(
                            node,
                            NodeState.UNHEALTHY,
                            NodeState.OFFLINE,
                            "heartbeat_timeout_offline",
                            now));
                    node.consecutiveGoodHeartbeats = 0;
                }
            }
        }
        transitions.sort(Comparator.comparingLong(NodeStateTransition::id));
        return List.copyOf(transitions);
    }

    public List<String> sweepNodeHealth(Instant now) {
        return evaluateHealth(now).stream()
                .map(NodeStateTransition::nodeId)
                .distinct()
                .sorted()
                .toList();
    }

    public NodeView drainNode(String nodeId) {
        return drainNode(nodeId, 0, false, clock.instant());
    }

    public NodeView drainNode(String nodeId, int deadlineSeconds, boolean force) {
        return drainNode(nodeId, deadlineSeconds, force, clock.instant());
    }

    public NodeView drainNode(String nodeId, int deadlineSeconds, boolean force, Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        if (deadlineSeconds < 0) {
            throw new IllegalArgumentException("deadlineSeconds must be >= 0");
        }
        MutableNode node = requireNode(nodeId);
        synchronized (node) {
            if (node.certificateRevoked) {
                throw new IllegalStateException("Node certificate is revoked: " + nodeId);
            }
            if (node.state == NodeState.OFFLINE) {
                throw new IllegalStateException("Cannot drain OFFLINE node: " + nodeId);
            }
            if (node.state != NodeState.DRAINING) {
                recordTransition(node, node.state, NodeState.DRAINING, force ? "drain_forced" : "drain_requested", now);
            }
            node.drainDeadlineSeconds = deadlineSeconds;
            node.drainForce = force;
            node.consecutiveGoodHeartbeats = 0;
            return node.toView();
        }
    }

    public NodeView undrainNode(String nodeId) {
        return resumeNode(nodeId);
    }

    public NodeView undrainNode(String nodeId, Instant now) {
        return resumeNode(nodeId, now);
    }

    public NodeView resumeNode(String nodeId) {
        return resumeNodeInternal(nodeId, clock.instant(), false);
    }

    public NodeView resumeNode(String nodeId, Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        return resumeNodeInternal(nodeId, now, true);
    }

    private NodeView resumeNodeInternal(String nodeId, Instant now, boolean explicitNow) {
        MutableNode node = requireNode(nodeId);
        synchronized (node) {
            if (node.certificateRevoked) {
                throw new IllegalStateException("Cannot resume revoked node: " + nodeId);
            }
            boolean syntheticTimestampCompat = !explicitNow
                    && usingSystemClock
                    && node.lastHeartbeatFromExplicitInstant
                    && node.state == NodeState.DRAINING;
            boolean heartbeatFresh = node.lastHeartbeat != null
                    && (syntheticTimestampCompat
                    || Duration.between(node.lastHeartbeat, now).compareTo(unhealthyAfter) <= 0);

            NodeState targetState = heartbeatFresh ? NodeState.READY : NodeState.OFFLINE;
            if (node.state != targetState) {
                String reason = heartbeatFresh ? "resumed" : "resumed_stale_heartbeat";
                recordTransition(node, node.state, targetState, reason, now);
            }
            node.quarantined = false;
            node.consecutiveGoodHeartbeats = 0;
            node.drainDeadlineSeconds = 0;
            node.drainForce = false;
            return node.toView();
        }
    }

    public NodeView rotateNodeCertificate(String nodeId, String newSerial, String newCertPem) {
        requireNonBlank(newSerial, "newSerial");
        MutableNode node = requireNode(nodeId);
        synchronized (node) {
            if (node.certificateRevoked) {
                throw new IllegalStateException("Node certificate is revoked: " + nodeId);
            }
            node.activeCertSerial = newSerial.trim().toLowerCase(java.util.Locale.ROOT);
            if (newCertPem != null && !newCertPem.isBlank()) {
                node.activeCertPem = newCertPem;
            }
            return node.toView();
        }
    }

    public LinkProbeMetric recordLinkProbe(LinkProbeMetric metric) {
        Objects.requireNonNull(metric, "metric must not be null");
        linkProbes.put(new LinkProbeKey(metric.sourceNodeId(), metric.targetNodeId()), metric);
        return metric;
    }

    public List<LinkProbeMetric> getLinkProbes() {
        return linkProbes.values().stream()
                .sorted(Comparator.comparing(LinkProbeMetric::sourceNodeId)
                        .thenComparing(LinkProbeMetric::targetNodeId))
                .toList();
    }

    public List<LinkProbeMetric> getLinkProbesFrom(String nodeId) {
        requireNonBlank(nodeId, "nodeId");
        return linkProbes.values().stream()
                .filter(m -> nodeId.equals(m.sourceNodeId()))
                .sorted(Comparator.comparing(LinkProbeMetric::targetNodeId))
                .toList();
    }

    public NodeView revokeNode(String nodeId) {
        return revokeNode(nodeId, clock.instant());
    }

    public NodeView revokeNode(String nodeId, Instant now) {
        Objects.requireNonNull(now, "now must not be null");
        MutableNode node = requireNode(nodeId);
        synchronized (node) {
            node.certificateRevoked = true;
            if (node.state != NodeState.OFFLINE) {
                recordTransition(node, node.state, NodeState.OFFLINE, "certificate_revoked", now);
            }
            node.consecutiveGoodHeartbeats = 0;
            return node.toView();
        }
    }

    public Optional<NodeView> getNode(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            return Optional.empty();
        }
        MutableNode node = nodes.get(nodeId);
        return node == null ? Optional.empty() : Optional.of(node.toView());
    }

    public NodeView requireNodeView(String nodeId) {
        return requireNode(nodeId).toView();
    }

    public List<NodeView> listNodes() {
        return nodes.values().stream()
                .map(MutableNode::toView)
                .sorted(Comparator.comparing(NodeView::nodeId))
                .toList();
    }

    public List<NodeStateTransition> getTransitions(String nodeId) {
        return requireNode(nodeId).transitionsSnapshot();
    }

    public boolean isSchedulable(String nodeId) {
        return getNode(nodeId).map(NodeView::isSchedulable).orElse(false);
    }

    public Optional<EnrollmentTokenView> getEnrollmentToken(String tokenId) {
        if (tokenId == null || tokenId.isBlank()) {
            return Optional.empty();
        }
        MutableEnrollmentToken token = tokensById.get(tokenId);
        return token == null ? Optional.empty() : Optional.of(token.toView());
    }

    public static String sha256Hex(String rawSecret) {
        Objects.requireNonNull(rawSecret, "rawSecret must not be null");
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            byte[] digest = md.digest(rawSecret.getBytes(StandardCharsets.UTF_8));
            return LOWER_HEX.formatHex(digest);
        } catch (NoSuchAlgorithmException ex) {
            throw new IllegalStateException("SHA-256 algorithm unavailable", ex);
        }
    }

    private NodeStateTransition recordTransition(
            MutableNode node,
            NodeState fromState,
            NodeState toState,
            String reason,
            Instant at
    ) {
        long id = transitionIdSeq.getAndIncrement();
        NodeStateTransition transition = new NodeStateTransition(id, node.nodeId, fromState, toState, reason, at);
        node.state = toState;
        node.stateChangedAt = at;
        node.transitions.add(transition);
        return transition;
    }

    private MutableNode requireNode(String nodeId) {
        requireNonBlank(nodeId, "nodeId");
        MutableNode node = nodes.get(nodeId);
        if (node == null) {
            throw new NoSuchElementException("Unknown node: " + nodeId);
        }
        return node;
    }

    private static void requireNonBlank(String value, String fieldName) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(fieldName + " must not be null or blank");
        }
    }
}
