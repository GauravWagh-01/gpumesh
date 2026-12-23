package com.gpumesh.security;

import com.gpumesh.security.ClusterCertificateAuthority.ParsedCsr;

import java.security.SecureRandom;
import java.security.cert.X509Certificate;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayDeque;
import java.util.Base64;
import java.util.Deque;
import java.util.HashSet;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * In-memory node bootstrap enrollment, certificate renewal, and revocation service
 * for GPUmesh v2.1 (v2-M1).
 *
 * <p>Enrollment tokens are single-use 32-byte CSPRNG secrets whose plaintext is
 * returned only once in {@link JoinCode} and never stored; only the SHA-256 hash
 * is retained.</p>
 */
public final class NodeEnrollmentService {

    public static final Duration DEFAULT_TOKEN_TTL = Duration.ofMinutes(15);
    public static final int DEFAULT_MAX_FAILED_ATTEMPTS = 10;
    public static final Duration DEFAULT_RATE_LIMIT_WINDOW = Duration.ofMinutes(1);

    private static final SecureRandom RANDOM = new SecureRandom();
    private static final Base64.Encoder URL_ENCODER = Base64.getUrlEncoder().withoutPadding();

    public enum ErrorCode {
        INVALID_CA_FINGERPRINT,
        INVALID_TOKEN,
        TOKEN_EXPIRED,
        TOKEN_ALREADY_USED,
        RATE_LIMITED,
        INVALID_CSR,
        PERMISSION_DENIED,
        NOT_FOUND
    }

    public static final class EnrollmentException extends RuntimeException {
        private static final long serialVersionUID = 1L;
        private final ErrorCode errorCode;

        public EnrollmentException(ErrorCode errorCode, String message) {
            super(message);
            this.errorCode = Objects.requireNonNull(errorCode, "errorCode must not be null");
        }

        public ErrorCode errorCode() {
            return errorCode;
        }
    }

    public record JoinCode(
            String coordinatorAddress,
            String token,
            String caFingerprintSha256,
            Instant expiresAt) {
    }

    public record EnrollResult(
            String nodeId,
            String clientCertPem,
            String caCertPem,
            String serial,
            Instant notAfter) {
    }

    public record RenewResult(
            String nodeId,
            String clientCertPem,
            String caCertPem,
            String serial,
            Instant notAfter) {
    }

    private static final class TokenRecord {
        final String tokenHash;
        final String createdBy;
        final Instant expiresAt;
        Instant usedAt;
        String usedByNodeId;

        TokenRecord(String tokenHash, String createdBy, Instant expiresAt) {
            this.tokenHash = tokenHash;
            this.createdBy = createdBy;
            this.expiresAt = expiresAt;
        }
    }

    private static final class CertificateRecord {
        final String serial;
        final String nodeId;
        final Instant notAfter;
        volatile Instant revokedAt;

        CertificateRecord(String serial, String nodeId, Instant notAfter) {
            this.serial = serial;
            this.nodeId = nodeId;
            this.notAfter = notAfter;
        }
    }

    private static final class NodeRecord {
        final String nodeId;
        final String nodeName;
        final String platform;
        volatile String activeSerial;
        volatile Instant revokedAt;

        NodeRecord(String nodeId, String nodeName, String platform, String activeSerial) {
            this.nodeId = nodeId;
            this.nodeName = nodeName;
            this.platform = platform;
            this.activeSerial = activeSerial;
        }
    }

    private final ClusterCertificateAuthority ca;
    private final String clusterId;
    private final String coordinatorAddress;
    private final Clock clock;
    private final int maxFailedAttempts;
    private final Duration rateLimitWindow;

    private final ConcurrentHashMap<String, TokenRecord> tokensByHash = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, CertificateRecord> certsBySerial = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, NodeRecord> nodesById = new ConcurrentHashMap<>();
    private final Deque<Instant> failedAttempts = new ArrayDeque<>();

    public NodeEnrollmentService(
            ClusterCertificateAuthority ca,
            String clusterId,
            String coordinatorAddress) {
        this(ca, clusterId, coordinatorAddress, Clock.systemUTC(),
                DEFAULT_MAX_FAILED_ATTEMPTS, DEFAULT_RATE_LIMIT_WINDOW);
    }

    public NodeEnrollmentService(
            ClusterCertificateAuthority ca,
            String clusterId,
            String coordinatorAddress,
            Clock clock,
            int maxFailedAttempts,
            Duration rateLimitWindow) {
        this.ca = Objects.requireNonNull(ca, "ca must not be null");
        if (clusterId == null || clusterId.isBlank()) {
            throw new IllegalArgumentException("clusterId must not be blank");
        }
        if (coordinatorAddress == null || coordinatorAddress.isBlank()) {
            throw new IllegalArgumentException("coordinatorAddress must not be blank");
        }
        this.clusterId = clusterId;
        this.coordinatorAddress = coordinatorAddress;
        this.clock = Objects.requireNonNull(clock, "clock must not be null");
        this.maxFailedAttempts = Math.max(1, maxFailedAttempts);
        this.rateLimitWindow = Objects.requireNonNull(rateLimitWindow, "rateLimitWindow must not be null");
    }

    /** Mints a single-use enrollment token with the default 15-minute TTL. */
    public JoinCode mintEnrollmentToken(String createdBy) {
        return mintEnrollmentToken(createdBy, DEFAULT_TOKEN_TTL);
    }

    /** Mints a single-use 32-byte CSPRNG enrollment token and stores only its SHA-256 hash. */
    public JoinCode mintEnrollmentToken(String createdBy, Duration ttl) {
        if (createdBy == null || createdBy.isBlank()) {
            throw new IllegalArgumentException("createdBy must not be blank");
        }
        Objects.requireNonNull(ttl, "ttl must not be null");
        if (ttl.isZero() || ttl.isNegative()) {
            throw new IllegalArgumentException("ttl must be positive");
        }

        byte[] rawBytes = new byte[32];
        RANDOM.nextBytes(rawBytes);
        String rawToken = URL_ENCODER.encodeToString(rawBytes);
        String tokenHash = ClusterCertificateAuthority.sha256Hex(rawToken.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        Instant expiresAt = clock.instant().plus(ttl);

        tokensByHash.put(tokenHash, new TokenRecord(tokenHash, createdBy, expiresAt));
        return new JoinCode(coordinatorAddress, rawToken, ca.caFingerprintSha256(), expiresAt);
    }

    /**
     * Enrolls a new node using a single-use bootstrap token, pinned CA SHA-256 fingerprint,
     * and PKCS#10 CSR.
     */
    public EnrollResult enroll(
            String rawToken,
            String nodeName,
            String platform,
            String csrPem,
            String pinnedCaSha256) {
        Instant now = clock.instant();
        enforceRateLimit(now);

        if (pinnedCaSha256 == null || !ControlPlaneAuth.constantTimeEquals(
                ca.caFingerprintSha256(), pinnedCaSha256.trim().toLowerCase(Locale.ROOT))) {
            recordFailedAttempt(now);
            throw new EnrollmentException(ErrorCode.INVALID_CA_FINGERPRINT, "Pinned CA fingerprint mismatch");
        }
        if (rawToken == null || rawToken.isBlank()) {
            recordFailedAttempt(now);
            throw new EnrollmentException(ErrorCode.INVALID_TOKEN, "Enrollment token must not be blank");
        }
        if (nodeName == null || nodeName.isBlank()) {
            throw new IllegalArgumentException("nodeName must not be blank");
        }
        if (platform == null || platform.isBlank()) {
            throw new IllegalArgumentException("platform must not be blank");
        }

        String tokenHash = ClusterCertificateAuthority.sha256Hex(
                rawToken.getBytes(java.nio.charset.StandardCharsets.UTF_8));
        TokenRecord record = tokensByHash.get(tokenHash);
        if (record == null) {
            recordFailedAttempt(now);
            throw new EnrollmentException(ErrorCode.INVALID_TOKEN, "Unknown enrollment token");
        }

        String nodeId = UUID.randomUUID().toString();
        synchronized (record) {
            if (record.usedAt != null) {
                recordFailedAttempt(now);
                throw new EnrollmentException(ErrorCode.TOKEN_ALREADY_USED, "Enrollment token already consumed");
            }
            if (!now.isBefore(record.expiresAt)) {
                recordFailedAttempt(now);
                throw new EnrollmentException(ErrorCode.TOKEN_EXPIRED, "Enrollment token has expired");
            }

            ParsedCsr parsedCsr;
            try {
                parsedCsr = ClusterCertificateAuthority.parseAndVerifyCsr(csrPem);
            } catch (IllegalArgumentException ex) {
                recordFailedAttempt(now);
                throw new EnrollmentException(ErrorCode.INVALID_CSR, ex.getMessage());
            }

            record.usedAt = now;
            record.usedByNodeId = nodeId;

            X509Certificate nodeCert = ca.signNodeCertificate(
                    parsedCsr.publicKey(),
                    nodeName,
                    clusterId,
                    nodeId,
                    now,
                    ClusterCertificateAuthority.DEFAULT_NODE_CERT_VALIDITY);
            String serial = ClusterCertificateAuthority.formatSerialHex(nodeCert.getSerialNumber());
            Instant notAfter = nodeCert.getNotAfter().toInstant();

            certsBySerial.put(serial, new CertificateRecord(serial, nodeId, notAfter));
            nodesById.put(nodeId, new NodeRecord(nodeId, nodeName, platform, serial));

            return new EnrollResult(
                    nodeId,
                    ClusterCertificateAuthority.toPem(nodeCert),
                    ca.caCertificatePem(),
                    serial,
                    notAfter);
        }
    }

    /**
     * Renews an active node's certificate. The caller must be authenticated via mTLS with
     * {@code authenticatedNodeId} and {@code currentSerial}.
     */
    public RenewResult renewCertificate(String authenticatedNodeId, String currentSerial, String csrPem) {
        if (authenticatedNodeId == null || authenticatedNodeId.isBlank()) {
            throw new EnrollmentException(ErrorCode.PERMISSION_DENIED, "Missing authenticated node identity");
        }
        if (currentSerial == null || currentSerial.isBlank()) {
            throw new EnrollmentException(ErrorCode.PERMISSION_DENIED, "Missing current certificate serial");
        }

        NodeRecord node = nodesById.get(authenticatedNodeId);
        if (node == null) {
            throw new EnrollmentException(ErrorCode.NOT_FOUND, "Unknown node: " + authenticatedNodeId);
        }
        if (node.revokedAt != null) {
            throw new EnrollmentException(ErrorCode.PERMISSION_DENIED, "Node is revoked");
        }

        String normalizedSerial = currentSerial.trim().toLowerCase(Locale.ROOT);
        CertificateRecord currentCert = certsBySerial.get(normalizedSerial);
        if (currentCert == null || !authenticatedNodeId.equals(currentCert.nodeId)) {
            throw new EnrollmentException(ErrorCode.PERMISSION_DENIED, "Certificate serial does not belong to caller");
        }
        if (currentCert.revokedAt != null) {
            throw new EnrollmentException(ErrorCode.PERMISSION_DENIED, "Current certificate is revoked");
        }

        Instant now = clock.instant();
        if (!now.isBefore(currentCert.notAfter)) {
            throw new EnrollmentException(ErrorCode.PERMISSION_DENIED, "Current certificate is expired");
        }

        ParsedCsr parsedCsr;
        try {
            parsedCsr = ClusterCertificateAuthority.parseAndVerifyCsr(csrPem);
        } catch (IllegalArgumentException ex) {
            throw new EnrollmentException(ErrorCode.INVALID_CSR, ex.getMessage());
        }

        String expectedSpiffeUri = "spiffe://gpumesh/" + clusterId + "/node/" + authenticatedNodeId;
        for (String sanUri : parsedCsr.sanUris()) {
            if (!expectedSpiffeUri.equals(sanUri)) {
                throw new EnrollmentException(ErrorCode.PERMISSION_DENIED, "CSR SPIFFE SAN does not match caller");
            }
        }

        X509Certificate renewedCert = ca.signNodeCertificate(
                parsedCsr.publicKey(),
                node.nodeName,
                clusterId,
                authenticatedNodeId,
                now,
                ClusterCertificateAuthority.DEFAULT_NODE_CERT_VALIDITY);
        String newSerial = ClusterCertificateAuthority.formatSerialHex(renewedCert.getSerialNumber());
        Instant notAfter = renewedCert.getNotAfter().toInstant();

        certsBySerial.put(newSerial, new CertificateRecord(newSerial, authenticatedNodeId, notAfter));
        node.activeSerial = newSerial;

        return new RenewResult(
                authenticatedNodeId,
                ClusterCertificateAuthority.toPem(renewedCert),
                ca.caCertificatePem(),
                newSerial,
                notAfter);
    }

    /** Revokes a specific certificate serial. */
    public void revokeCertificate(String serial) {
        if (serial == null || serial.isBlank()) {
            return;
        }
        CertificateRecord cert = certsBySerial.get(serial.trim().toLowerCase(Locale.ROOT));
        if (cert != null && cert.revokedAt == null) {
            cert.revokedAt = clock.instant();
        }
    }

    /** Revokes a node and all certificates issued to it. */
    public void revokeNode(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            return;
        }
        Instant now = clock.instant();
        NodeRecord node = nodesById.get(nodeId);
        if (node != null && node.revokedAt == null) {
            node.revokedAt = now;
        }
        for (CertificateRecord cert : certsBySerial.values()) {
            if (nodeId.equals(cert.nodeId) && cert.revokedAt == null) {
                cert.revokedAt = now;
            }
        }
    }

    public boolean isCertificateRevoked(String serial) {
        if (serial == null || serial.isBlank()) {
            return false;
        }
        CertificateRecord cert = certsBySerial.get(serial.trim().toLowerCase(Locale.ROOT));
        return cert != null && cert.revokedAt != null;
    }

    public boolean isNodeRevoked(String nodeId) {
        if (nodeId == null || nodeId.isBlank()) {
            return false;
        }
        NodeRecord node = nodesById.get(nodeId);
        return node != null && node.revokedAt != null;
    }

    public Set<String> revokedSerials() {
        Set<String> revoked = new HashSet<>();
        for (CertificateRecord cert : certsBySerial.values()) {
            if (cert.revokedAt != null) {
                revoked.add(cert.serial);
            }
        }
        return Set.copyOf(revoked);
    }

    private void enforceRateLimit(Instant now) {
        synchronized (failedAttempts) {
            pruneOldFailures(now);
            if (failedAttempts.size() >= maxFailedAttempts) {
                throw new EnrollmentException(ErrorCode.RATE_LIMITED, "Too many failed enrollment attempts");
            }
        }
    }

    private void recordFailedAttempt(Instant now) {
        synchronized (failedAttempts) {
            pruneOldFailures(now);
            failedAttempts.addLast(now);
        }
    }

    private void pruneOldFailures(Instant now) {
        Instant cutoff = now.minus(rateLimitWindow);
        while (!failedAttempts.isEmpty() && failedAttempts.peekFirst().isBefore(cutoff)) {
            failedAttempts.removeFirst();
        }
    }
}
