package com.gpumesh;

import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.ClusterCertificateAuthority.ParsedCsr;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollResult;
import com.gpumesh.security.NodeEnrollmentService.EnrollmentException;
import com.gpumesh.security.NodeEnrollmentService.ErrorCode;
import com.gpumesh.security.NodeEnrollmentService.JoinCode;
import com.gpumesh.security.NodeEnrollmentService.RenewResult;

import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLServerSocket;
import javax.net.ssl.SSLSession;
import javax.net.ssl.SSLSocket;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyPair;
import java.security.cert.Certificate;
import java.security.cert.X509Certificate;
import java.time.Clock;
import java.time.Duration;
import java.time.Instant;
import java.time.ZoneId;
import java.time.ZoneOffset;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Standalone Java 25 Cluster CA, node enrollment, renewal, revocation, and
 * TLS 1.3 mTLS identity test suite for GPUmesh v2.1 (v2-M1).
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class ClusterIdentityTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=== GPUmesh Cluster Identity & mTLS Test (Java " + System.getProperty("java.version") + ") ===");

        run("Root CA generation, PEM roundtrip, and self-signature verification",
                ClusterIdentityTest::testRootCaAndPemRoundtrip);
        run("PKCS#10 CSR creation, verification, and tamper rejection",
                ClusterIdentityTest::testPkcs10CsrVerification);
        run("Enrollment token single-use, expiry, bad CA fingerprint, and replay rejection",
                ClusterIdentityTest::testEnrollmentTokenLifecycle);
        run("Certificate renewal succeeds before expiry and fails on revocation or mismatch",
                ClusterIdentityTest::testCertificateRenewalAndRevocation);
        run("Live loopback TLS 1.3 mTLS handshake, SPIFFE SAN verification, and revocation rejection",
                ClusterIdentityTest::testLiveLoopbackTls13Mtls);
        run("Persistent Cluster CA loadOrCreate persists PEMs, reloads identical fingerprint/key, verifies prior certs, and rejects partial state",
                ClusterIdentityTest::testPersistentCaLoadOrCreate);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testRootCaAndPemRoundtrip() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        X509Certificate cert = ca.caCertificate();

        cert.verify(cert.getPublicKey());
        assertTrue(cert.getBasicConstraints() >= 0, "Root CA must have CA=true BasicConstraints");
        assertEquals(64, ca.caFingerprintSha256().length(), "CA SHA-256 fingerprint must be 64 hex chars");
        assertTrue(ca.caFingerprintSha256().matches("^[0-9a-f]{64}$"), "CA SHA-256 must be lowercase hex");

        String pem = ca.caCertificatePem();
        assertContains(pem, "-----BEGIN CERTIFICATE-----", "PEM begin marker");
        assertContains(pem, "-----END CERTIFICATE-----", "PEM end marker");

        X509Certificate parsed = ClusterCertificateAuthority.parseCertificatePem(pem);
        parsed.verify(cert.getPublicKey());
        assertEquals(cert.getSerialNumber(), parsed.getSerialNumber(), "PEM roundtrip serial");
        assertEquals(cert.getSubjectX500Principal(), parsed.getSubjectX500Principal(), "PEM roundtrip subject");
    }

    private static void testPkcs10CsrVerification() {
        KeyPair nodeKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String spiffeUri = "spiffe://gpumesh/cluster-1/node/node-abc";
        String csrPem = ClusterCertificateAuthority.createPkcs10Csr(nodeKeys, "worker-01", spiffeUri);

        assertContains(csrPem, "-----BEGIN CERTIFICATE REQUEST-----", "CSR begin marker");
        ParsedCsr parsed = ClusterCertificateAuthority.parseAndVerifyCsr(csrPem);
        assertEquals("worker-01", parsed.commonName(), "CSR commonName");
        assertEquals(nodeKeys.getPublic(), parsed.publicKey(), "CSR publicKey");
        assertEquals(List.of(spiffeUri), parsed.sanUris(), "CSR SAN URI");

        // Tamper with base64 body of CSR and verify PoP fails
        String[] lines = csrPem.split("\n");
        char[] mid = lines[2].toCharArray();
        mid[0] = (mid[0] == 'A') ? 'B' : 'A';
        lines[2] = new String(mid);
        String tamperedPem = String.join("\n", lines);

        boolean rejected = false;
        try {
            ClusterCertificateAuthority.parseAndVerifyCsr(tamperedPem);
        } catch (IllegalArgumentException expected) {
            rejected = true;
        }
        assertTrue(rejected, "Tampered CSR must be rejected");
    }

    private static void testEnrollmentTokenLifecycle() throws Exception {
        MutableClock clock = new MutableClock(Instant.parse("2026-06-01T00:00:00Z"));
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-ca");
        NodeEnrollmentService service = new NodeEnrollmentService(
                ca, "cluster-alpha", "127.0.0.1:9444", clock, 10, Duration.ofMinutes(1));

        JoinCode joinCode = service.mintEnrollmentToken("admin@gpumesh", Duration.ofMinutes(15));
        assertEquals("127.0.0.1:9444", joinCode.coordinatorAddress(), "coordinatorAddress");
        assertEquals(ca.caFingerprintSha256(), joinCode.caFingerprintSha256(), "CA fingerprint in JoinCode");
        assertEquals(clock.instant().plus(Duration.ofMinutes(15)), joinCode.expiresAt(), "JoinCode TTL");

        KeyPair nodeKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String csrPem = ClusterCertificateAuthority.createPkcs10Csr(nodeKeys, "gpu-node-1", null);

        // Bad CA fingerprint must be rejected without consuming the token
        EnrollmentException badPinEx = assertThrows(EnrollmentException.class, () ->
                service.enroll(joinCode.token(), "gpu-node-1", "windows", csrPem, "00".repeat(32)));
        assertEquals(ErrorCode.INVALID_CA_FINGERPRINT, badPinEx.errorCode(), "bad CA fingerprint error code");

        // Valid enrollment succeeds
        EnrollResult enrolled = service.enroll(
                joinCode.token(), "gpu-node-1", "windows", csrPem, joinCode.caFingerprintSha256());
        assertTrue(enrolled.nodeId() != null && !enrolled.nodeId().isBlank(), "allocated nodeId");
        X509Certificate nodeCert = ClusterCertificateAuthority.parseCertificatePem(enrolled.clientCertPem());
        nodeCert.verify(ca.caCertificate().getPublicKey());
        assertEquals(enrolled.nodeId(), ClusterCertificateAuthority.extractSpiffeNodeId(nodeCert), "SPIFFE nodeId");
        assertEquals(List.of("1.3.6.1.5.5.7.3.2"), nodeCert.getExtendedKeyUsage(), "clientAuth EKU");
        assertEquals(-1, nodeCert.getBasicConstraints(), "leaf cert CA=false");

        // Replay of single-use token must fail
        EnrollmentException replayEx = assertThrows(EnrollmentException.class, () ->
                service.enroll(joinCode.token(), "gpu-node-1", "windows", csrPem, joinCode.caFingerprintSha256()));
        assertEquals(ErrorCode.TOKEN_ALREADY_USED, replayEx.errorCode(), "replay token error code");

        // Expired token must fail
        JoinCode expiringCode = service.mintEnrollmentToken("admin@gpumesh", Duration.ofMinutes(5));
        clock.advance(Duration.ofMinutes(6));
        EnrollmentException expiredEx = assertThrows(EnrollmentException.class, () ->
                service.enroll(expiringCode.token(), "gpu-node-2", "linux", csrPem, expiringCode.caFingerprintSha256()));
        assertEquals(ErrorCode.TOKEN_EXPIRED, expiredEx.errorCode(), "expired token error code");
    }

    private static void testCertificateRenewalAndRevocation() throws Exception {
        MutableClock clock = new MutableClock(Instant.parse("2026-06-01T00:00:00Z"));
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-ca");
        NodeEnrollmentService service = new NodeEnrollmentService(
                ca, "cluster-beta", "127.0.0.1:9444", clock, 10, Duration.ofMinutes(1));

        JoinCode joinCode = service.mintEnrollmentToken("admin@gpumesh", Duration.ofMinutes(15));
        KeyPair nodeKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String initialCsr = ClusterCertificateAuthority.createPkcs10Csr(nodeKeys, "gpu-node-r", null);
        EnrollResult enrolled = service.enroll(
                joinCode.token(), "gpu-node-r", "linux", initialCsr, joinCode.caFingerprintSha256());

        // Advance 4 days (past 50% of 7-day lifetime) and renew with matching SPIFFE SAN
        clock.advance(Duration.ofDays(4));
        KeyPair rotatedKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String renewCsr = ClusterCertificateAuthority.createPkcs10Csr(
                rotatedKeys, "gpu-node-r", "spiffe://gpumesh/cluster-beta/node/" + enrolled.nodeId());
        RenewResult renewed = service.renewCertificate(enrolled.nodeId(), enrolled.serial(), renewCsr);
        assertTrue(!renewed.serial().equals(enrolled.serial()), "renewed cert gets new serial");

        X509Certificate renewedCert = ClusterCertificateAuthority.parseCertificatePem(renewed.clientCertPem());
        renewedCert.verify(ca.caCertificate().getPublicKey());
        assertEquals(enrolled.nodeId(), ClusterCertificateAuthority.extractSpiffeNodeId(renewedCert), "renewed SPIFFE nodeId");

        // Mismatched nodeId must fail
        EnrollmentException mismatchEx = assertThrows(EnrollmentException.class, () ->
                service.renewCertificate("wrong-node-id", renewed.serial(), renewCsr));
        assertEquals(ErrorCode.NOT_FOUND, mismatchEx.errorCode(), "unknown nodeId rejected");

        // Mismatched CSR SPIFFE SAN must fail
        String wrongSanCsr = ClusterCertificateAuthority.createPkcs10Csr(
                rotatedKeys, "gpu-node-r", "spiffe://gpumesh/cluster-beta/node/other-node");
        EnrollmentException wrongSanEx = assertThrows(EnrollmentException.class, () ->
                service.renewCertificate(enrolled.nodeId(), renewed.serial(), wrongSanCsr));
        assertEquals(ErrorCode.PERMISSION_DENIED, wrongSanEx.errorCode(), "mismatched SPIFFE SAN rejected");

        // Revoking the serial must block renewal with that serial
        service.revokeCertificate(renewed.serial());
        assertTrue(service.isCertificateRevoked(renewed.serial()), "serial marked revoked");
        assertTrue(service.revokedSerials().contains(renewed.serial()), "revokedSerials contains serial");

        EnrollmentException revokedSerialEx = assertThrows(EnrollmentException.class, () ->
                service.renewCertificate(enrolled.nodeId(), renewed.serial(), renewCsr));
        assertEquals(ErrorCode.PERMISSION_DENIED, revokedSerialEx.errorCode(), "revoked serial renewal rejected");

        // Revoking the node must block all certificates and future renewals
        service.revokeNode(enrolled.nodeId());
        assertTrue(service.isNodeRevoked(enrolled.nodeId()), "node marked revoked");
        assertTrue(service.isCertificateRevoked(enrolled.serial()), "node revocation revokes prior serials");

        EnrollmentException revokedNodeEx = assertThrows(EnrollmentException.class, () ->
                service.renewCertificate(enrolled.nodeId(), enrolled.serial(), renewCsr));
        assertEquals(ErrorCode.PERMISSION_DENIED, revokedNodeEx.errorCode(), "revoked node renewal rejected");
    }

    private static void testLiveLoopbackTls13Mtls() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-mtls-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, "cluster-mtls", "127.0.0.1:9444");

        // Issue server certificate
        KeyPair serverKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        X509Certificate serverCert = ca.signServerCertificate(
                serverKeys.getPublic(),
                "gpumesh-coordinator",
                Duration.ofDays(30),
                List.of("localhost"),
                List.of("127.0.0.1"));

        // Enroll a node to obtain a client certificate
        JoinCode joinCode = enrollment.mintEnrollmentToken("admin", Duration.ofMinutes(15));
        KeyPair clientKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String clientCsr = ClusterCertificateAuthority.createPkcs10Csr(clientKeys, "mtls-worker", null);
        EnrollResult enrolled = enrollment.enroll(
                joinCode.token(), "mtls-worker", "windows", clientCsr, joinCode.caFingerprintSha256());
        X509Certificate clientCert = ClusterCertificateAuthority.parseCertificatePem(enrolled.clientCertPem());

        SSLContext serverCtx = ca.createServerSslContext(serverKeys, serverCert, enrollment::isCertificateRevoked);
        SSLContext clientCtx = ca.createClientSslContext(clientKeys, clientCert);

        try (SSLServerSocket serverSocket = (SSLServerSocket) serverCtx.getServerSocketFactory()
                .createServerSocket(0, 16, InetAddress.getByName("127.0.0.1"))) {
            serverSocket.setEnabledProtocols(new String[]{"TLSv1.3"});
            serverSocket.setNeedClientAuth(true);
            int port = serverSocket.getLocalPort();

            // 1. Successful TLS 1.3 mTLS handshake + SPIFFE SAN extraction
            AtomicReference<String> serverObservedNodeId = new AtomicReference<>();
            AtomicReference<String> serverObservedProtocol = new AtomicReference<>();

            CompletableFuture<Void> serverAccept1 = CompletableFuture.runAsync(() -> {
                try (SSLSocket accepted = (SSLSocket) serverSocket.accept()) {
                    accepted.startHandshake();
                    SSLSession session = accepted.getSession();
                    serverObservedProtocol.set(session.getProtocol());
                    Certificate[] peerCerts = session.getPeerCertificates();
                    X509Certificate peerLeaf = (X509Certificate) peerCerts[0];
                    serverObservedNodeId.set(ClusterCertificateAuthority.extractSpiffeNodeId(peerLeaf));

                    InputStream in = accepted.getInputStream();
                    OutputStream out = accepted.getOutputStream();
                    int b = in.read();
                    out.write(b);
                    out.flush();
                    session.invalidate();
                } catch (Exception ex) {
                    throw new RuntimeException(ex);
                }
            });

            try (SSLSocket clientSocket = (SSLSocket) clientCtx.getSocketFactory().createSocket("127.0.0.1", port)) {
                clientSocket.setEnabledProtocols(new String[]{"TLSv1.3"});
                clientSocket.startHandshake();
                OutputStream out = clientSocket.getOutputStream();
                InputStream in = clientSocket.getInputStream();
                out.write('G');
                out.flush();
                int echoed = in.read();
                assertEquals((int) 'G', echoed, "mTLS echo byte");
            }
            serverAccept1.get(5, TimeUnit.SECONDS);
            assertEquals("TLSv1.3", serverObservedProtocol.get(), "negotiated TLS protocol");
            assertEquals(enrolled.nodeId(), serverObservedNodeId.get(), "server extracted SPIFFE nodeId");

            // 2. Revoke client serial and verify a fresh TLS 1.3 mTLS handshake fails!
            enrollment.revokeCertificate(enrolled.serial());
            SSLContext revokedClientCtx = ca.createClientSslContext(clientKeys, clientCert);
            CompletableFuture<Boolean> serverRejectedRevoked = CompletableFuture.supplyAsync(() -> {
                try (SSLSocket accepted = (SSLSocket) serverSocket.accept()) {
                    accepted.startHandshake();
                    return false;
                } catch (Exception expected) {
                    return true;
                }
            });

            boolean clientHandshakeFailed = false;
            try (SSLSocket clientSocket = (SSLSocket) revokedClientCtx.getSocketFactory().createSocket("127.0.0.1", port)) {
                clientSocket.setEnabledProtocols(new String[]{"TLSv1.3"});
                clientSocket.startHandshake();
                // In TLS 1.3, server alert may arrive on first read after Finished
                clientSocket.getOutputStream().write('X');
                clientSocket.getOutputStream().flush();
                clientSocket.getInputStream().read();
            } catch (Exception expected) {
                clientHandshakeFailed = true;
            }

            assertTrue(serverRejectedRevoked.get(5, TimeUnit.SECONDS), "server must reject revoked client cert");
            assertTrue(clientHandshakeFailed, "client connection must fail after serial revocation");
        }
    }

    private static void testPersistentCaLoadOrCreate() throws Exception {
        Path tempDir = Files.createTempDirectory("gpumesh-ca-persist-test");
        try {
            Path caDir = tempDir.resolve("ca");
            ClusterCertificateAuthority initial = ClusterCertificateAuthority.loadOrCreate(caDir, "gpumesh-persist-ca");
            Path crtPath = caDir.resolve("ca.crt.pem");
            Path keyPath = caDir.resolve("ca.key.pem");
            assertTrue(Files.isRegularFile(crtPath), "ca.crt.pem created");
            assertTrue(Files.isRegularFile(keyPath), "ca.key.pem created");

            KeyPair nodeKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
            X509Certificate nodeCert = initial.signNodeCertificate(
                    nodeKeys.getPublic(), "node-persist-1", "cluster-persist", "node-persist-1");

            ClusterCertificateAuthority reloaded = ClusterCertificateAuthority.loadOrCreate(caDir, "gpumesh-persist-ca");
            assertEquals(initial.caFingerprintSha256(), reloaded.caFingerprintSha256(),
                    "reloaded CA fingerprint matches initial");
            assertEquals(initial.caCertificatePem(), reloaded.caCertificatePem(),
                    "reloaded CA cert PEM matches initial");
            assertEquals(initial.caPrivateKeyPem(), reloaded.caPrivateKeyPem(),
                    "reloaded CA private key PEM matches initial");

            nodeCert.verify(reloaded.caCertificate().getPublicKey());

            // Partial state (only ca.crt.pem present) must throw IllegalStateException rather than overwriting
            Path partialDir = tempDir.resolve("partial-ca");
            Files.createDirectories(partialDir);
            Files.writeString(partialDir.resolve("ca.crt.pem"), initial.caCertificatePem(), StandardCharsets.UTF_8);
            assertThrows(IllegalStateException.class, () ->
                    ClusterCertificateAuthority.loadOrCreate(partialDir, "gpumesh-partial-ca"));
        } finally {
            try (var paths = Files.walk(tempDir)) {
                paths.sorted(java.util.Comparator.reverseOrder()).forEach(p -> {
                    try {
                        Files.deleteIfExists(p);
                    } catch (Exception ignored) {
                        // Best-effort temp cleanup.
                    }
                });
            }
        }
    }

    private static final class MutableClock extends Clock {
        private Instant instant;

        MutableClock(Instant initial) {
            this.instant = initial;
        }

        void advance(Duration delta) {
            this.instant = this.instant.plus(delta);
        }

        @Override
        public ZoneId getZone() {
            return ZoneOffset.UTC;
        }

        @Override
        public Clock withZone(ZoneId zone) {
            return this;
        }

        @Override
        public Instant instant() {
            return instant;
        }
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
            System.out.println("  [FAIL] " + name + " -> " + ex.getMessage());
            ex.printStackTrace(System.out);
        }
    }

    private static <T extends Throwable> T assertThrows(Class<T> expectedType, ThrowingRunnable action) {
        try {
            action.run();
        } catch (Throwable ex) {
            if (expectedType.isInstance(ex)) {
                return expectedType.cast(ex);
            }
            throw new AssertionError("Expected " + expectedType.getSimpleName() + " but got " + ex.getClass().getName(), ex);
        }
        throw new AssertionError("Expected " + expectedType.getSimpleName() + " to be thrown");
    }

    private static void assertEquals(Object expected, Object actual, String message) {
        if (!Objects.equals(expected, actual)) {
            throw new AssertionError(message + ": expected <" + expected + "> but got <" + actual + ">");
        }
    }

    private static void assertTrue(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message + ": expected true");
        }
    }

    private static void assertContains(String haystack, String needle, String message) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(message + ": expected <" + haystack + "> to contain <" + needle + ">");
        }
    }
}
