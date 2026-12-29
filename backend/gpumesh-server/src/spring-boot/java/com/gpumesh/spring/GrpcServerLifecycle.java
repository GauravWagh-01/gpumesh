package com.gpumesh.spring;

import com.gpumesh.control.NodeManager;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.NodeEnrollmentService;

import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyPair;
import java.security.cert.X509Certificate;
import java.time.Duration;
import java.util.Comparator;
import java.util.List;

import io.grpc.Server;
import io.grpc.netty.shaded.io.grpc.netty.GrpcSslContexts;
import io.grpc.netty.shaded.io.grpc.netty.NettyServerBuilder;
import io.grpc.netty.shaded.io.netty.handler.ssl.ClientAuth;
import io.grpc.netty.shaded.io.netty.handler.ssl.SslContext;
import org.springframework.beans.factory.DisposableBean;
import org.springframework.beans.factory.InitializingBean;
import org.springframework.stereotype.Component;

/**
 * Starts the gRPC control-plane servers (v2.1, ADR-024):
 * {@code NodeEnrollment} on TLS 1.3 server-auth (:9444) and {@code NodeControl} on TLS 1.3 mTLS (:9443).
 */
@Component
public class GrpcServerLifecycle implements InitializingBean, DisposableBean {

    private final GpumeshProperties properties;
    private final ClusterCertificateAuthority ca;
    private final NodeEnrollmentService nodeEnrollmentService;
    private final NodeManager nodeManager;
    private final NodeEnrollmentGrpcService enrollmentService;
    private final NodeControlGrpcService controlService;

    private Server enrollmentServer;
    private Server controlServer;
    private int enrollmentPort = -1;
    private int controlPort = -1;
    private Path tempDir;

    public GrpcServerLifecycle(
            GpumeshProperties properties,
            ClusterCertificateAuthority ca,
            NodeEnrollmentService nodeEnrollmentService,
            NodeManager nodeManager,
            NodeEnrollmentGrpcService enrollmentService,
            NodeControlGrpcService controlService
    ) {
        this.properties = properties;
        this.ca = ca;
        this.nodeEnrollmentService = nodeEnrollmentService;
        this.nodeManager = nodeManager;
        this.enrollmentService = enrollmentService;
        this.controlService = controlService;
    }

    @Override
    public void afterPropertiesSet() throws IOException {
        String bindHost = properties.getBindHost() == null || properties.getBindHost().isBlank()
                ? "127.0.0.1"
                : properties.getBindHost().trim();
        List<String> dnsSans = isIpLiteral(bindHost)
                ? List.of("localhost")
                : List.of("localhost", bindHost);
        List<String> ipSans = isIpLiteral(bindHost) && !"127.0.0.1".equals(bindHost)
                ? List.of("127.0.0.1", bindHost)
                : List.of("127.0.0.1");

        KeyPair serverKey = ClusterCertificateAuthority.generateEcP256KeyPair();
        X509Certificate serverCert = ca.signServerCertificate(
                serverKey.getPublic(),
                "gpumesh-coordinator",
                Duration.ofDays(30),
                dnsSans,
                ipSans);
        tempDir = Files.createTempDirectory("gpumesh-grpc");
        Path certFile = tempDir.resolve("server-cert.pem");
        Path keyFile = tempDir.resolve("server-key.pem");
        Path caFile = tempDir.resolve("ca-cert.pem");
        Files.writeString(
                certFile,
                ClusterCertificateAuthority.toPem(serverCert) + ca.caCertificatePem(),
                StandardCharsets.UTF_8);
        Files.writeString(keyFile, ClusterCertificateAuthority.toPem(serverKey.getPrivate()), StandardCharsets.UTF_8);
        Files.writeString(caFile, ca.caCertificatePem(), StandardCharsets.UTF_8);

        if (properties.getEnrollmentPort() >= 0) {
            SslContext enrollmentSsl = GrpcSslContexts.forServer(certFile.toFile(), keyFile.toFile())
                    .trustManager(caFile.toFile())
                    .protocols("TLSv1.3")
                    .clientAuth(ClientAuth.NONE)
                    .build();
            enrollmentServer = NettyServerBuilder.forAddress(new InetSocketAddress(
                            bindHost, properties.getEnrollmentPort()))
                    .sslContext(enrollmentSsl)
                    .addService(enrollmentService)
                    .build()
                    .start();
            enrollmentPort = enrollmentServer.getPort();
        }
        if (properties.getMtlsPort() >= 0) {
            SslContext controlSsl = GrpcSslContexts.forServer(certFile.toFile(), keyFile.toFile())
                    .trustManager(caFile.toFile())
                    .protocols("TLSv1.3")
                    .clientAuth(ClientAuth.REQUIRE)
                    .build();
            controlServer = NettyServerBuilder.forAddress(new InetSocketAddress(
                            bindHost, properties.getMtlsPort()))
                    .sslContext(controlSsl)
                    .intercept(new MtlsIdentityInterceptor(nodeEnrollmentService, nodeManager))
                    .addService(controlService)
                    .build()
                    .start();
            controlPort = controlServer.getPort();
        }
    }

    private static boolean isIpLiteral(String host) {
        if (host.indexOf(':') >= 0) {
            return true;
        }
        String[] parts = host.split("\\.");
        if (parts.length != 4) {
            return false;
        }
        for (String part : parts) {
            try {
                int v = Integer.parseInt(part);
                if (v < 0 || v > 255) {
                    return false;
                }
            } catch (NumberFormatException ex) {
                return false;
            }
        }
        try {
            InetAddress.getByName(host);
            return true;
        } catch (IOException ex) {
            return false;
        }
    }

    /** Bound NodeEnrollment gRPC port, or {@code -1} when disabled. */
    public int enrollmentPort() {
        return enrollmentPort;
    }

    /** Bound mTLS NodeControl gRPC port, or {@code -1} when disabled. */
    public int mtlsPort() {
        return controlPort;
    }

    @Override
    public void destroy() {
        shutdown(controlServer);
        shutdown(enrollmentServer);
        controlServer = null;
        enrollmentServer = null;
        if (tempDir != null) {
            try (var paths = Files.walk(tempDir)) {
                paths.sorted(Comparator.reverseOrder()).forEach(path -> {
                    try {
                        Files.deleteIfExists(path);
                    } catch (IOException ignored) {
                        // Best-effort temp cleanup.
                    }
                });
            } catch (IOException ignored) {
                // Best-effort temp cleanup.
            }
            tempDir = null;
        }
    }

    private static void shutdown(Server server) {
        if (server == null) {
            return;
        }
        server.shutdown();
        try {
            server.awaitTermination(2, java.util.concurrent.TimeUnit.SECONDS);
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
            server.shutdownNow();
        }
    }
}
