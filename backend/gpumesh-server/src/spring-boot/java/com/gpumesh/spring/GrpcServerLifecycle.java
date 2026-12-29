package com.gpumesh.spring;

import com.gpumesh.security.ClusterCertificateAuthority;

import java.io.IOException;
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
 * Starts the gRPC control-plane servers (v2.1)
 * {@code NodeEnrollment} on server-auth TLS (:9444) and {@code NodeControl} on mTLS (:9443).
 */
@Component
public class GrpcServerLifecycle implements InitializingBean, DisposableBean {

    private final GpumeshProperties properties;
    private final ClusterCertificateAuthority ca;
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
            NodeEnrollmentGrpcService enrollmentService,
            NodeControlGrpcService controlService
    ) {
        this.properties = properties;
        this.ca = ca;
        this.enrollmentService = enrollmentService;
        this.controlService = controlService;
    }

    @Override
    public void afterPropertiesSet() throws IOException {
        KeyPair serverKey = ClusterCertificateAuthority.generateEcP256KeyPair();
        X509Certificate serverCert = ca.signServerCertificate(
                serverKey.getPublic(),
                "gpumesh-coordinator",
                Duration.ofDays(30),
                List.of("localhost"),
                List.of("127.0.0.1"));
        tempDir = Files.createTempDirectory("gpumesh-grpc");
        Path certFile = tempDir.resolve("server-cert.pem");
        Path keyFile = tempDir.resolve("server-key.pem");
        Path caFile = tempDir.resolve("ca-cert.pem");
        Files.writeString(certFile, ClusterCertificateAuthority.toPem(serverCert), StandardCharsets.UTF_8);
        Files.writeString(keyFile, ClusterCertificateAuthority.toPem(serverKey.getPrivate()), StandardCharsets.UTF_8);
        Files.writeString(caFile, ca.caCertificatePem(), StandardCharsets.UTF_8);

        if (properties.getEnrollmentPort() >= 0) {
            SslContext enrollmentSsl = GrpcSslContexts.forServer(certFile.toFile(), keyFile.toFile())
                    .trustManager(caFile.toFile())
                    .clientAuth(ClientAuth.NONE)
                    .build();
            enrollmentServer = NettyServerBuilder.forAddress(new InetSocketAddress(
                            properties.getBindHost(), properties.getEnrollmentPort()))
                    .sslContext(enrollmentSsl)
                    .addService(enrollmentService)
                    .build()
                    .start();
            enrollmentPort = enrollmentServer.getPort();
        }
        if (properties.getMtlsPort() >= 0) {
            SslContext controlSsl = GrpcSslContexts.forServer(certFile.toFile(), keyFile.toFile())
                    .trustManager(caFile.toFile())
                    .clientAuth(ClientAuth.REQUIRE)
                    .build();
            controlServer = NettyServerBuilder.forAddress(new InetSocketAddress(
                            properties.getBindHost(), properties.getMtlsPort()))
                    .sslContext(controlSsl)
                    .intercept(new MtlsIdentityInterceptor())
                    .addService(controlService)
                    .build()
                    .start();
            controlPort = controlServer.getPort();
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
