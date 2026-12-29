package com.gpumesh.spring;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.gpumesh.control.v2.CoordinatorMessage;
import com.gpumesh.control.v2.EnrollRequest;
import com.gpumesh.control.v2.EnrollResponse;
import com.gpumesh.control.v2.FinishReason;
import com.gpumesh.control.v2.Heartbeat;
import com.gpumesh.control.v2.NodeControlGrpc;
import com.gpumesh.control.v2.NodeEnrollmentGrpc;
import com.gpumesh.control.v2.NodeMessage;
import com.gpumesh.control.v2.Register;
import com.gpumesh.control.v2.RenewRequest;
import com.gpumesh.control.v2.RenewResponse;
import com.gpumesh.control.v2.TokenAck;
import com.gpumesh.control.v2.TokenEvent;
import com.gpumesh.security.ClusterCertificateAuthority;

import java.net.ServerSocket;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.KeyPair;
import java.sql.Connection;
import java.sql.DriverManager;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.Statement;
import java.time.Duration;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.TimeUnit;

import io.grpc.ManagedChannel;
import io.grpc.netty.shaded.io.grpc.netty.GrpcSslContexts;
import io.grpc.netty.shaded.io.grpc.netty.NettyChannelBuilder;
import io.grpc.netty.shaded.io.netty.handler.ssl.SslContext;
import io.grpc.stub.StreamObserver;
import org.junit.jupiter.api.Test;
import org.springframework.boot.SpringApplication;
import org.springframework.boot.web.context.WebServerApplicationContext;
import org.springframework.context.ConfigurableApplicationContext;
import org.springframework.jdbc.core.JdbcTemplate;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Target 4 end-to-end integration test: Spring Boot REST/SSE + mTLS gRPC
 * ({@code NodeEnrollment}/{@code NodeControl}) + Flyway V1/V2 PostgreSQL persistence,
 * proving token batches, Idempotency-Key turn deduplication, and Last-Event-ID SSE
 * replay survive a Coordinator process restart.
 */
class SpringBootPersistenceIntegrationTest {

    private static final String ADMIN_URL = envOr("GPUMESH_TEST_ADMIN_URL", "jdbc:postgresql://127.0.0.1:5432/postgres");
    private static final String DB_NAME = envOr("GPUMESH_TEST_DB_NAME", "gpumesh_spring_it");
    private static final String DB_URL = envOr("GPUMESH_TEST_DB_URL", "jdbc:postgresql://127.0.0.1:5432/" + DB_NAME);
    private static final String DB_USER = envOr("GPUMESH_TEST_DB_USER", "postgres");
    private static final String DB_PASSWORD = envOr("GPUMESH_TEST_DB_PASSWORD", "postgres");

    @Test
    void fullStackPersistenceAndRestartRecovery() throws Exception {
        cleanDatabase();
        HttpClient http = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build();
        List<ManagedChannel> channels = new ArrayList<>();
        List<Path> tempFiles = new ArrayList<>();
        ConfigurableApplicationContext ctx1 = null;
        ConfigurableApplicationContext ctx2 = null;
        try {
            // ---- Process 1: start Spring Boot + Flyway + mTLS gRPC ----
            ctx1 = startApp();
            String baseUrl1 = "http://127.0.0.1:" + webPort(ctx1);
            JdbcTemplate jdbc1 = ctx1.getBean(JdbcTemplate.class);

            List<String> flywayVersions = jdbc1.queryForList(
                    "SELECT version FROM flyway_schema_history WHERE success = TRUE ORDER BY installed_rank",
                    String.class);
            assertTrue(flywayVersions.contains("1"), "Flyway V1 applied");
            assertTrue(flywayVersions.contains("2"), "Flyway V2 applied");
            assertTrue(tableExists(jdbc1, "nodes") && tableExists(jdbc1, "pipeline_stages")
                    && tableExists(jdbc1, "session_token_batches"), "v2.1 tables exist");

            GrpcServerLifecycle grpc1 = ctx1.getBean(GrpcServerLifecycle.class);
            ClusterCertificateAuthority ca1 = ctx1.getBean(ClusterCertificateAuthority.class);
            Path ca1File = writeTemp(tempFiles, "ca1", ca1.caCertificatePem());

            // Enrollment over server-auth TLS gRPC.
            NodeClient node1 = enrollNode(ctx1, http, baseUrl1, grpc1, ca1File, "worker-1", channels, tempFiles);
            assertEquals(1, jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM nodes WHERE id = ?::uuid", Integer.class, node1.nodeId()),
                    "enrolled node persisted");
            assertEquals(1, jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM node_certificates WHERE serial = ?", Integer.class, node1.serial()),
                    "node certificate persisted");
            Integer consumed = jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM enrollment_tokens WHERE used_at IS NOT NULL AND used_by_node = ?::uuid",
                    Integer.class,
                    node1.nodeId());
            assertEquals(1, consumed, "enrollment token persisted as consumed");

            // NodeControl mTLS stream: Register + Heartbeat.
            BlockingQueue<CoordinatorMessage> inbound1 = new LinkedBlockingQueue<>();
            StreamObserver<NodeMessage> control1 = NodeControlGrpc.newStub(node1.channel())
                    .control(new StreamObserver<>() {
                        @Override
                        public void onNext(CoordinatorMessage value) {
                            inbound1.offer(value);
                        }

                        @Override
                        public void onError(Throwable throwable) {
                        }

                        @Override
                        public void onCompleted() {
                        }
                    });
            control1.onNext(NodeMessage.newBuilder()
                    .setNodeId(node1.nodeId())
                    .setTimestampUnixMs(System.currentTimeMillis())
                    .setRegister(Register.newBuilder()
                            .setNodeName("worker-1")
                            .setPlatform("windows-x86_64")
                            .build())
                    .build());
            CoordinatorMessage registered = inbound1.poll(10, TimeUnit.SECONDS);
            assertNotNull(registered, "Register acknowledged");
            assertTrue(registered.hasRegistered(), "Registered message received");
            assertEquals(node1.nodeId(), registered.getRegistered().getNodeId());
            control1.onNext(NodeMessage.newBuilder()
                    .setNodeId(node1.nodeId())
                    .setHeartbeat(Heartbeat.newBuilder().setSeq(1))
                    .build());
            waitForNodeReady(jdbc1, node1.nodeId());
            assertEquals("READY", jdbc1.queryForObject(
                    "SELECT state FROM nodes WHERE id = ?::uuid", String.class, node1.nodeId()));
            // §17 / §22.3 rule 12: heartbeats stay in memory; steady-state heartbeats must NOT write transitions.
            Integer transitionsBeforeHb = jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM node_state_transitions WHERE node_id = ?::uuid",
                    Integer.class, node1.nodeId());
            control1.onNext(NodeMessage.newBuilder()
                    .setNodeId(node1.nodeId())
                    .setHeartbeat(Heartbeat.newBuilder().setSeq(2))
                    .build());
            control1.onNext(NodeMessage.newBuilder()
                    .setNodeId(node1.nodeId())
                    .setHeartbeat(Heartbeat.newBuilder().setSeq(3))
                    .build());
            Thread.sleep(150L);
            assertEquals(transitionsBeforeHb, jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM node_state_transitions WHERE node_id = ?::uuid",
                    Integer.class, node1.nodeId()), "steady-state heartbeats must not insert transition rows");

            // §14.3: spoofing another node's node_id on an mTLS Control stream must be rejected.
            java.util.concurrent.CountDownLatch spoofErrorLatch = new java.util.concurrent.CountDownLatch(1);
            java.util.concurrent.atomic.AtomicReference<Throwable> spoofError = new java.util.concurrent.atomic.AtomicReference<>();
            StreamObserver<NodeMessage> spoofControl = NodeControlGrpc.newStub(node1.channel())
                    .control(new StreamObserver<>() {
                        @Override
                        public void onNext(CoordinatorMessage value) {
                        }

                        @Override
                        public void onError(Throwable throwable) {
                            spoofError.set(throwable);
                            spoofErrorLatch.countDown();
                        }

                        @Override
                        public void onCompleted() {
                            spoofErrorLatch.countDown();
                        }
                    });
            spoofControl.onNext(NodeMessage.newBuilder()
                    .setNodeId(java.util.UUID.randomUUID().toString())
                    .setHeartbeat(Heartbeat.newBuilder().setSeq(1))
                    .build());
            assertTrue(spoofErrorLatch.await(10, TimeUnit.SECONDS), "spoofed node_id closes stream");
            assertNotNull(spoofError.get(), "spoofed node_id returned error");
            assertEquals(io.grpc.Status.Code.PERMISSION_DENIED,
                    io.grpc.Status.fromThrowable(spoofError.get()).getCode(),
                    "spoofed node_id rejected with PERMISSION_DENIED");

            // Pipeline persistence via REST + PipelineLifecycleManager/PipelineRepository.
            String pipelineId = java.util.UUID.randomUUID().toString();
            HttpResponse<String> pipelineResp = http.send(
                    HttpRequest.newBuilder(URI.create(baseUrl1 + "/api/v1/cluster/pipelines"))
                            .header("Content-Type", "application/json")
                            .POST(HttpRequest.BodyPublishers.ofString("""
                                    {"pipelineId":"%s","modelId":"llama-3.2-1b","modelVersion":"v1",
                                     "stages":[{"nodeId":"%s","role":"SINGLE","stageIndex":0,
                                     "startLayer":0,"endLayer":15,"backend":"mock","gpuLayers":0}]}
                                    """.formatted(pipelineId, node1.nodeId())))
                            .build(),
                    HttpResponse.BodyHandlers.ofString());
            assertEquals(201, pipelineResp.statusCode(), pipelineResp.body());
            assertEquals(1, jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM pipelines WHERE id = ?::uuid", Integer.class, pipelineId));
            assertEquals(1, jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM pipeline_stages WHERE pipeline_id = ?::uuid", Integer.class, pipelineId));

            // ---- Session + turn + token batches over REST and mTLS gRPC Tokens ----
            ObjectMapper mapper = ctx1.getBean(ObjectMapper.class);
            HttpResponse<String> sessionResp = postJson(http,
                    baseUrl1 + "/api/v1/sessions", "{\"modelId\":\"llama-3.2-1b\",\"nCtx\":256,\"seed\":42}");
            assertEquals(201, sessionResp.statusCode(), sessionResp.body());
            String sessionId = mapper.readTree(sessionResp.body()).path("sessionId").asText();
            assertFalse(sessionId.isBlank(), "sessionId returned");

            HttpResponse<String> turnResp = postJsonWithKey(http,
                    baseUrl1 + "/api/v1/sessions/" + sessionId + "/messages",
                    "turn-key-1",
                    "{\"prompt\":\"Hello\"}");
            assertEquals(202, turnResp.statusCode(), turnResp.body());
            JsonNode turnJson = mapper.readTree(turnResp.body());
            String turnId = turnJson.path("turnId").asText();
            assertEquals(1, turnJson.path("firstTokenIndex").asInt(), "first turn starts at token 1");
            assertFalse(turnJson.path("idempotent").asBoolean(), "first submit is not idempotent");

            BlockingQueue<TokenAck> acks1 = new LinkedBlockingQueue<>();
            StreamObserver<TokenEvent> tokens1 = openTokenStream(node1.channel(), acks1);
            int[] tokenIds = {65, 66, 67, 68};
            for (int i = 0; i < tokenIds.length; i++) {
                FinishReason finish = i == tokenIds.length - 1
                        ? FinishReason.FINISH_REASON_STOP_MAX_TOKENS
                        : FinishReason.FINISH_REASON_UNSPECIFIED;
                tokens1.onNext(TokenEvent.newBuilder()
                        .setSessionId(sessionId)
                        .setTurnId(turnId)
                        .setPipelineGenerationId(1L)
                        .setTokenIndex(i + 1)
                        .setTokenId(tokenIds[i])
                        .setFinishReason(finish)
                        .setTimestampUnixMs(System.currentTimeMillis())
                        .build());
                TokenAck ack = acks1.poll(10, TimeUnit.SECONDS);
                assertNotNull(ack, "TokenAck for index " + (i + 1));
                assertEquals(i + 1, ack.getCommittedThroughIndex());
            }

            assertEquals(1, jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM session_token_batches WHERE session_id = ?::uuid",
                    Integer.class, sessionId), "single flushed token batch persisted");
            assertEquals("65,66,67,68", jdbc1.queryForObject(
                    "SELECT array_to_string(token_ids, ',') FROM session_token_batches WHERE session_id = ?::uuid",
                    String.class, sessionId));
            assertEquals("MAX_TOKENS", jdbc1.queryForObject(
                    "SELECT finish_reason FROM session_turns WHERE id = ?::uuid", String.class, turnId));

            // Idempotency-Key deduplication within the same process.
            HttpResponse<String> duplicateTurn = postJsonWithKey(http,
                    baseUrl1 + "/api/v1/sessions/" + sessionId + "/messages",
                    "turn-key-1",
                    "{\"prompt\":\"Hello\"}");
            assertEquals(200, duplicateTurn.statusCode(), duplicateTurn.body());
            JsonNode dupJson = mapper.readTree(duplicateTurn.body());
            assertTrue(dupJson.path("idempotent").asBoolean(), "duplicate marked idempotent");
            assertEquals(turnId, dupJson.path("turnId").asText(), "same turn returned");
            assertEquals(1, jdbc1.queryForObject(
                    "SELECT COUNT(*) FROM session_turns WHERE session_id = ?::uuid",
                    Integer.class, sessionId), "no extra turn row");

            // SSE Last-Event-ID replay within the same process.
            HttpResponse<String> sse1 = getSse(http,
                    baseUrl1 + "/api/v1/sessions/" + sessionId + "/stream",
                    sessionId + ":1");
            assertEquals(200, sse1.statusCode(), sse1.body());
            assertEquals(3, countOccurrences(sse1.body(), "event: token"), "tokens 2..4 replayed");
            assertFalse(sse1.body().contains("\"tokenIndex\":1,"), "token 1 not replayed");
            assertTrue(sse1.body().contains("event: complete"), "complete event sent");
            assertTrue(sse1.body().contains("MAX_TOKENS"), "finish reason replayed");

            control1.onCompleted();
            node1.channel().shutdownNow();
            channels.remove(node1.channel());
            ctx1.close();
            ctx1 = null;

            // ---- Process 2: restart against the same PostgreSQL database ----
            ctx2 = startApp();
            String baseUrl2 = "http://127.0.0.1:" + webPort(ctx2);
            JdbcTemplate jdbc2 = ctx2.getBean(JdbcTemplate.class);
            ObjectMapper mapper2 = ctx2.getBean(ObjectMapper.class);

            assertEquals(1, jdbc2.queryForObject(
                    "SELECT COUNT(*) FROM session_token_batches WHERE session_id = ?::uuid",
                    Integer.class, sessionId), "token batches survived restart");

            // Last-Event-ID SSE replay from restored PostgreSQL state.
            HttpResponse<String> sse2 = getSse(http,
                    baseUrl2 + "/api/v1/sessions/" + sessionId + "/stream",
                    sessionId + ":1");
            assertEquals(200, sse2.statusCode(), sse2.body());
            assertEquals(3, countOccurrences(sse2.body(), "event: token"),
                    "tokens 2..4 replayed after restart");
            assertFalse(sse2.body().contains("\"tokenIndex\":1,"), "token 1 not replayed after restart");
            assertTrue(sse2.body().contains("\"tokenIndex\":2"), "token 2 present");
            assertTrue(sse2.body().contains("\"tokenIndex\":4"), "token 4 present");
            assertTrue(sse2.body().contains("event: complete"), "complete event after restart");
            assertTrue(sse2.body().contains("MAX_TOKENS"), "finish reason after restart");

            // Idempotency-Key deduplication after restart.
            HttpResponse<String> duplicateAfterRestart = postJsonWithKey(http,
                    baseUrl2 + "/api/v1/sessions/" + sessionId + "/messages",
                    "turn-key-1",
                    "{\"prompt\":\"Hello\"}");
            assertEquals(200, duplicateAfterRestart.statusCode(), duplicateAfterRestart.body());
            JsonNode dup2 = mapper2.readTree(duplicateAfterRestart.body());
            assertTrue(dup2.path("idempotent").asBoolean(), "duplicate idempotent after restart");
            assertEquals(turnId, dup2.path("turnId").asText(), "original turnId from DB");
            assertEquals(1, jdbc2.queryForObject(
                    "SELECT COUNT(*) FROM session_turns WHERE session_id = ?::uuid",
                    Integer.class, sessionId), "turn count unchanged after restart");

            // New turn continues strictly above token_index_reserved (1024 -> 1025) after restart (§15.1).
            HttpResponse<String> turn2Resp = postJsonWithKey(http,
                    baseUrl2 + "/api/v1/sessions/" + sessionId + "/messages",
                    "turn-key-2",
                    "{\"prompt\":\"Again\"}");
            assertEquals(202, turn2Resp.statusCode(), turn2Resp.body());
            JsonNode turn2Json = mapper2.readTree(turn2Resp.body());
            String turnId2 = turn2Json.path("turnId").asText();
            assertNotEquals(turnId, turnId2, "new turn id");
            assertEquals(1025, turn2Json.path("firstTokenIndex").asInt(),
                    "new turn resumes above token_index_reserved (1024) after restart");

            // Re-enroll on the restarted process and push the next token over mTLS gRPC.
            GrpcServerLifecycle grpc2 = ctx2.getBean(GrpcServerLifecycle.class);
            ClusterCertificateAuthority ca2 = ctx2.getBean(ClusterCertificateAuthority.class);
            Path ca2File = writeTemp(tempFiles, "ca2", ca2.caCertificatePem());
            NodeClient node2 = enrollNode(ctx2, http, baseUrl2, grpc2, ca2File, "worker-2", channels, tempFiles);
            RenewRequest renewReq = RenewRequest.newBuilder()
                    .setNodeId(node2.nodeId())
                    .setCurrentSerial(node2.serial())
                    .setCsrPem(com.google.protobuf.ByteString.copyFromUtf8(
                            ClusterCertificateAuthority.createPkcs10Csr(
                                    node2.keyPair(),
                                    "worker-2",
                                    "spiffe://gpumesh/gpumesh-local/node/" + node2.nodeId())))
                    .build();
            RenewResponse renewResp = NodeControlGrpc.newBlockingStub(node2.channel())
                    .withDeadlineAfter(10, TimeUnit.SECONDS)
                    .renewCertificate(renewReq);
            // Renewal requires the CSR SPIFFE SAN to match the authenticated node; the CSR above
            // uses the node id, so renewal succeeds unless the node cert is rejected.
            assertTrue(renewResp.getAccepted(), "mTLS RenewCertificate accepted: " + renewResp.getError());

            BlockingQueue<TokenAck> acks2 = new LinkedBlockingQueue<>();
            StreamObserver<TokenEvent> tokens2 = openTokenStream(node2.channel(), acks2);
            tokens2.onNext(TokenEvent.newBuilder()
                    .setSessionId(sessionId)
                    .setTurnId(turnId2)
                    .setPipelineGenerationId(1L)
                    .setTokenIndex(1025)
                    .setTokenId(69)
                    .setFinishReason(FinishReason.FINISH_REASON_STOP_EOS)
                    .setTimestampUnixMs(System.currentTimeMillis())
                    .build());
            TokenAck ack1025 = acks2.poll(10, TimeUnit.SECONDS);
            assertNotNull(ack1025, "TokenAck for token 1025 after restart");
            assertEquals(1025, ack1025.getCommittedThroughIndex());
            assertEquals(2, jdbc2.queryForObject(
                    "SELECT COUNT(*) FROM session_token_batches WHERE session_id = ?::uuid",
                    Integer.class, sessionId), "second batch persisted after restart");
            assertEquals(1025, jdbc2.queryForObject(
                    "SELECT first_token_index FROM session_token_batches WHERE session_id = ?::uuid AND first_token_index = 1025",
                    Integer.class, sessionId));
            assertEquals("EOS_TOKEN", jdbc2.queryForObject(
                    "SELECT finish_reason FROM session_turns WHERE id = ?::uuid", String.class, turnId2));
            assertEquals(2, jdbc2.queryForObject(
                    "SELECT COUNT(*) FROM session_turns WHERE session_id = ?::uuid",
                    Integer.class, sessionId));

            // Revoke node2 and confirm subsequent mTLS calls are rejected with PERMISSION_DENIED.
            HttpResponse<String> revokeResp = postJson(http,
                    baseUrl2 + "/api/v1/nodes/" + node2.nodeId() + "/revoke", "{}");
            assertEquals(200, revokeResp.statusCode(), revokeResp.body());
            boolean rejectedAfterRevoke = false;
            try {
                NodeControlGrpc.newBlockingStub(node2.channel())
                        .withDeadlineAfter(5, TimeUnit.SECONDS)
                        .renewCertificate(renewReq);
            } catch (io.grpc.StatusRuntimeException ex) {
                rejectedAfterRevoke = ex.getStatus().getCode() == io.grpc.Status.Code.PERMISSION_DENIED;
            }
            assertTrue(rejectedAfterRevoke, "revoked node rejected with PERMISSION_DENIED");

            tokens2.onCompleted();
            node2.channel().shutdownNow();
            channels.remove(node2.channel());
            System.out.println("[PASS] Target 4 Spring Boot + mTLS gRPC + Flyway PostgreSQL persistence/restart test");
        } finally {
            for (ManagedChannel channel : channels) {
                channel.shutdownNow();
            }
            if (ctx1 != null) {
                ctx1.close();
            }
            if (ctx2 != null) {
                ctx2.close();
            }
            for (Path path : tempFiles) {
                Files.deleteIfExists(path);
            }
        }
    }

    private static ConfigurableApplicationContext startApp() throws Exception {
        SpringApplication app = new SpringApplication(GpumeshSpringBootApplication.class);
        Map<String, Object> overrides = new HashMap<>();
        overrides.put("server.port", "0");
        overrides.put("spring.datasource.url", DB_URL);
        overrides.put("spring.datasource.username", DB_USER);
        overrides.put("spring.datasource.password", DB_PASSWORD);
        overrides.put("gpumesh.spring.mtls-port", String.valueOf(freePort()));
        overrides.put("gpumesh.spring.enrollment-port", String.valueOf(freePort()));
        overrides.put("logging.level.root", "WARN");
        String[] args = overrides.entrySet().stream()
                .map(entry -> "--" + entry.getKey() + "=" + entry.getValue())
                .toArray(String[]::new);
        return app.run(args);
    }

    private record NodeClient(String nodeId, String serial, KeyPair keyPair, ManagedChannel channel) {
    }

    private static NodeClient enrollNode(
            ConfigurableApplicationContext ctx,
            HttpClient http,
            String baseUrl,
            GrpcServerLifecycle grpc,
            Path caFile,
            String nodeName,
            List<ManagedChannel> channels,
            List<Path> tempFiles
    ) throws Exception {
        HttpResponse<String> tokenResp = http.send(
                HttpRequest.newBuilder(URI.create(baseUrl + "/api/v1/nodes/enrollment-tokens"))
                        .POST(HttpRequest.BodyPublishers.noBody())
                        .build(),
                HttpResponse.BodyHandlers.ofString());
        assertEquals(200, tokenResp.statusCode(), tokenResp.body());
        ObjectMapper mapper = ctx.getBean(ObjectMapper.class);
        JsonNode tokenJson = mapper.readTree(tokenResp.body());
        String token = tokenJson.path("token").asText();
        String caPin = tokenJson.path("caFingerprintSha256").asText();

        KeyPair nodeKey = ClusterCertificateAuthority.generateEcP256KeyPair();
        String csrPem = ClusterCertificateAuthority.createPkcs10Csr(
                nodeKey,
                nodeName,
                "spiffe://gpumesh/gpumesh-local/node/worker");
        SslContext enrollSsl = GrpcSslContexts.forClient()
                .trustManager(caFile.toFile())
                .build();
        ManagedChannel enrollChannel = NettyChannelBuilder
                .forAddress("127.0.0.1", grpc.enrollmentPort())
                .sslContext(enrollSsl)
                .build();
        channels.add(enrollChannel);
        EnrollResponse enrollResponse = NodeEnrollmentGrpc.newBlockingStub(enrollChannel)
                .withDeadlineAfter(10, TimeUnit.SECONDS)
                .enroll(EnrollRequest.newBuilder()
                        .setEnrollmentToken(token)
                        .setNodeName(nodeName)
                        .setPlatform("windows-x86_64")
                        .setCsrPem(com.google.protobuf.ByteString.copyFromUtf8(csrPem))
                        .setPinnedCaSha256(caPin)
                        .setDaemonVersion("2.1.0")
                        .build());
        assertTrue(enrollResponse.getAccepted(),
                "Enroll accepted: " + enrollResponse.getError().getCode() + " " + enrollResponse.getError().getMessage());
        enrollChannel.shutdownNow();
        channels.remove(enrollChannel);

        Path clientCertFile = writeTemp(tempFiles, nodeName + "-cert",
                enrollResponse.getClientCertificatePem().toStringUtf8());
        Path clientKeyFile = writeTemp(tempFiles, nodeName + "-key",
                ClusterCertificateAuthority.toPem(nodeKey.getPrivate()));
        SslContext mtlsSsl = GrpcSslContexts.forClient()
                .trustManager(caFile.toFile())
                .keyManager(clientCertFile.toFile(), clientKeyFile.toFile())
                .build();
        ManagedChannel controlChannel = NettyChannelBuilder
                .forAddress("127.0.0.1", grpc.mtlsPort())
                .sslContext(mtlsSsl)
                .build();
        channels.add(controlChannel);
        return new NodeClient(enrollResponse.getNodeId(), enrollResponse.getCertificateSerial(), nodeKey, controlChannel);
    }

    private static StreamObserver<TokenEvent> openTokenStream(
            ManagedChannel channel,
            BlockingQueue<TokenAck> acks
    ) {
        return NodeControlGrpc.newStub(channel).tokens(new StreamObserver<>() {
            @Override
            public void onNext(TokenAck value) {
                acks.offer(value);
            }

            @Override
            public void onError(Throwable throwable) {
            }

            @Override
            public void onCompleted() {
            }
        });
    }

    private static void waitForNodeReady(JdbcTemplate jdbc, String nodeId) throws InterruptedException {
        for (int i = 0; i < 40; i++) {
            String state = jdbc.queryForObject(
                    "SELECT state FROM nodes WHERE id = ?::uuid", String.class, nodeId);
            if ("READY".equals(state)) {
                return;
            }
            Thread.sleep(100L);
        }
    }

    private static boolean tableExists(JdbcTemplate jdbc, String table) {
        Integer count = jdbc.queryForObject(
                "SELECT COUNT(*) FROM information_schema.tables WHERE table_schema = 'public' AND table_name = ?",
                Integer.class,
                table);
        return count != null && count > 0;
    }

    private static HttpResponse<String> postJson(HttpClient http, String url, String body) throws Exception {
        return http.send(
                HttpRequest.newBuilder(URI.create(url))
                        .header("Content-Type", "application/json")
                        .POST(HttpRequest.BodyPublishers.ofString(body))
                        .build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static HttpResponse<String> postJsonWithKey(
            HttpClient http,
            String url,
            String idempotencyKey,
            String body
    ) throws Exception {
        return http.send(
                HttpRequest.newBuilder(URI.create(url))
                        .header("Content-Type", "application/json")
                        .header("Idempotency-Key", idempotencyKey)
                        .POST(HttpRequest.BodyPublishers.ofString(body))
                        .build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static HttpResponse<String> getSse(HttpClient http, String url, String lastEventId) throws Exception {
        return http.send(
                HttpRequest.newBuilder(URI.create(url))
                        .header("Last-Event-ID", lastEventId)
                        .header("Accept", "text/event-stream")
                        .GET()
                        .build(),
                HttpResponse.BodyHandlers.ofString());
    }

    private static int countOccurrences(String text, String needle) {
        int count = 0;
        int index = 0;
        while ((index = text.indexOf(needle, index)) >= 0) {
            count++;
            index += needle.length();
        }
        return count;
    }

    private static int webPort(ConfigurableApplicationContext ctx) {
        WebServerApplicationContext web = (WebServerApplicationContext) ctx;
        return web.getWebServer().getPort();
    }

    private static int freePort() throws Exception {
        try (ServerSocket socket = new ServerSocket(0)) {
            return socket.getLocalPort();
        }
    }

    private static Path writeTemp(List<Path> tempFiles, String prefix, String content) throws Exception {
        Path file = Files.createTempFile("gpumesh-" + prefix + "-", ".pem");
        Files.writeString(file, content, StandardCharsets.UTF_8);
        tempFiles.add(file);
        return file;
    }

    private static void cleanDatabase() throws Exception {
        try (Connection admin = DriverManager.getConnection(ADMIN_URL, DB_USER, DB_PASSWORD);
             PreparedStatement check = admin.prepareStatement("SELECT 1 FROM pg_database WHERE datname = ?")) {
            check.setString(1, DB_NAME);
            boolean exists;
            try (ResultSet rs = check.executeQuery()) {
                exists = rs.next();
            }
            if (!exists) {
                try (Statement create = admin.createStatement()) {
                    create.execute("CREATE DATABASE " + DB_NAME);
                }
            }
        }
        try (Connection db = DriverManager.getConnection(DB_URL, DB_USER, DB_PASSWORD);
             Statement statement = db.createStatement()) {
            statement.execute("DROP SCHEMA public CASCADE");
            statement.execute("CREATE SCHEMA public");
        }
    }

    private static String envOr(String name, String fallback) {
        String value = System.getenv(name);
        return value == null || value.isBlank() ? fallback : value;
    }
}
