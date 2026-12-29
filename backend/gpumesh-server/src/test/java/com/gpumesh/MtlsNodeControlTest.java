package com.gpumesh;

import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.JobOrchestrator.JobDispatch;
import com.gpumesh.control.JobOrchestrator.JobSubmissionResult;
import com.gpumesh.control.MtlsNodeControlServer;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.LinkProbeMetric;
import com.gpumesh.control.NodeManager.NodeCapabilities;
import com.gpumesh.control.NodeManager.NodeState;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.NodeManager.ProtocolVersions;
import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.RemoteDaemonDispatcher;
import com.gpumesh.control.PipelineLifecycleManager.AllocatePhase;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.PipelineState;
import com.gpumesh.control.PipelineLifecycleManager.SecurityMode;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.SessionSnapshot;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.DomainTypes.PipelineAssignment;
import com.gpumesh.model.DomainTypes.SamplingConfig;
import com.gpumesh.model.DomainTypes.SessionState;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.DomainTypes.StopConfig;
import com.gpumesh.model.DomainTypes.TokenEvent;
import com.gpumesh.model.DomainTypes.WorkerSnapshot;
import com.gpumesh.model.DomainTypes.WorkerState;
import com.gpumesh.scheduler.PipelineScheduler;
import com.gpumesh.security.ClusterCertificateAuthority;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.EnrollResult;
import com.gpumesh.security.NodeEnrollmentService.JoinCode;
import com.gpumesh.telemetry.TelemetryHub;
import com.gpumesh.tokenizer.ByteTokenizerService;

import javax.net.ssl.SSLContext;
import javax.net.ssl.SSLSocket;
import java.io.EOFException;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.security.KeyPair;
import java.security.cert.X509Certificate;
import java.time.Duration;
import java.time.Instant;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.BooleanSupplier;

/**
 * Standalone Java 25 test suite for {@link MtlsNodeControlServer}.
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class MtlsNodeControlTest {

    private static final long MIB = 1024L * 1024L;
    private static final long GIB = 1024L * MIB;
    private static final String CLUSTER_ID = "cluster-v2-test";

    private static int passed = 0;
    private static int failed = 0;

    private MtlsNodeControlTest() {
    }

    public static void main(String[] args) {
        System.out.println("=== GPUmesh mTLS Node Control Server Test (Java " + System.getProperty("java.version") + ") ===");

        run("1. Loopback TLS 1.3 mTLS enrollment, Register -> READY, Heartbeat, and Leaving -> OFFLINE",
                MtlsNodeControlTest::testEnrollmentRegisterAndHeartbeat);
        run("2. AssignPipeline & AllocateSession push -> CommandResult advances LOADING->ACTIVE and PREPARE->COMMIT",
                MtlsNodeControlTest::testAssignPipelineAndAllocateSessionAcks);
        run("3. TokenEvent (including signed int32 token IDs) -> TokenCommitManager commits and replies TokenAck",
                MtlsNodeControlTest::testTokenEventAndTokenAck);
        run("4. Immediate StageFailure -> PipelineLifecycleManager FAILED & JobOrchestrator immediate recovery",
                MtlsNodeControlTest::testImmediateStageFailureRecovery);
        run("5. Node/certificate revocation + disconnectNode -> subsequent TLS 1.3 mTLS reconnect fails handshake",
                MtlsNodeControlTest::testRevocationRejectsReconnect);
        run("6. RenewCertificate over TLS 1.3 mTLS (valid rotation + RevocationList broadcast + mismatched SAN rejected)",
                MtlsNodeControlTest::testRenewCertificateOverMtlsAndRevocationBroadcast);
        run("7. revokeNodeAndBroadcast disconnects stream, fails pipelines, and broadcasts RevocationList",
                MtlsNodeControlTest::testRevokeNodeAndBroadcastFailsPipelinesAndDisconnects);
        run("8. ProbePeer push and inbound ProbeResult records LinkProbeMetric with authenticated sourceNodeId",
                MtlsNodeControlTest::testSendProbePeerAndInboundProbeResult);
        run("9. SUBMIT_TURN CommandResult does not falsely trigger markStageActivated and data endpoints propagate in AssignPipeline",
                MtlsNodeControlTest::testSubmitTurnCommandResultAndDataEndpoints);
        run("10. RemoteDaemonDispatcher end-to-end: AssignPipeline -> PREPARE -> COMMIT -> SubmitTurn -> TokenEvent -> COMPLETED",
                MtlsNodeControlTest::testRemoteDaemonDispatcherEndToEndAndCancel);

        System.out.println("=== Summary: " + passed + " passed, " + failed + " failed ===");
        if (failed > 0) {
            System.exit(1);
        }
    }

    private record EnrolledClient(String nodeId, KeyPair keys, X509Certificate cert, SSLContext sslContext) {
    }

    private static EnrolledClient enrollNode(
            ClusterCertificateAuthority ca,
            NodeEnrollmentService enrollment,
            String nodeName,
            String platform
    ) {
        JoinCode joinCode = enrollment.mintEnrollmentToken("admin", Duration.ofMinutes(15));
        KeyPair keys = ClusterCertificateAuthority.generateEcP256KeyPair();
        String csr = ClusterCertificateAuthority.createPkcs10Csr(keys, nodeName, null);
        EnrollResult res = enrollment.enroll(joinCode.token(), nodeName, platform, csr, joinCode.caFingerprintSha256());
        X509Certificate cert = ClusterCertificateAuthority.parseCertificatePem(res.clientCertPem());
        SSLContext ctx = ca.createClientSslContext(keys, cert);
        return new EnrolledClient(res.nodeId(), keys, cert, ctx);
    }

    private static SSLSocket connectMtls(EnrolledClient client, int port) throws IOException {
        SSLSocket socket = (SSLSocket) client.sslContext().getSocketFactory().createSocket("127.0.0.1", port);
        socket.setEnabledProtocols(new String[]{"TLSv1.3"});
        socket.setSoTimeout(5_000);
        socket.startHandshake();
        return socket;
    }

    private static void sendRegisterFrame(SSLSocket socket, String nodeName, String platform) throws IOException {
        String registerJson = "{"
                + "\"type\":\"Register\","
                + "\"nodeName\":\"" + nodeName + "\","
                + "\"platform\":\"" + platform + "\","
                + "\"capabilities\":{"
                + "\"os\":\"windows\","
                + "\"arch\":\"x86_64\","
                + "\"cpuCores\":16,"
                + "\"ramTotalBytes\":34359738368,"
                + "\"ramAvailableBytes\":25769803776,"
                + "\"gpuName\":\"RTX 4090\","
                + "\"gpuVendor\":\"NVIDIA\","
                + "\"computeBackend\":\"cuda\","
                + "\"vramTotalBytes\":25769803776,"
                + "\"vramAvailableBytes\":21474836480,"
                + "\"networkBandwidthBps\":10000000000,"
                + "\"diskCacheTotalBytes\":107374182400,"
                + "\"diskCacheAvailableBytes\":85899345920,"
                + "\"supportedDataTypes\":[\"FP16\",\"BF16\"],"
                + "\"maxConcurrentSessions\":8"
                + "},"
                + "\"protocolVersions\":{"
                + "\"daemonVersion\":\"2.1.0\","
                + "\"engineVersion\":\"2.1.0\","
                + "\"llamaCppCommit\":\"abc1234\","
                + "\"ipcVersion\":1,"
                + "\"controlVersion\":2,"
                + "\"gpmsVersion\":1"
                + "},"
                + "\"cachedArtifacts\":[{"
                + "\"modelId\":\"llama-3-8b\","
                + "\"modelVersion\":\"1.0.0\","
                + "\"manifestSha256\":\"deadbeef\","
                + "\"hasGlobalTensors\":true,"
                + "\"cachedLayers\":[0,1,2,3],"
                + "\"cacheBytesUsed\":1073741824"
                + "}]"
                + "}";
        writeFrame(socket.getOutputStream(), registerJson);
    }

    private static void testEnrollmentRegisterAndHeartbeat() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, null, null, null, CLUSTER_ID)) {
            server.start();
            int port = server.boundPort();
            assertTrue(port > 0, "server boundPort > 0");

            EnrolledClient node = enrollNode(ca, enrollment, "gpu-node-1", "windows-x86_64");
            try (SSLSocket socket = connectMtls(node, port)) {
                sendRegisterFrame(socket, "gpu-node-1", "windows-x86_64");

                String registered = readFrame(socket.getInputStream());
                assertContains(registered, "\"type\":\"Registered\"", "Registered type");
                assertContains(registered, "\"nodeId\":\"" + node.nodeId() + "\"", "Registered nodeId");
                assertContains(registered, "\"heartbeatMs\":2000", "Registered heartbeatMs");
                assertContains(registered, "\"leaseMs\":15000", "Registered leaseMs");

                assertTrue(server.isNodeConnected(node.nodeId()), "node connected after Register");
                assertEquals(1, server.connectedNodeCount(), "connectedNodeCount == 1");

                NodeView readyView = nodeManager.getNode(node.nodeId()).orElseThrow();
                assertEquals(NodeState.READY, readyView.state(), "NodeManager transitioned to READY");
                assertEquals("RTX 4090", readyView.capabilities().gpuName(), "capabilities stored");
                assertEquals(2, readyView.protocolVersions().controlVersion(), "protocolVersions stored");
                assertEquals(1, readyView.cachedArtifacts().size(), "cachedArtifacts stored");

                String hbJson = "{"
                        + "\"type\":\"Heartbeat\","
                        + "\"seq\":42,"
                        + "\"resources\":{"
                        + "\"cpuUtilizationPct\":37.5,"
                        + "\"ramUsedBytes\":8589934592,"
                        + "\"gpuUtilizationPct\":84.2,"
                        + "\"vramUsedBytes\":12884901888,"
                        + "\"gpuTemperatureC\":68.5,"
                        + "\"networkTxBps\":125000000,"
                        + "\"networkRxBps\":98000000"
                        + "},"
                        + "\"workers\":[{"
                        + "\"workerId\":\"w-0\","
                        + "\"pipelineId\":\"pipe-hb\","
                        + "\"pipelineGenerationId\":1,"
                        + "\"activeSessions\":2,"
                        + "\"queueDepth\":1,"
                        + "\"kvUsedBytes\":536870912,"
                        + "\"restartCount\":0,"
                        + "\"quarantined\":false"
                        + "}]"
                        + "}";
                writeFrame(socket.getOutputStream(), hbJson);

                awaitCondition(() -> nodeManager.getNode(node.nodeId())
                        .map(v -> v.lastHeartbeatSeq() == 42L)
                        .orElse(false), "heartbeat seq 42 observed");

                NodeView hbView = nodeManager.getNode(node.nodeId()).orElseThrow();
                assertEquals(42L, hbView.lastHeartbeatSeq(), "lastHeartbeatSeq updated");
                assertEquals(84.2, hbView.latestResources().gpuUtilizationPct(), "gpuUtilizationPct updated");
                assertEquals(1, hbView.workerStatuses().size(), "workerStatuses updated");
                assertEquals("w-0", hbView.workerStatuses().getFirst().workerId(), "workerId recorded");

                // Leaving transitions node to OFFLINE and closes connection
                writeFrame(socket.getOutputStream(), "{\"type\":\"Leaving\",\"deadlineMs\":1000,\"reason\":\"shutdown\"}");
                awaitCondition(() -> !server.isNodeConnected(node.nodeId()), "node disconnected after Leaving");
                assertEquals(NodeState.OFFLINE, nodeManager.getNode(node.nodeId()).orElseThrow().state(),
                        "Leaving transitions node to OFFLINE");
            }
        }
    }

    private static void testAssignPipelineAndAllocateSessionAcks() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();
        PipelineLifecycleManager lifecycle = new PipelineLifecycleManager();

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, lifecycle, null, null, CLUSTER_ID)) {
            server.start();
            int port = server.boundPort();

            EnrolledClient nodeA = enrollNode(ca, enrollment, "node-a", "linux-x86_64");
            EnrolledClient nodeB = enrollNode(ca, enrollment, "node-b", "linux-x86_64");

            try (SSLSocket sockA = connectMtls(nodeA, port);
                 SSLSocket sockB = connectMtls(nodeB, port)) {
                sendRegisterFrame(sockA, "node-a", "linux-x86_64");
                sendRegisterFrame(sockB, "node-b", "linux-x86_64");
                assertContains(readFrame(sockA.getInputStream()), "\"type\":\"Registered\"", "nodeA Registered");
                assertContains(readFrame(sockB.getInputStream()), "\"type\":\"Registered\"", "nodeB Registered");

                List<StageSpec> stages = List.of(
                        new StageSpec(nodeA.nodeId(), "worker-0", StageRole.FIRST, 0, 0, 15, "cuda", 16),
                        new StageSpec(nodeB.nodeId(), "worker-1", StageRole.LAST, 1, 16, 31, "cuda", 16));
                PipelineRecord created = lifecycle.createPipeline("pipe-mtls-1", "llama-3-8b", "1.0.0", stages);
                PipelineRecord loading = lifecycle.beginLoading("pipe-mtls-1", "cmd-assign-1");
                assertEquals(PipelineState.LOADING, loading.state(), "pipeline in LOADING");

                assertTrue(server.sendAssignPipeline(nodeA.nodeId(), "cmd-assign-1", loading), "AssignPipeline -> A");
                assertTrue(server.sendAssignPipeline(nodeB.nodeId(), "cmd-assign-1", loading), "AssignPipeline -> B");

                String pushA = readFrame(sockA.getInputStream());
                String pushB = readFrame(sockB.getInputStream());
                assertContains(pushA, "\"type\":\"AssignPipeline\"", "nodeA received AssignPipeline");
                assertContains(pushA, "\"securityMode\":\"MTLS\"", "AssignPipeline defaults to securityMode MTLS");
                assertContains(pushB, "\"pipelineId\":\"pipe-mtls-1\"", "nodeB received pipelineId");
                assertContains(pushB, "\"securityMode\":\"MTLS\"", "nodeB received securityMode MTLS");

                // Verify SecurityMode.MTLS is enforced exclusively (GPMA removed in v2-M2 exit)
                assertEquals(1, SecurityMode.values().length, "only SecurityMode.MTLS exists");
                assertEquals(SecurityMode.MTLS, SecurityMode.values()[0], "sole SecurityMode is MTLS");
                PipelineRecord explicitMtls = lifecycle.createPipeline(
                        "pipe-mtls-2", "llama-3-8b", "1.0.0", stages, SecurityMode.MTLS);
                assertEquals(SecurityMode.MTLS, explicitMtls.securityMode(), "pipeline created with MTLS");
                PipelineRecord explicitLoading = lifecycle.beginLoading("pipe-mtls-2", "cmd-assign-mtls-2");
                assertEquals(SecurityMode.MTLS, explicitLoading.securityMode(), "beginLoading preserves MTLS");
                assertTrue(server.sendAssignPipeline(nodeA.nodeId(), "cmd-assign-mtls-2", explicitLoading),
                        "AssignPipeline MTLS -> A");
                String pushMtls2 = readFrame(sockA.getInputStream());
                assertContains(pushMtls2, "\"pipelineId\":\"pipe-mtls-2\"", "nodeA received pipe-mtls-2");
                assertContains(pushMtls2, "\"securityMode\":\"MTLS\"", "AssignPipeline enforces securityMode MTLS");

                // Stage 0 acks LOAD_SHARD -> still LOADING
                writeFrame(sockA.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"cmd-assign-1\","
                        + "\"commandType\":\"LOAD_SHARD\","
                        + "\"pipelineId\":\"pipe-mtls-1\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":0,"
                        + "\"success\":true"
                        + "}");
                Thread.sleep(50);
                assertEquals(PipelineState.LOADING,
                        lifecycle.getPipeline("pipe-mtls-1").orElseThrow().state(),
                        "remains LOADING until stage 1 acks");

                // Stage 1 acks LOAD_SHARD -> LOADING -> ACTIVE
                writeFrame(sockB.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"cmd-assign-1\","
                        + "\"commandType\":\"LOAD_SHARD\","
                        + "\"pipelineId\":\"pipe-mtls-1\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":1,"
                        + "\"success\":true"
                        + "}");
                awaitCondition(() -> lifecycle.getPipeline("pipe-mtls-1")
                        .map(r -> r.state() == PipelineState.ACTIVE)
                        .orElse(false), "pipeline transitions LOADING -> ACTIVE");

                // AllocateSession PREPARE -> COMMIT barrier
                lifecycle.prepareSession("sess-mtls-1", "pipe-mtls-1", created.generation());
                assertTrue(server.sendAllocateSession(
                        nodeA.nodeId(), "cmd-alloc-p1", "sess-mtls-1", 1L, "pipe-mtls-1", 1L, AllocatePhase.PREPARE),
                        "AllocateSession PREPARE -> A");
                assertTrue(server.sendAllocateSession(
                        nodeB.nodeId(), "cmd-alloc-p1", "sess-mtls-1", 1L, "pipe-mtls-1", 1L, AllocatePhase.PREPARE),
                        "AllocateSession PREPARE -> B");

                assertContains(readFrame(sockA.getInputStream()), "\"phase\":\"PREPARE\"", "A got PREPARE");
                assertContains(readFrame(sockB.getInputStream()), "\"phase\":\"PREPARE\"", "B got PREPARE");

                writeFrame(sockA.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"cmd-alloc-p1\","
                        + "\"commandType\":\"ALLOCATE_SESSION\","
                        + "\"pipelineId\":\"pipe-mtls-1\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":0,"
                        + "\"sessionId\":\"sess-mtls-1\","
                        + "\"phase\":\"PREPARE\","
                        + "\"success\":true"
                        + "}");
                writeFrame(sockB.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"cmd-alloc-p1\","
                        + "\"commandType\":\"ALLOCATE_SESSION\","
                        + "\"pipelineId\":\"pipe-mtls-1\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":1,"
                        + "\"sessionId\":\"sess-mtls-1\","
                        + "\"phase\":\"PREPARE\","
                        + "\"success\":true"
                        + "}");
                Thread.sleep(60);
                assertEquals(AllocatePhase.PREPARE,
                        lifecycle.getSessionPhase("sess-mtls-1").orElseThrow(),
                        "session phase stays PREPARE until COMMIT");

                assertTrue(server.sendAllocateSession(
                        nodeA.nodeId(), "cmd-alloc-c1", "sess-mtls-1", 1L, "pipe-mtls-1", 1L, AllocatePhase.COMMIT),
                        "AllocateSession COMMIT -> A");
                assertContains(readFrame(sockA.getInputStream()), "\"phase\":\"COMMIT\"", "A got COMMIT");

                writeFrame(sockA.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"cmd-alloc-c1\","
                        + "\"commandType\":\"ALLOCATE_SESSION\","
                        + "\"pipelineId\":\"pipe-mtls-1\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":0,"
                        + "\"sessionId\":\"sess-mtls-1\","
                        + "\"phase\":\"COMMIT\","
                        + "\"success\":true"
                        + "}");

                awaitCondition(() -> lifecycle.getSessionPhase("sess-mtls-1")
                        .map(p -> p == AllocatePhase.COMMIT)
                        .orElse(false), "session phase advances PREPARE -> COMMIT");
            }
        }
    }

    private static void testTokenEventAndTokenAck() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();
        TokenCommitManager tokenCommit = new TokenCommitManager((_, _) -> {}, (_, _, _, _, _) -> {});

        tokenCommit.createSession("sess-tok-1", 3L);
        tokenCommit.startTurn("sess-tok-1", "turn-1");

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, null, tokenCommit, null, CLUSTER_ID)) {
            server.start();
            EnrolledClient node = enrollNode(ca, enrollment, "last-stage-node", "linux-x86_64");

            try (SSLSocket socket = connectMtls(node, server.boundPort())) {
                sendRegisterFrame(socket, "last-stage-node", "linux-x86_64");
                assertContains(readFrame(socket.getInputStream()), "\"type\":\"Registered\"", "Registered");

                int[] tokenIds = new int[]{0, 128001, Integer.MAX_VALUE};
                for (int i = 0; i < tokenIds.length; i++) {
                    long idx = i + 1L;
                    String finish = (i == tokenIds.length - 1) ? "EOS_TOKEN" : "UNSPECIFIED";
                    String evJson = "{"
                            + "\"type\":\"TokenEvent\","
                            + "\"sessionId\":\"sess-tok-1\","
                            + "\"turnId\":\"turn-1\","
                            + "\"generation\":3,"
                            + "\"tokenIndex\":" + idx + ","
                            + "\"tokenId\":" + tokenIds[i] + ","
                            + "\"finishReason\":\"" + finish + "\""
                            + "}";
                    writeFrame(socket.getOutputStream(), evJson);

                    String ack = readFrame(socket.getInputStream());
                    assertContains(ack, "\"type\":\"TokenAck\"", "TokenAck type");
                    assertContains(ack, "\"sessionId\":\"sess-tok-1\"", "TokenAck sessionId");
                    assertContains(ack, "\"generation\":3", "TokenAck generation");
                    assertContains(ack, "\"committedThroughIndex\":" + idx, "TokenAck committedThroughIndex=" + idx);
                }

                // Stale generation TokenEvent must not advance committedThroughIndex
                String staleJson = "{"
                        + "\"type\":\"TokenEvent\","
                        + "\"sessionId\":\"sess-tok-1\","
                        + "\"turnId\":\"turn-1\","
                        + "\"generation\":2,"
                        + "\"tokenIndex\":4,"
                        + "\"tokenId\":42,"
                        + "\"finishReason\":\"UNSPECIFIED\""
                        + "}";
                writeFrame(socket.getOutputStream(), staleJson);
                String staleAck = readFrame(socket.getInputStream());
                assertContains(staleAck, "\"committedThroughIndex\":3", "stale TokenEvent keeps committedThroughIndex=3");

                SessionSnapshot snap = tokenCommit.snapshot("sess-tok-1");
                assertEquals(3L, snap.lastCommitted(), "TokenCommitManager lastCommitted == 3");
                assertEquals(1L, snap.staleDropCount(), "staleDropCount == 1");
            }
        }
    }

    private static void testImmediateStageFailureRecovery() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();
        PipelineLifecycleManager lifecycle = new PipelineLifecycleManager();
        JobOrchestrator orchestrator = new JobOrchestrator(new PipelineScheduler(), new TelemetryHub());

        // 3 GiB VRAM each for a ~4.375 GiB model => scheduler splits across 2 workers, leaving 1 spare for recovery
        Instant now = Instant.now();
        for (int i = 0; i < 3; i++) {
            orchestrator.registerWorker(new WorkerSnapshot(
                    "w-" + i,
                    WorkerState.AVAILABLE,
                    3L * GIB,
                    0L,
                    16L * GIB,
                    16L * GIB,
                    0,
                    4,
                    "127.0.0.1",
                    5000 + i,
                    now), "cuda");
        }

        List<JobDispatch> dispatches = new CopyOnWriteArrayList<>();
        CountDownLatch recoveryLatch = new CountDownLatch(2);
        orchestrator.setDispatcher(dispatch -> {
            dispatches.add(dispatch);
            recoveryLatch.countDown();
        });

        JobSubmissionResult sub = orchestrator.submitJob(
                "llama-3-8b",
                "Recover immediately on StageFailure",
                16,
                4L * GIB,
                128L * MIB,
                256L * MIB,
                SamplingConfig.greedyDefault(),
                new StopConfig(List.of(2), 8, List.of()));
        String orchSessionId = sub.sessionId();
        PipelineAssignment initialPipeline = sub.pipeline();
        assertTrue(initialPipeline.stages().size() >= 2, "initial pipeline spans >= 2 workers");
        String failingWorkerId = initialPipeline.stages().getLast().workerId();
        int failingStageIdx = initialPipeline.stages().getLast().stageId();

        // Record one committed token so recovery replay preserves it
        orchestrator.recordTokenEvent(
                orchSessionId,
                new TokenEvent(101, 0, false, FinishReason.UNSPECIFIED, Instant.now()),
                "Hello");

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, lifecycle, null, orchestrator, CLUSTER_ID)) {
            server.start();
            EnrolledClient node = enrollNode(ca, enrollment, "stage-fail-node", "linux-x86_64");

            List<StageSpec> pipeStages = List.of(
                    new StageSpec(node.nodeId(), initialPipeline.stages().getFirst().workerId(),
                            StageRole.FIRST, 0, 0, 7, "cuda", 8),
                    new StageSpec(node.nodeId(), failingWorkerId,
                            StageRole.LAST, failingStageIdx, 8, 15, "cuda", 8));
            lifecycle.createPipeline("pipe-fail-1", "llama-3-8b", "1.0.0", pipeStages);
            lifecycle.beginLoading("pipe-fail-1", "cmd-load-fail");
            lifecycle.markStageActivated("pipe-fail-1", 0, 1L);
            lifecycle.markStageActivated("pipe-fail-1", failingStageIdx, 1L);
            assertEquals(PipelineState.ACTIVE, lifecycle.getPipeline("pipe-fail-1").orElseThrow().state(),
                    "pipeline ACTIVE before StageFailure");

            try (SSLSocket socket = connectMtls(node, server.boundPort())) {
                sendRegisterFrame(socket, "stage-fail-node", "linux-x86_64");
                assertContains(readFrame(socket.getInputStream()), "\"type\":\"Registered\"", "Registered");

                // Send immediate StageFailure (must recover immediately without waiting for heartbeat timeout)
                String stageFailJson = "{"
                        + "\"type\":\"StageFailure\","
                        + "\"pipelineId\":\"pipe-fail-1\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":" + failingStageIdx + ","
                        + "\"workerId\":\"" + failingWorkerId + "\","
                        + "\"reason\":\"worker_sigsegv\","
                        + "\"exitCode\":139,"
                        + "\"quarantined\":true,"
                        + "\"affectedSessionIds\":[\"" + orchSessionId + "\"]"
                        + "}";
                writeFrame(socket.getOutputStream(), stageFailJson);

                assertTrue(recoveryLatch.await(2, TimeUnit.SECONDS),
                        "JobOrchestrator recovery dispatch triggered immediately on StageFailure");
                awaitCondition(() -> lifecycle.getPipeline("pipe-fail-1")
                        .map(r -> r.state() == PipelineState.FAILED)
                        .orElse(false), "PipelineLifecycleManager transitioned to FAILED");

                assertEquals(2, dispatches.size(), "initial + recovery dispatch captured");
                JobDispatch recovered = dispatches.get(1);
                assertEquals(1, recovered.pipeline().pipelineEpoch(), "recovery pipelineEpoch == 1");
                assertEquals(1, recovered.sequencePosOffset(), "committed token offset preserved");
                assertTrue(recovered.pipeline().stages().stream().noneMatch(s -> s.workerId().equals(failingWorkerId)),
                        "recovery pipeline excludes failed worker");
                assertEquals(SessionState.PREFILLING, orchestrator.getSessionState(orchSessionId).orElseThrow(),
                        "recovered session back in PREFILLING");
                assertTrue(nodeManager.getNode(node.nodeId()).orElseThrow().quarantined(),
                        "quarantined flag reflected in NodeManager");
            }
        }
    }

    private static void testRevocationRejectsReconnect() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, null, null, null, CLUSTER_ID)) {
            server.start();
            int port = server.boundPort();
            EnrolledClient node = enrollNode(ca, enrollment, "revokable-node", "windows-x86_64");

            try (SSLSocket socket = connectMtls(node, port)) {
                sendRegisterFrame(socket, "revokable-node", "windows-x86_64");
                assertContains(readFrame(socket.getInputStream()), "\"type\":\"Registered\"", "initial Registered");
                assertTrue(server.isNodeConnected(node.nodeId()), "connected before revocation");

                // Revoke node in NodeEnrollmentService & disconnect active stream
                enrollment.revokeNode(node.nodeId());
                nodeManager.revokeNode(node.nodeId());
                assertTrue(server.disconnectNode(node.nodeId()), "disconnectNode returned true");
                assertTrue(!server.isNodeConnected(node.nodeId()), "node no longer connected");
            }

            // Fresh TLS 1.3 mTLS reconnect with revoked node/cert must fail
            boolean reconnectFailed = false;
            try (SSLSocket retry = (SSLSocket) node.sslContext().getSocketFactory().createSocket("127.0.0.1", port)) {
                retry.setEnabledProtocols(new String[]{"TLSv1.3"});
                retry.setSoTimeout(3_000);
                retry.startHandshake();
                // In TLS 1.3, server alert after CertificateVerify can arrive on first frame I/O
                sendRegisterFrame(retry, "revokable-node", "windows-x86_64");
                readFrame(retry.getInputStream());
            } catch (IOException expected) {
                reconnectFailed = true;
            }
            assertTrue(reconnectFailed, "revoked node TLS 1.3 mTLS reconnect must fail");
            assertTrue(!server.isNodeConnected(node.nodeId()), "revoked node remains disconnected");
        }
    }

    private static void testRenewCertificateOverMtlsAndRevocationBroadcast() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, null, null, null, CLUSTER_ID)) {
            server.start();
            int port = server.boundPort();

            EnrolledClient nodeA = enrollNode(ca, enrollment, "renew-node-a", "linux-x86_64");
            EnrolledClient nodeB = enrollNode(ca, enrollment, "renew-node-b", "linux-x86_64");
            String oldSerialA = ClusterCertificateAuthority.formatSerialHex(nodeA.cert().getSerialNumber());

            nodeManager.enrollNode(nodeA.nodeId(), "renew-node-a", "linux-x86_64");
            nodeManager.rotateNodeCertificate(nodeA.nodeId(), oldSerialA,
                    ClusterCertificateAuthority.toPem(nodeA.cert()));

            try (SSLSocket sockA = connectMtls(nodeA, port);
                 SSLSocket sockB = connectMtls(nodeB, port)) {
                sendRegisterFrame(sockA, "renew-node-a", "linux-x86_64");
                sendRegisterFrame(sockB, "renew-node-b", "linux-x86_64");
                assertContains(readFrame(sockA.getInputStream()), "\"type\":\"Registered\"", "A Registered");
                assertContains(readFrame(sockB.getInputStream()), "\"type\":\"Registered\"", "B Registered");

                // 1. Mismatched CSR SPIFFE SAN (node-b SAN sent over node-a mTLS stream) -> PERMISSION_DENIED
                KeyPair badKeys = ClusterCertificateAuthority.generateEcP256KeyPair();
                String mismatchedCsr = ClusterCertificateAuthority.createPkcs10Csr(
                        badKeys, "renew-node-b", "spiffe://gpumesh/" + CLUSTER_ID + "/node/" + nodeB.nodeId());
                String badRenewJson = "{"
                        + "\"type\":\"RenewCertificate\","
                        + "\"commandId\":\"renew-bad-1\","
                        + "\"csrPem\":\"" + escapeJson(mismatchedCsr) + "\""
                        + "}";
                writeFrame(sockA.getOutputStream(), badRenewJson);

                String badReply = readFrame(sockA.getInputStream());
                assertContains(badReply, "\"type\":\"CertificateRenewed\"", "bad renew type");
                assertContains(badReply, "\"success\":false", "bad renew rejected");
                assertContains(badReply, "\"errorCode\":\"PERMISSION_DENIED\"", "bad renew PERMISSION_DENIED");
                assertTrue(!enrollment.isCertificateRevoked(oldSerialA), "old serial still valid after rejected renew");
                assertEquals(oldSerialA, nodeManager.requireNodeView(nodeA.nodeId()).activeCertSerial(),
                        "NodeManager activeCertSerial unchanged after rejected renew");

                // 2. Valid CSR for caller's SPIFFE ID -> CertificateRenewed + old serial revoked + RevocationList broadcast
                KeyPair newKeysA = ClusterCertificateAuthority.generateEcP256KeyPair();
                String validCsr = ClusterCertificateAuthority.createPkcs10Csr(
                        newKeysA, "renew-node-a", "spiffe://gpumesh/" + CLUSTER_ID + "/node/" + nodeA.nodeId());
                String goodRenewJson = "{"
                        + "\"type\":\"RenewCertificate\","
                        + "\"commandId\":\"renew-ok-1\","
                        + "\"csrPem\":\"" + escapeJson(validCsr) + "\""
                        + "}";
                writeFrame(sockA.getOutputStream(), goodRenewJson);

                String goodReply = readFrame(sockA.getInputStream());
                assertContains(goodReply, "\"type\":\"CertificateRenewed\"", "renew reply type");
                assertContains(goodReply, "\"success\":true", "renew succeeded");
                assertContains(goodReply, "\"nodeId\":\"" + nodeA.nodeId() + "\"", "renew nodeId");
                assertContains(goodReply, "\"previousSerial\":\"" + oldSerialA + "\"", "renew previousSerial");
                assertContains(goodReply, "\"certificatePem\":\"-----BEGIN CERTIFICATE-----", "renew cert PEM");

                String newSerialA = extractJsonString(goodReply, "serial");
                String newCertPemA = extractJsonString(goodReply, "certificatePem");
                assertTrue(newSerialA != null && !newSerialA.isBlank(), "newSerialA present");
                assertTrue(!oldSerialA.equals(newSerialA), "newSerialA differs from oldSerialA");
                assertTrue(enrollment.isCertificateRevoked(oldSerialA), "oldSerialA revoked in enrollment");
                assertTrue(!enrollment.isCertificateRevoked(newSerialA), "newSerialA not revoked");
                assertEquals(newSerialA, nodeManager.requireNodeView(nodeA.nodeId()).activeCertSerial(),
                        "NodeManager activeCertSerial rotated");

                // Second connected node receives RevocationList containing oldSerialA
                String revListB = readFrame(sockB.getInputStream());
                assertContains(revListB, "\"type\":\"RevocationList\"", "nodeB received RevocationList");
                assertContains(revListB, "\"" + oldSerialA + "\"", "RevocationList includes oldSerialA");

                // New cert can connect via mTLS; old cert reconnect fails
                X509Certificate newCertA = ClusterCertificateAuthority.parseCertificatePem(newCertPemA);
                EnrolledClient renewedClientA = new EnrolledClient(
                        nodeA.nodeId(), newKeysA, newCertA, ca.createClientSslContext(newKeysA, newCertA));
                try (SSLSocket newSockA = connectMtls(renewedClientA, port)) {
                    sendRegisterFrame(newSockA, "renew-node-a", "linux-x86_64");
                    assertContains(readFrame(newSockA.getInputStream()), "\"type\":\"Registered\"",
                            "renewed cert connects cleanly");
                }

                boolean oldCertRejected = false;
                try (SSLSocket staleSock = (SSLSocket) nodeA.sslContext().getSocketFactory()
                        .createSocket("127.0.0.1", port)) {
                    staleSock.setEnabledProtocols(new String[]{"TLSv1.3"});
                    staleSock.setSoTimeout(3_000);
                    staleSock.startHandshake();
                    sendRegisterFrame(staleSock, "renew-node-a", "linux-x86_64");
                    readFrame(staleSock.getInputStream());
                } catch (IOException expected) {
                    oldCertRejected = true;
                }
                assertTrue(oldCertRejected, "revoked old certificate rejected on new mTLS connection");
            }
        }
    }

    private static void testRevokeNodeAndBroadcastFailsPipelinesAndDisconnects() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();
        PipelineLifecycleManager lifecycle = new PipelineLifecycleManager();

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, lifecycle, null, null, CLUSTER_ID)) {
            server.start();
            int port = server.boundPort();

            EnrolledClient nodeA = enrollNode(ca, enrollment, "rev-pipe-a", "linux-x86_64");
            EnrolledClient nodeB = enrollNode(ca, enrollment, "rev-pipe-b", "linux-x86_64");
            String serialA = ClusterCertificateAuthority.formatSerialHex(nodeA.cert().getSerialNumber());

            try (SSLSocket sockA = connectMtls(nodeA, port);
                 SSLSocket sockB = connectMtls(nodeB, port)) {
                sendRegisterFrame(sockA, "rev-pipe-a", "linux-x86_64");
                sendRegisterFrame(sockB, "rev-pipe-b", "linux-x86_64");
                assertContains(readFrame(sockA.getInputStream()), "\"type\":\"Registered\"", "A Registered");
                assertContains(readFrame(sockB.getInputStream()), "\"type\":\"Registered\"", "B Registered");

                List<StageSpec> abStages = List.of(
                        new StageSpec(nodeA.nodeId(), "w-a", StageRole.FIRST, 0, 0, 15, "cuda", 16),
                        new StageSpec(nodeB.nodeId(), "w-b", StageRole.LAST, 1, 16, 31, "cuda", 16));
                lifecycle.createPipeline("pipe-active-ab", "llama-3-8b", "1.0.0", abStages);
                lifecycle.beginLoading("pipe-active-ab", "cmd-ab");
                lifecycle.markStageActivated("pipe-active-ab", 0, 1L);
                lifecycle.markStageActivated("pipe-active-ab", 1, 1L);

                List<StageSpec> aStages = List.of(
                        new StageSpec(nodeA.nodeId(), "w-a2", StageRole.SINGLE, 0, 0, 31, "cuda", 32));
                lifecycle.createPipeline("pipe-loading-a", "llama-3-8b", "1.0.0", aStages);
                lifecycle.beginLoading("pipe-loading-a", "cmd-a");

                List<StageSpec> bStages = List.of(
                        new StageSpec(nodeB.nodeId(), "w-b2", StageRole.SINGLE, 0, 0, 31, "cuda", 32));
                lifecycle.createPipeline("pipe-active-b", "llama-3-8b", "1.0.0", bStages);
                lifecycle.beginLoading("pipe-active-b", "cmd-b");
                lifecycle.markStageActivated("pipe-active-b", 0, 1L);

                List<PipelineRecord> failedPipes = server.revokeNodeAndBroadcast(nodeA.nodeId(), "admin_revoke");
                assertEquals(2, failedPipes.size(), "2 pipelines using nodeA failed");
                assertEquals(PipelineState.FAILED,
                        lifecycle.getPipeline("pipe-active-ab").orElseThrow().state(), "pipe-active-ab FAILED");
                assertEquals(PipelineState.FAILED,
                        lifecycle.getPipeline("pipe-loading-a").orElseThrow().state(), "pipe-loading-a FAILED");
                assertEquals(PipelineState.ACTIVE,
                        lifecycle.getPipeline("pipe-active-b").orElseThrow().state(), "unrelated pipe-active-b ACTIVE");

                assertTrue(!server.isNodeConnected(nodeA.nodeId()), "nodeA disconnected");
                assertTrue(enrollment.isNodeRevoked(nodeA.nodeId()), "nodeA revoked in enrollment");
                assertTrue(nodeManager.requireNodeView(nodeA.nodeId()).certificateRevoked(),
                        "nodeA revoked in NodeManager");

                String revListB = readFrame(sockB.getInputStream());
                assertContains(revListB, "\"type\":\"RevocationList\"", "nodeB received RevocationList");
                assertContains(revListB, "\"" + nodeA.nodeId() + "\"", "RevocationList includes nodeA id");
                assertContains(revListB, "\"" + serialA + "\"", "RevocationList includes nodeA serial");

                boolean sockAClosed = false;
                try {
                    readFrame(sockA.getInputStream());
                } catch (IOException expected) {
                    sockAClosed = true;
                }
                assertTrue(sockAClosed, "nodeA stream closed by server");
            }
        }
    }

    private static void testSendProbePeerAndInboundProbeResult() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, null, null, null, CLUSTER_ID)) {
            server.start();
            EnrolledClient nodeA = enrollNode(ca, enrollment, "probe-node-a", "linux-x86_64");

            try (SSLSocket sockA = connectMtls(nodeA, server.boundPort())) {
                sendRegisterFrame(sockA, "probe-node-a", "linux-x86_64");
                assertContains(readFrame(sockA.getInputStream()), "\"type\":\"Registered\"", "Registered");

                assertTrue(server.sendProbePeer(nodeA.nodeId(), "probe-cmd-1", "node-peer-b", "10.0.0.2", 5001),
                        "sendProbePeer returns true");
                String probeReq = readFrame(sockA.getInputStream());
                assertContains(probeReq, "\"type\":\"ProbePeer\"", "ProbePeer type");
                assertContains(probeReq, "\"commandId\":\"probe-cmd-1\"", "ProbePeer commandId");
                assertContains(probeReq, "\"targetNodeId\":\"node-peer-b\"", "ProbePeer targetNodeId");
                assertContains(probeReq, "\"targetHost\":\"10.0.0.2\"", "ProbePeer targetHost");
                assertContains(probeReq, "\"targetPort\":5001", "ProbePeer targetPort");

                // Send ProbeResult back over mTLS stream (sourceNodeId comes strictly from conn.nodeId)
                String probeResultJson = "{"
                        + "\"type\":\"ProbeResult\","
                        + "\"targetNodeId\":\"node-peer-b\","
                        + "\"rttMs\":2.35,"
                        + "\"bandwidthMbps\":9800.0,"
                        + "\"packetLossPct\":0.05"
                        + "}";
                writeFrame(sockA.getOutputStream(), probeResultJson);

                awaitCondition(() -> !nodeManager.getLinkProbesFrom(nodeA.nodeId()).isEmpty(),
                        "LinkProbeMetric recorded from mTLS ProbeResult");
                LinkProbeMetric recorded = nodeManager.getLinkProbesFrom(nodeA.nodeId()).getFirst();
                assertEquals(nodeA.nodeId(), recorded.sourceNodeId(), "sourceNodeId matches authenticated nodeA");
                assertEquals("node-peer-b", recorded.targetNodeId(), "targetNodeId matches");
                assertEquals(2.35, recorded.rttMs(), "rttMs matches");
                assertEquals(9800.0, recorded.bandwidthMbps(), "bandwidthMbps matches");
                assertEquals(0.05, recorded.packetLossPct(), "packetLossPct matches");
            }
        }
    }

    private static void sendRegisterFrameWithDataEndpoint(
            SSLSocket socket,
            String nodeName,
            String platform,
            String dataAdvertiseHost,
            int dataPort,
            long vramTotalBytes,
            long vramAvailableBytes
    ) throws IOException {
        String registerJson = "{"
                + "\"type\":\"Register\","
                + "\"nodeName\":\"" + nodeName + "\","
                + "\"platform\":\"" + platform + "\","
                + "\"dataAdvertiseHost\":\"" + dataAdvertiseHost + "\","
                + "\"dataPort\":" + dataPort + ","
                + "\"capabilities\":{"
                + "\"os\":\"linux\","
                + "\"arch\":\"x86_64\","
                + "\"cpuCores\":16,"
                + "\"ramTotalBytes\":34359738368,"
                + "\"ramAvailableBytes\":25769803776,"
                + "\"gpuName\":\"RTX 4090\","
                + "\"gpuVendor\":\"NVIDIA\","
                + "\"computeBackend\":\"cuda\","
                + "\"vramTotalBytes\":" + vramTotalBytes + ","
                + "\"vramAvailableBytes\":" + vramAvailableBytes + ","
                + "\"networkBandwidthBps\":10000000000,"
                + "\"diskCacheTotalBytes\":107374182400,"
                + "\"diskCacheAvailableBytes\":85899345920,"
                + "\"supportedDataTypes\":[\"FP16\",\"BF16\"],"
                + "\"maxConcurrentSessions\":8"
                + "},"
                + "\"protocolVersions\":{"
                + "\"daemonVersion\":\"2.1.0\","
                + "\"engineVersion\":\"2.1.0\","
                + "\"llamaCppCommit\":\"abc1234\","
                + "\"ipcVersion\":1,"
                + "\"controlVersion\":2,"
                + "\"gpmsVersion\":1"
                + "}"
                + "}";
        writeFrame(socket.getOutputStream(), registerJson);
    }

    private static void testSubmitTurnCommandResultAndDataEndpoints() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();
        PipelineLifecycleManager lifecycle = new PipelineLifecycleManager();

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, lifecycle, null, null, CLUSTER_ID)) {
            server.start();
            EnrolledClient node = enrollNode(ca, enrollment, "submit-turn-node", "linux-x86_64");

            try (SSLSocket socket = connectMtls(node, server.boundPort())) {
                sendRegisterFrameWithDataEndpoint(
                        socket, "submit-turn-node", "linux-x86_64", "10.20.30.40", 5101, 24L * GIB, 20L * GIB);
                assertContains(readFrame(socket.getInputStream()), "\"type\":\"Registered\"", "Registered");

                MtlsNodeControlServer.PeerEndpoint ep = server.getNodeDataEndpoint(node.nodeId()).orElseThrow();
                assertEquals("10.20.30.40", ep.host(), "dataHost recorded");
                assertEquals(5101, ep.port(), "dataPort recorded");

                List<StageSpec> stages = List.of(
                        new StageSpec(node.nodeId(), "w-0", StageRole.SINGLE, 0, 0, 15, "cuda", 16));
                lifecycle.createPipeline("pipe-loading-only", "llama-3-8b", "1.0.0", stages);
                PipelineRecord loading = lifecycle.beginLoading("pipe-loading-only", "cmd-load-only");

                assertTrue(server.sendAssignPipeline(node.nodeId(), "cmd-load-only", loading),
                        "AssignPipeline sent");
                String assignFrame = readFrame(socket.getInputStream());
                assertContains(assignFrame, "\"dataHost\":\"10.20.30.40\"", "AssignPipeline includes dataHost");
                assertContains(assignFrame, "\"dataPort\":5101", "AssignPipeline includes dataPort");

                // A SUBMIT_TURN CommandResult referencing the LOADING pipeline must NOT trigger markStageActivated!
                var waiter = server.expectCommandResult(node.nodeId(), "cmd-turn-1");
                writeFrame(socket.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"cmd-turn-1\","
                        + "\"commandType\":\"SUBMIT_TURN\","
                        + "\"pipelineId\":\"pipe-loading-only\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":0,"
                        + "\"sessionId\":\"sess-x\","
                        + "\"success\":true"
                        + "}");
                MtlsNodeControlServer.CommandResultEvent res = waiter.get(3, TimeUnit.SECONDS);
                assertTrue(res.success(), "SUBMIT_TURN waiter completed");
                assertEquals("SUBMIT_TURN", res.commandType(), "commandType preserved");
                assertEquals(PipelineState.LOADING,
                        lifecycle.getPipeline("pipe-loading-only").orElseThrow().state(),
                        "SUBMIT_TURN CommandResult must not falsely mark pipeline ACTIVE");
            }
        }
    }

    private static void testRemoteDaemonDispatcherEndToEndAndCancel() throws Exception {
        ClusterCertificateAuthority ca = ClusterCertificateAuthority.createSelfSigned("gpumesh-test-ca");
        NodeEnrollmentService enrollment = new NodeEnrollmentService(ca, CLUSTER_ID, "127.0.0.1:9444");
        NodeManager nodeManager = new NodeManager();
        PipelineLifecycleManager lifecycle = new PipelineLifecycleManager();
        TokenCommitManager tokenCommit = new TokenCommitManager((_, _) -> {}, (_, _, _, _, _) -> {});
        JobOrchestrator orchestrator = new JobOrchestrator(
                new PipelineScheduler(), new TelemetryHub(), new ByteTokenizerService());

        try (MtlsNodeControlServer server = new MtlsNodeControlServer(
                "127.0.0.1", 0, ca, enrollment, nodeManager, lifecycle, tokenCommit, orchestrator, CLUSTER_ID);
             RemoteDaemonDispatcher dispatcher = new RemoteDaemonDispatcher(
                     orchestrator, server, nodeManager, lifecycle, tokenCommit, Duration.ofSeconds(5))) {
            server.start();
            orchestrator.setDispatcher(dispatcher);
            int port = server.boundPort();

            EnrolledClient nodeA = enrollNode(ca, enrollment, "remote-node-a", "linux-x86_64");
            EnrolledClient nodeB = enrollNode(ca, enrollment, "remote-node-b", "linux-x86_64");

            try (SSLSocket sockA = connectMtls(nodeA, port);
                 SSLSocket sockB = connectMtls(nodeB, port)) {
                // 3 GiB VRAM each for a ~4.375 GiB model -> scheduler splits across both nodes (FIRST + LAST)
                sendRegisterFrameWithDataEndpoint(
                        sockA, "remote-node-a", "linux-x86_64", "10.0.1.10", 5201, 3L * GIB, 3L * GIB);
                sendRegisterFrameWithDataEndpoint(
                        sockB, "remote-node-b", "linux-x86_64", "10.0.1.11", 5202, 3L * GIB, 3L * GIB);
                assertContains(readFrame(sockA.getInputStream()), "\"type\":\"Registered\"", "nodeA Registered");
                assertContains(readFrame(sockB.getInputStream()), "\"type\":\"Registered\"", "nodeB Registered");

                int synced = dispatcher.syncConnectedNodes();
                assertEquals(2, synced, "2 connected AVAILABLE nodes synced");

                JobSubmissionResult sub = orchestrator.submitJob(
                        "llama-3-8b",
                        "Hi",
                        16,
                        4L * GIB,
                        128L * MIB,
                        256L * MIB,
                        SamplingConfig.greedyDefault(),
                        new StopConfig(List.of(2), 4, List.of()));
                String sessionId = sub.sessionId();
                assertEquals(2, sub.pipeline().stages().size(), "pipeline split across 2 remote nodes");

                String firstNodeId = sub.pipeline().stages().getFirst().workerId();
                SSLSocket firstSock = firstNodeId.equals(nodeA.nodeId()) ? sockA : sockB;
                SSLSocket lastSock = firstNodeId.equals(nodeA.nodeId()) ? sockB : sockA;
                int firstStageIdx = sub.pipeline().stages().getFirst().stageId();
                int lastStageIdx = sub.pipeline().stages().getLast().stageId();

                // 1. Both nodes receive AssignPipeline with dataHost/dataPort -> reply LOAD_SHARD
                String assignFirst = readFrame(firstSock.getInputStream());
                String assignLast = readFrame(lastSock.getInputStream());
                assertContains(assignFirst, "\"type\":\"AssignPipeline\"", "FIRST got AssignPipeline");
                assertContains(assignLast, "\"type\":\"AssignPipeline\"", "LAST got AssignPipeline");
                assertContains(assignFirst, "\"dataHost\":\"10.0.1.10\"", "AssignPipeline includes nodeA dataHost");
                assertContains(assignFirst, "\"dataPort\":5201", "AssignPipeline includes nodeA dataPort");
                assertContains(assignFirst, "\"dataHost\":\"10.0.1.11\"", "AssignPipeline includes nodeB dataHost");
                assertContains(assignFirst, "\"dataPort\":5202", "AssignPipeline includes nodeB dataPort");

                String pipelineId = extractJsonString(assignFirst, "pipelineId");
                String assignCmdFirst = extractJsonString(assignFirst, "commandId");
                String assignCmdLast = extractJsonString(assignLast, "commandId");

                writeFrame(firstSock.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"" + assignCmdFirst + "\","
                        + "\"commandType\":\"LOAD_SHARD\","
                        + "\"pipelineId\":\"" + pipelineId + "\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":" + firstStageIdx + ","
                        + "\"success\":true"
                        + "}");
                writeFrame(lastSock.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"" + assignCmdLast + "\","
                        + "\"commandType\":\"LOAD_SHARD\","
                        + "\"pipelineId\":\"" + pipelineId + "\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":" + lastStageIdx + ","
                        + "\"success\":true"
                        + "}");

                // 2. Both nodes receive AllocateSession(PREPARE)
                String prepFirst = readFrame(firstSock.getInputStream());
                String prepLast = readFrame(lastSock.getInputStream());
                assertContains(prepFirst, "\"type\":\"AllocateSession\"", "FIRST got AllocateSession");
                assertContains(prepFirst, "\"phase\":\"PREPARE\"", "FIRST got PREPARE");
                assertContains(prepLast, "\"phase\":\"PREPARE\"", "LAST got PREPARE");

                writeFrame(firstSock.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"" + extractJsonString(prepFirst, "commandId") + "\","
                        + "\"commandType\":\"ALLOCATE_SESSION\","
                        + "\"pipelineId\":\"" + pipelineId + "\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":" + firstStageIdx + ","
                        + "\"sessionId\":\"" + sessionId + "\","
                        + "\"phase\":\"PREPARE\","
                        + "\"success\":true"
                        + "}");
                writeFrame(lastSock.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"" + extractJsonString(prepLast, "commandId") + "\","
                        + "\"commandType\":\"ALLOCATE_SESSION\","
                        + "\"pipelineId\":\"" + pipelineId + "\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":" + lastStageIdx + ","
                        + "\"sessionId\":\"" + sessionId + "\","
                        + "\"phase\":\"PREPARE\","
                        + "\"success\":true"
                        + "}");

                // 3. Both nodes receive AllocateSession(COMMIT)
                String commitFirst = readFrame(firstSock.getInputStream());
                String commitLast = readFrame(lastSock.getInputStream());
                assertContains(commitFirst, "\"phase\":\"COMMIT\"", "FIRST got COMMIT");
                assertContains(commitLast, "\"phase\":\"COMMIT\"", "LAST got COMMIT");

                writeFrame(firstSock.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"" + extractJsonString(commitFirst, "commandId") + "\","
                        + "\"commandType\":\"ALLOCATE_SESSION\","
                        + "\"pipelineId\":\"" + pipelineId + "\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":" + firstStageIdx + ","
                        + "\"sessionId\":\"" + sessionId + "\","
                        + "\"phase\":\"COMMIT\","
                        + "\"success\":true"
                        + "}");
                writeFrame(lastSock.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"" + extractJsonString(commitLast, "commandId") + "\","
                        + "\"commandType\":\"ALLOCATE_SESSION\","
                        + "\"pipelineId\":\"" + pipelineId + "\","
                        + "\"generation\":1,"
                        + "\"stageIndex\":" + lastStageIdx + ","
                        + "\"sessionId\":\"" + sessionId + "\","
                        + "\"phase\":\"COMMIT\","
                        + "\"success\":true"
                        + "}");

                // 4. FIRST node receives SubmitTurn
                String submitTurn = readFrame(firstSock.getInputStream());
                assertContains(submitTurn, "\"type\":\"SubmitTurn\"", "FIRST got SubmitTurn");
                assertContains(submitTurn, "\"sessionId\":\"" + sessionId + "\"", "SubmitTurn sessionId");
                String turnId = extractJsonString(submitTurn, "turnId");
                String submitCmdId = extractJsonString(submitTurn, "commandId");

                writeFrame(firstSock.getOutputStream(), "{"
                        + "\"type\":\"CommandResult\","
                        + "\"commandId\":\"" + submitCmdId + "\","
                        + "\"commandType\":\"SUBMIT_TURN\","
                        + "\"pipelineId\":\"" + pipelineId + "\","
                        + "\"generation\":1,"
                        + "\"sessionId\":\"" + sessionId + "\","
                        + "\"success\":true"
                        + "}");

                // 5. LAST node streams TokenEvents -> TokenAck + JobOrchestrator COMPLETED
                writeFrame(lastSock.getOutputStream(), "{"
                        + "\"type\":\"TokenEvent\","
                        + "\"sessionId\":\"" + sessionId + "\","
                        + "\"turnId\":\"" + turnId + "\","
                        + "\"generation\":1,"
                        + "\"tokenIndex\":1,"
                        + "\"tokenId\":72,"
                        + "\"finishReason\":\"UNSPECIFIED\""
                        + "}");
                assertContains(readFrame(lastSock.getInputStream()), "\"committedThroughIndex\":1", "TokenAck 1");

                writeFrame(lastSock.getOutputStream(), "{"
                        + "\"type\":\"TokenEvent\","
                        + "\"sessionId\":\"" + sessionId + "\","
                        + "\"turnId\":\"" + turnId + "\","
                        + "\"generation\":1,"
                        + "\"tokenIndex\":2,"
                        + "\"tokenId\":105,"
                        + "\"finishReason\":\"EOS_TOKEN\""
                        + "}");
                assertContains(readFrame(lastSock.getInputStream()), "\"committedThroughIndex\":2", "TokenAck 2");

                awaitCondition(() -> orchestrator.getSessionState(sessionId)
                        .map(s -> s == SessionState.COMPLETED)
                        .orElse(false), "JobOrchestrator session reached COMPLETED");
                assertEquals(2L, tokenCommit.snapshot(sessionId).lastCommitted(),
                        "TokenCommitManager committed 2 tokens");

                // 6. Test cancelSession dispatches CancelSession + EvictSession
                JobSubmissionResult cancelSub = orchestrator.submitJob(
                        "llama-3-8b",
                        "Cancel me",
                        16,
                        4L * GIB,
                        128L * MIB,
                        256L * MIB,
                        SamplingConfig.greedyDefault(),
                        new StopConfig(List.of(2), 4, List.of()));
                String cancelSessId = cancelSub.sessionId();
                // Drain AssignPipeline frames before cancelling
                readFrame(firstSock.getInputStream());
                readFrame(lastSock.getInputStream());

                orchestrator.cancelSession(cancelSessId);
                String cancelFrame = readFrame(firstSock.getInputStream());
                assertContains(cancelFrame, "\"type\":\"CancelSession\"", "FIRST got CancelSession");
                assertContains(cancelFrame, "\"sessionId\":\"" + cancelSessId + "\"", "CancelSession sessionId");
                String evictFirst = readFrame(firstSock.getInputStream());
                String evictLast = readFrame(lastSock.getInputStream());
                assertContains(evictFirst, "\"type\":\"EvictSession\"", "FIRST got EvictSession");
                assertContains(evictLast, "\"type\":\"EvictSession\"", "LAST got EvictSession");
            }
        }
    }

    private static String escapeJson(String raw) {
        return raw.replace("\\", "\\\\")
                .replace("\"", "\\\"")
                .replace("\r", "\\r")
                .replace("\n", "\\n");
    }

    private static String extractJsonString(String json, String key) {
        String needle = "\"" + key + "\":\"";
        int start = json.indexOf(needle);
        if (start < 0) {
            return null;
        }
        int idx = start + needle.length();
        StringBuilder sb = new StringBuilder();
        boolean escaped = false;
        while (idx < json.length()) {
            char c = json.charAt(idx++);
            if (escaped) {
                switch (c) {
                    case 'n' -> sb.append('\n');
                    case 'r' -> sb.append('\r');
                    case 't' -> sb.append('\t');
                    case '"' -> sb.append('"');
                    case '\\' -> sb.append('\\');
                    default -> sb.append(c);
                }
                escaped = false;
            } else if (c == '\\') {
                escaped = true;
            } else if (c == '"') {
                return sb.toString();
            } else {
                sb.append(c);
            }
        }
        return null;
    }

    private static void writeFrame(OutputStream out, String json) throws IOException {
        byte[] payload = json.getBytes(StandardCharsets.UTF_8);
        int len = payload.length;
        byte[] header = new byte[]{
                (byte) (len & 0xFF),
                (byte) ((len >>> 8) & 0xFF),
                (byte) ((len >>> 16) & 0xFF),
                (byte) ((len >>> 24) & 0xFF)
        };
        out.write(header);
        out.write(payload);
        out.flush();
    }

    private static String readFrame(InputStream in) throws IOException {
        byte[] header = new byte[4];
        readFully(in, header, 4);
        int len = (header[0] & 0xFF)
                | ((header[1] & 0xFF) << 8)
                | ((header[2] & 0xFF) << 16)
                | ((header[3] & 0xFF) << 24);
        if (len <= 0 || len > MtlsNodeControlServer.MAX_FRAME_BYTES) {
            throw new IOException("Invalid frame length: " + len);
        }
        byte[] payload = new byte[len];
        readFully(in, payload, len);
        return new String(payload, StandardCharsets.UTF_8);
    }

    private static void readFully(InputStream in, byte[] buf, int len) throws IOException {
        int off = 0;
        while (off < len) {
            int n = in.read(buf, off, len - off);
            if (n < 0) {
                throw new EOFException("Unexpected EOF");
            }
            off += n;
        }
    }

    private static void awaitCondition(BooleanSupplier cond, String desc) throws InterruptedException {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(3);
        while (System.nanoTime() < deadline) {
            if (cond.getAsBoolean()) {
                return;
            }
            Thread.sleep(15);
        }
        throw new AssertionError("Timed out waiting for: " + desc);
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
