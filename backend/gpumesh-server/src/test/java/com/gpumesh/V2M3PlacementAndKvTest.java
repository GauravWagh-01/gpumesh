package com.gpumesh;

import com.gpumesh.api.CoordinatorHttpServer;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.NodeCapabilities;
import com.gpumesh.control.NodeManager.ProtocolVersions;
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
import com.gpumesh.security.ControlPlaneAuth.AuthConfig;

import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Duration;
import java.time.Instant;
import java.util.List;

/**
 * Standalone Java 25 self-test for v2-M3:
 * KV Admission Control (GQA full-context reservation + idle-first eviction),
 * Partial GPU Offload Placement, Multi-Arch Model Catalog, and HTTP placement-plan/capabilities.
 *
 * <p>Requires zero external JARs. Exits 0 on full pass, 1 on any failure.</p>
 */
public final class V2M3PlacementAndKvTest {

    private static int passed = 0;
    private static int failed = 0;

    public static void main(String[] args) {
        System.out.println("=== GPUmesh v2-M3 KV Admission & Partial GPU Offload Test (Java "
                + System.getProperty("java.version") + ") ===");

        run("GQA KV reservation math across Llama, Mistral, and Qwen2 shapes + full-context admission",
                V2M3PlacementAndKvTest::testGqaKvReservationMathAndAdmission);
        run("Idle-first eviction order (oldest idle first, active never evicted) and REJECTED_INSUFFICIENT_KV",
                V2M3PlacementAndKvTest::testIdleFirstEvictionAndActiveProtection);
        run("Partial GPU offload nGpuLayers calculation under VRAM pressure across CUDA, VULKAN, and CPU",
                V2M3PlacementAndKvTest::testPartialGpuOffloadPlacement);
        run("HTTP v2-M3: multi-arch POST /api/v1/models (mistral, qwen2), POST /api/v1/cluster/placement-plan, GET /api/v1/cluster/capabilities",
                V2M3PlacementAndKvTest::testHttpMultiArchPlacementAndCapabilities);
        run("HTTP v2-M3: POST /api/v1/sessions KV admission, active-session rejection, placement, DELETE/cancel release",
                V2M3PlacementAndKvTest::testHttpSessionKvAdmissionAndRelease);
        run("HTTP v2-M3: oldest-first idle eviction on POST /api/v1/sessions frees KV for a new session",
                V2M3PlacementAndKvTest::testHttpSessionIdleEviction);
        run("HTTP v2-M3: duplicate sessionId returns 409 CONFLICT before KV admission",
                V2M3PlacementAndKvTest::testHttpDuplicateSessionIdBeforeAdmission);
        run("HTTP v2-M3: READY node with zero or unknown memory does not block POST /api/v1/sessions",
                V2M3PlacementAndKvTest::testHttpUnmeteredNodeDoesNotBlockSession);

        System.out.printf("Summary: %d passed, %d failed%n", passed, failed);
        if (failed > 0) {
            System.exit(1);
        }
    }

    private static void testGqaKvReservationMathAndAdmission() {
        // Llama-3 8B style: 32 layers, 8 KV heads, headDim 128, FP16 (2 bytes)
        ModelKvShape llamaShape = new ModelKvShape(32, 8, 128, KvDtype.FP16);
        long llamaPerToken = llamaShape.bytesPerTokenAllLayers();
        assertEquals(2L * 32 * 8 * 128 * 2, llamaPerToken, "Llama bytesPerTokenAllLayers");
        long llama4k = llamaShape.bytesForFullContext(32, 4096);
        assertEquals(2L * 32 * 8 * 128 * 4096 * 2, llama4k, "Llama 4k full-context KV");

        // Mistral 7B style: 32 layers, 8 KV heads, headDim 128, FP8 (1 byte)
        ModelKvShape mistralShape = new ModelKvShape(32, 8, 128, KvDtype.FP8);
        long mistral4k = mistralShape.bytesForFullContext(16, 4096);
        assertEquals(2L * 16 * 8 * 128 * 4096 * 1, mistral4k, "Mistral 16-layer 4k FP8 KV");

        // Qwen2 7B style: 28 layers, 4 KV heads, headDim 128, Q8_0 (1 byte)
        ModelKvShape qwenShape = new ModelKvShape(28, 4, 128, KvDtype.Q8_0);
        long qwen8k = qwenShape.bytesForFullContext(28, 8192);
        assertEquals(2L * 28 * 4 * 128 * 8192 * 1, qwen8k, "Qwen2 28-layer 8k Q8_0 KV");

        KvAdmissionController controller = new KvAdmissionController();
        controller.setNodeKvBudget("node-a", llama4k + mistral4k);

        AdmissionResult r1 = controller.admitSession("sess-1", "node-a", llama4k, 1000L);
        assertEquals(AdmissionStatus.ADMITTED, r1.status(), "sess-1 should be ADMITTED");
        assertEquals(llama4k, r1.reservedBytes(), "sess-1 reservedBytes");
        assertTrue(r1.evictedSessionIds().isEmpty(), "no evictions expected for sess-1");
        assertEquals(llama4k, controller.reservedBytes("node-a"), "node-a reservedBytes after sess-1");

        AdmissionResult r2 = controller.admitSession("sess-2", "node-a", mistral4k, 2000L);
        assertEquals(AdmissionStatus.ADMITTED, r2.status(), "sess-2 should be ADMITTED");
        assertEquals(llama4k + mistral4k, controller.reservedBytes("node-a"), "node-a reservedBytes after sess-2");
    }

    private static void testIdleFirstEvictionAndActiveProtection() {
        KvAdmissionController controller = new KvAdmissionController();
        long gb = 1024L * 1024L * 1024L;
        controller.setNodeKvBudget("node-1", 10L * gb);

        // Admit 3 sessions: s1 (3 GB), s2 (3 GB), s3 (3 GB) -> 9 GB used, 1 GB free
        assertEquals(AdmissionStatus.ADMITTED,
                controller.admitSession("s1", "node-1", 3L * gb, 100L).status(), "s1 admitted");
        assertEquals(AdmissionStatus.ADMITTED,
                controller.admitSession("s2", "node-1", 3L * gb, 200L).status(), "s2 admitted");
        assertEquals(AdmissionStatus.ADMITTED,
                controller.admitSession("s3", "node-1", 3L * gb, 300L).status(), "s3 admitted");

        // Mark s2 idle at t=400, s1 idle at t=500 (s2 is older idle than s1); keep s3 active
        controller.markIdle("s2", 400L);
        controller.markIdle("s1", 500L);

        // Request 4 GB: free is 1 GB, needs 3 GB more -> should evict s2 (oldest idle) only
        AdmissionResult res4 = controller.admitSession("s4", "node-1", 4L * gb, 600L);
        assertEquals(AdmissionStatus.ADMITTED_AFTER_EVICTION, res4.status(), "s4 admitted after eviction");
        assertEquals(List.of("s2"), res4.evictedSessionIds(), "oldest idle s2 evicted first");
        assertEquals(10L * gb, controller.reservedBytes("node-1"), "10 GB reserved (s1 + s3 + s4)");

        // Request 5 GB: free is 0 GB, only s1 (3 GB) is idle, s3 (3 GB) and s4 (4 GB) are active
        // Even evicting s1 yields only 3 GB < 5 GB -> must reject and NOT evict s1
        AdmissionResult res5 = controller.admitSession("s5", "node-1", 5L * gb, 700L);
        assertEquals(AdmissionStatus.REJECTED_INSUFFICIENT_KV, res5.status(), "s5 rejected due to active sessions");
        assertEquals(0L, res5.reservedBytes(), "rejected reservation must be 0");
        assertTrue(res5.evictedSessionIds().isEmpty(), "no eviction when rejection is unavoidable");
        assertEquals(10L * gb, controller.reservedBytes("node-1"), "s1 preserved on rejection");

        // Mark s1 active again, release s4 -> 4 GB free, s1 and s3 are both active (6 GB used)
        controller.markActive("s1", 800L);
        controller.releaseSession("s4");
        assertEquals(6L * gb, controller.reservedBytes("node-1"), "6 GB reserved after release");

        // Request 5 GB when only active sessions occupy 6 GB -> must be rejected
        AdmissionResult res6 = controller.admitSession("s6", "node-1", 5L * gb, 900L);
        assertEquals(AdmissionStatus.REJECTED_INSUFFICIENT_KV, res6.status(),
                "s6 rejected when only active sessions occupy KV");
    }

    private static void testPartialGpuOffloadPlacement() {
        long mb = 1024L * 1024L;
        long bytesPerLayer = 250L * mb;
        long kvReserve = 1000L * mb; // 1000 MB

        // Case 1: CUDA node with 8000 MB free, 10% safety margin -> 7200 - 1000 = 6200 MB usable
        // 6200 / 250 = 24.8 -> 24 GPU layers out of 32 assigned, 8 CPU fallback
        NodeGpuCapacity cudaNode = new NodeGpuCapacity("cuda-1", GpuBackendType.CUDA, 16000L * mb, 8000L * mb, 10);
        OffloadPlan cudaPlan = GpuPlacementPlanner.planPartialOffload(
                ModelArchitecture.fromString("llama"), cudaNode, 32, bytesPerLayer, kvReserve);
        assertEquals(ModelArchitecture.LLAMA, cudaPlan.architecture(), "fromString llama");
        assertEquals(24, cudaPlan.gpuOffloadLayers(), "CUDA gpuOffloadLayers");
        assertEquals(8, cudaPlan.cpuFallbackLayers(), "CUDA cpuFallbackLayers");
        assertEquals(24L * bytesPerLayer + kvReserve, cudaPlan.estimatedVramUsedBytes(), "CUDA estimatedVramUsedBytes");

        // Case 2: VULKAN node with plenty of VRAM -> clamped to assignedLayers (28)
        NodeGpuCapacity vulkanNode = new NodeGpuCapacity("vk-1", GpuBackendType.VULKAN, 24000L * mb, 20000L * mb, 10);
        OffloadPlan vulkanPlan = GpuPlacementPlanner.planPartialOffload(
                ModelArchitecture.fromString("Qwen2"), vulkanNode, 28, bytesPerLayer, kvReserve);
        assertEquals(ModelArchitecture.QWEN2, vulkanPlan.architecture(), "fromString Qwen2");
        assertEquals(28, vulkanPlan.gpuOffloadLayers(), "VULKAN clamped to assignedLayers");
        assertEquals(0, vulkanPlan.cpuFallbackLayers(), "VULKAN zero CPU fallback");

        // Case 3: VULKAN node under severe VRAM pressure (usableVram <= 0) -> 0 GPU layers
        NodeGpuCapacity tightVulkan = new NodeGpuCapacity("vk-tight", GpuBackendType.VULKAN, 4000L * mb, 900L * mb, 10);
        OffloadPlan tightPlan = GpuPlacementPlanner.planPartialOffload(
                ModelArchitecture.fromString("MISTRAL"), tightVulkan, 16, bytesPerLayer, kvReserve);
        assertEquals(ModelArchitecture.MISTRAL, tightPlan.architecture(), "fromString MISTRAL");
        assertEquals(0, tightPlan.gpuOffloadLayers(), "tight VRAM yields 0 GPU layers");
        assertEquals(16, tightPlan.cpuFallbackLayers(), "tight VRAM falls back all 16 layers to CPU");
        assertEquals(0L, tightPlan.estimatedVramUsedBytes(), "tight VRAM uses 0 GPU bytes");

        // Case 4: CPU backend -> always 0 GPU layers regardless of vramFreeBytes
        NodeGpuCapacity cpuNode = new NodeGpuCapacity("cpu-1", GpuBackendType.CPU, 0L, 64000L * mb, 0);
        OffloadPlan cpuPlan = GpuPlacementPlanner.planPartialOffload(
                ModelArchitecture.GEMMA2, cpuNode, 26, bytesPerLayer, kvReserve);
        assertEquals(0, cpuPlan.gpuOffloadLayers(), "CPU backend yields 0 GPU layers");
        assertEquals(26, cpuPlan.cpuFallbackLayers(), "CPU backend puts all 26 layers on CPU");
        assertEquals(0L, cpuPlan.estimatedVramUsedBytes(), "CPU backend uses 0 VRAM");
    }

    private static void testHttpMultiArchPlacementAndCapabilities() throws Exception {
        // Verify ModelCatalogRegistry helpers and 9-arg backwards-compatible constructor
        assertTrue(ModelCatalogRegistry.isSupportedArchitecture("llama"), "llama supported");
        assertTrue(ModelCatalogRegistry.isSupportedArchitecture("Mistral"), "Mistral supported");
        assertTrue(ModelCatalogRegistry.isSupportedArchitecture("QWEN2"), "QWEN2 supported");
        assertTrue(ModelCatalogRegistry.isSupportedArchitecture("gemma2"), "gemma2 supported");
        assertTrue(!ModelCatalogRegistry.isSupportedArchitecture("unknown-arch"), "unknown-arch rejected");

        ModelCatalogEntry compat = new ModelCatalogEntry(
                "compat-gemma2",
                "Gemma2",
                "1.0.0",
                26,
                false,
                2600L * 1024L * 1024L,
                "a".repeat(64),
                "V2_DAEMON",
                Instant.now());
        assertEquals("gemma2", compat.architecture(), "9-arg constructor normalizes architecture");
        assertEquals(8, compat.kvHeads(), "9-arg constructor defaults kvHeads");
        assertEquals(128, compat.headDim(), "9-arg constructor defaults headDim");
        assertEquals("FP16", compat.kvDtype(), "9-arg constructor defaults kvDtype");

        JobOrchestrator orchestrator = new JobOrchestrator();
        ModelCatalogRegistry catalog = new ModelCatalogRegistry();
        NodeManager nodeManager = new NodeManager();
        String bearerToken = "m3-test-token";
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator,
                "127.0.0.1",
                0,
                new AuthConfig(bearerToken, null),
                catalog,
                nodeManager);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build()) {
            // 1. Register mistral and qwen2 models via POST /api/v1/models
            String mistralPayload = "{"
                    + "\"modelId\":\"mistral-7b-instruct\","
                    + "\"architecture\":\"mistral\","
                    + "\"version\":\"0.3.0\","
                    + "\"totalLayers\":32,"
                    + "\"sizeBytes\":8589934592,"
                    + "\"kvHeads\":8,"
                    + "\"headDim\":128,"
                    + "\"kvDtype\":\"FP16\""
                    + "}";
            HttpResponse<String> mistralResp = post(client, baseUrl + "/api/v1/models", mistralPayload, bearerToken);
            assertEquals(201, mistralResp.statusCode(), "POST /api/v1/models mistral returns 201");
            assertContains(mistralResp.body(), "\"architecture\":\"mistral\"", "mistral architecture returned");
            assertContains(mistralResp.body(), "\"kvHeads\":8", "mistral kvHeads returned");

            String qwenPayload = "{"
                    + "\"modelId\":\"qwen2-7b-instruct\","
                    + "\"architecture\":\"Qwen2\","
                    + "\"version\":\"2.0.0\","
                    + "\"totalLayers\":28,"
                    + "\"sizeBytes\":7516192768,"
                    + "\"kvHeads\":4,"
                    + "\"headDim\":128,"
                    + "\"kvDtype\":\"Q8_0\""
                    + "}";
            HttpResponse<String> qwenResp = post(client, baseUrl + "/api/v1/models", qwenPayload, bearerToken);
            assertEquals(201, qwenResp.statusCode(), "POST /api/v1/models qwen2 returns 201");
            assertContains(qwenResp.body(), "\"architecture\":\"qwen2\"", "qwen2 normalized architecture returned");
            assertContains(qwenResp.body(), "\"kvDtype\":\"Q8_0\"", "qwen2 kvDtype returned");

            // Unsupported architecture returns 400
            String badArchPayload = "{"
                    + "\"modelId\":\"bad-model\","
                    + "\"architecture\":\"falcon-unsupported\","
                    + "\"totalLayers\":32"
                    + "}";
            HttpResponse<String> badArchResp = post(client, baseUrl + "/api/v1/models", badArchPayload, bearerToken);
            assertEquals(400, badArchResp.statusCode(), "POST /api/v1/models unknown arch returns 400");

            // 2. Register 2 READY nodes: one high-VRAM CUDA node, one constrained VULKAN node
            long mib = 1024L * 1024L;
            long gib = 1024L * mib;
            Instant now = Instant.now();
            ProtocolVersions vers = new ProtocolVersions("2.1.0", "2.1.0", "abc1234", 1, 2, 1);

            NodeCapabilities cudaCaps = new NodeCapabilities(
                    "linux", "x86_64", 16, 64L * gib, 48L * gib,
                    "RTX 4090", "NVIDIA", "CUDA",
                    24L * gib, 16000L * mib, 10_000_000_000L, 100L * gib, 80L * gib,
                    List.of("FP16", "FP8"), 8);
            nodeManager.registerNode("node-a-cuda", "cuda-box", "linux-x86_64", cudaCaps, vers, List.of(), now);

            NodeCapabilities vulkanCaps = new NodeCapabilities(
                    "windows", "x86_64", 12, 32L * gib, 24L * gib,
                    "Radeon RX 7600", "AMD", "VULKAN",
                    8L * gib, 2000L * mib, 2_500_000_000L, 100L * gib, 80L * gib,
                    List.of("FP16"), 4);
            nodeManager.registerNode("node-b-vulkan", "vulkan-box", "windows-x86_64", vulkanCaps, vers, List.of(), now);

            // Unauthenticated placement-plan rejected with 401
            HttpResponse<String> unauthPlan = post(client, baseUrl + "/api/v1/cluster/placement-plan",
                    "{\"modelId\":\"mistral-7b-instruct\"}", null);
            assertEquals(401, unauthPlan.statusCode(), "unauthenticated POST /api/v1/cluster/placement-plan returns 401");

            // Authenticated placement-plan across the 2 READY nodes:
            // mistral-7b-instruct has 32 layers (16 per node), sizeBytes = 8 GiB -> bytesPerLayer = 256 MiB
            // kvReserve per node (16 layers, 4096 ctx, 8 kvHeads, 128 headDim, FP16) = 2*16*8*128*4096*2 = 256 MiB
            // node-a-cuda: usable = 16000*0.9 - 256 = 14144 MiB -> 16 GPU, 0 CPU
            // node-b-vulkan: usable = 2000*0.9 - 256 = 1544 MiB -> 1544 / 256 = 6 GPU, 10 CPU
            // Total: 22 GPU offload layers, 10 CPU fallback layers, feasible = true
            HttpResponse<String> planResp = post(client, baseUrl + "/api/v1/cluster/placement-plan",
                    "{\"modelId\":\"mistral-7b-instruct\",\"contextLength\":4096,\"safetyMarginPct\":10}",
                    bearerToken);
            assertEquals(200, planResp.statusCode(), "POST /api/v1/cluster/placement-plan returns 200");
            assertContains(planResp.body(), "\"feasible\":true", "placement-plan feasible=true");
            assertContains(planResp.body(), "\"totalGpuOffloadLayers\":22", "totalGpuOffloadLayers == 22");
            assertContains(planResp.body(), "\"totalCpuFallbackLayers\":10", "totalCpuFallbackLayers == 10");
            assertContains(planResp.body(), "\"kvReservePerNodeBytes\":" + (256L * mib), "kvReservePerNodeBytes == 256 MiB");
            assertContains(planResp.body(), "\"nodeId\":\"node-a-cuda\"", "plan includes node-a-cuda");
            assertContains(planResp.body(), "\"nodeId\":\"node-b-vulkan\"", "plan includes node-b-vulkan");
            assertContains(planResp.body(), "\"gpuOffloadLayers\":6", "node-b-vulkan gpuOffloadLayers == 6");
            assertContains(planResp.body(), "\"cpuFallbackLayers\":10", "node-b-vulkan cpuFallbackLayers == 10");

            // 3. Reserve KV via server.kvAdmissionController() and check GET /api/v1/cluster/capabilities
            server.kvAdmissionController().setNodeKvBudget("node-a-cuda", 4L * gib);
            server.kvAdmissionController().admitSession("kv-sess-1", "node-a-cuda", 512L * mib, 1000L);

            HttpResponse<String> capsResp = get(client, baseUrl + "/api/v1/cluster/capabilities", bearerToken);
            assertEquals(200, capsResp.statusCode(), "GET /api/v1/cluster/capabilities returns 200");
            assertContains(capsResp.body(),
                    "\"supportedArchitectures\":[\"llama\",\"mistral\",\"qwen2\",\"gemma2\"]",
                    "capabilities includes supportedArchitectures");
            assertContains(capsResp.body(), "\"kvAdmission\":{", "capabilities includes kvAdmission");
            assertContains(capsResp.body(), "\"trackedNodes\":1", "kvAdmission trackedNodes == 1");
            assertContains(capsResp.body(), "\"totalReservedBytes\":" + (512L * mib),
                    "kvAdmission totalReservedBytes == 512 MiB");
            assertContains(capsResp.body(), "\"totalEvictions\":0", "kvAdmission totalEvictions == 0");
        } finally {
            server.stop();
        }
    }

    private static final long TINY_KV_BYTES = 2L * 2L * 1L * 8L * 1024L * 2L; // 64 KiB: 2 layers, 1 kvHead, dim 8, FP16, nCtx 1024

    private static void registerTinyKvModelAndNode(
            HttpClient client,
            String baseUrl,
            String bearerToken,
            NodeManager nodeManager
    ) throws Exception {
        String modelPayload = "{"
                + "\"modelId\":\"tiny-qwen2-kv\","
                + "\"architecture\":\"qwen2\","
                + "\"version\":\"1.0.0\","
                + "\"totalLayers\":2,"
                + "\"sizeBytes\":2097152,"
                + "\"kvHeads\":1,"
                + "\"headDim\":8,"
                + "\"kvDtype\":\"FP16\""
                + "}";
        HttpResponse<String> modelResp = post(client, baseUrl + "/api/v1/models", modelPayload, bearerToken);
        assertEquals(201, modelResp.statusCode(), "POST /api/v1/models tiny-qwen2-kv returns 201");

        long mib = 1024L * 1024L;
        NodeCapabilities cudaCaps = new NodeCapabilities(
                "linux", "x86_64", 8, 16L * mib, 12L * mib,
                "Tiny CUDA GPU", "NVIDIA", "CUDA",
                24L * mib, 16L * mib, 1_000_000_000L, 64L * mib, 48L * mib,
                List.of("FP16"), 4);
        ProtocolVersions vers = new ProtocolVersions("2.1.0", "2.1.0", "abc1234", 1, 2, 1);
        nodeManager.registerNode("node-kv-cuda", "kv-box", "linux-x86_64", cudaCaps, vers, List.of(), Instant.now());
    }

    private static void testHttpSessionKvAdmissionAndRelease() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        ModelCatalogRegistry catalog = new ModelCatalogRegistry();
        NodeManager nodeManager = new NodeManager();
        String bearerToken = "m3-kv-token";
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator,
                "127.0.0.1",
                0,
                new AuthConfig(bearerToken, null),
                catalog,
                nodeManager);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build()) {
            registerTinyKvModelAndNode(client, baseUrl, bearerToken, nodeManager);
            server.kvAdmissionController().setNodeKvBudget("node-kv-cuda", 3L * TINY_KV_BYTES);

            // 1. Three full-context KV sessions fill the 3-session budget with placement metadata.
            for (String sid : List.of("kv-s1", "kv-s2", "kv-s3")) {
                HttpResponse<String> resp = post(client, baseUrl + "/api/v1/sessions",
                        "{\"sessionId\":\"" + sid + "\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                        bearerToken);
                assertEquals(201, resp.statusCode(), "POST /api/v1/sessions " + sid + " returns 201");
                assertContains(resp.body(), "\"kvNodeId\":\"node-kv-cuda\"", sid + " kvNodeId");
                assertContains(resp.body(), "\"kvReservedBytes\":" + TINY_KV_BYTES, sid + " kvReservedBytes");
                assertContains(resp.body(), "\"placement\":{", sid + " placement object");
                assertContains(resp.body(), "\"backend\":\"CUDA\"", sid + " placement backend CUDA");
                assertContains(resp.body(), "\"gpuOffloadLayers\":2", sid + " placement gpuOffloadLayers");
            }
            assertEquals(3L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "3 sessions reserved full-context KV");

            // 2. Fourth session is rejected with structured REJECTED_INSUFFICIENT_KV (409).
            HttpResponse<String> rejected = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"kv-s4\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(409, rejected.statusCode(), "fourth active session returns 409");
            assertContains(rejected.body(), "\"error\":\"REJECTED_INSUFFICIENT_KV\"", "rejection code");
            assertContains(rejected.body(), "\"requiredBytes\":" + TINY_KV_BYTES, "rejection requiredBytes");
            assertContains(rejected.body(), "\"nodes\":[\"node-kv-cuda\"]", "rejection node list");

            // Active sessions are never evicted.
            assertEquals(200, get(client, baseUrl + "/api/v1/sessions/kv-s1", bearerToken).statusCode(),
                    "kv-s1 survives active-session rejection");
            assertEquals(3L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "rejection does not change reserved bytes");

            // 3. DELETE releases the KV reservation.
            HttpResponse<String> deleted = delete(client, baseUrl + "/api/v1/sessions/kv-s2", bearerToken);
            assertEquals(200, deleted.statusCode(), "DELETE kv-s2 returns 200");
            assertEquals(2L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "DELETE releases kv-s2 reservation");

            // 4. New session is admitted into the freed space.
            HttpResponse<String> admitted = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"kv-s4\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(201, admitted.statusCode(), "kv-s4 admitted after DELETE");
            assertEquals(3L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "budget full again after kv-s4");

            // 5. Cancel releases the KV reservation.
            HttpResponse<String> cancelled = post(client, baseUrl + "/api/v1/sessions/kv-s1/cancel",
                    "{}", bearerToken);
            assertEquals(200, cancelled.statusCode(), "POST cancel kv-s1 returns 200");
            assertEquals(2L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "cancel releases kv-s1 reservation");

            // 6. Capabilities report KV admission state.
            HttpResponse<String> caps = get(client, baseUrl + "/api/v1/cluster/capabilities", bearerToken);
            assertEquals(200, caps.statusCode(), "GET capabilities returns 200");
            assertContains(caps.body(), "\"totalReservedBytes\":" + (2L * TINY_KV_BYTES),
                    "capabilities totalReservedBytes after cancel");
        } finally {
            server.stop();
        }
    }

    private static void testHttpSessionIdleEviction() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        ModelCatalogRegistry catalog = new ModelCatalogRegistry();
        NodeManager nodeManager = new NodeManager();
        String bearerToken = "m3-evict-token";
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator,
                "127.0.0.1",
                0,
                new AuthConfig(bearerToken, null),
                catalog,
                nodeManager);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build()) {
            registerTinyKvModelAndNode(client, baseUrl, bearerToken, nodeManager);
            server.kvAdmissionController().setNodeKvBudget("node-kv-cuda", 2L * TINY_KV_BYTES);

            assertEquals(201, post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"idle-s1\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken).statusCode(), "idle-s1 admitted");
            assertEquals(201, post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"idle-s2\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken).statusCode(), "idle-s2 admitted");

            // idle-s1 becomes idle first; idle-s2 stays active (protected).
            server.kvAdmissionController().markIdle("idle-s1", 1000L);

            HttpResponse<String> evictResp = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"idle-s3\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(201, evictResp.statusCode(), "idle-s3 admitted after evicting idle-s1");
            assertContains(evictResp.body(), "\"kvEvictedSessionIds\":[\"idle-s1\"]",
                    "POST /api/v1/sessions reports idle-s1 eviction");
            // §9.3 rule 1: evicted idle session keeps its session record (EVICTED) so it can re-prefill lazily.
            HttpResponse<String> evictedGet = get(client, baseUrl + "/api/v1/sessions/idle-s1", bearerToken);
            assertEquals(200, evictedGet.statusCode(), "evicted idle-s1 stays usable for lazy re-prefill");
            assertContains(evictedGet.body(), "\"state\":\"EVICTED\"", "evicted idle-s1 state is EVICTED");
            assertEquals(200, get(client, baseUrl + "/api/v1/sessions/idle-s2", bearerToken).statusCode(),
                    "active idle-s2 is preserved");
            assertEquals(2L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "reserved bytes stay at budget after eviction swap");

            HttpResponse<String> caps = get(client, baseUrl + "/api/v1/cluster/capabilities", bearerToken);
            assertContains(caps.body(), "\"totalEvictions\":1", "capabilities records 1 KV eviction");
        } finally {
            server.stop();
        }
    }

    private static void testHttpDuplicateSessionIdBeforeAdmission() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        ModelCatalogRegistry catalog = new ModelCatalogRegistry();
        NodeManager nodeManager = new NodeManager();
        String bearerToken = "m3-dup-token";
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator,
                "127.0.0.1",
                0,
                new AuthConfig(bearerToken, null),
                catalog,
                nodeManager);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build()) {
            registerTinyKvModelAndNode(client, baseUrl, bearerToken, nodeManager);
            server.kvAdmissionController().setNodeKvBudget("node-kv-cuda", 2L * TINY_KV_BYTES);

            assertEquals(201, post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"dup-s1\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken).statusCode(), "dup-s1 admitted");
            assertEquals(201, post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"dup-s2\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken).statusCode(), "dup-s2 admitted");

            // dup-s1 is idle: admission would evict and re-admit it. The duplicate check must win.
            server.kvAdmissionController().markIdle("dup-s1", 1000L);
            HttpResponse<String> duplicateIdle = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"dup-s1\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(409, duplicateIdle.statusCode(), "duplicate idle sessionId returns 409");
            assertContains(duplicateIdle.body(), "\"error\":\"CONFLICT\"", "duplicate idle returns CONFLICT");
            assertTrue(!duplicateIdle.body().contains("REJECTED_INSUFFICIENT_KV"),
                    "duplicate idle is not reported as KV rejection");
            assertEquals(2L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "duplicate idle does not change reservations");
            assertEquals(200, get(client, baseUrl + "/api/v1/sessions/dup-s1", bearerToken).statusCode(),
                    "duplicate idle does not evict the original session");

            // dup-s2 is active and the budget is full: duplicate must be CONFLICT, not KV rejection.
            HttpResponse<String> duplicateActive = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"dup-s2\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(409, duplicateActive.statusCode(), "duplicate active sessionId returns 409");
            assertContains(duplicateActive.body(), "\"error\":\"CONFLICT\"", "duplicate active returns CONFLICT");
            assertTrue(!duplicateActive.body().contains("REJECTED_INSUFFICIENT_KV"),
                    "duplicate active is not reported as KV rejection");
            assertEquals(2L * TINY_KV_BYTES, server.kvAdmissionController().reservedBytes("node-kv-cuda"),
                    "duplicate active does not change reservations");
            assertEquals(200, get(client, baseUrl + "/api/v1/sessions/dup-s2", bearerToken).statusCode(),
                    "duplicate active keeps the original session");
        } finally {
            server.stop();
        }
    }

    private static void testHttpUnmeteredNodeDoesNotBlockSession() throws Exception {
        JobOrchestrator orchestrator = new JobOrchestrator();
        ModelCatalogRegistry catalog = new ModelCatalogRegistry();
        NodeManager nodeManager = new NodeManager();
        String bearerToken = "m3-unmetered-token";
        CoordinatorHttpServer server = new CoordinatorHttpServer(
                orchestrator,
                "127.0.0.1",
                0,
                new AuthConfig(bearerToken, null),
                catalog,
                nodeManager);
        server.start();
        String baseUrl = "http://127.0.0.1:" + server.boundPort();

        try (HttpClient client = HttpClient.newBuilder()
                .connectTimeout(Duration.ofSeconds(5))
                .build()) {
            registerTinyKvModelAndNode(client, baseUrl, bearerToken, nodeManager);

            // Make the metered node non-schedulable, then add READY nodes with unknown memory.
            nodeManager.drainNode("node-kv-cuda");
            ProtocolVersions vers = new ProtocolVersions("2.1.0", "2.1.0", "abc1234", 1, 2, 1);
            NodeCapabilities zeroMemCaps = new NodeCapabilities(
                    "linux", "x86_64", 4, 0L, 0L,
                    "Unknown GPU", "UNKNOWN", "CPU",
                    0L, 0L, 0L, 0L, 0L,
                    List.of(), 1);
            nodeManager.registerNode("node-zero-mem", "zero-box", "linux-x86_64",
                    zeroMemCaps, vers, List.of(), Instant.now());

            HttpResponse<String> zeroMemResp = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"zero-s1\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(201, zeroMemResp.statusCode(),
                    "READY node with zero memory does not block POST /api/v1/sessions");
            assertContains(zeroMemResp.body(), "\"kvNodeId\":\"node-zero-mem\"", "unmetered node id returned");
            assertContains(zeroMemResp.body(), "\"kvReservedBytes\":0", "no KV reservation on unmetered node");
            assertEquals(0L, server.kvAdmissionController().reservedBytes("node-zero-mem"),
                    "zero-memory node has no KV reservation");

            // A READY node with unknown (null) capabilities must also not block session creation.
            nodeManager.registerNode("node-null-caps", "nullcaps-box", "linux-x86_64",
                    null, vers, List.of(), Instant.now());
            HttpResponse<String> nullCapsResp = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"nullcaps-s1\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(201, nullCapsResp.statusCode(),
                    "READY node with unknown memory does not block POST /api/v1/sessions");
            assertContains(nullCapsResp.body(), "\"kvReservedBytes\":0", "no KV reservation with null caps");
            assertEquals(0L, server.kvAdmissionController().reservedBytes("node-null-caps"),
                    "null-caps node has no KV reservation");

            // When a metered node EXISTS and is full, unmetered nodes must NOT bypass REJECTED_INSUFFICIENT_KV.
            nodeManager.resumeNode("node-kv-cuda");
            server.kvAdmissionController().setNodeKvBudget("node-kv-cuda", TINY_KV_BYTES);
            assertEquals(201, post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"metered-s1\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken).statusCode(), "metered-s1 fills metered node");
            HttpResponse<String> blocked = post(client, baseUrl + "/api/v1/sessions",
                    "{\"sessionId\":\"metered-s2\",\"modelId\":\"tiny-qwen2-kv\",\"nCtx\":1024}",
                    bearerToken);
            assertEquals(409, blocked.statusCode(),
                    "full metered node rejects with 409 even when unmetered nodes are READY");
            assertContains(blocked.body(), "\"error\":\"REJECTED_INSUFFICIENT_KV\"",
                    "full metered node returns REJECTED_INSUFFICIENT_KV");
        } finally {
            server.stop();
        }
    }

    private static HttpResponse<String> delete(HttpClient client, String url, String bearerToken) throws Exception {
        HttpRequest.Builder builder = HttpRequest.newBuilder(URI.create(url))
                .DELETE()
                .timeout(Duration.ofSeconds(5));
        if (bearerToken != null) {
            builder.header("Authorization", "Bearer " + bearerToken);
        }
        return client.send(builder.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> get(HttpClient client, String url, String bearerToken) throws Exception {
        HttpRequest.Builder builder = HttpRequest.newBuilder(URI.create(url))
                .GET()
                .timeout(Duration.ofSeconds(5));
        if (bearerToken != null) {
            builder.header("Authorization", "Bearer " + bearerToken);
        }
        return client.send(builder.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    private static HttpResponse<String> post(
            HttpClient client,
            String url,
            String json,
            String bearerToken
    ) throws Exception {
        HttpRequest.Builder builder = HttpRequest.newBuilder(URI.create(url))
                .header("Content-Type", "application/json")
                .POST(HttpRequest.BodyPublishers.ofString(json, StandardCharsets.UTF_8))
                .timeout(Duration.ofSeconds(5));
        if (bearerToken != null) {
            builder.header("Authorization", "Bearer " + bearerToken);
        }
        return client.send(builder.build(), HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
    }

    @FunctionalInterface
    private interface TestCase {
        void run() throws Exception;
    }

    private static void run(String name, TestCase tc) {
        try {
            tc.run();
            passed++;
            System.out.println("[PASS] " + name);
        } catch (Throwable t) {
            failed++;
            System.out.println("[FAIL] " + name + ": " + t.getMessage());
            t.printStackTrace(System.out);
        }
    }

    private static void assertTrue(boolean condition, String message) {
        if (!condition) {
            throw new AssertionError(message);
        }
    }

    private static void assertEquals(Object expected, Object actual, String message) {
        if (!java.util.Objects.equals(expected, actual)) {
            throw new AssertionError(message + " (expected=" + expected + ", actual=" + actual + ")");
        }
    }

    private static void assertContains(String haystack, String needle, String message) {
        if (haystack == null || !haystack.contains(needle)) {
            throw new AssertionError(message + " (missing '" + needle + "' in: " + haystack + ")");
        }
    }
}
