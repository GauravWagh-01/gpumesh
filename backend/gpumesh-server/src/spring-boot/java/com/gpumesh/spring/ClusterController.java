package com.gpumesh.spring;

import com.fasterxml.jackson.databind.JsonNode;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.PipelineLifecycleManager;
import com.gpumesh.control.PipelineLifecycleManager.PipelineRecord;
import com.gpumesh.control.PipelineLifecycleManager.StageSpec;
import com.gpumesh.model.DomainTypes.StageRole;
import com.gpumesh.model.ModelCatalogRegistry;
import com.gpumesh.model.ModelCatalogRegistry.ModelCatalogEntry;
import com.gpumesh.scheduler.KvAdmissionController;
import com.gpumesh.security.NodeEnrollmentService;
import com.gpumesh.security.NodeEnrollmentService.JoinCode;

import java.time.Instant;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;

import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RestController;

/**
 * Spring Boot REST endpoints for cluster nodes, enrollment tokens, models, and
 * pipelines wired to the existing v2.1 control-plane classes (Target 4).
 */
@RestController
public class ClusterController {

    private final NodeManager nodeManager;
    private final NodeRepository nodeRepository;
    private final NodeEnrollmentService enrollmentService;
    private final NodeControlGrpcService nodeControlGrpcService;
    private final ModelCatalogRegistry modelCatalog;
    private final PipelineLifecycleManager pipelineLifecycleManager;
    private final PipelineRepository pipelineRepository;
    private final SessionRepository sessionRepository;
    private final KvAdmissionController kvAdmissionController;

    public ClusterController(
            NodeManager nodeManager,
            NodeRepository nodeRepository,
            NodeEnrollmentService enrollmentService,
            NodeControlGrpcService nodeControlGrpcService,
            ModelCatalogRegistry modelCatalog,
            PipelineLifecycleManager pipelineLifecycleManager,
            PipelineRepository pipelineRepository,
            SessionRepository sessionRepository,
            KvAdmissionController kvAdmissionController
    ) {
        this.nodeManager = nodeManager;
        this.nodeRepository = nodeRepository;
        this.enrollmentService = enrollmentService;
        this.nodeControlGrpcService = nodeControlGrpcService;
        this.modelCatalog = modelCatalog;
        this.pipelineLifecycleManager = pipelineLifecycleManager;
        this.pipelineRepository = pipelineRepository;
        this.sessionRepository = sessionRepository;
        this.kvAdmissionController = kvAdmissionController;
    }

    @PostMapping("/api/v1/nodes/enrollment-tokens")
    public Map<String, Object> issueEnrollmentToken() {
        JoinCode joinCode = enrollmentService.mintEnrollmentToken("coordinator");
        String tokenHash = NodeManager.sha256Hex(joinCode.token());
        nodeRepository.insertEnrollmentToken(tokenHash, joinCode.expiresAt());
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("coordinatorAddress", joinCode.coordinatorAddress());
        out.put("token", joinCode.token());
        out.put("caFingerprintSha256", joinCode.caFingerprintSha256());
        out.put("expiresAt", joinCode.expiresAt().toString());
        return out;
    }

    @GetMapping("/api/v1/nodes")
    public List<Map<String, Object>> listNodes() {
        List<Map<String, Object>> out = new ArrayList<>();
        for (NodeView view : nodeManager.listNodes()) {
            out.add(nodeMap(view));
        }
        return out;
    }

    @PostMapping("/api/v1/nodes/{nodeId}/drain")
    public ResponseEntity<Map<String, Object>> drainNode(
            @PathVariable String nodeId,
            @RequestBody(required = false) JsonNode body
    ) {
        int deadlineSeconds = body == null ? 120 : body.path("deadlineSeconds").asInt(120);
        boolean force = body != null && body.path("force").asBoolean(false);
        try {
            NodeView view = nodeManager.drainNode(nodeId, deadlineSeconds, force);
            nodeRepository.updateNodeState(nodeId, view.state().name(), "drain", Instant.now());
            nodeControlGrpcService.sendDrain(nodeId, deadlineSeconds * 1000, force, "admin_drain");
            return ResponseEntity.accepted().body(nodeMap(view));
        } catch (RuntimeException ex) {
            return error(404, "NOT_FOUND", ex.getMessage() == null ? "Unknown node" : ex.getMessage());
        }
    }

    @PostMapping("/api/v1/nodes/{nodeId}/revoke")
    public ResponseEntity<Map<String, Object>> revokeNode(@PathVariable String nodeId) {
        try {
            NodeView before = nodeManager.requireNodeView(nodeId);
            enrollmentService.revokeNode(nodeId);
            NodeView view = nodeManager.revokeNode(nodeId);
            Instant now = Instant.now();
            nodeRepository.updateNodeState(nodeId, view.state().name(), "certificate_revoked", now);
            if (before.activeCertSerial() != null && !before.activeCertSerial().isBlank()) {
                nodeRepository.revokeCertificate(before.activeCertSerial(), now);
            }
            for (String serial : enrollmentService.revokedSerials()) {
                nodeRepository.revokeCertificate(serial, now);
            }
            nodeControlGrpcService.disconnectNode(nodeId);
            nodeControlGrpcService.broadcastRevocationList(enrollmentService.revokedSerials());
            return ResponseEntity.ok(nodeMap(view));
        } catch (RuntimeException ex) {
            return error(404, "NOT_FOUND", ex.getMessage() == null ? "Unknown node" : ex.getMessage());
        }
    }

    @PostMapping("/api/v1/nodes/{nodeId}/resume")
    public ResponseEntity<Map<String, Object>> resumeNode(@PathVariable String nodeId) {
        try {
            NodeView view = nodeManager.resumeNode(nodeId);
            nodeRepository.updateNodeState(nodeId, view.state().name(), "resume", Instant.now());
            return ResponseEntity.ok(nodeMap(view));
        } catch (RuntimeException ex) {
            return error(404, "NOT_FOUND", ex.getMessage() == null ? "Unknown node" : ex.getMessage());
        }
    }

    @GetMapping("/api/v1/models")
    public List<Map<String, Object>> listModels() {
        List<Map<String, Object>> out = new ArrayList<>();
        for (ModelCatalogEntry entry : modelCatalog.list()) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("modelId", entry.modelId());
            item.put("architecture", entry.architecture());
            item.put("version", entry.version());
            item.put("totalLayers", entry.totalLayers());
            item.put("tiedEmbeddings", entry.tiedEmbeddings());
            item.put("sizeBytes", entry.sizeBytes());
            item.put("manifestSha256", entry.manifestSha256());
            item.put("runtimeMode", entry.runtimeMode());
            item.put("registeredAt", entry.registeredAt().toString());
            item.put("kvHeads", entry.kvHeads());
            item.put("headDim", entry.headDim());
            item.put("kvDtype", entry.kvDtype());
            out.add(item);
        }
        return out;
    }

    @GetMapping("/api/v1/cluster/status")
    public Map<String, Object> clusterStatus() {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("status", "ok");
        out.put("clusterId", "gpumesh-local");
        out.put("nodeCount", nodeManager.listNodes().size());
        out.put("sessionCount", sessionRepository.countSessions());
        out.put("modelCount", modelCatalog.size());
        out.put("staleGenerationDrops", pipelineLifecycleManager.staleGenerationDrops());
        out.put("kvReservedBytes", kvAdmissionController.reservedBytes("local"));
        return out;
    }

    @PostMapping("/api/v1/cluster/pipelines")
    public ResponseEntity<Map<String, Object>> createPipeline(@RequestBody JsonNode body) {
        String pipelineId = textOr(body, "pipelineId", UUID.randomUUID().toString());
        if (!isUuid(pipelineId)) {
            return error(400, "INVALID_ARGUMENT", "pipelineId must be a UUID");
        }
        String modelId = textOr(body, "modelId", SessionRepository.DEFAULT_MODEL_ID);
        String modelVersion = textOr(body, "modelVersion", "v1");
        List<StageSpec> stages = new ArrayList<>();
        try {
            for (JsonNode stageNode : body.path("stages")) {
                String nodeId = stageNode.path("nodeId").asText("");
                if (nodeId.isBlank() || !isUuid(nodeId)) {
                    return error(400, "INVALID_ARGUMENT", "stage nodeId must be a UUID");
                }
                String workerId = textOr(stageNode, "workerId", nodeId);
                StageRole role = StageRole.valueOf(
                        stageNode.path("role").asText("SINGLE").toUpperCase(Locale.ROOT));
                int stageIndex = stageNode.path("stageIndex").asInt(0);
                int startLayer = stageNode.path("startLayer").asInt(0);
                int endLayer = stageNode.path("endLayer").asInt(startLayer);
                String backend = textOr(stageNode, "backend", "mock");
                int gpuLayers = stageNode.path("gpuLayers").asInt(0);
                stages.add(new StageSpec(
                        nodeId, workerId, role, stageIndex, startLayer, endLayer, backend, gpuLayers));
            }
        } catch (IllegalArgumentException ex) {
            return error(400, "INVALID_ARGUMENT", ex.getMessage());
        }
        if (stages.isEmpty()) {
            return error(400, "INVALID_ARGUMENT", "stages must not be empty");
        }
        try {
            PipelineRecord record = pipelineLifecycleManager.createPipeline(
                    pipelineId, modelId, modelVersion, stages);
            pipelineRepository.savePipeline(record);
            return ResponseEntity.status(201).body(pipelineMap(record));
        } catch (IllegalStateException | IllegalArgumentException ex) {
            return error(409, "PIPELINE_CONFLICT", ex.getMessage());
        }
    }

    @GetMapping("/api/v1/cluster/pipelines/{pipelineId}")
    public ResponseEntity<Map<String, Object>> getPipeline(@PathVariable String pipelineId) {
        if (!isUuid(pipelineId)) {
            return error(400, "INVALID_ARGUMENT", "pipelineId must be a UUID");
        }
        Optional<PipelineRecord> record = pipelineLifecycleManager.getPipeline(pipelineId);
        if (record.isEmpty()) {
            record = pipelineRepository.findPipeline(pipelineId);
        }
        if (record.isEmpty()) {
            return error(404, "NOT_FOUND", "Unknown pipeline: " + pipelineId);
        }
        return ResponseEntity.ok(pipelineMap(record.get()));
    }

    private static Map<String, Object> nodeMap(NodeView view) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("nodeId", view.nodeId());
        out.put("nodeName", view.nodeName());
        out.put("platform", view.platform());
        out.put("state", view.state().name());
        out.put("transientState", view.transientState().name());
        out.put("enrolledAt", view.enrolledAt().toString());
        out.put("stateChangedAt", view.stateChangedAt().toString());
        out.put("lastHeartbeatAt", view.lastHeartbeat() == null ? null : view.lastHeartbeat().toString());
        out.put("certificateRevoked", view.certificateRevoked());
        out.put("quarantined", view.quarantined());
        out.put("activeCertSerial", view.activeCertSerial());
        return out;
    }

    private static Map<String, Object> pipelineMap(PipelineRecord record) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("pipelineId", record.pipelineId());
        out.put("generation", record.generation());
        out.put("modelId", record.modelId());
        out.put("modelVersion", record.modelVersion());
        out.put("state", record.state().name());
        out.put("updatedAt", record.updatedAt().toString());
        List<Map<String, Object>> stages = new ArrayList<>();
        for (StageSpec stage : record.stages()) {
            Map<String, Object> item = new LinkedHashMap<>();
            item.put("nodeId", stage.nodeId());
            item.put("workerId", stage.workerId());
            item.put("role", stage.role().name());
            item.put("stageIndex", stage.stageIndex());
            item.put("startLayer", stage.startLayer());
            item.put("endLayer", stage.endLayer());
            item.put("backend", stage.backend());
            item.put("gpuLayers", stage.gpuLayers());
            stages.add(item);
        }
        out.put("stages", stages);
        return out;
    }

    private static boolean isUuid(String value) {
        try {
            UUID.fromString(value);
            return true;
        } catch (IllegalArgumentException ex) {
            return false;
        }
    }

    private static String textOr(JsonNode body, String field, String fallback) {
        JsonNode node = body.get(field);
        if (node == null || node.isNull() || node.asText().isBlank()) {
            return fallback;
        }
        return node.asText();
    }

    private static ResponseEntity<Map<String, Object>> error(int status, String code, String message) {
        Map<String, Object> body = new LinkedHashMap<>();
        body.put("error", code);
        body.put("message", message);
        return ResponseEntity.status(status).body(body);
    }
}
