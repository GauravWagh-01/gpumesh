package com.gpumesh.spring;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.gpumesh.control.JobOrchestrator;
import com.gpumesh.control.NodeManager;
import com.gpumesh.control.NodeManager.NodeView;
import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.PublishedTokenEvent;
import com.gpumesh.control.TokenCommitManager.ReconnectOutcome;
import com.gpumesh.control.TokenCommitManager.ReconnectPlan;
import com.gpumesh.control.TokenCommitManager.SessionSnapshot;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.model.ModelCatalogRegistry;
import com.gpumesh.model.ModelCatalogRegistry.ModelCatalogEntry;
import com.gpumesh.scheduler.GpuPlacementPlanner.GpuBackendType;
import com.gpumesh.scheduler.GpuPlacementPlanner.ModelArchitecture;
import com.gpumesh.scheduler.GpuPlacementPlanner.NodeGpuCapacity;
import com.gpumesh.scheduler.GpuPlacementPlanner.OffloadPlan;
import com.gpumesh.scheduler.KvAdmissionController;
import com.gpumesh.scheduler.KvAdmissionController.AdmissionResult;
import com.gpumesh.scheduler.KvAdmissionController.AdmissionStatus;
import com.gpumesh.scheduler.KvAdmissionController.KvDtype;
import com.gpumesh.scheduler.KvAdmissionController.ModelKvShape;
import com.gpumesh.spring.SessionRepository.SessionRecord;
import com.gpumesh.spring.SessionRepository.TurnRecord;
import com.gpumesh.spring.TokenEventService.StreamItem;
import com.gpumesh.spring.TokenEventService.Subscription;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.TimeUnit;

import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestHeader;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.servlet.mvc.method.annotation.StreamingResponseBody;

/**
 * Spring Boot REST/SSE session endpoints wired to {@link JobOrchestrator},
 * {@link ModelCatalogRegistry}, {@link KvAdmissionController},
 * {@link TokenCommitManager}, and PostgreSQL session repositories (Target 4).
 */
@RestController
@RequestMapping("/api/v1/sessions")
public class SessionController {

    private static final long STREAM_WAIT_NANOS = TimeUnit.SECONDS.toNanos(30);

    private final JobOrchestrator orchestrator;
    private final NodeManager nodeManager;
    private final ModelCatalogRegistry modelCatalog;
    private final TokenCommitManager tokenCommitManager;
    private final KvAdmissionController kvAdmissionController;
    private final SessionRepository sessionRepository;
    private final TokenEventService tokenEventService;
    private final ObjectMapper objectMapper;

    public SessionController(
            JobOrchestrator orchestrator,
            NodeManager nodeManager,
            ModelCatalogRegistry modelCatalog,
            TokenCommitManager tokenCommitManager,
            KvAdmissionController kvAdmissionController,
            SessionRepository sessionRepository,
            TokenEventService tokenEventService,
            ObjectMapper objectMapper
    ) {
        this.orchestrator = orchestrator;
        this.nodeManager = nodeManager;
        this.modelCatalog = modelCatalog;
        this.tokenCommitManager = tokenCommitManager;
        this.kvAdmissionController = kvAdmissionController;
        this.sessionRepository = sessionRepository;
        this.tokenEventService = tokenEventService;
        this.objectMapper = objectMapper;
    }

    @GetMapping
    public Map<String, Object> listSessions() {
        List<Map<String, Object>> sessions = new ArrayList<>();
        for (SessionRecord record : sessionRepository.listSessions()) {
            sessions.add(sessionMap(record));
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("sessions", sessions);
        return out;
    }

    @PostMapping
    public ResponseEntity<Map<String, Object>> createSession(@RequestBody JsonNode body) {
        String modelId = textOr(body, "modelId", SessionRepository.DEFAULT_MODEL_ID);
        int nCtx = body.path("nCtx").asInt(256);
        long seed = body.path("seed").asLong(0L);
        if (nCtx <= 0 || nCtx > 1_048_576) {
            return error(400, "INVALID_ARGUMENT", "nCtx must be in [1, 1048576]");
        }
        Optional<ModelCatalogEntry> catalogEntry = modelCatalog.get(modelId);
        if (catalogEntry.isEmpty()) {
            return error(400, "UNKNOWN_MODEL", "Model not in catalog: " + modelId);
        }
        ModelCatalogEntry entry = catalogEntry.get();
        String sessionId = UUID.randomUUID().toString();
        ModelKvShape shape = new ModelKvShape(
                entry.totalLayers(),
                entry.kvHeads(),
                entry.headDim(),
                KvDtype.valueOf(entry.kvDtype()));
        long requiredBytes = shape.bytesForFullContext(entry.totalLayers(), nCtx);
        String targetNodeId = selectTargetNode(requiredBytes);
        NodeView targetNode = nodeManager.getNode(targetNodeId).orElse(null);
        AdmissionResult admission = kvAdmissionController.admitSession(
                sessionId,
                targetNodeId,
                requiredBytes,
                System.currentTimeMillis());
        if (admission.status() == AdmissionStatus.REJECTED_INSUFFICIENT_KV) {
            return error(409, "REJECTED_INSUFFICIENT_KV", "Insufficient KV cache capacity");
        }
        try {
            sessionRepository.createSession(sessionId, modelId, nCtx, seed);
            tokenCommitManager.createSession(sessionId, 1L);
            tokenEventService.registerSessionModel(sessionId, modelId);
        } catch (RuntimeException ex) {
            kvAdmissionController.releaseSession(sessionId);
            throw ex;
        }
        for (String evicted : admission.evictedSessionIds()) {
            // §9.3 rule 1: free KV on idle eviction while keeping session usable for lazy re-prefill.
            sessionRepository.updateSessionState(evicted, "EVICTED");
        }
        long bytesPerLayer = Math.max(1L, entry.sizeBytes() / entry.totalLayers());
        GpuBackendType backend = resolveBackend(targetNode);
        long vramTotal = targetNode != null && targetNode.capabilities() != null
                ? targetNode.capabilities().vramTotalBytes() : 0L;
        long vramFree = targetNode != null && targetNode.capabilities() != null
                ? targetNode.capabilities().vramAvailableBytes() : 0L;
        OffloadPlan placement = orchestrator.planGpuPlacement(
                ModelArchitecture.fromString(entry.architecture()),
                new NodeGpuCapacity(targetNodeId, backend, vramTotal, vramFree, 10),
                entry.totalLayers(),
                bytesPerLayer,
                requiredBytes);
        Map<String, Object> placementMap = new LinkedHashMap<>();
        placementMap.put("nodeId", targetNodeId);
        placementMap.put("backend", backend.name());
        placementMap.put("gpuOffloadLayers", placement.gpuOffloadLayers());
        placementMap.put("cpuFallbackLayers", placement.cpuFallbackLayers());
        placementMap.put("estimatedVramUsedBytes", placement.estimatedVramUsedBytes());
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("sessionId", sessionId);
        out.put("modelId", modelId);
        out.put("state", "CREATED");
        out.put("nCtx", nCtx);
        out.put("seed", seed);
        out.put("kvNodeId", targetNodeId);
        out.put("kvReservedBytes", admission.reservedBytes());
        out.put("kvEvictedSessionIds", admission.evictedSessionIds());
        out.put("placement", placementMap);
        return ResponseEntity.status(201).body(out);
    }

    @GetMapping("/{sessionId}")
    public ResponseEntity<Map<String, Object>> getSession(@PathVariable String sessionId) {
        Optional<SessionRecord> session = sessionRepository.getSession(sessionId);
        if (session.isEmpty()) {
            return error(404, "NOT_FOUND", "Unknown session: " + sessionId);
        }
        return ResponseEntity.ok(sessionMap(session.get()));
    }

    @PostMapping("/{sessionId}/cancel")
    public ResponseEntity<Map<String, Object>> cancelSession(@PathVariable String sessionId) {
        Optional<SessionRecord> session = sessionRepository.getSession(sessionId);
        if (session.isEmpty()) {
            return error(404, "NOT_FOUND", "Unknown session: " + sessionId);
        }
        tokenEventService.ensureSession(sessionId);
        SessionSnapshot snapshot = tokenCommitManager.snapshot(sessionId);
        if (snapshot.currentTurnId() != null && !snapshot.turnFinished()) {
            tokenCommitManager.completeTurn(sessionId, FinishReason.CANCELLED);
            sessionRepository.updateTurnFinishReason(snapshot.currentTurnId(), FinishReason.CANCELLED.name());
            tokenEventService.notifyTurnClosed(sessionId, snapshot.currentTurnId(), FinishReason.CANCELLED);
        }
        kvAdmissionController.releaseSession(sessionId);
        sessionRepository.updateSessionState(sessionId, "CANCELLED");
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("sessionId", sessionId);
        out.put("state", "CANCELLED");
        return ResponseEntity.accepted().body(out);
    }

    @DeleteMapping("/{sessionId}")
    public ResponseEntity<Map<String, Object>> deleteSession(@PathVariable String sessionId) {
        if (sessionRepository.getSession(sessionId).isEmpty()) {
            return error(404, "NOT_FOUND", "Unknown session: " + sessionId);
        }
        try {
            SessionSnapshot snapshot = tokenCommitManager.snapshot(sessionId);
            if (snapshot.currentTurnId() != null && !snapshot.turnFinished()) {
                tokenCommitManager.completeTurn(sessionId, FinishReason.CANCELLED);
                sessionRepository.updateTurnFinishReason(snapshot.currentTurnId(), FinishReason.CANCELLED.name());
                tokenEventService.notifyTurnClosed(sessionId, snapshot.currentTurnId(), FinishReason.CANCELLED);
            }
        } catch (IllegalArgumentException ignored) {
            // Session was not loaded in memory.
        }
        kvAdmissionController.releaseSession(sessionId);
        sessionRepository.updateSessionState(sessionId, "CLOSED");
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("sessionId", sessionId);
        out.put("state", "CLOSED");
        return ResponseEntity.ok(out);
    }

    @PostMapping("/{sessionId}/messages")
    public ResponseEntity<Map<String, Object>> submitMessage(
            @PathVariable String sessionId,
            @RequestHeader(value = "Idempotency-Key", required = false) String idempotencyKey,
            @RequestBody JsonNode body
    ) {
        if (idempotencyKey == null || idempotencyKey.isBlank()) {
            return error(400, "MISSING_IDEMPOTENCY_KEY", "Idempotency-Key header is required");
        }
        Optional<SessionRecord> session = sessionRepository.getSession(sessionId);
        if (session.isEmpty()) {
            return error(404, "NOT_FOUND", "Unknown session: " + sessionId);
        }
        Optional<TurnRecord> existing = sessionRepository.findTurn(sessionId, idempotencyKey);
        if (existing.isPresent()) {
            return ResponseEntity.ok(turnResponse(sessionId, idempotencyKey, existing.get(), true));
        }
        SessionSnapshot snapshot;
        try {
            snapshot = tokenCommitManager.snapshot(sessionId);
        } catch (IllegalArgumentException notTracked) {
            tokenEventService.ensureSession(sessionId);
            snapshot = tokenCommitManager.snapshot(sessionId);
        }
        if (snapshot.currentTurnId() != null && !snapshot.turnFinished()) {
            return error(409, "ACTIVE_TURN",
                    "Session already has an active turn: " + snapshot.currentTurnId());
        }
        String prompt = body.path("prompt").asText("");
        if (prompt.isBlank()) {
            return error(400, "INVALID_ARGUMENT", "prompt must not be blank");
        }
        String modelId = session.get().modelId();
        String turnId = UUID.randomUUID().toString();
        long firstTokenIndex = tokenCommitManager.startTurn(sessionId, turnId);
        int[] promptTokens;
        boolean inserted;
        try {
            promptTokens = orchestrator.tokenizerService().tokenize(modelId, prompt, true);
            inserted = sessionRepository.insertTurn(
                    sessionId,
                    turnId,
                    idempotencyKey,
                    prompt,
                    promptTokens,
                    (int) firstTokenIndex);
        } catch (RuntimeException ex) {
            tokenCommitManager.abortTurn(sessionId, turnId);
            throw ex;
        }
        if (!inserted) {
            tokenCommitManager.abortTurn(sessionId, turnId);
            Optional<TurnRecord> raced = sessionRepository.findTurn(sessionId, idempotencyKey);
            if (raced.isPresent()) {
                return ResponseEntity.ok(turnResponse(sessionId, idempotencyKey, raced.get(), true));
            }
            return error(409, "IDEMPOTENCY_CONFLICT", "Duplicate Idempotency-Key");
        }
        kvAdmissionController.markActive(sessionId, System.currentTimeMillis());
        sessionRepository.updateSessionState(sessionId, "GENERATING");
        TurnRecord turn = new TurnRecord(turnId, prompt, promptTokens, (int) firstTokenIndex, null);
        return ResponseEntity.accepted().body(turnResponse(sessionId, idempotencyKey, turn, false));
    }

    @GetMapping(value = "/{sessionId}/stream", produces = "text/event-stream")
    public ResponseEntity<StreamingResponseBody> stream(
            @PathVariable String sessionId,
            @RequestHeader(value = "Last-Event-ID", required = false) String lastEventIdHeader
    ) {
        if (sessionRepository.getSession(sessionId).isEmpty()) {
            return ResponseEntity.status(404).build();
        }
        tokenEventService.ensureSession(sessionId);
        String effectiveLastEventId = (lastEventIdHeader == null || lastEventIdHeader.isBlank())
                ? sessionId + ":0"
                : lastEventIdHeader.trim();
        try {
            // Validate the Last-Event-ID header before the response is committed.
            tokenCommitManager.resolveReconnect(sessionId, effectiveLastEventId);
        } catch (IllegalArgumentException ex) {
            return ResponseEntity.badRequest().build();
        }
        long replayFloor = parseLastEventIndex(effectiveLastEventId);
        StreamingResponseBody body = out -> streamEvents(out, sessionId, effectiveLastEventId, replayFloor);
        return ResponseEntity.ok()
                .contentType(MediaType.parseMediaType("text/event-stream; charset=utf-8"))
                .header("Cache-Control", "no-cache")
                .body(body);
    }

    private void streamEvents(
            OutputStream out,
            String sessionId,
            String lastEventId,
            long replayFloor
    ) throws IOException {
        // Subscribe before resolving replay so no token published during the lookup is lost.
        try (Subscription subscription = tokenEventService.subscribe(sessionId)) {
            ReconnectPlan plan = tokenCommitManager.resolveReconnect(sessionId, lastEventId);
            if (plan.outcome() == ReconnectOutcome.RESUME_GAP) {
                Map<String, Object> reset = new LinkedHashMap<>();
                reset.put("turnId", plan.currentTurnId() == null ? "" : plan.currentTurnId());
                reset.put("reason", "RESUME_GAP");
                writeSseEvent(out, "reset", null, objectMapper.writeValueAsString(reset));
                return;
            }
            long lastIndex = replayFloor;
            if (plan.turnFinished()) {
                for (PublishedTokenEvent event : plan.replayEvents()) {
                    if (event.tokenIndex() > lastIndex) {
                        writeTokenEvent(out, event);
                        lastIndex = event.tokenIndex();
                    }
                }
                writeCompleteEvent(out, plan.currentTurnId(), plan.finishReason(), lastIndex);
                return;
            }
            for (PublishedTokenEvent event : plan.replayEvents()) {
                if (event.tokenIndex() > lastIndex) {
                    writeTokenEvent(out, event);
                    lastIndex = event.tokenIndex();
                }
            }
            long deadline = System.nanoTime() + STREAM_WAIT_NANOS;
            while (System.nanoTime() < deadline) {
                StreamItem item = subscription.queue().poll(500, TimeUnit.MILLISECONDS);
                if (item == null) {
                    continue;
                }
                if (item.complete()) {
                    String turnId = item.turnId() != null ? item.turnId() : plan.currentTurnId();
                    writeCompleteEvent(out, turnId, item.finishReason(), lastIndex);
                    return;
                }
                PublishedTokenEvent event = item.event();
                if (event != null && event.tokenIndex() > lastIndex) {
                    writeTokenEvent(out, event);
                    lastIndex = event.tokenIndex();
                }
            }
        } catch (InterruptedException ex) {
            Thread.currentThread().interrupt();
        }
    }

    private void writeTokenEvent(OutputStream out, PublishedTokenEvent event) throws IOException {
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("sessionId", event.sessionId());
        payload.put("turnId", event.turnId());
        payload.put("tokenIndex", event.tokenIndex());
        payload.put("text", event.text());
        payload.put("token", event.text());
        writeSseEvent(
                out,
                "token",
                event.sessionId() + ":" + event.tokenIndex(),
                objectMapper.writeValueAsString(payload));
    }

    private void writeCompleteEvent(
            OutputStream out,
            String turnId,
            FinishReason finishReason,
            long lastIndex
    ) throws IOException {
        FinishReason effective = finishReason == null || finishReason == FinishReason.UNSPECIFIED
                ? FinishReason.EOS_TOKEN
                : finishReason;
        Map<String, Object> payload = new LinkedHashMap<>();
        payload.put("turnId", turnId == null ? "" : turnId);
        payload.put("finishReason", effective.name());
        payload.put("lastTokenIndex", lastIndex);
        writeSseEvent(out, "complete", null, objectMapper.writeValueAsString(payload));
    }

    private static void writeSseEvent(OutputStream out, String eventName, String id, String json) throws IOException {
        StringBuilder sb = new StringBuilder();
        if (eventName != null) {
            sb.append("event: ").append(eventName).append('\n');
        }
        if (id != null) {
            sb.append("id: ").append(id).append('\n');
        }
        sb.append("data: ").append(json).append("\n\n");
        out.write(sb.toString().getBytes(StandardCharsets.UTF_8));
        out.flush();
    }

    private static long parseLastEventIndex(String lastEventId) {
        int colon = lastEventId.lastIndexOf(':');
        if (colon < 0 || colon >= lastEventId.length() - 1) {
            return 0L;
        }
        try {
            return Long.parseLong(lastEventId.substring(colon + 1).trim());
        } catch (NumberFormatException ex) {
            return 0L;
        }
    }

    private static Map<String, Object> turnResponse(
            String sessionId,
            String idempotencyKey,
            TurnRecord turn,
            boolean idempotent
    ) {
        List<Integer> promptTokens = new ArrayList<>();
        for (int token : turn.promptTokenIds()) {
            promptTokens.add(token);
        }
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("sessionId", sessionId);
        out.put("turnId", turn.turnId());
        out.put("idempotencyKey", idempotencyKey);
        out.put("firstTokenIndex", turn.firstTokenIndex());
        out.put("promptTokenCount", promptTokens.size());
        out.put("promptTokens", promptTokens);
        out.put("idempotent", idempotent);
        if (turn.finishReason() != null) {
            out.put("finishReason", turn.finishReason());
        }
        return out;
    }

    private String selectTargetNode(long requiredBytes) {
        List<NodeView> schedulable = nodeManager.listNodes().stream()
                .filter(NodeView::isSchedulable)
                .sorted(Comparator.comparing(NodeView::nodeId))
                .toList();
        String bestMeteredNode = null;
        long bestFreeBytes = -1L;
        for (NodeView node : schedulable) {
            long budget = kvAdmissionController.hasNodeBudget(node.nodeId())
                    ? kvAdmissionController.nodeBudget(node.nodeId())
                    : deriveBudget(node);
            if (budget <= 0L) {
                continue;
            }
            if (!kvAdmissionController.hasNodeBudget(node.nodeId())) {
                kvAdmissionController.setNodeKvBudget(node.nodeId(), budget);
            }
            long free = Math.max(0L, budget - kvAdmissionController.reservedBytes(node.nodeId()));
            if (free > bestFreeBytes) {
                bestFreeBytes = free;
                bestMeteredNode = node.nodeId();
            }
        }
        // Only fall back to "local" when no metered cluster node is registered.
        return bestMeteredNode != null ? bestMeteredNode : "local";
    }

    private static long deriveBudget(NodeView node) {
        if (node.capabilities() == null) {
            return 0L;
        }
        if (node.capabilities().vramAvailableBytes() > 0L) {
            return node.capabilities().vramAvailableBytes();
        }
        return Math.max(0L, node.capabilities().ramAvailableBytes());
    }

    private static GpuBackendType resolveBackend(NodeView node) {
        if (node == null || node.capabilities() == null || node.capabilities().computeBackend() == null) {
            return GpuBackendType.CPU;
        }
        return switch (node.capabilities().computeBackend().trim().toUpperCase(java.util.Locale.ROOT)) {
            case "CUDA" -> GpuBackendType.CUDA;
            case "VULKAN" -> GpuBackendType.VULKAN;
            default -> GpuBackendType.CPU;
        };
    }

    private static Map<String, Object> sessionMap(SessionRecord record) {
        Map<String, Object> out = new LinkedHashMap<>();
        out.put("sessionId", record.sessionId());
        out.put("modelId", record.modelId());
        out.put("state", record.state());
        out.put("nCtx", record.nCtx());
        out.put("seed", record.seed());
        out.put("persistedThroughIndex", record.persistedThroughIndex());
        out.put("tokenIndexReserved", record.tokenIndexReserved());
        return out;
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
