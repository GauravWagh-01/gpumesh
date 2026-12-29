package com.gpumesh.spring;

import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.CommitAction;
import com.gpumesh.control.TokenCommitManager.CommitResult;
import com.gpumesh.control.TokenCommitManager.PublishedTokenEvent;
import com.gpumesh.control.v2.TokenEvent;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.scheduler.KvAdmissionController;
import com.gpumesh.spring.SessionRepository.SessionRecord;
import com.gpumesh.tokenizer.TokenizerService;

import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.Executors;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ScheduledExecutorService;
import java.util.concurrent.TimeUnit;

import org.springframework.beans.factory.DisposableBean;
import org.springframework.stereotype.Service;

/**
 * Ingests gRPC {@code TokenEvent} frames into {@link TokenCommitManager}, persists
 * committed token batches (every 32 tokens, every 500 ms, and on turn finish per §15.1),
 * updates KV admission state, and fans out published events to SSE stream subscribers.
 */
@Service
public class TokenEventService implements DisposableBean {

    private static final int SUBSCRIBER_QUEUE_CAPACITY = 1024;
    private static final long FLUSH_INTERVAL_MS = 500L;

    private final TokenCommitManager tokenCommitManager;
    private final CoordinatorTokenPersistence persistence;
    private final SessionRepository sessionRepository;
    private final TokenizerService tokenizerService;
    private final KvAdmissionController kvAdmissionController;
    private final ConcurrentHashMap<String, CopyOnWriteArrayList<Subscription>> subscribers =
            new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, Long> dirtySinceMs = new ConcurrentHashMap<>();
    private final ConcurrentHashMap<String, String> sessionModels = new ConcurrentHashMap<>();
    private final ScheduledExecutorService flushScheduler;

    public TokenEventService(
            TokenCommitManager tokenCommitManager,
            CoordinatorTokenPersistence persistence,
            SessionRepository sessionRepository,
            TokenizerService tokenizerService,
            KvAdmissionController kvAdmissionController
    ) {
        this.tokenCommitManager = tokenCommitManager;
        this.persistence = persistence;
        this.sessionRepository = sessionRepository;
        this.tokenizerService = tokenizerService;
        this.kvAdmissionController = kvAdmissionController;
        this.flushScheduler = Executors.newSingleThreadScheduledExecutor(r -> {
            Thread t = new Thread(r, "gpumesh-token-flush");
            t.setDaemon(true);
            return t;
        });
        this.flushScheduler.scheduleAtFixedRate(
                this::flushExpiredSessions,
                FLUSH_INTERVAL_MS,
                FLUSH_INTERVAL_MS,
                TimeUnit.MILLISECONDS);
    }

    /** Ensures a session exists in the in-memory commit manager (restoring from DB when needed). */
    public void ensureSession(String sessionId) {
        try {
            tokenCommitManager.snapshot(sessionId);
        } catch (IllegalArgumentException notTracked) {
            try {
                tokenCommitManager.createSession(sessionId, 1L);
            } catch (IllegalStateException raced) {
                return;
            }
            persistence.restoreSession(tokenCommitManager, sessionId);
        }
    }

    /** Records the model ID associated with {@code sessionId} for detokenization. */
    public void registerSessionModel(String sessionId, String modelId) {
        if (sessionId != null && !sessionId.isBlank() && modelId != null && !modelId.isBlank()) {
            sessionModels.put(sessionId, modelId);
        }
    }

    /** Notifies SSE subscribers that a turn closed (cancelled, evicted, or deleted). */
    public void notifyTurnClosed(String sessionId, String turnId, FinishReason finishReason) {
        dirtySinceMs.remove(sessionId);
        List<Subscription> list = subscribers.get(sessionId);
        if (list == null || list.isEmpty()) {
            return;
        }
        for (Subscription subscription : list) {
            subscription.queue().offer(new StreamItem(null, turnId, finishReason, true));
        }
    }

    /**
     * Commits and releases one token event, flushing the token batch when the turn finishes
     * (or on the 32-token / 500 ms boundary per §15.1).
     *
     * @return cumulative committed token index to acknowledge
     */
    public long ingest(TokenEvent event) {
        String sessionId = event.getSessionId();
        String turnId = event.getTurnId();
        if (sessionId == null || sessionId.isBlank()) {
            throw new IllegalArgumentException("sessionId is required");
        }
        if (turnId == null || turnId.isBlank()) {
            throw new IllegalArgumentException("turnId is required");
        }
        ensureSession(sessionId);
        FinishReason finishReason = mapFinishReason(event.getFinishReason());
        CommitResult result = tokenCommitManager.onTokenEvent(
                sessionId,
                turnId,
                event.getPipelineGenerationId(),
                event.getTokenIndex(),
                event.getTokenId(),
                finishReason);
        if (result.action() == CommitAction.COMMITTED_ACK) {
            String modelId = sessionModels.computeIfAbsent(sessionId, id ->
                    sessionRepository.getSession(id)
                            .map(SessionRecord::modelId)
                            .orElse(SessionRepository.DEFAULT_MODEL_ID));
            String text = tokenizerService.detokenize(
                    modelId,
                    new int[]{event.getTokenId()});
            PublishedTokenEvent published = tokenCommitManager.releaseToken(
                    sessionId,
                    event.getTokenIndex(),
                    text);
            boolean finished = finishReason != FinishReason.UNSPECIFIED;
            if (finished) {
                dirtySinceMs.remove(sessionId);
                tokenCommitManager.completeTurn(sessionId, finishReason);
                sessionRepository.updateTurnFinishReason(turnId, finishReason.name());
                if (finishReason == FinishReason.CANCELLED || finishReason == FinishReason.ERROR) {
                    kvAdmissionController.releaseSession(sessionId);
                    sessionRepository.updateSessionState(sessionId, "FAILED");
                } else {
                    kvAdmissionController.markIdle(sessionId, System.currentTimeMillis());
                    sessionRepository.updateSessionState(sessionId, "ACTIVE");
                }
                tokenCommitManager.flushSession(sessionId);
            } else {
                dirtySinceMs.putIfAbsent(sessionId, System.currentTimeMillis());
            }
            publish(sessionId, published, turnId, finishReason, finished);
        }
        return result.ackTokenIndex();
    }

    /** Registers a live SSE subscriber for a session. */
    public Subscription subscribe(String sessionId) {
        BlockingQueue<StreamItem> queue = new LinkedBlockingQueue<>(SUBSCRIBER_QUEUE_CAPACITY);
        Subscription[] holder = new Subscription[1];
        Subscription subscription = new Subscription(queue, () -> {
            CopyOnWriteArrayList<Subscription> list = subscribers.get(sessionId);
            if (list != null) {
                list.remove(holder[0]);
            }
        });
        holder[0] = subscription;
        subscribers.computeIfAbsent(sessionId, key -> new CopyOnWriteArrayList<>()).add(subscription);
        return subscription;
    }

    private void flushExpiredSessions() {
        long now = System.currentTimeMillis();
        for (var entry : dirtySinceMs.entrySet()) {
            if (now - entry.getValue() < FLUSH_INTERVAL_MS) {
                continue;
            }
            String sessionId = entry.getKey();
            try {
                tokenCommitManager.flushSession(sessionId);
                if (tokenCommitManager.snapshot(sessionId).unpersistedCount() == 0) {
                    dirtySinceMs.remove(sessionId, entry.getValue());
                }
            } catch (RuntimeException ignored) {
                // Retry on next tick.
            }
        }
    }

    private void publish(
            String sessionId,
            PublishedTokenEvent event,
            String turnId,
            FinishReason finishReason,
            boolean complete
    ) {
        List<Subscription> list = subscribers.get(sessionId);
        if (list == null || list.isEmpty()) {
            return;
        }
        for (Subscription subscription : list) {
            subscription.queue().offer(new StreamItem(event, turnId, finishReason, false));
            if (complete) {
                subscription.queue().offer(new StreamItem(null, turnId, finishReason, true));
            }
        }
    }

    private static FinishReason mapFinishReason(com.gpumesh.control.v2.FinishReason protoReason) {
        return switch (protoReason) {
            case FINISH_REASON_STOP_EOS -> FinishReason.EOS_TOKEN;
            case FINISH_REASON_STOP_MAX_TOKENS -> FinishReason.MAX_TOKENS;
            case FINISH_REASON_STOP_SEQUENCE -> FinishReason.STOP_SEQUENCE;
            case FINISH_REASON_CANCELLED -> FinishReason.CANCELLED;
            case FINISH_REASON_ERROR -> FinishReason.ERROR;
            default -> FinishReason.UNSPECIFIED;
        };
    }

    @Override
    public void destroy() {
        flushScheduler.shutdownNow();
    }

    /** Single SSE stream item (token event or turn-complete marker). */
    public record StreamItem(
            PublishedTokenEvent event,
            String turnId,
            FinishReason finishReason,
            boolean complete
    ) {
    }

    /** Active SSE subscriber handle. */
    public static final class Subscription implements AutoCloseable {
        private final BlockingQueue<StreamItem> queue;
        private final Runnable onClose;

        private Subscription(BlockingQueue<StreamItem> queue, Runnable onClose) {
            this.queue = queue;
            this.onClose = onClose;
        }

        public BlockingQueue<StreamItem> queue() {
            return queue;
        }

        @Override
        public void close() {
            onClose.run();
        }
    }
}
