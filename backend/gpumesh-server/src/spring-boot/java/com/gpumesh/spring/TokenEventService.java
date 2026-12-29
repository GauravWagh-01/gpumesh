package com.gpumesh.spring;

import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.CommitAction;
import com.gpumesh.control.TokenCommitManager.CommitResult;
import com.gpumesh.control.TokenCommitManager.PublishedTokenEvent;
import com.gpumesh.control.v2.TokenEvent;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.tokenizer.TokenizerService;

import java.util.List;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.LinkedBlockingQueue;

import org.springframework.stereotype.Service;

/**
 * Ingests gRPC {@code TokenEvent} frames into {@link TokenCommitManager}, persists
 * committed token batches, and fans out published events to SSE stream subscribers.
 */
@Service
public class TokenEventService {

    private static final int SUBSCRIBER_QUEUE_CAPACITY = 1024;

    private final TokenCommitManager tokenCommitManager;
    private final CoordinatorTokenPersistence persistence;
    private final SessionRepository sessionRepository;
    private final TokenizerService tokenizerService;
    private final ConcurrentHashMap<String, CopyOnWriteArrayList<Subscription>> subscribers =
            new ConcurrentHashMap<>();

    public TokenEventService(
            TokenCommitManager tokenCommitManager,
            CoordinatorTokenPersistence persistence,
            SessionRepository sessionRepository,
            TokenizerService tokenizerService
    ) {
        this.tokenCommitManager = tokenCommitManager;
        this.persistence = persistence;
        this.sessionRepository = sessionRepository;
        this.tokenizerService = tokenizerService;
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

    /**
     * Commits and releases one token event, flushing the token batch when the turn finishes.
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
            String text = tokenizerService.detokenize(
                    SessionRepository.DEFAULT_MODEL_ID,
                    new int[]{event.getTokenId()});
            PublishedTokenEvent published = tokenCommitManager.releaseToken(
                    sessionId,
                    event.getTokenIndex(),
                    text);
            boolean finished = finishReason != FinishReason.UNSPECIFIED;
            if (finished) {
                tokenCommitManager.completeTurn(sessionId, finishReason);
                sessionRepository.updateTurnFinishReason(turnId, finishReason.name());
                tokenCommitManager.flushSession(sessionId);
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
