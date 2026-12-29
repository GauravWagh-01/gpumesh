package com.gpumesh.control;

import com.gpumesh.model.DomainTypes.FinishReason;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.Deque;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Manages the three-stage token commit lifecycle ({@code SAMPLED -> COMMITTED -> PERSISTED}),
 * crash-safe {@code token_index_reserved} watermarks, string-stop lookahead rollback,
 * idempotent batch persistence, and SSE {@code Last-Event-ID} replay per GPUmesh v2.1 (§15.1, §15.2).
 *
 * <p>Zero external dependencies: pure JDK 25 standard library.</p>
 */
public final class TokenCommitManager {

    public static final long RESERVATION_BLOCK_SIZE = 1024L;
    public static final long RESERVATION_LOW_WATERMARK = 256L;
    public static final int DEFAULT_BATCH_SIZE = 32;
    public static final int DEFAULT_MAX_BUFFERED_TOKENS = 4096;

    @FunctionalInterface
    public interface ReservationPersister {
        void persistReservation(String sessionId, long newReservedIndex);
    }

    @FunctionalInterface
    public interface BatchPersister {
        void persistBatch(
                String sessionId,
                String turnId,
                long firstTokenIndex,
                int[] tokenIds,
                String[] textChunks
        );
    }

    public static final class PersistenceBackpressureException extends RuntimeException {
        private static final long serialVersionUID = 1L;

        public PersistenceBackpressureException(String message) {
            super(message);
        }
    }

    public enum CommitAction {
        COMMITTED_ACK,
        DUPLICATE_ACK,
        DROP_STALE,
        RESET_STREAM_REQUIRED
    }

    public record CommitResult(
            CommitAction action,
            long ackTokenIndex,
            boolean duplicateTokenMismatch,
            long staleDropCount
    ) {
    }

    public record PublishedTokenEvent(
            String sessionId,
            String turnId,
            long tokenIndex,
            String text
    ) {
        public PublishedTokenEvent {
            requireNonBlank(sessionId, "sessionId");
            requireNonBlank(turnId, "turnId");
            if (tokenIndex <= 0) {
                throw new IllegalArgumentException("tokenIndex must be >= 1");
            }
            Objects.requireNonNull(text, "text must not be null");
        }
    }

    public enum ReconnectOutcome {
        REPLAY,
        RESUME_GAP
    }

    public record ReconnectPlan(
            ReconnectOutcome outcome,
            List<PublishedTokenEvent> replayEvents,
            boolean turnFinished,
            FinishReason finishReason,
            String currentTurnId
    ) {
        public ReconnectPlan {
            Objects.requireNonNull(outcome, "outcome must not be null");
            Objects.requireNonNull(replayEvents, "replayEvents must not be null");
            Objects.requireNonNull(finishReason, "finishReason must not be null");
            replayEvents = List.copyOf(replayEvents);
        }
    }

    public record FlushResult(
            boolean success,
            int persistedCount,
            long persistedThroughIndex,
            Throwable error
    ) {
    }

    public record SessionSnapshot(
            String sessionId,
            long pipelineGeneration,
            String currentTurnId,
            long lastCommitted,
            long lastReleased,
            long persistedThroughIndex,
            long tokenIndexReserved,
            long staleDropCount,
            int unpersistedCount,
            boolean turnFinished,
            FinishReason finishReason
    ) {
    }

    private record CommittedToken(
            String turnId,
            long tokenIndex,
            int tokenId,
            FinishReason finishReason
    ) {
    }

    private record ReleasedToken(
            String turnId,
            long tokenIndex,
            int tokenId,
            String textChunk
    ) {
    }

    private static final class SessionState {
        final String sessionId;
        long pipelineGeneration;
        String currentTurnId;
        private long lastCommitted;
        private long lastReleased;
        private long persistedThroughIndex;
        private long persistedBatchMaxIndex;
        private long tokenIndexReserved;
        private long retainedMinIndex = 1L;
        long staleDropCount;
        boolean currentTurnFinished;
        FinishReason currentTurnFinishReason = FinishReason.UNSPECIFIED;

        final Map<Long, CommittedToken> committedTokens = new HashMap<>();
        final Map<Long, ReleasedToken> unpersistedTokens = new HashMap<>();
        final Deque<PublishedTokenEvent> publishedHistory = new ArrayDeque<>();

        SessionState(String sessionId, long pipelineGeneration) {
            this.sessionId = sessionId;
            this.pipelineGeneration = pipelineGeneration;
        }
    }

    private final ReservationPersister reservationPersister;
    private final BatchPersister batchPersister;
    private final int batchSize;
    private final int maxBufferedTokens;
    private final ConcurrentHashMap<String, SessionState> sessions = new ConcurrentHashMap<>();

    public TokenCommitManager(ReservationPersister reservationPersister, BatchPersister batchPersister) {
        this(reservationPersister, batchPersister, DEFAULT_BATCH_SIZE, DEFAULT_MAX_BUFFERED_TOKENS);
    }

    public TokenCommitManager(
            ReservationPersister reservationPersister,
            BatchPersister batchPersister,
            int batchSize,
            int maxBufferedTokens
    ) {
        this.reservationPersister = Objects.requireNonNull(
                reservationPersister, "reservationPersister must not be null");
        this.batchPersister = Objects.requireNonNull(
                batchPersister, "batchPersister must not be null");
        if (batchSize <= 0) {
            throw new IllegalArgumentException("batchSize must be > 0");
        }
        if (maxBufferedTokens <= 0) {
            throw new IllegalArgumentException("maxBufferedTokens must be > 0");
        }
        this.batchSize = batchSize;
        this.maxBufferedTokens = maxBufferedTokens;
    }

    public void createSession(String sessionId, long generation) {
        requireNonBlank(sessionId, "sessionId");
        if (generation < 0) {
            throw new IllegalArgumentException("generation must be >= 0");
        }
        SessionState created = new SessionState(sessionId, generation);
        if (sessions.putIfAbsent(sessionId, created) != null) {
            throw new IllegalStateException("Session already exists: " + sessionId);
        }
    }

    public void setPipelineGeneration(String sessionId, long newGen) {
        if (newGen < 0) {
            throw new IllegalArgumentException("newGen must be >= 0");
        }
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            state.pipelineGeneration = newGen;
        }
    }

    public long startTurn(String sessionId, String turnId) {
        requireNonBlank(turnId, "turnId");
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            if (state.unpersistedTokens.size() >= maxBufferedTokens) {
                throw new PersistenceBackpressureException(
                        "Persistence buffer full (" + state.unpersistedTokens.size()
                                + "/" + maxBufferedTokens + ") for session " + sessionId);
            }
            ensureReservation(state, state.lastReleased);
            rollbackUnreleasedLocked(state);
            state.currentTurnId = turnId;
            state.currentTurnFinished = false;
            state.currentTurnFinishReason = FinishReason.UNSPECIFIED;
            return state.lastCommitted + 1L;
        }
    }

    public CommitResult onTokenEvent(
            String sessionId,
            String turnId,
            long generation,
            long tokenIndex,
            int tokenId,
            FinishReason finishReason
    ) {
        requireNonBlank(turnId, "turnId");
        if (tokenIndex <= 0) {
            throw new IllegalArgumentException("tokenIndex must be >= 1");
        }
        if (tokenId < 0) {
            throw new IllegalArgumentException("tokenId must be >= 0");
        }
        Objects.requireNonNull(finishReason, "finishReason must not be null");

        SessionState state = requireSession(sessionId);
        synchronized (state) {
            if (generation != state.pipelineGeneration || !turnId.equals(state.currentTurnId)) {
                state.staleDropCount++;
                return new CommitResult(
                        CommitAction.DROP_STALE,
                        state.lastCommitted,
                        false,
                        state.staleDropCount
                );
            }

            if (tokenIndex <= state.lastCommitted) {
                CommittedToken existing = state.committedTokens.get(tokenIndex);
                boolean mismatch = existing != null && existing.tokenId() != tokenId;
                return new CommitResult(
                        CommitAction.DUPLICATE_ACK,
                        state.lastCommitted,
                        mismatch,
                        state.staleDropCount
                );
            }

            long expected = state.lastCommitted + 1L;
            if (tokenIndex == expected) {
                state.committedTokens.put(tokenIndex, new CommittedToken(turnId, tokenIndex, tokenId, finishReason));
                state.lastCommitted = tokenIndex;
                return new CommitResult(
                        CommitAction.COMMITTED_ACK,
                        tokenIndex,
                        false,
                        state.staleDropCount
                );
            }

            return new CommitResult(
                    CommitAction.RESET_STREAM_REQUIRED,
                    state.lastCommitted,
                    false,
                    state.staleDropCount
            );
        }
    }

    public void holdForStopLookahead(String sessionId, long tokenIndex) {
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            if (tokenIndex <= state.lastReleased || tokenIndex > state.lastCommitted) {
                throw new IllegalStateException(
                        "Cannot hold tokenIndex " + tokenIndex + " (lastReleased=" + state.lastReleased
                                + ", lastCommitted=" + state.lastCommitted + ")");
            }
        }
    }

    public PublishedTokenEvent releaseToken(String sessionId, long tokenIndex, String textChunk) {
        Objects.requireNonNull(textChunk, "textChunk must not be null");
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            long expectedRelease = state.lastReleased + 1L;
            if (tokenIndex != expectedRelease) {
                throw new IllegalStateException(
                        "Out-of-order release for session " + sessionId + ": expected "
                                + expectedRelease + ", got " + tokenIndex);
            }
            if (tokenIndex > state.lastCommitted) {
                throw new IllegalStateException(
                        "Cannot release uncommitted tokenIndex " + tokenIndex
                                + " (lastCommitted=" + state.lastCommitted + ")");
            }
            if (state.unpersistedTokens.size() >= maxBufferedTokens) {
                throw new PersistenceBackpressureException(
                        "Persistence buffer full (" + state.unpersistedTokens.size()
                                + "/" + maxBufferedTokens + ") for session " + sessionId);
            }

            CommittedToken committed = state.committedTokens.get(tokenIndex);
            if (committed == null) {
                throw new IllegalStateException("Missing committed token at index " + tokenIndex);
            }

            ensureReservation(state, tokenIndex);
            if (tokenIndex > state.tokenIndexReserved) {
                throw new IllegalStateException(
                        "Refusing to publish tokenIndex " + tokenIndex
                                + " above tokenIndexReserved " + state.tokenIndexReserved);
            }

            state.lastReleased = tokenIndex;
            state.persistedBatchMaxIndex = Math.max(state.persistedBatchMaxIndex, tokenIndex);
            PublishedTokenEvent event = new PublishedTokenEvent(
                    sessionId, committed.turnId(), tokenIndex, textChunk);
            state.publishedHistory.addLast(event);
            state.unpersistedTokens.put(
                    tokenIndex,
                    new ReleasedToken(committed.turnId(), tokenIndex, committed.tokenId(), textChunk));

            if (committed.finishReason() != FinishReason.UNSPECIFIED) {
                state.currentTurnFinished = true;
                state.currentTurnFinishReason = committed.finishReason();
            }

            if (state.unpersistedTokens.size() >= batchSize) {
                flushLocked(state);
            }
            return event;
        }
    }

    public long rollbackUnreleased(String sessionId) {
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            return rollbackUnreleasedLocked(state);
        }
    }

    private static long rollbackUnreleasedLocked(SessionState state) {
        for (long idx = state.lastReleased + 1L; idx <= state.lastCommitted; idx++) {
            state.committedTokens.remove(idx);
        }
        state.lastCommitted = state.lastReleased;
        return state.lastCommitted;
    }

    public void completeTurn(String sessionId, FinishReason finishReason) {
        Objects.requireNonNull(finishReason, "finishReason must not be null");
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            state.currentTurnFinished = true;
            state.currentTurnFinishReason = finishReason;
            flushLocked(state);
        }
    }

    public FlushResult flushSession(String sessionId) {
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            return flushLocked(state);
        }
    }

    public ReconnectPlan resolveReconnect(String requestedSessionId, String lastEventIdHeader) {
        requireNonBlank(requestedSessionId, "requestedSessionId");
        if (lastEventIdHeader == null || lastEventIdHeader.isBlank()) {
            throw new IllegalArgumentException("Last-Event-ID must not be null or blank");
        }
        String trimmed = lastEventIdHeader.trim();
        int colonIdx = trimmed.lastIndexOf(':');
        if (colonIdx <= 0 || colonIdx >= trimmed.length() - 1) {
            throw new IllegalArgumentException("Malformed Last-Event-ID: " + lastEventIdHeader);
        }
        String headerSessionId = trimmed.substring(0, colonIdx);
        if (!requestedSessionId.equals(headerSessionId)) {
            throw new IllegalArgumentException(
                    "Last-Event-ID session mismatch: expected " + requestedSessionId
                            + ", got " + headerSessionId);
        }
        long lastSeenIndex;
        try {
            lastSeenIndex = Long.parseLong(trimmed.substring(colonIdx + 1));
        } catch (NumberFormatException ex) {
            throw new IllegalArgumentException("Malformed Last-Event-ID index: " + lastEventIdHeader, ex);
        }
        if (lastSeenIndex < 0) {
            throw new IllegalArgumentException("Last-Event-ID index must be >= 0");
        }

        SessionState state = requireSession(requestedSessionId);
        synchronized (state) {
            if (lastSeenIndex > state.persistedBatchMaxIndex && lastSeenIndex <= state.lastReleased) {
                // Within the crash-safety reservation gap: lost in-memory tokens.
                return new ReconnectPlan(
                        ReconnectOutcome.RESUME_GAP,
                        List.of(),
                        state.currentTurnFinished,
                        state.currentTurnFinishReason,
                        state.currentTurnId
                );
            }
            if (lastSeenIndex > state.lastReleased || lastSeenIndex < state.retainedMinIndex - 1L) {
                return new ReconnectPlan(
                        ReconnectOutcome.RESUME_GAP,
                        List.of(),
                        state.currentTurnFinished,
                        state.currentTurnFinishReason,
                        state.currentTurnId
                );
            }
            List<PublishedTokenEvent> replay = new ArrayList<>();
            for (PublishedTokenEvent event : state.publishedHistory) {
                if (event.tokenIndex() > lastSeenIndex) {
                    replay.add(event);
                }
            }
            return new ReconnectPlan(
                    ReconnectOutcome.REPLAY,
                    replay,
                    state.currentTurnFinished,
                    state.currentTurnFinishReason,
                    state.currentTurnId
            );
        }
    }

    public void resetAfterCoordinatorRestart(String sessionId, long persistedReservedIndex) {
        if (persistedReservedIndex < 0) {
            throw new IllegalArgumentException("persistedReservedIndex must be >= 0");
        }
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            state.committedTokens.clear();
            state.unpersistedTokens.clear();
            state.publishedHistory.clear();
            state.persistedThroughIndex = persistedReservedIndex;
            state.persistedBatchMaxIndex = persistedReservedIndex;
            state.tokenIndexReserved = persistedReservedIndex;
            state.lastReleased = persistedReservedIndex;
            state.lastCommitted = persistedReservedIndex;
            state.retainedMinIndex = persistedReservedIndex + 1L;
            state.currentTurnId = null;
            state.currentTurnFinished = false;
            state.currentTurnFinishReason = FinishReason.UNSPECIFIED;
        }
    }

    /**
     * Restores published token history after a Coordinator restart from durable PostgreSQL
     * batches so SSE {@code Last-Event-ID} replay works without in-memory state (§15.2).
     */
    public void restorePersistedHistory(
            String sessionId,
            List<PublishedTokenEvent> events,
            long persistedThroughIndex,
            String currentTurnId,
            FinishReason finishReason
    ) {
        restorePersistedHistory(
                sessionId,
                events,
                persistedThroughIndex,
                persistedThroughIndex,
                currentTurnId,
                finishReason);
    }

    /**
     * Restores published token history after a Coordinator restart while honoring
     * {@code tokenIndexReserved} (§15.1 crash safety): persisted batches remain
     * replayable up to the last durable batch index, while new turn numbering
     * resumes strictly above {@code max(persistedThroughIndex, tokenIndexReserved)}
     * so no SSE event ID emitted before a crash can ever be reused.
     */
    public void restorePersistedHistory(
            String sessionId,
            List<PublishedTokenEvent> events,
            long persistedThroughIndex,
            long tokenIndexReserved,
            String currentTurnId,
            FinishReason finishReason
    ) {
        requireNonBlank(sessionId, "sessionId");
        Objects.requireNonNull(events, "events must not be null");
        Objects.requireNonNull(finishReason, "finishReason must not be null");
        if (persistedThroughIndex < 0) {
            throw new IllegalArgumentException("persistedThroughIndex must be >= 0");
        }
        if (tokenIndexReserved < 0) {
            throw new IllegalArgumentException("tokenIndexReserved must be >= 0");
        }
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            state.committedTokens.clear();
            state.unpersistedTokens.clear();
            state.publishedHistory.clear();
            long maxBatchIndex = persistedThroughIndex;
            state.retainedMinIndex = 1L;
            for (PublishedTokenEvent event : events) {
                if (!sessionId.equals(event.sessionId())) {
                    throw new IllegalArgumentException("Persisted event session mismatch for " + sessionId);
                }
                state.publishedHistory.addLast(event);
                maxBatchIndex = Math.max(maxBatchIndex, event.tokenIndex());
            }
            long resumeWatermark = Math.max(maxBatchIndex, tokenIndexReserved);
            state.persistedBatchMaxIndex = maxBatchIndex;
            state.lastCommitted = resumeWatermark;
            state.lastReleased = resumeWatermark;
            state.persistedThroughIndex = resumeWatermark;
            state.tokenIndexReserved = Math.max(state.tokenIndexReserved, resumeWatermark);
            state.currentTurnId = currentTurnId;
            state.currentTurnFinished = finishReason != FinishReason.UNSPECIFIED;
            state.currentTurnFinishReason = finishReason;
        }
    }

    /**
     * Rolls back an unfinished turn started via {@link #startTurn(String, String)} when
     * durable persistence fails or races with a duplicate {@code Idempotency-Key}.
     */
    public void abortTurn(String sessionId, String turnId) {
        requireNonBlank(turnId, "turnId");
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            if (!turnId.equals(state.currentTurnId)) {
                return;
            }
            rollbackUnreleasedLocked(state);
            state.currentTurnId = null;
            state.currentTurnFinished = true;
            state.currentTurnFinishReason = FinishReason.CANCELLED;
        }
    }

    public SessionSnapshot snapshot(String sessionId) {
        SessionState state = requireSession(sessionId);
        synchronized (state) {
            return new SessionSnapshot(
                    state.sessionId,
                    state.pipelineGeneration,
                    state.currentTurnId,
                    state.lastCommitted,
                    state.lastReleased,
                    state.persistedThroughIndex,
                    state.tokenIndexReserved,
                    state.staleDropCount,
                    state.unpersistedTokens.size(),
                    state.currentTurnFinished,
                    state.currentTurnFinishReason
            );
        }
    }

    private void ensureReservation(SessionState state, long referenceIndex) {
        if (state.tokenIndexReserved - referenceIndex >= RESERVATION_LOW_WATERMARK
                && state.tokenIndexReserved >= referenceIndex) {
            return;
        }
        long target = state.tokenIndexReserved;
        while (target - referenceIndex < RESERVATION_LOW_WATERMARK || target < referenceIndex) {
            target += RESERVATION_BLOCK_SIZE;
        }
        reservationPersister.persistReservation(state.sessionId, target);
        state.tokenIndexReserved = target;
    }

    private FlushResult flushLocked(SessionState state) {
        int totalPersisted = 0;
        while (state.persistedThroughIndex < state.lastReleased) {
            long firstIndex = state.persistedThroughIndex + 1L;
            ReleasedToken first = state.unpersistedTokens.get(firstIndex);
            if (first == null) {
                break;
            }
            String batchTurnId = first.turnId();
            List<ReleasedToken> batch = new ArrayList<>(batchSize);
            long cursor = firstIndex;
            while (batch.size() < batchSize && cursor <= state.lastReleased) {
                ReleasedToken next = state.unpersistedTokens.get(cursor);
                if (next == null || !batchTurnId.equals(next.turnId())) {
                    break;
                }
                batch.add(next);
                cursor++;
            }

            int[] tokenIds = new int[batch.size()];
            String[] textChunks = new String[batch.size()];
            for (int i = 0; i < batch.size(); i++) {
                ReleasedToken rt = batch.get(i);
                tokenIds[i] = rt.tokenId();
                textChunks[i] = rt.textChunk();
            }

            try {
                batchPersister.persistBatch(state.sessionId, batchTurnId, firstIndex, tokenIds, textChunks);
            } catch (RuntimeException | Error ex) {
                return new FlushResult(false, totalPersisted, state.persistedThroughIndex, ex);
            }

            for (ReleasedToken rt : batch) {
                state.unpersistedTokens.remove(rt.tokenIndex());
            }
            state.persistedThroughIndex = firstIndex + batch.size() - 1L;
            totalPersisted += batch.size();
        }
        return new FlushResult(true, totalPersisted, state.persistedThroughIndex, null);
    }

    private SessionState requireSession(String sessionId) {
        requireNonBlank(sessionId, "sessionId");
        SessionState state = sessions.get(sessionId);
        if (state == null) {
            throw new IllegalArgumentException("Unknown session: " + sessionId);
        }
        return state;
    }

    private static void requireNonBlank(String value, String field) {
        if (value == null || value.isBlank()) {
            throw new IllegalArgumentException(field + " must not be null or blank");
        }
    }
}
