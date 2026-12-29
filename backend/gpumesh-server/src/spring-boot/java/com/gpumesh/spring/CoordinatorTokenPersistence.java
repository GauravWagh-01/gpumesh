package com.gpumesh.spring;

import com.gpumesh.control.TokenCommitManager;
import com.gpumesh.control.TokenCommitManager.PublishedTokenEvent;
import com.gpumesh.model.DomainTypes.FinishReason;
import com.gpumesh.spring.SessionRepository.BatchRecord;
import com.gpumesh.spring.SessionRepository.SessionRecord;
import com.gpumesh.spring.SessionRepository.TurnRecord;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

import org.springframework.stereotype.Component;

/**
 * Bridges {@link TokenCommitManager} persistence callbacks and restart restoration
 * to durable PostgreSQL tables (Target 4).
 */
@Component
public class CoordinatorTokenPersistence
        implements TokenCommitManager.ReservationPersister, TokenCommitManager.BatchPersister {

    private final SessionRepository sessionRepository;

    public CoordinatorTokenPersistence(SessionRepository sessionRepository) {
        this.sessionRepository = sessionRepository;
    }

    @Override
    public void persistReservation(String sessionId, long newReservedIndex) {
        sessionRepository.updateReservation(sessionId, newReservedIndex);
    }

    @Override
    public void persistBatch(
            String sessionId,
            String turnId,
            long firstTokenIndex,
            int[] tokenIds,
            String[] textChunks
    ) {
        sessionRepository.insertTokenBatch(sessionId, turnId, firstTokenIndex, tokenIds, textChunks);
    }

    /** Restores all durable sessions into an empty in-memory {@link TokenCommitManager}. */
    public void restoreAll(TokenCommitManager manager) {
        for (SessionRecord session : sessionRepository.listSessions()) {
            restoreOne(manager, session);
        }
    }

    /** Restores a single durable session if it is not yet tracked in memory. */
    public void restoreSession(TokenCommitManager manager, String sessionId) {
        Optional<SessionRecord> session = sessionRepository.getSession(sessionId);
        if (session.isPresent()) {
            try {
                manager.snapshot(sessionId);
            } catch (IllegalArgumentException notTracked) {
                restoreOne(manager, session.get());
            }
        }
    }

    private void restoreOne(TokenCommitManager manager, SessionRecord session) {
        String sessionId = session.sessionId();
        try {
            manager.snapshot(sessionId);
            return;
        } catch (IllegalArgumentException notTracked) {
            manager.createSession(sessionId, 1L);
        }
        List<BatchRecord> batches = sessionRepository.loadTokenHistory(sessionId);
        List<PublishedTokenEvent> events = new ArrayList<>();
        for (BatchRecord batch : batches) {
            for (int i = 0; i < batch.tokenIds().length; i++) {
                long index = batch.firstTokenIndex() + i;
                String text = i < batch.textChunks().length ? batch.textChunks()[i] : "";
                events.add(new PublishedTokenEvent(sessionId, batch.turnId(), index, text));
            }
        }
        Optional<TurnRecord> latestTurn = sessionRepository.latestTurn(sessionId);
        FinishReason finishReason = latestTurn
                .map(turn -> parseFinishReason(turn.finishReason()))
                .orElse(FinishReason.UNSPECIFIED);
        String currentTurnId = events.isEmpty()
                ? latestTurn.map(TurnRecord::turnId).orElse(null)
                : events.get(events.size() - 1).turnId();
        manager.restorePersistedHistory(
                sessionId,
                events,
                session.persistedThroughIndex(),
                session.tokenIndexReserved(),
                currentTurnId,
                finishReason);
    }

    private static FinishReason parseFinishReason(String value) {
        if (value == null || value.isBlank()) {
            return FinishReason.UNSPECIFIED;
        }
        try {
            return FinishReason.valueOf(value);
        } catch (IllegalArgumentException unknown) {
            return FinishReason.UNSPECIFIED;
        }
    }
}
