package com.gpumesh.spring;

import java.sql.Array;
import java.sql.PreparedStatement;
import java.sql.ResultSet;
import java.sql.SQLException;
import java.sql.Timestamp;
import java.time.Instant;
import java.util.List;
import java.util.Optional;

import org.springframework.jdbc.core.ConnectionCallback;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;
import org.springframework.transaction.annotation.Transactional;

/**
 * JDBC repository for durable sessions, session_turns, and session_token_batches
 * tables (ARCHITECTURE_v2.1 §15.1, §17).
 */
@Repository
public class SessionRepository {

    public static final String DEFAULT_MODEL_ID = "llama-3.2-1b";
    public static final String DEFAULT_MODEL_VERSION_ID = "00000000-0000-0000-0000-0000000000c1";
    private static final String DEFAULT_MODEL_ROW_ID = "00000000-0000-0000-0000-0000000000b1";

    private final JdbcTemplate jdbc;

    public SessionRepository(JdbcTemplate jdbc) {
        this.jdbc = jdbc;
    }

    /** Seeds the default model and model_version rows referenced by sessions/pipelines. */
    public void ensureModelDefaults() {
        jdbc.update("""
                INSERT INTO models (id, model_key, display_name, family, architecture, format)
                VALUES (?::uuid, ?, 'Llama 3.2 1B Instruct (Q4_K_M)', 'llama3', 'llama', 'GGUF')
                ON CONFLICT (id) DO NOTHING
                """, DEFAULT_MODEL_ROW_ID, DEFAULT_MODEL_ID);
        jdbc.update("""
                INSERT INTO model_versions (
                    id, model_id, version_tag, quantization, tied_embeddings,
                    total_layers, vocab_size, hidden_size, max_context_length, gguf_version)
                VALUES (?::uuid, ?::uuid, 'v1', 'Q4_K_M', TRUE, 16, 128256, 2048, 4096, 3)
                ON CONFLICT (id) DO NOTHING
                """, DEFAULT_MODEL_VERSION_ID, DEFAULT_MODEL_ROW_ID);
    }

    /** Inserts a new durable session row. */
    public void createSession(String sessionId, String modelId, int nCtx, long seed) {
        ensureModelDefaults();
        jdbc.update("""
                INSERT INTO sessions (
                    id, user_id, model_version_id, state, n_ctx, seed,
                    token_index_reserved, persisted_through_index)
                VALUES (?::uuid, ?::uuid, ?::uuid, 'CREATED', ?, ?, 0, 0)
                """, sessionId, NodeRepository.SYSTEM_USER_ID, DEFAULT_MODEL_VERSION_ID, nCtx, seed);
    }

    /** Persists the crash-safe token_index_reserved watermark. */
    public void updateReservation(String sessionId, long newReservedIndex) {
        jdbc.update("""
                UPDATE sessions
                SET token_index_reserved = GREATEST(token_index_reserved, ?), updated_at = NOW()
                WHERE id = ?::uuid
                """, newReservedIndex, sessionId);
    }

    /** Updates the durable session lifecycle state. */
    public void updateSessionState(String sessionId, String state) {
        jdbc.update(
                "UPDATE sessions SET state = ?, updated_at = NOW() WHERE id = ?::uuid",
                state,
                sessionId);
    }

    /**
     * Inserts a turn row idempotently by {@code (session_id, idempotency_key)}.
     *
     * @return {@code true} if a new row was inserted, {@code false} on duplicate key
     */
    public boolean insertTurn(
            String sessionId,
            String turnId,
            String idempotencyKey,
            String promptText,
            int[] promptTokenIds,
            int firstTokenIndex
    ) {
        Integer rows = jdbc.execute((ConnectionCallback<Integer>) con -> {
            try (PreparedStatement ps = con.prepareStatement("""
                    INSERT INTO session_turns (
                        id, session_id, idempotency_key, prompt_text, prompt_token_ids,
                        sampling_config, stop_config, first_token_index)
                    VALUES (?::uuid, ?::uuid, ?, ?, ?, '{}'::jsonb, '{}'::jsonb, ?)
                    ON CONFLICT (session_id, idempotency_key) DO NOTHING
                    """)) {
                ps.setString(1, turnId);
                ps.setString(2, sessionId);
                ps.setString(3, idempotencyKey);
                ps.setString(4, promptText);
                ps.setArray(5, con.createArrayOf("integer", box(promptTokenIds)));
                ps.setInt(6, firstTokenIndex);
                return ps.executeUpdate();
            }
        });
        return rows != null && rows > 0;
    }

    /** Finds a persisted turn by session and idempotency key. */
    public Optional<TurnRecord> findTurn(String sessionId, String idempotencyKey) {
        return jdbc.query("""
                SELECT id::text, prompt_text, prompt_token_ids, first_token_index, finish_reason
                FROM session_turns
                WHERE session_id = ?::uuid AND idempotency_key = ?
                """,
                rs -> {
                    if (!rs.next()) {
                        return Optional.empty();
                    }
                    return Optional.of(mapTurn(rs));
                },
                sessionId,
                idempotencyKey);
    }

    /** Returns the most recently created turn for a session. */
    public Optional<TurnRecord> latestTurn(String sessionId) {
        return jdbc.query("""
                SELECT id::text, prompt_text, prompt_token_ids, first_token_index, finish_reason
                FROM session_turns
                WHERE session_id = ?::uuid
                ORDER BY created_at DESC, first_token_index DESC
                LIMIT 1
                """,
                rs -> {
                    if (!rs.next()) {
                        return Optional.empty();
                    }
                    return Optional.of(mapTurn(rs));
                },
                sessionId);
    }

    /** Persists the final turn finish reason. */
    public void updateTurnFinishReason(String turnId, String finishReason) {
        jdbc.update(
                "UPDATE session_turns SET finish_reason = ? WHERE id = ?::uuid",
                finishReason,
                turnId);
    }

    /** Inserts a token batch and advances persisted_through_index in one transaction (§15.1). */
    @Transactional
    public void insertTokenBatch(
            String sessionId,
            String turnId,
            long firstTokenIndex,
            int[] tokenIds,
            String[] textChunks
    ) {
        jdbc.execute((ConnectionCallback<Integer>) con -> {
            try (PreparedStatement ps = con.prepareStatement("""
                    INSERT INTO session_token_batches (
                        session_id, first_token_index, turn_id, token_ids, text_chunks)
                    VALUES (?::uuid, ?, ?::uuid, ?, ?)
                    ON CONFLICT (session_id, first_token_index) DO NOTHING
                    """)) {
                ps.setString(1, sessionId);
                ps.setLong(2, firstTokenIndex);
                ps.setString(3, turnId);
                ps.setArray(4, con.createArrayOf("integer", box(tokenIds)));
                ps.setArray(5, con.createArrayOf("text", textChunks));
                return ps.executeUpdate();
            }
        });
        long lastIndex = firstTokenIndex + Math.max(0, tokenIds.length - 1L);
        jdbc.update("""
                UPDATE sessions
                SET persisted_through_index = GREATEST(persisted_through_index, ?), updated_at = NOW()
                WHERE id = ?::uuid
                """, lastIndex, sessionId);
    }

    /** Loads all persisted token batches for a session in token order. */
    public List<BatchRecord> loadTokenHistory(String sessionId) {
        return jdbc.query("""
                SELECT b.turn_id::text, b.first_token_index, b.token_ids, b.text_chunks
                FROM session_token_batches b
                JOIN session_turns t ON t.id = b.turn_id
                WHERE b.session_id = ?::uuid
                ORDER BY b.first_token_index, b.turn_id
                """,
                (rs, rowNum) -> new BatchRecord(
                        rs.getString(1),
                        rs.getInt(2),
                        readIntArray(rs, "token_ids"),
                        readTextArray(rs, "text_chunks")),
                sessionId);
    }

    /** Lists all durable sessions for restart restoration. */
    public List<SessionRecord> listSessions() {
        return jdbc.query("""
                SELECT s.id::text, m.model_key, s.state, s.persisted_through_index,
                       s.token_index_reserved, s.n_ctx, s.seed
                FROM sessions s
                JOIN model_versions mv ON mv.id = s.model_version_id
                JOIN models m ON m.id = mv.model_id
                ORDER BY s.created_at, s.id
                """,
                (rs, rowNum) -> mapSession(rs));
    }

    /** Returns one durable session record. */
    public Optional<SessionRecord> getSession(String sessionId) {
        return jdbc.query("""
                SELECT s.id::text, m.model_key, s.state, s.persisted_through_index,
                       s.token_index_reserved, s.n_ctx, s.seed
                FROM sessions s
                JOIN model_versions mv ON mv.id = s.model_version_id
                JOIN models m ON m.id = mv.model_id
                WHERE s.id = ?::uuid
                """,
                rs -> rs.next() ? Optional.of(mapSession(rs)) : Optional.empty(),
                sessionId);
    }

    /** Returns the total number of durable sessions. */
    public long countSessions() {
        Long count = jdbc.queryForObject("SELECT COUNT(*) FROM sessions", Long.class);
        return count == null ? 0L : count;
    }

    private static SessionRecord mapSession(ResultSet rs) throws SQLException {
        return new SessionRecord(
                rs.getString(1),
                rs.getString(2),
                rs.getString(3),
                rs.getLong(4),
                rs.getLong(5),
                rs.getInt(6),
                rs.getLong(7));
    }

    private static TurnRecord mapTurn(ResultSet rs) throws SQLException {
        return new TurnRecord(
                rs.getString(1),
                rs.getString(2),
                readIntArray(rs, "prompt_token_ids"),
                rs.getInt(4),
                rs.getString(5));
    }

    private static Integer[] box(int[] values) {
        Integer[] boxed = new Integer[values.length];
        for (int i = 0; i < values.length; i++) {
            boxed[i] = values[i];
        }
        return boxed;
    }

    private static int[] readIntArray(ResultSet rs, String column) throws SQLException {
        Array array = rs.getArray(column);
        if (array == null) {
            return new int[0];
        }
        Object raw = array.getArray();
        if (raw instanceof Integer[] boxed) {
            int[] out = new int[boxed.length];
            for (int i = 0; i < boxed.length; i++) {
                out[i] = boxed[i] == null ? 0 : boxed[i];
            }
            return out;
        }
        if (raw instanceof Number[] numbers) {
            int[] out = new int[numbers.length];
            for (int i = 0; i < numbers.length; i++) {
                out[i] = numbers[i] == null ? 0 : numbers[i].intValue();
            }
            return out;
        }
        return new int[0];
    }

    private static String[] readTextArray(ResultSet rs, String column) throws SQLException {
        Array array = rs.getArray(column);
        if (array == null) {
            return new String[0];
        }
        Object raw = array.getArray();
        if (raw instanceof String[] values) {
            return values;
        }
        return new String[0];
    }

    /** Durable session row. */
    public record SessionRecord(
            String sessionId,
            String modelId,
            String state,
            long persistedThroughIndex,
            long tokenIndexReserved,
            int nCtx,
            long seed
    ) {
    }

    /** Durable turn row. */
    public record TurnRecord(
            String turnId,
            String promptText,
            int[] promptTokenIds,
            int firstTokenIndex,
            String finishReason
    ) {
    }

    /** Durable token batch row. */
    public record BatchRecord(
            String turnId,
            int firstTokenIndex,
            int[] tokenIds,
            String[] textChunks
    ) {
    }
}
