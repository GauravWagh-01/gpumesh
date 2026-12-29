package com.gpumesh.spring;

import java.sql.Timestamp;
import java.time.Instant;
import java.util.HexFormat;
import java.util.List;

import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Repository;

/**
 * JDBC repository for durable node, node_state_transitions, node_certificates,
 * and enrollment_tokens tables (ARCHITECTURE_v2.1 §17).
 */
@Repository
public class NodeRepository {

    public static final String SYSTEM_USER_ID = "00000000-0000-0000-0000-0000000000aa";

    private final JdbcTemplate jdbc;

    public NodeRepository(JdbcTemplate jdbc) {
        this.jdbc = jdbc;
    }

    /** Ensures the service user referenced by enrollment_tokens.created_by exists. */
    public void ensureSystemUser() {
        jdbc.update("""
                INSERT INTO users (id, username, email, password_hash, role)
                VALUES (?::uuid, 'coordinator', 'coordinator@gpumesh.local', '!', 'SERVICE')
                ON CONFLICT (id) DO NOTHING
                """, SYSTEM_USER_ID);
    }

    /** Inserts a minimal node row if it does not exist (for foreign-key references). */
    public void ensureNodeRow(String nodeId) {
        jdbc.update("""
                INSERT INTO nodes (id, name, platform, state)
                VALUES (?::uuid, ?, 'unknown', 'OFFLINE')
                ON CONFLICT (id) DO NOTHING
                """, nodeId, nodeId);
    }

    /** Inserts or updates the durable node record. */
    public void upsertNode(
            String nodeId,
            String name,
            String platform,
            String state,
            Instant stateChangedAt,
            Instant enrolledAt
    ) {
        jdbc.update("""
                INSERT INTO nodes (id, name, platform, state, state_changed_at, enrolled_at)
                VALUES (?::uuid, ?, ?, ?, ?, ?)
                ON CONFLICT (id) DO UPDATE SET
                    name = EXCLUDED.name,
                    platform = EXCLUDED.platform,
                    state = EXCLUDED.state,
                    state_changed_at = EXCLUDED.state_changed_at
                """,
                nodeId,
                name,
                platform,
                state,
                Timestamp.from(stateChangedAt),
                Timestamp.from(enrolledAt));
    }

    /** Updates node state and appends a state transition row when the state changes. */
    public void updateNodeState(String nodeId, String state, String reason, Instant at) {
        ensureNodeRow(nodeId);
        String current = jdbc.query(
                "SELECT state FROM nodes WHERE id = ?::uuid",
                rs -> rs.next() ? rs.getString(1) : null,
                nodeId);
        jdbc.update(
                "UPDATE nodes SET state = ?, state_changed_at = ? WHERE id = ?::uuid",
                state,
                Timestamp.from(at),
                nodeId);
        if (current == null || !current.equals(state)) {
            recordTransition(nodeId, current, state, reason, at);
        }
    }

    /** Appends a row to node_state_transitions. */
    public void recordTransition(String nodeId, String fromState, String toState, String reason, Instant at) {
        ensureNodeRow(nodeId);
        jdbc.update("""
                INSERT INTO node_state_transitions (node_id, from_state, to_state, reason, at)
                VALUES (?::uuid, ?, ?, ?, ?)
                """, nodeId, fromState, toState, reason, Timestamp.from(at));
    }

    /** Inserts or updates a node certificate row. */
    public void upsertCertificate(String serial, String nodeId, Instant notAfter) {
        jdbc.update("""
                INSERT INTO node_certificates (serial, node_id, not_after)
                VALUES (?, ?::uuid, ?)
                ON CONFLICT (serial) DO UPDATE SET not_after = EXCLUDED.not_after
                """, serial, nodeId, Timestamp.from(notAfter));
    }

    /** Marks a certificate serial as revoked. */
    public void revokeCertificate(String serial, Instant revokedAt) {
        jdbc.update(
                "UPDATE node_certificates SET revoked_at = ? WHERE serial = ?",
                Timestamp.from(revokedAt),
                serial);
    }

    /** Persists a hashed single-use enrollment token. */
    public void insertEnrollmentToken(String tokenHashHex, Instant expiresAt) {
        byte[] hash = HexFormat.of().parseHex(tokenHashHex);
        jdbc.update("""
                INSERT INTO enrollment_tokens (token_hash, created_by, expires_at)
                VALUES (?, ?::uuid, ?)
                ON CONFLICT (token_hash) DO NOTHING
                """, hash, SYSTEM_USER_ID, Timestamp.from(expiresAt));
    }

    /** Marks a persisted enrollment token as consumed by the enrolled node. */
    public void markEnrollmentTokenUsed(String tokenHashHex, String nodeId, Instant usedAt) {
        byte[] hash = HexFormat.of().parseHex(tokenHashHex);
        jdbc.update("""
                UPDATE enrollment_tokens SET used_at = ?, used_by_node = ?::uuid
                WHERE token_hash = ?
                """, Timestamp.from(usedAt), nodeId, hash);
    }

    /** Lists durable nodes ordered by enrollment time. */
    public List<NodeRow> listNodes() {
        return jdbc.query("""
                SELECT id::text, name, platform, state, state_changed_at, enrolled_at
                FROM nodes ORDER BY enrolled_at, id
                """,
                (rs, rowNum) -> new NodeRow(
                        rs.getString(1),
                        rs.getString(2),
                        rs.getString(3),
                        rs.getString(4),
                        rs.getTimestamp(5).toInstant(),
                        rs.getTimestamp(6).toInstant()));
    }

    /** Durable node row. */
    public record NodeRow(
            String nodeId,
            String name,
            String platform,
            String state,
            Instant stateChangedAt,
            Instant enrolledAt
    ) {
    }
}
