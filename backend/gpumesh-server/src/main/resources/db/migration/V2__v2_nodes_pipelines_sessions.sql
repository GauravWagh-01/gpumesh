-- GPUmesh Control Plane — PostgreSQL Schema (v2.1)
--
-- Additive Flyway migration implementing ARCHITECTURE_v2.1.md §17.
-- Target: PostgreSQL 13+ (uses built-in gen_random_uuid()).
--
-- Persistence boundary:
--   PostgreSQL holds durable Coordinator state only.
--   Heartbeats, resource samples, and polling metrics live only in memory
--   (NodeManager / TelemetryHub). Drop node_heartbeats if present.

DROP TABLE IF EXISTS node_heartbeats;

-- ---------------------------------------------------------------------------
-- 1. nodes
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS nodes (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name                TEXT NOT NULL,
    platform            TEXT NOT NULL,
    state               TEXT NOT NULL DEFAULT 'OFFLINE'
                            CHECK (state IN ('READY', 'UNHEALTHY', 'OFFLINE', 'DRAINING')),
    state_changed_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    enrolled_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_nodes_state ON nodes (state);

-- ---------------------------------------------------------------------------
-- 2. node_state_transitions
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS node_state_transitions (
    id          BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    node_id     UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    from_state  TEXT CHECK (from_state IS NULL OR from_state IN ('READY', 'UNHEALTHY', 'OFFLINE', 'DRAINING')),
    to_state    TEXT NOT NULL CHECK (to_state IN ('READY', 'UNHEALTHY', 'OFFLINE', 'DRAINING')),
    reason      TEXT,
    at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_node_state_transitions_node_id ON node_state_transitions (node_id);
CREATE INDEX IF NOT EXISTS idx_node_state_transitions_at ON node_state_transitions (at);

-- ---------------------------------------------------------------------------
-- 3. node_certificates
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS node_certificates (
    serial      TEXT PRIMARY KEY,
    node_id     UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
    not_after   TIMESTAMPTZ NOT NULL,
    revoked_at  TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_node_certificates_node_id ON node_certificates (node_id);
CREATE INDEX IF NOT EXISTS idx_node_certificates_not_after ON node_certificates (not_after);

-- ---------------------------------------------------------------------------
-- 4. enrollment_tokens
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS enrollment_tokens (
    token_hash      BYTEA PRIMARY KEY,
    created_by      UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    expires_at      TIMESTAMPTZ NOT NULL,
    used_at         TIMESTAMPTZ,
    used_by_node    UUID REFERENCES nodes(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_enrollment_tokens_expires_at ON enrollment_tokens (expires_at);

-- ---------------------------------------------------------------------------
-- 5. pipelines
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS pipelines (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_version_id    UUID NOT NULL REFERENCES model_versions(id) ON DELETE RESTRICT,
    generation          BIGINT NOT NULL DEFAULT 1 CHECK (generation >= 0),
    state               TEXT NOT NULL DEFAULT 'PLANNING'
                            CHECK (state IN ('PLANNING', 'LOADING', 'ACTIVE', 'DRAINING', 'RELEASED', 'FAILED')),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_pipelines_model_version_id ON pipelines (model_version_id);
CREATE INDEX IF NOT EXISTS idx_pipelines_state ON pipelines (state);

-- ---------------------------------------------------------------------------
-- 6. pipeline_stages
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS pipeline_stages (
    pipeline_id     UUID NOT NULL REFERENCES pipelines(id) ON DELETE CASCADE,
    generation      BIGINT NOT NULL CHECK (generation >= 0),
    stage_index     INTEGER NOT NULL CHECK (stage_index >= 0),
    node_id         UUID NOT NULL REFERENCES nodes(id) ON DELETE RESTRICT,
    role            TEXT NOT NULL CHECK (role IN ('FIRST', 'MIDDLE', 'LAST', 'SINGLE')),
    layer_start     INTEGER NOT NULL CHECK (layer_start >= 0),
    layer_end       INTEGER NOT NULL CHECK (layer_end >= layer_start),
    backend         TEXT NOT NULL,
    gpu_layers      INTEGER NOT NULL DEFAULT 0 CHECK (gpu_layers >= 0),
    PRIMARY KEY (pipeline_id, generation, stage_index)
);

CREATE INDEX IF NOT EXISTS idx_pipeline_stages_node_id ON pipeline_stages (node_id);

-- ---------------------------------------------------------------------------
-- 7. sessions
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS sessions (
    id                          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id                     UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    model_version_id            UUID NOT NULL REFERENCES model_versions(id) ON DELETE RESTRICT,
    pipeline_id                 UUID REFERENCES pipelines(id) ON DELETE SET NULL,
    state                       TEXT NOT NULL DEFAULT 'CREATED',
    n_ctx                       INTEGER NOT NULL DEFAULT 4096 CHECK (n_ctx > 0),
    seed                        BIGINT NOT NULL DEFAULT 0,
    token_index_reserved        INTEGER NOT NULL DEFAULT 0 CHECK (token_index_reserved >= 0),
    persisted_through_index     INTEGER NOT NULL DEFAULT 0 CHECK (persisted_through_index >= 0),
    created_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at                  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_sessions_user_id ON sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_sessions_model_version_id ON sessions (model_version_id);
CREATE INDEX IF NOT EXISTS idx_sessions_pipeline_id ON sessions (pipeline_id);
CREATE INDEX IF NOT EXISTS idx_sessions_state ON sessions (state);

-- ---------------------------------------------------------------------------
-- 8. session_turns
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS session_turns (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id          UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    idempotency_key     TEXT NOT NULL,
    prompt_text         TEXT NOT NULL,
    -- Full templated context for this turn; INV-4 signed INT32 token IDs.
    prompt_token_ids    INTEGER[] NOT NULL,
    sampling_config     JSONB NOT NULL DEFAULT '{}'::jsonb,
    stop_config         JSONB NOT NULL DEFAULT '{}'::jsonb,
    first_token_index   INTEGER NOT NULL CHECK (first_token_index >= 0),
    finish_reason       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (session_id, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_session_turns_session_id ON session_turns (session_id);

-- ---------------------------------------------------------------------------
-- 9. session_token_batches
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS session_token_batches (
    session_id          UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    first_token_index   INTEGER NOT NULL CHECK (first_token_index >= 0),
    turn_id             UUID NOT NULL REFERENCES session_turns(id) ON DELETE CASCADE,
    token_ids           INTEGER[] NOT NULL,
    text_chunks         TEXT[] NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (session_id, first_token_index)
);

CREATE INDEX IF NOT EXISTS idx_session_token_batches_turn_id ON session_token_batches (turn_id);
