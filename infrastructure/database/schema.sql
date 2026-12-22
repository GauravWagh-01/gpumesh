-- GPUmesh Control Plane — PostgreSQL Schema (v1.2-frozen)
--
-- Target: PostgreSQL 13+ (uses built-in gen_random_uuid()).
-- Persistence boundary (ADR-006):
--   This schema stores persistent metadata, worker/artifact registry state,
--   job & inference session lifecycle records, discrete audit events,
--   execution logs, and post-run summaries.
--   RAW HIGH-FREQUENCY TELEMETRY (GPU/CPU/RAM/network samples, live tok/s)
--   MUST STAY IN MEMORY (see TelemetryHub) and fan out via WebSocket/SSE.
--   Do NOT add high-frequency telemetry polling tables here.
--
-- Canonical architecture & enum baseline:
--   docs/architecture/ARCHITECTURE_v1.2-frozen.md
--   shared/protobuf/gpumesh_control.proto
--   shared/schemas/manifest.schema.json

-- ---------------------------------------------------------------------------
-- 1. users
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    username        VARCHAR(128) NOT NULL UNIQUE,
    email           VARCHAR(255) NOT NULL UNIQUE,
    password_hash   TEXT NOT NULL,
    role            VARCHAR(32) NOT NULL DEFAULT 'USER'
                        CHECK (role IN ('ADMIN', 'OPERATOR', 'USER', 'SERVICE')),
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_login_at   TIMESTAMPTZ
);

-- ---------------------------------------------------------------------------
-- 2. clusters
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS clusters (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name                VARCHAR(128) NOT NULL UNIQUE,
    description         TEXT,
    owner_user_id       UUID REFERENCES users(id) ON DELETE SET NULL,
    scheduling_policy   VARCHAR(64) NOT NULL DEFAULT 'PROPORTIONAL_VRAM'
                            CHECK (scheduling_policy IN ('PROPORTIONAL_VRAM', 'SINGLE_FIRST', 'MANUAL')),
    max_workers         INTEGER NOT NULL DEFAULT 64 CHECK (max_workers > 0),
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    config_json         JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_clusters_owner_user_id ON clusters (owner_user_id);

-- ---------------------------------------------------------------------------
-- 3. workers
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS workers (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    worker_key              VARCHAR(128) NOT NULL UNIQUE,
    cluster_id              UUID REFERENCES clusters(id) ON DELETE SET NULL,
    hostname                VARCHAR(255) NOT NULL,
    control_endpoint        VARCHAR(512) NOT NULL,
    p2p_host                VARCHAR(255) NOT NULL,
    p2p_port                INTEGER NOT NULL CHECK (p2p_port BETWEEN 1 AND 65535),
    state                   VARCHAR(32) NOT NULL DEFAULT 'DISCONNECTED'
                                CHECK (state IN (
                                    'DISCONNECTED',
                                    'AVAILABLE',
                                    'INITIALIZING',
                                    'STAGING_ARTIFACT',
                                    'LOADING_MODEL',
                                    'BUSY',
                                    'SYNCHRONIZING',
                                    'ERROR',
                                    'MAINTENANCE'
                                )),
    os_name                 VARCHAR(64),
    cpu_arch                VARCHAR(32),
    cpu_cores               INTEGER CHECK (cpu_cores IS NULL OR cpu_cores > 0),
    ram_total_bytes         BIGINT NOT NULL DEFAULT 0 CHECK (ram_total_bytes >= 0),
    gpu_name                VARCHAR(255),
    gpu_vendor              VARCHAR(64),
    compute_backend         VARCHAR(32) NOT NULL DEFAULT 'mock'
                                CHECK (compute_backend IN ('mock', 'cpu', 'cuda', 'vulkan', 'metal', 'rocm')),
    vram_total_bytes        BIGINT NOT NULL DEFAULT 0 CHECK (vram_total_bytes >= 0),
    disk_cache_total_bytes  BIGINT NOT NULL DEFAULT 0 CHECK (disk_cache_total_bytes >= 0),
    max_concurrent_sessions INTEGER NOT NULL DEFAULT 1 CHECK (max_concurrent_sessions > 0),
    engine_version          VARCHAR(64),
    capabilities_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    registered_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_heartbeat_at       TIMESTAMPTZ,
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_workers_cluster_id ON workers (cluster_id);
CREATE INDEX IF NOT EXISTS idx_workers_state ON workers (state);
CREATE INDEX IF NOT EXISTS idx_workers_last_heartbeat_at ON workers (last_heartbeat_at);

-- ---------------------------------------------------------------------------
-- 4. models
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS models (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_key       VARCHAR(128) NOT NULL UNIQUE,
    display_name    VARCHAR(255) NOT NULL,
    family          VARCHAR(64) NOT NULL DEFAULT 'llama3',
    -- Frozen to 'llama' for v1.2-frozen. Extend this CHECK constraint when
    -- additional model architectures (e.g., 'qwen2', 'mistral') are approved.
    architecture    VARCHAR(64) NOT NULL DEFAULT 'llama'
                        CHECK (architecture = 'llama'),
    format          VARCHAR(16) NOT NULL DEFAULT 'GGUF'
                        CHECK (format = 'GGUF'),
    description     TEXT,
    created_by      UUID REFERENCES users(id) ON DELETE SET NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_models_created_by ON models (created_by);

-- ---------------------------------------------------------------------------
-- 5. model_versions
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_versions (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_id            UUID NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    version_tag         VARCHAR(64) NOT NULL,
    quantization        VARCHAR(32),
    tied_embeddings     BOOLEAN NOT NULL DEFAULT FALSE,
    total_layers        INTEGER NOT NULL CHECK (total_layers > 0),
    vocab_size          INTEGER NOT NULL CHECK (vocab_size > 0),
    hidden_size         INTEGER NOT NULL CHECK (hidden_size > 0),
    max_context_length  INTEGER NOT NULL CHECK (max_context_length > 0),
    gguf_version        SMALLINT CHECK (gguf_version IS NULL OR gguf_version IN (2, 3)),
    alignment           INTEGER CHECK (alignment IS NULL OR alignment > 0),
    data_section_offset BIGINT CHECK (data_section_offset IS NULL OR data_section_offset >= 0),
    manifest_sha256     CHAR(64) CHECK (manifest_sha256 IS NULL OR manifest_sha256 ~ '^[0-9a-f]{64}$'),
    manifest_url        TEXT,
    metadata_json       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (model_id, version_tag)
);

CREATE INDEX IF NOT EXISTS idx_model_versions_model_id ON model_versions (model_id);

-- ---------------------------------------------------------------------------
-- 6. model_tensors
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_tensors (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_version_id    UUID NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    tensor_name         VARCHAR(255) NOT NULL,
    -- NULL denotes a global tensor (e.g., token_embd.weight, output_norm.weight, output.weight).
    layer_index         INTEGER CHECK (layer_index IS NULL OR layer_index >= 0),
    data_type           VARCHAR(32) NOT NULL,
    shape               BIGINT[] NOT NULL CHECK (cardinality(shape) BETWEEN 1 AND 4),
    -- Both GGUF-relative offset (from tensor data section) and absolute file offset are stored.
    gguf_offset         BIGINT NOT NULL CHECK (gguf_offset >= 0),
    absolute_offset     BIGINT NOT NULL CHECK (absolute_offset >= gguf_offset),
    size_bytes          BIGINT NOT NULL CHECK (size_bytes > 0),
    sha256              CHAR(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    UNIQUE (model_version_id, tensor_name)
);

CREATE INDEX IF NOT EXISTS idx_model_tensors_model_version_id ON model_tensors (model_version_id);
CREATE INDEX IF NOT EXISTS idx_model_tensors_version_layer ON model_tensors (model_version_id, layer_index);

-- ---------------------------------------------------------------------------
-- 7. model_artifacts
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS model_artifacts (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    model_version_id    UUID NOT NULL REFERENCES model_versions(id) ON DELETE CASCADE,
    -- NULL worker_id represents the canonical control-plane GGUF artifact;
    -- non-NULL represents a worker's selective HTTP-Range cached replica.
    worker_id           UUID REFERENCES workers(id) ON DELETE CASCADE,
    filename            VARCHAR(255) NOT NULL,
    artifact_url        TEXT NOT NULL,
    size_bytes          BIGINT NOT NULL CHECK (size_bytes > 0),
    sha256              CHAR(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    state               VARCHAR(32) NOT NULL DEFAULT 'REGISTERED'
                            CHECK (state IN (
                                'REGISTERED',
                                'INSPECTING',
                                'MANIFEST_GENERATED',
                                'AVAILABLE',
                                'DOWNLOADING',
                                'VERIFYING',
                                'CACHED',
                                'LOADING',
                                'READY',
                                'FAILED'
                            )),
    manifest_verified   BOOLEAN NOT NULL DEFAULT FALSE,
    has_global_tensors  BOOLEAN NOT NULL DEFAULT FALSE,
    cached_layers       INTEGER[] NOT NULL DEFAULT ARRAY[]::INTEGER[],
    cache_bytes_used    BIGINT NOT NULL DEFAULT 0 CHECK (cache_bytes_used >= 0),
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_model_artifacts_canonical
    ON model_artifacts (model_version_id)
    WHERE worker_id IS NULL;

CREATE UNIQUE INDEX IF NOT EXISTS uq_model_artifacts_worker_replica
    ON model_artifacts (model_version_id, worker_id)
    WHERE worker_id IS NOT NULL;

CREATE INDEX IF NOT EXISTS idx_model_artifacts_model_version_id ON model_artifacts (model_version_id);
CREATE INDEX IF NOT EXISTS idx_model_artifacts_worker_id ON model_artifacts (worker_id);
CREATE INDEX IF NOT EXISTS idx_model_artifacts_state ON model_artifacts (state);

-- ---------------------------------------------------------------------------
-- 8. compute_jobs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS compute_jobs (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id             UUID REFERENCES users(id) ON DELETE SET NULL,
    cluster_id          UUID REFERENCES clusters(id) ON DELETE SET NULL,
    model_version_id    UUID NOT NULL REFERENCES model_versions(id) ON DELETE RESTRICT,
    status              VARCHAR(32) NOT NULL DEFAULT 'ACCEPTED'
                            CHECK (status IN (
                                'ACCEPTED',
                                'RUNNING',
                                'PREFILL_COMPLETE',
                                'DECODE_STEP',
                                'COMPLETED',
                                'CANCELLED',
                                'FAILED'
                            )),
    priority            INTEGER NOT NULL DEFAULT 0,
    prompt_text         TEXT NOT NULL,
    max_context_tokens  INTEGER NOT NULL DEFAULT 4096 CHECK (max_context_tokens > 0),
    sampling_config     JSONB NOT NULL DEFAULT '{}'::jsonb,
    stop_config         JSONB NOT NULL DEFAULT '{}'::jsonb,
    error_code          VARCHAR(64),
    error_message       TEXT,
    submitted_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    CHECK (completed_at IS NULL OR completed_at >= submitted_at)
);

CREATE INDEX IF NOT EXISTS idx_compute_jobs_user_id ON compute_jobs (user_id);
CREATE INDEX IF NOT EXISTS idx_compute_jobs_cluster_id ON compute_jobs (cluster_id);
CREATE INDEX IF NOT EXISTS idx_compute_jobs_model_version_id ON compute_jobs (model_version_id);
CREATE INDEX IF NOT EXISTS idx_compute_jobs_status ON compute_jobs (status);

-- ---------------------------------------------------------------------------
-- 9. inference_sessions
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS inference_sessions (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id              UUID NOT NULL REFERENCES compute_jobs(id) ON DELETE CASCADE,
    model_version_id    UUID NOT NULL REFERENCES model_versions(id) ON DELETE RESTRICT,
    -- 64-bit unsigned wire ID mapped to the fixed 54-byte P2P binary header.
    wire_session_id     BIGINT NOT NULL UNIQUE,
    sequence_id         INTEGER NOT NULL DEFAULT 0 CHECK (sequence_id >= 0),
    pipeline_epoch      INTEGER NOT NULL DEFAULT 0 CHECK (pipeline_epoch >= 0),
    state               VARCHAR(32) NOT NULL DEFAULT 'CREATED'
                            CHECK (state IN (
                                'CREATED',
                                'ALLOCATING',
                                'PREFILLING',
                                'READY',
                                'DECODING',
                                'COMPLETED',
                                'EVICTED',
                                'ALLOCATION_FAILED',
                                'PREFILL_FAILED',
                                'WORKER_LOST',
                                'RECOVERY_REQUIRED',
                                'CANCELLED',
                                'EXPIRED'
                            )),
    sampling_config     JSONB NOT NULL DEFAULT '{}'::jsonb,
    stop_config         JSONB NOT NULL DEFAULT '{}'::jsonb,
    prompt_token_count  INTEGER NOT NULL DEFAULT 0 CHECK (prompt_token_count >= 0),
    generated_tokens    INTEGER NOT NULL DEFAULT 0 CHECK (generated_tokens >= 0),
    recovery_attempt    INTEGER NOT NULL DEFAULT 0 CHECK (recovery_attempt >= 0),
    finish_reason       VARCHAR(32)
                            CHECK (finish_reason IS NULL OR finish_reason IN (
                                'UNSPECIFIED',
                                'EOS_TOKEN',
                                'MAX_TOKENS',
                                'STOP_SEQUENCE',
                                'CANCELLED',
                                'WORKER_LOST',
                                'ERROR'
                            )),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    allocated_at        TIMESTAMPTZ,
    started_at          TIMESTAMPTZ,
    completed_at        TIMESTAMPTZ,
    evicted_at          TIMESTAMPTZ,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_inference_sessions_job_id ON inference_sessions (job_id);
CREATE INDEX IF NOT EXISTS idx_inference_sessions_model_version_id ON inference_sessions (model_version_id);
CREATE INDEX IF NOT EXISTS idx_inference_sessions_state ON inference_sessions (state);

-- ---------------------------------------------------------------------------
-- 10. job_assignments
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS job_assignments (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id                  UUID NOT NULL REFERENCES compute_jobs(id) ON DELETE CASCADE,
    session_id              UUID NOT NULL REFERENCES inference_sessions(id) ON DELETE CASCADE,
    worker_id               UUID NOT NULL REFERENCES workers(id) ON DELETE RESTRICT,
    pipeline_epoch          INTEGER NOT NULL DEFAULT 0 CHECK (pipeline_epoch >= 0),
    stage_id                INTEGER NOT NULL CHECK (stage_id >= 0),
    role                    VARCHAR(16) NOT NULL
                                CHECK (role IN ('FIRST', 'MIDDLE', 'LAST', 'SINGLE')),
    start_layer             INTEGER NOT NULL CHECK (start_layer >= 0),
    end_layer               INTEGER NOT NULL CHECK (end_layer >= start_layer),
    includes_token_embd     BOOLEAN NOT NULL DEFAULT FALSE,
    includes_output_norm    BOOLEAN NOT NULL DEFAULT FALSE,
    includes_output_weight  BOOLEAN NOT NULL DEFAULT FALSE,
    estimated_vram_bytes    BIGINT NOT NULL DEFAULT 0 CHECK (estimated_vram_bytes >= 0),
    estimated_kv_bytes      BIGINT NOT NULL DEFAULT 0 CHECK (estimated_kv_bytes >= 0),
    is_active               BOOLEAN NOT NULL DEFAULT TRUE,
    assigned_at             TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    released_at             TIMESTAMPTZ,
    UNIQUE (session_id, pipeline_epoch, stage_id)
);

CREATE INDEX IF NOT EXISTS idx_job_assignments_job_id ON job_assignments (job_id);
CREATE INDEX IF NOT EXISTS idx_job_assignments_session_id ON job_assignments (session_id);
CREATE INDEX IF NOT EXISTS idx_job_assignments_worker_id ON job_assignments (worker_id);

-- ---------------------------------------------------------------------------
-- 11. session_events
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS session_events (
    id                  BIGSERIAL PRIMARY KEY,
    session_id          UUID NOT NULL REFERENCES inference_sessions(id) ON DELETE CASCADE,
    worker_id           UUID REFERENCES workers(id) ON DELETE SET NULL,
    event_type          VARCHAR(64) NOT NULL,
    from_state          VARCHAR(32)
                            CHECK (from_state IS NULL OR from_state IN (
                                'CREATED',
                                'ALLOCATING',
                                'PREFILLING',
                                'READY',
                                'DECODING',
                                'COMPLETED',
                                'EVICTED',
                                'ALLOCATION_FAILED',
                                'PREFILL_FAILED',
                                'WORKER_LOST',
                                'RECOVERY_REQUIRED',
                                'CANCELLED',
                                'EXPIRED'
                            )),
    to_state            VARCHAR(32)
                            CHECK (to_state IS NULL OR to_state IN (
                                'CREATED',
                                'ALLOCATING',
                                'PREFILLING',
                                'READY',
                                'DECODING',
                                'COMPLETED',
                                'EVICTED',
                                'ALLOCATION_FAILED',
                                'PREFILL_FAILED',
                                'WORKER_LOST',
                                'RECOVERY_REQUIRED',
                                'CANCELLED',
                                'EXPIRED'
                            )),
    sequence_pos        INTEGER CHECK (sequence_pos IS NULL OR sequence_pos >= 0),
    payload_json        JSONB NOT NULL DEFAULT '{}'::jsonb,
    occurred_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_session_events_session_id ON session_events (session_id);
CREATE INDEX IF NOT EXISTS idx_session_events_worker_id ON session_events (worker_id);
CREATE INDEX IF NOT EXISTS idx_session_events_occurred_at ON session_events (occurred_at);

-- ---------------------------------------------------------------------------
-- 12. execution_summaries
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS execution_summaries (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id          UUID NOT NULL UNIQUE REFERENCES inference_sessions(id) ON DELETE CASCADE,
    job_id              UUID NOT NULL REFERENCES compute_jobs(id) ON DELETE CASCADE,
    model_version_id    UUID NOT NULL REFERENCES model_versions(id) ON DELETE RESTRICT,
    status              VARCHAR(32) NOT NULL
                            CHECK (status IN (
                                'ACCEPTED',
                                'RUNNING',
                                'PREFILL_COMPLETE',
                                'DECODE_STEP',
                                'COMPLETED',
                                'CANCELLED',
                                'FAILED'
                            )),
    finish_reason       VARCHAR(32) NOT NULL
                            CHECK (finish_reason IN (
                                'UNSPECIFIED',
                                'EOS_TOKEN',
                                'MAX_TOKENS',
                                'STOP_SEQUENCE',
                                'CANCELLED',
                                'WORKER_LOST',
                                'ERROR'
                            )),
    prompt_tokens       INTEGER NOT NULL DEFAULT 0 CHECK (prompt_tokens >= 0),
    generated_tokens    INTEGER NOT NULL DEFAULT 0 CHECK (generated_tokens >= 0),
    prefill_latency_ms  DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (prefill_latency_ms >= 0),
    decode_latency_ms   DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (decode_latency_ms >= 0),
    avg_tokens_per_sec  DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (avg_tokens_per_sec >= 0),
    recovery_count      INTEGER NOT NULL DEFAULT 0 CHECK (recovery_count >= 0),
    started_at          TIMESTAMPTZ NOT NULL,
    completed_at        TIMESTAMPTZ NOT NULL,
    CHECK (completed_at >= started_at)
);

CREATE INDEX IF NOT EXISTS idx_execution_summaries_job_id ON execution_summaries (job_id);
CREATE INDEX IF NOT EXISTS idx_execution_summaries_model_version_id ON execution_summaries (model_version_id);
CREATE INDEX IF NOT EXISTS idx_execution_summaries_completed_at ON execution_summaries (completed_at);

-- ---------------------------------------------------------------------------
-- 13. execution_logs
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS execution_logs (
    id              BIGSERIAL PRIMARY KEY,
    job_id          UUID REFERENCES compute_jobs(id) ON DELETE CASCADE,
    session_id      UUID REFERENCES inference_sessions(id) ON DELETE CASCADE,
    worker_id       UUID REFERENCES workers(id) ON DELETE SET NULL,
    severity        VARCHAR(16) NOT NULL
                        CHECK (severity IN ('TRACE', 'DEBUG', 'INFO', 'WARN', 'ERROR', 'FATAL')),
    component       VARCHAR(64) NOT NULL,
    error_code      VARCHAR(64),
    message         TEXT NOT NULL,
    details_json    JSONB NOT NULL DEFAULT '{}'::jsonb,
    logged_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_execution_logs_job_id ON execution_logs (job_id);
CREATE INDEX IF NOT EXISTS idx_execution_logs_session_id ON execution_logs (session_id);
CREATE INDEX IF NOT EXISTS idx_execution_logs_worker_id ON execution_logs (worker_id);
CREATE INDEX IF NOT EXISTS idx_execution_logs_logged_at ON execution_logs (logged_at);
