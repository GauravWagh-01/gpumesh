# GPUmesh — Frozen Architecture Specification Reference (v1.2-frozen)

**Version:** 1.2-frozen
**Date:** 20 December 2026
**Status:** Frozen Architecture Specification
**Primary Execution Model:** Layer-wise Pipeline Parallelism

This file records the non-negotiable architectural decisions and contracts for every GPUmesh development run.

## 1. Planes & Technology Stack

| Component | Technology | Responsibility |
|---|---|---|
| Desktop Client | C# / .NET 10 / WinUI 3 (`apps/desktop/`) | Raw prompt submission (REST), UTF-8 token stream view (WebSocket), cluster monitor UI |
| Control Plane | Java 25 / Spring Boot (`backend/gpumesh-server/`) | Auth, Worker Manager, Job Scheduler, Model Manager, Session Coordinator, Artifact Manager, Telemetry Manager, Tokenizer/Detokenizer Service |
| Compute Engine | C++20 + `llama.cpp` / GGML (`compute-engine/`) | Custom layer-wise pipeline execution, local KV caches, sampling, mock backend |
| Control Protocol | gRPC / Protocol Buffers (`shared/protobuf/`) | Control messages only — NO intermediate activations or token-ID return traffic |
| Data Protocol | Persistent Raw TCP | Direct worker-to-worker binary tensor streaming & `LAST`→`FIRST` `INT32` token-ID return |
| Artifact Transfer | HTTP Range Requests (`shared/schemas/`) | Selective byte-range retrieval from one canonical GGUF + `manifest.json` |
| Database | PostgreSQL (`infrastructure/database/`) | Persistent metadata and job summaries |
| Local UI Storage | SQLite | Desktop configuration |
| Live Telemetry | In-memory + WebSocket / SSE | High-frequency GPU/CPU/RAM/network metrics |
| Web Frontend | React / TypeScript / Vite (`apps/web/gpumesh-web/`) | **Deferred** (ADR-009) — do not modify |

## 2. Explicit Pipeline Roles (ADR-011)

- **`FIRST`**: Receives initial `INT32` token IDs from Coordinator and subsequent `INT32` token IDs from `LAST` over P2P TCP. Runs `token_embd.weight` + layers `0..k`, maintains local KV cache, forwards hidden state to `MIDDLE` or `LAST`.
- **`MIDDLE`**: Runs layers `k+1..m`, maintains local KV cache, forwards hidden state to next stage. Multiple `MIDDLE` stages allowed.
- **`LAST`**: Runs layers `m+1..L-1`, final norm (`output_norm.weight`), LM head (`output.weight` or `token_embd.weight` if `tied_embeddings=true`), sampling (`SamplingConfig`), and **synchronous** `StopConfig` check (`eos_token_ids`, `max_tokens`).
  - During prefill, computes final norm, LM head, and logits **only for the final prompt token (`P - 1`)**.
  - If continuing: sends 4-byte signed `INT32` token ID to `FIRST` over P2P TCP.
  - If stopping: sends `DECODE_COMPLETE` to `FIRST` over P2P TCP.
  - Asynchronously emits token event to Coordinator over gRPC.
- **`SINGLE`**: Full model (`0..L-1`) on one worker; no P2P ring connection; async gRPC token events to Coordinator.

## 3. Tokenization & Cancellation (ADR-013, ADR-021, ADR-022)

- **Coordinator** is the single owner of tokenization/detokenization (thin C++/JNI or sidecar wrapper around `llama.cpp`).
- Token IDs on the wire and in `IComputeBackend` are **32-bit signed integers (`int32_t` / `INT32`)**, matching `llama_token`.
- User-initiated `CANCEL` or Coordinator-side string stop sequences issue `CANCEL_SESSION`; up to **1 in-flight token** may be discarded.

## 4. Binary P2P Protocol Fields

| Field | Type | Description |
|---|---|---|
| Magic | `uint32_t` | Protocol identifier (`0x47504D53`, ASCII `"GPMS"` little-endian) |
| Version | `uint16_t` | Protocol version (`1`) |
| Message Type | `uint16_t` | `ACTIVATION_DATA`, `TOKEN_ID`, `PREFILL_COMPLETE`, `DECODE_COMPLETE`, `SESSION_ERROR`, `HEARTBEAT`, `CANCEL`, `TRANSFER_ACK` |
| Session ID | `uint64_t` | Inference session identifier (mapped from UUID in control plane) |
| Sequence ID | `uint32_t` | Batch / stream sequence identifier |
| Sequence Position (`sequence_pos`) | `uint32_t` | Token offset (`n_past`) for RoPE and KV-cache indexing |
| Stage ID | `uint16_t` | Pipeline stage |
| Tensor ID | `uint16_t` | Tensor identifier |
| Data Type | `uint16_t` | `FP32`, `FP16`, `BF16`, `INT32` |
| Dimensions | `uint32_t[4]` | Tensor shape |
| Payload Length | `uint64_t` | Payload size in bytes |
| Payload | `byte[]` | Binary tensor data or 4-byte `INT32` token ID |

Byte order: **explicitly fixed to little-endian** (see `docs/api/PROTOCOLS.md`).

## 5. Control-Plane gRPC Operations

`REGISTER_WORKER`, `WORKER_HEARTBEAT`, `REPORT_CAPABILITIES`, `REGISTER_MODEL`, `REPORT_ARTIFACT_AVAILABILITY`, `SUBMIT_JOB`, `ALLOCATE_SESSION` (carries `SamplingConfig` & `StopConfig`), `ASSIGN_PIPELINE`, `CANCEL_SESSION`, `REPORT_WORKER_FAILURE`, `REPORT_EXECUTION_STATUS` (carries async generated token events), `EVICT_SESSION`.

## 6. States

- **Worker states:** `DISCONNECTED`, `AVAILABLE`, `INITIALIZING`, `STAGING_ARTIFACT`, `LOADING_MODEL`, `BUSY`, `SYNCHRONIZING`, `ERROR`, `MAINTENANCE`
- **Session states:** `CREATED`, `ALLOCATING`, `PREFILLING`, `READY`, `DECODING`, `COMPLETED`, `EVICTED`, `ALLOCATION_FAILED`, `PREFILL_FAILED`, `WORKER_LOST`, `RECOVERY_REQUIRED`, `CANCELLED`, `EXPIRED`
- **Artifact states:** `REGISTERED`, `INSPECTING`, `MANIFEST_GENERATED`, `AVAILABLE`, `DOWNLOADING`, `VERIFYING`, `CACHED`, `LOADING`, `READY`, `FAILED`

## 7. Canonical GGUF Artifact & Manifest (ADR-005, ADR-014, ADR-015, ADR-019, ADR-020)

- One canonical GGUF + `manifest.json`; no static pre-sliced stage GGUFs.
- Two-pass manifest creation: (1) parse GGUF header & offsets, (2) stream tensor ranges to compute per-tensor SHA-256.
- Per-layer SHA-256 digest = SHA-256 of sorted tensor names and their tensor digests.
- Records `global_tensors` (`token_embd.weight`, `output_norm.weight`, and `output.weight` when untied) and `tied_embeddings` boolean.
- Both GGUF-relative `offset` and `absolute_offset` are stored.
- Worker cache layout: `cache/models/<model_id>/{manifest.json, global/*, layers/layer-NNN/{tensors.bin, checksums.json}}`.
- Milestone 3 decides: **Synthetic Local GGUF Assembly** vs **Direct GGML Buffer Population**.

## 8. `IComputeBackend` & `llama.cpp` Scope (ADR-016, ADR-017, ADR-018)

- Initial real-model scope: **standard `llama` GGUF architecture only** (Llama 3 / 3.x).
- `IComputeBackend` methods: `initialize(StageRole)`, `load_model_shard(ShardAssignment)`, `allocate_kv_cache(session_id, SessionConfig)`, `run_prefill(ExecutionRequest)`, `run_decode_step(ExecutionRequest)`, `evict_session(session_id)`.
- Mandatory Milestone 4 `llama.cpp` notes:
  1. Call `llama_set_causal_attn(ctx, true)` on intermediate shards.
  2. Patch `inp_out_ids` output selection to trigger on shard-final `end_layer`.

## 9. Failure Recovery (ADR-010)

On worker failure during inference: mark pipeline unavailable, stop dependent stages, mark session `RECOVERY_REQUIRED`, select replacement pipeline (may use different layer boundaries), fetch assigned ranges via HTTP Range, allocate new KV caches, reconstruct session from original prompt + committed token history, re-run prefill, resume decode.

## 10. Roadmap Milestones

1. **Milestone 1:** Architecture and Foundation (contracts, `.proto`, C++ headers, binary wire spec, manifest schema, session lifecycle)
2. **Milestone 2:** Four-Worker Simulation (CPU mock backend, 4 independent worker processes, Worker Manager, direct P2P TCP ring, `LAST`→`FIRST` `INT32` return, `DECODE_COMPLETE`, failure tests)
3. **Milestone 3:** Artifact and Session Foundation (GGUF header inspector, `manifest.json` generator, HTTP Range server/fetcher, `global/` + `layers/` cache, SHA-256 verification, Milestone 3 loading strategy decision, `ALLOCATE_KV_CACHE`/`RUN_PREFILL`/`RUN_DECODE_STEP`/`EVICT_SESSION` with mock backend)
4. **Milestone 4:** Custom C++ Pipeline Runtime (`llama.cpp`/GGML integration, fork vs custom graph builder decision, causal attention & `inp_out_ids` patch, partial-layer execution, `FIRST`/`MIDDLE`/`LAST`/`SINGLE`, local KV caches, RoPE, recovery)
5. **Milestone 5:** Monitoring and Dashboard (in-memory telemetry, WebSocket/SSE, WinUI 3 dashboard, UTF-8 token streaming UI, PostgreSQL job summaries)
6. **Milestone 6:** Physical Network Workers (remote registration, authenticated/TLS P2P, remote artifact distribution & caching, multi-PC validation)
7. **Milestone 7:** Optimization (TCP tuning, tensor serialization, VRAM efficiency, resource-aware scheduling, load balancing, benchmarks)
