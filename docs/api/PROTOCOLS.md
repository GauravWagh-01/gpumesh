# GPUmesh Wire & Control Protocols Specification (v1.2-frozen)

**Status:** Frozen Contract (Milestone 1)  
**Control Plane Schema:** [gpumesh_control.proto](../../shared/protobuf/gpumesh_control.proto) (`gpumesh.control.v1`)  
**Artifact Manifest Schema:** [manifest.schema.json](../../shared/schemas/manifest.schema.json) / [MANIFEST_SCHEMA.md](../architecture/MANIFEST_SCHEMA.md)  
**Architecture Baseline:** [ARCHITECTURE_v1.2-frozen.md](../architecture/ARCHITECTURE_v1.2-frozen.md)

---

## 1. Plane Separation

| Plane | Transport | Permitted Traffic | Forbidden Traffic |
|---|---|---|---|
| **Control Plane** | gRPC / Protocol Buffers (`gpumesh.control.v1`) | Registration, heartbeats, capabilities, model/artifact metadata, job submission, session allocation, pipeline assignment, cancellation, failure reports, async `TokenEvent` notifications, eviction | Intermediate activation tensors, hidden states, logits, KV-cache tensors, synchronous `LAST`→`FIRST` decode token-ID loop |
| **Data Plane** | Persistent Raw TCP (binary framed, little-endian) | Worker-to-worker `ACTIVATION_DATA` streaming, `LAST`→`FIRST` 4-byte `INT32` `TOKEN_ID` return, `PREFILL_COMPLETE`, `DECODE_COMPLETE`, `CANCEL`, `HEARTBEAT`, `SESSION_ERROR`, `TRANSFER_ACK` | Raw prompt text, tokenizer calls, model weights |
| **Artifact Plane** | HTTP/1.1 or HTTP/2 Range Requests (`206 Partial Content`) | Canonical GGUF byte-range downloads and `manifest.json` retrieval | Live inference tensors |

---

## 2. P2P TCP Binary Framing Specification

### 2.1 Global Constants

| Constant | Value | Notes |
|---|---|---|
| Byte Order | **Little-endian** | Fixed for all integer header fields and numeric payload elements |
| `MAGIC` | `0x47504D53` | ASCII `"GPMS"` as little-endian `uint32_t`; wire bytes: `53 4D 50 47` |
| `VERSION` | `1` | Encoded as `uint16_t` (`01 00` on the wire) |
| `HEADER_SIZE` | `54` bytes | Fixed, **no struct padding**; serialize/deserialize field-by-field |
| `MAX_PAYLOAD_BYTES` | `268435456` | `256 MiB` (`256 × 1024 × 1024`) hard upper bound per frame |

### 2.2 Fixed 54-Byte Header Layout

Every frame consists of a **54-byte fixed header** immediately followed by `payload_length` raw bytes.

| Offset | Size (bytes) | Field | C++ Type | Description |
|---:|---:|---|---|---|
| `0` | `4` | `magic` | `uint32_t` | Protocol magic `0x47504D53` (`53 4D 50 47` on wire) |
| `4` | `2` | `version` | `uint16_t` | Protocol version (`1`) |
| `6` | `2` | `message_type` | `uint16_t` | [`MessageType`](#23-messagetype-enum) enum value (`1..8`) |
| `8` | `8` | `session_id` | `uint64_t` | Inference session ID (mapped from control-plane UUID; `0` for link-level `HEARTBEAT`) |
| `16` | `4` | `sequence_id` | `uint32_t` | Batch / stream sequence identifier |
| `20` | `4` | `sequence_pos` | `uint32_t` | Token offset (`n_past`) for RoPE and KV-cache indexing |
| `24` | `2` | `stage_id` | `uint16_t` | Sender pipeline stage ID |
| `26` | `2` | `tensor_id` | `uint16_t` | Logical tensor identifier (or stop reason code for `DECODE_COMPLETE`) |
| `28` | `2` | `data_type` | `uint16_t` | [`DataType`](#24-datatype-enum) enum value (`1..4`, or `0` when unused) |
| `30` | `16` | `dims` | `uint32_t[4]` | Tensor dimensions `[d0, d1, d2, d3]`, 4 × little-endian `uint32_t` |
| `46` | `8` | `payload_length` | `uint64_t` | Byte length of following payload (`0 <= payload_length <= MAX_PAYLOAD_BYTES`) |

**Total header size:** `4 + 2 + 2 + 8 + 4 + 4 + 2 + 2 + 2 + 16 + 8 = 54` bytes.  
Payload bytes occupy offsets `[54, 54 + payload_length)`.

> **Implementation Requirement:** Do **not** cast a C/C++ struct directly onto socket buffers. Natural alignment would insert padding (e.g., between `dims` and `payload_length` or at struct tail). Always serialize and parse field-by-field with explicit little-endian encoding/decoding.

### 2.3 `MessageType` Enum

| Value | Name | Direction | `data_type` | `dims` | `payload_length` | Semantics |
|---:|---|---|---|---|---|---|
| `1` | `ACTIVATION_DATA` | `FIRST`→`MIDDLE`, `MIDDLE`→`MIDDLE`, `MIDDLE`→`LAST`, `FIRST`→`LAST` | `FP32`/`FP16`/`BF16` | Tensor shape (unused trailing dims = `1`) | `product(dims) * elem_size` | Intermediate hidden-state activation tensor at `sequence_pos`. |
| `2` | `TOKEN_ID` | `LAST`→`FIRST` (decode loop); optional Coordinator/entry→`FIRST` (initial prompt) | `INT32` (`4`) | `[1, 1, 1, 1]` (decode) or `[P, 1, 1, 1]` (prompt batch) | `4` (decode) or `4 * P` (prompt batch) | Signed 32-bit `int32_t` (`llama_token`) value(s) in little-endian order. |
| `3` | `PREFILL_COMPLETE` | Forward along pipeline (`FIRST`→…→`LAST`) or `LAST`→`FIRST` ack | `0` | `[0, 0, 0, 0]` | `0` | Marks completion of prompt prefill. `sequence_pos` equals final prompt token index (`P - 1`). |
| `4` | `DECODE_COMPLETE` | `LAST`→`FIRST` | `0` | `[0, 0, 0, 0]` | `0` | Sent when synchronous `StopConfig` triggers (`eos_token_ids` or `max_tokens`). `tensor_id` encodes stop reason (`0`=unspecified, `1`=EOS, `2`=max_tokens, `3`=cancelled). |
| `5` | `SESSION_ERROR` | Any peer → downstream / `FIRST` | `0` | `[payload_length, 1, 1, 1]` or `[0,0,0,0]` | `0..65536` | UTF-8 error detail (recommended JSON `{"code":"...","message":"..."}`). Triggers failure reporting to Coordinator. |
| `6` | `HEARTBEAT` | Any connected peer ↔ peer | `0` | `[0, 0, 0, 0]` | `0` | Link keepalive (`session_id = 0` for connection-level keepalive). |
| `7` | `CANCEL` | `FIRST`→…→`LAST` or `LAST`→`FIRST` | `0` | `[0, 0, 0, 0]` | `0` | Cancels session execution. Subject to 1-in-flight-token semantics (Section 3.3). |
| `8` | `TRANSFER_ACK` | Receiver → Sender | `0` | `[0, 0, 0, 0]` | `0` | Acknowledges receipt of frame matching `(session_id, sequence_id, sequence_pos, tensor_id)`. Used for credit-based backpressure. |

### 2.4 `DataType` Enum

| Value | Name | Element Size (bytes) | Wire Format |
|---:|---|---:|---|
| `1` | `FP32` | `4` | IEEE 754 binary32, little-endian |
| `2` | `FP16` | `2` | IEEE 754 binary16, little-endian |
| `3` | `BF16` | `2` | bfloat16 (upper 16 bits of IEEE 754 binary32), little-endian |
| `4` | `INT32` | `4` | Two's-complement signed 32-bit integer (`int32_t`, matches `llama_token`), little-endian |

---

## 3. Message Semantics & Pipeline Rules

### 3.1 Prefill & Decode `TOKEN_ID` / `DECODE_COMPLETE` Flow

1. **Prefill (`FIRST` → `MIDDLE`* → `LAST`):**
   - `FIRST` receives initial signed `INT32` prompt token IDs (`[t_0, ..., t_{P-1}]`) from Coordinator (via `AssignPipeline.initial_prompt_token_ids` or `TOKEN_ID` frame).
   - Each stage runs its assigned layers with causal attention (`llama_set_causal_attn(ctx, true)` on intermediate shards), writes local KV cache entries for positions `[0, P - 1]`, and streams `ACTIVATION_DATA` downstream.
   - `LAST` computes final norm (`output_norm.weight`), LM head (`output.weight` or `token_embd.weight` when `tied_embeddings=true`), and logits **only for the final prompt token (`P - 1`)** (`inp_out_ids` patch).
   - `LAST` emits `PREFILL_COMPLETE` with `sequence_pos = P - 1`, samples the first generated token, and synchronously evaluates `StopConfig` (`eos_token_ids`, `max_tokens`).
2. **Decode Step (`LAST` → `FIRST` → `MIDDLE`* → `LAST`):**
   - If **not** stopping: `LAST` sends `TOKEN_ID` (`data_type = INT32`, `dims = [1, 1, 1, 1]`, `payload_length = 4`, `sequence_pos = next_pos`) directly to `FIRST` over P2P TCP, **and** asynchronously emits `TokenEvent` to Coordinator via `ReportExecutionStatus`.
   - If **stopping** (`token_id ∈ eos_token_ids` or `decode_tokens_generated >= max_tokens`): `LAST` sends `DECODE_COMPLETE` to `FIRST` over P2P TCP (no further `TOKEN_ID` loop frame), and asynchronously emits the final `TokenEvent` (`is_final = true`, `finish_reason` set) to Coordinator.
   - **`SINGLE` Role:** Performs all layers locally with no P2P ring socket; emits async `TokenEvent` updates via `ReportExecutionStatus`.

### 3.2 Signed `INT32` Token IDs

Token IDs are strictly **signed 32-bit integers (`int32_t`)**, matching `llama_token` in `llama.cpp`. Valid non-negative vocab IDs are `0 <= token_id < vocab_size`. Negative values are invalid as generated tokens on `TOKEN_ID` frames and trigger `ERR_INVALID_TOKEN_ID`.

### 3.3 `CANCEL` & 1-In-Flight-Token Semantics (ADR-022)

When cancellation is triggered by the user OR by a Coordinator-side string stop sequence match:
1. Coordinator invokes `CancelSession` on participating workers (and may return `cancel_requested = true` on `ReportExecutionStatusResponse`).
2. The stage receiving cancellation marks the session cancelling and forwards a P2P `CANCEL` frame along the ring to halt peers promptly.
3. **1-In-Flight-Token Guarantee:** Because `LAST` may already have pushed a single `TOKEN_ID` or an intermediate activation may already be in flight on the TCP socket when `CANCEL` arrives, up to **1 in-flight token** may finish forward propagation. That in-flight token **must be discarded** (neither appended to committed client output nor fed into another decode iteration).
4. Stages drain/discard remaining frames for that `session_id`, transition to `CANCELLED`, and await `EvictSession` to free KV cache allocations.

---

## 4. Transport, Backpressure, Timeouts & Validation

### 4.1 Socket Options

- Persistent TCP connection per directed pipeline edge `(stage_i -> stage_{i+1})` and feedback edge `(LAST -> FIRST)`.
- Set `TCP_NODELAY = 1` (disable Nagle's algorithm) for low-latency `TOKEN_ID`, `DECODE_COMPLETE`, and `CANCEL` frames.
- Recommended socket buffer baseline: `SO_RCVBUF` / `SO_SNDBUF` >= `4 MiB` (tuned in Milestone 7).

### 4.2 Backpressure (`TRANSFER_ACK`)

- Default in-flight window per directed edge: **2 unacknowledged `ACTIVATION_DATA` frames** (configurable for Milestone 7).
- `TOKEN_ID`, `DECODE_COMPLETE`, `CANCEL`, `HEARTBEAT`, and `SESSION_ERROR` are **control-priority** on the link and must never block indefinitely behind full buffers.
- If a receiver's inbound queue reaches its high-water mark, it withholds `TRANSFER_ACK` until buffer space drops below the low-water mark.

### 4.3 Default Timeouts

| Timer | Default | Action on Expiry |
|---|---:|---|
| TCP Connect | `5 s` | Retry up to 3× with exponential backoff (`250 ms`, `500 ms`, `1000 ms`), then report failure |
| Frame Header Read (idle link) | `15 s` | Expect `HEARTBEAT` every `5 s`; close link and invoke `ReportWorkerFailure` after `3` missed intervals (`15 s`) |
| Frame Payload Read (mid-frame) | `10 s` | Abort connection (framed desync / stalled peer), report `ERR_TIMEOUT` |
| `TRANSFER_ACK` Wait | `30 s` | Abort session edge, send `SESSION_ERROR` if possible, report `ReportWorkerFailure` |
| Graceful `CANCEL` Drain | `2 s` | Force-close session queue and transition to `CANCELLED` |

### 4.4 Mandatory Validation Order

Before allocating payload memory or dispatching any frame:

1. Read exactly `54` bytes into header buffer.
2. Verify `magic == 0x47504D53` (little-endian). On mismatch → `ERR_BAD_MAGIC` (close socket immediately).
3. Verify `version == 1`. On mismatch → `ERR_UNSUPPORTED_VERSION` (close socket immediately).
4. Verify `message_type` is in `1..8`. On mismatch → `ERR_UNKNOWN_MESSAGE_TYPE`.
5. Verify `payload_length <= MAX_PAYLOAD_BYTES` (`268435456`). On violation → `ERR_PAYLOAD_TOO_LARGE` (close socket immediately without allocating).
6. Validate message-specific invariants:
   - `ACTIVATION_DATA`: `data_type` in `{1, 2, 3}`, no zero dim, overflow-checked `dims[0]*dims[1]*dims[2]*dims[3]*elem_size == payload_length`.
   - `TOKEN_ID`: `data_type == INT32 (4)`, `payload_length > 0`, `payload_length % 4 == 0`, `payload_length == dims[0]*dims[1]*dims[2]*dims[3]*4`.
   - `PREFILL_COMPLETE` / `DECODE_COMPLETE` / `HEARTBEAT` / `CANCEL` / `TRANSFER_ACK`: `payload_length == 0`.
   - `SESSION_ERROR`: `payload_length <= 65536`.
7. Verify `session_id` references an active session (except `HEARTBEAT` with `session_id == 0` or stale frames for recently cancelled/evicted sessions, which are silently drained and dropped).

### 4.5 Protocol Error Codes

| Code | Name | Fatal to Socket? | Action |
|---:|---|---|---|
| `1001` | `ERR_BAD_MAGIC` | Yes | Close connection immediately |
| `1002` | `ERR_UNSUPPORTED_VERSION` | Yes | Close connection immediately |
| `1003` | `ERR_UNKNOWN_MESSAGE_TYPE` | Yes | Send `SESSION_ERROR` if safe, close connection |
| `1004` | `ERR_PAYLOAD_TOO_LARGE` | Yes | Reject before allocation, close connection |
| `1005` | `ERR_INVALID_DATA_TYPE` | No (session) | Send `SESSION_ERROR`, fail session |
| `1006` | `ERR_DIM_LENGTH_MISMATCH` | No (session) | Send `SESSION_ERROR`, fail session |
| `1007` | `ERR_INVALID_TOKEN_ID` | No (session) | Send `SESSION_ERROR`, fail session |
| `1008` | `ERR_UNKNOWN_SESSION` | No (frame) | Log & drain frame if recently cancelled, else `SESSION_ERROR` |
| `1009` | `ERR_SEQ_OUT_OF_ORDER` | No (session) | Send `SESSION_ERROR`, trigger recovery |
| `1010` | `ERR_TIMEOUT` | Yes | Close connection, report `ReportWorkerFailure` |
| `1011` | `ERR_BACKPRESSURE_OVERFLOW` | Yes | Abort edge, report `ReportWorkerFailure` |
| `1012` | `ERR_PEER_DISCONNECTED` | Yes | Mark peer lost, trigger `RECOVERY_REQUIRED` |

---

## 5. Session Lifecycle State Machine

All 13 canonical v1.2-frozen `SessionState` values are represented below.

### 5.1 State Transition Diagram

```mermaid
stateDiagram-v2
    [*] --> CREATED: SubmitJob
    CREATED --> ALLOCATING: AllocateSession
    CREATED --> EXPIRED: QueueTTL exceeded
    CREATED --> CANCELLED: CancelSession

    ALLOCATING --> PREFILLING: All stages allocated & AssignPipeline accepted
    ALLOCATING --> ALLOCATION_FAILED: OOM / insufficient workers / shard load error
    ALLOCATING --> CANCELLED: CancelSession
    ALLOCATING --> EXPIRED: Allocation timeout

    PREFILLING --> READY: PREFILL_COMPLETE (final prompt token P-1 evaluated)
    PREFILLING --> PREFILL_FAILED: Compute / tensor validation error
    PREFILLING --> WORKER_LOST: Peer disconnect / heartbeat loss
    PREFILLING --> CANCELLED: CancelSession

    READY --> DECODING: First decode TOKEN_ID emitted
    READY --> COMPLETED: Immediate stop at first sampled token (EOS / max_tokens=1)
    READY --> WORKER_LOST: Peer disconnect
    READY --> CANCELLED: CancelSession

    DECODING --> DECODING: TOKEN_ID (LAST -> FIRST)
    DECODING --> COMPLETED: DECODE_COMPLETE (EOS / max_tokens)
    DECODING --> WORKER_LOST: Peer disconnect / heartbeat loss
    DECODING --> CANCELLED: CancelSession (<=1 in-flight token discarded)

    WORKER_LOST --> RECOVERY_REQUIRED: Coordinator marks pipeline unavailable
    PREFILL_FAILED --> RECOVERY_REQUIRED: Retryable & attempts remaining
    RECOVERY_REQUIRED --> ALLOCATING: Replacement pipeline selected (replay prompt + committed tokens)
    RECOVERY_REQUIRED --> EXPIRED: Recovery retries exhausted / TTL exceeded
    RECOVERY_REQUIRED --> CANCELLED: CancelSession

    COMPLETED --> EVICTED: EvictSession
    CANCELLED --> EVICTED: EvictSession
    ALLOCATION_FAILED --> EVICTED: EvictSession
    PREFILL_FAILED --> EVICTED: EvictSession (terminal)
    EXPIRED --> EVICTED: EvictSession
    EVICTED --> [*]
```

### 5.2 Transition Table

| From State | Trigger / Event | Guard | To State | Side Effects |
|---|---|---|---|---|
| *(none)* | `SubmitJob` | Valid model & prompt | `CREATED` | Coordinator tokenizes prompt, assigns UUID + `wire_session_id` |
| `CREATED` | Scheduler selects pipeline | Workers `AVAILABLE` | `ALLOCATING` | Issue `AllocateSession` to each stage |
| `CREATED` | Queue timeout | Age > TTL | `EXPIRED` | Notify client |
| `CREATED` | `CancelSession` | — | `CANCELLED` | Remove from queue |
| `ALLOCATING` | All `AllocateSession` + `AssignPipeline` succeed | All KV caches reserved | `PREFILLING` | Dispatch initial prompt token IDs to `FIRST`/`SINGLE` |
| `ALLOCATING` | Any worker rejects / OOM / shard error | — | `ALLOCATION_FAILED` | Release partial allocations |
| `ALLOCATING` | Allocation timeout | Age > deadline | `EXPIRED` | Release partial allocations |
| `ALLOCATING` | `CancelSession` | — | `CANCELLED` | Send cancel to allocated workers |
| `PREFILLING` | `PREFILL_COMPLETE` | `sequence_pos == P - 1` | `READY` | Final prompt logits evaluated on `LAST`/`SINGLE` |
| `PREFILLING` | Compute / protocol error | Non-recoverable | `PREFILL_FAILED` | Record error detail |
| `PREFILLING` | Compute error | Retryable & attempts left | `RECOVERY_REQUIRED` | Stop dependent stages |
| `PREFILLING` | `ReportWorkerFailure` / socket drop | — | `WORKER_LOST` | Stop dependent stages |
| `PREFILLING` | `CancelSession` | — | `CANCELLED` | Broadcast `CANCEL` frame |
| `READY` | First sampled token continues | Not in `StopConfig` | `DECODING` | Send `TOKEN_ID` (`LAST`→`FIRST`), emit async `TokenEvent` |
| `READY` | First sampled token stops | EOS or `max_tokens == 1` | `COMPLETED` | Send `DECODE_COMPLETE`, emit final `TokenEvent` |
| `READY` | `ReportWorkerFailure` | — | `WORKER_LOST` | Stop dependent stages |
| `READY` | `CancelSession` | — | `CANCELLED` | Broadcast `CANCEL` frame |
| `DECODING` | `TOKEN_ID` step | Not in `StopConfig` | `DECODING` | Emit async `TokenEvent`, increment `sequence_pos` |
| `DECODING` | `DECODE_COMPLETE` | EOS or `max_tokens` | `COMPLETED` | Emit final `TokenEvent` (`is_final=true`) |
| `DECODING` | `ReportWorkerFailure` / socket drop | — | `WORKER_LOST` | Stop dependent stages |
| `DECODING` | `CancelSession` | — | `CANCELLED` | Broadcast `CANCEL`; discard at most 1 in-flight token |
| `WORKER_LOST` | Coordinator recovery policy | Attempts remaining | `RECOVERY_REQUIRED` | Mark old pipeline unavailable; preserve prompt + committed tokens |
| `RECOVERY_REQUIRED` | Replacement pipeline selected | Healthy workers available | `ALLOCATING` | Re-fetch HTTP Range shards if needed, allocate KV caches, replay prefill (ADR-010) |
| `RECOVERY_REQUIRED` | Retries exhausted / TTL expired | — | `EXPIRED` | Fail job & notify client |
| `RECOVERY_REQUIRED` | `CancelSession` | — | `CANCELLED` | Abort recovery |
| `COMPLETED` / `CANCELLED` / `ALLOCATION_FAILED` / `PREFILL_FAILED` / `EXPIRED` | `EvictSession` | — | `EVICTED` | Free KV caches & session state on all stages |

### 5.3 Failure Recovery Summary (ADR-010)

On worker loss during `PREFILLING`, `READY`, or `DECODING`:
1. Mark the affected pipeline unavailable and stop dependent stages.
2. Transition the session `WORKER_LOST` → `RECOVERY_REQUIRED`.
3. Select a replacement pipeline (layer boundaries **may differ** from the failed pipeline).
4. Replacement workers fetch any missing layer byte ranges via HTTP Range (`206 Partial Content`) and verify SHA-256 checksums.
5. Allocate fresh KV caches (`is_recovery = true`), reconstruct input from **original prompt token IDs + committed generated token history**, re-run prefill, and resume decoding.

---

## 6. Reference: Worker & Artifact States

- **WorkerState:** `DISCONNECTED`, `AVAILABLE`, `INITIALIZING`, `STAGING_ARTIFACT`, `LOADING_MODEL`, `BUSY`, `SYNCHRONIZING`, `ERROR`, `MAINTENANCE`
- **ArtifactState:** `REGISTERED`, `INSPECTING`, `MANIFEST_GENERATED`, `AVAILABLE`, `DOWNLOADING`, `VERIFYING`, `CACHED`, `LOADING`, `READY`, `FAILED`
