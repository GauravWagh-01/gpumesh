# GPUmesh — Software Architecture Design v2.1

**Version:** 2.1
**Date:** 23 December 2026
**Status:** Proposed for freeze (see §22 for the items to close first)
**Baseline:** `v1.2-frozen`
**Execution model:** Distributed layer-wise pipeline parallelism; continuous batching from v2-M4

Numeric defaults in this document (timeouts, window sizes, margins) are configurable starting values, not measured results.

---

## Contents

1. Vision and principles
2. Frozen v1.2 invariants
3. Logical architecture
4. Components
5. Worker Daemon and local IPC
6. Control protocol (mTLS gRPC)
7. Distributed pipeline execution
8. Continuous batching
9. KV-cache, admission control and preemption
10. Placement and scheduling
11. GPU execution
12. Data Plane: GPMS v2 wire protocol
13. Model and artifact architecture
14. Security, enrollment and migration
15. Token commit, streaming and failure recovery
16. API architecture
17. Database architecture
18. Observability
19. Deployment and cross-platform operations
20. Architecture Decision Records
21. Implementation roadmap
22. Freeze checklist, non-goals and final rules

---

## 1. Vision and principles

GPUmesh v2 is a distributed LLM inference platform that combines Windows and Linux computers on a LAN or Wi-Fi into one logical compute cluster. Users register machines, discover their resources, split model layers across them, run concurrent sessions, recover from node failures and monitor the cluster from a desktop application.

**The Coordinator manages the cluster. Worker Daemons supervise nodes. Compute Workers execute the model. The Data Plane moves inference data directly between workers.**

The Coordinator never carries activation tensors or the ring's token-return traffic. It receives a copy of each sampled token, after the fact, for commit and streaming.

Layer-wise pipeline parallelism mainly lets a cluster run models that do not fit on one machine, and raises throughput when several sessions keep the stages busy. It does not reduce single-session latency; every network hop adds to it.

## 2. Frozen v1.2 invariants

These MUST hold in every v2 release. A change to any of them requires an ADR.

| ID | Invariant |
| --- | --- |
| INV-1 | `LAST` (or `SINGLE`) evaluates `StopConfig` (`eos_token_ids`, `max_tokens`) **synchronously**, before any ring return |
| INV-2 | On a stop, `LAST` sends `DECODE_COMPLETE` to `FIRST` **instead of** `TOKEN_ID` |
| INV-3 | During prefill, `LAST` computes the LM head for the final prompt token (`P - 1`) only. With chunked prefill, only the final chunk requests output |
| INV-4 | Token IDs are signed `INT32` (`llama_token`) in every language, wire format and table |
| INV-5 | `sequence_pos` is explicit on the wire; no stage infers it from arrival order |
| INV-6 | Tokenization and chat templating happen only in the Coordinator's native sidecar |
| INV-7 | Artifacts are canonical GGUF + `manifest.json` (`global_tensors`, `tied_embeddings`), SHA-256 verified, fetched by HTTP Range |
| INV-8 | Wire integers are little-endian |
| INV-9 | Recovery is session-level replay; individual layers are never retried |

**Preserved subsystems:** Java 25 Coordinator with HTTP/SSE and job orchestration; C++20 persistent TCP `GPMS` Data Plane; `llama.cpp` integration with real Llama 3.2 1B inference; `SINGLE` and `FIRST → MIDDLE → MIDDLE → LAST` pipelines; native tokenizer sidecar; WinUI 3 / .NET 10 desktop; persistent settings and live Coordinator configuration.

**Migration rule:** wrap, extend and replace individual components behind stable interfaces. Do not rewrite working subsystems just to introduce v2.

## 3. Logical architecture

```text
+----------------------------------------------------------------------+
|  CLIENTS:  GPUmesh Desktop (WinUI 3 / .NET 10)   Optional Web Client |
+----------------------------------+-----------------------------------+
                                   |  HTTPS REST + SSE  (:8443)
                                   |  TLS 1.3 + bearer token / RBAC
                                   v
+----------------------------------------------------------------------+
|  UNIFIED CONTROL PLANE (Java 25 / Spring Boot)                       |
|  API Gateway | Authentication | Cluster CA | Model Registry          |
|  Node Manager | Resource Manager | Job Scheduler                     |
|  Session Coordinator | Recovery Manager | Telemetry Hub (in memory)  |
|  Artifact Manager + Artifact Server (:8444)                          |
|  Tokenizer / Chat Template Sidecar (C++ / llama.cpp)                 |
|  PostgreSQL + Flyway (durable state only)                            |
+----------------------------------+-----------------------------------+
                                   ^
          mTLS gRPC (:9443), always dialled BY the daemon
   register, heartbeat, pipeline + session commands, prompt submit,
                     token events and acks
                                   |
             +---------------------+---------------------+
             |                                           |
+------------+-------------+                +------------+-------------+
| NODE A                   |                | NODE B                   |
| gpumesh-worker-daemon    |                | gpumesh-worker-daemon    |
|   control, resources,    |                |   control, resources,    |
|   artifact cache,        |                |   artifact cache,        |
|   process supervisor     |                |   process supervisor     |
|        | local IPC       |                |        | local IPC       |
|        | (gRPC over UDS) |                |        | (gRPC over UDS) |
| compute-engine           |                | compute-engine           |
|   FIRST + BatchScheduler |                |   LAST + Sampler/Stop    |
+------------+-------------+                +------------+-------------+
             |                                           ^
             |  ACTIVATIONS (mTLS TCP, GPMS v2)          |
             +------------------------------------------>+
             |<------------------------------------------+
                TOKEN_ID / DECODE_COMPLETE / CREDIT
```

| Plane | Transport | Carries |
| --- | --- | --- |
| Client | HTTPS REST + SSE | User and admin requests, streamed text |
| Control | mTLS gRPC | Node lifecycle, commands, prompt token IDs to `FIRST`, token events from `LAST`/`SINGLE` |
| Data | Persistent mTLS TCP (`GPMS` v2) | Activations, `INT32` token IDs, `DECODE_COMPLETE`, flow control |
| Artifact | HTTPS Range over mTLS | Manifests and tensor byte ranges |

The planes are logically independent. No ordering is assumed between them; §6.3 defines the barriers that make this safe.

## 4. Components

### 4.1 Desktop Client (C# / .NET 10 / WinUI 3)

- Connects to the Coordinator over HTTPS REST + SSE and authenticates the user. It pins the Cluster CA fingerprint.
- Sends raw prompt text and renders streamed UTF-8. It never tokenizes.
- Keeps conversation history and preferences in local SQLite.
- Shows nodes, worker health, pipeline topology, CPU/GPU/VRAM/RAM and inference statistics.
- Never talks to daemons or compute workers.

```text
GPUmesh.App.WinUI/
├── Core/{Configuration, Networking, DependencyInjection}
├── Features/{Chat, Models, Cluster, Nodes, Sessions, Monitoring, Settings}
├── Services/{CoordinatorClient, Authentication, ChatHistory, Telemetry}
├── Data/{SQLite, Repositories}
└── Presentation/{Views, ViewModels, Controls}
```

### 4.2 Unified Control Plane (Java 25 / Spring Boot / PostgreSQL)

One production runtime.

| Module | Responsibility |
| --- | --- |
| API Gateway | `/api/v1` REST and SSE |
| Authentication | Users, tokens, RBAC, node certificate identity |
| Cluster CA | Enrollment, issuance, rotation, revocation |
| Node Manager | **Only** writer of node state; in-memory heartbeats |
| Resource Manager | Hardware inventory and reservation ledger |
| Model Registry | Catalog and architecture metadata |
| Job Scheduler | Pipeline placement and admission |
| Session Coordinator | Session lifecycle and token commit |
| Recovery Manager | Failure handling, generation increments, replay |
| Artifact Manager | Manifests and Range serving |
| Telemetry Hub | In-memory metrics and SSE fan-out |
| Tokenizer Service | Sidecar lifecycle |

### 4.3 C++ Compute Engine (C++20, `llama.cpp` / GGML)

Executes one stage (`FIRST`, `MIDDLE`, `LAST`, `SINGLE`), loads global tensors plus assigned layers, keeps explicit causal attention (`llama_set_causal_attn(ctx, true)`) and shard-final `inp_out_ids` handling, owns the worker-local KV-cache, and speaks `GPMS` v2 to its peers. v2.1 assigns one compute-worker process per GPU (or one per CPU-only node) and one stage per process.

```text
compute-engine/
├── core/        PipelineWorker, WorkerRuntime, ExecutionContext
├── backends/    IComputeBackend, CpuBackend, CudaBackend, VulkanBackend
├── model/       ModelLoader, GgufManifest, ShardLoader, ArchitectureRegistry
├── pipeline/    StageExecutor, StageRole, PipelineTransport
├── execution/   ExecutionRequest, ExecutionResult, BatchScheduler, SequenceManager
├── cache/       KvCacheManager, TensorBufferPool
├── networking/  TcpTransport, FrameCodec, PeerSecurity
└── telemetry/
```

## 5. Worker Daemon and local IPC

**Executable:** `gpumesh-worker-daemon`
**Language:** C++20 on Windows and Linux. It shares `.proto` contracts, `artifact_cache` and TLS primitives with `compute-engine` through a common static library, so v2 adds no new language runtime.

The daemon manages processes and node resources. It never runs inference and never holds activations.

### 5.1 Responsibilities and structure

Enroll and register; heartbeat; report capabilities; fetch and verify artifacts; execute pipeline and session commands; supervise compute workers; relay token events; measure peer links.

```text
gpumesh-worker-daemon/src/
├── control/     ControlClient, CommandDispatcher, HeartbeatClient, TokenRelay
├── ipc/         LocalWorkerIpc
├── resources/   CpuMonitor, GpuMonitor, MemoryMonitor, NetworkMonitor
├── runtime/     ProcessSupervisor, WorkerLauncher
├── artifacts/   ArtifactCache (shared library)
└── security/    NodeIdentity, CertificateManager
```

### 5.2 Local IPC contract

**Transport:** gRPC over Unix domain sockets on both operating systems (Windows needs AF_UNIX support, Windows 10 1803 or later, and a gRPC release that supports it). Named pipes are not used because gRPC C++ cannot be assumed to support them. If the Windows UDS path fails qualification in v2-M1, the fallback is gRPC on `127.0.0.1` with per-launch mutual TLS. Unauthenticated loopback TCP is not allowed.

**Direction:** the daemon listens; each worker it launches connects back.

**Authentication:** the socket lives in a directory readable only by the service account (POSIX mode `0700`; Windows ACL). The daemon also passes a random 256-bit launch token to the child through an inherited pipe (not argv or environment). The first IPC message must present it.

```protobuf
service LocalWorker {
  // One long-lived stream per compute worker.
  rpc Attach(stream WorkerMessage) returns (stream DaemonMessage);
}
// WorkerMessage: Hello{launch_token, pid, ipc_version}, LoadResult, SessionResult,
//                TokenEvent, StageFailure, Health{seq, queue_depth, kv_used}
// DaemonMessage: LoadShard, ReserveSession, SubmitTurn, CancelSession,
//                EvictSession, TokenAck, Shutdown{deadline_ms}
```

### 5.3 Crash supervision

| Concern | Rule |
| --- | --- |
| Orphan prevention | Windows: Job Object with `KILL_ON_JOB_CLOSE`. Linux: `PR_SET_PDEATHSIG` plus systemd `KillMode=control-group` |
| Hang detection | Worker health every 1 s; 5 s of silence kills the process. Health is sent from a separate thread with an inference progress counter; no progress on queued work for 60 s (GPU default) also kills it. The counter advances after each layer, including inside large prefill chunks; CPU-only and mixed-offload workers use a higher threshold (default 300 s) |
| On exit | Daemon sends `StageFailure{pipeline_id, generation, reason, exit_code}` at once; Coordinator starts recovery without waiting for heartbeat timeout |
| Restart | Backoff 1, 2, 4, 8, 16, 30 s. A restarted worker is empty and waits for a new assignment |
| Crash loop | 5 crashes in 5 minutes: worker quarantined, node `UNHEALTHY` until an admin resumes it |
| Coordinator lease | If the daemon has no Coordinator contact for 15 s it self-fences: stops its workers and keeps the artifact cache |

## 6. Control protocol (mTLS gRPC)

Node registration, heartbeats and lifecycle commands exist **only** here. There is no REST equivalent. Daemons open outbound connections; nodes expose no inbound control port.

### 6.1 Services

```protobuf
service NodeEnrollment {           // :9444, server-auth TLS only
  rpc Enroll(EnrollRequest) returns (EnrollResponse);
}

service NodeControl {              // :9443, mTLS required
  rpc Control(stream NodeMessage) returns (stream CoordinatorMessage);
  rpc Tokens(stream TokenEvent)   returns (stream TokenAck);
  rpc RenewCertificate(RenewRequest) returns (RenewResponse);
}
```

`Tokens` is a separate stream so that large commands and heartbeats cannot delay token commit.

| Node → Coordinator | Coordinator → Node |
| --- | --- |
| `Register{capabilities, protocol_versions, cached_artifacts}` | `Registered{heartbeat_ms, lease_ms}` |
| `Heartbeat{seq, resources, worker_status}` | `AssignPipeline`, `ActivatePipeline`, `ReleasePipeline` |
| `CommandResult{command_id, status, progress}` | `AllocateSession{PREPARE \| COMMIT \| ABORT}` |
| `StageFailure`, `ProbeResult`, `Leaving` | `SubmitTurn` (to `FIRST`; sampling state also to `LAST`) |
| `TokenEvent` (on `Tokens`) | `CancelSession`, `EvictSession` |
| | `Drain`, `ProbePeer`, `RevocationList`, `TokenAck` (on `Tokens`) |

Every command carries `command_id`, `pipeline_id` and `pipeline_generation_id` where applicable. Commands are idempotent on `command_id`.

### 6.2 Session messages

```text
AllocateSession   session_id, sequence_id, pipeline_id, generation, n_ctx, phase
CancelSession     session_id, turn_id, generation
CommandResult     (for CancelSession) n_past of this stage for the session
EvictSession      session_id, generation
SubmitTurn        session_id, turn_id, input_token_ids[], start_sequence_pos,
                  first_token_index, sampling_config, stop_config,
                  generated_so_far, prior_token_ids (for penalties)
TokenEvent        session_id, turn_id, generation, token_index, token_id (sint32),
                  finish_reason (NONE | STOP_EOS | STOP_MAX_TOKENS)
TokenAck          session_id, generation, committed_through_index
```

`SubmitTurn` for `LAST` and `FIRST` must both be acknowledged before `FIRST` schedules the turn (`LAST` first).

### 6.3 Ordering barriers

1. Data connections are established and `ActivatePipeline` acknowledged by all stages before any session is allocated.
2. A session is usable only after every stage acknowledged `PREPARE` and then `COMMIT`.
3. `CancelSession` tombstones `(session_id, turn_id, generation)`, so later turns of the session are unaffected. Only `EvictSession` tombstones `(session_id, generation)`; a later `AllocateSession` `COMMIT` for that session clears it after rule 4 is satisfied. A later Data Plane entry matching a tombstone is marked `SKIPPED` and forwarded; it never fails the batch.
4. A `sequence_id` is not reused until all batches issued before its release have retired on every stage.

## 7. Distributed pipeline execution

### 7.1 Stage roles

All stage roles (`FIRST`, `MIDDLE`, `LAST`, `SINGLE`) fetch and load `rope_freqs.weight` when `manifest.json` lists it.

| Role | Responsibilities |
| --- | --- |
| `FIRST` | `token_embd.weight`, layers `0..k`, `BatchScheduler` |
| `MIDDLE` | Layers `k+1..m` |
| `LAST` | Layers `m+1..L-1`, `output_norm.weight`, LM head (`output.weight`, or `token_embd.weight` when tied), sampler, synchronous `StopConfig` |
| `SINGLE` | Layers `0..L-1` and all of the above |

### 7.2 Decode loop

1. The Coordinator tokenizes with the sidecar and sends `SubmitTurn`.
2. `FIRST` queues the input IDs in its `BatchScheduler`.
3. `FIRST` computes embeddings and its layers and sends activations downstream.
4. Each `MIDDLE` computes its layers and forwards.
5. `LAST` computes its layers and norm. On the final prefill chunk (position `P - 1` only) or a decode step, it applies the LM head and samples.
6. `LAST` assigns `token_index` and evaluates `StopConfig` **before returning anything**:
   - continuing: send `TOKEN_ID` to `FIRST`;
   - `eos_token_ids` or `max_tokens` hit: send `DECODE_COMPLETE` **instead**.
7. In the same step, `LAST` emits `TokenEvent` through IPC and its daemon to the Coordinator. It does not wait for the ack (within the window in §15.1).
8. `FIRST` feeds the returned ID at `sequence_pos + 1`.

`max_tokens` counts per turn: the limit is checked as `generated_so_far + produced >= max_tokens`, so recovery cannot extend it.

The stopping token is reported to the Coordinator but never fed back. So after a turn, the KV-cache holds every context token **except the last sampled one**; the next turn prefills it.

**Multi-turn context:** the sidecar renders the full conversation for each turn. The Coordinator compares it with the tokens held in KV and sends only the suffix after their longest common prefix, setting `start_sequence_pos` and, if cached tokens must be discarded, `TRUNCATE`. If a backend cannot truncate (possible with windowed attention), it re-prefills from zero.

For Coordinator-initiated `CANCEL` or string stop sequences, at most **one** token per session may already be in the ring. It is discarded.

**Cancellation and KV alignment:** stages may stop at different positions (for example, `FIRST` at `n_past = N + 1` and `LAST` at `N`).

1. The Coordinator stops publishing the turn and sends `CancelSession` to every stage.
2. Each stage applies it between batches, tombstones the turn and replies with its `n_past`. `FIRST` replies only after every batch containing the turn has retired (`CREDIT` received), and discards any returned token for it. `LAST` drops the turn's held returns and unacked `TokenEvent`s.
3. The cancel completes when all stages have replied. No new turn on the session is admitted before then. A stuck batch is handled by hang detection and recovery (§5.3).
4. The next `SubmitTurn` sets `start_sequence_pos` to the smallest of the longest common prefix with the released context and every stage's reported `n_past`, with `TRUNCATE`. Each stage removes its tail beyond that position, so none hits `POSITION_MISMATCH`.

The same path serves string stop sequences.

`SINGLE` runs steps 5 to 8 in-process with identical semantics.

**Sampling determinism:** the random draw for a token is derived from `PRF(session_seed, token_index)`, not from mutable RNG state. Replay therefore needs no RNG snapshot. Outputs are not guaranteed bit-identical across different backends, which is safe because uncommitted tokens are never shown to the user.

### 7.3 Pipeline lifecycle and assignment

A pipeline is shared by many sessions and outlives them. `pipeline_generation_id` belongs to the **pipeline**, so a rebuild affects every session on it.

```text
PLANNING -> LOADING -> ACTIVE -> DRAINING -> RELEASED
                  \________\-> FAILED -> (generation + 1) -> LOADING

PipelineAssignment
├── pipeline_id
├── pipeline_generation_id     (uint64, monotonic per pipeline_id)
├── model_id, model_version, architecture
├── execution_mode
├── stage_assignments[]
│   ├── node_id, worker_id, stage_role, stage_index
│   ├── layer_start, layer_end, backend, gpu_layers
│   ├── artifact_manifest_hash
│   └── upstream_peer, downstream_peer   (node_id + address)
├── transport_configuration    (ports, frame limit, max in-flight batches)
└── resource_limits            (n_seq_max, kv_cells, n_batch)
```

The new generation is committed to PostgreSQL **before** any `AssignPipeline` is sent, so it stays monotonic across Coordinator restarts. This write happens only on pipeline changes.

**Fencing rule:** every stage, the Session Coordinator and `BatchScheduler` accept only messages whose generation **equals** their current one. Others are dropped and counted (`STALE_GENERATION`).

## 8. Continuous batching

### 8.1 Single ownership

`FIRST`'s local `BatchScheduler` (or `SINGLE`'s) is the **only** component that assembles batches, admits sessions into execution and chunks prefill. The Coordinator decides whether a session may hold resources; it never decides batch composition.

```text
 SubmitTurn (via daemon IPC)          TOKEN_ID / DECODE_COMPLETE (from LAST)
          |                                          |
          v                                          v
     prefill queue                              decode-ready set
          +--------------------+---------------------+
                               v
                    FIRST: BatchScheduler  ->  batch_id  ->  MIDDLE -> LAST
```

Both inputs feed one scheduler thread through non-blocking queues. Network receive threads never run model work.

### 8.2 Assembly algorithm

For each new batch, with `token_budget = n_batch` (default 512):

1. Add every decode-ready session (one token each), up to `max_batch_sequences`.
2. Fill the remaining budget with prefill chunks, oldest turn first, at most `prefill_chunk` (default 256) tokens per session.
3. Cap prefill tokens in a mixed batch at `max_prefill_per_decode_batch` (default 256) to bound decode latency. If there is no decode work, prefill may use the full budget.
4. Always give a waiting prefill at least 32 tokens per batch, so decode load cannot starve it.

Only the final chunk of a prompt sets `OUTPUT_REQUESTED` (INV-3).

### 8.3 Ordering and flow control

- `batch_id` starts at 1 per generation. All stages execute in strict FIFO `batch_id` order and never reorder or re-batch.
- At most `max_inflight_batches` (default: number of stages) are outstanding. `LAST` sends `CREDIT{batch_id}` when it finishes computing a batch, separately from token returns.
- A session has at most one decode token in flight. Consecutive prefill chunks of one session may be in flight together.
- Return-path queues are sized for `n_seq_max` entries, so `LAST → FIRST` never blocks and the ring cannot deadlock.
- A per-session error sets that entry's status; other entries proceed. A backend error that corrupts the batch fails the stage and triggers recovery.

### 8.4 ExecutionRequest

```text
ExecutionRequest
├── pipeline_id
├── pipeline_generation_id
├── batch_id
├── session_entries[]
│   ├── session_id, turn_id, sequence_id
│   ├── sequence_pos          (position of the first token in this entry)
│   ├── token_count           (1 for decode; chunk size for prefill)
│   ├── input_token_ids | activations
│   ├── execution_phase       (PREFILL | DECODE)
│   └── flags                 (OUTPUT_REQUESTED, TRUNCATE, SKIPPED)
└── execution_options
```

Each session keeps independent KV state, `sequence_pos`, token history, `SamplingConfig`, `StopConfig` and cancellation state.

**Position check:** if `sequence_pos` equals the stage's `n_past`, execute. If it is lower and `TRUNCATE` is set, remove the tail and execute. Otherwise fail that entry with `POSITION_MISMATCH` and replay the session.

### 8.5 Rollout

Single session → multiple sessions sharing weights → batched and chunked prefill → batched decode → dynamic admission and eviction → paged KV-cache. Begins after v2-M3 is stable.

## 9. KV-cache, admission control and preemption

### 9.1 Accounting

Each stage preallocates its `llama.cpp` context. A "reservation" is a sequence slot plus KV cells inside it.

```text
kv_bytes_per_token(stage) = Σ over stage layers (K + V bytes per token)
session_reservation       = n_ctx_session × kv_bytes_per_token
kv_capacity               = device_memory_free − weights − activation_buffers
                            − compute_scratch − safety_margin
safety_margin             = max(512 MiB, 10% of device memory)
```

Example: Llama 3.2 1B (16 layers, 8 KV heads × 64) with F16 KV uses 2 KiB per token per layer, 32 KiB per token for all layers, and 128 MiB for a 4096-token session.

The budget applies to VRAM for GPU layers and to RAM for CPU layers, separately.

### 9.2 Admission

- v2.1 reserves the **full** `n_ctx_session` (default 4096) at admission, so a running generation cannot run out of cells.
- Reservation is atomic across stages: `PREPARE` on all, then `COMMIT`; any failure sends `ABORT`. An uncommitted `PREPARE` expires after 30 s.
- A turn whose context plus `max_tokens` exceeds `n_ctx_session` is rejected with `422 context_length_exceeded`.
- If no capacity is free, evict idle sessions (§9.3). If still none, queue (FIFO, bounded at 64, 30 s wait). A full queue returns `429`; a wait timeout returns `503`. Both carry `Retry-After`.

### 9.3 Eviction and preemption order

1. **Idle sessions**, least recently used first. Their KV is freed on every stage; the session stays usable and is re-prefilled on its next turn. This is the normal mechanism.
2. **Queued turns** are never given capacity by preempting running ones.
3. **Emergency only** (allocation failure, or another application taking VRAM): preempt the most recently admitted generating session on the affected pipeline. It becomes `PREEMPTED`, is released on all stages, re-queued at the head, and resumed by replay.
4. A session preempted 2 times fails with `KV_EXHAUSTED`, preventing thrash.

### 9.4 Backpressure

A stage that cannot accept more data stops returning credit. `FIRST` then stops issuing batches, its bounded queues fill, and the Coordinator stops admitting. No stage buffers without bound.

Paged KV (v2-M4, late) may replace full up-front reservation with block reservation, only if preemption under rule 3 has been tested.

## 10. Placement and scheduling

### 10.1 Inputs

Measured at registration and refreshed periodically:

- free VRAM and RAM, backends, driver versions;
- **compute score:** a benchmark of milliseconds per layer for decode and for a 256-token prefill chunk, per backend and architecture;
- **link measurements:** `ProbePeer` reports p50/p95 RTT and throughput for each ordered node pair, on the data network.

### 10.2 Feasibility

A candidate (ordered nodes, contiguous layer ranges) is feasible only if every stage fits global tensors + layers + KV for `n_seq_max` + buffers + margin, supports the architecture, and runs a compatible protocol version. Draining and unhealthy nodes are excluded.

### 10.3 Cost

```text
T_step = Σ stages ( layers_i × ms_per_layer_i + stage_overhead_i )
       + Σ forward hops ( p95_rtt/2 + activation_bytes / bandwidth )
       + return hop     ( p95_rtt/2 )

activation_bytes = tokens × n_embd × 4        (F32 on the wire)
```

For Llama 3.2 1B (`n_embd` = 2048) this is 8 KiB per token per hop: trivial for decode, but 4 MiB for a 512-token chunk, about 34 ms at 1 Gbit/s and 168 ms at 200 Mbit/s.

### 10.4 Heuristic

1. If one node can run the model, prefer `SINGLE`.
2. Otherwise enumerate ordered subsets (clusters of up to 8 nodes) and balance layer splits by compute score.
3. Choose the lowest `T_step`. For batched workloads, break near-ties (within 10%) by the smallest slowest-stage time, then by fewer stages.
4. Exclude links with p95 RTT above 20 ms or bandwidth below 100 Mbit/s unless an admin overrides.
5. Do not rebalance a running pipeline for gains under 20%.

### 10.5 Partial GPU offload

- `gpu_layers = g` places the **first `g` layers of the stage's range** on the GPU and the rest on CPU. A layer's KV lives with the layer.
- Global tensors and the LM head go on the GPU when they fit, after layer budgeting; the scheduler accounts for either choice.
- Mixed offload is scored using the separate CPU and GPU compute scores and includes host/device transfer cost.
- Mixed pipelines (Windows CUDA, Linux Vulkan, CPU) are allowed. The wire carries `F32` little-endian activations, so stages share no device-specific layout.

## 11. GPU execution

### 11.1 Backend interface

`IComputeBackend` keeps the v1.2 session-aware, structured-result contract. One batched entry point handles mixed prefill and decode entries; the v1.2 methods remain as single-phase wrappers.

```cpp
enum class StageRole { FIRST, MIDDLE, LAST, SINGLE };

enum class ExecutionStatus {
    OK, STOP_EOS, STOP_MAX_TOKENS, SKIPPED, CANCELLED,
    OUT_OF_MEMORY, KV_EXHAUSTED, POSITION_MISMATCH,
    INVALID_SESSION, STALE_GENERATION, ERROR
};

struct EntryResult {
    SessionId session_id;
    ExecutionStatus status;
    std::optional<int32_t> sampled_token;   // LAST / SINGLE only
};

struct ExecutionResult {
    uint64_t batch_id;
    Status batch_status;                    // failure of the whole batch
    std::vector<EntryResult> entries;
    TensorHandle activations;               // FIRST / MIDDLE only
};

class IComputeBackend {
public:
    virtual ~IComputeBackend() = default;
    virtual Status initialize(StageRole, const BackendConfig&) = 0;
    virtual Status load_model_shard(const ShardAssignment&) = 0;
    virtual Status allocate_kv_cache(const SessionId&, const SessionConfig&) = 0;
    virtual ExecutionResult execute(const ExecutionRequest&) = 0;
    virtual ExecutionResult run_prefill(const ExecutionRequest& r)     { return execute(r); }
    virtual ExecutionResult run_decode_step(const ExecutionRequest& r) { return execute(r); }
    virtual Status truncate_session(const SessionId&, uint32_t n_past) = 0;
    virtual Status evict_session(const SessionId&) = 0;
};
```

### 11.2 Backend roadmap

| Backend | Target |
| --- | --- |
| CPU | Maintain |
| CUDA | First GPU backend (v2-M3) |
| Vulkan | Cross-vendor (v2-M3, after CUDA) |
| Metal | Deferred |

### 11.3 Memory management

Budget weights, KV, activation buffers, scratch, pinned host memory and transfer overhead. The scheduler rejects placements that exceed any device budget. `TensorBufferPool` has a fixed maximum.

## 12. Data Plane: GPMS v2 wire protocol

One persistent mTLS connection per adjacent ring edge, opened by the sender of activations (and by `LAST` for the return edge to `FIRST`). All integers are little-endian and serialized field by field, never by copying native structs.

### 12.1 Frame layout

```text
[ header: 64 bytes ][ entry table: entry_count × 64 bytes ][ payload ]
```

**Header**

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | `magic` = bytes `G P M S` |
| 4 | 2 | `version` = 2 |
| 6 | 2 | `header_len` = 64 |
| 8 | 2 | `frame_type` |
| 10 | 2 | `flags` |
| 12 | 4 | `body_len` (entry table + payload) |
| 16 | 16 | `pipeline_id` (UUID) |
| 32 | 8 | `pipeline_generation_id` |
| 40 | 8 | `batch_id` |
| 48 | 4 | `entry_count` |
| 52 | 2 | `entry_len` = 64 |
| 54 | 1 | `stage_index` (`uint8_t`, 0-based index of the sending stage) |
| 55 | 1 | `dtype` (`uint8_t`: 1 = `F32`, default; 2 = `F16` and 3 = `BF16` reserved) |
| 56 | 8 | `link_seq` (per connection, starts at 1) |

**Entry**

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 16 | `session_id` (UUID) |
| 16 | 16 | `turn_id` (UUID) |
| 32 | 4 | `sequence_id` |
| 36 | 4 | `sequence_pos` |
| 40 | 4 | `token_count` |
| 44 | 4 | `token_index` (token frames; else 0) |
| 48 | 1 | `phase` (1 PREFILL, 2 DECODE) |
| 49 | 1 | `entry_flags` (`OUTPUT_REQUESTED`, `TRUNCATE`, `SKIPPED`) |
| 50 | 2 | `status` |
| 52 | 4 | `payload_offset` (from payload start) |
| 56 | 4 | `payload_len` (excluding padding) |
| 60 | 4 | reserved, zero |

### 12.2 Frame types

| Type | Name | Payload per entry |
| --- | --- | --- |
| 1 | `HELLO` | none; the header identifies pipeline, generation and `stage_index` |
| 2 | `ACTIVATIONS` | `token_count × n_embd` elements of `dtype` |
| 3 | `TOKEN_ID` | one `INT32` |
| 4 | `DECODE_COMPLETE` | none; reason in `status` |
| 5 | `CREDIT` | none (`entry_count` = 0; `batch_id` in header) |
| 6 / 7 | `PING` / `PONG` | none |
| 8 | `ERROR` | none; code in `status` |

**Mixed batches:** when one batch has both continuing and stopping sessions, `LAST` sends a `TOKEN_ID` frame with only the continuing entries and a separate `DECODE_COMPLETE` frame with only the stopping entries (INV-2). Both carry the same `batch_id`.

`dtype` is 1 in every frame today. `F16` and `BF16` use these reserved values without a new wire version, but only after every stage in the pipeline reports support.

Token positions within an entry are `sequence_pos + i` (INV-5). Each entry's payload starts on a 64-byte boundary.

### 12.3 Validation and zero-copy

- Before allocating: check magic, version, `header_len`, `entry_len`, `body_len ≤ 64 MiB`, bounds and non-overlap of every payload, `stage_index` against the expected neighbour, a supported `dtype`, and `payload_len` against shape and element size. Any violation closes the connection.
- Check the generation before touching tensor memory.
- Receivers read payloads directly into pooled, aligned buffers. Senders build header and entry table separately and write them with the tensor buffers as a gather list.
- TLS encryption means this is **not** kernel zero-copy, and `SSL_write` has no gather form. The transport writes each segment in turn, coalescing small ones. Measure the TLS cost in v2-M2 before optimizing.
- `link_seq` must increase by one; a gap is a protocol error.
- `PING` every 2 s when idle; 6 s of silence reports a link failure.

## 13. Model and artifact architecture

### 13.1 Canonical storage

```text
models/llama-3.2-1b-instruct/{model.gguf, manifest.json}
```

`manifest.json` keeps the v1.2 schema: identity and version, GGUF architecture, `tied_embeddings`, `global_tensors` (`token_embd.weight`, `output_norm.weight`, `output.weight`, optional `rope_freqs.weight`), per-layer tensor names, shapes, types, `offset` and `absolute_offset`, per-tensor SHA-256 and per-layer sorted SHA-256 digests.

### 13.2 Fetching

Daemons fetch only the tensors for their role and layer range with HTTP Range (`206`, `Content-Range`, `ETag`, `If-Range`, `416`), verify SHA-256, then atomically rename into `global/` or `layers/`. The expected manifest hash arrives in `PipelineAssignment` over mTLS; a mismatch aborts loading. The cache is size-bounded, LRU, and never evicts tensors in use.

### 13.3 Multi-architecture support

`ArchitectureRegistry` replaces hardcoded `llama` assumptions. Each adapter defines tensor mapping, layer structure, global tensors, tied embeddings, KV behaviour and graph construction.

| Order | Target | What it adds |
| --- | --- | --- |
| 1 | `llama` | v1.2 baseline |
| 2 | `mistral` | Lowest risk. Mistral 7B GGUFs report `general.architecture = llama`, so this is a **model-family qualification** (tokenizer, chat template, size, any sliding-window metadata), not necessarily a new adapter |
| 3 | `qwen2` | Attention QKV biases |
| 4 | `gemma2` (**stretch**) | Alternating sliding-window/global attention, logit soft-capping, extra post-attention and post-FFN norms, GeGLU. Windowed KV also complicates truncation and replay |

MoE is deferred. An architecture is advertised only after loading, prefill, decode, KV handling and distributed execution pass the test suite, including output parity with single-node `llama.cpp` within a stated tolerance.

## 14. Security, enrollment and migration

LANs are not trusted.

### 14.1 Identities

- **Cluster CA** held by the Coordinator. The private key is encrypted at rest and backed up offline.
- **Node certificates:** 7-day lifetime, renewed at 50% with `NodeControl.RenewCertificate` (§14.3). SAN URI `spiffe://gpumesh/<cluster_id>/node/<node_id>`. Keys are generated on the node and never leave it (Windows: DPAPI-protected; Linux: mode `0600`).
- **Server certificates** for API, control and artifact listeners, issued by the same CA.
- **Users:** bearer tokens with `ADMIN` or `USER` roles. Users see only their own sessions.

### 14.2 Bootstrap enrollment

```text
Admin -> POST /api/v1/nodes/enrollment-tokens
      <- join code: coordinator address + one-time secret + CA fingerprint (TTL 15 min)
Admin -> on the new machine: gpumesh-worker-daemon enroll --join-file <path>   (or prompt)
Daemon: connects :9444, verifies the server chain against the CA fingerprint
Daemon -> Enroll{secret, CSR, node_name, platform}
       <- node certificate + CA chain
Daemon: connects :9443 with mTLS and sends Register
```

The fingerprint prevents a first-contact man-in-the-middle. Tokens are single use, stored hashed, rate-limited and audited. No certificate files are copied by hand. A node whose certificate expired while offline enrolls again.

### 14.3 Authorization and revocation

- The Coordinator takes `node_id` from the certificate, never from the message body.
- `RenewCertificate` is authenticated by the node's current, unexpired mTLS certificate. A revoked certificate or node gets `PERMISSION_DENIED`, and the CSR identity must match the caller. The daemon uses the new certificate for new connections and re-establishes its control streams. An expired certificate requires enrollment again.
- A Data Plane peer is accepted only if the chain validates **and** its `node_id` equals the neighbour named in the current `PipelineAssignment`. The `HELLO` generation must match.
- Revocation closes the node's control streams, pushes `RevocationList` to all daemons, rebuilds affected pipelines and rejects renewal.
- Artifact downloads require a node certificate. There is no shared artifact secret.

### 14.4 Migration from GPMA HMAC-SHA256

| Stage | Data Plane | Notes |
| --- | --- | --- |
| v1.2 | `GPMS` v1 + GPMA | Baseline |
| v2-M1 | `GPMS` v1 + GPMA | Control Plane is already mTLS; CA and enrollment exist |
| v2-M2 transition | `security.mode = gpma \| mtls`, chosen per pipeline by the Coordinator | No in-band negotiation or fallback, so no downgrade path. `GPMS` v2 runs only with `mtls` |
| v2-M2 exit | mTLS only | GPMA code and shared secrets removed; old secrets destroyed |

During transition, `gpma` requires an explicit admin setting and shows a warning. A mixed pipeline is never built. Rollback means redeploying the previous release, not enabling a fallback.

## 15. Token commit, streaming and failure recovery

### 15.1 Three-stage token lifecycle

| Stage | Where | Meaning |
| --- | --- | --- |
| `SAMPLED` | `LAST` | Token chosen and indexed; sent at once to `FIRST` (or `DECODE_COMPLETE`), and to the Coordinator asynchronously |
| `COMMITTED` | Coordinator memory | Accepted into session history on gRPC arrival; may be published |
| `PERSISTED` | PostgreSQL | Released (published) tokens only, written by an asynchronous batch |

No database call occurs on the decode path.

`token_index` is monotonic per **session**, across turns, starting at 1. The Coordinator gives each turn its `first_token_index`.

**Commit rules** for each `TokenEvent`:

| Condition | Action |
| --- | --- |
| Generation or `turn_id` not current | Drop and count |
| `token_index ≤ last_committed` | Duplicate: drop, re-ack; log an error if the ID differs |
| `token_index = expected` | Commit, ack |
| `token_index > expected` | Do not commit; reset the stream so `LAST` resends from the last ack |

`LAST` keeps unacknowledged events and resends them after a stream reconnect. If a session has 32 unacked tokens, `LAST` holds that session's ring return until an ack arrives. Other sessions continue.

**Release:** a committed token is *released* when it is published (§15.2). Tokens in the string-stop lookahead buffer are committed but unreleased: they stay in memory and are never written to `session_token_batches`. A stop match or cancellation discards them, and `last_committed` rolls back to `last_released`. Their indexes, never published, are reused: the next turn starts at `last_released + 1`.

**Flush:** every 32 released tokens or 500 ms, and on turn end, cancellation or `RECOVERY_REQUIRED`. Each session has one serialized flusher. A batch is a contiguous range from `persisted_through_index + 1` within a single turn. The insert and the watermark update share one transaction. A failed or uncertain write is retried with the identical range (`ON CONFLICT DO NOTHING`) before any later range is built, so rows never overlap. If PostgreSQL is unavailable, buffering is bounded and new turns are refused with `503`.

**Coordinator crash safety:** memory-only commits can be lost. To avoid reusing an SSE ID, the session row holds `token_index_reserved`; the Coordinator keeps it at least 256 indexes ahead, raising it in blocks of 1024 at turn start and asynchronously thereafter. It never publishes an index above the durable reservation. After a restart, numbering resumes above the reservation, and `persisted_through_index` is first advanced to `token_index_reserved`; this is the only permitted gap.

### 15.2 Publication and SSE

```text
id: 7f3c...-uuid:41
event: token
data: {"sessionId":"7f3c...","turnId":"...","tokenIndex":41,"text":"Hello"}

event: metrics      data: {"tokensPerSecond":12.4}
event: recovery     data: {"state":"RECOVERING","generation":2}
event: complete     data: {"turnId":"...","finishReason":"STOP_EOS","lastTokenIndex":57}
event: reset        data: {"turnId":"...","reason":"RESUME_GAP"}
```

- Only `token` events carry `id`, so `Last-Event-ID` always names a token.
- Every released token gets exactly one `token` event, in order. `text` may be empty (partial UTF-8 character, or EOS).
- For string stop sequences, events are held until their text can no longer be part of a match. Published text is never retracted. On a match, the token where it begins is released with only the text before it (possibly empty), and later tokens are discarded. A turn that ends without a match releases its buffer before `complete`.
- The stored event text is what gets replayed; it is not re-detokenized.

**Reconnect with `Last-Event-ID: <session_id>:N`:**

1. A different session ID or malformed value returns `400`.
2. Replay published events with index `> N` from memory, or PostgreSQL for older ones, then continue live without a gap (subscribe, snapshot, then drain).
3. If the turn has finished, send `complete` after the replay.
4. If `N` exceeds what the Coordinator holds (lost in a Coordinator crash), send `reset`; the client discards that turn's text.

Clients also ignore any token index they have already rendered. Browser clients authenticate the stream with a secure cookie or a fetch-based SSE reader, since `EventSource` cannot set an authorization header.

### 15.3 Node and session states

**Node states** (only `NodeManager` mutates them):

```text
(enrolled) -> REGISTERING -> READY <-> UNHEALTHY -> OFFLINE -> REGISTERING
                               READY / UNHEALTHY -> DRAINING -> OFFLINE
```

Persisted transitions: `READY`, `UNHEALTHY`, `OFFLINE`, `DRAINING`. `REGISTERING` is transient. "Allocated" and "busy" are in-memory **activity flags**, not states, and are never written.

- Heartbeat every 2 s. `UNHEALTHY` after 6 s of silence; `OFFLINE` after 30 s.
- Return to `READY` needs 3 consecutive good heartbeats, to stop flapping.
- A drained node stays `DRAINING` until it leaves or an admin resumes it.

**Session states:** `CREATED → QUEUED → ACTIVE (idle) ⇄ GENERATING`, with `RECOVERY_REQUIRED → REPLAYING`, `PREEMPTED`, `FAILED` and `CLOSED`.

### 15.4 Recovery

Triggers: heartbeat loss, `StageFailure`, peer link failure, position mismatch or backend fault. A link failure alone does not condemn either node.

1. Freeze commits for the old generation and flush released tokens. Held tokens stay in Coordinator memory and are replayed with the other committed tokens.
2. Mark **all** sessions on the pipeline `RECOVERY_REQUIRED`; emit `recovery` events.
3. Increment and persist `pipeline_generation_id`.
4. Plan and load the replacement. Surviving nodes may reuse loaded weights but clear all KV.
5. Re-reserve sessions. For each generating turn, send `SubmitTurn` with the turn's full context (`session_turns.prompt_token_ids` followed by its committed tokens), `start_sequence_pos = 0`, `generated_so_far` and `first_token_index = last_committed + 1`. Replay is chunked and batched like any prefill.
6. `LAST` produces output only at the final replayed position, sampling the next index.
7. Turns whose last committed token already stopped them are completed, not replayed. Idle and evicted sessions are re-prefilled lazily on their next turn.

Limits: 3 recovery attempts per turn; 120 s waiting for capacity, then `FAILED` (`NO_CAPACITY`).

**Coordinator restart:** pipelines are rebuilt with a new generation after daemons reconnect. Turns that were in flight are marked `FAILED` (`COORDINATOR_RESTART`); persisted history remains and the client may resubmit. Coordinator high availability is out of scope.

## 16. API architecture

All client APIs are under `/api/v1` over HTTPS. **Node registration, heartbeats and lifecycle commands are mTLS gRPC only (§6).**

### 16.1 Node admin APIs

| Method | Endpoint | Role | Purpose |
| --- | --- | --- | --- |
| GET | `/nodes` | USER | List nodes and live status |
| GET | `/nodes/{id}` | USER | Details and capabilities |
| POST | `/nodes/{id}/drain` | ADMIN | `{deadlineSeconds, force}`; returns `202` |
| POST | `/nodes/{id}/resume` | ADMIN | End drain or quarantine |
| POST | `/nodes/{id}/revoke` | ADMIN | Revoke node certificate |
| POST | `/nodes/enrollment-tokens` | ADMIN | Create a one-time join code |

No `/nodes/*` endpoint is called by a daemon.

### 16.2 Model, session and cluster APIs

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/models`, `/models/{id}` | Catalog and metadata |
| POST | `/models` | Register model (ADMIN) |
| GET | `/models/{id}/manifest` | Manifest |
| POST | `/sessions` | Create session (`modelId`, `nCtx`, sampling defaults) |
| GET | `/sessions`, `/sessions/{id}` | List and details |
| POST | `/sessions/{id}/messages` | Submit prompt text; requires `Idempotency-Key`; returns `202 {turnId}` |
| GET | `/sessions/{id}/stream` | SSE |
| POST | `/sessions/{id}/cancel` | Cancel the active turn (idempotent); returns `202` |
| DELETE | `/sessions/{id}` | Close, release and delete |
| GET | `/cluster/status`, `/topology`, `/metrics`, `/capabilities` | Cluster views (under `/api/v1/cluster/`) |

One active turn per session; a second returns `409`. A turn being cancelled no longer counts as active: a new message is accepted with `202` and held in `QUEUED` until the cancel completes (§7.2). Errors use `application/problem+json` with a stable `code`.

## 17. Database architecture

PostgreSQL holds durable Coordinator state only. **There is no `node_heartbeats` table**; if a deployment still has one, a Flyway migration drops it. Heartbeats, resource samples and polling metrics live only in `NodeManager` and `TelemetryHub`.

```text
users ── user_roles
nodes ── node_capabilities, node_certificates, node_state_transitions
enrollment_tokens
models ── model_versions ── model_manifests
artifacts ── artifact_versions
pipelines ── pipeline_stages
sessions ── session_turns, session_token_batches, session_events, session_recovery_events
jobs ── job_events            (job and session summaries)
```

New and changed tables (preserved v1.2 tables are migrated additively):

```sql
CREATE TABLE nodes (
  id uuid PRIMARY KEY,
  name text NOT NULL,
  platform text NOT NULL,
  state text NOT NULL CHECK (state IN ('READY','UNHEALTHY','OFFLINE','DRAINING')),
  state_changed_at timestamptz NOT NULL,
  enrolled_at timestamptz NOT NULL
);

CREATE TABLE node_state_transitions (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  node_id uuid NOT NULL REFERENCES nodes(id),
  from_state text,
  to_state text NOT NULL,
  reason text,
  at timestamptz NOT NULL
);

CREATE TABLE node_certificates (
  serial text PRIMARY KEY,
  node_id uuid NOT NULL REFERENCES nodes(id),
  not_after timestamptz NOT NULL,
  revoked_at timestamptz
);

CREATE TABLE enrollment_tokens (
  token_hash bytea PRIMARY KEY,
  created_by uuid NOT NULL REFERENCES users(id),
  expires_at timestamptz NOT NULL,
  used_at timestamptz,
  used_by_node uuid REFERENCES nodes(id)
);

CREATE TABLE pipelines (
  id uuid PRIMARY KEY,
  model_version_id uuid NOT NULL REFERENCES model_versions(id),
  generation bigint NOT NULL,
  state text NOT NULL,
  updated_at timestamptz NOT NULL
);

CREATE TABLE pipeline_stages (
  pipeline_id uuid NOT NULL REFERENCES pipelines(id),
  generation bigint NOT NULL,
  stage_index int NOT NULL,
  node_id uuid NOT NULL REFERENCES nodes(id),
  role text NOT NULL,
  layer_start int NOT NULL,
  layer_end int NOT NULL,
  backend text NOT NULL,
  gpu_layers int NOT NULL,
  PRIMARY KEY (pipeline_id, generation, stage_index)
);

CREATE TABLE sessions (
  id uuid PRIMARY KEY,
  user_id uuid NOT NULL REFERENCES users(id),
  model_version_id uuid NOT NULL REFERENCES model_versions(id),
  pipeline_id uuid REFERENCES pipelines(id),
  state text NOT NULL,
  n_ctx int NOT NULL,
  seed bigint NOT NULL,
  token_index_reserved int NOT NULL DEFAULT 0,
  persisted_through_index int NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL,
  updated_at timestamptz NOT NULL
);

CREATE TABLE session_turns (
  id uuid PRIMARY KEY,
  session_id uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  idempotency_key text NOT NULL,
  prompt_text text NOT NULL,
  prompt_token_ids integer[] NOT NULL,   -- full templated context for this turn
  sampling_config jsonb NOT NULL,
  stop_config jsonb NOT NULL,
  first_token_index int NOT NULL,
  finish_reason text,
  UNIQUE (session_id, idempotency_key)
);

CREATE TABLE session_token_batches (
  session_id uuid NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
  first_token_index int NOT NULL,
  turn_id uuid NOT NULL REFERENCES session_turns(id) ON DELETE CASCADE,
  token_ids integer[] NOT NULL,
  text_chunks text[] NOT NULL,
  PRIMARY KEY (session_id, first_token_index)
);
```

Enrollment creates the `nodes` row as `OFFLINE`; it becomes `READY` after `Register`.

`session_turns` is inserted synchronously when a prompt is accepted, before generation starts, so it is not on the decode path. Chunks containing no publishable text store an empty string. Prompts and outputs are sensitive: apply owner-only access and a configurable retention period.

The desktop's SQLite database stores conversation history and preferences; it is not authoritative for recovery.

## 18. Observability

| Level | Metrics (in memory) |
| --- | --- |
| Node | CPU, RAM, GPU, VRAM, temperature, network, worker restarts |
| Pipeline | Stage compute and transfer time, queue depth, batch size, credit stalls, imbalance, stale-frame drops |
| Session | Prompt and generated tokens, TTFT, tokens/s, recovery and preemption counts |
| Commit | Sample-to-commit lag, unacked tokens, persistence backlog |

Persist only job and session summaries. Logs carry `session_id`, `pipeline_id`, `generation` and `batch_id`; they never carry prompt text, tokens or secrets.

## 19. Deployment and cross-platform operations

### 19.1 Modes

- **Single machine:** Coordinator, PostgreSQL, daemon, compute worker and desktop on one PC.
- **Multi-PC:** one Coordinator (dedicated or co-located) plus nodes running daemon and compute engine.

The daemon runs as a Windows Service or a systemd unit under a dedicated, non-administrator account.

### 19.2 Ports and firewall

| Listener | Host | Default | Allow from |
| --- | --- | --- | --- |
| REST + SSE | Coordinator | TCP 8443 | Client subnet |
| Artifact Server | Coordinator | TCP 8444 | Node subnet |
| Control gRPC (mTLS) | Coordinator | TCP 9443 | Node subnet |
| Enrollment | Coordinator | TCP 9444 | Node subnet; always bound |
| Data Plane | Nodes | TCP 50100–50199 | Peer nodes only |
| PostgreSQL | Coordinator | TCP 5432 | Localhost only |
| Local IPC | Nodes | none (UDS) | Local service account |

```powershell
# Windows node
New-NetFirewallRule -DisplayName "GPUmesh Data" -Direction Inbound -Action Allow `
  -Protocol TCP -LocalPort 50100-50199 -RemoteAddress LocalSubnet -Profile Private,Domain
```

```bash
# Linux node (ufw)
sudo ufw allow from 192.168.1.0/24 to any port 50100:50199 proto tcp
```

The enrollment listener is bound statically. Whenever no unexpired, unused enrollment token exists, `Enroll` immediately returns `PERMISSION_DENIED`.

Installers never open ports on the Public profile. Daemons advertise the address on the chosen data interface; the Coordinator verifies reachability with `ProbePeer` before placement. NAT traversal is out of scope. Keep nodes awake while they host an active pipeline.

### 19.3 Graceful drain

`POST /api/v1/nodes/{id}/drain` (default deadline 120 s):

1. Persist `DRAINING`; exclude the node from placement. Its pipelines admit no new turns.
2. Let in-flight turns finish.
3. If a replacement is feasible, build it, move idle sessions, then switch new turns to it.
4. At the deadline, unfinished turns are recovered on the replacement under a new generation. With no replacement, they end as `FAILED` (`NODE_DRAINED`) with committed text preserved.
5. Release pipelines, stop workers, report drained.

`force: true` skips step 2.

### 19.4 Clean shutdown

On service stop or `SIGTERM`, the daemon sends `Leaving{deadline}` (default 30 s), follows the drain path, asks workers to `Shutdown`, then kills the process tree at the deadline. A Coordinator shutdown stops admission, lets turns finish up to a deadline, flushes token batches and sends `ReleasePipeline`.

### 19.5 Version compatibility

`Register` reports daemon, engine, IPC, control and `GPMS` protocol versions. A pipeline is built only from nodes with the same `GPMS` version and `llama.cpp` commit. Upgrade by draining one node at a time where versions remain compatible.

## 20. Architecture Decision Records

| ADR | Decision |
| --- | --- |
| 023 | C++20 `gpumesh-worker-daemon` on every node |
| 024 | TLS 1.3 everywhere; mTLS on node planes |
| 025 | One unified Java 25 / Spring Boot Control Plane |
| 026 | Model Catalog API and runtime mode discovery |
| 027 | Multi-session execution with `FIRST`-owned `BatchScheduler` |
| 028 | Architecture-aware loading: `llama` → `mistral` → `qwen2`; `gemma2` stretch |
| 029 | SQLite desktop history and live topology |
| 030 | Resource- and network-aware placement |
| 031 | Versioned protocols; per-pipeline `pipeline_generation_id` with exact-match fencing |
| 032 | `SAMPLED → COMMITTED → PERSISTED`, cumulative acks, SSE replay |
| 033 | Architecture adapter interface |
| 034 | Registration, heartbeats and lifecycle only over mTLS gRPC; heartbeats in memory |
| 035 | gRPC over Unix domain sockets for daemon–worker IPC on both platforms |
| 036 | Enrollment by one-time token with pinned CA fingerprint; no in-band downgrade from mTLS |
| 037 | `GPMS` v2 batched framing with fixed header and entry table |
| 038 | Full-context KV reservation at admission; idle-first eviction |
| 039 | Daemons dial out; no inbound control port on nodes |

## 21. Implementation roadmap

### v2-M1 — Control Plane, daemon and identity
- Unified Spring Boot runtime with mTLS gRPC.
- Minimal Cluster CA and token enrollment (required for M1's mTLS).
- C++20 daemon, local IPC, supervision.
- Registration, in-memory heartbeats, hardware reporting, `AssignPipeline`, `AllocateSession`, `CancelSession`, `EvictSession`, `SubmitTurn`, token stream.
- Token lifecycle and schema changes; Model Catalog API.
- Data Plane stays `GPMS` v1 + GPMA.
- **Exit:** single-machine parity with v1.2; all INV tests pass; worker-kill test recovers; Windows UDS qualified.

### v2-M2 — Secure multi-PC
- mTLS Data and Artifact Planes; rotation and revocation; remove GPMA.
- `GPMS` v2 with `entry_count = 1`, so batching later needs no wire change.
- Generation fencing, recovery, drain, firewall tooling, link probing.
- **Exit:** recovery across 2+ physical PCs with mixed Windows/Linux; stale, duplicate, malformed-frame and revoked-peer tests pass; no GPMA code remains.

### v2-M3 — GPU and architectures
- CUDA, then Vulkan; partial offload; benchmarks and placement heuristic; KV admission control.
- Qualify `mistral`, then `qwen2`; `gemma2` only as stretch, never gating the milestone.
- **Exit:** parity tests per architecture and backend; memory-pressure tests with no out-of-memory crash.

### v2-M4 — Continuous batching and Desktop v2
- `FIRST`-owned `BatchScheduler`, chunked prefill, batched decode, preemption; paged KV last.
- Desktop history, model selector, topology and GPU monitoring.
- **Exit:** batched output matches single-session output for fixed seeds on the same backend; decode latency stays within target during long prefills; soak test with node loss.

## 22. Freeze checklist, non-goals and final rules

### 22.1 Close before freezing

1. **Reconcile with the real v1.2 `GPMS` header.** The v2.0 draft did not specify its byte layout, so §12 is a new design and needs a v1-to-v2 codec review.
2. **Pin a `llama.cpp` commit** and prove that split-layer execution, per-sequence truncation and multi-sequence batches work through it, including any local patches.
3. **Pin a gRPC release** and test Unix domain sockets on the target Windows versions.
4. **Benchmark** activation transfer with TLS over the target LAN and Wi-Fi, then revisit the §8 and §10 defaults.
5. **Set numeric targets** for TTFT, inter-token latency and recovery time.

### 22.2 Non-goals

MoE expert parallelism, multi-Coordinator HA, cross-region or NAT-traversing clusters, automatic quantization or conversion, speculative decoding, training, Kubernetes, multiple GPUs per compute process, and cross-vendor kernel auto-tuning.

### 22.3 Final architectural rules

1. The Coordinator orchestrates; it does not transport inference tensors.
2. Daemons own process lifecycle, local IPC and hardware reporting; they dial the Coordinator over mTLS gRPC.
3. Compute Workers own model execution.
4. Activations, ring `INT32` token IDs and `DECODE_COMPLETE` travel directly between workers.
5. Tokenization and chat templating stay in the Coordinator sidecar.
6. Artifacts are canonical and immutable per version.
7. Every pipeline message is fenced by an exact `pipeline_generation_id`.
8. Every session has isolated KV and sequence state.
9. Recovery replays committed tokens; it never retries individual layers.
10. GPU backends stay behind `IComputeBackend`.
11. `FIRST` alone assembles batches.
12. No database write sits on the decode hot path, and no heartbeat is ever written.
13. `StopConfig` is evaluated on `LAST` before any ring return.
