# gpumesh-server — Control Plane

**Architecture Baseline:** `v1.2-frozen`  
**Stack:** Java 25 / Spring Boot / gRPC / PostgreSQL  
**Status:** Milestone 1 scaffold documentation (implementation begins in Milestone 2/3)

`gpumesh-server` is the GPUmesh Control Plane and Session Coordinator. It owns cluster state, worker lifecycle, scheduling, model metadata, canonical artifact coordination, session lifecycle, tokenization/detokenization, and client-facing REST/WebSocket endpoints.

> **Note:** `apps/web/gpumesh-web` is **deferred** per ADR-009 and is not maintained in this phase.

---

## Modules

| Module | Responsibility |
|---|---|
| **Authentication** | User identity, API/session authentication, and authorization for client and worker control endpoints. |
| **Worker Manager** | Worker registration, heartbeats, capability tracking, health/timeout detection, and `WorkerState` transitions. |
| **Cluster Manager** | Logical cluster membership, topology awareness, and worker pool grouping. |
| **Model Manager** | Model catalog, versions, GGUF metadata registration, `tied_embeddings` tracking, and tensor registries. |
| **Tokenizer/Detokenizer Service** | **Single owner** of tokenization, detokenization, chat-template rendering, and string stop-sequence detection (ADR-013). Implemented as a thin C++/JNI or sidecar wrapper around `llama.cpp`; token IDs are 32-bit signed integers (`int32` / `INT32`, matching `llama_token`). |
| **Job Manager** | Job intake, lifecycle tracking, assignment history, and execution summaries/logs. |
| **Scheduler** | Layer-range pipeline planning (`FIRST`, `MIDDLE`, `LAST`, `SINGLE`), worker selection, and failure-recovery replacement pipeline planning (ADR-010). |
| **Session Coordinator** | End-to-end inference session lifecycle (`CREATED` → `ALLOCATING` → `PREFILLING` → `READY` → `DECODING` → `COMPLETED` / `EVICTED` / failure states), async token event handling, and `CancelSession` issuance. |
| **Artifact Manager** | Canonical GGUF + `manifest.json` lifecycle (`ArtifactState`), HTTP Range byte-range serving coordination, and worker artifact availability tracking. |
| **Telemetry Manager** | In-memory aggregation of high-frequency GPU/CPU/RAM/network metrics and fan-out over WebSocket / SSE. |

---

## Protocol Boundaries

### gRPC Control-Only Boundary (`shared/protobuf/gpumesh_control.proto`)

All worker ↔ control-plane coordination uses gRPC strictly for **control messages**. The 12 control RPCs are:

1. `RegisterWorker`
2. `WorkerHeartbeat`
3. `ReportCapabilities`
4. `RegisterModel`
5. `ReportArtifactAvailability`
6. `SubmitJob`
7. `AllocateSession` (carries `SamplingConfig` and `StopConfig`)
8. `AssignPipeline`
9. `CancelSession`
10. `ReportWorkerFailure`
11. `ReportExecutionStatus` (carries async generated token events)
12. `EvictSession`

**Hard boundary:** Intermediate activation tensors, KV-cache payloads, and `LAST`→`FIRST` decode token-ID return traffic **never** traverse gRPC or the Control Plane. Those flow directly between workers over persistent raw P2P TCP (`docs/api/PROTOCOLS.md`, `compute-engine/core/include/gpumesh/wire_protocol.hpp`).

### Single Coordinator-Side Tokenization Ownership (ADR-013)

- Clients (`apps/desktop`) submit **raw prompts** over REST and receive **UTF-8 text chunks** over WebSocket.
- Neither desktop clients nor workers own chat-template parsing or detokenization.
- The Coordinator converts raw prompts to `INT32` token IDs, feeds initial prompt token IDs to `FIRST` (or `SINGLE`), detokenizes async `INT32` token events from `LAST`/`SINGLE`, and enforces string stop sequences / user cancellation by issuing `CancelSession` (up to **1 in-flight token** may be discarded).
- Numeric stop checks (`eos_token_ids` as `int32`, `max_tokens`) run **synchronously** on `LAST`/`SINGLE`.

### Artifact Transfer

- One canonical GGUF + `manifest.json` per model version; no static pre-sliced stage GGUFs.
- Workers retrieve assigned global and layer byte ranges over **HTTP Range requests** and verify per-tensor and per-layer SHA-256 digests.

---

## PostgreSQL Persistence

Persistent metadata and job/session summaries are stored in PostgreSQL (`infrastructure/database/`). High-frequency live telemetry remains **in-memory** and is streamed over WebSocket / SSE.

| Entity / Table | Purpose |
|---|---|
| `User` | Accounts, roles, and authentication metadata. |
| `Cluster` | Logical compute clusters and configuration. |
| `Worker` | Registered worker nodes, capabilities, endpoint info, and state. |
| `Model` | Logical model definitions (name, architecture, family). |
| `ModelVersion` | Specific versioned builds, `tied_embeddings`, parameter/layer metadata. |
| `ModelTensor` | Individual tensor names, types, shapes, GGUF-relative & absolute offsets, SHA-256 digests. |
| `ModelArtifact` | Canonical GGUF artifact locations, manifest digest, and worker availability/state. |
| `ComputeJob` | User-submitted inference or execution jobs and status. |
| `JobAssignment` | Pipeline stage assignments mapping job/session layers to workers. |
| `InferenceSession` | Session configuration (`SamplingConfig`, `StopConfig`), lifecycle state, and timestamps. |
| `SessionEvent` | Discrete session lifecycle and control transition audit events. |
| `ExecutionSummary` | Post-run metrics and token/latency summaries persisted for reporting. |
| `ExecutionLog` | Structured execution, error, and recovery log entries. |

---

## Build & Local Environment Notes

- **Verified available** (per `PROGRESS.md`): JDK `25.0.5.1`, Maven `3.10.3`, Python `3.12`.
- **Not currently in `PATH` on this machine:**
  - `protoc` (Protocol Buffers compiler) — required once gRPC code generation is enabled in Milestone 2/3.
  - `psql` (PostgreSQL CLI / server) — required once live database migrations and persistence are activated in Milestone 3/5.
- **`pom.xml` status:** Contains the valid Maven skeleton targeting Java 25 with commented placeholder dependency and plugin entries (Spring Boot, gRPC, `protobuf-maven-plugin`, PostgreSQL) so Milestone 2/3 can pin verified patch versions without introducing unverified coordinates now.
