# GPUmesh — v2 Architecture Design Reference (Draft)

**Document Version:** 2.0-draft  
**Baseline Reference:** `v1.2-frozen` ([`ARCHITECTURE_v1.2-frozen.md`](ARCHITECTURE_v1.2-frozen.md))  
**Date:** 23 December 2026  
**Status:** Design Reference (Grounded in v1.2-frozen Implementation Progress)  
**Primary Execution Model:** Distributed Layer-wise Pipeline Parallelism (evolving toward Hybrid Pipeline + Multi-Session Batching)

---

## 1. Purpose of This Document

This document captures the **v1.2-frozen implementation baseline**, the **concrete architectural gaps and operational lessons** uncovered while building and running GPUmesh end-to-end, and the **design blueprint for GPUmesh v2**.

It is intended to serve as the direct reference when freezing `v2.0` contracts, protocols, and milestones.

---

## 2. Proven v1.2-frozen Baseline (What Works Today)

Through Milestones 1–7 (core), the following v1.2-frozen principles have been **implemented and verified**:

1. **Strict Control / Data Plane Separation:**
   - **Control Plane (`backend/gpumesh-server/`):** Pure Java 25 HTTP/SSE Coordinator (`CoordinatorMain`, `CoordinatorHttpServer`, `JobOrchestrator`, `PipelineScheduler`, `TelemetryHub`, `ControlPlaneAuth`) with zero external JARs for offline/deterministic operation, plus an opt-in `-Pspring-boot` / gRPC / Flyway profile.
   - **Data Plane (`compute-engine/`):** C++20 persistent raw TCP binary framing (`0x47504D53` `"GPMS"`, 54-byte little-endian header, `WSASend`/`sendmsg` scatter-gather, `TensorBufferPool` RAII buffer reuse, and `0x47504D41` `"GPMA"` mutual HMAC-SHA256 peer auth).
   - **No intermediate activations or token-ID return traffic** ever pass through the Coordinator.
2. **Closed-Loop Real-Model Pipeline (`llama.cpp` + `SyntheticGgufShardLoader`):**
   - Verified on `Llama-3.2-1B-Instruct-Q4_K_M.gguf` (16 layers, tied embeddings) in both `SINGLE` and 4-stage `FIRST -> MIDDLE -> MIDDLE -> LAST` configurations (`gpumesh_llama_worker.exe`), including `llama_set_causal_attn(ctx, true)`, `inp_out_ids` shard-final patching, and `rope_freqs.weight` global propagation.
3. **Single Coordinator-Owned Tokenization & Chat Templates (ADR-013):**
   - Native C++20 `gpumesh_tokenizer_sidecar.exe` (`vocab_only = true`) handles `tokenize`, `detokenize`, and `chat` (`llama_model_chat_template` + `llama_chat_apply_template`) over stdin/stdout JSON, ensuring identical prompt formatting across desktop and future web clients.
4. **ADR-010 Session-Level Failure Recovery:**
   - Verified at both C++ worker level (`test_llama_cpp_recovery.cpp` with shifted layer boundaries on `Llama-3.2-1B`) and Java control-plane level (`SessionRecoveryControlPlaneTest`: `WORKER_LOST -> RECOVERY_REQUIRED -> ALLOCATING -> PREFILLING`, replaying `promptTokens + committedTokenIds` while keeping client SSE streams open).
5. **Selective Canonical Artifact Plane:**
   - Two-pass GGUF `manifest.json` (`global_tensors`, `tied_embeddings`, per-tensor/layer SHA-256), `artifact_server.py` (`206 Partial Content`, `ETag`/`If-Range`, bearer auth, manifest HMAC), and `global/` + `layers/` worker caches.
6. **Responsive WinUI 3 Desktop Client (`GPUmesh.App.WinUI`):**
   - Unpackaged `.NET 10` WinUI 3 app with 3-tier responsive layout (`Wide >= 980px`, `Medium 660–979px`, `Compact < 660px`), viewport-constrained `ScrollViewer`s (`Padding="0,0,16,12"`), live Coordinator URL & bearer token reconfiguration, and persistent `settings.json` (`DesktopSettings` with `Normalize()`).

---

## 3. Gaps & Lessons Learned from v1.2-frozen

Building and running v1.2-frozen exposed five structural areas that **v2 must solve cleanly**:

### 3.1 Local Process Dispatch vs. True Multi-PC Remote Workers
- **v1.2-frozen Reality:** `CoordinatorMain` uses `LocalWorkerPipeline`, which spawns child worker processes on `127.0.0.1` via `ProcessBuilder`. Remote `GPUmesh.Agent` registration/heartbeats work over HTTP, but the Coordinator cannot yet push `ALLOCATE_SESSION` / `ASSIGN_PIPELINE` / `CANCEL_SESSION` to remote worker machines over LAN or Wi-Fi.
- **v2 Requirement:** Replace local-only `ProcessBuilder` assumptions with a first-class **Remote Worker Daemon** (`gpumesh-worker-agent` / `WorkerControlService`) running on every compute node, accepting control-plane commands over mTLS/gRPC (or authenticated HTTP/2) and spawning/managing local GPU worker runtimes.

### 3.2 Native TLS / Wire Encryption for LAN & Wi-Fi
- **v1.2-frozen Reality:** `CoordinatorHttpServer`, `artifact_server.py`, and P2P TCP sockets do not terminate TLS natively (`GPMA` provides mutual HMAC authentication, not encryption). Untrusted Wi-Fi requires external Caddy/WireGuard/stunnel wrappers.
- **v2 Requirement:** Built-in **TLS 1.3 / mTLS** across all three planes (Control, Artifact, and P2P Data Plane) with automated cluster CA / short-lived node certificates or pre-shared TLS-PSK so multi-PC Wi-Fi and LAN clusters are encrypted out of the box.

### 3.3 Control Plane Stack Consolidation & Client Streaming Alignment
- **v1.2-frozen Reality:** Maintaining a zero-dependency Java 25 `com.sun.net.httpserver` implementation alongside an uncompiled `-Pspring-boot` + `protoc` Maven profile created duplicate effort. Additionally, Desktop (`CoordinatorClient`) converged on **SSE** (`GET /api/v1/sessions/{id}/stream`) rather than WebSockets, with deterministic chunk replay (`TokenSubscriber`) for fast sessions.
- **v2 Requirement:** Standardize on **one unified production control-plane runtime** (either a single lean Spring Boot + gRPC + Flyway/PostgreSQL build with committed/bundled protobufs, or pure Java 25 + embedded Netty/gRPC + JDBC) and standardize on **SSE** for token/telemetry streaming (or clearly scope WebSocket only for bidirectional needs).

### 3.4 Real GPU Execution, Multi-Architecture GGUF & Concurrent Batching
- **v1.2-frozen Reality:**
  - `LlamaCppBackend` has been validated on CPU (`gpu_layers = 0`, `n_seq_max = 1`) and `llama`-only GGUF models.
  - `ExecutionRequest` carries a single `sequence_pos`, restricting each dispatch to one sequence at a time.
  - `CoordinatorMain` defaults to `--mode mock` (which hashes activations modulo `vocab_size`, producing random vocab words if mistakenly used for real chat testing).
- **v2 Requirement:**
  - First-class **CUDA / Vulkan / Metal** offloading (`n_gpu_layers > 0`) with VRAM-aware KV-cache sizing and zero-copy GPU-to-NIC / pinned host staging buffers.
  - Multi-architecture GGUF support (`llama`, `qwen2`, `mistral`, `gemma2`, MoE) via architecture-aware tensor mapping in `manifest.json` and `SyntheticGgufShardLoader`.
  - **Continuous / Paged Batching:** Extend `ExecutionRequest` and wire framing (`sequence_id` + per-sequence `sequence_pos[]`) to run multiple concurrent prompts through the same loaded pipeline shards.
  - Clear UX distinction between `mock` simulation mode and `llama` inference mode in `CoordinatorMain` and Desktop UI (e.g., model discovery endpoint `GET /api/v1/models` and mode badge in Cluster Monitor).

### 3.5 Desktop UI & Settings Architecture Lessons
- **v1.2-frozen Reality:**
  - WinUI 3 `Window` root `Grid` `AdaptiveTrigger`s did not fire reliably; deterministic `SizeChanged` + `HorizontalScrollMode="Disabled"` on outer `ScrollViewer`s + removing `MaxWidth` on `ScrollViewer` children + `Padding="0,0,16,12"` scrollbar gutters were required for true responsiveness.
  - Static settings (`DesktopSettings`) needed schema-safe `Normalize()` defaults and live endpoint/token hot-reloading (`UpdateBaseAddress`, `UpdateBearerToken`) without app restarts.
- **v2 Requirement:**
  - Multi-turn conversation history (session list + prompt/response thread persistence in SQLite, not just single-turn `SubmittedPrompt`), model selector populated from Coordinator `GET /api/v1/models`, and multi-node pipeline topology visualizer showing which physical PC owns `FIRST` / `MIDDLE` / `LAST`.

---

## 4. Proposed GPUmesh v2 Architecture Overview

```text
+------------------------------------------------------------------------------+
|                        GPUmesh v2 Desktop / Web Clients                      |
|         WinUI 3 (.NET 10)  |  Optional Web UI (REST + SSE over TLS)          |
+--------------------------------------+---------------------------------------+
                                       | HTTPS (REST + SSE, Bearer / OIDC)
                                       v
+------------------------------------------------------------------------------+
|                   UNIFIED CONTROL PLANE (Single Runtime)                     |
|  Auth/RBAC | Model Registry | Resource-Aware Scheduler | Session Coordinator |
|  Telemetry Hub | Tokenizer/Chat-Template Sidecar | PostgreSQL + Flyway       |
+-------------------+--------------------------------------+-------------------+
                    | mTLS gRPC (Control Only)             ^ mTLS gRPC (Async
                    | Allocate / Assign / Cancel / Evict   | TokenEvent + Metrics)
                    v                                      |
+-------------------------------+          +-------------------------------+
|       Node A (LAN / Wi-Fi)    |          |       Node B (LAN / Wi-Fi)    |
|  gpumesh-worker-daemon        |          |  gpumesh-worker-daemon        |
|   ├── Artifact Cache (HTTPS   |          |   ├── Artifact Cache (HTTPS   |
|   │   Range + SHA-256 + HMAC) |          |   │   Range + SHA-256 + HMAC) |
|   └── Compute Worker (CUDA/   |          |   └── Compute Worker (CUDA/   |
|       Vulkan/CPU) [FIRST]     |          |       Vulkan/CPU) [LAST]      |
+---------------+---------------+          +---------------+---------------+
                |                                          ^
                +--- mTLS / Framed TCP (ACTIVATION_DATA) ->+
                +<-- mTLS / Framed TCP (TOKEN_ID / STOP) --+
```

---

## 5. Candidate v2 Architecture Decision Records (ADR-023+)

| ID | Proposed v2 Decision | Rationale |
|---|---|---|
| **ADR-023** | Remote `gpumesh-worker-daemon` per physical node | Decouples Coordinator from local `ProcessBuilder`; enables true multi-PC LAN/Wi-Fi scheduling and ADR-010 recovery across hosts. |
| **ADR-024** | Native TLS 1.3 / mTLS on Control, Artifact, and P2P Data planes | Eliminates unencrypted Wi-Fi traffic and external reverse-proxy/WireGuard setup overhead. |
| **ADR-025** | Unified Control Plane runtime + SSE streaming standard | Eliminates dual `CoordinatorHttpServer` vs. `-Pspring-boot` drift; standardizes on SSE with chunk replay (`TokenSubscriber`). |
| **ADR-026** | Multi-model & Model-Catalog API (`GET /api/v1/models`) | Allows Desktop/Web UI to select models dynamically and know whether Coordinator is running `mock` vs. live GPU/CPU backends. |
| **ADR-027** | Batched `ExecutionRequest` & Continuous Pipeline Scheduling | Supports concurrent requests (`n_seq_max > 1`) across the same loaded layer shards for higher GPU utilization. |
| **ADR-028** | Multi-Architecture GGUF Shard Loader (`llama`, `qwen2`, `mistral`, `gemma2`) | Expands beyond `llama`-only GGUF while retaining canonical GGUF + HTTP Range `manifest.json` distribution. |
| **ADR-029** | Multi-turn Desktop Thread History (SQLite) & Live Pipeline Topology UI | Persists chat threads locally while keeping Coordinator as sole owner of chat-template rendering (`op == "chat"`). |

---

## 6. Suggested v2 Milestone Roadmap

1. **v2-M1 — Unified Control Plane & Remote Worker Daemon:** Consolidate Java control plane, implement remote `gpumesh-worker-daemon` for `AssignPipeline`/`AllocateSession`/`CancelSession`, and add `GET /api/v1/models`.
2. **v2-M2 — Native TLS / mTLS & Multi-PC LAN/Wi-Fi Validation:** Add TLS 1.3/mTLS across HTTP, Artifact Range, and P2P TCP; run 2+ PC LAN/Wi-Fi end-to-end inference and cross-host ADR-010 recovery.
3. **v2-M3 — GPU Offloading & Multi-Architecture GGUF:** Enable CUDA/Vulkan `n_gpu_layers > 0`, pinned activation buffers, and `qwen2`/`mistral`/`gemma2` support in `manifest.json` + `SyntheticGgufShardLoader`.
4. **v2-M4 — Continuous Batching & Multi-Turn Desktop v2:** Add batched `sequence_pos[]` pipeline execution, SQLite conversation history, and live pipeline stage/VRAM topology in WinUI 3.
