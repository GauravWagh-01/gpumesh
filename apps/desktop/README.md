# GPUmesh Desktop Client

**Architecture Baseline:** `v1.2-frozen`  
**Stack:** C# / .NET 10 / WinUI 3  
**Local Storage:** SQLite  
**Status:** Milestone 1 scaffold documentation (full UI implementation scheduled for Milestone 5)

The desktop client provides the user-facing prompt workspace, live cluster/worker monitoring dashboard, and local worker-agent controls on Windows.

> **Note:** `apps/web/gpumesh-web` is **deferred** per ADR-009 and is not modified in this phase.

---

## Project Layout

| Project | Responsibility |
|---|---|
| `GPUmesh.App` | WinUI 3 application shell, prompt submission UI, UTF-8 streamed response view, cluster monitor dashboard, and settings screens. |
| `GPUmesh.Agent` | Local background agent coordinating desktop node participation, lifecycle events, and worker-agent orchestration. |
| `GPUmesh.Hardware` | Local hardware discovery and live resource telemetry collection (GPU, VRAM, CPU, RAM). |
| `GPUmesh.Network` | REST client (raw prompt submission, cluster/model/job APIs) and WebSocket client (UTF-8 streamed output chunks and live telemetry updates). |
| `GPUmesh.Runtime` | Local compute-engine worker process supervision, startup/shutdown, and health checks. |
| `GPUmesh.Security` | Credential protection, auth token storage, and transport security utilities (TLS/auth readiness for Milestone 6). |

---

## Client Communication & Data Contracts

- **REST raw prompt submission:** Sends raw prompt text and generation settings (`SamplingConfig` / `StopConfig` equivalents) to `gpumesh-server` over REST.
- **WebSocket UTF-8 chunk streaming:** Consumes already-detokenized UTF-8 text chunks and real-time telemetry events streamed from the Control Plane over WebSocket.
- **SQLite local settings:** Persists client preferences, server endpoint profiles, layout state, and local configuration in SQLite.
- **NO client-side tokenization or chat-template parsing (ADR-013):** The desktop client must **never** bundle a tokenizer, format chat templates, evaluate raw `INT32` token IDs, or perform client-side detokenization. The Coordinator (`backend/gpumesh-server`) is the **single owner** of tokenization, detokenization, chat templates, and string stop sequences.

---

## Local Environment Notes

- **Verified available** (per `PROGRESS.md`): `.NET SDK 10.0.405` (and `9.0.321`).
- **Scope:** Solution/project `.csproj` scaffolding and WinUI 3 views are intentionally deferred until Milestone 5 so Milestone 1 focuses on frozen interface and protocol contracts.
