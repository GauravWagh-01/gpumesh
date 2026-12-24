# GPUmesh v2.1 — Daily 5-Hour Big Targets for Freebuff

**Baseline Commit:** `42bcfb0` (`v2-M2` core complete, `v2-M3` Slice 2 complete)  
**Plan Window:** Thursday, 2026-12-24 → Tuesday, 2026-12-29 (6 days, 5-hour Freebuff windows)  
**Source of Truth:** [`ARCHITECTURE_v2.1.md`](../architecture/ARCHITECTURE_v2.1.md), [`PROGRESS.md`](../../PROGRESS.md), [`V2_AUTOMATION_PROMPT.md`](./V2_AUTOMATION_PROMPT.md)  
**Repo:** `D:/GPU Project/GPUmesh` (`https://github.com/GauravWagh-01/gpumesh`, branch `main`)

Each target below is sized as a **single 5-hour Freebuff session** (1 big end-to-end milestone slice with full build, test, `PROGRESS.md` update, and git commit).

---

## 6-Day Schedule (Thu Dec 24 – Tue Dec 29, 2026)

| Day | Date | Primary 5h Target | Fallback / Secondary 5h Target | End-of-Day Milestone |
| :--- | :--- | :--- | :--- | :--- |
| **Day 1** | **Thu, Dec 24** | **Target 1:** `v2-M3` Complete (KV admission wiring, CUDA/Vulkan probing, multi-arch & no-OOM tests) | Verify full C++/Java/.NET/Python suite & prep `llama.cpp` batch patch | `v2-M3` local core complete |
| **Day 2** | **Fri, Dec 25** | **Target 2:** `v2-M4` Part 1 (`llama_batch_ext` getters, `FIRST` `BatchScheduler`, chunked prefill, `GPMS` v2 `entry_count >= 1`) | Fixed-seed batched vs single-session parity & latency tuning | Continuous batching working |
| **Day 3** | **Sat, Dec 26** | **Target 3:** `v2-M4` Part 2 (`PagedKvAllocator`, Desktop v2 topology/GPU/history UI, node-loss soak test) | WinUI 3 responsive & visual polish | `v2-M4` local core complete |
| **Day 4** | **Sun, Dec 27** | **Target 4:** Spring Boot + mTLS gRPC + PostgreSQL Flyway *(if online `mvn` + `protoc` + `psql` ready)* | **Target 4B:** Full-stack mTLS smoke harness (`daemon` + 4x workers + `artifact_server` + Coordinator) & cluster run scripts | Unified server or full-stack E2E |
| **Day 5** | **Mon, Dec 28** | **Target 5:** 2-PC LAN mTLS + real CUDA/Vulkan `Mistral`/`Qwen2` parity *(if 2nd PC + GPU + models ready)* | **Target 5B:** Security/fuzz negative tests + §22.1 latency/throughput benchmarks & `V2_FREEZE_REPORT.md` update | Hardware validated or hardened |
| **Day 6** | **Tue, Dec 29** | **Target 6:** Full 4-stack clean rebuild, `USER_MANUAL.md` / `README.md` / `PROGRESS.md` sync & `v2.1-rc1` tag | Fix any remaining test/warning regressions | **v2.1 Release Candidate** |

---

## Global Rules for Every Freebuff Session

1. **Startup:** Read `PROGRESS.md`, the relevant section of `docs/architecture/ARCHITECTURE_v2.1.md`, and run `git status; git log -n 5 --oneline`.
2. **Scope:** Do NOT touch `apps/web/gpumesh-web` unless explicitly requested. Keep working v1.2 subsystems intact behind stable interfaces.
3. **Non-Negotiable v2.1 Invariants (§2 & §22.3):**
   - **INV-1 / INV-2:** `LAST` (or `SINGLE`) evaluates `StopConfig` (`eos_token_ids`, `max_tokens`) synchronously before any ring return; on stop, send `DECODE_COMPLETE` instead of `TOKEN_ID`.
   - **INV-3:** During prefill, `LAST` computes the LM head for the final prompt token (`P - 1`) only (final chunk only for chunked prefill).
   - **INV-4 / INV-5 / INV-8:** Signed `INT32` token IDs, explicit `sequence_pos` on the wire, little-endian integers.
   - **INV-6:** Tokenization and chat templating stay only in the Coordinator's native sidecar (`backend/gpumesh-server/native-tokenizer/`).
   - **INV-7:** Canonical GGUF + `manifest.json` (`global_tensors`, `tied_embeddings`), SHA-256 verified, fetched via HTTP Range (mTLS).
   - **INV-9:** Recovery replays committed tokens at session level; individual layers are never retried.
   - **Generation Fencing:** Every pipeline message/command is fenced by exact `pipeline_generation_id`.
4. **Windows PowerShell 5.1:** Use `;` instead of `&&` / `||`. For `.NET 10` builds/tests use `--no-restore --disable-build-servers -m:1 -p:UseSharedCompilation=false` if build servers fail.
5. **Zero-Warning Policy:** C++20 (`-Wall -Wextra -Wpedantic`), Java 25 (`-Xlint:all -Werror`), `.NET 10` (`TreatWarningsAsErrors`).
6. **Finish Checklist:** Run all relevant test suites, update `PROGRESS.md` (with exact test counts and next target), and `git commit` cleanly on `main`.

---

## Target 1 (5h): `v2-M3` Complete — KV Admission Wiring, Concrete GPU Probing/Offload & Memory-Pressure Parity

**Goal:** Close `v2-M3` locally by wiring `KvAdmissionController` + `GpuPlacementPlanner` into live session allocation, adding concrete CUDA/Vulkan probing & `llama.cpp` GPU offload build support, and proving multi-architecture (`llama`, `mistral`, `qwen2`, `gemma2` stretch) parity + OOM-free memory-pressure handling.

### Deliverables
1. **Java 25 Session Admission & Placement Wiring (`backend/gpumesh-server/`)**
   - Wire `KvAdmissionController` and `GpuPlacementPlanner` into `JobOrchestrator` and `CoordinatorHttpServer` (`POST /api/v1/sessions` / `AllocateSession`).
   - Enforce full-context KV reservation at admission (`§9.1–§9.2`), oldest-first idle eviction (`§9.3`), active session protection, and `REJECTED_INSUFFICIENT_KV` (`409`/`429` or structured rejection) when capacity cannot be freed.
   - Release/evict KV reservations on session completion, cancellation, expiration, and `DELETE /api/v1/sessions/{id}`.
   - Add tests in `V2M3PlacementAndKvTest.java` covering live `POST /api/v1/sessions` admission, idle eviction freeing space for a new session, active-session rejection, and `POST /api/v1/cluster/placement-plan`.
2. **C++20 Concrete GPU Probing & `LlamaCppBackend` Offload (`compute-engine/`)**
   - Extend `gpu_capabilities.hpp/.cpp` with real runtime/SDK device probing for CUDA (NVML / `cudaGetDeviceCount` + `cudaMemGetInfo` when `GPUMESH_ENABLE_CUDA` or dynamic loader is present) and Vulkan (`vkEnumeratePhysicalDevices` + `VK_EXT_memory_budget` when `GPUMESH_ENABLE_VULKAN` or dynamic loader is present), falling back cleanly to CPU-only when no GPU runtime is installed.
   - Add `CMakeLists.txt` options `GPUMESH_ENABLE_CUDA` and `GPUMESH_ENABLE_VULKAN` forwarding to `llama.cpp` (`GGML_CUDA` / `GGML_VULKAN`), and add a per-layer timing benchmark helper (`ms_per_layer_i`) for §10.3 placement cost inputs.
   - Add unit/simulation tests in `tests/unit/test_gpu_offload.cpp` verifying VRAM headroom math, partial offload clamping, and graceful CPU fallback when GPU runtime is absent.
3. **Multi-Architecture Parity & Memory-Pressure Tests (`compute-engine/`, `tests/`)**
   - Extend `tests/unit/test_synthetic_gguf_loader.cpp` and `tests/unit/test_architecture_registry.cpp` with synthetic GGUF shard generation + loading validation for `mistral` (`sliding_window`), `qwen2` (`attn_{q,k,v}.bias`), and `gemma2` (stretch).
   - Add a C++ memory-pressure / KV-budget test (`test_kv_pressure` or inside `test_session_coordinator.cpp` / `test_gpu_offload.cpp`) proving admission/eviction refuses or evicts cleanly without OOM crashes.

### Acceptance & Verification Commands
- C++20: `cmake --build compute-engine/build -j 4; ctest --test-dir compute-engine/build --output-on-failure -E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds|gpumesh_test_daemon_supervisor"`
- Java 25: Run all 15+ suites with `-Xlint:all -Werror` (including `V2M3PlacementAndKvTest`, `V2ControlPlaneSelfTest`, `V2InvariantSelfTest`).
- Python: `python infrastructure/scripts/validate_specs.py`

### Copy-Paste Freebuff Prompt (Target 1)
```text
Execute Target 1 from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Read PROGRESS.md, docs/architecture/ARCHITECTURE_v2.1.md (§9, §10, §11, §13.3, §21 v2-M3), and docs/development/FREEBUFF_5H_TARGETS.md first.
Complete all 3 deliverables for Target 1:
1. Wire KvAdmissionController and GpuPlacementPlanner into JobOrchestrator and CoordinatorHttpServer (POST /api/v1/sessions admission, REJECTED_INSUFFICIENT_KV, idle-first eviction, active session protection, release on delete/complete) + expand V2M3PlacementAndKvTest.java.
2. Add concrete CUDA/Vulkan dynamic/SDK device memory probing and ms_per_layer_i benchmark hook in gpu_capabilities.hpp/.cpp + CMakeLists.txt GPUMESH_ENABLE_CUDA/GPUMESH_ENABLE_VULKAN options + expand test_gpu_offload.cpp.
3. Add mistral, qwen2, and gemma2 synthetic GGUF shard tests + memory-pressure no-OOM tests.
Verify all C++20 (-Wall -Wextra -Wpedantic), Java 25 (-Xlint:all -Werror), and Python spec tests pass, update PROGRESS.md, and commit cleanly on main.
```

---

## Target 2 (5h): `v2-M4` Part 1 — `FIRST`-Owned `BatchScheduler`, Chunked Prefill & `GPMS` v2 Multi-Entry Batching

**Goal:** Implement continuous batching (§8) end-to-end across `llama.cpp`, `GPMS` v2 wire framing (`entry_count >= 1`), and `WorkerNode` / `FIRST`-owned `BatchScheduler`, proving fixed-seed batched output matches single-session output.

### Deliverables
1. **`llama.cpp` Fork Patch for `llama_batch_ext` Output Getters (`third_party/patches/llama.cpp/`)**
   - Close the `llama.h:1122` `get_embeddings` / `get_logits` TODO documented in `docs/architecture/V2_FREEZE_REPORT.md` so multi-sequence `llama_batch_ext` outputs (per-sequence hidden states on `FIRST`/`MIDDLE` and per-sequence logits on `LAST`/`SINGLE`) can be extracted cleanly by batch entry index.
   - Update `third_party/patches/llama.cpp/0001-gpumesh-m4-partial-shard.patch` (or add `0002-gpumesh-m4-batch-outputs.patch`) and rebuild `third_party/llama.cpp/build`.
2. **`FIRST`-Owned `BatchScheduler`, Chunked Prefill & Preemption (`compute-engine/core/`, `compute-engine/adapters/llama-cpp/`)**
   - Implement `BatchScheduler` owned by the `FIRST` stage (`§8.1–§8.4`):
     - Track active/waiting sessions, prompt prefill progress, chunked prefill (`prefill_chunk_size`, default 512), and decode steps.
     - Assemble `BatchStepPlan` / `ExecutionRequest` batches (prefill chunks + decode tokens up to `max_batch_tokens` / `max_batch_size`).
     - Enforce per-stage ordering barriers (`§8.3`) and preemption hooks (`§9.3`: pause/evict lowest-priority idle or prefill-pending session under KV pressure).
   - Update `LlamaCppBackend` (`run_prefill` / `run_decode_step` or `run_batch_step`) to execute multi-sequence `llama_batch_ext` batches with per-sequence `seq_id` and `sequence_pos`, preserving **INV-3** (LM head only on final prompt token `P - 1` of the final chunk).
3. **`GPMS` v2 Multi-Entry Wire & `WorkerNode` Batched Ring (`compute-engine/network/`, `compute-engine/worker/`)**
   - Upgrade `WorkerNode` P2P pipeline (`GPMS` v2 `wire_protocol_v2.hpp`) to pack and unpack `entry_count >= 1` `BatchEntryV2` tables + aligned activation payloads for `ACTIVATIONS`, and batched `TOKEN_ID` / `DECODE_COMPLETE` ring returns (still honoring **INV-1/INV-2** per sequence).
   - Add `tests/unit/test_batch_scheduler.cpp` and `tests/simulation/test_continuous_batching.cpp` proving:
     - Fixed-seed batched output (2–4 concurrent sessions with staggered arrivals & different prompt lengths) matches single-session output token-for-token.
     - Chunked prefill interleaves decode steps so decode latency stays bounded during long prefills.

### Acceptance & Verification Commands
- C++20 CMake + CTest (including `gpumesh_test_batch_scheduler`, `gpumesh_test_continuous_batching`, `gpumesh_test_wire_v2`, `gpumesh_test_mtls_ring_v2`).
- Live `gpumesh_test_llama_cpp_live` parity check on `Llama-3.2-1B-Instruct-Q4_K_M.gguf`.

### Copy-Paste Freebuff Prompt (Target 2)
```text
Execute Target 2 from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Read PROGRESS.md, docs/architecture/ARCHITECTURE_v2.1.md (§8, §12, §21 v2-M4), docs/architecture/V2_FREEZE_REPORT.md, and docs/development/FREEBUFF_5H_TARGETS.md first.
Complete all 3 deliverables for Target 2:
1. Resolve the llama.h:1122 get_embeddings/get_logits multi-sequence output getter TODO in third_party/llama.cpp, update the tracked patch in third_party/patches/llama.cpp/, and rebuild libllama.a.
2. Implement FIRST-owned BatchScheduler (chunked prefill, batched decode assembly, preemption hooks) and multi-sequence LlamaCppBackend batch execution preserving INV-1..INV-3.
3. Upgrade WorkerNode GPMS v2 framing to entry_count >= 1 batched ACTIVATIONS and ring TOKEN_ID/DECODE_COMPLETE, and add unit + simulation tests proving fixed-seed batched == single-session output and bounded decode latency during chunked prefill.
Verify all C++20 (-Wall -Wextra -Wpedantic) and live llama.cpp tests pass, update PROGRESS.md, and commit cleanly on main.
```

---

## Target 3 (5h): `v2-M4` Part 2 — Paged KV Cache, Desktop v2 Topology/GPU UI & Node-Loss Soak Test

**Goal:** Complete `v2-M4` by implementing Paged KV management in C++, building Desktop v2's live topology, GPU monitoring, and chat history UX, and passing a continuous-batching node-loss soak test.

### Deliverables
1. **Paged KV Block Allocator (`compute-engine/core/` & `compute-engine/adapters/llama-cpp/`)**
   - Implement `PagedKvAllocator` (fixed-size page/block table per `session_id`, block reuse on `evict_session` / preemption, fragmentation & watermarks) integrated with `LlamaCppBackend` / `BatchScheduler` budget tracking.
   - Add `tests/unit/test_paged_kv.cpp` covering allocation, multi-session sharing/isolation, preemption reclamation, and zero-leak cleanup.
2. **Desktop v2 Live Topology, GPU Monitoring & Chat History Polish (`apps/desktop/`)**
   - Extend `CoordinatorClient.cs` / `ControlPlaneModels.cs` to consume `GET /api/v1/cluster/topology`, `GET /api/v1/cluster/links`, `GET /api/v1/cluster/metrics`, and `GET /api/v1/models`.
   - Upgrade `ClusterMonitorViewModel.cs` and `MainWindow.xaml` / `MainWindow.xaml.cs` with:
     - Live pipeline stage topology view (node roles `FIRST`/`MIDDLE`/`LAST`, layer ranges, link RTT/loss, node states `READY`/`DRAINING`/`UNHEALTHY`/`OFFLINE`, and Drain/Resume actions).
     - Per-node GPU monitoring cards (GPU name, backend `CUDA`/`VULKAN`/`CPU`, VRAM used/reserved/free, utilization %, temperature, offloaded layers).
   - Polish `PromptWorkspaceViewModel.cs` + `JsonChatHistoryStore.cs` (thread rename/delete, model catalog metadata display, responsive layout checks).
   - Expand `GPUmesh.Contracts.Tests`, `GPUmesh.Modules.Tests`, and `GPUmesh.App.Tests`, and verify `GPUmesh.App.WinUI` (`Release`, `win-x64`) builds with 0 warnings/0 errors.
3. **Continuous Batching + Node-Loss Soak Test (`tests/simulation/`)**
   - Add a multi-session soak test (`test_batch_node_loss_soak.cpp` or Java+C++ harness) that runs concurrent batched sessions, kills a middle worker mid-batch, verifies immediate `StageFailure` -> generation bump -> session replay of committed tokens (INV-9), and confirms all surviving sessions finish cleanly without deadlock or token corruption.

### Acceptance & Verification Commands
- C++20: full fast CTest + `gpumesh_test_paged_kv` + soak test.
- `.NET 10`: `dotnet test` on `GPUmesh.Contracts.Tests`, `GPUmesh.Modules.Tests`, `GPUmesh.App.Tests` + `dotnet build apps/desktop/GPUmesh.App.WinUI/GPUmesh.App.WinUI.csproj -c Release -p:Platform=x64`.
- Java 25: all suites pass (`-Xlint:all -Werror`).

### Copy-Paste Freebuff Prompt (Target 3)
```text
Execute Target 3 from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Read PROGRESS.md, docs/architecture/ARCHITECTURE_v2.1.md (§4.1, §9, §18, §21 v2-M4), and docs/development/FREEBUFF_5H_TARGETS.md first.
Complete all 3 deliverables for Target 3:
1. Implement PagedKvAllocator (block table, preemption reclamation, leak-free eviction) in compute-engine/ + add tests/unit/test_paged_kv.cpp.
2. Upgrade Desktop v2 (GPUmesh.Network, GPUmesh.App, GPUmesh.App.WinUI) with live pipeline topology + link RTT/loss view, per-node GPU monitoring (VRAM/util/temp/offload), and chat history rename/delete polish + unit tests and 0-warning WinUI Release build.
3. Add a continuous-batching node-loss soak test verifying generation fencing + committed-token replay recovery without deadlock.
Verify all C++20, .NET 10, Java 25, and Python spec tests pass, update PROGRESS.md, and commit cleanly on main.
```

---

## Target 4 (5h): Unified Spring Boot + mTLS gRPC Control Plane & PostgreSQL Flyway Persistence (`v2-M1` / `M5` External Gate)

**Prerequisite:** Online Maven (`mvn -Pspring-boot`) + `protoc` + running PostgreSQL (`psql` or `docker compose -f infrastructure/database/docker-compose.postgres.yml up -d`).

**Goal:** Consolidate the standalone Java HTTP/mTLS servers into the unified Spring Boot `3.5.16` + mTLS gRPC `1.86.0` + Flyway PostgreSQL runtime (`V1` + `V2`).

### Deliverables
1. **Spring Boot & mTLS gRPC Wiring (`backend/gpumesh-server/`)**
   - Generate Java stubs from `shared/protobuf/gpumesh_v2_control.proto` (`NodeEnrollment`, `NodeControl`, `LocalWorker`).
   - Wire Spring Boot REST controllers, SSE streaming (`Last-Event-ID`), and mTLS gRPC `NodeControl`/`NodeEnrollment` services to the existing `NodeManager`, `PipelineLifecycleManager`, `TokenCommitManager`, `KvAdmissionController`, `GpuPlacementPlanner`, `ModelCatalogRegistry`, and `JobOrchestrator`.
2. **PostgreSQL Flyway `V1` + `V2` Persistence (`infrastructure/database/migrations/`)**
   - Run Flyway `V1__init_schema.sql` and `V2__v2_nodes_pipelines_sessions.sql` against live PostgreSQL.
   - Implement JDBC/JPA repositories for `nodes`, `node_state_transitions`, `node_certificates`, `enrollment_tokens`, `pipelines`, `pipeline_stages`, `sessions`, `session_turns`, and `session_token_batches`.
3. **End-to-End Persistence & Restart Recovery Test**
   - Verify token batches (`session_token_batches`), `Idempotency-Key` turn deduplication, and `Last-Event-ID` SSE replay survive a Coordinator process restart against PostgreSQL.

### Copy-Paste Freebuff Prompt (Target 4)
```text
Execute Target 4 from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Confirm mvn (online), protoc, and PostgreSQL (psql/docker) are available first; if any is missing, report the exact blocker and stop.
Otherwise:
1. Build backend/gpumesh-server with -Pspring-boot, generate gRPC/protobuf stubs from shared/protobuf/gpumesh_v2_control.proto, and wire Spring Boot REST/SSE + mTLS gRPC NodeEnrollment/NodeControl services to the existing v2 core classes.
2. Apply Flyway V1__init_schema.sql and V2__v2_nodes_pipelines_sessions.sql to PostgreSQL and wire persistent repositories for nodes, certs, pipelines, sessions, turns, and token batches.
3. Add an integration test verifying token persistence, Idempotency-Key replay, and Last-Event-ID SSE replay across a Coordinator restart.
Verify all tests pass, update PROGRESS.md, and commit cleanly on main.
```

---

## Target 5 (5h): Multi-PC LAN Validation, External `Mistral`/`Qwen2` Parity & Real GPU Benchmarks (`v2-M2` / `v2-M3` Hardware Gate)

**Prerequisite:** Second physical PC on LAN (Windows or Linux), CUDA or Vulkan GPU, and external `Mistral-7B` + `Qwen2.5` GGUF files in `models/`.

**Goal:** Close the remaining physical-hardware gates across `v2-M2` and `v2-M3`.

### Deliverables
1. **2+ PC Windows/Linux mTLS LAN Validation (`docs/security/M6_REMOTE_WORKERS.md`, `infrastructure/scripts/configure_firewall.*`)**
   - Run firewall scripts, enroll both PCs via `gpumesh-worker-daemon enroll`, verify `GPMS` v2 mTLS ring inference across LAN, test `POST /api/v1/nodes/{id}/drain`, cert rotation/revocation, and mid-decode worker-kill recovery across PCs.
2. **External `Mistral` & `Qwen2` GGUF Parity + GPU Offload Execution**
   - Build `third_party/llama.cpp` + `compute-engine` with `GPUMESH_ENABLE_CUDA=ON` (or `GPUMESH_ENABLE_VULKAN=ON`).
   - Run `SINGLE` vs multi-shard greedy parity tests on real `Mistral` and `Qwen2` GGUFs and partial GPU offload.
3. **Real LAN/Wi-Fi TLS & GPU `ms_per_layer_i` Benchmarks**
   - Capture live `gpumesh_bench_mtls` over physical LAN/Wi-Fi and real GPU `ms_per_layer_i` timings, and record them in `docs/architecture/M7_OPTIMIZATION_NOTES.md`, `docs/architecture/V2_FREEZE_REPORT.md`, and `PROGRESS.md`.

### Copy-Paste Freebuff Prompt (Target 5)
```text
Execute Target 5 from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Verify the second LAN PC, CUDA/Vulkan GPU, and Mistral/Qwen2 GGUF models are reachable first; report any missing hardware/model blocker immediately.
Otherwise:
1. Run 2-PC LAN mTLS enrollment, GPMS v2 ring inference, node drain, cert rotation/revocation, and cross-PC mid-decode worker-kill recovery.
2. Build with GPUMESH_ENABLE_CUDA=ON (or VULKAN) and run SINGLE vs multi-shard parity on real Mistral and Qwen2 GGUF models.
3. Capture live LAN/Wi-Fi gpumesh_bench_mtls + GPU ms_per_layer_i numbers and update M7_OPTIMIZATION_NOTES.md, V2_FREEZE_REPORT.md, and PROGRESS.md.
Commit cleanly on main.
```


---

## Target 4B (5h — Offline Fallback for Day 4): Full-Stack mTLS Smoke Harness & Cluster Run Scripts

**When to use:** If online `mvn`, `protoc`, or PostgreSQL are not available on Sun Dec 27.

**Goal:** Prove the entire v2.1 local stack works together end-to-end over mTLS (`CoordinatorMain` + `MtlsNodeControlServer` + `artifact_server.py --mtls` + `gpumesh-worker-daemon` + 4x `gpumesh_mock_worker` + `GPMS` v2 ring) and ship one-command cluster launch scripts.

### Deliverables
1. **Full-Stack mTLS Smoke Test (`tests/integration/` or `infrastructure/scripts/`)**
   - Automated script/test that boots `CoordinatorMain` (`MtlsNodeControlServer` + HTTP/SSE), starts `artifact_server.py` in mTLS mode, enrolls 4 `gpumesh-worker-daemon` instances via single-use tokens + CA pin, runs a multi-turn inference session over `GPMS` v2 mTLS ring, tests `Last-Event-ID` SSE replay, and tests `POST /api/v1/nodes/{id}/drain` + `rotate`.
2. **Cluster Operations Scripts (`infrastructure/scripts/`)**
   - Add `run_v2_cluster.ps1` (Windows) and `run_v2_cluster.sh` (Linux) for starting Coordinator, Artifact Server, and Worker Daemon enrollment cleanly.

### Copy-Paste Freebuff Prompt (Target 4B)
```text
Execute Target 4B from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Read PROGRESS.md and docs/development/FREEBUFF_5H_TARGETS.md first.
1. Build an automated full-stack v2.1 mTLS smoke test that launches CoordinatorMain + MtlsNodeControlServer + artifact_server.py (--mtls) + gpumesh-worker-daemon + 4x gpumesh_mock_worker, enrolls via token + CA pin, executes multi-turn inference over GPMS v2 mTLS, and verifies SSE Last-Event-ID replay + node drain/rotate.
2. Add run_v2_cluster.ps1 and run_v2_cluster.sh in infrastructure/scripts/ with clear usage flags.
Verify all existing suites pass, update PROGRESS.md, and commit cleanly on main.
```

---

## Target 5B (5h — Single-PC Fallback for Day 5): Security/Fuzz Hardening & §22.1 Performance Benchmarks

**When to use:** If a second physical PC or CUDA/Vulkan GPU is not available on Mon Dec 28.

**Goal:** Harden every v2.1 security boundary with negative/fuzz tests and finalize §22.1 numeric latency/throughput targets.

### Deliverables
1. **Malformed-Frame, Replay & Revocation Negative Tests (`tests/unit/`, `backend/`)**
   - Add C++20 negative tests for `GPMS` v2 (`wire_protocol_v2.hpp` oversized `body_len`, unaligned offsets, overlapping `BatchEntryV2`, wrong `pipeline_generation_id`, duplicate `command_id`) and `MtlsSocket` (expired cert, revoked serial, wrong SPIFFE SAN).
   - Add Java 25 negative tests for `TokenCommitManager` / `PipelineLifecycleManager` / `NodeEnrollmentService` (token replay, expired enrollment token, rate-limit lockout, concurrent turn `409`).
2. **§22.1 Benchmark Refresh (`docs/architecture/V2_FREEZE_REPORT.md`, `docs/architecture/M7_OPTIMIZATION_NOTES.md`)**
   - Run `gpumesh_bench_pipeline`, `gpumesh_bench_mtls`, and `SchedulerOptimizationTest`; record updated TTFT, inter-token latency, mTLS throughput, and recovery time targets.

### Copy-Paste Freebuff Prompt (Target 5B)
```text
Execute Target 5B from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Read PROGRESS.md, docs/architecture/V2_FREEZE_REPORT.md, and docs/development/FREEBUFF_5H_TARGETS.md first.
1. Expand C++20 and Java 25 negative/fuzz test suites covering malformed GPMS v2 frames, generation fencing mismatches, expired/revoked mTLS certs, enrollment token replay/rate-limiting, and concurrent turn guards.
2. Run gpumesh_bench_pipeline, gpumesh_bench_mtls, and SchedulerOptimizationTest and record final §22.1 numeric targets in V2_FREEZE_REPORT.md and M7_OPTIMIZATION_NOTES.md.
Verify all tests pass with zero warnings, update PROGRESS.md, and commit cleanly on main.
```

---

## Target 6 (5h — Day 6, Tue Dec 29): Final 4-Stack Verification, Documentation Sync & `v2.1-rc1`

**Goal:** Ensure every module builds cleanly from scratch, all documentation matches the implemented v2.1 system, and the repository is ready to tag `v2.1-rc1`.

### Deliverables
1. **Clean 4-Stack Build & Test Pass**
   - C++20 (`-Wall -Wextra -Wpedantic`, 0 warnings) + full CTest (fast + host UDS/daemon + live `llama.cpp` + recovery).
   - Java 25 (`-Xlint:all -Werror`, 0 warnings) + all test suites.
   - `.NET 10` (`TreatWarningsAsErrors`, 0 warnings) + `GPUmesh.Contracts.Tests`, `GPUmesh.Modules.Tests`, `GPUmesh.App.Tests`, and `GPUmesh.App.WinUI` (`Release`, `win-x64`).
   - Python: `validate_specs.py`, `test_artifact_range_cache.py`, `test_artifact_auth.py`.
2. **Documentation & Release Readiness**
   - Update `docs/USER_MANUAL.md` and `README.md` with accurate v2.1 setup, daemon enrollment, mTLS, batching, and WinUI 3 instructions.
   - Update `PROGRESS.md` with final milestone checklist and exact test counts; commit and optionally tag `v2.1-rc1`.

### Copy-Paste Freebuff Prompt (Target 6)
```text
Execute Target 6 from docs/development/FREEBUFF_5H_TARGETS.md in D:/GPU Project/GPUmesh.
Read PROGRESS.md, README.md, docs/USER_MANUAL.md, and docs/development/FREEBUFF_5H_TARGETS.md first.
1. Run a clean full verification across all 4 stacks (C++20 CMake+CTest including live llama.cpp & host daemon/UDS tests, Java 25 -Xlint:all -Werror all suites, .NET 10 tests + WinUI Release win-x64 build, Python spec/artifact tests) and fix any warning or test failure.
2. Sync README.md, docs/USER_MANUAL.md, and PROGRESS.md with the exact implemented v2.1 features, CLI flags, and verified test counts.
Commit cleanly on main and report readiness for v2.1-rc1.
```
