# GPUmesh Development Progress (v1.2-frozen)

**Current Milestone:** **v2.1 Release Candidate (`v2.1-rc1`)** — local 4-stack implementation complete and verified (C++20, Java 25, .NET 10/WinUI, Python) including the Spring Boot + mTLS gRPC + Flyway PostgreSQL runtime (Target 4); remaining external gates are hardware-only (2-PC LAN, CUDA/Vulkan GPU execution, external Mistral/Qwen2 GGUF parity)
**Repository:** `D:/GPU Project/GPUmesh` (`https://github.com/GauravWagh-01/gpumesh`, branch `main`)
**Schedule:** `CRON_TZ=Asia/Kolkata 0 6,11,16,21 * * *`

## Environment Status
- Available: `git 2.56.1`, `cmake 4.4.4`, `g++ 15.2.0` (MSYS2 UCRT64), JDK `25.0.5.1`, `mvn 3.10.3`, `.NET SDK 10.0.405` (and `9.0.321`), `python 3.12`
- Local `llama.cpp` clone: present at `third_party/llama.cpp` (git-ignored) at pinned commit `892a853fd86852ea26e14c68d1202954b8b4b12d`; CPU-only static build at `third_party/llama.cpp/build` (`libllama.a`, `ggml.a`, `ggml-cpu.a`, `ggml-base.a`)
- Model present: `models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` (Llama 3.2 1B Instruct, 16 layers, 807,694,464 bytes, git-ignored)
- Fork patches tracked at `third_party/patches/llama.cpp/0001-gpumesh-m4-partial-shard.patch` and `0002-gpumesh-m4-batch-outputs.patch` (applied to the pinned clone)
- Spring Boot / PostgreSQL runtime prerequisites (Target 4): `protoc 36.2`, online Maven Central access, and local PostgreSQL 17 (`postgresql-x64-17` service running; local `postgres`/`postgres` login) are available; `mvn -Pspring-boot test` passes.
- Remaining external gates:
  - Second physical PC on LAN (Milestone 6 / Target 5 multi-PC validation)
  - External `Mistral`/`Qwen2` GGUF files in `models/` and a CUDA/Vulkan-enabled `llama.cpp` build (GPU present: NVIDIA GTX 1650 4 GB; CUDA toolkit not installed)
  - Windows App SDK `2.7.2` / BuildTools `10.0.26100.4654` **FOUND CACHED** in `~/.nuget/packages` (unpackaged WinUI 3 `win-x64` app builds offline!)

## Milestone 1: Architecture and Foundation — COMPLETE (`5e18d01`)
- [x] Freeze v1.2-frozen architecture reference (`docs/architecture/ARCHITECTURE_v1.2-frozen.md`)
- [x] Define `IComputeBackend`, `ExecutionRequest`, `ExecutionResult`, `SessionConfig`, `Tensor` C++ headers (`compute-engine/core/include/gpumesh/`)
- [x] Define P2P binary wire protocol spec (`docs/api/PROTOCOLS.md`) and C++ framing helpers (`compute-engine/core/include/gpumesh/wire_protocol.hpp`)
- [x] Define control-plane gRPC `.proto` contract (`shared/protobuf/gpumesh_control.proto`)
- [x] Define GGUF manifest schema (`shared/schemas/manifest.schema.json`, `docs/architecture/MANIFEST_SCHEMA.md`)
- [x] Define session lifecycle & state-transition contract (`docs/api/PROTOCOLS.md`)
- [x] Add Maven/Spring Boot & WinUI 3 module README/scaffold docs
- [x] Build & pass C++ contract unit tests (`tests/unit/test_contracts.cpp`)
- [x] Pass spec/schema validation script (`infrastructure/scripts/validate_specs.py`)

## Milestone 2: Four-Worker Simulation — COMPLETE (`657e7ce`)
- [x] CPU-only `MockComputeBackend` implementing `IComputeBackend`
- [x] Four independent mock worker processes (`FIRST`, `MIDDLE`, `MIDDLE`, `LAST`) + `SINGLE` mode
- [x] Worker registration & heartbeat simulation (`WorkerManager`)
- [x] Persistent P2P TCP server/client with framed binary messages (Winsock2 + POSIX fallback)
- [x] Forward activation handoffs & `LAST`→`FIRST` 4-byte `INT32` token-ID return + `DECODE_COMPLETE`
- [x] Mock token sampling & configurable latency
- [x] Worker timeout, disconnect, and session failure tests (`test_four_worker_sim.cpp`, `run_4worker_sim.py`)

## Milestone 3: Artifact and Session Foundation — COMPLETE (`290677a`)
- [x] Standalone FIPS 180-4 SHA-256 (`compute-engine/model-loader/`)
- [x] GGUF v2/v3 header parser (`llama` architecture validation, tensor offsets, `tied_embeddings`)
- [x] Two-pass `manifest.json` generator with per-tensor SHA-256 and per-layer sorted digests
- [x] HTTP Range artifact server (`infrastructure/scripts/artifact_server.py`) with `206`, `ETag`/`If-Range`, `416`, traversal protection
- [x] Worker `global/` and `layers/` cache with atomic install & SHA-256 verification (`compute-engine/model-sharding/`)
- [x] Document Milestone 3 loading decision (`docs/architecture/M3_LOADING_DECISION.md` — ADR-023 Option A)
- [x] Session lifecycle ops & ADR-010 recovery coordinator (`SessionCoordinator`)
- [x] Integration & unit tests (`test_artifact_range_cache.py`, `test_gguf_manifest.cpp`, `test_session_coordinator.cpp`)

## Milestone 4: Custom C++ Pipeline Runtime — COMPLETE
- [x] `IShardLoader` + streaming `SyntheticGgufShardLoader` (`compute-engine/adapters/llama-cpp/`)
- [x] `LlamaCppBackend` `IComputeBackend` adapter skeleton with explicit `GPUMESH_ENABLE_LLAMA_CPP` guard
- [x] ADR-018 evaluation & patch spec (`docs/architecture/M4_LLAMA_CPP_DESIGN.md` — `llama_set_causal_attn(ctx, true)` + `inp_out_ids` shard-final `end_layer`)
- [x] Unit test (`tests/unit/test_synthetic_gguf_loader.cpp` — `FIRST`, `MIDDLE`, `LAST`, `SINGLE`, tied embeddings)
- [x] `ArtifactCacheManager` unit test (`tests/unit/test_artifact_cache.cpp`)
- [x] End-to-end coordinator-to-4-worker orchestration + recovery simulation harness (`tests/simulation/test_e2e_recovery_sim.cpp`, CPU mock backend)
- [x] Live `llama.cpp` fork integration & real Llama 3.x closed-loop inference (Llama 3.2 1B: `SINGLE` greedy generation + 4-shard `FIRST→MIDDLE→MIDDLE→LAST` token parity via `gpumesh_test_llama_cpp_live`)
- [x] Live end-to-end session-level failure recovery recomputation on real shards (`tests/simulation/test_llama_cpp_recovery.cpp`, `rope_freqs.weight` shard propagation fix in `synthetic_gguf_loader.cpp`)

## Milestone 5: Monitoring and Dashboard — IN PROGRESS
- [x] PostgreSQL DDL schema for all 13 v1.2-frozen entities (`infrastructure/database/schema.sql`)
- [x] Java 25 control-plane core (`DomainTypes`, `TelemetryHub`, `PipelineScheduler`, `ControlPlaneSelfTest`)
- [x] Java 25 HTTP/SSE control-plane server fallback (`CoordinatorHttpServer`) + `JobOrchestrator` wiring (`HttpControlPlaneSelfTest`)
- [x] `.NET 10` desktop client contract & HTTP/WebSocket client library (`apps/desktop/GPUmesh.Network/`, `tests/unit/desktop/GPUmesh.Contracts.Tests/`)
- [x] `.NET 10` desktop modules `GPUmesh.Hardware`, `GPUmesh.Runtime`, `GPUmesh.Security` + `GPUmesh.Modules.Tests`
- [x] Coordinator-side `llama.cpp` C++ `vocab_only` tokenization sidecar (`backend/gpumesh-server/native-tokenizer/`) + `TokenizerService` / `SidecarTokenizerService` + `JobOrchestrator` prompt tokenization, UTF-8 detokenization, & `stopSequences` enforcement (`TokenizerControlPlaneTest`)
- [x] Desktop `GPUmesh.Agent` worker supervisor (`WorkerAgentSupervisor`) + `GPUmesh.App` MVVM ViewModels & WinUI 3 XAML shell (`MainWindow.xaml` / `#if GPUMESH_WINUI`) + `GPUmesh.App.Tests`
- [x] Spring Boot REST/SSE + mTLS gRPC server wiring & live Flyway/PostgreSQL run (Target 4: profile `-Pspring-boot` pinned to Spring Boot `3.5.16` / gRPC `1.86.0` / Protobuf `4.37.0`, Flyway `V1__init_schema.sql` + `V2__v2_nodes_pipelines_sessions.sql`, JDBC repositories for nodes/certs/tokens/pipelines/stages/sessions/turns/token batches, `SpringBootPersistenceIntegrationTest` with restart recovery)
- [x] WinUI 3 Windows App SDK native unpackaged build (`apps/desktop/GPUmesh.App.WinUI/`, `net10.0-windows10.0.19041.0`, `win-x64`, `Microsoft.WindowsAppSDK 2.7.2`, offline build 0 warnings/0 errors)

## Milestone 6: Physical Network Workers — CORE COMPLETE
- [x] Remote worker registration, bearer auth & stale-heartbeat health monitoring (`ControlPlaneAuth`, `POST /api/v1/workers/sweep-stale`, `GET /api/v1/sessions`, `POST /api/v1/manifests/sign`, `RemoteWorkerSecurityTest`)
- [x] Authenticated P2P communication & manifest authentication (`peer_auth.hpp/.cpp` HMAC-SHA256 mutual challenge-response handshake, optional `WorkerNodeConfig::peer_auth_secret`, `test_peer_auth.cpp`; `artifact_server.py` `--auth-token` / `--manifest-hmac-key` + `test_artifact_auth.py`)
- [x] Multi-PC LAN validation runbook (`docs/security/M6_REMOTE_WORKERS.md`)
- [ ] Live multi-PC LAN inference validation (requires second physical PC on LAN) & native TLS termination for untrusted networks

## Milestone 7: Optimization — COMPLETE (Local Baseline)
- [x] TCP & serialization tuning (`TcpSocket::set_socket_buffers`, zero-copy scatter-gather `send_frame_view` via `WSASend`/`sendmsg`, capacity-reusing `recv_frame_into`)
- [x] Tensor buffer reuse optimization (thread-safe header-only `TensorBufferPool` with best-fit RAII `PooledBuffer` & hit/miss/eviction metrics)
- [x] Resource-aware scheduling & benchmarks (`PipelineScheduler.planWithMetrics`, `SchedulingWeights`, `WorkerScore`, `rankWorkers`; `SchedulerOptimizationTest` at 125,062 plans/sec; `gpumesh_bench_pipeline` + `run_benchmarks.py` + `docs/architecture/M7_OPTIMIZATION_NOTES.md`)

## v2.1 Roadmap (`docs/architecture/ARCHITECTURE_v2.1.md`)
- [x] **v2.1 Freeze Checklist (§22.1) — Baseline Verified (`docs/architecture/V2_FREEZE_REPORT.md`):** Reconciled v1.2→v2 `GPMS` header codec (`wire_protocol_v2.hpp` + `test_wire_v2.cpp`), verified pinned `llama.cpp` (`892a853fd8`) `llama_memory_seq_rm` / `n_seq_max` / `llama_batch_ext` (noting `llama.h:1122` output getters TODO), qualified Windows `AF_UNIX` UDS (`test_win_uds.cpp` on host), captured live baseline benchmarks (`TOKEN_ID` RTT p50 `42.8 us`, 64 KiB `1,940.57 MB/s`, `TensorBufferPool` `99.5%`), and documented §22.1 targets + remaining external gates (`protoc`, TLS benchmark, GPU `ms_per_layer_i`)
- [x] **v2-M1 — Control Plane, Daemon & Identity (Complete Locally):** Unified Spring Boot `3.5.16` + mTLS gRPC `1.86.0` + Flyway PostgreSQL runtime (Target 4: generated `NodeEnrollment`/`NodeControl`/`LocalWorker` stubs, REST/SSE controllers, mTLS gRPC services wired to `NodeManager`/`PipelineLifecycleManager`/`TokenCommitManager`/`KvAdmissionController`/`GpuPlacementPlanner`/`ModelCatalogRegistry`/`JobOrchestrator`, JDBC repositories, restart persistence test), Cluster CA + token enrollment, C++20 `gpumesh-worker-daemon` + local IPC, token commit/lifecycle + PostgreSQL schema, Model Catalog API; local full-stack mTLS smoke harness (`full_stack_mtls_smoke.py`) + `run_v2_cluster.ps1/.sh` verified (CoordinatorMain + mTLS NodeControl + artifact mTLS + 4 enrolled daemons + multi-turn SSE replay + drain/rotate)
- [ ] **v2-M2 — Secure Multi-PC (Core Complete; 2-PC LAN Pending):** mTLS Data & Artifact planes (legacy GPMA removed), `GPMS` v2 (`entry_count=1`), generation fencing, drain, cert rotation/revocation, link probing, firewall scripts (`configure_firewall.ps1/.sh`), loopback mTLS benchmark (`gpumesh_bench_mtls`: 1 MiB `611.72 MB/s`, ping pong p50 `60.10 us`); live 2+ PC Windows/Linux recovery validation requires second physical PC on LAN
- [ ] **v2-M3 — GPU & Architectures (Local Core Complete; Live GPU Hardware Pending):** CUDA then Vulkan backends, partial offload (`GpuPlacementPlanner`, `LlamaCppBackend` offload), KV admission control (`KvAdmissionController` wired into `POST /api/v1/sessions` with oldest-first idle eviction/release lifecycle and `REJECTED_INSUFFICIENT_KV`), concrete dynamic CUDA/Vulkan device probing (`GPUMESH_ENABLE_CUDA` / `GPUMESH_ENABLE_VULKAN`), `ms_per_layer_i` timing helper, `ArchitectureRegistry` (`llama`, `mistral`, `qwen2`, `gemma2` stretch); live CUDA/Vulkan hardware execution & external Mistral/Qwen2 GGUF parity require a GPU and external GGUF models
- [x] **v2-M4 — Continuous Batching & Desktop v2 (Complete):** `llama_batch_ext_get_embeddings` / `llama_batch_ext_get_logits` patch (`0002-gpumesh-m4-batch-outputs.patch`), `FIRST`-owned `BatchScheduler` (chunked prefill, decode priority, anti-starvation, credit flow control, generation fencing, preemption), `MockComputeBackend`/`LlamaCppBackend` multi-sequence `run_batch`, `WorkerNode` `GPMS` v2 `entry_count >= 1` batched ring, `PagedKvAllocator` + paged KV budget in `BatchScheduler`, Desktop v2 live topology/GPU cards/link probes + drain/resume + chat rename/delete + model metadata, and node-loss soak test (`test_paged_kv`, `test_batch_scheduler`, `test_continuous_batching`, `test_batch_node_loss_soak`, live Llama 3.2 1B batched parity)

## Latest Run Log
### 2026-12-29 — Persistent Cluster CA & Remote Daemon Command Dispatch (`v2-M2`)
- **Persistent Cluster CA (`ClusterCertificateAuthority.java`, `CoordinatorMain.java`, `GpumeshProperties.java`, `ControlPlaneConfiguration.java`, `ClusterIdentityTest.java`)**:
  - Added `ClusterCertificateAuthority.caPrivateKeyPem()` and atomic `loadOrCreate(Path, String[, Duration])` (`ca.crt.pem` + `ca.key.pem`, owner-only POSIX `0600` on private key when supported, partial-state guard).
  - Wired `--ca-dir <dir>` / `GPUMESH_CA_DIR` into `CoordinatorMain` and `gpumesh.spring.ca-dir` into `GpumeshProperties` / `ControlPlaneConfiguration` so pre-enrolled worker certificates survive Coordinator restarts without re-enrollment.
- **Java Remote Daemon Dispatch (`MtlsNodeControlServer.java`, `RemoteDaemonDispatcher.java`, `CoordinatorMain.java`, `MtlsNodeControlTest.java`)**:
  - Added `MtlsNodeControlServer` data endpoint tracking (`dataAdvertiseHost`/`dataHost`/`dataPort` + top-level capability fallback on `Register`), `dataHost`/`dataPort` propagation in `AssignPipeline`, `CommandResult` waiter futures, and `SUBMIT_TURN`/`CANCEL_SESSION`/`EVICT_SESSION` routing fix in `handleCommandResult`.
  - Added `RemoteDaemonDispatcher` (`JobDispatcher`) synchronizing connected `READY` nodes and driving `AssignPipeline` (`LOAD_SHARD`) -> two-phase `AllocateSession` (`PREPARE` -> `COMMIT`) -> `SubmitTurn` -> `TokenEvent` -> `CancelSession`/`EvictSession` over mTLS (`CoordinatorMain --dispatch remote`).
- **C++20 Daemon Inbound Command Dispatcher (`daemon_control_client.hpp/.cpp`, `daemon_command_dispatcher.hpp/.cpp`, `worker_daemon_main.cpp`, `CMakeLists.txt`, `test_daemon_control.cpp`, `test_daemon_supervisor.cpp`)**:
  - Added inbound Coordinator->Daemon command structs/JSON parsers (`Registered`, `AssignPipeline`, `AllocateSession`, `SubmitTurn`, `CancelSession`, `EvictSession`, `Drain`, `RevocationList`, `TokenAck`) and extended `ControlCommandResultMessage` (`commandType`, `stageIndex`, `sessionId`, `phase`, `sequenceId`).
  - Implemented `DaemonCommandDispatcher` and wired an inbound mTLS command-reader thread + `--data-host`/`--data-port` flags into `gpumesh-worker-daemon run`, connecting remote Coordinator commands directly to `DaemonSupervisorRuntime` and `gpumesh_mock_worker --daemon-ipc`.
- **Verification**:
  - C++20 (`-Wall -Wextra -Wpedantic`, 0 warnings): fast CTest **21/21 PASS**; host AF_UNIX CTest (`gpumesh_test_win_uds`, `gpumesh_test_daemon_supervisor` incl. live `DaemonCommandDispatcher` test) **2/2 PASS**.
  - Java 25 (`-Xlint:all -Werror`, 0 warnings): **16/16 suites, 103/103 tests PASS** (`ClusterIdentityTest` **6/6**, `MtlsNodeControlTest` **10/10**); `mvn -B -o -Pspring-boot test` **1/1 PASS** (`SpringBootPersistenceIntegrationTest`).
  - `.NET 10`: Contracts **19/19**, Modules **17/17**, App **21/21** (**57/57 PASS**).
  - Python: `validate_specs.py` **5/5**, `test_artifact_range_cache.py` **7/7**, `test_artifact_auth.py` **12/12 PASS**; `full_stack_mtls_smoke.py` **PASS** (4 daemons, 2 turns, SSE replay, drain/resume/rotate, mTLS artifact Range, persistent CA pin across Coordinator restart + 2-node remote daemon dispatch).
- **Next slice:** Run live multi-PC LAN validation using `docs/setup/PC2_WIFI_FIRST_LAN_LATER.md` + `CoordinatorMain --ca-dir ... --dispatch remote`, or wire remote artifact Range sync + live `llama.cpp` GPU execution when external hardware/GGUF models are present.

### 2026-12-29 — Second-PC (PC-B) Docker Setup Docs & Worker Image Files
- Added `deploy/docker/worker/` (`Dockerfile`, `entrypoint.sh`, `docker-compose.yml`, `.env.example`) plus root `.dockerignore` and `.gitignore` entry for `.env`: Ubuntu 24.04 multi-stage build of `gpumesh-worker-daemon` + `gpumesh_mock_worker`; first start enrolls with one-time token + CA pin and saves identity/CA pin in the `gpumesh_identity` volume; later starts reuse the identity over mTLS; no published container ports.
- Added `docs/setup/PC2_DOCKER_INSTALL.md` (Docker Desktop on Windows / Docker Engine on Linux, source copy, image build/check, offline save/load, update/remove) and `docs/setup/PC2_WIFI_FIRST_LAN_LATER.md` (PC-A Wi-Fi bind/firewall/token, PC-B `.env` + compose enroll/verify/drain/resume/restart, wired LAN switch, Coordinator-restart re-enroll, artifact/P2P optional steps, troubleshooting, security). Linked from `README.md` and `docs/USER_MANUAL.md`.
- Verified locally: `entrypoint.sh` syntax; missing-token start exits 2; first start enrolls and node becomes `READY`; restart without token/pin reuses saved identity and heartbeats (`lastHeartbeatSeq` advances). CMake configure/build of the Dockerfile target set (`-DGPUMESH_BUILD_TESTS=OFF -DGPUMESH_ENABLE_LLAMA_CPP=OFF`, only `compute-engine/` copied) passes with 0 warnings. Docker image build on PC-B was not run here because Docker is not installed on PC-A.
- Current scope note in both docs: in `v2.1-rc1` the PC-B daemon joins the control plane (enrollment, mTLS NodeControl, heartbeats, drain/resume/revoke/rotate); inference workers still run on PC-A until remote daemon dispatch is wired.

### 2026-12-29 — Full Target-by-Target Recheck (Targets 1–6)
- **Target 1**: `gpumesh_test_gpu_offload`, `gpumesh_test_synthetic_gguf_loader`, `gpumesh_test_architecture_registry`, `gpumesh_test_session_coordinator` **4/4 PASS**; `V2M3PlacementAndKvTest` **8/8 PASS**.
- **Target 2**: `gpumesh_test_batch_scheduler`, `gpumesh_test_continuous_batching`, `gpumesh_test_wire_v2`, `gpumesh_test_mtls_ring_v2` **4/4 PASS**; patch `0002-gpumesh-m4-batch-outputs.patch` present in `llama.h`; live `gpumesh_test_llama_cpp_live` **PASS** (`197.33s`).
- **Target 3**: `gpumesh_test_paged_kv` **PASS**; `gpumesh_test_batch_node_loss_soak` **3/3 runs PASS**; .NET Contracts **19/19**, Modules **17/17**, App **21/21** (**57/57**); WinUI Release `win-x64` **0 warnings, 0 errors**.
- **Target 4**: Found and fixed two issues in `SessionController` — live SSE now subscribes before replay lookup and drops duplicate token indexes (no missed or repeated events), and a second `POST /messages` during an unfinished turn returns `409 ACTIVE_TURN`. `mvn -B -Pspring-boot clean test` **1/1 PASS** (`11.37s`); verified the documented `mvn -B -Pspring-boot spring-boot:run` runtime against local PostgreSQL (Flyway V1/V2, status/models/nodes/enrollment-token/session/message/idempotent duplicate/`409`/delete all correct); added the first-run `CREATE DATABASE gpumesh;` step to `README.md` and `docs/USER_MANUAL.md`.
- **Target 4B**: `full_stack_mtls_smoke.py` **PASS** (4 daemons, 2 turns, SSE replay, drain/resume/rotate, mTLS artifact Range).
- **Target 5 / 5B**: Target 5 gate unchanged (GTX 1650 present, `nvcc` missing, only Llama 3.2 1B GGUF present, no second PC); 5B negative tests **PASS** (`V2NegativeHardeningTest` 3/3, `SchedulerOptimizationTest` 7/7, wire/mTLS/peer-auth/architecture CTest 4/4); `gpumesh_bench_pipeline` and `gpumesh_bench_mtls` numbers match documented ranges.
- **Target 6**: Clean C++20 rebuild **0 warnings** (runtime DLLs copied); fast CTest **25/25 PASS** (`31.77s`); `gpumesh_test_win_uds` **PASS**; live `gpumesh_test_llama_cpp_live` (`197.33s`) + `gpumesh_test_llama_cpp_recovery` (`317.00s`) **2/2 PASS** (`514.34s` total); Java 25 `-Xlint:all -Werror` compile clean, **16/16 suites, 100/100 tests PASS**; Spring Boot test **1/1 PASS**; .NET **57/57**, WinUI **0/0**; Python `validate_specs.py` **5/5**, `test_artifact_range_cache.py` **7/7**, `test_artifact_auth.py` **12/12**.
- **Commit**: local fix + doc commit; tag `v2.1-rc1` moved to it (not pushed).

### 2026-12-29 — Target 4 Complete, Target 5 Gate Check & Target 6 Final Re-Verification
- **Target 4 — Spring Boot + mTLS gRPC + Flyway PostgreSQL (`src/spring-boot/`, `pom.xml`, `TokenCommitManager.restorePersistedHistory`)**:
  - Added the `spring-boot` profile source roots (`src/spring-boot/java`, `src/spring-boot-test/java`) so the default zero-dependency JDK 25 build stays unchanged. Profile compiles with `-Xlint:all,-serial,-fallthrough -Werror` (generated protobuf code excluded for serial/fallthrough lints only; all handwritten code is warning-free), generates gRPC stubs from `shared/protobuf/gpumesh_v2_control.proto`, and runs `SpringBootPersistenceIntegrationTest` via Surefire.
  - Wired `GpumeshSpringBootApplication` + `ControlPlaneConfiguration` to `JobOrchestrator`, `PipelineScheduler`, `TelemetryHub`, `ModelCatalogRegistry`, `KvAdmissionController`, `GpuPlacementPlanner`, `NodeManager`, `NodeEnrollmentService`, `PipelineLifecycleManager`, and `TokenCommitManager`.
  - Added REST/SSE controllers (`SessionController`, `ClusterController`) for `POST/GET/DELETE /api/v1/sessions`, `POST /api/v1/sessions/{id}/messages` with `Idempotency-Key`, `GET /api/v1/sessions/{id}/stream` with `Last-Event-ID`, nodes/enrollment-tokens/models/cluster status/pipelines.
  - Added mTLS gRPC services (`NodeEnrollmentGrpcService`, `NodeControlGrpcService`, `MtlsIdentityInterceptor`, `GrpcServerLifecycle`): server-auth TLS `NodeEnrollment` on `:9444` and mTLS `NodeControl` (`Control`, `Tokens`, `RenewCertificate`) on `:9443`.
  - Added JDBC repositories for `nodes`, `node_state_transitions`, `node_certificates`, `enrollment_tokens`, `pipelines`, `pipeline_stages`, `sessions`, `session_turns`, and `session_token_batches`; `CoordinatorTokenPersistence` implements `TokenCommitManager` persisters and restores published token history from PostgreSQL on startup.
  - `SpringBootPersistenceIntegrationTest` **1/1 PASS** against live PostgreSQL 17: Flyway V1/V2 applied; gRPC enroll + mTLS Register/Heartbeat + `RenewCertificate`; token batch + turn + finish reason persisted; `Idempotency-Key` duplicate returns same turn with no extra row; `Last-Event-ID: <session>:1` replays tokens 2..4; after Coordinator restart, SSE replay, idempotency dedup, and a new turn continuing at token index 5 all work from PostgreSQL.
- **Target 5 prerequisite check (blocked, fallback 5B already complete)**: second physical LAN PC is not confirmed, external `Mistral`/`Qwen2` GGUF files are absent (`models/test-models` has only `Llama-3.2-1B-Instruct-Q4_K_M.gguf`), and no CUDA toolkit is installed (GTX 1650 GPU present with Vulkan runtime). Target 5 remains an external hardware/model gate.
- **Target 6 — Clean 4-Stack Re-Verification (`v2.1-rc1` refresh)**:
  - C++20 clean rebuild (`compute-engine/build` removed, `-DGPUMESH_ENABLE_LLAMA_CPP=ON`): **0 warnings**; CMake now copies matching MSYS2 runtime DLLs into `compute-engine/build` (fixes the `Entry Point Not Found` / `0xc0000139` error caused by Git for Windows' older `libstdc++-6.dll` earlier on `PATH`).
  - Fast CTest: **25/25 PASSED** (`31.87s`); `gpumesh_test_win_uds` **PASS**; live `gpumesh_test_llama_cpp_live` (`177.51s`) + `gpumesh_test_llama_cpp_recovery` (`325.54s`) **2/2 PASSED** (`503.06s` total).
  - Java 25 offline (`-Xlint:all -Werror`): clean compile, **16/16 suites, 100/100 tests PASSED**; Spring Boot profile `mvn -Pspring-boot test`: **1/1 PASS**.
  - .NET 10 (`TreatWarningsAsErrors`): Contracts **19/19**, Modules **17/17**, App **21/21** (**57/57**); WinUI Release `win-x64`: **0 warnings, 0 errors**. Python: `validate_specs.py` **5/5**, `test_artifact_range_cache.py` **7/7**, `test_artifact_auth.py` **12/12**, `full_stack_mtls_smoke.py` **PASS**.
  - Synced `README.md`, `docs/USER_MANUAL.md`, `PROGRESS.md`; local tag `v2.1-rc1` moved to the final commit.

### 2026-12-26 — Target 6: Final 4-Stack Verification, Documentation Sync & `v2.1-rc1` Readiness
- **C++20 (`-Wall -Wextra -Wpedantic`, 0 warnings)**:
  - Full `cmake --build compute-engine/build -j 4` built all **28** targets cleanly.
  - Fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **25/25 PASSED** (`30.12s`), including `gpumesh_test_paged_kv`, `gpumesh_test_batch_node_loss_soak`, `gpumesh_test_continuous_batching`, `gpumesh_test_wire_v2`, `gpumesh_test_mtls_transport`, `gpumesh_test_mtls_ring_v2`, `gpumesh_bench_pipeline`, `gpumesh_bench_mtls`.
  - `gpumesh_test_win_uds.exe`: **PASS** (Windows AF_UNIX UDS + launch token + bidirectional IPC).
  - Live `llama.cpp` CTest (`-R "gpumesh_test_llama_cpp_"`): **2/2 PASSED** (`gpumesh_test_llama_cpp_live` `187.15s`, `gpumesh_test_llama_cpp_recovery` `323.55s`; total `510.71s`).
- **Java 25 (`-Xlint:all -Werror`, 0 warnings)**:
  - Clean compile of all main + test sources; **16/16 suites, 100/100 tests PASSED**: ControlPlane `14`, HttpControlPlane `9`, Tokenizer `3`, RemoteWorkerSecurity `7`, SchedulerOptimization `7` (`122438 plans/sec`), EndToEndCoordinatorMock `3`, SessionRecovery `5`, ClusterIdentity `5`, TokenCommitLifecycle `5`, V2Invariant `5`, V2ControlPlane `8`, V2M2DrainAndProbe `5`, V2PipelineLifecycle `5`, MtlsNodeControl `8`, V2M3PlacementAndKv `8`, V2NegativeHardening `3`.
- **.NET 10 (`TreatWarningsAsErrors`) & WinUI 3**:
  - `GPUmesh.Contracts.Tests` **19/19**, `GPUmesh.Modules.Tests` **17/17**, `GPUmesh.App.Tests` **19/19 PASSED** (**55/55**).
  - `GPUmesh.App.WinUI` Release `win-x64` build: **0 warnings, 0 errors**.
- **Python & Full-Stack mTLS**:
  - `validate_specs.py` **5/5**, `test_artifact_range_cache.py` **7/7**, `test_artifact_auth.py` **12/12 PASS**.
  - `full_stack_mtls_smoke.py` **PASS**: CoordinatorMain + mTLS NodeControl + mTLS artifact server + 4 enrolled daemons + 2 inference turns + SSE replay + drain/resume/rotate + mTLS Range fetch.
- **Documentation Sync**:
  - Updated `README.md`, `docs/USER_MANUAL.md`, `PROGRESS.md`, `docs/architecture/V2_FREEZE_REPORT.md`, and `docs/architecture/M7_OPTIMIZATION_NOTES.md` with v2.1 build/run commands, daemon enrollment/mTLS flags, cluster scripts, UI features, exact test counts, and refreshed benchmarks.
- **Release Readiness:** Local `v2.1-rc1` candidate on `main`; remaining gates need external hardware/services only.

### 2026-12-26 — Target 5B: Security/Fuzz Negative Tests & §22.1 Benchmark Refresh (Offline Day 5 Fallback)
- **C++20 Negative Tests (`test_wire_v2.cpp`, `test_mtls_transport.cpp`)**:
  - Expanded `gpumesh_test_wire_v2` with malformed GPMS v2 coverage: truncated header/frame, bad magic/version/header_len/frame_type/entry_len/dtype/phase, entry-table out of bounds, payload out of bounds, plus existing oversized `body_len`, unaligned offsets, overlapping entries, and token payload length checks.
  - Expanded `gpumesh_test_mtls_transport` with expired peer certificate rejection (valid signature/SPIFFE but expired validity) alongside revoked serial, wrong SPIFFE ID, rogue CA, and generation-fencing/duplicate `link_seq` coverage in `gpumesh_test_mtls_ring_v2`.
  - Result: `gpumesh_test_wire_v2` **PASS**, `gpumesh_test_mtls_transport` **PASS**, `gpumesh_test_mtls_ring_v2` **PASS** (fast CTest **25/25**).
- **Java 25 Negative Tests (`V2NegativeHardeningTest.java`)**:
  - Added enrollment token replay/expiry/rate-limit lockout + cooldown release, `TokenCommitManager` stale generation/wrong turn/duplicate mismatch/malformed `Last-Event-ID`, and `PipelineLifecycleManager` duplicate `commandId` idempotency/conflict + generation fencing negative tests; existing `ClusterIdentityTest`/`V2InvariantSelfTest` cover token replay/expiry and concurrent turn `409`.
  - Result: `V2NegativeHardeningTest` **3/3 PASS**; Java 25 `-Xlint:all -Werror` compile clean.
- **§22.1 Benchmark Refresh (`V2_FREEZE_REPORT.md`, `M7_OPTIMIZATION_NOTES.md`)**:
  - `gpumesh_bench_pipeline`: `TOKEN_ID` p50 `42.40 us` / p95 `56.12 us` / p99 `62.51 us`; 64 KiB tuned `1864.55 MB/s` (`1.45x`); pool hit `99.50%`; total `58.75 ms`.
  - `gpumesh_bench_mtls` (TLS 1.3 ECDSA P-256 loopback): PING/PONG p50 `60.10 us` / p99 `119.83 us`; 4 KiB `99.48 MB/s`, 64 KiB `539.27 MB/s`, 1 MiB `611.72 MB/s`.
  - `SchedulerOptimizationTest`: **7/7 PASS**, 5,000 plans x 8 workers in `40.84 ms` (`122438 plans/sec`).
- **Next target (Day 6, Target 6 from `docs/development/FREEBUFF_5H_TARGETS.md`):** Final 4-stack verification, README/USER_MANUAL/PROGRESS sync, and `v2.1-rc1` readiness.

### 2026-12-26 — Target 4B: Full-Stack mTLS Smoke Harness & Cluster Run Scripts (Offline Day 4 Fallback)
- **CoordinatorMain mTLS Control Wiring (`CoordinatorMain.java`)**:
  - Added `--mtls-port` to start `MtlsNodeControlServer` alongside the HTTP/SSE server, sharing the same cluster CA, node enrollment service, and `TokenCommitManager` so enrollment tokens, mTLS node certificates, and committed-token SSE streams work together.
- **Full-Stack mTLS Smoke Harness (`infrastructure/scripts/full_stack_mtls_smoke.py`)**:
  - Boots real `CoordinatorMain --mode mock --mtls-port`, mints single-use enrollment tokens, enrolls 4 `gpumesh-worker-daemon` workers with CA pin, starts 4 `gpumesh_mock_worker` processes over local AF_UNIX IPC, and verifies mTLS heartbeats, multi-turn HTTP/SSE inference (2 turns, generated tokens advance 3 -> 6), `Last-Event-ID` SSE replay, node drain/resume, certificate rotation, and an mTLS Range artifact fetch (206 Partial Content).
  - Result: **PASS** (4 daemons, 2 turns, SSE replay, drain/resume/rotate, mTLS artifact).
- **Cluster Launch Scripts (`infrastructure/scripts/run_v2_cluster.ps1`, `run_v2_cluster.sh`)**:
  - One-command startup for CoordinatorMain (HTTP + mTLS), mTLS `artifact_server.py`, and N enrolled daemons with clear flags, log directory, and Ctrl+C cleanup; PowerShell syntax validated and Bash launcher smoke-tested (Coordinator ready + 2 enrolled daemons).
- **Next target (Day 5, Target 5B from `docs/development/FREEBUFF_5H_TARGETS.md`):** Security/fuzz negative tests and §22.1 performance benchmark/doc refresh.

### 2026-12-26 — Target 2/3 Recheck & Edge-Case Fixes
- **`BatchScheduler` / `MockComputeBackend` (`batch_scheduler.hpp/.cpp`, `mock_backend.cpp`, `test_batch_scheduler.cpp`)**:
  - `on_decode_token` records a committed token only for `ExecutionStatus::OK`; `STOP_EOS`/`STOP_MAX_TOKENS` (and `DECODE_COMPLETE` without a token payload) no longer store a placeholder token.
  - Truncate to `sequence_pos == 0` resets per-turn `generated_tokens`/`decode_steps` counters in `MockComputeBackend`; `max_tokens == 0` now means unlimited in `MockComputeBackend`, matching `LlamaCppBackend`.
- **`LlamaCppBackend` (`llama_cpp_backend.cpp`, `test_llama_cpp_live.cpp`)**:
  - Truncate to `sequence_pos == 0` resets `generated_tokens` and sampler state for the new turn in both single-sequence and multi-sequence paths.
  - Entry payload/position/phase validation now runs before KV truncation, so malformed batch entries cannot mutate committed session state.
- **`WorkerNode` Per-Session Config & Failure Cleanup (`worker_node.hpp/.cpp`, `test_continuous_batching.cpp`, `test_batch_node_loss_soak.cpp`)**:
  - Added `configure_batched_session` so downstream stages apply per-session `SamplingConfig`/`StopConfig` (§8.4); mixed stop/continue batch test added.
  - Activation frame parsing is two-pass (all wire entries validated before any session/KV allocation).
  - FIRST send-failure path closes the dead next-hop socket, evicts active sessions, resets all inflight batches, and finishes active sessions; soak test now replays both surviving sessions concurrently under generation 2 and does not let MIDDLE shutdown signal FIRST completion.
- **Verification (each check run twice unless noted)**: C++20 build 0 warnings; fast CTest **25/25 PASSED** (2 runs); `gpumesh_test_batch_node_loss_soak` **10/10 PASSED**; live `gpumesh_test_llama_cpp_live` **PASS** including 4-shard batched `run_batch` and truncate new-turn check; `GPUmesh.App.Tests` **21/21 PASSED** (2 runs).

### 2026-12-26 — Target 3: `v2-M4` Part 2 Complete (`PagedKvAllocator`, Desktop v2 Topology/GPU/Chat History & Node-Loss Soak Test)
- **Paged KV Block Allocator & BatchScheduler Budget (`paged_kv_allocator.hpp/.cpp`, `batch_scheduler.hpp/.cpp`, `test_paged_kv.cpp`)**:
  - Added standalone `PagedKvAllocator` with fixed-size page/block tables per `session_id`, page reuse on `evict_session`/preemption, fragmentation and watermark accounting, and zero-leak cleanup.
  - Integrated optional paged KV budget into `BatchScheduler` (`kv_total_pages > 0`; default behavior unchanged), including `active_session_ids()` and `kv_total_pages()/kv_used_pages()/kv_used_bytes()/kv_stats()`, freeing pages on eviction/preemption and session completion.
- **WorkerNode Peer-Loss Stall Handling (`worker_node.hpp/.cpp`, `test_batch_node_loss_soak.cpp`)**:
  - Added `peer_loss_timeout_ms` (default `max(5000, socket_timeout_ms * 4)`) and `scheduler_loop` stall detection with ring-activity tracking on CREDIT/token/decode-complete frames so FIRST releases lost peers instead of hanging; `stop()` does not race-close active mTLS sockets.
  - Added multi-session soak test that kills a middle worker mid-batch, verifies `StageFailure` -> generation bump -> committed-token replay (INV-9), and all surviving sessions finish without deadlock or token corruption.
- **Desktop v2 (`ControlPlaneModels.cs`, `CoordinatorClient.cs`, `ClusterMonitorViewModel.cs`, `PromptWorkspaceViewModel.cs`, `ChatHistoryStore.cs`, `MainWindow.xaml/.cs`, unit tests)**:
  - Consumes `GET /api/v1/cluster/topology`, `/links`, `/metrics`, `/models`; added topology DTOs, link probes, cluster metrics, GPU node cards, Drain/Resume commands, and safe 404 handling with selection preservation.
  - Added thread rename/delete persistence (`RenameThreadAsync`/`DeleteThreadAsync` + WinUI rename dialog) and model catalog metadata display (`SelectedModelDetails`).
- **Verification**:
  - C++20 (`-Wall -Wextra -Wpedantic`, 0 warnings): `gpumesh_test_paged_kv` **PASS**, `gpumesh_test_batch_node_loss_soak` **PASS**, `gpumesh_test_continuous_batching` **PASS**, full fast CTest **25/25 PASSED**; `gpumesh_test_win_uds` **PASS**.
  - `.NET 10` (`TreatWarningsAsErrors`): `GPUmesh.Contracts.Tests` **19/19**, `GPUmesh.Modules.Tests` **17/17**, `GPUmesh.App.Tests` **19/19 PASSED**; `GPUmesh.App.WinUI` Release `win-x64` **0 warnings, 0 errors**.
- **Next target (Day 4, Target 4B from `docs/development/FREEBUFF_5H_TARGETS.md`):** Full-stack mTLS smoke harness (Coordinator + mTLS artifact server + 4 enrolled daemons) and cluster run scripts.

### 2026-12-24 — Target 2: `v2-M4` Part 1 Complete (`llama_batch_ext` Getters, `FIRST` `BatchScheduler`, Chunked Prefill & `GPMS` v2 Multi-Entry Batching)
- **`llama.cpp` Batch Output Getters (`third_party/patches/llama.cpp/0002-gpumesh-m4-batch-outputs.patch`)**:
  - Closed the `llama.h:1122` TODO by adding `llama_batch_ext_get_embeddings(ctx, batch, idx)` and `llama_batch_ext_get_logits(ctx, batch, idx)` (with null/bounds/output guards preventing Debug `GGML_ABORT` on intermediate shards), rebuilt `third_party/llama.cpp/build/src/libllama.a` (`Release`), and verified multi-sequence `llama_batch_ext` `output_ids` / `output_reorder()` behavior across `FIRST`/`MIDDLE` and `LAST`/`SINGLE`.
- **`FIRST`-Owned `BatchScheduler`, `IComputeBackend::run_batch` & `LlamaCppBackend` (`types.hpp`, `compute_backend.hpp`, `batch_scheduler.hpp/.cpp`, `mock_backend.hpp/.cpp`, `llama_cpp_backend.hpp/.cpp`, `test_batch_scheduler.cpp`)**:
  - Added `BatchPhase`, `BatchExecutionEntry`, `BatchExecutionRequest`, `BatchExecutionEntryResult`, `BatchExecutionResult`, and virtual `IComputeBackend::run_batch` (with sequential fallback).
  - Implemented thread-safe `BatchScheduler` (§8.2–§8.4, §9.3): `n_batch`/chunked prefill, decode priority, `max_prefill_per_decode_batch` cap, `min_prefill_tokens_per_batch` anti-starvation, **INV-3** (`output_requested = true` only on final chunk), `max_inflight_batches` + `on_credit`, generation fencing (`stale_generation_drops`), and `preempt_for_kv_pressure` (idle LRU first, then most recently admitted active; `kv_exhausted` at 2 preemptions).
  - Upgraded `MockComputeBackend::run_batch` with per-position deterministic hashing (chunked/batched == unchunked solo parity) and `LlamaCppBackend::run_batch` with shared multi-sequence `llama_context*` (`n_seq_max`), persistent per-session `llama_sampler*`, `truncate`/`POSITION_MISMATCH`, and `llama_batch_ext_get_embeddings` / `llama_batch_ext_get_logits`.
- **`GPMS` v2 Multi-Entry `WorkerNode` & Continuous Batching Simulation (`worker_node.hpp/.cpp`, `test_continuous_batching.cpp`, `CMakeLists.txt`)**:
  - Added `enable_continuous_batching` / `BatchSchedulerConfig`, `submit_batched_turn`, `cancel_batched_session`, scheduler thread loop, and multi-entry (`entry_count >= 1`) `GPMS` v2 `ACTIVATIONS` / `TOKEN_ID` / `DECODE_COMPLETE` / `CREDIT` ring framing (64-byte-aligned payload packing, **INV-2** separate `TOKEN_ID`/`DECODE_COMPLETE` frames per `batch_id`, **INV-3** output gating).
  - **Bug fixed during integration:** Fixed lost-wakeup race on `scheduler_cv_` in `WorkerNode::stop()` by performing `running_.exchange(false)` under `batch_scheduler_mutex_` before `notify_all()`. Verified with **5/5** consecutive `gpumesh_test_continuous_batching` stress runs (`49s` total).
  - Expanded `tests/unit/test_llama_cpp_live.cpp` with Test 3 (multi-sequence batched `run_batch` + chunked prefill parity on `Llama-3.2-1B-Instruct-Q4_K_M.gguf`).
- **Verification**:
  - C++20 CMake (`-Wall -Wextra -Wpedantic`, 0 warnings) + fast CTest (`gpumesh_execution`, `gpumesh_test_batch_scheduler`, `gpumesh_test_continuous_batching`, etc.): **22/22 PASSED** (`17.62s`).
  - Live `gpumesh_test_llama_cpp_live` (`SINGLE`, 4-shard pipeline parity, multi-sequence batched `run_batch` + chunked prefill parity): **PASS** (`168.91s`).
  - Python `validate_specs.py`: **5/5 PASS**.
  - Note: `Q4_K_M` CPU matmul shifts near-tie logits (~0.03–0.20) between `n_tokens=3+3` (`469 " E"`) and `n_tokens=6` (`6864 " capital"`) in `llama.cpp` itself; Test 3 compares chunked `batch-a` against chunked solo-a and `batch-b` against unchunked solo-b (both 4/4 exact match).
- **Next target (Day 3, Target 3 from `docs/development/FREEBUFF_5H_TARGETS.md`):** `v2-M4` Part 2 — `PagedKvAllocator`, Desktop v2 live topology/GPU monitoring/chat history polish, and continuous-batching node-loss soak test.

### 2026-12-24 — Target 1: `v2-M3` Local Core Complete (KV Admission Wiring, Concrete GPU Probing & Multi-Arch/Memory-Pressure Tests)
- **Java 25 Session KV Admission & Placement Wiring (`KvAdmissionController.java`, `JobOrchestrator.java`, `CoordinatorHttpServer.java`, `V2M3PlacementAndKvTest.java`)**:
  - Wired `KvAdmissionController` into `JobOrchestrator` (shared controller, KV release on `failSession`/`cancelSession`/completion/recovery expiry) and `CoordinatorHttpServer` (`POST /api/v1/sessions` full-context KV reservation, GQA-aware shape from model catalog/body, node selection by free KV, oldest-first idle eviction, active-session protection, `409 REJECTED_INSUFFICIENT_KV` with `requiredBytes`/`modelId`/`nodes`, release on `DELETE`/cancel/failure, idle on normal turn completion, `markActive` on turn start).
  - Wired `GpuPlacementPlanner` into `JobOrchestrator.planGpuPlacement` and `POST /api/v1/sessions` (returns `placement` with `gpuOffloadLayers`/`cpuFallbackLayers`/`estimatedVramUsedBytes` plus `kvNodeId`/`kvReservedBytes`/`kvEvictedSessionIds`).
  - `V2M3PlacementAndKvTest`: **6/6 PASSED** (added live HTTP admission/rejection/placement/release and idle-eviction tests). Java 25 (`-Xlint:all -Werror`): **15/15 suites, 95/95 PASSED**.
- **C++20 Concrete GPU Probing & `ms_per_layer_i` (`gpu_capabilities.hpp/.cpp`, `CMakeLists.txt`, `test_gpu_offload.cpp`)**:
  - Added dynamic runtime probing: CUDA via `nvcuda.dll`/`libcuda.so` (`cuInit`, `cuDeviceGet*`, `cuMemGetInfo_v2`) and Vulkan via `vulkan-1.dll`/`libvulkan.so` (`vkCreateInstance`, `vkEnumeratePhysicalDevices`, `vkGetPhysicalDeviceProperties`, `VK_EXT_memory_budget` with fallback to `vkGetPhysicalDeviceMemoryProperties`), with clean CPU-only fallback when no runtime/device exists.
  - Added `GPUMESH_ENABLE_CUDA` / `GPUMESH_ENABLE_VULKAN` CMake options (compile definitions + `gpumesh_llama_cpp_gpu_rebuild` target forwarding `GGML_CUDA=ON` / `GGML_VULKAN=ON` to `llama.cpp`) and `measure_ms_per_layer_i` (`LayerTimingProfile`) for §10.3 placement cost inputs.
  - Blueprint `test_gpu_offload.cpp` expanded with `ms_per_layer_i` checks and a KV-budget admission/eviction/no-overflow memory-pressure test (`test_kv_budget_pressure_no_oom`).
- **C++20 Multi-Architecture Shard Tests (`test_synthetic_gguf_loader.cpp`, `test_architecture_registry.cpp`)**:
  - Added synthetic GGUF shard generation/loading tests for `mistral` (`sliding_window` propagated into shards), `qwen2` (`attn_q/k/v.bias` sharded to FIRST/LAST), and `gemma2` stretch-only rejection; extended `verify_shard` for arbitrary architecture key/count.
- **Full Verification**:
  - C++20 CMake (`-Wall -Wextra -Wpedantic`, **0 warnings**) + fast CTest: **21/21 PASSED** (`8.61s`); GPU-option fallback build (`GPUMESH_ENABLE_CUDA=ON`, `GPUMESH_ENABLE_VULKAN=ON`, `GPUMESH_ENABLE_LLAMA_CPP=OFF`) builds clean and `gpumesh_test_gpu_offload` **PASS** (CPU fallback path); `gpumesh_test_win_uds` **PASS**.
  - Java 25 (`-Xlint:all -Werror`): **15/15 suites, 95/95 PASSED** (`V2M3PlacementAndKvTest` **6/6**).
  - `.NET 10`: `GPUmesh.Contracts.Tests` **18/18**, `GPUmesh.Modules.Tests` **16/16**, `GPUmesh.App.Tests` **18/18 PASSED** (**52/52 PASS**); Python: `validate_specs.py` **5/5**, `test_artifact_range_cache.py` **7/7**, `test_artifact_auth.py` **12/12 PASS**.
- **Next target (Day 2, Target 2 from `docs/development/FREEBUFF_5H_TARGETS.md`):** `v2-M4` Part 1 — `llama_batch_ext` output getters patch, FIRST-owned `BatchScheduler` with chunked prefill, and `GPMS` v2 `entry_count >= 1` multi-entry batching.

### 2026-12-24 — v2-M2 Exit & v2-M3 Slice 2: Legacy GPMA Removal, Multi-Architecture Registry & GPU Partial Offload
- **v2-M2 Exit — Legacy GPMA Removed (`peer_auth.*` / `test_peer_auth.cpp` deleted, `worker_node.hpp/.cpp`, `mock_worker_main.cpp`, `worker_daemon.hpp/.cpp`, `PipelineLifecycleManager.java`, `MtlsNodeControlTest.java`)**:
  - Deleted `peer_auth.hpp/.cpp` (`0x47504D41` GPMA) and `tests/unit/test_peer_auth.cpp`; migrated `worker_daemon` launch-token CSPRNG/comparison to `BCryptGenRandom`/`/dev/urandom` + `constant_time_equal_bytes`.
  - Replaced `DataPlaneSecurityMode::GPMA` and `peer_auth_secret` in `WorkerNode` with `DataPlaneSecurityMode::LOCAL_LOOPBACK` (enforcing `127.0.0.1`/`::1`/`localhost`-only bind/target for v1.2 loopback harnesses) alongside `DataPlaneSecurityMode::MTLS`, and updated `gpumesh_mock_worker --security-mode` to reject `gpma`.
  - Removed `SecurityMode.GPMA` from `PipelineLifecycleManager.java`, leaving `SecurityMode.MTLS` exclusively.
- **C++20 `v2-M3` Multi-Architecture GGUF & GPU Partial Offload (`architecture_registry.hpp/.cpp`, `gguf_manifest.hpp/.cpp`, `synthetic_gguf_loader.cpp`, `gpu_capabilities.hpp/.cpp`, `llama_cpp_backend.hpp/.cpp`, `test_architecture_registry.cpp`, `test_gpu_offload.cpp`, `test_gguf_manifest.cpp`, `CMakeLists.txt`)**:
  - Added `ArchitectureRegistry` supporting `llama`, `mistral` (`sliding_window`), `qwen2` (`attn_{q,k,v}.bias` QKV biases), and `gemma2` (stretch-only flag); updated `gguf_manifest` and `SyntheticGgufShardLoader` to parse/emit `<arch>.block_count` and architecture-specific tensors without hardcoded `"llama"` checks.
  - Added `GpuBackendCapabilities` (`probe_gpu_backend_capabilities()`, `compute_kv_bytes_per_token()`, `plan_partial_gpu_offload()`) and `LlamaCppBackend` partial GPU offload (`set_gpu_backend`, `set_main_gpu`, `effective_gpu_layers_for_shard`, `mparams.n_gpu_layers`).
  - C++20 CMake (`-Wall -Wextra -Wpedantic`, 0 warnings) + Fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds|gpumesh_test_daemon_supervisor"`): **20/20 PASSED** (`10.04s`, incl. `gpumesh_test_architecture_registry`, `gpumesh_test_gpu_offload`, `gpumesh_test_mtls_ring_v2`, `gpumesh_test_artifact_mtls_client`, `gpumesh_bench_mtls`); host-only `gpumesh_test_win_uds` + `gpumesh_test_daemon_supervisor` **PASS** (`BypassSandbox: true`); live `gpumesh_test_llama_cpp_live` (`Llama-3.2-1B-Instruct-Q4_K_M.gguf` `SINGLE` + 4-shard parity) **PASS**.
- **Java 25 `v2-M3` Multi-Arch Model Catalog & Placement/KV HTTP Wiring (`ModelCatalogRegistry.java`, `CoordinatorHttpServer.java`, `V2M3PlacementAndKvTest.java`)**:
  - Validated supported architectures (`llama`, `mistral`, `qwen2`, `gemma2`) and optional KV shape metadata (`kvHeads`, `headDim`, `kvDtype`) in `ModelCatalogRegistry`; wired `KvAdmissionController` and `GpuPlacementPlanner` into `CoordinatorHttpServer` (`POST /api/v1/cluster/placement-plan` + `supportedArchitectures` / `kvAdmission` in `GET /api/v1/cluster/capabilities`).
  - Java 25 (`-Xlint:all -Werror`): **15/15 suites, 95/95 PASSED** (`V2M3PlacementAndKvTest` **4/4**, `MtlsNodeControlTest` **8/8**, `V2M2DrainAndProbeTest` **5/5**).
- **Desktop `.NET 10` & Python Checks**: `GPUmesh.Contracts.Tests` **18/18**, `GPUmesh.Modules.Tests` **16/16**, `GPUmesh.App.Tests` **18/18 PASSED** (**52/52 PASS**); `validate_specs.py` **5/5 PASS**, `test_artifact_auth.py` **12/12 PASS**, `test_artifact_range_cache.py` **7/7 PASS**.
- **Next slice (`v2-M3`):** Implement concrete CUDA / Vulkan `IComputeBackend` device memory probing & execution paths (`llama.cpp` GPU offload build), wire `KvAdmissionController` into `JobOrchestrator` / `CoordinatorHttpServer` session admission (`AllocateSession` / `POST /api/v1/sessions`), and run live multi-PC LAN validation when a second PC is available.

### 2026-12-24 — v2-M2 Slice 3 / v2-M3 Slice 1: mTLS Artifact Range Client, TLS 1.3 Benchmark & KV/GPU Placement
- **C++20 HTTPS mTLS Artifact Range Client (`artifact_mtls_client.hpp/.cpp`, `test_artifact_mtls_client.cpp`, `CMakeLists.txt`)**:
  - Added `ArtifactMtlsClient` (`gpumesh`) using OpenSSL `TLSv1.3` (`SSL_VERIFY_PEER`, CA trust store, node cert/key, optional SPIFFE SAN verification) for HTTP/1.1 `Range` (`206 Partial Content`) fetches integrated with `ArtifactCacheManager::install_global_tensor` (SHA-256 verified).
  - `gpumesh_test_artifact_mtls_client`: **PASS** (`0.38s`, valid `Range: bytes=4-19` fetch + SHA-256 install, rogue CA rejection, SHA-256 tamper rejection).
- **C++20 TLS 1.3 + `GPMS` v2 Benchmark (`bench_mtls_transport.cpp`, `CMakeLists.txt`) — Closes §22.1 Item 4**:
  - `gpumesh_bench_mtls`: **PASS** (`0.51s`, `0` errors over TLS 1.3 ECDSA P-256 + `GPMS` v2 `entry_count = 1`): `PING/PONG` RTT p50 **`97.10 us`** (p99 `204.08 us`), 4 KiB **`55.71 MB/s`** (p50 `76.90 us`), 64 KiB **`270.90 MB/s`** (p50 `229.20 us`), 1 MiB **`309.75 MB/s`** (p50 `3135.50 us`).
  - C++20 CMake (`-Wall -Wextra -Wpedantic`, 0 warnings) + Fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **20/20 PASSED** (`9.79s`, incl. `gpumesh_test_mtls_ring_v2` `1.44s`).
- **Java 25 `v2-M3` KV Admission Control & Partial GPU Offload (`KvAdmissionController.java`, `GpuPlacementPlanner.java`, `V2M3PlacementAndKvTest.java`)**:
  - Added thread-safe `KvAdmissionController` (GQA-aware full-context KV reservation at admission, oldest-first idle eviction, active session protection, `REJECTED_INSUFFICIENT_KV`) and `GpuPlacementPlanner` (`LLAMA`, `MISTRAL`, `QWEN2`, `GEMMA2` partial `nGpuLayers` offload calculation across `CUDA`, `VULKAN`, `CPU`).
  - Java 25 (`-Xlint:all -Werror`): **15/15 suites, 88/88 PASSED** (`V2M3PlacementAndKvTest` **3/3**, `MtlsNodeControlTest` **8/8**, `V2M2DrainAndProbeTest` **5/5**).
- **Python Checks**: `validate_specs.py` **5/5 PASS**, `test_artifact_auth.py` **12/12 PASS** (incl. `TestArtifactServerMtls`), `test_artifact_range_cache.py` **7/7 PASS**.
- **Next slice (`v2-M2` exit / `v2-M3`):** Remove legacy `GPMA` shared-secret code from `WorkerNode`/`PipelineLifecycleManager` once v1.2 mock tests use ephemeral mTLS, and add C++20 `GpuBackendCapabilities` / `llama_cpp_backend` partial offload + `mistral`/`qwen2` architecture validation.

### 2026-12-24 — v2-M1 Exit & v2-M2 Slice 2: Daemon Supervisor UDS Loop, Java mTLS NodeControl Server & Desktop v2 Cluster Views
- **C++20 Daemon Supervisor Runtime, mTLS Control Client & `mock_worker --daemon-ipc` (`daemon_supervisor.hpp/.cpp`, `daemon_control_client.hpp/.cpp`, `worker_daemon_main.cpp`, `mock_worker_main.cpp`, `test_daemon_supervisor.cpp`, `CMakeLists.txt`)**:
  - Added `DaemonSupervisorRuntime` integrating `ProcessSupervisor`, `LocalIpcServer`/`LocalIpcConnection`, and `GenerationFencedControlState`: binds `AF_UNIX` UDS, spawns `gpumesh_mock_worker --daemon-ipc <uds>`, authenticates 256-bit `LaunchToken` via `stdin` + `Hello`, forwards `LoadShard`/`ReserveSession`/`SubmitTurn`/`CancelSession`/`EvictSession`/`TokenAck`, monitors `Health`, immediately emits `StageFailure` on unexpected worker exit/hang, and auto-restarts with `CrashTracker` backoff/5-crash quarantine.
  - Added `DaemonControlClient` (OpenSSL `TLSv1.3` mTLS TCP client with `NodeIdentityFiles` + `verify_ca_pin` and 4-byte LE length-prefixed JSON framing) and `gpumesh-worker-daemon run` CLI subcommand.
  - `gpumesh_test_daemon_supervisor`: **PASS** on host (`BypassSandbox: true`, 2/2: TLS 1.3 mTLS handshake + bad CA pin/rogue cert rejection, and live `DaemonSupervisorRuntime` -> `gpumesh_mock_worker --daemon-ipc` -> kill -> immediate `StageFailure` -> auto-restart). C++20 CMake (`-Wall -Wextra -Wpedantic`, 0 warnings) + fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **17/17 PASSED** (`6.35s`).
- **Java 25 mTLS `NodeControl` Server & Immediate `StageFailure` Recovery (`MtlsNodeControlServer.java`, `MtlsNodeControlTest.java`)**:
  - Added pure JDK 25 `MtlsNodeControlServer` (`TLSv1.3` `SSLServerSocket` with `setNeedClientAuth(true)`, `RevocationCheckingTrustManager`, SPIFFE SAN `nodeId` extraction, 4-byte LE length-prefixed JSON frames) wired to `NodeManager`, `PipelineLifecycleManager`, `TokenCommitManager`, and `JobOrchestrator` (`Register`, `Heartbeat`, `CommandResult`, immediate `StageFailure` -> `PipelineLifecycleManager.failPipeline` + `JobOrchestrator.reportWorkerFailure`, `TokenEvent` -> `TokenAck`, `Leaving`, and `disconnectNode` on revocation).
  - Java 25 (`-Xlint:all -Werror`): **14/14 suites, 85/85 PASSED** (`MtlsNodeControlTest` **5/5**, `V2M2DrainAndProbeTest` **4/4**, `V2InvariantSelfTest` **5/5**, `V2PipelineLifecycleTest` **5/5**, `V2ControlPlaneSelfTest` **8/8**, `ClusterIdentityTest` **5/5**, `TokenCommitLifecycleTest` **5/5**, `SessionRecoveryControlPlaneTest` **5/5**, `EndToEndCoordinatorMockTest` **3/3**, `SchedulerOptimizationTest` **7/7**, `RemoteWorkerSecurityTest` **7/7**, `TokenizerControlPlaneTest` **3/3**, `HttpControlPlaneSelfTest` **9/9**, `ControlPlaneSelfTest` **14/14**).
- **Desktop v2 Cluster Nodes & Status Integration (`ControlPlaneModels.cs`, `CoordinatorClient.cs`, `ClusterMonitorViewModel.cs`, `GPUmesh.Contracts.Tests`, `GPUmesh.App.Tests`)**:
  - Added `NodeStateV2`, `NodeCapabilitiesDto`, `NodeResourceSnapshotDto`, `ClusterNodeDto`, `ClusterStatusDto`, `ICoordinatorClient.GetNodesAsync` / `GetClusterStatusAsync`, and `ClusterMonitorViewModel.Nodes` / `ClusterStatus` refresh with graceful `404` fallback.
  - `.NET 10`: `GPUmesh.Contracts.Tests` **18/18**, `GPUmesh.Modules.Tests` **16/16**, `GPUmesh.App.Tests` **18/18 PASSED** (**52/52 PASS**); `GPUmesh.App.WinUI` (`Release`, `win-x64`) **0 Warning(s), 0 Error(s)**.
- **Python Checks**: `validate_specs.py` **5/5 PASS**, `test_artifact_range_cache.py` **7/7 PASS**, `test_artifact_auth.py` **4/4 PASS**.
- **Next slice (`v2-M2`):** Wire `MtlsSocket` + `GPMS` v2 (`entry_count = 1`) + `security.mode = gpma | mtls` into `WorkerNode` / `gpumesh_mock_worker` for multi-worker mTLS ring inference & generation fencing, and add mTLS Artifact Server (`artifact_server.py`) client/server verification; wire Spring Boot + PostgreSQL Flyway persistence when `psql`/online `mvn -Pspring-boot` are available.

### 2026-12-23 — v2-M1 Exit / v2-M2 Slice 1: mTLS Data Plane, Worker-Kill Auto-Recovery & Node Drain/Rotate/Link Probe
- **C++20 mTLS Data Plane & `GPMS` v2 Transport (`mtls_transport.hpp/.cpp`, `test_mtls_transport.cpp`, `CMakeLists.txt`)**:
  - Added `MtlsContext` and `MtlsSocket` (`gpumesh::net`) wrapping `TcpSocket` over OpenSSL `BIO` with strict `TLS 1.3` (`TLS1_3_VERSION`), `SSL_VERIFY_PEER | SSL_VERIFY_FAIL_IF_NO_PEER_CERT`, SPIFFE SAN URI verification (`spiffe://gpumesh/nodes/<id>`), and `revoked_serials_hex` peer serial rejection.
  - Added `GPMS` v2 (`wire_protocol_v2.hpp`) framed `send_frame_v2` / `recv_frame_v2` (`entry_count = 1`) and `PING`/`PONG` RTT link probing (`probe_rtt_us`, `handle_ping_send_pong`).
  - `gpumesh_test_mtls_transport`: **PASS** (`0.21s`, 6/6 checks: mTLS 1.3 handshake + SPIFFE SAN, `GPMS` v2 `ACTIVATIONS` round-trip, `PING`/`PONG` RTT probe, wrong SPIFFE SAN rejection, revoked serial rejection, rogue CA rejection).
- **C++20 Worker-Kill Auto-Recovery (`daemon_supervisor_loop.hpp/.cpp`, `test_worker_kill_recovery.cpp`, `CMakeLists.txt`)**:
  - Added `DaemonSupervisorLoop` wrapping `ProcessSupervisor`, `CrashTracker`, and `GenerationFencedControlState` to detect unexpected child worker kills (`TerminateProcess` / `SIGKILL`), bump `generation_id`, rotate stdin `LaunchToken`, and auto-respawn while respecting crash-loop quarantine.
  - `gpumesh_test_worker_kill_recovery`: **PASS** (`5.41s`, live child `TerminateProcess` -> auto-respawn with new PID, `generation_id` 1->2, `crash_count == 1`, fresh `LaunchToken`, clean `stop()`).
  - C++20 CMake (`-Wall -Wextra -Wpedantic`) + Fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **16/16 PASSED** (`8.34s`).
- **Java 25 `v2-M2` Node Drain, Cert Rotation & Link Probe Matrix (`NodeManager.java`, `PipelineLifecycleManager.java`, `CoordinatorHttpServer.java`, `V2M2DrainAndProbeTest.java`)**:
  - Added `POST /api/v1/nodes/{id}/drain` (transitions node and active pipelines using it to `DRAINING`, blocking new `AllocateSession` calls), `POST /api/v1/nodes/{id}/rotate` (issues new CA cert, revokes previous serial in `NodeEnrollmentService`, updates `NodeManager`), and `POST /api/v1/nodes/{id}/probes` + `GET /api/v1/cluster/links` (`LinkProbeMetric` peer RTT/bandwidth/loss tracking).
  - Java 25 (`-Xlint:all -Werror`): **13/13 suites, 80/80 PASSED** (`V2M2DrainAndProbeTest` **4/4**, `V2ControlPlaneSelfTest` **8/8**, `V2InvariantSelfTest` **5/5**, `V2PipelineLifecycleTest` **5/5**).
- **Python Checks**: `validate_specs.py` **5/5 PASS**, `test_artifact_auth.py` **4/4 PASS**, `test_artifact_range_cache.py` **7/7 PASS**.
- **Next slice (`v2-M2`):** Wire `MtlsSocket` + `GPMS` v2 (`entry_count = 1`) + `security.mode = gpma | mtls` into `WorkerNode` / `gpumesh_mock_worker` for multi-worker mTLS ring inference & generation fencing, and add mTLS Artifact Server (`artifact_server.py`) client/server verification; wire Spring Boot + PostgreSQL Flyway persistence when `protoc`/`psql` are available.

### 2026-12-23 — v2-M1 Slice 5: Daemon HTTP/TLS Enrollment, v2 Session/Cluster APIs & Desktop Catalog/History UI
- **C++20 Worker Daemon Enrollment (`daemon_enrollment.hpp/.cpp`, `worker_daemon_main.cpp`, `test_daemon_enrollment.cpp`, `CMakeLists.txt`)**:
  - Added zero-external-dependency HTTP/1.1 + TLS 1.3 (`TLS1_3_VERSION`) bootstrap enrollment client (`enroll_with_coordinator`, `parse_join_file_json`, `load_join_file`) and `gpumesh-worker-daemon enroll` CLI (`--join-file`, `--coordinator`, `--token`, `--ca-pin`, `--node-name`, `--platform`, `--identity-dir`, `--tls`).
  - Generates local ECDSA P-256 keypair + PKCS#10 CSR via `generate_ecdsa_p256_csr`, verifies TLS peer/root and returned `caCertificatePem` against `verify_ca_pin` before trusting or writing anything to disk, and saves `node.key.pem`, `node.crt.pem`, `ca.crt.pem` via `save_identity_files`.
  - `gpumesh_test_daemon_enrollment`: **PASS** (`0.08s`, 5/5 checks including real OpenSSL CA CSR signing, CA pin mismatch rejection, HTTP 401/403 propagation, and TLS 1.3 pre-token pinning). Fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **14/14 PASSED** (`1.01s`).
- **Java 25 v2 Session/Cluster APIs, TokenCommit Wiring & Invariants (`CoordinatorHttpServer.java`, `V2ControlPlaneSelfTest.java`, `V2InvariantSelfTest.java`)**:
  - Wired `POST /api/v1/sessions`, `DELETE /api/v1/sessions/{id}`, and `GET /api/v1/cluster/{status,topology,metrics,capabilities}` (§16.2).
  - Connected `POST /api/v1/sessions/{id}/messages` (`409` concurrent active turn guard, `Idempotency-Key` replay) through `JobOrchestrator` + `TokenCommitManager` (`onTokenEvent`, `releaseToken`, `completeTurn`) to `GET /api/v1/sessions/{id}/stream` (`id: <sessionId>:<tokenIndex>`, `event: token`, `event: complete`, `Last-Event-ID` replay, `RESUME_GAP` reset).
  - Java 25 (`-Xlint:all -Werror`): **12/12 suites, 76/76 PASSED** (`V2ControlPlaneSelfTest` **8/8**, `V2InvariantSelfTest` **5/5**, `V2PipelineLifecycleTest` **5/5**, `SchedulerOptimizationTest` **7/7** at `136,149 plans/sec`).
- **Desktop v2 Model Catalog & Multi-Turn Chat History UI (`CoordinatorClient.cs`, `PromptWorkspaceViewModel.cs`, `App.xaml.cs`, `MainWindow.xaml/.cs`, `GPUmesh.App.Tests`)**:
  - Exposed `GetModelsAsync` on `ICoordinatorClient` and wired `AvailableModels`, `SelectedModel`, `RefreshModelsCommand`, `Conversations`, `ActiveConversation`, `ActiveMessages`, `LoadConversationsCommand`, `NewConversationCommand`, `SelectConversation`, and `DeleteConversationAsync` into `PromptWorkspaceViewModel` + `JsonChatHistoryStore` (`%LOCALAPPDATA%\GPUmesh\chats`) + WinUI 3 sidebar/model selector without client-side tokenization (ADR-013/029).
  - `.NET 10`: `GPUmesh.Contracts.Tests` **16/16**, `GPUmesh.Modules.Tests` **16/16**, `GPUmesh.App.Tests` **16/16 PASSED** (**48/48 PASS**); `GPUmesh.App.WinUI` (`Release`, `win-x64`) **0 Warning(s), 0 Error(s)**.
- **Python Checks**: `validate_specs.py` **5/5 PASS**, `test_artifact_range_cache.py` **7/7 PASS**, `test_artifact_auth.py` **4/4 PASS**.
- **Next slice (`v2-M1` exit / `v2-M2`):** Connect `gpumesh-worker-daemon` worker-kill auto-recovery & mTLS control/UDS loop end-to-end with `gpumesh_mock_worker`, or (when `protoc`/`psql` are available) wire Spring Boot + PostgreSQL Flyway persistence & mTLS gRPC transport.

### 2026-12-23 — v2-M1 Slice 4: Pipeline Generation Lifecycle & Fencing + C++ Daemon Enroll/Control
- **Java 25 Pipeline Lifecycle & Generation Fencing (`PipelineLifecycleManager.java`, `V2PipelineLifecycleTest.java`)**:
  - Implemented `PLANNING -> LOADING -> ACTIVE -> DRAINING -> RELEASED` and `FAILED -> (generation + 1) -> LOADING` (§7.3) with `commandId` idempotency on `beginLoading`, exact-match generation fencing (`staleGenerationDrops()`), atomic two-phase `AllocateSession` (`PREPARE` across all stages -> `COMMIT` within 30s deadline, or `ABORT`), and `(sessionId, turnId, generation)` / `(sessionId, generation)` tombstones (§6.3 rule 3).
  - `V2PipelineLifecycleTest`: **5/5 PASSED**.
- **C++20 Daemon Enrollment & Control State (`daemon_control.hpp/.cpp`, `test_daemon_control.cpp`, `CMakeLists.txt`)**:
  - Implemented `parse_join_json`, `prepare_enrollment` (SPIFFE SAN URI + ECDSA P-256 CSR via `node_identity.hpp`), and `GenerationFencedControlState` (monotonic generation enforcement, `stale_generation_drops()`, bounded FIFO `command_id` idempotency).
  - `gpumesh_test_daemon_control`: **PASS** (`0` warnings under `-Wall -Wextra -Wpedantic`). C++20 fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **13/13 PASSED** (`1.14s`).
- **Full Verification**:
  - Java 25 (`-Xlint:all -Werror`): **10/10 suites, 66/66 PASSED** (incl. `V2PipelineLifecycleTest` **5/5**).
  - Python: `validate_specs.py` **5/5 PASS**, `test_artifact_range_cache.py` **7/7 PASS**, `test_artifact_auth.py` **4/4 PASS**.

### 2026-12-23 — v2-M1 Slice 3: HTTP Enrollment/Commit/SSE Replay Wiring & Desktop v2 Catalog + Chat History
- **Control-Plane v2 HTTP Integration (`CoordinatorHttpServer.java`, `V2ControlPlaneSelfTest.java`)**:
  - Wired `ClusterCertificateAuthority`, `NodeEnrollmentService`, and `TokenCommitManager` into `CoordinatorHttpServer`:
    - `POST /api/v1/nodes/enrollment-tokens` mints single-use tokens + `caFingerprintSha256` via `NodeEnrollmentService`; `POST /api/v1/nodes/enroll` verifies token/CSR, registers node in `NodeManager`, and returns `{nodeId, certificatePem, caCertificatePem, serial, expiresAtUtc}`; `POST /api/v1/nodes/{id}/revoke` revokes in both `NodeManager` and `NodeEnrollmentService`.
    - `POST /api/v1/sessions/{id}/messages` enforces `Idempotency-Key` (`400` missing, `202 {turnId}` + idempotent replay) and `GET /api/v1/sessions/{id}/stream` supports `Last-Event-ID: <sessionId>:N` replay / `RESUME_GAP` `event: reset`.
  - Java 25 (`-Xlint:all -Werror`): **10/10 suites, 64/64 PASSED** (`V2ControlPlaneSelfTest` **6/6**).
- **Desktop v2 Model Catalog & Chat History (`ControlPlaneModels.cs`, `CoordinatorClient.cs`, `ChatHistoryStore.cs`, `GPUmesh.Contracts.Tests`, `GPUmesh.Modules.Tests`)**:
  - Added `ModelCatalogDto`, `ModelListResponse`, and `CoordinatorClient.GetModelsAsync` (`GET api/v1/models` with Bearer auth).
  - Added `IChatHistoryStore` + atomic `JsonChatHistoryStore` (ADR-029 persistent multi-turn thread history with path-traversal protection and newest-first sorting).
  - `.NET 10`: `GPUmesh.Contracts.Tests` **16/16**, `GPUmesh.Modules.Tests` **16/16**, `GPUmesh.App.Tests` **14/14 PASSED** (**46/46 PASS**).
- **C++20 & Python**: Fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`) **12/12 PASS** (`0.93s`); `validate_specs.py` **5/5 PASS**, `test_artifact_range_cache.py` **7/7 PASS**, `test_artifact_auth.py` **4/4 PASS**.

### 2026-12-23 — v2-M1 Slice 2: Cluster CA, TLS 1.3 mTLS Identity & Three-Stage Token Commit Lifecycle
- **Cluster CA, Enrollment & TLS 1.3 mTLS (`ClusterCertificateAuthority.java`, `NodeEnrollmentService.java`, `ClusterIdentityTest.java`)**:
  - Pure JDK 25 ECDSA P-256 (`SHA256withECDSA`) Root CA + minimal DER/ASN.1 PKCS#10 CSR parser/verifier (proof-of-possession) + X.509 v3 certificate signer issuing 7-day node certs (`spiffe://gpumesh/<clusterId>/node/<nodeId>` SAN URI, `KeyUsage`, `ExtendedKeyUsage`).
  - `NodeEnrollmentService` provides 32-byte CSPRNG single-use enrollment tokens (stored only as SHA-256 hex hashes, 15-min TTL), pinned CA SHA-256 verification, rate-limited failed attempts, certificate renewal (`renewCertificate`), and serial/node revocation (`RevocationCheckingTrustManager` in `TLSv1.3` mTLS `SSLContext`).
  - `ClusterIdentityTest`: **5/5 PASSED** (including live loopback TLS 1.3 mTLS handshake, SPIFFE SAN extraction, and post-revocation handshake failure).
- **Three-Stage Token Commit Lifecycle & SSE Replay (`TokenCommitManager.java`, `TokenCommitLifecycleTest.java`)**:
  - Implemented `SAMPLED -> COMMITTED -> PERSISTED` (§15.1–§15.2): monotonic per-session `token_index`, 1024-block `tokenIndexReserved` watermark (`>= 256` ahead), generation/`turnId` fencing (`staleDropCount`), duplicate re-ack + mismatch detection, gap `RESET_STREAM_REQUIRED`, string-stop lookahead hold & `rollbackUnreleased` (and automatic unreleased rollback on `startTurn` so `lastReleased + 1` is always reused), bounded idempotent 32-token batch flushing with `PersistenceBackpressureException`, and `Last-Event-ID: <session_id>:N` replay / `RESUME_GAP`.
  - `TokenCommitLifecycleTest`: **5/5 PASSED** (after fixing `TokenCommitManager.startTurn` to roll back unreleased lookahead tokens from a prior turn).
- **Full Verification**:
  - Java 25 (`-Xlint:all -Werror`): **10/10 suites, 62/62 PASSED** (`ControlPlaneSelfTest` 14/14, `HttpControlPlaneSelfTest` 9/9, `TokenizerControlPlaneTest` 3/3, `RemoteWorkerSecurityTest` 7/7, `SchedulerOptimizationTest` 7/7 at `160,074 plans/sec`, `EndToEndCoordinatorMockTest` 3/3, `SessionRecoveryControlPlaneTest` 5/5, `V2ControlPlaneSelfTest` 4/4, `ClusterIdentityTest` 5/5, `TokenCommitLifecycleTest` 5/5).
  - C++20 fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **12/12 PASSED** (`1.67s`).
  - Python: `validate_specs.py` **5/5 PASS**; `test_artifact_range_cache.py` + `test_artifact_auth.py` **11/11 PASS**.
- **Next slice (`v2-M1` completion / `v2-M2`):** Wire `ClusterCertificateAuthority`, `NodeEnrollmentService`, `NodeManager`, and `TokenCommitManager` into the unified Spring Boot + mTLS gRPC server (`-Pspring-boot` + `protoc` + PostgreSQL Flyway `V1`/`V2`), and connect `gpumesh-worker-daemon` enrollment/control client.

### 2026-12-23 — v2-M1 Slice 1: C++20 Worker Daemon + Local IPC & Java v2 Node/Model Catalog
- **C++20 `gpumesh-worker-daemon` & Local IPC (`compute-engine/daemon/`, `tests/unit/test_worker_daemon.cpp`, `CMakeLists.txt`)**:
  - Added `gpumesh_daemon_lib` and `gpumesh-worker-daemon` (`worker_daemon.hpp/.cpp`, `main.cpp`) implementing `IpcMessageType` (`HELLO=1`..`HEALTH=13`), 6-byte LE framed `LocalWorkerIpc` / `LocalWorkerIpcClient` over `AF_UNIX` with 256-bit launch-token `constant_time_equal` auth (reusing `peer_auth.hpp` and `wire_protocol.hpp` helpers), and `CrashSupervisor` (5-crash/5-min quarantine, `1,2,4,8,16,30s` backoff, 15s Coordinator lease self-fencing, 60s GPU / 300s CPU hang detection).
  - `gpumesh_test_worker_daemon`: **PASS** in sandbox (framing + `CrashSupervisor` + launch-token auth) and **PASS** on host (`BypassSandbox: true`, full `AF_UNIX` round-trip). C++20 fast CTest (`-E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds"`): **12/12 PASSED** (`0.95s`).
- **Java 25 v2 Model Catalog & Node Manager (`ModelCatalogRegistry.java`, `NodeManager.java`, `CoordinatorHttpServer.java`, `V2ControlPlaneSelfTest.java`)**:
  - Added thread-safe `ModelCatalogRegistry` (`GET /api/v1/models`, `POST /api/v1/models`, `GET /api/v1/models/{id}`).
  - Added `NodeManager` (single writer of `OFFLINE`, `READY`, `UNHEALTHY`, `DRAINING`), single-use SHA-256 enrollment tokens (`POST /api/v1/nodes/enrollment-tokens`), 6s `UNHEALTHY` / 30s `OFFLINE` sweep, 3-heartbeat anti-flapping recovery, and admin endpoints (`GET /api/v1/nodes`, `GET /api/v1/nodes/{id}`, `POST /api/v1/nodes/{id}/drain` `202`, `/resume`, `/revoke`).
  - Java 25 (`-Xlint:all -Werror`): **7/7 suites, 49/49 PASSED** (`ControlPlaneSelfTest` 14/14, `HttpControlPlaneSelfTest` 9/9, `RemoteWorkerSecurityTest` 7/7, `SchedulerOptimizationTest` 7/7, `EndToEndCoordinatorMockTest` 3/3, `SessionRecoveryControlPlaneTest` 5/5, `V2ControlPlaneSelfTest` 4/4).
- **Spec & Python Integration**: `validate_specs.py` **5/5 PASS**, `test_artifact_range_cache.py` **7/7 PASS**, `test_artifact_auth.py` **4/4 PASS**.

### 2026-12-23 — v2.1 Freeze Checklist (§22.1), `GPMS` v2 Wire Codec, Windows UDS Qualification & v2-M1 Proto/SQL
- **GPMS v2 Wire Protocol & Windows `AF_UNIX` UDS (`wire_protocol_v2.hpp`, `test_wire_v2.cpp`, `test_win_uds.cpp`, `CMakeLists.txt`)**:
  - Implemented §12 64-byte `FrameHeaderV2` + 64-byte `BatchEntryV2` little-endian codec, pre-allocation validation (`body_len <= 64 MiB`, 64-byte payload alignment, bounds & non-overlap checks, `TOKEN_ID`/`ACTIVATIONS` length checks), and `detect_gpms_version` (v1 54B vs v2 64B).
  - Qualified Windows `AF_UNIX` stream sockets (`<afunix.h>` + Winsock2, 256-bit launch token + bidirectional IPC) on the host (`gpumesh_test_win_uds` **PASS** in `0.02s`; note AppContainer sandbox returns `WSAEACCES 10013` on `bind()`).
  - C++20 fast CTest: **11/12 PASSED** inside sandbox + **1/1 PASSED** (`gpumesh_test_win_uds`) on host (**12/12 PASS**).
- **v2.1 Freeze Checklist Report (`docs/architecture/V2_FREEZE_REPORT.md`)**:
  - Verified pinned `llama.cpp` commit `892a853fd86852ea26e14c68d1202954b8b4b12d` (`llama_get_memory`, `llama_memory_seq_rm`, `n_seq_max`, `llama_batch_ext`; documented `llama.h:1122` `get_embeddings`/`get_logits` TODO for `llama_batch_ext`), `pom.xml` (`spring-boot 3.5.16`, `grpc 1.86.0`, `protobuf 4.37.0`), and live benchmarks (`TOKEN_ID` RTT p50 `42.8 us` / p95 `66.8 us` / p99 `85.5 us`, 64 KiB `ACTIVATION_DATA` `1,940.57 MB/s`, `TensorBufferPool` `99.5%` hit rate).
- **v2-M1 Proto & Flyway Schema (`gpumesh_v2_control.proto`, `V2__v2_nodes_pipelines_sessions.sql`)**:
  - Added `gpumesh.control.v2` protobuf contract (`NodeEnrollment`, `NodeControl`, `LocalWorker`) and additive Flyway PostgreSQL migration for §17 tables (`nodes`, `node_state_transitions`, `node_certificates`, `enrollment_tokens`, `pipelines`, `pipeline_stages`, `sessions`, `session_turns`, `session_token_batches`, `DROP TABLE IF EXISTS node_heartbeats`).
- **Java 25 (`-Xlint:all -Werror`) & Python Checks**:
  - Java suites: `ControlPlaneSelfTest` **14/14**, `HttpControlPlaneSelfTest` **9/9**, `RemoteWorkerSecurityTest` **7/7**, `SchedulerOptimizationTest` **7/7** (`119,515 plans/sec`), `EndToEndCoordinatorMockTest` **3/3**, `SessionRecoveryControlPlaneTest` **5/5** (**45/45 PASS**).
  - `validate_specs.py`: **5/5 PASS**; `test_artifact_range_cache.py`: **7/7 PASS**; `test_artifact_auth.py`: **4/4 PASS**.

### 2026-12-23 — Responsive WinUI 3 Redesign, Full Settings Menu & v2 Architecture Reference
- **Responsive WinUI 3 Desktop UI (`MainWindow.xaml`, `MainWindow.xaml.cs`)**:
  - Replaced non-firing `Window`-grid `VisualStateManager` triggers with a deterministic `Root.SizeChanged` responsive handler (`ApplyResponsiveLayout`) across `Wide` (`>= 980px`), `Medium` (`660–979px`), and `Compact` (`< 660px`) tiers: collapsible `SplitView` overlay drawer + hamburger toggle (`NavToggleButton`), adaptive `Model & sampling` (`5 -> 2 -> 1` cols), Cluster Monitor KPIs/buttons (`3 -> 1` cols), and Settings grids (`2/3 -> 1` cols).
  - Fixed WinUI 3 horizontal overflow by constraining all outer `ScrollViewer`s (`HorizontalScrollMode="Disabled"`, `HorizontalScrollBarVisibility="Disabled"`), removing fixed `MaxWidth` on `ScrollViewer` child `StackPanel`s, and adding `Padding="0,0,16,12"` for the vertical overlay scrollbar gutter.
- **Complete Settings Menu & Runtime Config (`LocalSettingsStore.cs`, `CoordinatorClient.cs`, `SettingsViewModel.cs`, `PromptWorkspaceViewModel.cs`, `App.xaml.cs`)**:
  - Expanded `DesktopSettings` with `DefaultTopP`, `DefaultTopK`, `DefaultStopSequences`, `BearerToken`, `WorkerId`, `WorkerP2pPort`, `WorkerMaxConcurrentSessions`, `AutoStartWorkerAgent`, and `AutoStartTelemetry`, plus `Normalize()` for backward-compatible `settings.json` loading and `ResetDefaultsCommand`.
  - Added `CoordinatorClient.UpdateBearerToken(...)` (`Authorization: Bearer` on REST/SSE), `PromptWorkspaceViewModel.ApplyDefaults(...)` for TopP/TopK/StopSequences, and startup auto-start hooks in `App.xaml.cs`.
  - `.NET 10` (`--no-restore --disable-build-servers -m:1 -p:UseSharedCompilation=false`): `GPUmesh.Contracts.Tests` **15/15**, `GPUmesh.Modules.Tests` **15/15**, `GPUmesh.App.Tests` **14/14 PASSED**; `GPUmesh.App.WinUI` (`Release`, `win-x64` scratch `OutDir`) **0 Warning(s), 0 Error(s)**.
- **v2 Architecture Reference (`docs/architecture/ARCHITECTURE_v2-draft.md`)**:
  - Captured v1.2-frozen implementation baseline, field-discovered gaps (remote worker dispatch vs `LocalWorkerPipeline`, native TLS/Wi-Fi security, dual Java server/Spring Boot consolidation, multi-arch/GPU/batching), and proposed v2 architecture & ADRs (`ADR-023+`) for designing GPUmesh v2.

### 2026-12-23 — ADR-010 Control-Plane Recovery, Chat Template Sidecar, Live Desktop URL & WinUI Polish
- **ADR-010 Control-Plane Session Recovery (`JobOrchestrator`, `LocalWorkerPipeline`, `CoordinatorHttpServer`, `SessionRecoveryControlPlaneTest`)**:
  - Updated `JobOrchestrator` session state machine to match `docs/api/PROTOCOLS.md` (`WORKER_LOST -> RECOVERY_REQUIRED -> ALLOCATING -> PREFILLING`, and `RECOVERY_REQUIRED -> EXPIRED` when recovery attempts or healthy VRAM capacity are exhausted), retaining `committedTokenIds`, `recoveryCount` (surfaced in `ExecutionSummary.recoveryCount`), `ModelRequirements`, and keeping active SSE subscribers open across recovery.
  - Added `JobOrchestrator.reportWorkerFailure(workerId, reason)` and `JobDispatch.sequencePosOffset` so recovery re-plans on healthy `AVAILABLE` workers (potentially with different layer boundaries) using `promptTokens + committedTokenIds` and remaining `maxTokens`.
  - Updated `LocalWorkerPipeline` to track `sequencePosOffset` and per-process worker IDs, guard against stale stdout after failure/cancellation, and route premature worker exits to `orchestrator.reportWorkerFailure(...)`.
  - Added `POST /api/v1/workers/{workerId}/failure` and `GET /api/v1/sessions/{sessionId}` in `CoordinatorHttpServer` (with `recoveryCount` included in session summary JSON).
  - `SessionRecoveryControlPlaneTest`: **5/5 PASSED** (mock dispatcher + SSE unbroken stream, exhausted VRAM -> `EXPIRED`, max recovery attempts -> `EXPIRED`, HTTP endpoints, and live C++ `gpumesh_mock_worker.exe` mid-decode process kill recovery).
- **Coordinator-Owned Chat Templates & Sidecar Hardening (`tokenizer_sidecar_main.cpp`, `TokenizerService`, `SidecarTokenizerService`, `JobOrchestrator`, `TokenizerControlPlaneTest`)**:
  - Added `op == "chat"` (`llama_model_chat_template` + `llama_chat_apply_template`) and embedded-NUL guard in `tokenizer_sidecar_main.cpp`, `parse_special` support, `TokenizerService.tokenizePrompt(...)`, `ReentrantLock` + `AtomicBoolean` close handling in `SidecarTokenizerService`, and `-Dgpumesh.sidecar.exe=...` test override in `TokenizerControlPlaneTest`.
  - Note: `backend/gpumesh-server/native-tokenizer/build/gpumesh_tokenizer_sidecar.exe` was file-locked by a running external process on the host (`ld.exe: Permission denied`), so the updated C++ sidecar was built cleanly in an isolated scratch build dir and verified with `TokenizerControlPlaneTest`: **3/3 PASSED** (including live sidecar chat-template & NUL fallback). Re-run `cmake --build backend\gpumesh-server\native-tokenizer\build -j 4` once the external process exits to refresh the in-tree binary.
- **Desktop Chat UI Polish & Live URL Reconfiguration (`MainWindow.xaml/.cs`, `PromptWorkspaceViewModel`, `SettingsViewModel`, `CoordinatorClient`, `HttpWorkerAgentClient`, `App.xaml.cs`)**:
  - Applied dark chat-style WinUI 3 UI with `SubmittedPrompt` / `HasSubmittedPrompt`, auto-scrolling transcript, and custom title-bar drag region (`ExtendsContentIntoTitleBar = true`, `SetTitleBar(TitleBarDragRegion)`).
  - Added thread-safe runtime `UpdateBaseAddress(Uri)` on `CoordinatorClient` and `HttpWorkerAgentClient`, `CoordinatorClient.GetSessionAsync`, `SettingsViewModel` URI validation, and live endpoint updating in `App.xaml.cs` when settings are saved/loaded.
  - `.NET 10` (`--no-restore --disable-build-servers -m:1 -p:UseSharedCompilation=false`, `TreatWarningsAsErrors`): `GPUmesh.Contracts.Tests` **15/15**, `GPUmesh.Modules.Tests` **15/15**, `GPUmesh.App.Tests` **13/13 PASSED**; `GPUmesh.App.WinUI` build **0 Warning(s), 0 Error(s)**.
- **Java 25 (`-Xlint:all -Werror`), C++20, & Python Checks**:
  - Java suites: `ControlPlaneSelfTest` **14/14**, `HttpControlPlaneSelfTest` **9/9**, `TokenizerControlPlaneTest` **3/3** (against fresh scratch sidecar build), `RemoteWorkerSecurityTest` **7/7**, `SchedulerOptimizationTest` **7/7** (`128,943 plans/sec`), `EndToEndCoordinatorMockTest` **3/3**, `SessionRecoveryControlPlaneTest` **5/5** (**48/48 total**).
  - C++20 fast CTest: **10/10 PASSED** (`0.89s`).
  - `validate_specs.py`: **5/5 PASS**; `test_artifact_range_cache.py`: **7/7 PASSED**; `test_artifact_auth.py`: **4/4 PASSED**.

### 2026-12-22 — Automated Mock E2E Test, SSE Replay & Cluster Monitor Sessions
- **Automated E2E test (`EndToEndCoordinatorMockTest`)**: starts `CoordinatorMain` as a child JVM (`--mode mock --port 0 --workers 4`), verifies health and 4 workers, submits a raw prompt job, consumes SSE UTF-8 chunks, and checks the `COMPLETED`/`MAX_TOKENS` summary and session list. Java suites now pass 6/6 (`14/14`, `9/9`, `3/3`, `7/7`, `7/7`, `3/3`).
- **Deterministic token stream replay (`JobOrchestrator`)**: emitted `TokenChunkPayload`s are retained per session and replayed to late SSE subscribers, so a fast mock job cannot finish before the desktop stream connects. Terminal sessions close the subscriber after replay.
- **Cluster Monitor sessions (`CoordinatorClient.GetSessionsAsync`, `ClusterMonitorViewModel`)**: refresh and telemetry polling now also load `GET /api/v1/sessions`, so the Sessions list follows the Coordinator instead of staying empty.
- **WinUI app checked live against mock Coordinator**: Prompt Workspace submitted “The capital of France is”, streamed the detokenized UTF-8 response, and reached `Completed`; Cluster Monitor showed `w-1..w-4` as `Available`/`mock`, listed the completed session, and appended telemetry events while the stream was running. `.NET` suites: `13/13`, `15/15`, `11/11`; WinUI build 0 warnings/0 errors.

### 2026-12-22 — End-to-End Coordinator, Live Worker Pipeline & Desktop SSE
- **Runnable Coordinator (`com.gpumesh.CoordinatorMain`)**: starts `CoordinatorHttpServer` (REST + SSE), owns prompt tokenization through `SidecarTokenizerService` (byte fallback only for mock mode when the sidecar/model is missing), registers logical workers sized so `PipelineScheduler` picks the requested stage count, and installs `LocalWorkerPipeline` as the `JobOrchestrator` job dispatcher. Supports `--mode mock|llama`, `--workers`, `--total-layers`, `--threads`, `--model`, `--sidecar`, `--bearer-token`, `--manifest-key`.
- **Worker dispatch chain**: `JobOrchestrator` now exposes `JobDispatcher`/`JobDispatch`, `failSession`, model size defaults, and dispatches after scheduling. `LocalWorkerPipeline` starts one C++ worker process per planned stage (`FIRST → MIDDLE* → LAST` or `SINGLE`), passes prompt tokens to FIRST/SINGLE, parses `TOKEN`/`DONE` stdout lines into `TokenEvent`s (Coordinator detokenizes and enforces `stopSequences`), and kills processes on cancel/failure. Adds MinGW runtime PATH for workers and waits for process exit before reporting lost workers.
- **Live llama.cpp worker (`compute-engine/worker/src/llama_worker_main.cpp`)**: new `gpumesh_llama_worker.exe` target (built with `-DGPUMESH_ENABLE_LLAMA_CPP=ON`) running `LlamaCppBackend` + `WorkerNode` with the same stdout line protocol as the mock worker.
- **Desktop transport fix**: `CoordinatorClient.StreamTokensAsync` now consumes the server's SSE endpoint (`GET /api/v1/sessions/{id}/stream`) instead of a non-existent WebSocket path; contract test `CoordinatorStreamTokensConsumesSse` added (`GPUmesh.Contracts.Tests` **13/13**).
- **Tokenizer sidecar PATH fix**: `SidecarTokenizerService` prepends `C:\msys64\ucrt64\bin` (when present) to the child PATH, so `TokenizerControlPlaneTest` live sidecar passes without manual PATH setup.
- **Verified**: all five Java self-tests pass (40/40), C++ build + fast CTest pass, `.NET` suites `13/13`, `15/15`, `11/11`, WinUI 3 build 0 warnings/0 errors, and end-to-end mock + live llama.cpp runs from HTTP job submit to streamed UTF-8 output.

### 2026-12-23 — WinUI 3 Native Build & Spring Boot/Flyway Profile Ready
- **WinUI 3 Native Desktop App (`apps/desktop/GPUmesh.App.WinUI/`)**:
  - Discovered `Microsoft.WindowsAppSDK 2.7.2` and `Microsoft.Windows.SDK.BuildTools 10.0.26100.4654` already cached locally in `~/.nuget/packages`.
  - Created unpackaged `win-x64` WinUI 3 executable (`net10.0-windows10.0.19041.0`, `UseWinUI=true`, `WindowsPackageType=None`, `TreatWarningsAsErrors=true`) wiring `JsonFileSettingsStore`, `CoordinatorClient`, `SessionStreamController`, `WorkerAgentSupervisor`, and all three MVVM ViewModels (`NumberBox` `double` adapters + strongly-typed `x:DataType` `ListView` templates).
  - Fixed `AsyncRelayCommand.RaiseCanExecuteChanged()` in `GPUmesh.App/ViewModels/RelayCommand.cs` to marshal back to captured `SynchronizationContext` (prevents WinUI 3 `RPC_E_WRONG_THREAD` exceptions).
  - Offline restore & build: **0 Warning(s), 0 Error(s)**; produced `GPUmesh.App.WinUI.exe`, `.pri`, `App.xbf`, `MainWindow.xbf`; `GPUmesh.App.Tests` **11/11 PASSED**.
- **Spring Boot / gRPC / Flyway Profile (`backend/gpumesh-server/`)**:
  - Added opt-in `-Pspring-boot` Maven profile (`activeByDefault=false`, keeping default build 100% zero-dep offline) pinning Spring Boot `3.5.16`, gRPC `1.86.0`, Protobuf `4.37.0`, `os-maven-plugin 1.7.1`, `protobuf-maven-plugin 0.6.1`, PostgreSQL, and Flyway (`flyway-core` + `flyway-database-postgresql`).
  - Added `src/main/resources/application.yml`, `src/main/resources/db/migration/V1__init_schema.sql` (verbatim copy of `infrastructure/database/schema.sql`), and `docker-compose.postgres.yml` (`postgres:17-alpine`).
  - `validate_specs.py`: **5/5 PASS**.
- **Remaining externally gated items**: `protoc` / online `mvn -Pspring-boot compile`, live PostgreSQL (`psql` or `docker compose -f backend/gpumesh-server/docker-compose.postgres.yml up -d`), and second physical PC on LAN (`docs/security/M6_REMOTE_WORKERS.md`).

### 2026-12-23 — Milestone 7 Optimization, Buffer Pooling, Resource-Aware Scheduling & Benchmarks
- **C++20 Transport & Buffer Pool (`compute-engine/`, `tests/performance/bench_pipeline_transport.cpp`)**:
  - Added `TcpSocket::set_socket_buffers` (`SO_RCVBUF`/`SO_SNDBUF`), zero-copy scatter-gather `send_frame_view` (`WSASend` on Windows, `sendmsg` on POSIX), and capacity-reusing `recv_frame_into` (existing `send_frame`/`recv_frame` delegate cleanly).
  - Added header-only thread-safe `gpumesh::TensorBufferPool` (`compute-engine/core/include/gpumesh/tensor_buffer_pool.hpp`) with best-fit RAII `PooledBuffer` handles and hit/miss/allocation/eviction counters.
  - Fast CTest: **10/10 PASSED** (`0.69s`, zero warnings).
- **Java 25 Resource-Aware Scheduling (`PipelineScheduler.java`, `SchedulerOptimizationTest.java`)**:
  - Added `SchedulingWeights`, `WorkerScore`, `scoreWorker`, `rankWorkers`, and `planWithMetrics` scoring workers by VRAM headroom, GPU/CPU idle %, session load, and network latency (keeping legacy `plan(...)` unchanged).
  - Java 25 (`-Xlint:all -Werror`): **40/40 PASSED** across all 5 suites (`14/14`, `9/9`, `3/3`, `7/7`, `7/7`); scheduler micro-benchmark: **125,062 plans/sec** (5,000 plans × 8 workers in 39.98 ms).
- **Benchmark Runner & Notes (`tests/performance/run_benchmarks.py`, `docs/architecture/M7_OPTIMIZATION_NOTES.md`)**:
  - `python tests/performance/run_benchmarks.py --include-specs` verified end-to-end: `TOKEN_ID` RTT **p50 41.3 us / p95 55.51 us / p99 65.62 us**; 64 KiB `ACTIVATION_DATA` **842.71 → 1,985.22 MB/s (2.36× speedup)**; `TensorBufferPool` **99.5% hit rate** (398 hits, 2 misses); `validate_specs.py` **5/5 PASS**.
- **Remaining externally gated items**: Spring Boot/gRPC + PostgreSQL/Flyway (`protoc`, `psql`), WinUI 3 native packaging (`WindowsAppSDK`), and live 2-PC LAN inference validation (second PC on LAN using `docs/security/M6_REMOTE_WORKERS.md`).

### 2026-12-23 — Milestone 6 Security, Authenticated P2P & Remote Worker Monitoring
- **C++20 P2P Mutual Auth (`compute-engine/synchronization/`, `compute-engine/worker/`)**:
  - Added zero-dependency RFC 2104 HMAC-SHA256, `constant_time_equal`, CSPRNG `generate_random_nonce()` (`BCryptGenRandom` on Windows), and `GPMA` mutual challenge-response handshake (`peer_auth.hpp/.cpp`).
  - Wired optional `WorkerNodeConfig::peer_auth_secret` into `WorkerNode` (100% backward compatible when empty).
  - Added `tests/unit/test_peer_auth.cpp` (RFC 4231 vectors, wrong/forged secret rejection, authenticated 4-worker P2P ring). Fast CTest: **9/9 PASSED** (0.61s).
- **Java 25 Control Plane Security (`backend/gpumesh-server/`)**:
  - Added `ControlPlaneAuth` (HMAC-SHA256 manifest sign/verify, constant-time bearer check, `AuthConfig`), optional bearer auth on `CoordinatorHttpServer` (keeping `GET /api/v1/health` open), `JobOrchestrator.sweepStaleWorkers` & `listSessions`, plus `POST /api/v1/workers/sweep-stale`, `GET /api/v1/sessions`, and `POST /api/v1/manifests/sign`.
  - Java 25 (`-Xlint:all -Werror`): `ControlPlaneSelfTest` **14/14**, `HttpControlPlaneSelfTest` **9/9**, `TokenizerControlPlaneTest` **3/3**, `RemoteWorkerSecurityTest` **7/7 PASSED**.
- **Artifact Auth & LAN Runbook (`infrastructure/scripts/`, `docs/security/`)**:
  - Added optional `--auth-token` (`401` + `WWW-Authenticate`) and `--manifest-hmac-key` (`X-GPUmesh-Manifest-HMAC` on `GET`/`HEAD`/`206`) to `artifact_server.py`.
  - Added `tests/integration/test_artifact_auth.py` (**4/4 PASSED**); `test_artifact_range_cache.py` (**7/7 PASSED**); `validate_specs.py` (**5/5 PASSED**).
  - Added 2-PC LAN validation & firewall runbook (`docs/security/M6_REMOTE_WORKERS.md`).
- Next slice: Milestone 7 (TCP & buffer-reuse tuning, resource-aware scheduling, and performance benchmarks) — or live 2-PC LAN validation when a second PC is available.

### 2026-12-22 — Milestone 4 Complete & Milestone 5 Tokenizer Sidecar + Desktop Agent/App
- **C++20 / Live `llama.cpp` Recovery (`tests/simulation/test_llama_cpp_recovery.cpp`)**:
  - Validated live ADR-010 session recovery across real `WorkerNode` P2P TCP pipelines on `Llama-3.2-1B-Instruct-Q4_K_M.gguf`: `pipe-v1` (`FIRST 0..3 → MIDDLE 4..7 → MIDDLE 8..11 → LAST 12..15`) emitted 2 tokens (`12366 13`) before simulated mid-decode failure on `w3`; `SessionCoordinator` transitioned `RECOVERY_REQUIRED` → `ALLOCATING` (`begin_recovery`) onto `pipe-v2` with different layer boundaries (`FIRST 0..4 → MIDDLE 5..10 → LAST 11..15`), replayed `prompt + committed_tokens`, and resumed decode to exact token-for-token parity (`12366 13 578 6864 315 9822`, `" Paris. The capital of France"`) with `SINGLE`.
  - Fixed `SyntheticGgufShardLoader::should_select_tensor()` (`compute-engine/adapters/llama-cpp/src/synthetic_gguf_loader.cpp`) to include global RoPE scaling tensor `rope_freqs.weight` (`layer == -1`) in all shard roles (`FIRST`/`MIDDLE`/`LAST`/`SINGLE`), eliminating `pos >= 1` logit divergence; added regression check in `tests/unit/test_synthetic_gguf_loader.cpp`.
  - CTest: **10/10 PASSED** (`gpumesh_test_llama_cpp_live` 165.30s, `gpumesh_test_llama_cpp_recovery` 288.63s; 8/8 fast suite 0.81s).
- **Control Plane & Tokenizer Sidecar (`backend/gpumesh-server/`)**:
  - Built C++20 `gpumesh_tokenizer_sidecar.exe` (`backend/gpumesh-server/native-tokenizer/`) linking `llama.cpp` (`vocab_only = true`) with newline-delimited JSON ops (`ping`, `tokenize`, `detokenize`).
  - Added `TokenizerService` + `SidecarTokenizerService` (`com.gpumesh.tokenizer`) and wired optional `TokenizerService` into `JobOrchestrator` for prompt token counting, `tokenId → UTF-8` detokenization, and Coordinator-side `StopConfig.stopSequences` trimming/completion (ADR-013/022).
  - Java 25 (`-Xlint:all -Werror`): `ControlPlaneSelfTest` **14/14**, `HttpControlPlaneSelfTest` **9/9**, `TokenizerControlPlaneTest` **3/3 PASSED**.
- **Desktop (`apps/desktop/GPUmesh.Agent/`, `apps/desktop/GPUmesh.App/`)**:
  - Implemented `WorkerAgentSupervisor` (hardware probe, bearer token auth, registration/heartbeat loop, manifest HMAC verification) and MVVM ViewModels (`PromptWorkspaceViewModel`, `ClusterMonitorViewModel`, `SettingsViewModel`) + WinUI 3 `MainWindow.xaml` shell (`#if GPUMESH_WINUI` guarded for offline `.NET 10` builds).
  - `.NET 10` (`TreatWarningsAsErrors`): `GPUmesh.Contracts.Tests` **12/12**, `GPUmesh.Modules.Tests` **15/15**, `GPUmesh.App.Tests` **11/11 PASSED**.
- **Spec Validator** (`validate_specs.py`): **5/5 PASS**.
- Next slice: Milestone 5 Spring Boot/PostgreSQL/WinUI packaging (when `protoc`/`psql`/WindowsAppSDK are available) or Milestone 6 remote worker TLS/HMAC P2P authentication & remote HTTP Range artifact sync.

### 2026-12-22 — Live llama.cpp Fork Wiring & Real Llama 3.2 1B Inference
- Downloaded `models/test-models/Llama-3.2-1B-Instruct-Q4_K_M.gguf` (Q4_K_M, 807,694,464 bytes, 16 layers) from `bartowski/Llama-3.2-1B-Instruct-GGUF`.
- Applied the M4 fork patch to the pinned `llama.cpp` clone (`third_party/patches/llama.cpp/0001-gpumesh-m4-partial-shard.patch`): forced causal attention on `FIRST`/`MIDDLE` shards, shard-final `inp_out_ids` via `gpumesh.shard_end_layer`, optional `token_embd`/`output_norm`/`output` tensors, hidden-state output on intermediate shards and raw hidden-state input on `MIDDLE`/`LAST` shards, custom `gpumesh.*` metadata loading.
- Extended `SyntheticGgufShardLoader` to copy the full source GGUF metadata (vocab, RoPE, attention hparams) and renumber tensors to local `blk.0..N-1` layer names; updated its unit test accordingly.
- Wired `LlamaCppBackend` (`llama_cpp_backend.cpp/.hpp`): live `initialize`, shard materialization + `llama_model_load_from_file`, KV cache + explicit `llama_set_causal_attn(ctx, true)`, `run_prefill`/`run_decode_step` over the new `llama_batch_ext` API (final-token-only logits on `LAST`/`SINGLE`), sampling + EOS/max-token stop checks, `evict_session`, plus `tokenize`/`detokenize` helpers.
- Added `tests/unit/test_llama_cpp_live.cpp` (built only with `GPUMESH_ENABLE_LLAMA_CPP=ON`): `SINGLE` greedy output on "The capital of France is" produced ` Paris. The capital of France is Paris`; the 4-shard pipeline `FIRST 0..3 → MIDDLE 4..7 → MIDDLE 8..11 → LAST 12..15` produced the same greedy tokens (`12366 13 578 6864`, i.e. ` Paris.`). CTest includes the live test (9 tests); CTest sets the MSYS2 UCRT64 DLL path for it on Windows.
- Next: live session-level failure recovery recomputation on real shards (item 2).

### 2026-12-22 — llama.cpp Setup (Pinned CPU Build + CMake Option)
- Cloned `llama.cpp` into `third_party/llama.cpp` (git-ignored), pinned commit `892a853fd86852ea26e14c68d1202954b8b4b12d` (2026-12-22).
- CPU-only static build (CMake 4.4.4, `MinGW Makefiles`, g++ 15.2.0, `BUILD_SHARED_LIBS=OFF`, `GGML_NATIVE=ON`, tests/tools/examples/server/common/app off): `libllama.a`, `ggml.a`, `ggml-cpu.a`, `ggml-base.a`.
- Added `GPUMESH_ENABLE_LLAMA_CPP` (default `OFF`) with `GPUMESH_LLAMA_CPP_DIR` and `GPUMESH_LLAMA_CPP_BUILD_DIR` in `compute-engine/CMakeLists.txt`. When `ON`, the adapter links the prebuilt static libs, adds `include/` and `ggml/include/`, and defines `GPUMESH_ENABLE_LLAMA_CPP=1`.
- Verified configure + build with `-DGPUMESH_ENABLE_LLAMA_CPP=ON`; CTest **8/8 PASSED** (0.76s). The hooks in `llama_cpp_backend.cpp` still return errors until the live integration is written.
- Next: download a Llama 3.x GGUF model file, then implement the adapter hooks and real-model parity validation.

### 2026-12-22 — M4/M5 Integration Slice (End-to-End Recovery Sim, HTTP Control Plane, Desktop Modules)
- Added and verified:
  - **C++20**: `ArtifactCacheManager` unit test + CPU-mock end-to-end orchestration/recovery simulation harness; CTest **8/8 PASSED** (0.75s).
  - **Java 25** (`-Xlint:all -Werror`): `CoordinatorHttpServer` REST/SSE server + `JobOrchestrator` (fixed static initializer order); `ControlPlaneSelfTest` **14/14 PASSED**, `HttpControlPlaneSelfTest` **9/9 PASSED**.
  - **.NET 10** (`TreatWarningsAsErrors`): `GPUmesh.Hardware` (nvidia-smi parser + hardware probe), `GPUmesh.Runtime` (`SessionStreamController`, `JsonFileSettingsStore`), `GPUmesh.Security` (SHA-256 integrity, HMAC manifest verifier, worker bearer tokens); `GPUmesh.Contracts.Tests` **12/12 PASSED**, `GPUmesh.Modules.Tests` **15/15 PASSED**.
  - **Spec Validator** (`validate_specs.py`): **5/5 PASS**.
- Note: `dotnet build` fails silently (`0 Error(s)`, exit 1) when run with a redirected `APPDATA` and a cleared NuGet config; the normal user environment builds and runs all .NET suites cleanly.
- Next scheduled slice: Spring Boot + Flyway/PostgreSQL integration (blocked on pinned deps + `psql`), WinUI 3 GUI views, or live `llama.cpp` clone/model integration.

### 2026-12-22 — Milestones 4 Prep & 5 Core Complete
- Built & verified across all 3 stacks with zero warnings:
  - **C++20** (`g++ 15.2.0` `-Wall -Wextra -Wpedantic`): CTest **6/6 PASSED** (0.44s).
  - **Java 25** (`JDK 25.0.5.1` `-Xlint:all -Werror`): `ControlPlaneSelfTest` **14/14 PASSED** (after adding `serialVersionUID` to `InsufficientVramException`).
  - **.NET 10** (`SDK 10.0.405` `TreatWarningsAsErrors`): `GPUmesh.Contracts.Tests` **12/12 PASSED**.
  - **Spec Validator** (`validate_specs.py`): **5/5 PASS**.
- Next scheduled slice: Build end-to-end coordinator-to-4-worker orchestration harness (Milestone 4/5 integration without requiring external downloads), C++ `ArtifactCacheManager` unit test, and `GPUmesh.Hardware` / `GPUmesh.Runtime` `.NET 10` contracts; or wire live `llama.cpp` once a clone/model path is provided.
