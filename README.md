# GPUmesh

GPUmesh runs Large Language Model inference across multiple GPUs/workers with layer-wise pipeline parallelism (`FIRST → MIDDLE* → LAST`, or `SINGLE`), continuous batching, paged KV allocation, and an mTLS-secured control/data plane.

**Current milestone:** **v2.1 release candidate** — local 4-stack implementation and verification complete, including the Spring Boot + mTLS gRPC + Flyway PostgreSQL runtime; hardware-only gates (2-PC LAN, CUDA/Vulkan GPU execution, external Mistral/Qwen2 GGUF parity) remain documented in `PROGRESS.md`.

## Architecture at a Glance

```text
WinUI 3 Desktop (apps/desktop/GPUmesh.App.WinUI)
  │ REST / SSE (raw prompt / UTF-8 chunks)
  ▼
Java 25 Coordinator (backend/gpumesh-server)
  ├─ HTTP/SSE control plane: sessions, messages, Last-Event-ID replay, topology, drain/resume/rotate
  ├─ mTLS NodeControl (--mtls-port): enrollment, heartbeats, pipeline commands, token acks
  └─ Native llama.cpp tokenizer sidecar (ADR-013: Coordinator owns tokenization)
  ▲
  │ GPMS v2 over mTLS / AF_UNIX worker IPC
  ▼
C++20 Workers & Daemon (compute-engine/)
  ├─ gpumesh-worker-daemon: enroll + local IPC supervisor + mTLS NodeControl client
  ├─ FIRST BatchScheduler + PagedKvAllocator + WorkerNode GPMS v2 ring
  └─ LlamaCppBackend / MockComputeBackend
  ▲
  │ HTTP Range over mTLS
  ▼
Artifact Server (infrastructure/scripts/artifact_server.py): GGUF + manifest.json
```

The frozen v1.2 architecture remains in `docs/architecture/ARCHITECTURE_v1.2-frozen.md`; v2.1 additions are in `docs/architecture/ARCHITECTURE_v2.1.md`. Do not edit `apps/web/gpumesh-web` (deferred per ADR-009).

## Repository Layout

| Path | Purpose |
| --- | --- |
| `compute-engine/` | C++20 runtime: batch scheduler, paged KV allocator, GPMS v2/mTLS transport, worker daemon, mock/llama.cpp backends |
| `backend/gpumesh-server/` | Java 25 control plane (`CoordinatorMain`, HTTP/SSE, mTLS NodeControl, enrollment/CA, token commit, lifecycle, placement/KV admission) + Spring Boot runtime (`-Pspring-boot`: REST/SSE, mTLS gRPC, Flyway PostgreSQL repositories) |
| `apps/desktop/` | .NET 10 desktop modules (`Network`, `App`, `Runtime`, `Agent`, `Hardware`, `Security`) + unpackaged WinUI 3 app |
| `infrastructure/scripts/` | `artifact_server.py`, `full_stack_mtls_smoke.py`, `run_v2_cluster.ps1/.sh`, firewall and validation scripts |
| `deploy/docker/worker/` | Docker worker image and compose file for a second PC (PC-B): enrollment, mTLS NodeControl, identity volume |
| `docs/setup/` | Second-PC Docker install guide and Wi-Fi-first / LAN-later setup guide |
| `infrastructure/database/` | PostgreSQL schema and Flyway `V1`/`V2` migrations |
| `shared/` | Protobuf contracts and JSON schemas |
| `tests/` | C++ unit/simulation/performance tests, Java suites, .NET tests, Python integration tests |

## Build and Verify (Zero-Warning Policy)

Requirements verified on this machine: Git 2.56.1, CMake 4.4.4, MSYS2 UCRT64 `g++ 15.2.0`, JDK 25 (`C:\Program Files\Java\jdk-25.0.5.1`), .NET SDK 10.0.405, Python 3.12, and cached Windows App SDK 2.7.2.

### C++20 (`-Wall -Wextra -Wpedantic`)

```powershell
Set-Location "D:\GPU Project\GPUmesh"
cmake -S compute-engine -B compute-engine\build -G "MinGW Makefiles" -DGPUMESH_ENABLE_LLAMA_CPP=ON
cmake --build compute-engine\build -j 4
ctest --test-dir compute-engine\build -E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds" --output-on-failure
.\compute-engine\build\gpumesh_test_win_uds.exe
# Slow live model tests (Llama 3.2 1B):
ctest --test-dir compute-engine\build -R "gpumesh_test_llama_cpp_" --output-on-failure
```

Fast CTest covers 25 targets including `gpumesh_test_paged_kv`, `gpumesh_test_batch_node_loss_soak`, `gpumesh_test_continuous_batching`, `gpumesh_test_wire_v2`, `gpumesh_test_mtls_transport`, `gpumesh_test_mtls_ring_v2`, `gpumesh_bench_pipeline`, and `gpumesh_bench_mtls`. `gpumesh_test_win_uds` qualifies Windows AF_UNIX IPC directly. On MinGW builds the matching MSYS2 runtime DLLs (`libstdc++-6.dll`, `libgcc_s_seh-1.dll`, `libwinpthread-1.dll`, `libgomp-1.dll`) are copied into `compute-engine/build` automatically, so the executables also run directly from Explorer.

### Java 25 (`-Xlint:all -Werror`)

```powershell
$JDK = "C:\Program Files\Java\jdk-25.0.5.1\bin"
$ROOT = "D:\GPU Project\GPUmesh\backend\gpumesh-server"
$OUT = "$ROOT\target\local-classes"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null
$SRCS = Get-ChildItem "$ROOT\src\main\java","$ROOT\src\test\java" -Recurse -Filter *.java | ForEach-Object FullName
& "$JDK\javac.exe" --release 25 -Xlint:all -Werror -d $OUT $SRCS
# Run all 16 suites:
foreach ($s in @("ControlPlaneSelfTest","HttpControlPlaneSelfTest","TokenizerControlPlaneTest","RemoteWorkerSecurityTest","SchedulerOptimizationTest","EndToEndCoordinatorMockTest","SessionRecoveryControlPlaneTest","ClusterIdentityTest","TokenCommitLifecycleTest","V2InvariantSelfTest","V2ControlPlaneSelfTest","V2M2DrainAndProbeTest","V2PipelineLifecycleTest","MtlsNodeControlTest","V2M3PlacementAndKvTest","V2NegativeHardeningTest")) {
  & "$JDK\java.exe" -cp $OUT "com.gpumesh.$s"
}
```

All **16** zero-dependency suites pass (**100/100** tests) with Java 25 `-Xlint:all -Werror`.

Spring Boot + mTLS gRPC + Flyway PostgreSQL runtime (requires online Maven and a running PostgreSQL 17):

```powershell
Set-Location "D:\GPU Project\GPUmesh\backend\gpumesh-server"
$env:GPUMESH_DB_URL = "jdbc:postgresql://127.0.0.1:5432/gpumesh"
$env:GPUMESH_DB_USER = "postgres"
$env:GPUMESH_DB_PASSWORD = "postgres"
mvn -B -Pspring-boot test
# First run only: create the runtime database (the test database is created automatically):
& "C:\Program Files\PostgreSQL\17\bin\psql.exe" -h 127.0.0.1 -U postgres -c "CREATE DATABASE gpumesh;"
# Run the unified Coordinator runtime (HTTP 8080, mTLS gRPC 9443, enrollment gRPC 9444):
mvn -B -Pspring-boot spring-boot:run
```

The profile generates the protobuf/gRPC stubs from `shared/protobuf/gpumesh_v2_control.proto`, runs Flyway `V1__init_schema.sql` + `V2__v2_nodes_pipelines_sessions.sql`, and runs `SpringBootPersistenceIntegrationTest` (token batches, `Idempotency-Key` deduplication, and `Last-Event-ID` SSE replay across a Coordinator restart). Runtime ports use `GPUMESH_HTTP_PORT`, `GPUMESH_MTLS_GRPC_PORT`, and `GPUMESH_ENROLLMENT_GRPC_PORT`.

### .NET 10 (`TreatWarningsAsErrors`) and WinUI 3

```powershell
Set-Location "D:\GPU Project\GPUmesh"
dotnet run --project tests\unit\desktop\GPUmesh.Contracts.Tests\GPUmesh.Contracts.Tests.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false
dotnet run --project tests\unit\desktop\GPUmesh.Modules.Tests\GPUmesh.Modules.Tests.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false
dotnet run --project tests\unit\desktop\GPUmesh.App.Tests\GPUmesh.App.Tests.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false
dotnet build apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false -c Release -p:Platform=x64
```

Verified counts: Contracts **19/19**, Modules **17/17**, App **21/21** (**57/57**), WinUI Release `win-x64` **0 warnings, 0 errors**.

### Python

```powershell
python infrastructure\scripts\validate_specs.py
python tests\integration\test_artifact_range_cache.py
python tests\integration\test_artifact_auth.py
python infrastructure\scripts\full_stack_mtls_smoke.py
```

## Full-Stack mTLS Cluster

The smoke harness boots CoordinatorMain (HTTP/SSE + mTLS NodeControl), an mTLS artifact server, and 4 enrolled `gpumesh-worker-daemon` workers running `gpumesh_mock_worker`, then verifies enrollment, heartbeats, 2-turn inference, SSE `Last-Event-ID` replay, drain/resume, certificate rotation, and an mTLS Range fetch.

```powershell
python infrastructure\scripts\full_stack_mtls_smoke.py
```

Launch a persistent cluster (HTTP 8080, mTLS 8443, artifact HTTPS 8444 by default):

```powershell
.\infrastructure\scripts\run_v2_cluster.ps1 -ArtifactRoot "D:\GPU Project\GPUmesh\models\test-models"
```

```bash
./infrastructure/scripts/run_v2_cluster.sh --artifact-root /path/to/artifacts --workers 4
```

Manual enrollment and daemon run (short AF_UNIX socket path on Windows):

```powershell
.\compute-engine\build\gpumesh-worker-daemon.exe enroll --coordinator 127.0.0.1:8080 --token <single-use-token> --ca-pin <sha256-pin> --node-name worker-1 --platform windows-x86_64 --identity-dir .\identity
.\compute-engine\build\gpumesh-worker-daemon.exe run --socket-path C:\Temp\gm1.sock --worker-exe .\compute-engine\build\gpumesh_mock_worker.exe --identity-dir .\identity --coordinator-mtls 127.0.0.1:8443 --ca-pin <sha256-pin> --node-name <enrolled-node-id>
```

Key Coordinator endpoints: `POST /api/v1/sessions`, `POST /api/v1/sessions/{id}/messages` (with `Idempotency-Key`), `GET /api/v1/sessions/{id}/stream` (`Last-Event-ID: <sessionId>:<n>`), `GET /api/v1/cluster/{status,topology,links,metrics,capabilities,placement-plan}`, `GET /api/v1/models`, `GET /api/v1/nodes`, and `POST /api/v1/nodes/{id}/{drain,resume,rotate,revoke}`.

## Desktop App

Build the unpackaged WinUI 3 app (`apps/desktop/GPUmesh.App.WinUI`) in `Debug` or `Release|x64`, then start the Coordinator and launch `GPUmesh.App.WinUI.exe`. The app provides:

- **Prompt Workspace** — raw prompt submission, model catalog selector with architecture/layers/size/mode metadata, persisted chat history with rename/delete.
- **Cluster Monitor** — cluster status, workers/sessions, live pipeline topology, per-node GPU cards (VRAM/utilization/temperature/offload), link probes (RTT/loss), and Drain/Resume actions.
- **Settings & Worker Agent** — Coordinator URL, sampling defaults, settings persistence, and local worker agent controls.

See `docs/USER_MANUAL.md` for the complete guide, flags, and troubleshooting.

## Documentation

- `PROGRESS.md` — milestone checklist, latest verification counts, next gates
- `docs/USER_MANUAL.md` — build, run, cluster, and troubleshooting guide
- `docs/architecture/ARCHITECTURE_v2.1.md` — v2.1 invariants and contracts
- `docs/architecture/V2_FREEZE_REPORT.md` — v2.1 freeze verification, benchmark results, and numeric targets
- `docs/architecture/M7_OPTIMIZATION_NOTES.md` — transport, pooling, telemetry scheduling, and benchmark notes
- `docs/development/FREEBUFF_5H_TARGETS.md` — schedule and targets (Target 4 and fallbacks 4B/5B completed; Target 5 hardware gates need a second PC and external Mistral/Qwen2 GGUF models)
