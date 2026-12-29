# GPUmesh User Manual (v2.1 Release Candidate)

This guide explains how to build, test, run, and troubleshoot every component of **GPUmesh** on Windows (PowerShell; Linux/Git Bash notes where relevant). The frozen v1.2 core remains compatible; v2.1 adds continuous batching, paged KV, mTLS NodeControl, node enrollment, topology/GPU monitoring, and full-stack smoke tooling.

---

## 1. Overview

GPUmesh splits Large Language Model (LLM) inference across multiple GPUs/workers using **layer-wise pipeline parallelism** (`FIRST → MIDDLE* → LAST`, or `SINGLE` on one worker):

```text
┌──────────────────────┐    REST / SSE / WS     ┌─────────────────────────┐
│  Desktop Client      │ ◄────────────────────► │  Java 25 Control Plane  │
│  (GPUmesh.App.WinUI) │  (raw prompt / UTF-8)  │  (gpumesh-server)       │
└──────────────────────┘                        │  + C++ Tokenizer Sidecar│
                                                └────────────┬────────────┘
                                                             │ Control only
                                                ┌────────────▼────────────┐
                                                │  C++20 P2P Data Plane   │
                                                │  FIRST → MID → LAST     │
                                                │    ▲──────────────┘     │
                                                │    INT32 token / STOP   │
                                                └────────────┬────────────┘
                                                             │ HTTP Range
                                                ┌────────────▼────────────┐
                                                │  Artifact Server        │
                                                │  (GGUF + manifest.json) │
                                                └─────────────────────────┘
```

**Key rule (ADR-013):** The desktop app never tokenizes prompts or formats chat templates. The Coordinator owns tokenization/detokenization via `gpumesh_tokenizer_sidecar.exe`.

---

## 2. Requirements & Directory Map

### Verified Tools on This Machine
- `git 2.56.1`, `cmake 4.4.4`, `g++ 15.2.0` (MSYS2 UCRT64)
- JDK `25.0.5.1` (`C:\Program Files\Java\jdk-25.0.5.1`), Maven `3.10.3`
- `.NET SDK 10.0.405` (and cached `Microsoft.WindowsAppSDK 2.7.2`)
- `python 3.12`

### Repository Layout
| Folder | Purpose |
|---|---|
| `compute-engine/` | C++20 pipeline runtime: `BatchScheduler`, `PagedKvAllocator`, GPMS v2/mTLS transport, `gpumesh-worker-daemon`, `MockComputeBackend`, `LlamaCppBackend` |
| `backend/gpumesh-server/` | Java 25 control plane (`CoordinatorMain`, `CoordinatorHttpServer`, `MtlsNodeControlServer`, enrollment/CA, token commit, lifecycle, KV admission/placement) + `native-tokenizer/` |
| `apps/desktop/GPUmesh.App.WinUI/` | Unpackaged WinUI 3 Windows desktop app (`GPUmesh.App.WinUI.exe`) |
| `apps/desktop/GPUmesh.{App,Agent,Hardware,Network,Runtime,Security}/` | Portable `.NET 10` ViewModels, worker supervisor, hardware probe, HTTP/WS client, settings store, HMAC/token helpers |
| `infrastructure/scripts/` | `artifact_server.py` (HTTP/mTLS Range server), `full_stack_mtls_smoke.py`, `run_v2_cluster.ps1/.sh`, firewall/validation scripts |
| `infrastructure/database/schema.sql` | PostgreSQL DDL for all 13 entities |
| `tests/` | Unit, integration, simulation, and performance benchmark suites |
| `docs/` | Frozen architecture (`ARCHITECTURE_v1.2-frozen.md`), protocols, security runbook (`security/M6_REMOTE_WORKERS.md`), M7 notes |
| `models/test-models/` | Local GGUF models (git-ignored; contains `Llama-3.2-1B-Instruct-Q4_K_M.gguf`) |
| `third_party/llama.cpp/` | Pinned `llama.cpp` clone with M4 shard patch (git-ignored) |

> Do **not** edit `apps/web/gpumesh-web` (deferred per ADR-009).

---

## 3. Running the WinUI 3 Desktop App

### Build (Offline, Using Cached Windows App SDK 2.7.2)
```powershell
Set-Location "D:\GPU Project\GPUmesh"
dotnet restore apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj --source "$env:USERPROFILE\.nuget\packages"
dotnet build apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj --no-restore -c Debug
```

### Launch
```powershell
.\apps\desktop\GPUmesh.App.WinUI\bin\Debug\net10.0-windows10.0.19041.0\win-x64\GPUmesh.App.WinUI.exe
```

> **Start the Coordinator first** (section 5E). The app needs it to submit prompts and show workers.

### Tabs in the App
1. **Prompt Workspace** — Select a Coordinator model (catalog metadata shows architecture, layers, size, runtime mode, tied embeddings), set sampling/stop options, enter a **Raw Prompt**, submit or cancel, and manage persisted chat threads (select, rename, delete).
2. **Cluster Monitor** — View cluster status, workers, sessions, live pipeline topology, per-node GPU cards (VRAM used/reserved/free, utilization, temperature, offloaded layers), link probes (RTT/loss), and **Drain**/**Resume** node actions. Use **Refresh** or start/stop the live **Telemetry Stream**.
3. **Settings & Worker Agent** — Configure `Coordinator Base URL`, `Default Model ID`, default sampling settings, save/load settings, and start/stop the local **Worker Agent**.

### Settings File Location
```text
%LOCALAPPDATA%\GPUmesh\settings.json
```

> **Note:** Saving a new `Coordinator Base URL` persists to `settings.json` and updates the live client and local worker agent endpoints immediately (no restart required).

---

## 4. Building & Running Tests (Every Stack)

### A. C++20 Compute Engine (CMake + CTest)
```powershell
Set-Location "D:\GPU Project\GPUmesh"

# Configure (with live llama.cpp enabled)
cmake -S compute-engine -B compute-engine\build -G "MinGW Makefiles" -DGPUMESH_ENABLE_LLAMA_CPP=ON

# Build
cmake --build compute-engine\build -j 4

# Fast tests (25/25, ~30 s; includes batching, paged KV, soak, mTLS, benchmarks)
ctest --test-dir compute-engine\build -E "gpumesh_test_llama_cpp_|gpumesh_test_win_uds" --output-on-failure
.\compute-engine\build\gpumesh_test_win_uds.exe

# Live Llama 3.2 1B inference & recovery tests (~2-5 min on CPU)
ctest --test-dir compute-engine\build -R "gpumesh_test_llama_cpp_" --output-on-failure
```

### B. Java 25 Control Plane (Zero External JARs)
```powershell
$JDK = "C:\Program Files\Java\jdk-25.0.5.1\bin"
$ROOT = "D:\GPU Project\GPUmesh\backend\gpumesh-server"
$OUT = "$ROOT\target\local-classes"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null
$SRCS = Get-ChildItem "$ROOT\src\main\java","$ROOT\src\test\java" -Recurse -Filter *.java | ForEach-Object FullName

& "$JDK\javac.exe" --release 25 -Xlint:all -Werror -d $OUT $SRCS
& "$JDK\java.exe" -cp $OUT com.gpumesh.ControlPlaneSelfTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.HttpControlPlaneSelfTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.TokenizerControlPlaneTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.RemoteWorkerSecurityTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.SchedulerOptimizationTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.EndToEndCoordinatorMockTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.SessionRecoveryControlPlaneTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.ClusterIdentityTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.TokenCommitLifecycleTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.V2InvariantSelfTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.V2ControlPlaneSelfTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.V2M2DrainAndProbeTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.V2PipelineLifecycleTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.MtlsNodeControlTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.V2M3PlacementAndKvTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.V2NegativeHardeningTest
```
All **16** suites (**103** tests) pass with Java 25 `-Xlint:all -Werror`.

The unified Spring Boot + mTLS gRPC + Flyway PostgreSQL runtime (Target 4) is built with the opt-in `spring-boot` profile:
```powershell
Set-Location "D:\GPU Project\GPUmesh\backend\gpumesh-server"
$env:GPUMESH_DB_URL = "jdbc:postgresql://127.0.0.1:5432/gpumesh"
$env:GPUMESH_DB_USER = "postgres"
$env:GPUMESH_DB_PASSWORD = "postgres"
mvn -B -Pspring-boot test
& "C:\Program Files\PostgreSQL\17\bin\psql.exe" -h 127.0.0.1 -U postgres -c "CREATE DATABASE gpumesh;"  # first run only
mvn -B -Pspring-boot spring-boot:run
```
The profile compiles `src/spring-boot/java` and `src/spring-boot-test/java`, generates gRPC stubs from `shared/protobuf/gpumesh_v2_control.proto`, runs Flyway `V1`/`V2`, and starts REST/SSE on `GPUMESH_HTTP_PORT` (default 8080), mTLS `NodeControl` gRPC on `GPUMESH_MTLS_GRPC_PORT` (default 9443), and server-auth TLS `NodeEnrollment` gRPC on `GPUMESH_ENROLLMENT_GRPC_PORT` (default 9444). The default zero-dependency build (`src/main/java`, `src/test/java`) is unchanged.

### C. `.NET 10` Desktop Unit Tests
```powershell
Set-Location "D:\GPU Project\GPUmesh"
dotnet run --project tests\unit\desktop\GPUmesh.Contracts.Tests\GPUmesh.Contracts.Tests.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false
dotnet run --project tests\unit\desktop\GPUmesh.Modules.Tests\GPUmesh.Modules.Tests.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false
dotnet run --project tests\unit\desktop\GPUmesh.App.Tests\GPUmesh.App.Tests.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false
dotnet build apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj --no-restore --disable-build-servers -p:UseSharedCompilation=false -c Release -p:Platform=x64
```
Verified: Contracts **19/19**, Modules **17/17**, App **21/21** (**57/57**), WinUI Release `win-x64` **0 warnings, 0 errors**.

### D. Python Integration & Spec Checks
```powershell
Set-Location "D:\GPU Project\GPUmesh"
python infrastructure\scripts\validate_specs.py
python tests\integration\test_artifact_range_cache.py
python tests\integration\test_artifact_auth.py
```

---

## 5. Running Individual Services

### A. HTTP Range Artifact Server
Serves `<root>\<model_id>\manifest.json` and `.gguf` files using byte-range (`206`) requests:
```powershell
python infrastructure\scripts\artifact_server.py `
  --root "D:\GPU Project\GPUmesh\models\test-models" `
  --host 127.0.0.1 `
  --port 8081
```
Optional security flags:
```powershell
python infrastructure\scripts\artifact_server.py `
  --root "D:\GPU Project\GPUmesh\models\test-models" `
  --host 0.0.0.0 `
  --port 8081 `
  --auth-token "replace-with-strong-token" `
  --manifest-hmac-key "replace-with-hmac-secret"
```
All CLI flags: `--root` (required), `--host` (default `127.0.0.1`), `--port` (default `8080`), `--quiet`, `--auth-token`, `--manifest-hmac-key`. mTLS flags: `--tls-cert`, `--tls-key`, `--tls-ca`, `--require-spiffe-prefix`, `--revoked-serial` (repeatable). With mTLS enabled, node client certificates are verified against the cluster CA and optional SPIFFE URI prefix, and Range fetches return `206` without a bearer token.

### B. Native `llama.cpp` Tokenizer Sidecar
Build once:
```powershell
cmake -S "backend\gpumesh-server\native-tokenizer" -B "backend\gpumesh-server\native-tokenizer\build" -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build "backend\gpumesh-server\native-tokenizer\build" -j 4
```
Run interactively (newline-delimited JSON on stdin/stdout; loads vocab only in milliseconds):
```powershell
.\backend\gpumesh-server\native-tokenizer\build\gpumesh_tokenizer_sidecar.exe `
  --model "models\test-models\Llama-3.2-1B-Instruct-Q4_K_M.gguf"
```
Example requests:
```json
{"op":"ping"}
{"op":"tokenize","text":"The capital of France is","add_special":true}
{"op":"detokenize","tokens":[12366,13]}
```

### C. Standalone Mock Worker (`gpumesh_mock_worker.exe`)
Common flags: `--id`, `--role` (`FIRST|MIDDLE|LAST|SINGLE`), `--host`, `--port`, `--next-host`, `--next-port`, `--start-layer`, `--end-layer`, `--hidden-size`, `--latency-ms`, `--max-tokens`, `--eos-token`, `--fixed-tokens` (CSV), `--prompt-tokens` (CSV), `--session-id`, `--fail-on-step`, `--auto-exit-after-session`.

Example single-worker smoke run:
```powershell
.\compute-engine\build\gpumesh_mock_worker.exe `
  --id w1 --role SINGLE --start-layer 0 --end-layer 3 `
  --prompt-tokens 1,2,3 --fixed-tokens 10,11,12,13 --max-tokens 4 `
  --auto-exit-after-session
```
For a full 4-worker ring, run `python infrastructure\scripts\run_4worker_sim.py` (or `ctest -R four_worker_sim`).

### D. Running Performance Benchmarks
```powershell
python tests\performance\run_benchmarks.py --include-specs --out benchmark_report.json
.\compute-engine\build\gpumesh_bench_pipeline.exe
.\compute-engine\build\gpumesh_bench_mtls.exe
```
`run_benchmarks.py` prints `TOKEN_ID` latency (`p50/p95/p99`), 64 KiB `ACTIVATION_DATA` throughput (baseline vs tuned scatter-gather), and `TensorBufferPool` hit rate. `gpumesh_bench_mtls` reports TLS 1.3 PING/PONG RTT and GPMS v2 `ACTIVATIONS` throughput (`4 KiB`, `64 KiB`, `1 MiB`). Current local numbers are recorded in `docs/architecture/V2_FREEZE_REPORT.md` and `M7_OPTIMIZATION_NOTES.md`.

### E. Coordinator Server (End-to-End: App → Coordinator → C++ Workers → App)

The Coordinator has a runnable entry point: `com.gpumesh.CoordinatorMain`. It starts the HTTP/SSE control plane, owns prompt tokenization through the llama.cpp sidecar, registers logical workers, and starts one C++ worker process per scheduled pipeline stage for each job.

```powershell
Set-Location "D:\GPU Project\GPUmesh"
$OUT = "backend\gpumesh-server\target\local-classes"
$SRCS = Get-ChildItem "backend\gpumesh-server\src\main\java","backend\gpumesh-server\src\test\java" -Recurse -Filter *.java | ForEach-Object FullName
& "C:\Program Files\Java\jdk-25.0.5.1\bin\javac.exe" --release 25 -Xlint:all -Werror -d $OUT $SRCS

# Fast mock workers (CPU-only, no model load in the workers)
& "C:\Program Files\Java\jdk-25.0.5.1\bin\java.exe" -cp $OUT com.gpumesh.CoordinatorMain --mode mock --port 8080

# Live llama.cpp workers (real Llama 3.2 1B inference, 4-stage pipeline)
& "C:\Program Files\Java\jdk-25.0.5.1\bin\java.exe" -cp $OUT com.gpumesh.CoordinatorMain --mode llama --workers 4 --port 8080
```

Key options: `--mode mock|llama`, `--workers N` (number of pipeline stages), `--total-layers N` (default 4 mock, 16 llama), `--threads N` (llama workers, default 4), `--model <gguf>`, `--sidecar <exe>`, `--bearer-token <token>`, `--manifest-key <key>`, `--mtls-port <port>` (starts `MtlsNodeControlServer` with the shared cluster CA/enrollment service), `--ca-dir <dir>` (persist/reload Cluster CA across restarts; env `GPUMESH_CA_DIR`), and `--dispatch <local|remote>` (`local` spawns local worker processes; `remote` dispatches turns to connected mTLS daemon nodes).

Then start the WinUI app (section 3) or submit a job with `curl.exe`:

```powershell
$body = '{"prompt":"The capital of France is","modelId":"llama-3.2-1b-instruct","samplingConfig":{"temperature":0.0,"topP":1.0,"topK":0,"minP":0.0,"repeatPenalty":1.0,"repeatLastN":0,"seed":0,"greedy":true},"stopConfig":{"maxTokens":8,"eosTokenIds":[128001,128009]}}'
$resp = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8080/api/v1/jobs" -ContentType "application/json" -Body $body
$resp.sessionId
curl.exe -N "http://127.0.0.1:8080/api/v1/sessions/$($resp.sessionId)/stream"
curl.exe "http://127.0.0.1:8080/api/v1/sessions/$($resp.sessionId)/summary"
```

How it works:
- The desktop client uses REST (`POST /api/v1/jobs`) and Server-Sent Events (`GET /api/v1/sessions/{id}/stream`).
- `LocalWorkerPipeline` maps the scheduler plan to worker processes: `FIRST → MIDDLE* → LAST` (or `SINGLE`). FIRST/SINGLE get the tokenized prompt.
- Each worker prints `TOKEN session=.. pos=.. token=.. final=.. status=..` lines on stdout. The Coordinator detokenizes them through the sidecar, enforces `stopSequences`, and streams UTF-8 chunks.
- Cancel (`POST /api/v1/sessions/{id}/cancel`) stops the worker processes.
- In `--mode llama`, workers need `compute-engine/build/gpumesh_llama_worker.exe` (built with `-DGPUMESH_ENABLE_LLAMA_CPP=ON`); each worker loads only its own layer range from a temporary synthetic shard directory.

### F. Full-Stack mTLS Cluster (Coordinator + Artifact mTLS + Enrolled Daemons)

Automated smoke test:
```powershell
Set-Location "D:\GPU Project\GPUmesh"
python infrastructure\scripts\full_stack_mtls_smoke.py
```
It starts `CoordinatorMain --mode mock --mtls-port <port>`, mints single-use enrollment tokens, enrolls 4 `gpumesh-worker-daemon` workers with CA pin, runs 4 `gpumesh_mock_worker` processes, and checks mTLS heartbeats, 2-turn inference, SSE `Last-Event-ID` replay, node drain/resume, certificate rotation, an mTLS Range artifact fetch, and persistent Cluster CA + 2-node remote daemon dispatch across a Coordinator restart.

Persistent cluster launch scripts:
```powershell
.\infrastructure\scripts\run_v2_cluster.ps1 -ArtifactRoot "D:\GPU Project\GPUmesh\models\test-models" -Workers 4 -HttpPort 8080 -MtlsPort 8443 -ArtifactPort 8444
```
```bash
./infrastructure/scripts/run_v2_cluster.sh --artifact-root ./models/test-models --workers 4 --http-port 8080 --mtls-port 8443 --artifact-port 8444
```
Flags: `--artifact-root` (required), `--workers` (default 4), `--http-port` (8080), `--mtls-port` (8443), `--artifact-port` (8444), `--total-layers` (4), `--mode mock|llama`, `--mock-worker`, `--daemon`, `--build-dir`, `--classes-dir` (PowerShell equivalents: `-ArtifactRoot`, `-Workers`, `-HttpPort`, `-MtlsPort`, `-ArtifactPort`, `-TotalLayers`, `-Mode`, `-MockWorker`, `-Daemon`, `-BuildDir`, `-ClassesDir`). Press Ctrl+C to stop everything; logs stay in the printed run directory.

Manual daemon enrollment and run:
```powershell
# Mint a single-use token via POST /api/v1/nodes/enrollment-tokens, then:
.\compute-engine\build\gpumesh-worker-daemon.exe enroll `
  --coordinator 127.0.0.1:8080 --token <token> --ca-pin <ca-sha256> `
  --node-name worker-1 --platform windows-x86_64 --identity-dir .\identity_worker1
# Use the enrolled nodeId printed by enroll as --node-name for run:
.\compute-engine\build\gpumesh-worker-daemon.exe run `
  --socket-path C:\Temp\gm1.sock --worker-exe .\compute-engine\build\gpumesh_mock_worker.exe `
  --identity-dir .\identity_worker1 --coordinator-mtls 127.0.0.1:8443 `
  --ca-pin <ca-sha256> --node-name <enrolled-node-id>
```
On Windows, keep the AF_UNIX socket path short (under ~100 characters). `enroll` supports `--tls` for HTTPS enrollment; `run` connects to `--coordinator-mtls` over TLS 1.3 mTLS with the enrolled client certificate.

---

## 6. Opening Projects in Visual Studio / VS Code

- **WinUI 3 Desktop App (Visual Studio):** Open `D:\GPU Project\GPUmesh\apps\desktop\GPUmesh.App.WinUI\GPUmesh.App.WinUI.csproj` (or open folder `D:\GPU Project\GPUmesh\apps\desktop`).
  - *Heads-up:* Standard Visual Studio 2022 only supports up to `.NET 8`/`.NET 9` natively; these projects target **`.NET 10`**. Use the `dotnet` CLI, VS 2022 Preview, or VS 2026 if VS 2022 flags `.NET 10` as unsupported.
- **Full Repo (VS Code):** Open `D:\GPU Project\GPUmesh`.

---

## 7. Optional External Setup (Spring Boot, PostgreSQL, Multi-PC LAN)

- **Install CLI tools (optional):**
  ```powershell
  winget install Google.Protobuf
  winget install PostgreSQL.PostgreSQL.17
  ```
- **Docker is optional.** Install Docker Desktop only if you want PostgreSQL in a container instead of natively:
  ```powershell
  docker compose -f backend\gpumesh-server\docker-compose.postgres.yml up -d
  ```
- **Apply database schema natively (if using `psql`):**
  ```powershell
  psql "$env:DATABASE_URL" -f "infrastructure\database\schema.sql"
  ```
- **Run the Spring Boot / gRPC / PostgreSQL runtime (requires online Maven + local PostgreSQL 17):**
  ```powershell
  Set-Location "D:\GPU Project\GPUmesh\backend\gpumesh-server"
  $env:GPUMESH_DB_URL = "jdbc:postgresql://127.0.0.1:5432/gpumesh"
  $env:GPUMESH_DB_USER = "postgres"
  $env:GPUMESH_DB_PASSWORD = "postgres"
  mvn -B -Pspring-boot test
  # First run of the runtime only: the test creates its own database, the runtime needs `gpumesh`:
  & "C:\Program Files\PostgreSQL\17\bin\psql.exe" -h 127.0.0.1 -U postgres -c "CREATE DATABASE gpumesh;"
  mvn -B -Pspring-boot spring-boot:run
  ```
  The test creates the `gpumesh_spring_it` database if needed, applies Flyway `V1__init_schema.sql` and `V2__v2_nodes_pipelines_sessions.sql`, and verifies mTLS gRPC enrollment/control, token-batch persistence, `Idempotency-Key` turn deduplication, and `Last-Event-ID` SSE replay across a Coordinator restart. The unified runtime is `com.gpumesh.spring.GpumeshSpringBootApplication`; JDBC repositories cover `nodes`, `node_state_transitions`, `node_certificates`, `enrollment_tokens`, `pipelines`, `pipeline_stages`, `sessions`, `session_turns`, and `session_token_batches`.
- **Two-PC LAN Testing:** Follow `docs/security/M6_REMOTE_WORKERS.md` for default ports (`8080`, `8081`, `5000–5004`), Private-profile Windows Firewall rules, bearer tokens, manifest HMACs, and mutual P2P HMAC secrets.
- **Second PC with Docker (Wi-Fi first, LAN later):** Follow `docs/setup/PC2_DOCKER_INSTALL.md` to install Docker and build the `gpumesh-worker:2.1` image on PC-B, then `docs/setup/PC2_WIFI_FIRST_LAN_LATER.md` to enroll PC-B with `deploy/docker/worker/docker-compose.yml`, verify mTLS heartbeats on PC-A, and move PC-B to wired Ethernet. The container needs no published ports and reuses its identity volume across restarts.
- **Completed targets and remaining gate:** Target 4 (Spring Boot + mTLS gRPC + Flyway PostgreSQL), Target 4B (full-stack mTLS smoke harness + cluster launch scripts), Target 5B (negative security tests + §22.1 benchmark refresh), and Target 6 (final 4-stack verification + `v2.1-rc1`) are complete locally. Target 5 (2-PC LAN validation + external `Mistral`/`Qwen2` GGUF parity on CUDA/Vulkan) still needs a second physical PC, external GGUF models, and a CUDA/Vulkan-enabled llama.cpp build; the remaining gates are tracked in `PROGRESS.md` and `docs/architecture/V2_FREEZE_REPORT.md`.

---

## 8. Troubleshooting

| Issue | Fix |
|---|---|
| `GPUmesh.App.WinUI.exe` won't launch | Install the **.NET 10 Windows Desktop Runtime** and **Windows App SDK 2.7 Runtime** (app is built framework-dependent). |
| Visual Studio 2022 warns `.NET 10` is unsupported | Build/run via `dotnet` CLI or open in VS 2022 Preview / VS 2026. |
| Missing DLL / `Entry Point Not Found` running `gpumesh_test_*.exe` directly | The matching MSYS2 runtime DLLs are copied into `compute-engine/build` during the build (re-run CMake configure/build after a clean). You can also run via `ctest` or add your MSYS2 `ucrt64\bin` folder first on `PATH`; do not let Git for Windows' older `ucrt64\bin` win. |
| `401 Unauthorized` from `artifact_server.py` or `CoordinatorHttpServer` | Pass matching `Authorization: Bearer <token>` header (omit `--auth-token` / `AuthConfig.bearerToken` for open local testing). |
| `git push origin main` blocked inside agent sandbox | Run `git push origin main` directly in your PowerShell terminal from `D:\GPU Project\GPUmesh`. |
| `PROGRESS.md` / current status check | Open `PROGRESS.md` at the repo root for milestone completion status and recent test logs. |
