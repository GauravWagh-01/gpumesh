# Building & Running `gpumesh-server` Core Locally

The core control-plane modules (`DomainTypes`, `TelemetryHub`, `PipelineScheduler`, `JobOrchestrator`, `CoordinatorHttpServer`, `TokenizerService`, `SidecarTokenizerService`) and self-tests use **zero external JAR dependencies** (pure Java 25 stdlib), so they compile and run completely offline with JDK 25.

## 1. Build the Native `llama.cpp` Tokenization Sidecar (Optional / Milestone 5)

Requires prebuilt `third_party/llama.cpp/build` static libraries (`libllama.a`, `ggml.a`, `ggml-cpu.a`, `ggml-base.a`) and MinGW `g++` + CMake:

```powershell
Set-Location "D:\GPU Project\GPUmesh"
cmake -S "backend\gpumesh-server\native-tokenizer" -B "backend\gpumesh-server\native-tokenizer\build" -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build "backend\gpumesh-server\native-tokenizer\build" -j 4
```

This produces `backend\gpumesh-server\native-tokenizer\build\gpumesh_tokenizer_sidecar.exe`, which loads GGUF vocabularies with `vocab_only = true` and serves newline-delimited JSON `ping` / `tokenize` / `detokenize` requests over stdin/stdout.

## 2. Direct Offline Compile & Run (JDK 25, Windows PowerShell)

```powershell
$JDK = "C:\Program Files\Java\jdk-25.0.5.1\bin"
$ROOT = "D:\GPU Project\GPUmesh\backend\gpumesh-server"
$OUT = "$ROOT\target\local-classes"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null

& "$JDK\javac.exe" --release 25 -Xlint:all -Werror -d $OUT `
  "$ROOT\src\main\java\com\gpumesh\model\DomainTypes.java" `
  "$ROOT\src\main\java\com\gpumesh\telemetry\TelemetryHub.java" `
  "$ROOT\src\main\java\com\gpumesh\scheduler\PipelineScheduler.java" `
  "$ROOT\src\main\java\com\gpumesh\tokenizer\TokenizerService.java" `
  "$ROOT\src\main\java\com\gpumesh\tokenizer\SidecarTokenizerService.java" `
  "$ROOT\src\main\java\com\gpumesh\control\JobOrchestrator.java" `
  "$ROOT\src\main\java\com\gpumesh\api\CoordinatorHttpServer.java" `
  "$ROOT\src\test\java\com\gpumesh\ControlPlaneSelfTest.java" `
  "$ROOT\src\test\java\com\gpumesh\HttpControlPlaneSelfTest.java" `
  "$ROOT\src\test\java\com\gpumesh\TokenizerControlPlaneTest.java"

& "$JDK\java.exe" -cp $OUT com.gpumesh.ControlPlaneSelfTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.HttpControlPlaneSelfTest
& "$JDK\java.exe" -cp $OUT com.gpumesh.TokenizerControlPlaneTest
```

Each self-test prints per-test `[PASS]`/`[FAIL]` status lines and exits `0` when all checks pass (or `1` on failure). `TokenizerControlPlaneTest` runs pure-Java stub tests unconditionally and runs the live C++ sidecar end-to-end test when `gpumesh_tokenizer_sidecar.exe` and `models\test-models\Llama-3.2-1B-Instruct-Q4_K_M.gguf` are present.

## 2. Maven Build (Once Dependencies Are Pinned)

When Spring Boot, gRPC/Protobuf, PostgreSQL, and Flyway release versions are pinned in `pom.xml` (and `protoc` / `psql` are installed):

```powershell
Set-Location "D:\GPU Project\GPUmesh\backend\gpumesh-server"
mvn test
```

## 3. PostgreSQL Schema

Apply `D:\GPU Project\GPUmesh\infrastructure\database\schema.sql` to a PostgreSQL 13+ database:

```powershell
psql "$env:DATABASE_URL" -f "D:\GPU Project\GPUmesh\infrastructure\database\schema.sql"
```

> **ADR-006 reminder:** Raw high-frequency telemetry (GPU/CPU/RAM/network samples) stays in memory inside `TelemetryHub` and is not persisted to PostgreSQL.
