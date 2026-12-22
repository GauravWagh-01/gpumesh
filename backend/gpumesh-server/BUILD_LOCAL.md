# Building & Running `gpumesh-server` Core Locally

The core control-plane modules (`DomainTypes`, `TelemetryHub`, `PipelineScheduler`) and `ControlPlaneSelfTest` use **zero external JAR dependencies** (pure Java 25 stdlib), so they compile and run completely offline with JDK 25.

## 1. Direct Offline Compile & Run (JDK 25, Windows PowerShell)

```powershell
$JDK = "C:\Program Files\Java\jdk-25.0.5.1\bin"
$ROOT = "D:\GPU Project\GPUmesh\backend\gpumesh-server"
$OUT = "$ROOT\target\local-classes"

New-Item -ItemType Directory -Force -Path $OUT | Out-Null

& "$JDK\javac.exe" --release 25 -d $OUT `
  "$ROOT\src\main\java\com\gpumesh\model\DomainTypes.java" `
  "$ROOT\src\main\java\com\gpumesh\telemetry\TelemetryHub.java" `
  "$ROOT\src\main\java\com\gpumesh\scheduler\PipelineScheduler.java" `
  "$ROOT\src\test\java\com\gpumesh\ControlPlaneSelfTest.java"

& "$JDK\java.exe" -cp $OUT com.gpumesh.ControlPlaneSelfTest
```

`ControlPlaneSelfTest` prints per-test `[PASS]`/`[FAIL]` status lines and exits `0` when all checks pass (or `1` on failure).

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
