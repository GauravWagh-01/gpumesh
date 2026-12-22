# Milestone 6 — Multi-PC LAN Remote Workers Security & Validation Runbook (`v1.2-frozen`)

This runbook documents the Milestone 6 security layers, network ports, Windows Firewall rules, and two-PC LAN validation procedure for running the GPUmesh Control Plane and Artifact Server on **PC-A** and remote Worker/Agent nodes on **PC-B**.

---

## 1. Security Layers (`v1.2-frozen`)

| Plane | Component | Mechanism | Key Implementation |
|---|---|---|---|
| **Data Plane (P2P TCP)** | `gpumesh::net` (`compute-engine/`) | Mutual HMAC-SHA256 challenge-response handshake (`0x47504D41` `"GPMA"`, version `1`): 3-step `CLIENT_HELLO` (40 B) → `SERVER_CHALLENGE` (72 B) → `CLIENT_AUTH` (40 B) using 32-byte random nonces, 32-byte HMAC-SHA256 tags, and `constant_time_equal`. | [`peer_auth.hpp`](../../compute-engine/synchronization/include/gpumesh/peer_auth.hpp) |
| **Control Plane (HTTP/SSE)** | `gpumesh-server` (`backend/`) | `Authorization: Bearer <token>` enforced on all `/api/v1/*` routes (except `GET /api/v1/health`) via `ControlPlaneAuth.constantTimeEquals` (`MessageDigest.isEqual`). `POST /api/v1/manifests/sign` signs manifests with HMAC-SHA256. Stale workers past `maxAge` (default `15_000 ms` in `CoordinatorHttpServer`) are marked `DISCONNECTED` via `JobOrchestrator.evictStaleWorkers` / `POST /api/v1/workers/sweep-stale`. | [`ControlPlaneAuth.java`](../../backend/gpumesh-server/src/main/java/com/gpumesh/security/ControlPlaneAuth.java), [`CoordinatorHttpServer.java`](../../backend/gpumesh-server/src/main/java/com/gpumesh/api/CoordinatorHttpServer.java), [`JobOrchestrator.java`](../../backend/gpumesh-server/src/main/java/com/gpumesh/control/JobOrchestrator.java) |
| **Artifact Plane (HTTP Range)** | `artifact_server.py` (`infrastructure/scripts/`) + `GPUmesh.Security` / `GPUmesh.Agent` | Optional `--auth-token <token>` enforces `Authorization: Bearer <token>` (`hmac.compare_digest`), returning `401 Unauthorized` with `WWW-Authenticate: Bearer realm="gpumesh-artifacts"`. Optional `--manifest-hmac-key <key>` computes lowercase hex `HMAC-SHA256(key, full_file_bytes)` on `manifest.json` and emits `X-GPUmesh-Manifest-HMAC: <hex>` on `GET`, `HEAD`, and `206` responses. Workers verify via `HmacManifestVerifier` and per-tensor/layer SHA-256 checks before staging. | [`artifact_server.py`](../../infrastructure/scripts/artifact_server.py), [`SecurityPrimitives.cs`](../../apps/desktop/GPUmesh.Security/SecurityPrimitives.cs), [`WorkerAgentSupervisor.cs`](../../apps/desktop/GPUmesh.Agent/WorkerAgentSupervisor.cs) |

> [!WARNING]
> **TLS Termination on Untrusted Networks:** `CoordinatorHttpServer`, `artifact_server.py`, and the P2P TCP binary transport do not terminate TLS natively (the P2P handshake provides mutual HMAC-SHA256 authentication, not wire encryption). On any untrusted network, shared campus/corporate Wi-Fi, or WAN link, place a TLS 1.3 reverse proxy (such as Caddy, Nginx, or Envoy) in front of the Coordinator and Artifact Server (for example `https://<PC_A_IP>:8443` → `127.0.0.1:8080` and `https://<PC_A_IP>:8444` → `127.0.0.1:8081`), and wrap P2P TCP ports inside a WireGuard VPN or mTLS tunnel (`stunnel`).

---

## 2. Default Ports & Windows Firewall Rules

When running both the Coordinator and the Artifact Server on **PC-A**, bind them to distinct ports (their standalone defaults are both `8080`).

| Service | Host | Recommended LAN Port | Protocol | Notes |
|---|---|---:|---|---|
| Coordinator HTTP/SSE Control Plane | PC-A | `8080` | TCP | Default in `DesktopSettings.CreateDefault` (`http://127.0.0.1:8080`) |
| Artifact HTTP/1.1 Range Server | PC-A | `8081` | TCP | Override `artifact_server.py --port 8080` with `--port 8081` when co-located with Coordinator |
| Worker P2P Binary Data Plane | PC-A / PC-B | `5000` (or `5000–5004`) | TCP | `CoordinatorHttpServer` `DEFAULT_P2P_PORT = 5000`; one TCP listener per worker process |

### Windows Firewall Rules (Run as Administrator)

Scope inbound rules strictly to the `Private` network profile and peer LAN IP (never `Public` or `Any`).

**On PC-A** (allow PC-B to reach Coordinator `8080`, Artifact Server `8081`, and any local P2P worker port e.g. `5000`):

```powershell
$PC_B_IP = "192.168.1.20"  # Replace with PC-B LAN IPv4

New-NetFirewallRule -DisplayName "GPUmesh Coordinator HTTP (LAN)" `
  -Direction Inbound -Protocol TCP -LocalPort 8080 -RemoteAddress $PC_B_IP `
  -Profile Private -Action Allow

New-NetFirewallRule -DisplayName "GPUmesh Artifact Range Server (LAN)" `
  -Direction Inbound -Protocol TCP -LocalPort 8081 -RemoteAddress $PC_B_IP `
  -Profile Private -Action Allow

New-NetFirewallRule -DisplayName "GPUmesh Worker P2P (LAN)" `
  -Direction Inbound -Protocol TCP -LocalPort 5000-5004 -RemoteAddress $PC_B_IP `
  -Profile Private -Action Allow
```

**On PC-B** (allow PC-A / peer workers to reach PC-B's P2P worker port):

```powershell
$PC_A_IP = "192.168.1.10"  # Replace with PC-A LAN IPv4

New-NetFirewallRule -DisplayName "GPUmesh Worker P2P (LAN)" `
  -Direction Inbound -Protocol TCP -LocalPort 5000-5004 -RemoteAddress $PC_A_IP `
  -Profile Private -Action Allow
```

---

## 3. Step-by-Step Two-PC LAN Verification

### Step 1: Generate Shared Secrets (Once, Copy Securely to Both PCs)

Run on PC-A (PowerShell) and share the generated values out-of-band with PC-B:

```powershell
$ARTIFACT_TOKEN = python -c "import secrets; print(secrets.token_hex(32))"
$CONTROL_TOKEN  = python -c "import secrets; print(secrets.token_hex(32))"
$MANIFEST_KEY   = python -c "import secrets; print(secrets.token_hex(32))"
$P2P_SECRET     = python -c "import secrets; print(secrets.token_hex(32))"
```

### Step 2: PC-A Pre-Flight & Artifact Server Startup

1. Validate frozen contracts and artifact auth tests from repo root (`D:\GPU Project\GPUmesh`):

   ```powershell
   python infrastructure\scripts\validate_specs.py
   python tests\integration\test_artifact_range_cache.py
   python tests\integration\test_artifact_auth.py
   ```

2. Ensure a canonical `<model_id>` directory containing `<model>.gguf` and `manifest.json` exists under `<MODELS_ROOT>` (for example `models\test-models`), then start the authenticated Artifact Server on PC-A's LAN IP (`$PC_A_IP = "192.168.1.10"`):

   ```powershell
   $PC_A_IP = "192.168.1.10"
   python infrastructure\scripts\artifact_server.py `
     --root "D:\GPU Project\GPUmesh\models\test-models" `
     --host $PC_A_IP `
     --port 8081 `
     --auth-token $ARTIFACT_TOKEN `
     --manifest-hmac-key $MANIFEST_KEY
   ```

3. Compile and verify the Java 25 Coordinator core & auth self-tests (see [`backend/gpumesh-server/BUILD_LOCAL.md`](../../backend/gpumesh-server/BUILD_LOCAL.md)):

   > **Note:** `CoordinatorHttpServer` currently exposes its Java library entrypoint `new CoordinatorHttpServer(orchestrator, bindHost, port, new ControlPlaneAuth.AuthConfig(bearerToken, manifestHmacKey))` and is exercised by `HttpControlPlaneSelfTest` until Spring Boot CLI packaging is enabled.

   ```powershell
   $JDK = "C:\Program Files\Java\jdk-25.0.5.1\bin"
   $ROOT = "D:\GPU Project\GPUmesh\backend\gpumesh-server"
   $OUT = "$ROOT\target\local-classes"
   New-Item -ItemType Directory -Force -Path $OUT | Out-Null

   & "$JDK\javac.exe" --release 25 -Xlint:all -Werror -d $OUT `
     "$ROOT\src\main\java\com\gpumesh\model\DomainTypes.java" `
     "$ROOT\src\main\java\com\gpumesh\security\ControlPlaneAuth.java" `
     "$ROOT\src\main\java\com\gpumesh\telemetry\TelemetryHub.java" `
     "$ROOT\src\main\java\com\gpumesh\scheduler\PipelineScheduler.java" `
     "$ROOT\src\main\java\com\gpumesh\tokenizer\TokenizerService.java" `
     "$ROOT\src\main\java\com\gpumesh\tokenizer\SidecarTokenizerService.java" `
     "$ROOT\src\main\java\com\gpumesh\control\JobOrchestrator.java" `
     "$ROOT\src\main\java\com\gpumesh\api\CoordinatorHttpServer.java" `
     "$ROOT\src\test\java\com\gpumesh\ControlPlaneSelfTest.java" `
     "$ROOT\src\test\java\com\gpumesh\HttpControlPlaneSelfTest.java"

   & "$JDK\java.exe" -cp $OUT com.gpumesh.ControlPlaneSelfTest
   & "$JDK\java.exe" -cp $OUT com.gpumesh.HttpControlPlaneSelfTest
   ```

### Step 3: PC-B Verification (Artifact Auth, Manifest HMAC, Coordinator & Worker/Agent)

Set `$PC_A_IP`, `$ARTIFACT_TOKEN`, `$CONTROL_TOKEN`, and `$MANIFEST_KEY` on PC-B, then run:

1. **Verify Artifact Server rejects unauthenticated requests (`401` + `WWW-Authenticate`):**

   ```powershell
   $PC_A_IP = "192.168.1.10"
   $MODEL_ID = "Llama-3.2-1B-Instruct"  # Subdirectory under --root on PC-A

   curl.exe -i "http://${PC_A_IP}:8081/artifacts/${MODEL_ID}/manifest.json"
   # Expected: HTTP/1.1 401 Unauthorized
   #           WWW-Authenticate: Bearer realm="gpumesh-artifacts"
   ```

2. **Verify authenticated `manifest.json` download + `X-GPUmesh-Manifest-HMAC` verification:**

   ```powershell
   curl.exe -sS -D manifest_headers.txt -o manifest.json `
     -H "Authorization: Bearer $ARTIFACT_TOKEN" `
     "http://${PC_A_IP}:8081/artifacts/${MODEL_ID}/manifest.json"

   python -c @"
   import hashlib, hmac, pathlib
   hdrs = dict(line.split(':', 1) for line in pathlib.Path('manifest_headers.txt').read_text().splitlines() if ':' in line)
   got = {k.strip().lower(): v.strip() for k, v in hdrs.items()}['x-gpumesh-manifest-hmac']
   exp = hmac.new(b'$MANIFEST_KEY', pathlib.Path('manifest.json').read_bytes(), hashlib.sha256).hexdigest()
   assert hmac.compare_digest(got, exp), f'HMAC mismatch: {got} != {exp}'
   print('PASS manifest HMAC verified:', got)
   "@
   ```

3. **Verify authenticated `206 Partial Content` byte-range fetch on a GGUF shard:**

   ```powershell
   curl.exe -i -H "Authorization: Bearer $ARTIFACT_TOKEN" -H "Range: bytes=0-63" `
     "http://${PC_A_IP}:8081/artifacts/${MODEL_ID}/${MODEL_ID}.gguf"
   # Expected: HTTP/1.1 206 Partial Content and Content-Range: bytes 0-63/<total_bytes>
   ```

4. **Verify Coordinator Auth & Stale Worker Sweep (when Coordinator is running on `${PC_A_IP}:8080`):**

   ```powershell
   # Unauthenticated /api/v1/health stays open (200 OK)
   curl.exe -fsS "http://${PC_A_IP}:8080/api/v1/health"

   # /api/v1/workers requires Bearer token (401 without, 200 with)
   curl.exe -i "http://${PC_A_IP}:8080/api/v1/workers"
   curl.exe -fsS -H "Authorization: Bearer $CONTROL_TOKEN" "http://${PC_A_IP}:8080/api/v1/workers"
   ```

5. **Verify C++ P2P Worker (`gpumesh_mock_worker.exe`) and `.NET 10` `GPUmesh.Agent` / `GPUmesh.Security` suites on PC-B:**

   ```powershell
   # C++ compute-engine tests (including peer_auth & transport)
   ctest --test-dir "D:\GPU Project\GPUmesh\compute-engine\build" --output-on-failure

   # Two-PC P2P mock worker check (run LAST on PC-A :5001, then FIRST on PC-B :5000)
   # On PC-A:
   #   .\compute-engine\build\gpumesh_mock_worker.exe --id w-last --role LAST --host 192.168.1.10 --port 5001 --next-host 192.168.1.20 --next-port 5000 --start-layer 2 --end-layer 3 --max-tokens 4 --auto-exit-after-session
   # On PC-B:
   #   .\compute-engine\build\gpumesh_mock_worker.exe --id w-first --role FIRST --host 192.168.1.20 --port 5000 --next-host 192.168.1.10 --next-port 5001 --start-layer 0 --end-layer 1 --prompt-tokens 1,2,3 --max-tokens 4 --auto-exit-after-session

   # .NET 10 Desktop Agent & Security modules
   dotnet test "D:\GPU Project\GPUmesh\tests\unit\desktop\GPUmesh.Modules.Tests\GPUmesh.Modules.Tests.csproj"
   dotnet test "D:\GPU Project\GPUmesh\tests\unit\desktop\GPUmesh.App.Tests\GPUmesh.App.Tests.csproj"
   ```

---

## 4. Cleanup / Hardening Checklist

- Rotate `--auth-token`, `--manifest-hmac-key`, Coordinator bearer token, and P2P HMAC secrets if captured in terminal history or logs.
- Remove temporary `manifest.json` / `manifest_headers.txt` files created during Step 3.
- Confirm Windows Firewall rules are restricted to `-Profile Private` and explicit peer LAN IPs rather than `Any`.
