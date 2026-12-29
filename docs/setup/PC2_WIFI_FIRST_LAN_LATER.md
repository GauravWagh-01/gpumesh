# Second PC Setup Guide - Wi-Fi First, Wired LAN Later

This guide connects PC-B (second PC, Docker container) to PC-A (Coordinator) over Wi-Fi first, checks the mTLS control plane, and then moves PC-B to wired Ethernet.

Read [PC2_DOCKER_INSTALL.md](PC2_DOCKER_INSTALL.md) first to install Docker and build the `gpumesh-worker:2.1` image on PC-B.

**Assumptions used in examples:**

- PC-A is Windows, repository at `D:\GPU Project\GPUmesh`.
- PC-B can be Windows or Linux. Commands for PC-B use PowerShell; Linux equivalents are noted where they differ.
- Replace every `<...>` placeholder with your real IP address, token, or pin.

---

## 1. What works now

| Item | Expected result |
|---|---|
| Enrollment with one-time token and CA pin | PC-B gets a node certificate and saves it in the Docker volume. |
| mTLS NodeControl connection | TLS 1.3 connection from PC-B to PC-A port 8443. |
| Heartbeat | PC-B appears as `READY` in `GET /api/v1/nodes`; `lastHeartbeatSeq` increases. |
| Drain, resume, revoke, rotate | Admin API calls on PC-A reach the PC-B node. |
| Container restart | Reuses the saved identity; no new token needed. |
| Coordinator restart | Old identity is invalid because the CA is new; enroll again. |
| Node certificate lifetime | 7 days. Re-enroll after expiry. |
| Model inference on PC-B | Not part of this setup. `CoordinatorMain` runs its workers on PC-A. |

The optional cross-PC P2P mock inference test (the v1.2 data path that works today) is in Section 8.

---

## 2. Checklist

- [ ] PC-A and PC-B are on the same Wi-Fi network (same router or one is a hotspot).
- [ ] Docker is installed and running on PC-B, and `gpumesh-worker:2.1` is built.
- [ ] PC-A has `compute-engine\build\gpumesh_mock_worker.exe` and compiled Java classes.
- [ ] You can open Administrator PowerShell on PC-A for firewall rules.
- [ ] Wi-Fi network profile is **Private** on both PCs.

---

## 3. Phase 1 - Prepare PC-A on Wi-Fi

### 3.1 Find PC-A Wi-Fi IP and set the profile to Private

Run in Administrator PowerShell on PC-A:

```powershell
Set-NetConnectionProfile -InterfaceAlias "Wi-Fi" -NetworkCategory Private
Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object { $_.InterfaceAlias -match "Wi-Fi" } |
  Select-Object InterfaceAlias, IPAddress, PrefixLength
```

Write down the IP address. The examples below use `192.168.1.10`:

```powershell
$PC_A_WIFI_IP = "192.168.1.10"
```

Check the Wi-Fi interface name if yours is not `Wi-Fi`:

```powershell
Get-NetAdapter | Where-Object { $_.Status -eq "Up" } | Select-Object Name, InterfaceDescription
```

### 3.2 Confirm PC-A builds

The Coordinator needs Java classes and the mock worker executable.

Java classes (run as Administrator or normal PowerShell; adapt the JDK path if needed):

```powershell
Set-Location "D:\GPU Project\GPUmesh"
$JDK = "C:\Program Files\Java\jdk-25.0.5.1\bin"
$ROOT = "D:\GPU Project\GPUmesh\backend\gpumesh-server"
$OUT = "$ROOT\target\local-classes"
New-Item -ItemType Directory -Force -Path $OUT | Out-Null
$SRCS = Get-ChildItem "$ROOT\src\main\java" -Recurse -Filter *.java | ForEach-Object FullName
& "$JDK\javac.exe" --release 25 -Xlint:all -Werror -d $OUT $SRCS
Test-Path "$OUT\com\gpumesh\CoordinatorMain.class"
```

The last line must print `True`. If the classes already exist from an earlier build, you can skip this step.

Mock worker: check the file exists:

```powershell
Test-Path "D:\GPU Project\GPUmesh\compute-engine\build\gpumesh_mock_worker.exe"
```

If it is missing, build it (run in Git Bash or with MSYS2 UCRT64 `bin` in `PATH`, see `README.md`):

```powershell
cmake -S compute-engine -B compute-engine\build -G "MinGW Makefiles"
cmake --build compute-engine\build --target gpumesh_mock_worker -j 4
```

The write step copies the matching MSYS2 runtime DLLs next to the executable automatically.

### 3.3 Open PC-A firewall for PC-B only

Run in Administrator PowerShell on PC-A. Get PC-B's current Wi-Fi IP first (Section 4.1 shows how), then use it here:

```powershell
$PC_B_WIFI_IP = "192.168.1.20"   # replace with PC-B Wi-Fi IPv4

Remove-NetFirewallRule -DisplayName "GPUmesh PC-A Coordinator HTTP" -ErrorAction SilentlyContinue
Remove-NetFirewallRule -DisplayName "GPUmesh PC-A NodeControl mTLS" -ErrorAction SilentlyContinue

New-NetFirewallRule -DisplayName "GPUmesh PC-A Coordinator HTTP" `
  -Direction Inbound -Protocol TCP -LocalPort 8080 `
  -RemoteAddress $PC_B_WIFI_IP -Profile Private -Action Allow

New-NetFirewallRule -DisplayName "GPUmesh PC-A NodeControl mTLS" `
  -Direction Inbound -Protocol TCP -LocalPort 8443 `
  -RemoteAddress $PC_B_WIFI_IP -Profile Private -Action Allow
```

These rules allow only PC-B's IP, only on the Private profile, only for the two ports used by this guide.

Notes:

- If PC-B gets a new IP later (DHCP lease change, or the switch to LAN), update the rule with `Set-NetFirewallRule -DisplayName ... -RemoteAddress <new IP>`.
- On a trusted home Private network, you can use `-RemoteAddress LocalSubnet` instead of one IP. Never use the Public profile.
- Ports `8444` (optional artifact server) and `5000-5004` (optional P2P test) are covered in Sections 7 and 8.

### 3.4 Start the Coordinator bound to the Wi-Fi IP

Open a PowerShell window on PC-A and keep it open:

```powershell
Set-Location "D:\GPU Project\GPUmesh"
$PC_A_WIFI_IP = "192.168.1.10"
& "C:\Program Files\Java\jdk-25.0.5.1\bin\java.exe" `
  -cp "D:\GPU Project\GPUmesh\backend\gpumesh-server\target\local-classes" `
  com.gpumesh.CoordinatorMain `
  --host $PC_A_WIFI_IP --port 8080 `
  --mode mock --workers 4 --total-layers 4 `
  --mock-worker "D:\GPU Project\GPUmesh\compute-engine\build\gpumesh_mock_worker.exe" `
  --mtls-port 8443
```

Expected output includes:

```text
GPUmesh Coordinator 2.1.0 started
  URL:       http://192.168.1.10:8080
  mTLS:      192.168.1.10:8443
  CA pin:    <64 hex characters>
```

Important:

- `--host` must be the PC-A IP address that PC-B can reach. Do not use `127.0.0.1` and do not use `0.0.0.0`, because the enrollment token response uses this host in `coordinatorAddress`.
- Keep this window open. Pressing `Ctrl+C` stops the Coordinator.
- Each start creates a new in-memory CA. After a Coordinator restart, PC-B must enroll again with a new token and pin.

Check from PC-A itself:

```powershell
Invoke-RestMethod "http://192.168.1.10:8080/api/v1/cluster/status"
```

---

## 4. Phase 2 - Check PC-B Wi-Fi and Docker

### 4.1 Connect PC-B to the same Wi-Fi

On PC-B (Administrator PowerShell):

```powershell
Set-NetConnectionProfile -InterfaceAlias "Wi-Fi" -NetworkCategory Private
Get-NetIPAddress -AddressFamily IPv4 |
  Where-Object { $_.InterfaceAlias -match "Wi-Fi" } |
  Select-Object InterfaceAlias, IPAddress
```

Write down PC-B's Wi-Fi IP and use it for the firewall rule in Section 3.3.

### 4.2 Test the network path

On PC-B:

```powershell
ping.exe -n 4 192.168.1.10
Test-NetConnection 192.168.1.10 -Port 8080
Test-NetConnection 192.168.1.10 -Port 8443
```

Both `Test-NetConnection` calls must show `TcpTestSucceeded : True`.

If ping or ports fail:

- Confirm both PCs are on the same subnet (first three numbers of the IP address usually match).
- Some routers enable "AP isolation" or "guest network isolation". Turn it off, or use a Windows mobile hotspot from PC-A and connect PC-B to it.
- Confirm the PC-A firewall rules exist and the PC-B IP matches:

  ```powershell
  Get-NetFirewallRule -DisplayName "GPUmesh PC-A *" | Get-NetFirewallAddressFilter
  ```

### 4.3 Confirm Docker on PC-B

```powershell
docker --version
docker compose version
docker images gpumesh-worker
```

If the image is missing, follow [PC2_DOCKER_INSTALL.md](PC2_DOCKER_INSTALL.md) Section 4 and Section 5.

---

## 5. Phase 3 - Enroll PC-B over Wi-Fi

### 5.1 Mint a one-time token on PC-A

Run on PC-A (the Coordinator must be running):

```powershell
$PC_A_WIFI_IP = "192.168.1.10"
$tok = Invoke-RestMethod -Method Post `
  -Uri "http://${PC_A_WIFI_IP}:8080/api/v1/nodes/enrollment-tokens" `
  -ContentType "application/json" `
  -Body '{"createdBy":"pc-b-docker"}'
$tok | Format-List token, caFingerprintSha256, expiresAt
```

Copy three values:

- `token` - one-time join token.
- `caFingerprintSha256` - 64 hex character CA pin.
- `expiresAt` - the token expires 15 minutes after it is minted.

The token is single-use. If it expires or is consumed, mint a new one. After 10 failed enroll attempts, the service rate limits for 1 minute.

### 5.2 Create `.env` on PC-B

On PC-B, go to the worker deployment folder:

```powershell
Set-Location "C:\path\to\GPUmesh\deploy\docker\worker"
Copy-Item .env.example .env
notepad .env
```

Fill these values (example):

```dotenv
GPUMESH_COORDINATOR_HOST=192.168.1.10
GPUMESH_HTTP_PORT=8080
GPUMESH_MTLS_PORT=8443
GPUMESH_JOIN_TOKEN=<paste token here>
GPUMESH_CA_PIN=<paste caFingerprintSha256 here>
GPUMESH_NODE_NAME=pc-b-wifi
GPUMESH_PLATFORM=linux-docker
```

Save the file. Do not add quotes unless the value has spaces.

On Linux, use `cp .env.example .env` and `nano .env`.

### 5.3 Start the container

From `deploy\docker\worker` on PC-B:

```powershell
docker compose up -d --build
docker compose ps
docker compose logs -f worker
```

Press `Ctrl+C` to stop following the logs (the container keeps running).

Expected log lines on first start:

```text
[entrypoint] Enrolling node 'pc-b-wifi' with http://192.168.1.10:8080
Enrolled node: <node-id-uuid>
Serial: <hex serial>
Expires (UTC): <date about 7 days ahead>
CA Fingerprint (SHA-256): <64 hex characters>
Identity Directory: /data/identity
[entrypoint] Starting daemon node=<node-id-uuid> mtls=192.168.1.10:8443
gpumesh-worker-daemon running on /run/gpumesh/worker.sock (worker pid=...)
```

If the log shows a TLS or connection error, see Section 9 (Troubleshooting).

### 5.4 Verify the node on PC-A

Wait 3 seconds, then run on PC-A:

```powershell
$PC_A_WIFI_IP = "192.168.1.10"
$nodes = Invoke-RestMethod "http://${PC_A_WIFI_IP}:8080/api/v1/nodes"
$nodes.nodes | Select-Object nodeId, state, platform, lastHeartbeatSeq, activeCertSerial | Format-List
```

Expected result:

- One node with `state : READY`.
- `platform : linux` (the container binary reports Linux).
- `nodeId` is the UUID printed in the PC-B log.
- `lastHeartbeatSeq` increases every second. Check again after a few seconds:

```powershell
Start-Sleep -Seconds 3
(Invoke-RestMethod "http://${PC_A_WIFI_IP}:8080/api/v1/nodes").nodes |
  Select-Object nodeId, state, lastHeartbeatSeq
```

### 5.5 Test drain and resume (optional but recommended)

On PC-A:

```powershell
$id = (Invoke-RestMethod "http://${PC_A_WIFI_IP}:8080/api/v1/nodes").nodes[0].nodeId
Invoke-RestMethod -Method Post `
  -Uri "http://${PC_A_WIFI_IP}:8080/api/v1/nodes/$id/drain" `
  -ContentType "application/json" -Body '{"deadlineSeconds":30}'
Start-Sleep -Seconds 2
(Invoke-RestMethod "http://${PC_A_WIFI_IP}:8080/api/v1/nodes/$id") | Select-Object nodeId, state
Invoke-RestMethod -Method Post `
  -Uri "http://${PC_A_WIFI_IP}:8080/api/v1/nodes/$id/resume" `
  -ContentType "application/json" -Body '{}'
Start-Sleep -Seconds 2
(Invoke-RestMethod "http://${PC_A_WIFI_IP}:8080/api/v1/nodes/$id") | Select-Object nodeId, state
```

Expected states: `DRAINING`, then `READY`.

### 5.6 Test container restart without a new token

On PC-B:

```powershell
docker compose restart worker
docker compose logs --tail 20 worker
```

Expected log:

```text
[entrypoint] Starting daemon node=<same node-id> mtls=192.168.1.10:8443
```

There is no `Enrolling node` line. The entrypoint reads the saved identity and CA pin from `/data/identity`. Check on PC-A that the node returns to `READY` with a growing `lastHeartbeatSeq`.

Optional cleanup: after a successful enrollment you can delete the `GPUMESH_JOIN_TOKEN` line from `.env` on PC-B so the used token is not kept on disk.

### 5.7 What to do when the Coordinator restarts

`CoordinatorMain` creates its CA in memory each time it starts. After a Coordinator restart:

1. On PC-B, remove the old identity volume:

   ```powershell
   docker compose down -v
   ```

2. On PC-A, mint a new token and pin (Section 5.1).
3. Update `GPUMESH_JOIN_TOKEN` and `GPUMESH_CA_PIN` in `.env` on PC-B.
4. Start again:

   ```powershell
   docker compose up -d
   ```

You can repeat this test on purpose to prove enrollment recovery.

---

## 6. Phase 4 - Move PC-B to wired LAN later

Use this section after Wi-Fi works. You can move only PC-B to Ethernet and keep PC-A on Wi-Fi, or move both PCs to Ethernet. Case A is simpler.

### Case A - PC-B moves to Ethernet, PC-A stays on Wi-Fi

1. Plug the Ethernet cable into PC-B and the same router. Disconnect PC-B Wi-Fi if you want to be sure traffic uses Ethernet:

   ```powershell
   netsh wlan disconnect
   ```

2. On PC-B, find the new wired IP and set the Ethernet profile to Private:

   ```powershell
   Get-NetConnectionProfile | Select-Object InterfaceAlias, Name, NetworkCategory
   Get-NetIPAddress -AddressFamily IPv4 |
     Where-Object { $_.InterfaceAlias -match "Ethernet|以太网" } |
     Select-Object InterfaceAlias, IPAddress
   Set-NetConnectionProfile -InterfaceAlias "Ethernet" -NetworkCategory Private
   ```

   Write down the wired IP (example `192.168.1.21`).

3. Test the path to PC-A:

   ```powershell
   ping.exe -n 4 192.168.1.10
   Test-NetConnection 192.168.1.10 -Port 8080
   Test-NetConnection 192.168.1.10 -Port 8443
   ```

4. On PC-A, update the firewall rules to PC-B's wired IP (Administrator PowerShell):

   ```powershell
   $PC_B_LAN_IP = "192.168.1.21"
   Set-NetFirewallRule -DisplayName "GPUmesh PC-A Coordinator HTTP" -RemoteAddress $PC_B_LAN_IP
   Set-NetFirewallRule -DisplayName "GPUmesh PC-A NodeControl mTLS" -RemoteAddress $PC_B_LAN_IP
   ```

5. On PC-B, restart the container so it opens a fresh connection over Ethernet:

   ```powershell
   Set-Location "C:\path\to\GPUmesh\deploy\docker\worker"
   docker compose restart worker
   ```

   If PC-A IP did not change and the Coordinator was not restarted, the saved identity is still valid. No new token is needed.

6. Verify on PC-A:

   ```powershell
   (Invoke-RestMethod "http://192.168.1.10:8080/api/v1/nodes").nodes |
     Select-Object nodeId, state, lastHeartbeatSeq
   ```

   The node must return to `READY` with a growing heartbeat.

### Case B - Both PCs move to Ethernet

The PC-A IP may change when it moves from Wi-Fi to Ethernet. Do these steps:

1. On PC-A, find the new Ethernet IP (Administrator PowerShell):

   ```powershell
   Set-NetConnectionProfile -InterfaceAlias "Ethernet" -NetworkCategory Private
   Get-NetIPAddress -AddressFamily IPv4 |
     Where-Object { $_.InterfaceAlias -match "Ethernet|以太网" } |
     Select-Object InterfaceAlias, IPAddress
   ```

2. Stop the old Coordinator window on PC-A (`Ctrl+C`), then start it again with the new Ethernet IP:

   ```powershell
   Set-Location "D:\GPU Project\GPUmesh"
   $PC_A_LAN_IP = "192.168.1.10"   # new PC-A Ethernet IP
   & "C:\Program Files\Java\jdk-25.0.5.1\bin\java.exe" `
     -cp "D:\GPU Project\GPUmesh\backend\gpumesh-server\target\local-classes" `
     com.gpumesh.CoordinatorMain `
     --host $PC_A_LAN_IP --port 8080 `
     --mode mock --workers 4 --total-layers 4 `
     --mock-worker "D:\GPU Project\GPUmesh\compute-engine\build\gpumesh_mock_worker.exe" `
     --mtls-port 8443
   ```

3. Update the PC-A firewall rules to PC-B's Ethernet IP (new variable name):

   ```powershell
   $PC_B_LAN_IP = "192.168.1.21"
   Set-NetFirewallRule -DisplayName "GPUmesh PC-A Coordinator HTTP" -RemoteAddress $PC_B_LAN_IP
   Set-NetFirewallRule -DisplayName "GPUmesh PC-A NodeControl mTLS" -RemoteAddress $PC_B_LAN_IP
   ```

4. Because the Coordinator restarted, the CA changed. On PC-B:

   ```powershell
   Set-Location "C:\path\to\GPUmesh\deploy\docker\worker"
   docker compose down -v
   ```

5. Update `.env` on PC-B: set `GPUMESH_COORDINATOR_HOST` to the new PC-A Ethernet IP and put a fresh `GPUMESH_JOIN_TOKEN` and `GPUMESH_CA_PIN` from PC-A (Section 5.1).

6. Start and verify:

   ```powershell
   docker compose up -d --force-recreate worker
   docker compose logs --tail 30 worker
   ```

   Check `READY` and heartbeat in `/api/v1/nodes` on PC-A.

> If you only change `.env` (without `down -v`), use `docker compose up -d --force-recreate worker`. `docker compose restart worker` does not reload `.env`.

### Switch back to Wi-Fi

Reverse the steps: connect Wi-Fi, set the Wi-Fi profile to Private, update the PC-A firewall rules to PC-B's Wi-Fi IP, and run `docker compose restart worker`. If the Coordinator was restarted, re-enroll as in Section 5.7.

---

## 7. Optional - Artifact server on PC-A (mTLS)

In `v2.1-rc1`, the artifact server is a separate Python process. The PC-B mock daemon does not download model files by itself, so this step is only needed for artifact mTLS checks.

High-level steps on PC-A:

1. Enroll a local helper identity to get the cluster CA certificate file (`ca.crt.pem`):

   ```powershell
   $tok2 = Invoke-RestMethod -Method Post `
     -Uri "http://${PC_A_WIFI_IP}:8080/api/v1/nodes/enrollment-tokens" `
     -ContentType "application/json" -Body '{"createdBy":"pc-a-artifact"}'
   & "D:\GPU Project\GPUmesh\compute-engine\build\gpumesh-worker-daemon.exe" enroll `
     --coordinator "127.0.0.1:8080" --token $tok2.token --ca-pin $tok2.caFingerprintSha256 `
     --node-name "pc-a-artifact" --platform "windows" `
     --identity-dir "D:\GPU Project\GPUmesh\pc-a-artifact-identity"
   ```

2. Create a server certificate with the PC-A IP in the Subject Alternative Name:

   ```powershell
   Set-Location "D:\GPU Project\GPUmesh"
   openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes `
     -keyout artifact_server.key.pem -out artifact_server.crt.pem -days 1 `
     -subj "/CN=$PC_A_WIFI_IP" `
     -addext "subjectAltName=IP:$PC_A_WIFI_IP" `
     -addext "extendedKeyUsage=serverAuth" `
     -addext "keyUsage=digitalSignature"
   ```

3. Start the artifact server on PC-A (root must contain `<model_id>/` folders with manifest and shards):

   ```powershell
   python infrastructure\scripts\artifact_server.py `
     --root "D:\GPU Project\GPUmesh\models\artifacts" `
     --host $PC_A_WIFI_IP --port 8444 --quiet `
     --tls-cert artifact_server.crt.pem --tls-key artifact_server.key.pem `
     --tls-ca "D:\GPU Project\GPUmesh\pc-a-artifact-identity\ca.crt.pem" `
     --require-spiffe-prefix "spiffe://gpumesh/gpumesh-local/node/"
   ```

4. Allow port 8444 from PC-B on the Private profile:

   ```powershell
   New-NetFirewallRule -DisplayName "GPUmesh PC-A Artifact mTLS" `
     -Direction Inbound -Protocol TCP -LocalPort 8444 `
     -RemoteAddress $PC_B_LAN_IP -Profile Private -Action Allow
   ```

The client certificate and CA files created by the PC-B enrollment are in the Docker volume `gpumesh_identity` (paths `/data/identity/node.crt.pem`, `/data/identity/node.key.pem`, `/data/identity/ca.crt.pem`). The existing `full_stack_mtls_smoke.py` and `docs/security/M6_REMOTE_WORKERS.md` show the full mTLS Range fetch check on one machine.

---

## 8. Optional - Cross-PC P2P mock inference test (v1.2 path)

The v2.1 daemon container does not run model layers on PC-B yet. To test real cross-PC inference traffic today, use the v1.2 P2P mock worker path from `docs/security/M6_REMOTE_WORKERS.md` Section 3 Step 5.

On both PCs, allow TCP `5000-5004` from the other PC's IP on the Private profile only:

```powershell
# PC-A: replace with PC-B IP
New-NetFirewallRule -DisplayName "GPUmesh P2P Data Plane" -Direction Inbound `
  -Protocol TCP -LocalPort 5000-5004 -RemoteAddress $PC_B_LAN_IP -Profile Private -Action Allow
```

```powershell
# PC-B: replace with PC-A IP
New-NetFirewallRule -DisplayName "GPUmesh P2P Data Plane" -Direction Inbound `
  -Protocol TCP -LocalPort 5000-5004 -RemoteAddress $PC_A_WIFI_IP -Profile Private -Action Allow
```

Then start the LAST stage on PC-A first, and the FIRST stage on PC-B second:

```powershell
# PC-A (PowerShell) - LAST worker listens on 192.168.1.10:5001 and sends back to PC-B:5000
.\compute-engine\build\gpumesh_mock_worker.exe --id w-last --role LAST `
  --host 192.168.1.10 --port 5001 --next-host 192.168.1.20 --next-port 5000 `
  --start-layer 2 --end-layer 3 --max-tokens 4 --auto-exit-after-session
```

```powershell
# PC-B (PowerShell) - FIRST worker listens on 192.168.1.20:5000 and sends to PC-A:5001
.\compute-engine\build\gpumesh_mock_worker.exe --id w-first --role FIRST `
  --host 192.168.1.20 --port 5000 --next-host 192.168.1.10 --next-port 5001 `
  --start-layer 0 --end-layer 1 --prompt-tokens 1,2,3 --max-tokens 4 --auto-exit-after-session
```

Replace the IP addresses with the current Wi-Fi or LAN addresses. PC-B needs the Windows `gpumesh_mock_worker.exe` and its runtime DLLs (copy them from PC-A `compute-engine\build\`) for this optional test. This is the v1.2 P2P mock path, not the Docker daemon path. See `docs/security/M6_REMOTE_WORKERS.md` for the optional mutual HMAC P2P secret flags and output checks.

---

## 9. Troubleshooting

| Symptom | Check | Fix |
|---|---|---|
| `GPUMESH_COORDINATOR_HOST is required` in container logs | `.env` exists and is loaded | Copy `.env.example` to `.env` in `deploy\docker\worker` and set the PC-A IP. |
| `No node identity ... Set GPUMESH_JOIN_TOKEN and GPUMESH_CA_PIN` | First start needs both values | Mint a token on PC-A and fill both values in `.env`. |
| `Error enrolling node: ... token` | Token expired or already used | Mint a new token (15 minute TTL, single use) and update `.env`. Wait 1 minute if rate limited. |
| `CA certificate fingerprint mismatch` | Pin does not match the current Coordinator | Copy `caFingerprintSha256` from the same token response. Do not reuse a pin from before a Coordinator restart. |
| `Error connecting to coordinator mTLS` | Reachability, firewall, CA pin | Run `Test-NetConnection <PC_A_IP> -Port 8443` on PC-B. Confirm PC-A firewall rule uses PC-B's current IP and profile Private. Confirm the Coordinator is still running. |
| Node is `OFFLINE` or missing in `/api/v1/nodes` | Container state and logs | Run `docker compose ps` and `docker compose logs --tail 50 worker` on PC-B. Restart the container. If the Coordinator restarted, re-enroll (Section 5.7). |
| Works on Wi-Fi but not after LAN switch | PC-B IP changed, firewall still has old IP | Update the PC-A firewall rules with the new PC-B IP (Section 6), then `docker compose restart worker`. |
| Changed `.env` but container uses old IP | `restart` does not reload `.env` | Run `docker compose up -d --force-recreate worker`. |
| Port 8080 or 8443 already in use on PC-A | Another server is running | Stop the other process, or pick other ports with `--port` / `--mtls-port` and update `GPUMESH_HTTP_PORT` / `GPUMESH_MTLS_PORT` in `.env`. |
| Docker build cannot download packages | PC-B internet or DNS | Check internet on PC-B, restart Docker Desktop, then rebuild. Use the offline option in the install guide if needed. |
| Docker build fails on `libssl-dev` | apt repository unreachable | Retry the build. Confirm the base image `ubuntu:24.04` pulled correctly. |

Useful commands:

```powershell
# PC-B
docker compose ps
docker compose logs --tail 100 worker
docker compose exec worker cat /data/identity/node_id
docker compose exec worker ls -l /data/identity

# PC-A
Invoke-RestMethod "http://$PC_A_WIFI_IP:8080/api/v1/nodes" | ConvertTo-Json -Depth 5
Get-NetFirewallRule -DisplayName "GPUmesh PC-A *" | Get-NetFirewallAddressFilter
```

---

## 10. Security and cleanup

- Use only a trusted Wi-Fi network with WPA2 or WPA3 (home router or PC-A mobile hotspot). Enrollment runs over plain HTTP, and the token is sent in that request. The CA pin check protects the certificate exchange, not the join token.
- On shared, campus, or public Wi-Fi, place the connection in a trusted VPN or use wired LAN only.
- Keep firewall rules on the Private profile and scoped to PC-B's IP (or `LocalSubnet` on a trusted Private network). Never open the Public profile.
- `.env` contains the join token. Do not commit it, copy it to other PCs, or paste it in chat. It is ignored by Git.
- The Docker volume `gpumesh_identity` contains the node private key (`node.key.pem`). Do not share the volume or its files. If a PC-B identity is lost or exposed, revoke the node on PC-A:

  ```powershell
  Invoke-RestMethod -Method Post -Uri "http://${PC_A_WIFI_IP}:8080/api/v1/nodes/<node-id>/revoke"
  ```

- Remove the firewall rules when you no longer need them:

  ```powershell
  Remove-NetFirewallRule -DisplayName "GPUmesh PC-A Coordinator HTTP"
  Remove-NetFirewallRule -DisplayName "GPUmesh PC-A NodeControl mTLS"
  Remove-NetFirewallRule -DisplayName "GPUmesh PC-A Artifact mTLS" -ErrorAction SilentlyContinue
  ```

- Stop and clean PC-B:

  ```powershell
  Set-Location "C:\path\to\GPUmesh\deploy\docker\worker"
  docker compose down -v
  ```

- Rotate secrets: mint new tokens each time. Tokens are single-use, so a leaked unused token is useless after it is used or after 15 minutes.

---

## 11. Quick checklist

**PC-A (Wi-Fi)**
1. Set Wi-Fi profile to Private and get PC-A IP.
2. Build Java classes and `gpumesh_mock_worker.exe`.
3. Add Private firewall rules for TCP 8080 and 8443 from PC-B's IP.
4. Start `CoordinatorMain --host <PC_A_IP> --port 8080 --mtls-port 8443`.
5. Mint token: `POST http://<PC_A_IP>:8080/api/v1/nodes/enrollment-tokens`.

**PC-B (Wi-Fi, Docker)**
6. Join the same Wi-Fi, set profile Private, test ports 8080 and 8443.
7. Install Docker and build `gpumesh-worker:2.1`.
8. Put PC-A IP, token, and CA pin in `deploy\docker\worker\.env`.
9. Run `docker compose up -d --build` and check logs.
10. Verify `READY` and growing heartbeat on PC-A; test drain/resume and container restart.

**PC-B (wired LAN later)**
11. Plug Ethernet, get new IP, set Ethernet profile Private, test ports.
12. Update PC-A firewall rules to the new PC-B IP.
13. Run `docker compose restart worker` (or re-enroll if the Coordinator restarted) and verify `READY`.
