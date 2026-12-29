# Second PC (PC-B) Docker Installation Guide

This guide installs Docker on the second PC (PC-B) and builds the GPUmesh worker image.
After this guide, go to [PC2_WIFI_FIRST_LAN_LATER.md](PC2_WIFI_FIRST_LAN_LATER.md) to connect PC-B to PC-A over Wi-Fi first and wired LAN later.

PC-A is the Windows machine that runs the Coordinator. PC-B can be a Windows PC (Docker Desktop) or a Linux PC (Docker Engine). Both use the same Linux container image.

---

## 1. What the PC-B container does

The container runs two binaries:

- `gpumesh-worker-daemon` - enrolls with PC-A, keeps an mTLS connection to the Coordinator, and sends heartbeats.
- `gpumesh_mock_worker` - the local worker process that the daemon supervises.

The container makes outbound connections only. It does not publish any inbound port.

| Item | Status with this image |
|---|---|
| One-time token enrollment with CA pin check | Works |
| mTLS NodeControl connection (TLS 1.3) | Works |
| Node heartbeat and `READY` state in `/api/v1/nodes` | Works |
| Drain, resume, revoke, and rotate admin APIs | Works |
| Saving the node identity in a Docker volume across container restarts | Works |
| Running model layers on PC-B through the v2.1 Coordinator | Not yet wired in `v2.1-rc1` |

In `v2.1-rc1`, `CoordinatorMain` runs its inference workers on PC-A. The PC-B daemon joins the cluster control plane and proves enrollment, mTLS identity, heartbeats, and node management over the network. Remote inference dispatch to daemon workers is still an open Target 5 item.

The node certificate is valid for 7 days. The Coordinator CA is created in memory each time `CoordinatorMain` starts. When the Coordinator restarts, its CA changes. PC-B must then remove its old identity and enroll again (see the Wi-Fi/LAN guide).

---

## 2. PC-B requirements

- Windows 10/11 64-bit with virtualization enabled, or Linux (Ubuntu 22.04/24.04 or similar).
- 4 GB RAM minimum (8 GB recommended). The mock worker container is small.
- About 2 GB free disk space for the image, build cache, and sources.
- Internet access on PC-B for the first build (Docker pulls `ubuntu:24.04` and installs `cmake`, `g++`, and `libssl-dev` inside the build stage).
- No GPU is needed for this mock worker image. GPU passthrough is not part of this setup.

### If PC-B is an older PC with 32-bit Windows

Docker Desktop needs 64-bit Windows. If **System type** shows `32-bit operating system, x64-based processor`, Docker Desktop cannot be installed. The CPU is still x64, so install 64-bit Linux instead:

1. Install Ubuntu Server 24.04 amd64 (no desktop) on PC-B. Use Option B in Section 3.
2. Do not build the image on a 4 GB PC. Build it on PC-A and copy the image file (Section 8). The C++ compile can run out of memory on 4 GB.
3. Copy `deploy/docker/worker/` and the image tar to PC-B. Run `docker load -i gpumesh-worker-2.1.tar`, then start with `docker compose up -d --no-build`.
4. A PC with no CUDA or Vulkan GPU (for example Intel HD Graphics 3000) can join as a control-plane node only. It cannot run GPU inference for Target 5.

---

## 3. Install Docker on PC-B

### Option A - Windows (Docker Desktop)

1. Check virtualization. Open Task Manager, go to **Performance > CPU**, and check **Virtualization: Enabled**. If it is disabled, enable Intel VT-x or AMD-V in the BIOS/UEFI first.
2. Install WSL 2. Open PowerShell as Administrator and run:

   ```powershell
   wsl --install
   ```

   Restart the PC if the command asks for it.

3. Install Docker Desktop with `winget` (Administrator PowerShell):

   ```powershell
   winget install -e --id Docker.DockerDesktop
   ```

   Alternative: download the installer from <https://www.docker.com/products/docker-desktop/> and run it.

4. Start **Docker Desktop** after the install. Wait until the status bar shows **Engine running**.
5. In Docker Desktop, open **Settings > General** and keep **Use the WSL 2 based engine** checked. In **Settings > Resources > WSL integration**, keep your default WSL distribution enabled if you use WSL.
6. Open a new PowerShell window and verify:

   ```powershell
   docker --version
   docker compose version
   docker run --rm hello-world
   ```

   The last command prints a "Hello from Docker" message.

If `docker` is not found, close all terminals and open a new PowerShell. If Docker Desktop shows a WSL error, run `wsl --update` in Administrator PowerShell and restart Docker Desktop.

### Option B - Linux (Docker Engine)

For Ubuntu 22.04/24.04:

```bash
sudo apt-get update
sudo apt-get install -y docker.io docker-compose-v2
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

Log out and log in again so the group change applies, then verify:

```bash
docker --version
docker compose version
docker run --rm hello-world
```

If `docker-compose-v2` is not available on your distribution, install Docker's official Compose plugin package `docker-compose-plugin` from Docker's apt repository.

---

## 4. Copy the project to PC-B

The Docker image builds from source. The Docker build context must be the repository root because `deploy/docker/worker/docker-compose.yml` uses `context: ../../..`.

Choose one method:

### Method 1 - Copy the repository folder

Copy the GPUmesh folder from PC-A to PC-B (USB drive or network share). Use `robocopy` from PC-A to skip large folders that the image does not need:

```powershell
# E: is the USB drive or network share on PC-A. Change it to your drive letter.
robocopy "D:\GPU Project\GPUmesh" "E:\GPUmesh" /E /XD .git models third_party build node_modules target bin obj
```

The image build reads only these paths from the context:

- `compute-engine/` (C++ sources and `CMakeLists.txt`)
- `deploy/docker/worker/` (Dockerfile and entrypoint)
- `.dockerignore` (keeps the context small)

### Method 2 - Git clone

If PC-B can access the repository and has Git credentials:

```powershell
git clone https://github.com/GauravWagh-01/gpumesh.git
```

The project is private, so Git asks for a token or credential.

After copying, confirm the compose file exists on PC-B at:

```text
<your GPUmesh folder>\deploy\docker\worker\docker-compose.yml
```

---

## 5. Build the worker image

Run from the repository root on PC-B.

**Windows PowerShell:**

```powershell
Set-Location "C:\path\to\GPUmesh"
docker build -f deploy\docker\worker\Dockerfile -t gpumesh-worker:2.1 .
```

**Linux:**

```bash
cd ~/GPUmesh
docker build -f deploy/docker/worker/Dockerfile -t gpumesh-worker:2.1 .
```

The first build takes several minutes. It does three things:

1. Uses `ubuntu:24.04` and installs `build-essential`, `cmake`, and `libssl-dev`.
2. Builds `gpumesh-worker-daemon` and `gpumesh_mock_worker` with tests, llama.cpp, CUDA, and Vulkan turned off.
3. Copies the two binaries and the entrypoint into a small `ubuntu:24.04` runtime image with OpenSSL and a non-root user (`gpumesh`, uid 10001).

> The image must be built on a PC with Docker. The development PC-A in this project does not have Docker installed. If you want to build once on another machine, see Section 8 (offline option).

---

## 6. Check the image

```powershell
docker images gpumesh-worker
docker run --rm --entrypoint gpumesh-worker-daemon gpumesh-worker:2.1 --version
```

Expected output:

```text
gpumesh-worker-daemon 2.1.0
```

Check the files in the image:

```powershell
docker run --rm --entrypoint /bin/ls gpumesh-worker:2.1 -l /usr/local/bin
```

You should see `gpumesh-worker-daemon`, `gpumesh_mock_worker`, and `gpumesh-worker-entrypoint.sh`.

---

## 7. Files in `deploy/docker/worker/`

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage build for the worker daemon and mock worker on Ubuntu 24.04. |
| `entrypoint.sh` | On first start, enrolls with `GPUMESH_JOIN_TOKEN` + `GPUMESH_CA_PIN`. On later starts, reuses the saved identity. Then starts the daemon. |
| `docker-compose.yml` | Runs one worker container with a named volume `gpumesh_identity` for `/data/identity`. |
| `.env.example` | Template for PC-B settings. Copy it to `.env` and fill the values. `.env` is ignored by Git. |

How the entrypoint uses the environment:

| Variable | Required | Meaning |
|---|---|---|
| `GPUMESH_COORDINATOR_HOST` | Yes | PC-A IP address or DNS name. |
| `GPUMESH_HTTP_PORT` | No (8080) | PC-A HTTP port for first-time enrollment. |
| `GPUMESH_MTLS_PORT` | No (8443) | PC-A mTLS NodeControl port. |
| `GPUMESH_JOIN_TOKEN` | First start only | Single-use token from `POST /api/v1/nodes/enrollment-tokens`. |
| `GPUMESH_CA_PIN` | First start only | CA SHA-256 pin from the same token response. |
| `GPUMESH_NODE_NAME` | No | Name used during enrollment (default: container hostname). |
| `GPUMESH_PLATFORM` | No | Platform text sent during enrollment (default: `linux-docker`). |

After a successful first start, the entrypoint saves `node.key.pem`, `node.crt.pem`, `ca.crt.pem`, `node_id`, and the CA pin in `/data/identity` (the Docker volume). Later starts do not need the token. You can remove `GPUMESH_JOIN_TOKEN` from `.env` after enrollment.

The container has no published ports. Do not add `ports:` to the service for normal operation. The daemon only connects out to PC-A.

---

## 8. Offline option (no internet on PC-B)

If PC-B cannot reach the internet, build the image on a machine that has Docker and internet, then move the image file:

```powershell
# On the build machine (repository root):
docker build -f deploy\docker\worker\Dockerfile -t gpumesh-worker:2.1 .
docker save -o gpumesh-worker-2.1.tar gpumesh-worker:2.1
```

Copy `gpumesh-worker-2.1.tar` to PC-B and load it:

```powershell
docker load -i gpumesh-worker-2.1.tar
docker images gpumesh-worker
```

Then start the service without building:

```powershell
Set-Location "C:\path\to\GPUmesh\deploy\docker\worker"
docker compose up -d --no-build
```

The PC-B source copy is then not needed for the build, but keep `deploy\docker\worker\docker-compose.yml` and `.env`.

---

## 9. Update or remove the image

After you copy a newer source version to PC-B, rebuild and restart:

```powershell
Set-Location "C:\path\to\GPUmesh\deploy\docker\worker"
docker compose up -d --build
```

To stop and remove the container and its identity volume:

```powershell
docker compose down -v
```

`-v` deletes the `gpumesh_identity` volume. The next start then needs a new join token and CA pin.

Remove the image:

```powershell
docker rmi gpumesh-worker:2.1
```

On Windows, uninstall Docker Desktop from **Settings > Apps > Installed apps** if you no longer need it.

---

## 10. Next step

Continue with [PC2_WIFI_FIRST_LAN_LATER.md](PC2_WIFI_FIRST_LAN_LATER.md):

1. Start the Coordinator on PC-A bound to its Wi-Fi IP.
2. Mint a token on PC-A.
3. Put the token, CA pin, and PC-A IP into `deploy\docker\worker\.env` on PC-B.
4. Start the container and check the node in `/api/v1/nodes`.
5. Move PC-B to wired LAN and check again.
