#!/usr/bin/env python3
"""GPUmesh v2.1 full-stack mTLS smoke harness (Target 4B).

Boots the real CoordinatorMain (HTTP/SSE + mTLS NodeControl), an mTLS
artifact server, and 4 enrolled gpumesh-worker-daemon instances running
gpumesh_mock_worker over local AF_UNIX IPC. Verifies node enrollment via
single-use token + CA pin, mTLS control-stream heartbeats, multi-turn
HTTP/SSE inference with Last-Event-ID replay, node drain/resume, certificate
rotation, and an mTLS Range artifact fetch.

Usage:
    python infrastructure/scripts/full_stack_mtls_smoke.py
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = REPO_ROOT / "compute-engine" / "build"
JAVA_CLASSES = REPO_ROOT / "backend" / "gpumesh-server" / "target" / "local-classes"
MOCK_WORKER = BUILD_DIR / "gpumesh_mock_worker.exe" if os.name == "nt" else BUILD_DIR / "gpumesh_mock_worker"
DAEMON_EXE = BUILD_DIR / "gpumesh-worker-daemon.exe" if os.name == "nt" else BUILD_DIR / "gpumesh-worker-daemon"
ARTIFACT_SERVER = REPO_ROOT / "infrastructure" / "scripts" / "artifact_server.py"

CLUSTER_ID = "gpumesh-local"
SPIFFE_PREFIX = f"spiffe://gpumesh/{CLUSTER_ID}/node/"

BUILD_ENV = os.environ.copy()
if os.name == "nt":
    _msys_bin = Path(r"C:\msys64\ucrt64\bin")
    if _msys_bin.is_dir():
        BUILD_ENV["PATH"] = str(_msys_bin) + os.pathsep + BUILD_ENV.get("PATH", "")


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def log(message: str) -> None:
    print(f"[smoke] {message}", flush=True)


def http_request(
    method: str,
    url: str,
    body: Optional[dict[str, Any]] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 8.0,
) -> tuple[int, str]:
    data = None
    hdrs = dict(headers or {})
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode("utf-8", errors="replace")


def http_json(method: str, url: str, body: Optional[dict[str, Any]] = None, headers=None, timeout=8.0):
    status, text = http_request(method, url, body=body, headers=headers, timeout=timeout)
    parsed = None
    if text:
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
    return status, parsed, text


def wait_until(desc: str, predicate, timeout: float = 15.0, interval: float = 0.15):
    deadline = time.monotonic() + timeout
    last_exc: Optional[Exception] = None
    while time.monotonic() < deadline:
        try:
            result = predicate()
            if result:
                return result
        except Exception as exc:  # noqa: BLE001 - diagnostic retry loop
            last_exc = exc
        time.sleep(interval)
    if last_exc is not None:
        raise RuntimeError(f"timed out waiting for {desc}: {last_exc}") from last_exc
    raise RuntimeError(f"timed out waiting for {desc}")


def stop_process(proc: Optional[subprocess.Popen[str]]) -> None:
    if proc is None or proc.poll() is not None:
        return
    pid = proc.pid
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass


def tail_log(path: Path, lines: int = 25) -> str:
    try:
        content = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except OSError:
        return "<no log>"


def run_checked(cmd: list[str], timeout: float = 30.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env=BUILD_ENV,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GPUmesh full-stack mTLS smoke harness")
    parser.add_argument("--workers", type=int, default=4, help="Number of daemon workers to enroll (default 4)")
    parser.add_argument("--keep-temp", action="store_true", help="Keep temporary workspace/logs on success")
    args = parser.parse_args(argv)

    required = [
        ("CoordinatorMain class", JAVA_CLASSES / "com" / "gpumesh" / "CoordinatorMain.class"),
        ("mock worker executable", MOCK_WORKER),
        ("worker daemon executable", DAEMON_EXE),
        ("artifact server script", ARTIFACT_SERVER),
    ]
    missing = [name for name, path in required if not path.exists()]
    if missing:
        print("error: missing build prerequisites: " + ", ".join(missing), file=sys.stderr)
        print("Build C++ (compute-engine/build) and Java (target/local-classes) first.", file=sys.stderr)
        return 2

    temp_root = Path(tempfile.mkdtemp(prefix="gm_fs_"))
    logs: list[Path] = []
    procs: list[subprocess.Popen[str]] = []
    handle = None
    ok = False

    try:
        http_port = free_port()
        mtls_port = free_port()
        artifact_port = free_port()
        base_url = f"http://127.0.0.1:{http_port}"

        # 1) Start CoordinatorMain with HTTP/SSE + mTLS NodeControl server.
        coordinator_log = temp_root / "coordinator.log"
        logs.append(coordinator_log)
        java_cmd = [
            "java",
            "-cp",
            str(JAVA_CLASSES.relative_to(REPO_ROOT).as_posix()),
            "com.gpumesh.CoordinatorMain",
            "--host", "127.0.0.1",
            "--port", str(http_port),
            "--mode", "mock",
            "--workers", "4",
            "--total-layers", "4",
            "--mock-worker", str(MOCK_WORKER),
            "--mtls-port", str(mtls_port),
        ]
        log(f"starting CoordinatorMain (http={http_port}, mtls={mtls_port})")
        with coordinator_log.open("w", encoding="utf-8") as log_handle:
            coordinator = subprocess.Popen(
                java_cmd, cwd=str(REPO_ROOT), env=BUILD_ENV, stdout=log_handle, stderr=subprocess.STDOUT, text=True
            )
        procs.append(coordinator)

        def coordinator_ready() -> bool:
            if coordinator.poll() is not None:
                raise RuntimeError(f"CoordinatorMain exited early: {tail_log(coordinator_log, 10)}")
            text = coordinator_log.read_text(encoding="utf-8", errors="replace")
            if "GPUmesh Coordinator" not in text or "mTLS:" not in text:
                return False
            status, _, _ = http_json("GET", f"{base_url}/api/v1/cluster/status", timeout=1.5)
            return status == 200

        wait_until("CoordinatorMain HTTP + mTLS startup", coordinator_ready, timeout=25.0, interval=0.2)
        log("CoordinatorMain ready")

        # 2) Enroll + start daemon workers over mTLS control plane.
        node_ids: list[str] = []
        identity_dirs: list[Path] = []
        for i in range(args.workers):
            status, payload, text = http_json(
                "POST", f"{base_url}/api/v1/nodes/enrollment-tokens", body={"createdBy": "smoke"}
            )
            if status != 201 or not isinstance(payload, dict):
                raise RuntimeError(f"enrollment token failed: HTTP {status} {text}")
            token = payload.get("token") or payload.get("joinToken")
            ca_pin = payload.get("caFingerprintSha256")
            if not token or not ca_pin:
                raise RuntimeError(f"enrollment token response missing fields: {text}")
            id_dir = temp_root / f"identity_{i}"
            identity_dirs.append(id_dir)
            enroll = run_checked(
                [
                    str(DAEMON_EXE), "enroll",
                    "--coordinator", f"127.0.0.1:{http_port}",
                    "--token", str(token),
                    "--ca-pin", str(ca_pin),
                    "--node-name", f"smoke-node-{i}",
                    "--platform", "windows-x86_64" if os.name == "nt" else "linux-x86_64",
                    "--identity-dir", str(id_dir),
                ]
            )
            if enroll.returncode != 0:
                raise RuntimeError(
                    f"daemon enroll {i} failed (rc={enroll.returncode}): {enroll.stderr.strip()} {enroll.stdout.strip()}"
                )
            match = re.search(r"Enrolled node:\s*(\S+)", enroll.stdout)
            if not match:
                raise RuntimeError(f"cannot parse enrolled node id: {enroll.stdout}")
            node_id = match.group(1).strip()
            node_ids.append(node_id)
            sock_path = temp_root / f"d{i}.sock"
            daemon_log = temp_root / f"daemon_{i}.log"
            logs.append(daemon_log)
            with daemon_log.open("w", encoding="utf-8") as log_handle:
                daemon = subprocess.Popen(
                    [
                        str(DAEMON_EXE), "run",
                        "--socket-path", str(sock_path),
                        "--worker-exe", str(MOCK_WORKER),
                        "--identity-dir", str(id_dir),
                        "--coordinator-mtls", f"127.0.0.1:{mtls_port}",
                        "--ca-pin", str(ca_pin),
                        "--node-name", node_id,
                    ],
                    cwd=str(REPO_ROOT),
                    env=BUILD_ENV,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            procs.append(daemon)
            log(f"enrolled smoke-node-{i} as {node_id}")

        def all_nodes_ready() -> bool:
            status, payload, _ = http_json("GET", f"{base_url}/api/v1/nodes")
            if status != 200 or not isinstance(payload, dict):
                return False
            nodes = payload.get("nodes", [])
            by_id = {n.get("nodeId"): n for n in nodes if isinstance(n, dict)}
            for nid in node_ids:
                node = by_id.get(nid)
                if not node:
                    return False
                if node.get("state") != "READY" or int(node.get("lastHeartbeatSeq", 0)) < 1:
                    return False
            return True

        wait_until("all daemon nodes READY with mTLS heartbeats", all_nodes_ready, timeout=20.0, interval=0.25)
        log(f"{len(node_ids)} daemon nodes registered over mTLS with heartbeats")

        # 3) Multi-turn inference over HTTP/SSE with Last-Event-ID replay.
        session_id = "smoke-session-1"
        status, payload, text = http_json(
            "POST", f"{base_url}/api/v1/sessions",
            body={
                "sessionId": session_id,
                "modelId": "smoke-model",
                "nCtx": 512,
                "totalLayers": 4,
                "stopConfig": {"maxTokens": 3, "eosTokenIds": [2]},
            },
        )
        if status != 201:
            raise RuntimeError(f"create session failed: HTTP {status} {text}")
        log(f"session {session_id} created")

        def session_summary():
            st, p, _ = http_json("GET", f"{base_url}/api/v1/sessions/{session_id}")
            return (st, p)

        def send_and_wait_turn(turn_key: str, prompt: str) -> dict[str, Any]:
            st, resp, raw = http_json(
                "POST",
                f"{base_url}/api/v1/sessions/{session_id}/messages",
                body={"prompt": prompt},
                headers={"Idempotency-Key": turn_key},
                timeout=10.0,
            )
            if st != 202 or not isinstance(resp, dict):
                raise RuntimeError(f"message {turn_key} failed: HTTP {st} {raw}")
            turn_id = resp.get("turnId")

            def turn_done():
                sst, summary = session_summary()
                if sst != 200 or not isinstance(summary, dict):
                    return None
                state = summary.get("sessionState") or summary.get("state")
                status_field = summary.get("status")
                if state in ("COMPLETED", "FAILED", "CANCELLED", "EVICTED") or status_field in (
                    "COMPLETED", "FAILED", "CANCELLED",
                ):
                    return summary
                return None

            summary = wait_until(f"turn {turn_key} completion", turn_done, timeout=25.0, interval=0.15)
            return {"turnId": turn_id, "summary": summary, "response": resp}

        turn1 = send_and_wait_turn("smoke-turn-1", "Hello GPUmesh")
        generated1 = int(turn1["summary"].get("generatedTokens", 0) or 0)
        last_idx1 = int(turn1["summary"].get("lastTokenIndex", 0) or 0)
        if generated1 <= 0 or last_idx1 <= 0:
            raise RuntimeError(f"turn 1 produced no tokens: {turn1['summary']}")
        log(f"turn 1 complete: generatedTokens={generated1}, lastTokenIndex={last_idx1}")

        status, replay_text = http_request(
            "GET",
            f"{base_url}/api/v1/sessions/{session_id}/stream",
            headers={"Accept": "text/event-stream", "Last-Event-ID": f"{session_id}:0"},
            timeout=10.0,
        )
        if status != 200 or f"id: {session_id}:1" not in replay_text:
            raise RuntimeError(f"SSE Last-Event-ID replay failed: HTTP {status} body={replay_text[:300]!r}")
        log("SSE Last-Event-ID replay verified")

        turn2 = send_and_wait_turn("smoke-turn-2", "Second turn")
        generated2 = int(turn2["summary"].get("generatedTokens", 0) or 0)
        last_idx2 = int(turn2["summary"].get("lastTokenIndex", 0) or 0)
        if generated2 <= generated1 or last_idx2 <= last_idx1:
            raise RuntimeError(
                f"turn 2 did not advance session progress: before=({generated1},{last_idx1}) after=({generated2},{last_idx2})"
            )
        log(f"turn 2 complete: generatedTokens={generated2}, lastTokenIndex={last_idx2}")

        # 4) Node drain/resume and certificate rotation.
        drain_target = node_ids[0]
        status, payload, text = http_json(
            "POST", f"{base_url}/api/v1/nodes/{drain_target}/drain", body={"deadlineSeconds": 30}
        )
        if status not in (200, 202):
            raise RuntimeError(f"drain failed: HTTP {status} {text}")
        st, node, raw = http_json("GET", f"{base_url}/api/v1/nodes/{drain_target}")
        if st != 200 or not isinstance(node, dict) or node.get("state") != "DRAINING":
            raise RuntimeError(f"node not DRAINING after drain: HTTP {st} {raw}")
        status, payload, text = http_json("POST", f"{base_url}/api/v1/nodes/{drain_target}/resume", body={})
        if status != 200:
            raise RuntimeError(f"resume failed: HTTP {status} {text}")
        st, node, raw = http_json("GET", f"{base_url}/api/v1/nodes/{drain_target}")
        if st != 200 or not isinstance(node, dict) or node.get("state") != "READY":
            raise RuntimeError(f"node not READY after resume: HTTP {st} {raw}")
        log("node drain/resume verified")

        rotate_target = node_ids[1]
        status, rotated, text = http_json("POST", f"{base_url}/api/v1/nodes/{rotate_target}/rotate", body={})
        if status != 200 or not isinstance(rotated, dict) or not rotated.get("serial") or not rotated.get("certificatePem"):
            raise RuntimeError(f"rotate failed: HTTP {status} {text}")
        log(f"certificate rotation verified (new serial={rotated.get('serial')})")

        # 5) mTLS artifact server + Range fetch with an enrolled node identity.
        artifact_root = temp_root / "artifacts"
        model_dir = artifact_root / "smoke-model"
        model_dir.mkdir(parents=True, exist_ok=True)
        (model_dir / "weights.bin").write_bytes(bytes(range(32)))
        ca_pem = identity_dirs[0] / "ca.crt.pem"
        client_cert = identity_dirs[1] / "node.crt.pem"
        client_key = identity_dirs[1] / "node.key.pem"
        if not all(p.exists() for p in (ca_pem, client_cert, client_key)):
            raise RuntimeError("enrolled identity files missing for mTLS artifact test")
        # Node certificates carry the clientAuth EKU only, so mint a dedicated
        # serverAuth certificate for the artifact server endpoint.
        server_cert = temp_root / "artifact_server.crt.pem"
        server_key = temp_root / "artifact_server.key.pem"
        openssl = shutil.which("openssl", path=BUILD_ENV.get("PATH"))
        if openssl is None:
            raise RuntimeError("openssl CLI is required to mint the artifact server certificate")
        mint = subprocess.run(
            [
                openssl, "req", "-x509", "-newkey", "ec",
                "-pkeyopt", "ec_paramgen_curve:prime256v1", "-nodes",
                "-keyout", str(server_key), "-out", str(server_cert),
                "-days", "1", "-subj", "/CN=127.0.0.1",
                "-addext", "subjectAltName=IP:127.0.0.1",
                "-addext", "extendedKeyUsage=serverAuth",
                "-addext", "keyUsage=digitalSignature",
            ],
            cwd=str(temp_root),
            env=BUILD_ENV,
            capture_output=True,
            text=True,
            check=False,
        )
        if mint.returncode != 0:
            raise RuntimeError(f"server cert generation failed: {mint.stderr}")

        artifact_log = temp_root / "artifact.log"
        logs.append(artifact_log)
        with artifact_log.open("w", encoding="utf-8") as log_handle:
            artifact_proc = subprocess.Popen(
                [
                    sys.executable, str(ARTIFACT_SERVER),
                    "--root", str(artifact_root),
                    "--host", "127.0.0.1",
                    "--port", str(artifact_port),
                    "--quiet",
                    "--tls-cert", str(server_cert),
                    "--tls-key", str(server_key),
                    "--tls-ca", str(ca_pem),
                    "--require-spiffe-prefix", SPIFFE_PREFIX,
                ],
                cwd=str(REPO_ROOT),
                env=BUILD_ENV,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
        procs.append(artifact_proc)

        def artifact_ready() -> bool:
            if artifact_proc.poll() is not None:
                raise RuntimeError(f"artifact server exited: {tail_log(artifact_log, 10)}")
            text = artifact_log.read_text(encoding="utf-8", errors="replace")
            return "listening on https://" in text and "mtls" in text

        wait_until("artifact server mTLS startup", artifact_ready, timeout=10.0, interval=0.1)

        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.verify_mode = ssl.CERT_REQUIRED
        ctx.check_hostname = False
        ctx.load_verify_locations(cafile=str(server_cert))
        ctx.load_cert_chain(certfile=str(client_cert), keyfile=str(client_key))
        conn = http.client.HTTPSConnection("127.0.0.1", artifact_port, context=ctx, timeout=8)
        conn.request("GET", "/artifacts/smoke-model/weights.bin", headers={"Range": "bytes=0-7"})
        resp = conn.getresponse()
        body = resp.read()
        status = resp.status
        conn.close()
        if status != 206 or body != bytes(range(8)):
            raise RuntimeError(f"mTLS artifact Range fetch failed: status={status} body={body!r}")
        log("artifact mTLS Range fetch verified (206 Partial Content)")

        # 6) Persistent CA across Coordinator restart + live remote daemon dispatch.
        ca_dir = temp_root / "cluster-ca"
        remote_http = free_port()
        remote_mtls = free_port()
        remote_data_ports = [free_port(), free_port()]

        def start_remote_coordinator(log_name: str) -> tuple[subprocess.Popen[str], Path]:
            c_log = temp_root / log_name
            logs.append(c_log)
            cmd = [
                "java",
                "-cp",
                str(JAVA_CLASSES.relative_to(REPO_ROOT).as_posix()),
                "com.gpumesh.CoordinatorMain",
                "--host", "127.0.0.1",
                "--port", str(remote_http),
                "--mode", "mock",
                "--workers", "2",
                "--total-layers", "4",
                "--mtls-port", str(remote_mtls),
                "--ca-dir", str(ca_dir),
                "--dispatch", "remote",
            ]
            with c_log.open("w", encoding="utf-8") as lh:
                p = subprocess.Popen(
                    cmd, cwd=str(REPO_ROOT), env=BUILD_ENV, stdout=lh, stderr=subprocess.STDOUT, text=True
                )
            procs.append(p)
            r_url = f"http://127.0.0.1:{remote_http}"

            def r_ready() -> bool:
                if p.poll() is not None:
                    raise RuntimeError(f"remote CoordinatorMain exited early: {tail_log(c_log, 10)}")
                txt = c_log.read_text(encoding="utf-8", errors="replace")
                if "GPUmesh Coordinator" not in txt or "mTLS:" not in txt:
                    return False
                st, _, _ = http_json("GET", f"{r_url}/api/v1/cluster/status", timeout=1.5)
                return st == 200

            wait_until(f"remote CoordinatorMain ({log_name})", r_ready, timeout=25.0, interval=0.2)
            return p, c_log

        remote_url = f"http://127.0.0.1:{remote_http}"
        coord_v1, _ = start_remote_coordinator("remote_coord_1.log")
        remote_node_ids: list[str] = []
        remote_id_dirs: list[Path] = []
        remote_ca_pin = ""
        for i in range(2):
            st, payload, text = http_json(
                "POST", f"{remote_url}/api/v1/nodes/enrollment-tokens", body={"createdBy": "remote-smoke"}
            )
            if st != 201 or not isinstance(payload, dict):
                raise RuntimeError(f"remote enrollment token failed: HTTP {st} {text}")
            tok = payload.get("token") or payload.get("joinToken")
            pin = str(payload.get("caFingerprintSha256") or "")
            if not tok or not pin:
                raise RuntimeError(f"remote token response missing fields: {text}")
            remote_ca_pin = pin
            id_dir = temp_root / f"remote_identity_{i}"
            remote_id_dirs.append(id_dir)
            enroll = run_checked(
                [
                    str(DAEMON_EXE), "enroll",
                    "--coordinator", f"127.0.0.1:{remote_http}",
                    "--token", str(tok),
                    "--ca-pin", pin,
                    "--node-name", f"remote-node-{i}",
                    "--platform", "windows-x86_64" if os.name == "nt" else "linux-x86_64",
                    "--identity-dir", str(id_dir),
                ]
            )
            if enroll.returncode != 0:
                raise RuntimeError(f"remote enroll {i} failed: {enroll.stderr.strip()} {enroll.stdout.strip()}")
            match = re.search(r"Enrolled node:\s*(\S+)", enroll.stdout)
            if not match:
                raise RuntimeError(f"cannot parse remote node id: {enroll.stdout}")
            remote_node_ids.append(match.group(1).strip())

        # Restart CoordinatorMain with the same --ca-dir and verify saved identities connect without re-enrolling.
        stop_process(coord_v1)
        coord_v2, coord_v2_log = start_remote_coordinator("remote_coord_2.log")
        if remote_ca_pin not in coord_v2_log.read_text(encoding="utf-8", errors="replace"):
            raise RuntimeError("persisted CA pin changed across CoordinatorMain restart")
        log("persistent Cluster CA pin verified across Coordinator restart")

        for i in range(2):
            sock_path = temp_root / f"rd{i}.sock"
            d_log = temp_root / f"remote_daemon_{i}.log"
            logs.append(d_log)
            with d_log.open("w", encoding="utf-8") as lh:
                d_proc = subprocess.Popen(
                    [
                        str(DAEMON_EXE), "run",
                        "--socket-path", str(sock_path),
                        "--worker-exe", str(MOCK_WORKER),
                        "--identity-dir", str(remote_id_dirs[i]),
                        "--coordinator-mtls", f"127.0.0.1:{remote_mtls}",
                        "--ca-pin", remote_ca_pin,
                        "--node-name", remote_node_ids[i],
                        "--data-host", "127.0.0.1",
                        "--data-port", str(remote_data_ports[i]),
                    ],
                    cwd=str(REPO_ROOT),
                    env=BUILD_ENV,
                    stdout=lh,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            procs.append(d_proc)

        def remote_nodes_ready() -> bool:
            st, payload, _ = http_json("GET", f"{remote_url}/api/v1/nodes")
            if st != 200 or not isinstance(payload, dict):
                return False
            by_id = {n.get("nodeId"): n for n in payload.get("nodes", []) if isinstance(n, dict)}
            return all(
                nid in by_id and by_id[nid].get("state") == "READY" and int(by_id[nid].get("lastHeartbeatSeq", 0)) >= 1
                for nid in remote_node_ids
            )

        wait_until("remote daemons READY after Coordinator restart", remote_nodes_ready, timeout=20.0, interval=0.25)
        log("2 pre-enrolled daemons reconnected over mTLS after Coordinator restart without re-enrollment")

        st, _, raw = http_json(
            "POST", f"{remote_url}/api/v1/sessions",
            body={
                "sessionId": "remote-dispatch-session",
                "modelId": "smoke-model",
                "nCtx": 512,
                "totalLayers": 4,
                "stopConfig": {"maxTokens": 3, "eosTokenIds": [2]},
            },
        )
        if st != 201:
            raise RuntimeError(f"remote session create failed: HTTP {st} {raw}")

        st, msg_resp, raw = http_json(
            "POST",
            f"{remote_url}/api/v1/sessions/remote-dispatch-session/messages",
            body={"prompt": "Remote dispatch check"},
            headers={"Idempotency-Key": "remote-turn-1"},
            timeout=10.0,
        )
        if st != 202:
            raise RuntimeError(f"remote message failed: HTTP {st} {raw}")

        def remote_turn_done():
            sst, summary, _ = http_json("GET", f"{remote_url}/api/v1/sessions/remote-dispatch-session")
            if sst != 200 or not isinstance(summary, dict):
                return None
            state = summary.get("sessionState") or summary.get("state")
            if state in ("COMPLETED", "FAILED", "CANCELLED", "EVICTED"):
                return summary
            return None

        remote_summary = wait_until("remote dispatch turn completion", remote_turn_done, timeout=25.0, interval=0.2)
        if (remote_summary.get("sessionState") or remote_summary.get("state")) != "COMPLETED":
            raise RuntimeError(f"remote dispatch did not complete cleanly: {remote_summary}")
        if int(remote_summary.get("generatedTokens", 0) or 0) <= 0:
            raise RuntimeError(f"remote dispatch generated 0 tokens: {remote_summary}")
        log(
            f"remote daemon dispatch verified (2 nodes, generatedTokens={remote_summary.get('generatedTokens')})"
        )
        stop_process(coord_v2)

        handle = coordinator_log
        ok = True
        log(
            f"PASS: full-stack mTLS smoke passed ({len(node_ids)} daemons, 2 turns, SSE replay, drain/resume/rotate, mTLS artifact, persistent CA + 2-node remote dispatch)"
        )
        return 0
    except Exception as exc:  # noqa: BLE001 - report harness failure clearly
        print(f"[smoke][FAIL] {exc}", file=sys.stderr)
        for path in logs:
            print(f"--- {path.name} (tail) ---", file=sys.stderr)
            print(tail_log(path, 20), file=sys.stderr)
        return 1
    finally:
        for proc in reversed(procs):
            stop_process(proc)
        if not args.keep_temp and ok:
            shutil.rmtree(temp_root, ignore_errors=True)
        elif not ok:
            print(f"[smoke] logs kept at {temp_root}", file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
