#!/usr/bin/env python3
"""Integration tests for GPUmesh artifact_server.py authentication & manifest HMAC.

Pure Python 3.12 stdlib only. Run directly:
    python tests/integration/test_artifact_auth.py
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Dict, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACT_SERVER_SCRIPT = REPO_ROOT / "infrastructure" / "scripts" / "artifact_server.py"
sys.path.insert(0, str(REPO_ROOT / "infrastructure" / "scripts"))

import artifact_server  # noqa: E402


def _build_test_artifacts(root: Path, model_id: str = "llama3-auth-test") -> Tuple[Path, Path, bytes, bytes]:
    model_dir = root / model_id
    model_dir.mkdir(parents=True, exist_ok=True)

    shard_bytes = bytes((i * 37 + 13) & 0xFF for i in range(4096))
    shard_path = model_dir / f"{model_id}.gguf"
    shard_path.write_bytes(shard_bytes)

    manifest_obj = {
        "model_id": model_id,
        "architecture": "llama",
        "format": "GGUF",
        "version": "1.0.0",
        "tied_embeddings": False,
        "artifact": {
            "filename": shard_path.name,
            "size_bytes": len(shard_bytes),
            "sha256": hashlib.sha256(shard_bytes).hexdigest(),
        },
        "global_tensors": {},
        "tensors": [],
        "layers": [],
    }
    manifest_bytes = (json.dumps(manifest_obj, indent=2) + "\n").encode("utf-8")
    manifest_path = model_dir / "manifest.json"
    manifest_path.write_bytes(manifest_bytes)
    return manifest_path, shard_path, manifest_bytes, shard_bytes


def _request(
    host: str,
    port: int,
    method: str,
    path: str,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPConnection(host, port, timeout=10)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body
    finally:
        conn.close()


class TestArtifactServerAuthAndHmac(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="gpumesh_artifact_auth_")
        self.root = Path(self.tmpdir.name) / "artifacts"
        self.model_id = "llama3-auth-test"
        self.manifest_path, self.shard_path, self.manifest_bytes, self.shard_bytes = _build_test_artifacts(
            self.root,
            model_id=self.model_id,
        )
        self.manifest_url = f"/artifacts/{self.model_id}/manifest.json"
        self.shard_url = f"/artifacts/{self.model_id}/{self.shard_path.name}"
        self._servers: list[tuple[artifact_server.ArtifactHTTPServer, threading.Thread]] = []

    def tearDown(self) -> None:
        for server, thread in self._servers:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        self.tmpdir.cleanup()

    def _start_server(
        self,
        *,
        auth_token: Optional[str] = None,
        manifest_hmac_key: Optional[str | bytes] = None,
    ) -> Tuple[str, int]:
        server = artifact_server.create_server(
            self.root,
            host="127.0.0.1",
            port=0,
            quiet=True,
            auth_token=auth_token,
            manifest_hmac_key=manifest_hmac_key,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._servers.append((server, thread))
        host, port = server.server_address[:2]
        return host, port

    def test_unauthenticated_mode_backward_compatible(self) -> None:
        host, port = self._start_server()

        status, hdrs, body = _request(host, port, "GET", self.manifest_url)
        self.assertEqual(status, 200)
        self.assertEqual(body, self.manifest_bytes)
        self.assertNotIn("x-gpumesh-manifest-hmac", hdrs)

        status, hdrs, body = _request(
            host,
            port,
            "GET",
            self.shard_url,
            headers={"Range": "bytes=128-255"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(hdrs.get("content-range"), f"bytes 128-255/{len(self.shard_bytes)}")
        self.assertEqual(body, self.shard_bytes[128:256])

    def test_bearer_auth_rejects_missing_and_wrong_tokens_and_serves_valid_206(self) -> None:
        token = "gpumesh-lan-secret-token-42"
        host, port = self._start_server(auth_token=token)

        # Missing Authorization header -> 401 with Bearer challenge
        for method in ("GET", "HEAD"):
            for url in (self.manifest_url, self.shard_url):
                status, hdrs, body = _request(host, port, method, url)
                self.assertEqual(status, 401, f"{method} {url}")
                self.assertEqual(hdrs.get("www-authenticate"), 'Bearer realm="gpumesh-artifacts"')
                self.assertEqual(body, b"")

        # Wrong token / wrong scheme / empty Bearer -> 401
        bad_headers = [
            {"Authorization": "Bearer wrong-token"},
            {"Authorization": "Basic Z3B1bWVzaDpzZWNyZXQ="},
            {"Authorization": "Bearer   "},
        ]
        for bad_hdr in bad_headers:
            status, hdrs, body = _request(host, port, "GET", self.shard_url, headers=bad_hdr)
            self.assertEqual(status, 401, repr(bad_hdr))
            self.assertEqual(hdrs.get("www-authenticate"), 'Bearer realm="gpumesh-artifacts"')
            self.assertEqual(body, b"")

        # Valid Bearer token -> 200 on manifest, 206 Partial Content on shard range
        status, _hdrs, body = _request(
            host,
            port,
            "GET",
            self.manifest_url,
            headers={"Authorization": f"Bearer {token}"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, self.manifest_bytes)

        status, hdrs, body = _request(
            host,
            port,
            "GET",
            self.shard_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Range": "bytes=512-1023",
            },
        )
        self.assertEqual(status, 206)
        self.assertEqual(hdrs.get("content-range"), f"bytes 512-1023/{len(self.shard_bytes)}")
        self.assertEqual(int(hdrs["content-length"]), 512)
        self.assertEqual(body, self.shard_bytes[512:1024])

    def test_manifest_hmac_header_on_get_head_and_206(self) -> None:
        token = "bearer-secret-99"
        hmac_key = "manifest-hmac-secret-key-v1"
        expected_hmac = hmac.new(
            hmac_key.encode("utf-8"),
            self.manifest_bytes,
            hashlib.sha256,
        ).hexdigest()

        host, port = self._start_server(auth_token=token, manifest_hmac_key=hmac_key)
        auth_hdr = {"Authorization": f"Bearer {token}"}

        # GET 200 on manifest.json
        status, hdrs, body = _request(host, port, "GET", self.manifest_url, headers=auth_hdr)
        self.assertEqual(status, 200)
        self.assertEqual(body, self.manifest_bytes)
        self.assertEqual(hdrs.get("x-gpumesh-manifest-hmac"), expected_hmac)

        # HEAD 200 on manifest.json
        status, hdrs, body = _request(host, port, "HEAD", self.manifest_url, headers=auth_hdr)
        self.assertEqual(status, 200)
        self.assertEqual(body, b"")
        self.assertEqual(int(hdrs["content-length"]), len(self.manifest_bytes))
        self.assertEqual(hdrs.get("x-gpumesh-manifest-hmac"), expected_hmac)

        # GET 206 on manifest.json must still emit HMAC over FULL file bytes
        status, hdrs, body = _request(
            host,
            port,
            "GET",
            self.manifest_url,
            headers={**auth_hdr, "Range": "bytes=0-31"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(body, self.manifest_bytes[:32])
        self.assertEqual(hdrs.get("content-range"), f"bytes 0-31/{len(self.manifest_bytes)}")
        self.assertEqual(hdrs.get("x-gpumesh-manifest-hmac"), expected_hmac)

        # HEAD 206 on manifest.json
        status, hdrs, body = _request(
            host,
            port,
            "HEAD",
            self.manifest_url,
            headers={**auth_hdr, "Range": "bytes=10-49"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(body, b"")
        self.assertEqual(int(hdrs["content-length"]), 40)
        self.assertEqual(hdrs.get("x-gpumesh-manifest-hmac"), expected_hmac)

        # Non-manifest shard file must NOT include X-GPUmesh-Manifest-HMAC
        status, hdrs, body = _request(
            host,
            port,
            "GET",
            self.shard_url,
            headers={**auth_hdr, "Range": "bytes=0-63"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(body, self.shard_bytes[:64])
        self.assertNotIn("x-gpumesh-manifest-hmac", hdrs)

    def test_cli_flags_smoke(self) -> None:
        token = "cli-token-123"
        hmac_key = "cli-hmac-key-456"
        expected_hmac = hmac.new(
            hmac_key.encode("utf-8"),
            self.manifest_bytes,
            hashlib.sha256,
        ).hexdigest()

        proc = subprocess.Popen(
            [
                sys.executable,
                str(ARTIFACT_SERVER_SCRIPT),
                "--root",
                str(self.root),
                "--host",
                "127.0.0.1",
                "--port",
                "0",
                "--quiet",
                "--auth-token",
                token,
                "--manifest-hmac-key",
                hmac_key,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            deadline = time.monotonic() + 10.0
            banner = ""
            while time.monotonic() < deadline:
                line = proc.stdout.readline()
                if line:
                    banner = line.strip()
                    break
                if proc.poll() is not None:
                    break
            self.assertIn("http://127.0.0.1:", banner)
            port_part = banner.split("http://127.0.0.1:", 1)[1].split()[0]
            port = int(port_part)

            status, _hdrs, _body = _request("127.0.0.1", port, "GET", self.manifest_url)
            self.assertEqual(status, 401)

            status, hdrs, body = _request(
                "127.0.0.1",
                port,
                "GET",
                self.manifest_url,
                headers={"Authorization": f"Bearer {token}"},
            )
            self.assertEqual(status, 200)
            self.assertEqual(body, self.manifest_bytes)
            self.assertEqual(hdrs.get("x-gpumesh-manifest-hmac"), expected_hmac)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestArtifactServerAuthAndHmac)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
