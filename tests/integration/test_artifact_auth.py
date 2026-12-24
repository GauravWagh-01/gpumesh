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
import shutil
import socket
import ssl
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


def _https_request(
    host: str,
    port: int,
    method: str,
    path: str,
    *,
    ssl_context: ssl.SSLContext,
    headers: Optional[Dict[str, str]] = None,
) -> Tuple[int, Dict[str, str], bytes]:
    conn = http.client.HTTPSConnection(host, port, timeout=10, context=ssl_context)
    try:
        conn.request(method, path, headers=headers or {})
        resp = conn.getresponse()
        body = resp.read()
        return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body
    finally:
        conn.close()


def _run_openssl(args: list[str], cwd: Path) -> str:
    proc = subprocess.run(
        ["openssl", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"openssl {' '.join(args)} failed (rc={proc.returncode}):\n"
            f"stdout={proc.stdout}\nstderr={proc.stderr}"
        )
    return proc.stdout.strip()


def _mint_ca(workdir: Path, name: str, cn: str, serial_hex: str) -> Tuple[Path, Path]:
    cnf = workdir / f"{name}.cnf"
    cnf.write_text(
        "\n".join(
            [
                "[req]",
                "distinguished_name = dn",
                "x509_extensions = v3_ca",
                "prompt = no",
                "[dn]",
                f"CN = {cn}",
                "[v3_ca]",
                "basicConstraints = critical, CA:TRUE",
                "keyUsage = critical, keyCertSign, cRLSign",
                "subjectKeyIdentifier = hash",
                "",
            ]
        ),
        encoding="utf-8",
    )
    key_path = workdir / f"{name}.key"
    crt_path = workdir / f"{name}.crt"
    _run_openssl(
        [
            "req",
            "-x509",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(crt_path),
            "-days",
            "7",
            "-config",
            str(cnf),
            "-set_serial",
            serial_hex,
        ],
        cwd=workdir,
    )
    return crt_path, key_path


def _mint_leaf_cert(
    workdir: Path,
    *,
    name: str,
    cn: str,
    ca_crt: Path,
    ca_key: Path,
    serial_hex: str,
    san: str,
    eku: str,
    key_usage: str,
) -> Tuple[Path, Path, str]:
    key_path = workdir / f"{name}.key"
    csr_path = workdir / f"{name}.csr"
    crt_path = workdir / f"{name}.crt"
    ext_path = workdir / f"{name}_ext.cnf"
    ext_path.write_text(
        "\n".join(
            [
                "basicConstraints = critical, CA:FALSE",
                f"keyUsage = critical, {key_usage}",
                f"extendedKeyUsage = {eku}",
                f"subjectAltName = {san}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _run_openssl(
        [
            "req",
            "-new",
            "-newkey",
            "ec",
            "-pkeyopt",
            "ec_paramgen_curve:prime256v1",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(csr_path),
            "-subj",
            f"/CN={cn}",
        ],
        cwd=workdir,
    )
    _run_openssl(
        [
            "x509",
            "-req",
            "-in",
            str(csr_path),
            "-CA",
            str(ca_crt),
            "-CAkey",
            str(ca_key),
            "-set_serial",
            serial_hex,
            "-days",
            "7",
            "-out",
            str(crt_path),
            "-extfile",
            str(ext_path),
        ],
        cwd=workdir,
    )
    serial_out = _run_openssl(["x509", "-in", str(crt_path), "-noout", "-serial"], cwd=workdir)
    raw_serial = serial_out.split("=", 1)[1] if "=" in serial_out else serial_out
    return crt_path, key_path, raw_serial


class TestArtifactServerMtls(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if shutil.which("openssl") is None:
            raise unittest.SkipTest("openssl CLI is required for mTLS integration tests")

    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="gpumesh_artifact_mtls_")
        self.tmp_path = Path(self.tmpdir.name)
        self.root = self.tmp_path / "artifacts"
        self.certs = self.tmp_path / "certs"
        self.certs.mkdir(parents=True, exist_ok=True)

        self.model_id = "llama3-mtls-test"
        self.manifest_path, self.shard_path, self.manifest_bytes, self.shard_bytes = _build_test_artifacts(
            self.root,
            model_id=self.model_id,
        )
        self.manifest_url = f"/artifacts/{self.model_id}/manifest.json"
        self.shard_url = f"/artifacts/{self.model_id}/{self.shard_path.name}"
        self._servers: list[tuple[artifact_server.ArtifactHTTPServer, threading.Thread]] = []

        self.cluster_ca_crt, self.cluster_ca_key = _mint_ca(
            self.certs, "cluster_ca", "gpumesh-cluster-ca", "0x01"
        )
        self.rogue_ca_crt, self.rogue_ca_key = _mint_ca(
            self.certs, "rogue_ca", "rogue-ca", "0x02"
        )

        self.server_crt, self.server_key, _ = _mint_leaf_cert(
            self.certs,
            name="server",
            cn="gpumesh-artifact-server",
            ca_crt=self.cluster_ca_crt,
            ca_key=self.cluster_ca_key,
            serial_hex="0x10",
            san="DNS:localhost,IP:127.0.0.1",
            eku="serverAuth",
            key_usage="digitalSignature",
        )
        self.node_crt, self.node_key, self.node_serial = _mint_leaf_cert(
            self.certs,
            name="node_a",
            cn="node-a",
            ca_crt=self.cluster_ca_crt,
            ca_key=self.cluster_ca_key,
            serial_hex="0x0A1B",
            san="URI:spiffe://gpumesh/cluster-1/node/node-a",
            eku="clientAuth",
            key_usage="digitalSignature",
        )
        self.wrong_prefix_crt, self.wrong_prefix_key, self.wrong_prefix_serial = _mint_leaf_cert(
            self.certs,
            name="node_x",
            cn="node-x",
            ca_crt=self.cluster_ca_crt,
            ca_key=self.cluster_ca_key,
            serial_hex="0x0A1C",
            san="URI:spiffe://other-org/nodes/node-x",
            eku="clientAuth",
            key_usage="digitalSignature",
        )
        self.rogue_crt, self.rogue_key, _ = _mint_leaf_cert(
            self.certs,
            name="rogue",
            cn="rogue",
            ca_crt=self.rogue_ca_crt,
            ca_key=self.rogue_ca_key,
            serial_hex="0x0A1D",
            san="URI:spiffe://gpumesh/cluster-1/node/rogue",
            eku="clientAuth",
            key_usage="digitalSignature",
        )

    def tearDown(self) -> None:
        for server, thread in self._servers:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        self.tmpdir.cleanup()

    def _start_mtls_server(
        self,
        *,
        revoked_serials: Optional[list[str]] = None,
        require_spiffe_prefix: Optional[str] = "spiffe://gpumesh/cluster-1/node/",
        auth_token: Optional[str] = None,
    ) -> Tuple[str, int]:
        server = artifact_server.create_server(
            self.root,
            host="127.0.0.1",
            port=0,
            quiet=True,
            auth_token=auth_token,
            tls_cert=self.server_crt,
            tls_key=self.server_key,
            tls_ca=self.cluster_ca_crt,
            revoked_serials=revoked_serials,
            require_spiffe_prefix=require_spiffe_prefix,
        )
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self._servers.append((server, thread))
        host, port = server.server_address[:2]
        return host, port

    def _client_ssl_context(
        self,
        *,
        cert: Optional[Path] = None,
        key: Optional[Path] = None,
    ) -> ssl.SSLContext:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_verify_locations(cafile=str(self.cluster_ca_crt))
        if cert is not None and key is not None:
            ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))
        return ctx

    def test_helpers_serial_normalization_and_spiffe_extraction(self) -> None:
        self.assertEqual(artifact_server.normalize_serial_hex("0x00:0A:1B-2C 00"), "a1b2c00")
        self.assertEqual(artifact_server.normalize_serial_hex("00:00-00 00"), "0")
        self.assertEqual(artifact_server.normalize_serial_hex("0X0"), "0")
        with self.assertRaises(ValueError):
            artifact_server.normalize_serial_hex("not-hex")

        dict_cert = {
            "subjectAltName": (
                ("DNS", "node-a.local"),
                ("URI", "https://example.invalid/not-spiffe"),
                ("URI", "spiffe://gpumesh/cluster-1/node/node-a"),
            )
        }
        self.assertEqual(
            artifact_server.extract_peer_spiffe_uris(dict_cert),
            ["spiffe://gpumesh/cluster-1/node/node-a"],
        )

        # Verify DER binary parsing against a real TLS handshake peer certificate.
        host, port = self._start_mtls_server()
        ctx = self._client_ssl_context(cert=self.node_crt, key=self.node_key)
        der_bytes = self._read_der_via_openssl(self.node_crt)
        self.assertEqual(
            artifact_server.extract_peer_spiffe_uris(der_bytes),
            ["spiffe://gpumesh/cluster-1/node/node-a"],
        )

        # Also confirm the server actually speaks TLS 1.3 and live peer cert matches server SANs.
        with ctx.wrap_socket(
            socket.create_connection((host, port), timeout=5),
            server_hostname="127.0.0.1",
        ) as sock:
            self.assertEqual(sock.version(), "TLSv1.3")
            live_der = sock.getpeercert(binary_form=True)
            self.assertIsNotNone(live_der)
            peer_info = sock.getpeercert()
            self.assertIsNotNone(peer_info)
            self.assertIn(("DNS", "localhost"), peer_info.get("subjectAltName", ()))

    def _read_der_via_openssl(self, pem_path: Path) -> bytes:
        der_out = self.certs / f"{pem_path.stem}.der"
        _run_openssl(["x509", "-in", str(pem_path), "-outform", "DER", "-out", str(der_out)], cwd=self.certs)
        return der_out.read_bytes()

    def test_valid_node_cert_fetches_manifest_and_206_range_without_bearer(self) -> None:
        host, port = self._start_mtls_server()
        ctx = self._client_ssl_context(cert=self.node_crt, key=self.node_key)

        status, _hdrs, body = _https_request(host, port, "GET", self.manifest_url, ssl_context=ctx)
        self.assertEqual(status, 200)
        self.assertEqual(body, self.manifest_bytes)

        status, hdrs, body = _https_request(
            host,
            port,
            "GET",
            self.shard_url,
            ssl_context=ctx,
            headers={"Range": "bytes=256-767"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(hdrs.get("content-range"), f"bytes 256-767/{len(self.shard_bytes)}")
        self.assertEqual(int(hdrs["content-length"]), 512)
        self.assertEqual(body, self.shard_bytes[256:768])

    def test_missing_client_cert_fails_tls_handshake(self) -> None:
        host, port = self._start_mtls_server()
        ctx = self._client_ssl_context()
        with self.assertRaises(ssl.SSLError):
            with ctx.wrap_socket(
                socket.create_connection((host, port), timeout=5),
                server_hostname="127.0.0.1",
                suppress_ragged_eofs=False,
            ) as sock:
                sock.recv(1)
        with self.assertRaises((ssl.SSLError, http.client.HTTPException, OSError)):
            _https_request(host, port, "GET", self.manifest_url, ssl_context=ctx)

    def test_rogue_ca_client_cert_fails_tls_handshake(self) -> None:
        host, port = self._start_mtls_server()
        ctx = self._client_ssl_context(cert=self.rogue_crt, key=self.rogue_key)
        with self.assertRaises(ssl.SSLError):
            with ctx.wrap_socket(
                socket.create_connection((host, port), timeout=5),
                server_hostname="127.0.0.1",
                suppress_ragged_eofs=False,
            ) as sock:
                sock.recv(1)
        with self.assertRaises((ssl.SSLError, http.client.HTTPException, OSError)):
            _https_request(host, port, "GET", self.manifest_url, ssl_context=ctx)

    def test_wrong_spiffe_prefix_returns_403(self) -> None:
        host, port = self._start_mtls_server(require_spiffe_prefix="spiffe://gpumesh/cluster-1/node/")
        ctx = self._client_ssl_context(cert=self.wrong_prefix_crt, key=self.wrong_prefix_key)

        status, _hdrs, body = _https_request(host, port, "GET", self.manifest_url, ssl_context=ctx)
        self.assertEqual(status, 403)
        self.assertEqual(body, b"")

    def test_revoked_serial_returns_403(self) -> None:
        # Pass serial formatted with 0x, colons, lowercase, and leading zeros to test normalization.
        formatted_revoked = f"0x00:{self.node_serial.lower()}"
        host, port = self._start_mtls_server(revoked_serials=[formatted_revoked])
        ctx = self._client_ssl_context(cert=self.node_crt, key=self.node_key)

        status, _hdrs, body = _https_request(host, port, "GET", self.manifest_url, ssl_context=ctx)
        self.assertEqual(status, 403)
        self.assertEqual(body, b"")

    def test_partial_or_missing_tls_config_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            artifact_server.create_server(self.root, port=0, tls_cert=self.server_crt)
        with self.assertRaises(ValueError):
            artifact_server.create_server(
                self.root,
                port=0,
                tls_cert=self.server_crt,
                tls_key=self.server_key,
            )
        with self.assertRaises(ValueError):
            artifact_server.create_server(
                self.root,
                port=0,
                tls_cert=self.server_crt,
                tls_key=self.server_key,
                tls_ca=self.certs / "does-not-exist.crt",
            )

        proc = subprocess.run(
            [
                sys.executable,
                str(ARTIFACT_SERVER_SCRIPT),
                "--root",
                str(self.root),
                "--tls-cert",
                str(self.server_crt),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)

    def test_cli_mtls_startup_and_https_range_request(self) -> None:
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
                "--tls-cert",
                str(self.server_crt),
                "--tls-key",
                str(self.server_key),
                "--tls-ca",
                str(self.cluster_ca_crt),
                "--require-spiffe-prefix",
                "spiffe://gpumesh/cluster-1/node/",
                "--revoked-serial",
                f"0x{self.wrong_prefix_serial}",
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
            self.assertIn("https://127.0.0.1:", banner)
            self.assertIn("tls=mtls-tls1.3", banner)
            port_part = banner.split("https://127.0.0.1:", 1)[1].split()[0]
            port = int(port_part)

            ctx = self._client_ssl_context(cert=self.node_crt, key=self.node_key)
            status, hdrs, body = _https_request(
                "127.0.0.1",
                port,
                "GET",
                self.shard_url,
                ssl_context=ctx,
                headers={"Range": "bytes=64-191"},
            )
            self.assertEqual(status, 206)
            self.assertEqual(hdrs.get("content-range"), f"bytes 64-191/{len(self.shard_bytes)}")
            self.assertEqual(body, self.shard_bytes[64:192])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    loader = unittest.defaultTestLoader
    suite = unittest.TestSuite(
        [
            loader.loadTestsFromTestCase(TestArtifactServerAuthAndHmac),
            loader.loadTestsFromTestCase(TestArtifactServerMtls),
        ]
    )
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
