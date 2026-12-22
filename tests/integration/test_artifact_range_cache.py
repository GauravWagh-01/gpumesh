#!/usr/bin/env python3
"""End-to-end integration tests for GPUmesh HTTP Range artifact server & worker cache.

Pure Python 3.12 stdlib only. Run directly:
    python "D:\\GPU Project\\GPUmesh\\tests\\integration\\test_artifact_range_cache.py"
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import sys
import tempfile
import threading
import unittest
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "infrastructure" / "scripts"))

import artifact_server  # noqa: E402

# GGUF v3 constants
GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_STRING = 8
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
DEFAULT_ALIGNMENT = 32


def align_up(value: int, alignment: int) -> int:
    return ((value + alignment - 1) // alignment) * alignment


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_layer_digest(tensor_hashes: Dict[str, str]) -> str:
    """Canonical per-layer SHA-256 over ordinal-sorted '<name>:<hex>\\n' lines."""
    canonical = "".join(f"{name}:{tensor_hashes[name]}\n" for name in sorted(tensor_hashes.keys()))
    return sha256_hex(canonical.encode("utf-8"))


def _gguf_string(value: str) -> bytes:
    encoded = value.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def build_synthetic_gguf_and_manifest(
    model_dir: Path,
    model_id: str = "llama3-tiny-test",
    filename: str = "llama3-tiny-test.gguf",
) -> Tuple[Path, Path, dict, Dict[str, bytes]]:
    """Create a canonical GGUF v3 file and matching v1.2-frozen manifest.json."""
    model_dir.mkdir(parents=True, exist_ok=True)

    # Deliberately place tensors in non-sorted order to verify canonical ordinal sorting.
    tensor_specs = [
        ("token_embd.weight", None, [64, 16], "F16", GGML_TYPE_F16, 64 * 16 * 2),
        ("output_norm.weight", None, [64], "F32", GGML_TYPE_F32, 64 * 4),
        ("output.weight", None, [64, 16], "F16", GGML_TYPE_F16, 64 * 16 * 2),
        ("blk.0.attn_q.weight", 0, [64, 64], "F16", GGML_TYPE_F16, 64 * 64 * 2),
        ("blk.0.attn_norm.weight", 0, [64], "F32", GGML_TYPE_F32, 64 * 4),
        ("blk.0.attn_k.weight", 0, [32, 64], "F16", GGML_TYPE_F16, 32 * 64 * 2),
        ("blk.1.attn_q.weight", 1, [64, 64], "F16", GGML_TYPE_F16, 64 * 64 * 2),
        ("blk.1.attn_k.weight", 1, [32, 64], "F16", GGML_TYPE_F16, 32 * 64 * 2),
        ("blk.1.attn_norm.weight", 1, [64], "F32", GGML_TYPE_F32, 64 * 4),
    ]

    metadata_kvs = [
        ("general.architecture", GGUF_TYPE_STRING, _gguf_string("llama")),
        ("llama.block_count", GGUF_TYPE_UINT32, struct.pack("<I", 2)),
        ("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", DEFAULT_ALIGNMENT)),
    ]

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<I", GGUF_VERSION)
    header += struct.pack("<Q", len(tensor_specs))
    header += struct.pack("<Q", len(metadata_kvs))

    for key, val_type, val_bytes in metadata_kvs:
        header += _gguf_string(key)
        header += struct.pack("<I", val_type)
        header += val_bytes

    payloads: Dict[str, bytes] = {}
    rel_offset = 0
    tensor_entries_pre = []
    for idx, (name, layer, shape, dtype_str, ggml_type, size_bytes) in enumerate(tensor_specs):
        # Deterministic, unique byte pattern per tensor.
        seed = hashlib.sha256(f"{model_id}:{idx}:{name}".encode("utf-8")).digest()
        repeats = (size_bytes + len(seed) - 1) // len(seed)
        data = (seed * repeats)[:size_bytes]
        payloads[name] = data

        header += _gguf_string(name)
        header += struct.pack("<I", len(shape))
        for dim in shape:
            header += struct.pack("<Q", dim)
        header += struct.pack("<I", ggml_type)
        header += struct.pack("<Q", rel_offset)

        tensor_entries_pre.append((name, layer, shape, dtype_str, rel_offset, size_bytes))
        rel_offset = align_up(rel_offset + size_bytes, DEFAULT_ALIGNMENT)

    data_section_offset = align_up(len(header), DEFAULT_ALIGNMENT)
    header_padded = bytes(header) + b"\x00" * (data_section_offset - len(header))

    data_section = bytearray(rel_offset)
    for name, _layer, _shape, _dtype_str, off, size_bytes in tensor_entries_pre:
        data_section[off : off + size_bytes] = payloads[name]

    full_gguf = header_padded + bytes(data_section)
    gguf_path = model_dir / filename
    gguf_path.write_bytes(full_gguf)

    global_tensors: dict = {}
    tensors_list: List[dict] = []
    layer_hashes: Dict[int, Dict[str, str]] = {0: {}, 1: {}}
    layer_sizes: Dict[int, int] = {0: 0, 1: 0}

    for name, layer, shape, dtype_str, off, size_bytes in tensor_entries_pre:
        digest = sha256_hex(payloads[name])
        entry = {
            "name": name,
            "layer": layer,
            "shape": shape,
            "data_type": dtype_str,
            "offset": off,
            "absolute_offset": data_section_offset + off,
            "size_bytes": size_bytes,
            "sha256": digest,
        }
        tensors_list.append(entry)
        if layer is None:
            global_tensors[name] = entry
        else:
            layer_hashes[layer][name] = digest
            layer_sizes[layer] += size_bytes

    layers_list = [
        {
            "layer": layer_idx,
            "tensor_names": sorted(layer_hashes[layer_idx].keys()),
            "size_bytes": layer_sizes[layer_idx],
            "sha256": compute_layer_digest(layer_hashes[layer_idx]),
        }
        for layer_idx in sorted(layer_hashes.keys())
    ]

    manifest = {
        "model_id": model_id,
        "architecture": "llama",
        "format": "GGUF",
        "version": "1.0.0",
        "tied_embeddings": False,
        "artifact": {
            "filename": filename,
            "size_bytes": len(full_gguf),
            "sha256": sha256_hex(full_gguf),
            "gguf_version": GGUF_VERSION,
            "alignment": DEFAULT_ALIGNMENT,
            "data_section_offset": data_section_offset,
        },
        "global_tensors": global_tensors,
        "tensors": tensors_list,
        "layers": layers_list,
    }

    manifest_path = model_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return gguf_path, manifest_path, manifest, payloads


def atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    with tmp.open("wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, target)


class ReferenceWorkerCache:
    """Reference worker cache client matching ArtifactCacheManager layout & rules."""

    def __init__(self, cache_root: Path, host: str, port: int) -> None:
        self.cache_root = cache_root
        self.host = host
        self.port = port

    def model_dir(self, model_id: str) -> Path:
        return self.cache_root / "models" / model_id

    def global_dir(self, model_id: str) -> Path:
        return self.model_dir(model_id) / "global"

    def layer_dir(self, model_id: str, layer: int) -> Path:
        return self.model_dir(model_id) / "layers" / f"layer-{layer:03d}"

    def _http_get(self, path: str, headers: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request("GET", path, headers=headers or {})
            resp = conn.getresponse()
            body = resp.read()
            hdrs = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, hdrs, body
        finally:
            conn.close()

    def fetch_manifest(self, model_id: str) -> Tuple[dict, str]:
        status, hdrs, body = self._http_get(f"/artifacts/{model_id}/manifest.json")
        if status != 200:
            raise RuntimeError(f"manifest fetch failed: {status}")
        manifest = json.loads(body.decode("utf-8"))
        atomic_write_bytes(self.model_dir(model_id) / "manifest.json", body)
        filename = manifest["artifact"]["filename"]
        # Grab current ETag via HEAD for If-Range pinning.
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request("HEAD", f"/artifacts/{model_id}/{filename}")
            resp = conn.getresponse()
            resp.read()
            etag = resp.getheader("ETag") or ""
        finally:
            conn.close()
        return manifest, etag

    def has_valid_layer(self, model_id: str, layer: int, expected_digest: str) -> bool:
        ldir = self.layer_dir(model_id, layer)
        chk_path = ldir / "checksums.json"
        bin_path = ldir / "tensors.bin"
        if not (chk_path.is_file() and bin_path.is_file()):
            return False
        try:
            meta = json.loads(chk_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return False
        if meta.get("layer_sha256") != expected_digest:
            return False
        data = bin_path.read_bytes()
        if len(data) != meta.get("total_size_bytes"):
            return False
        hashes: Dict[str, str] = {}
        for name, rec in meta["tensors"].items():
            off = rec["offset"]
            sz = rec["size_bytes"]
            h = sha256_hex(data[off : off + sz])
            if h != rec["sha256"]:
                return False
            hashes[name] = h
        return compute_layer_digest(hashes) == expected_digest

    def install_global_tensor(
        self,
        model_id: str,
        tensor_name: str,
        data: bytes,
        expected_sha256: str,
    ) -> None:
        gdir = self.global_dir(model_id)
        gdir.mkdir(parents=True, exist_ok=True)
        final_path = gdir / f"{tensor_name}.bin"
        tmp_path = gdir / f"{tensor_name}.bin.tmp"
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        actual = sha256_hex(tmp_path.read_bytes())
        if actual != expected_sha256:
            tmp_path.unlink(missing_ok=True)
            raise ValueError(f"global tensor SHA-256 mismatch for {tensor_name}: {actual} != {expected_sha256}")
        os.replace(tmp_path, final_path)

        chk_path = gdir / "checksums.json"
        records = json.loads(chk_path.read_text(encoding="utf-8")) if chk_path.is_file() else {}
        records[tensor_name] = {
            "filename": final_path.name,
            "size_bytes": len(data),
            "sha256": actual,
        }
        atomic_write_bytes(chk_path, (json.dumps(records, indent=2) + "\n").encode("utf-8"))

    def install_layer_bundle(
        self,
        model_id: str,
        layer: int,
        tensors: Dict[str, bytes],
        expected_hashes: Dict[str, str],
        expected_layer_digest: str,
    ) -> None:
        sorted_names = sorted(tensors.keys())
        verified_hashes: Dict[str, str] = {}
        for name in sorted_names:
            actual = sha256_hex(tensors[name])
            if actual != expected_hashes[name]:
                raise ValueError(f"layer {layer} tensor SHA-256 mismatch for {name}: {actual} != {expected_hashes[name]}")
            verified_hashes[name] = actual

        actual_layer_digest = compute_layer_digest(verified_hashes)
        if actual_layer_digest != expected_layer_digest:
            raise ValueError(f"layer {layer} digest mismatch: {actual_layer_digest} != {expected_layer_digest}")

        ldir = self.layer_dir(model_id, layer)
        ldir.mkdir(parents=True, exist_ok=True)
        bin_tmp = ldir / "tensors.bin.tmp"
        chk_tmp = ldir / "checksums.json.tmp"
        tensor_meta = {}
        offset = 0
        with bin_tmp.open("wb") as fh:
            for name in sorted_names:
                payload = tensors[name]
                fh.write(payload)
                tensor_meta[name] = {
                    "offset": offset,
                    "size_bytes": len(payload),
                    "sha256": verified_hashes[name],
                }
                offset += len(payload)
            fh.flush()
            os.fsync(fh.fileno())

        chk_payload = {
            "layer": layer,
            "layer_sha256": actual_layer_digest,
            "total_size_bytes": offset,
            "tensors": tensor_meta,
        }
        with chk_tmp.open("wb") as fh:
            fh.write((json.dumps(chk_payload, indent=2) + "\n").encode("utf-8"))
            fh.flush()
            os.fsync(fh.fileno())

        os.replace(bin_tmp, ldir / "tensors.bin")
        os.replace(chk_tmp, ldir / "checksums.json")

    def sync_assignment(
        self,
        manifest: dict,
        etag: str,
        *,
        globals_needed: List[str],
        layers_needed: List[int],
    ) -> Tuple[List[str], List[int]]:
        """Download only missing/invalid globals and layers. Returns (fetched_globals, fetched_layers)."""
        model_id = manifest["model_id"]
        filename = manifest["artifact"]["filename"]
        tensor_by_name = {t["name"]: t for t in manifest["tensors"]}
        layer_by_idx = {l["layer"]: l for l in manifest["layers"]}

        fetched_globals: List[str] = []
        for gname in globals_needed:
            spec = manifest["global_tensors"][gname]
            gpath = self.global_dir(model_id) / f"{gname}.bin"
            if gpath.is_file() and sha256_hex(gpath.read_bytes()) == spec["sha256"]:
                continue
            start = spec["absolute_offset"]
            end = start + spec["size_bytes"] - 1
            status, hdrs, body = self._http_get(
                f"/artifacts/{model_id}/{filename}",
                headers={"Range": f"bytes={start}-{end}", "If-Range": etag},
            )
            if status != 206:
                raise RuntimeError(f"expected 206 for global {gname}, got {status}")
            self.install_global_tensor(model_id, gname, body, spec["sha256"])
            fetched_globals.append(gname)

        fetched_layers: List[int] = []
        for layer_idx in layers_needed:
            lspec = layer_by_idx[layer_idx]
            if self.has_valid_layer(model_id, layer_idx, lspec["sha256"]):
                continue
            tensors: Dict[str, bytes] = {}
            expected_hashes: Dict[str, str] = {}
            for tname in lspec["tensor_names"]:
                tspec = tensor_by_name[tname]
                start = tspec["absolute_offset"]
                end = start + tspec["size_bytes"] - 1
                status, _hdrs, body = self._http_get(
                    f"/artifacts/{model_id}/{filename}",
                    headers={"Range": f"bytes={start}-{end}", "If-Range": etag},
                )
                if status != 206:
                    raise RuntimeError(f"expected 206 for tensor {tname}, got {status}")
                tensors[tname] = body
                expected_hashes[tname] = tspec["sha256"]
            self.install_layer_bundle(model_id, layer_idx, tensors, expected_hashes, lspec["sha256"])
            fetched_layers.append(layer_idx)

        return fetched_globals, fetched_layers


class TestArtifactRangeAndCache(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="gpumesh_artifact_test_")
        self.root = Path(self.tmpdir.name) / "server_root"
        self.cache_root = Path(self.tmpdir.name) / "worker_cache"
        self.model_id = "llama3-tiny-test"
        self.filename = "llama3-tiny-test.gguf"

        # Secret file outside server root to ensure traversal can never read it.
        self.secret_file = Path(self.tmpdir.name) / "secret.txt"
        self.secret_file.write_text("TOP_SECRET", encoding="utf-8")

        self.gguf_path, self.manifest_path, self.manifest, self.payloads = build_synthetic_gguf_and_manifest(
            self.root / self.model_id,
            model_id=self.model_id,
            filename=self.filename,
        )
        self.full_gguf = self.gguf_path.read_bytes()
        self.request_log: List[Tuple[str, str, Optional[str]]] = []
        self.log_lock = threading.Lock()

        def hook(method: str, path: str, rng: Optional[str]) -> None:
            with self.log_lock:
                self.request_log.append((method, path, rng))

        self.server = artifact_server.create_server(
            self.root,
            host="127.0.0.1",
            port=0,
            quiet=True,
            request_hook=hook,
        )
        self.host, self.port = self.server.server_address[:2]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.tmpdir.cleanup()

    def _request(
        self,
        method: str,
        path: str,
        headers: Optional[Dict[str, str]] = None,
    ) -> Tuple[int, Dict[str, str], bytes]:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
        try:
            conn.request(method, path, headers=headers or {})
            resp = conn.getresponse()
            body = resp.read()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, body
        finally:
            conn.close()

    def _raw_http_status(self, raw_path: str) -> int:
        with socket.create_connection((self.host, self.port), timeout=5) as sock:
            req = f"GET {raw_path} HTTP/1.1\r\nHost: {self.host}:{self.port}\r\nConnection: close\r\n\r\n"
            sock.sendall(req.encode("ascii"))
            data = sock.recv(4096).decode("latin-1", errors="replace")
        status_line = data.splitlines()[0]
        return int(status_line.split()[1])

    def test_get_full_and_head_headers(self) -> None:
        status, hdrs, body = self._request("GET", f"/artifacts/{self.model_id}/{self.filename}")
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("accept-ranges"), "bytes")
        self.assertEqual(int(hdrs["content-length"]), len(self.full_gguf))
        gguf_etag = hdrs.get("etag", "")
        self.assertTrue(gguf_etag.startswith('"'))
        self.assertEqual(body, self.full_gguf)

        status, hdrs, body = self._request("GET", f"/artifacts/{self.model_id}/manifest.json")
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("content-type"), "application/json")
        parsed = json.loads(body.decode("utf-8"))
        self.assertEqual(parsed["model_id"], self.model_id)

        status, hhdrs, hbody = self._request("HEAD", f"/artifacts/{self.model_id}/{self.filename}")
        self.assertEqual(status, 200)
        self.assertEqual(hhdrs.get("accept-ranges"), "bytes")
        self.assertEqual(int(hhdrs["content-length"]), len(self.full_gguf))
        self.assertEqual(hhdrs.get("etag"), gguf_etag)
        self.assertEqual(hbody, b"")

    def test_range_206_exact_tensor_slices_and_forms(self) -> None:
        total = len(self.full_gguf)
        expected_names = [
            "token_embd.weight",
            "output_norm.weight",
            "output.weight",
            "blk.0.attn_norm.weight",
            "blk.0.attn_q.weight",
            "blk.0.attn_k.weight",
            "blk.1.attn_norm.weight",
            "blk.1.attn_q.weight",
            "blk.1.attn_k.weight",
        ]
        tensor_map = {t["name"]: t for t in self.manifest["tensors"]}
        for name in expected_names:
            t = tensor_map[name]
            start = t["absolute_offset"]
            end = start + t["size_bytes"] - 1
            status, hdrs, body = self._request(
                "GET",
                f"/artifacts/{self.model_id}/{self.filename}",
                headers={"Range": f"bytes={start}-{end}"},
            )
            self.assertEqual(status, 206, name)
            self.assertEqual(hdrs.get("accept-ranges"), "bytes")
            self.assertEqual(hdrs.get("content-range"), f"bytes {start}-{end}/{total}")
            self.assertEqual(int(hdrs["content-length"]), t["size_bytes"])
            self.assertEqual(body, self.payloads[name])
            self.assertEqual(sha256_hex(body), t["sha256"])

        # Open-ended range: bytes=start-
        start = total - 128
        status, hdrs, body = self._request(
            "GET",
            f"/artifacts/{self.model_id}/{self.filename}",
            headers={"Range": f"bytes={start}-"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(hdrs.get("content-range"), f"bytes {start}-{total - 1}/{total}")
        self.assertEqual(body, self.full_gguf[start:])

        # Suffix range: bytes=-suffix
        suffix = 96
        status, hdrs, body = self._request(
            "GET",
            f"/artifacts/{self.model_id}/{self.filename}",
            headers={"Range": f"bytes=-{suffix}"},
        )
        self.assertEqual(status, 206)
        self.assertEqual(hdrs.get("content-range"), f"bytes {total - suffix}-{total - 1}/{total}")
        self.assertEqual(body, self.full_gguf[-suffix:])

    def test_range_416_and_if_range_fallback(self) -> None:
        total = len(self.full_gguf)
        bad_ranges = [
            f"bytes={total}-",
            f"bytes={total + 500}-{total + 900}",
            "bytes=200-100",
            "bytes=-0",
            "bytes=0-10,20-30",
        ]
        for rng in bad_ranges:
            status, hdrs, body = self._request(
                "GET",
                f"/artifacts/{self.model_id}/{self.filename}",
                headers={"Range": rng},
            )
            self.assertEqual(status, 416, rng)
            self.assertEqual(hdrs.get("content-range"), f"bytes */{total}")
            self.assertEqual(body, b"")

        # Get current ETag.
        _, hhdrs, _ = self._request("HEAD", f"/artifacts/{self.model_id}/{self.filename}")
        etag = hhdrs["etag"]

        # Matching If-Range -> 206
        status, hdrs, body = self._request(
            "GET",
            f"/artifacts/{self.model_id}/{self.filename}",
            headers={"Range": "bytes=0-63", "If-Range": etag},
        )
        self.assertEqual(status, 206)
        self.assertEqual(len(body), 64)
        self.assertEqual(body, self.full_gguf[:64])

        # Mismatched If-Range -> 200 full body
        status, hdrs, body = self._request(
            "GET",
            f"/artifacts/{self.model_id}/{self.filename}",
            headers={"Range": "bytes=0-63", "If-Range": '"stale-etag"'},
        )
        self.assertEqual(status, 200)
        self.assertEqual(int(hdrs["content-length"]), total)
        self.assertEqual(body, self.full_gguf)

        # Weak ETag in If-Range must fall back to 200
        status, hdrs, body = self._request(
            "GET",
            f"/artifacts/{self.model_id}/{self.filename}",
            headers={"Range": "bytes=0-63", "If-Range": f"W/{etag}"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(body, self.full_gguf)

    def test_path_traversal_rejection(self) -> None:
        traversal_paths = [
            f"/artifacts/{self.model_id}/../../secret.txt",
            f"/artifacts/{self.model_id}/%2e%2e/secret.txt",
            "/artifacts/../secret.txt",
            "/artifacts/..%2fsecret.txt",
            f"/artifacts/{self.model_id}/sub%5cfile.gguf",
            f"/artifacts/{self.model_id}/sub\\file.gguf",
            "/artifacts/missing-model/manifest.json",
            f"/artifacts/{self.model_id}/does-not-exist.gguf",
        ]
        for raw_path in traversal_paths:
            status = self._raw_http_status(raw_path)
            self.assertIn(status, (400, 403, 404), f"unexpected status {status} for {raw_path}")

    def test_selective_worker_cache_and_atomic_install(self) -> None:
        worker = ReferenceWorkerCache(self.cache_root, self.host, self.port)
        manifest, etag = worker.fetch_manifest(self.model_id)

        # FIRST worker: token_embd.weight + layer 0 only.
        fetched_globals, fetched_layers = worker.sync_assignment(
            manifest,
            etag,
            globals_needed=["token_embd.weight"],
            layers_needed=[0],
        )
        self.assertEqual(fetched_globals, ["token_embd.weight"])
        self.assertEqual(fetched_layers, [0])

        model_cache = worker.model_dir(self.model_id)
        self.assertTrue((model_cache / "manifest.json").is_file())
        self.assertTrue((worker.global_dir(self.model_id) / "token_embd.weight.bin").is_file())
        self.assertFalse((worker.global_dir(self.model_id) / "output.weight.bin").exists())
        self.assertTrue((worker.global_dir(self.model_id) / "checksums.json").is_file())
        self.assertTrue((worker.layer_dir(self.model_id, 0) / "tensors.bin").is_file())
        self.assertTrue((worker.layer_dir(self.model_id, 0) / "checksums.json").is_file())
        self.assertFalse(worker.layer_dir(self.model_id, 1).exists())

        # No leftover .tmp files anywhere in cache.
        tmp_files = list(self.cache_root.rglob("*.tmp"))
        self.assertEqual(tmp_files, [])

        # Dynamic reassignment: now assign layers [0, 1].
        with self.log_lock:
            self.request_log.clear()

        fetched_globals2, fetched_layers2 = worker.sync_assignment(
            manifest,
            etag,
            globals_needed=["token_embd.weight"],
            layers_needed=[0, 1],
        )
        self.assertEqual(fetched_globals2, [])
        self.assertEqual(fetched_layers2, [1])

        # Confirm layer 0 byte ranges were NOT re-fetched from the server.
        with self.log_lock:
            requested_ranges = [rng for _m, _p, rng in self.request_log if rng]

        tensor_map = {t["name"]: t for t in manifest["tensors"]}
        layer0_ranges = {
            f"bytes={tensor_map[n]['absolute_offset']}-{tensor_map[n]['absolute_offset'] + tensor_map[n]['size_bytes'] - 1}"
            for n in manifest["layers"][0]["tensor_names"]
        }
        layer1_ranges = {
            f"bytes={tensor_map[n]['absolute_offset']}-{tensor_map[n]['absolute_offset'] + tensor_map[n]['size_bytes'] - 1}"
            for n in manifest["layers"][1]["tensor_names"]
        }
        self.assertTrue(set(requested_ranges).isdisjoint(layer0_ranges))
        self.assertEqual(set(requested_ranges), layer1_ranges)
        self.assertTrue(worker.has_valid_layer(self.model_id, 1, manifest["layers"][1]["sha256"]))

    def test_tamper_rejection(self) -> None:
        worker = ReferenceWorkerCache(self.cache_root, self.host, self.port)

        # Global tensor tamper test.
        g_spec = self.manifest["global_tensors"]["output_norm.weight"]
        corrupt_global = bytearray(self.payloads["output_norm.weight"])
        corrupt_global[0] ^= 0xFF
        with self.assertRaises(ValueError):
            worker.install_global_tensor(
                self.model_id,
                "output_norm.weight",
                bytes(corrupt_global),
                g_spec["sha256"],
            )
        self.assertFalse((worker.global_dir(self.model_id) / "output_norm.weight.bin").exists())
        self.assertFalse((worker.global_dir(self.model_id) / "output_norm.weight.bin.tmp").exists())

        # Layer bundle tamper test (single flipped byte in one tensor).
        l0 = self.manifest["layers"][0]
        tensor_map = {t["name"]: t for t in self.manifest["tensors"]}
        l0_tensors = {n: bytearray(self.payloads[n]) for n in l0["tensor_names"]}
        l0_tensors["blk.0.attn_q.weight"][5] ^= 0x01
        expected_hashes = {n: tensor_map[n]["sha256"] for n in l0["tensor_names"]}

        with self.assertRaises(ValueError):
            worker.install_layer_bundle(
                self.model_id,
                0,
                {k: bytes(v) for k, v in l0_tensors.items()},
                expected_hashes,
                l0["sha256"],
            )
        self.assertFalse((worker.layer_dir(self.model_id, 0) / "tensors.bin").exists())
        self.assertFalse((worker.layer_dir(self.model_id, 0) / "checksums.json").exists())
        self.assertEqual(list(self.cache_root.rglob("*.tmp")), [])

    def test_concurrent_range_requests(self) -> None:
        total = len(self.full_gguf)
        tensors = self.manifest["tensors"]
        tasks = [tensors[i % len(tensors)] for i in range(48)]

        def fetch_and_check(t: dict) -> str:
            start = t["absolute_offset"]
            end = start + t["size_bytes"] - 1
            status, hdrs, body = self._request(
                "GET",
                f"/artifacts/{self.model_id}/{self.filename}",
                headers={"Range": f"bytes={start}-{end}"},
            )
            if status != 206:
                raise AssertionError(f"expected 206, got {status}")
            if hdrs.get("content-range") != f"bytes {start}-{end}/{total}":
                raise AssertionError(f"bad Content-Range: {hdrs.get('content-range')}")
            if int(hdrs["content-length"]) != t["size_bytes"]:
                raise AssertionError("bad Content-Length")
            if sha256_hex(body) != t["sha256"]:
                raise AssertionError(f"SHA-256 mismatch for {t['name']}")
            return t["name"]

        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(fetch_and_check, tasks))
        self.assertEqual(len(results), len(tasks))


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestArtifactRangeAndCache)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    raise SystemExit(0 if result.wasSuccessful() else 1)
