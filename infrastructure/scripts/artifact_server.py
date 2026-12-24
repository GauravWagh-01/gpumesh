#!/usr/bin/env python3
"""GPUmesh v1.2-frozen HTTP/1.1 Range Artifact Server (stdlib-only).

Serves canonical GGUF files and manifests from:
    /artifacts/<model_id>/<filename>

Supports:
    - GET and HEAD with Accept-Ranges: bytes
    - Strong ETag computed from file size + mtime_ns
    - If-Range conditional check (200 OK full body on mismatch)
    - Single byte-range requests: bytes=start-end, bytes=start-, bytes=-suffix
    - 206 Partial Content with exact Content-Range and Content-Length
    - 416 Range Not Satisfiable with Content-Range: bytes */total
    - Strict path-traversal protection
    - Optional Bearer token authentication (--auth-token)
    - Optional HMAC-SHA256 manifest header (--manifest-hmac-key)
    - Optional TLS 1.3 mutual TLS (--tls-cert, --tls-key, --tls-ca) with
      certificate serial revocation (--revoked-serial) and SPIFFE SAN prefix
      authorization (--require-spiffe-prefix)
"""

from __future__ import annotations

import argparse
import email.utils
import hashlib
import hmac
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import ssl
import sys
from typing import Callable, Iterable, Optional, Tuple
from urllib.parse import unquote, urlsplit

MODEL_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
RANGE_RE = re.compile(r"^bytes=([^,\s]+)$")
COPY_CHUNK_SIZE = 256 * 1024


def compute_etag(size_bytes: int, mtime_ns: int) -> str:
    """Strong ETag derived from file size and nanosecond mtime."""
    return f'"{size_bytes:x}-{mtime_ns:x}"'


def parse_single_range(header_value: str, total_size: int) -> Optional[Tuple[int, int]]:
    """Parse a single HTTP byte-range header.

    Returns inclusive (start, end) on success, or None if invalid/unsatisfiable.
    """
    value = header_value.strip()
    if "," in value:
        # Per v1.2-frozen contract, only single byte-range requests are supported.
        return None
    match = RANGE_RE.match(value)
    if not match or total_size <= 0:
        return None

    spec = match.group(1)
    if "-" not in spec:
        return None
    start_str, end_str = spec.split("-", 1)

    if start_str == "" and end_str == "":
        return None

    try:
        if start_str == "":
            # Suffix byte range: bytes=-N
            if not end_str.isdigit():
                return None
            suffix = int(end_str)
            if suffix <= 0:
                return None
            start = max(0, total_size - suffix)
            return (start, total_size - 1)

        if end_str == "":
            # Open-ended byte range: bytes=N-
            if not start_str.isdigit():
                return None
            start = int(start_str)
            if start >= total_size:
                return None
            return (start, total_size - 1)

        # Explicit closed byte range: bytes=N-M
        if not (start_str.isdigit() and end_str.isdigit()):
            return None
        start = int(start_str)
        end = int(end_str)
        if start > end or start >= total_size:
            return None
        return (start, min(end, total_size - 1))
    except ValueError:
        return None


def if_range_matches(if_range_value: str, etag: str, mtime_sec: float) -> bool:
    """RFC 9110 If-Range evaluation (strong ETag comparison or HTTP-date)."""
    candidate = if_range_value.strip()
    if not candidate:
        return False
    # Weak ETags must never match If-Range.
    if candidate.startswith("W/") or candidate.startswith("w/"):
        return False
    if candidate.startswith('"'):
        return candidate == etag
    try:
        parsed_dt = email.utils.parsedate_to_datetime(candidate)
        return int(mtime_sec) <= int(parsed_dt.timestamp())
    except (TypeError, ValueError, OverflowError):
        return False


def content_type_for(filename: str) -> str:
    lower = filename.lower()
    if lower.endswith(".json"):
        return "application/json"
    return "application/octet-stream"


def extract_bearer_token(header_value: Optional[str]) -> Optional[str]:
    """Extract token from an Authorization: Bearer <token> header."""
    if not header_value:
        return None
    parts = header_value.strip().split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token if token else None


def compute_file_hmac_sha256_hex(path: Path, key: bytes) -> str:
    """Compute lowercase hex HMAC-SHA256 over the full contents of path."""
    mac = hmac.new(key, digestmod=hashlib.sha256)
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(COPY_CHUNK_SIZE)
            if not chunk:
                break
            mac.update(chunk)
    return mac.hexdigest().lower()


def normalize_serial_hex(raw: str) -> str:
    """Normalize a certificate serial hex string (lowercase, no separators/leading zeros)."""
    cleaned = raw.strip().lower()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
    cleaned = cleaned.replace(":", "").replace(" ", "").replace("-", "")
    if not cleaned or any(ch not in "0123456789abcdef" for ch in cleaned):
        raise ValueError(f"invalid certificate serial hex: {raw!r}")
    return cleaned.lstrip("0") or "0"


def _read_der_tlv(buf: bytes, offset: int) -> Tuple[int, bytes, int]:
    """Read one ASN.1 DER TLV item starting at offset."""
    if offset >= len(buf):
        raise ValueError("unexpected end of DER data")
    tag = buf[offset]
    offset += 1
    if offset >= len(buf):
        raise ValueError("unexpected end of DER length")
    first_len = buf[offset]
    offset += 1
    if first_len < 0x80:
        length = first_len
    else:
        num_octets = first_len & 0x7F
        if num_octets == 0 or offset + num_octets > len(buf):
            raise ValueError("invalid DER length encoding")
        length = int.from_bytes(buf[offset : offset + num_octets], "big")
        offset += num_octets
    end = offset + length
    if end > len(buf):
        raise ValueError("DER TLV exceeds buffer")
    return tag, buf[offset:end], end


def _extract_uri_sans_from_der(der_bytes: bytes) -> list[str]:
    """Extract uniformResourceIdentifier SAN entries from a DER-encoded X.509 certificate."""
    try:
        cert_tag, cert_seq, _ = _read_der_tlv(der_bytes, 0)
        if cert_tag != 0x30:
            return []
        tbs_tag, tbs_seq, _ = _read_der_tlv(cert_seq, 0)
        if tbs_tag != 0x30:
            return []

        offset = 0
        extensions_wrapper: Optional[bytes] = None
        while offset < len(tbs_seq):
            tag, value, offset = _read_der_tlv(tbs_seq, offset)
            if tag == 0xA3:
                extensions_wrapper = value
                break
        if extensions_wrapper is None:
            return []

        exts_tag, exts_seq, _ = _read_der_tlv(extensions_wrapper, 0)
        if exts_tag != 0x30:
            return []

        uris: list[str] = []
        ext_offset = 0
        while ext_offset < len(exts_seq):
            ext_tag, ext_seq, ext_offset = _read_der_tlv(exts_seq, ext_offset)
            if ext_tag != 0x30:
                continue
            item_off = 0
            oid_tag, oid_bytes, item_off = _read_der_tlv(ext_seq, item_off)
            if oid_tag != 0x06 or oid_bytes != b"\x55\x1d\x11":
                continue
            next_tag, next_val, item_off = _read_der_tlv(ext_seq, item_off)
            if next_tag == 0x01:
                next_tag, next_val, item_off = _read_der_tlv(ext_seq, item_off)
            if next_tag != 0x04:
                continue
            san_tag, san_seq, _ = _read_der_tlv(next_val, 0)
            if san_tag != 0x30:
                continue
            san_off = 0
            while san_off < len(san_seq):
                gn_tag, gn_val, san_off = _read_der_tlv(san_seq, san_off)
                if gn_tag == 0x86:
                    uris.append(gn_val.decode("ascii"))
        return uris
    except (ValueError, UnicodeDecodeError):
        return []


def extract_peer_spiffe_uris(der_cert_or_ssl_cert: object) -> list[str]:
    """Extract SPIFFE URI SANs from a decoded ssl peer cert dict or DER bytes."""
    if not der_cert_or_ssl_cert:
        return []
    if isinstance(der_cert_or_ssl_cert, dict):
        uris: list[str] = []
        for entry in der_cert_or_ssl_cert.get("subjectAltName", ()):
            if isinstance(entry, (tuple, list)) and len(entry) >= 2:
                kind, val = entry[0], entry[1]
                if kind == "URI" and isinstance(val, str) and val.startswith("spiffe://"):
                    uris.append(val)
        return uris
    if isinstance(der_cert_or_ssl_cert, (bytes, bytearray, memoryview)):
        return [u for u in _extract_uri_sans_from_der(bytes(der_cert_or_ssl_cert)) if u.startswith("spiffe://")]
    return []


def resolve_artifact_path(root: Path, raw_path: str) -> Tuple[Optional[Path], Optional[HTTPStatus]]:
    """Validate and resolve /artifacts/<model_id>/<filename> inside root."""
    parsed = urlsplit(raw_path)
    raw_url_path = parsed.path

    # Reject raw traversal encodings and backslashes before normalization.
    lower_raw = raw_url_path.lower()
    if (
        "\\" in raw_url_path
        or "%5c" in lower_raw
        or "%2f" in lower_raw
        or "%00" in lower_raw
        or "\x00" in raw_url_path
    ):
        return None, HTTPStatus.BAD_REQUEST

    parts_raw = raw_url_path.split("/")
    if len(parts_raw) != 4 or parts_raw[0] != "" or parts_raw[1] != "artifacts":
        # Check if an attempt tried to traverse outside /artifacts/
        if ".." in parts_raw:
            return None, HTTPStatus.BAD_REQUEST
        return None, HTTPStatus.NOT_FOUND

    model_id = unquote(parts_raw[2])
    filename = unquote(parts_raw[3])

    if not model_id or not filename:
        return None, HTTPStatus.BAD_REQUEST
    if "\x00" in model_id or "\x00" in filename:
        return None, HTTPStatus.BAD_REQUEST
    if "/" in model_id or "\\" in model_id or "/" in filename or "\\" in filename:
        return None, HTTPStatus.BAD_REQUEST
    if model_id in (".", "..") or filename in (".", "..") or ".." in model_id:
        return None, HTTPStatus.BAD_REQUEST
    if not MODEL_ID_RE.match(model_id):
        return None, HTTPStatus.BAD_REQUEST

    root_resolved = root.resolve()
    candidate = (root_resolved / model_id / filename).resolve()
    try:
        is_inside = candidate.is_relative_to(root_resolved)
    except AttributeError:  # pragma: no cover
        is_inside = str(candidate).startswith(str(root_resolved))

    if not is_inside or candidate == root_resolved:
        return None, HTTPStatus.FORBIDDEN
    if not candidate.is_file():
        return None, HTTPStatus.NOT_FOUND

    return candidate, None


class ArtifactHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    request_queue_size = 128

    def __init__(
        self,
        server_address: Tuple[str, int],
        handler_cls: type[BaseHTTPRequestHandler],
        *,
        root_dir: Path,
        quiet: bool = False,
        request_hook: Optional[Callable[[str, str, Optional[str]], None]] = None,
        auth_token: Optional[str] = None,
        manifest_hmac_key: Optional[str | bytes] = None,
        tls_cert: Optional[str | Path] = None,
        tls_key: Optional[str | Path] = None,
        tls_ca: Optional[str | Path] = None,
        revoked_serials: Optional[Iterable[str]] = None,
        require_spiffe_prefix: Optional[str] = None,
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.quiet = quiet
        self.request_hook = request_hook
        self.auth_token: Optional[str] = auth_token if auth_token else None
        if manifest_hmac_key is None or manifest_hmac_key == "" or manifest_hmac_key == b"":
            self.manifest_hmac_key: Optional[bytes] = None
        elif isinstance(manifest_hmac_key, bytes):
            self.manifest_hmac_key = manifest_hmac_key
        else:
            self.manifest_hmac_key = manifest_hmac_key.encode("utf-8")

        normalized_revoked = (
            frozenset(normalize_serial_hex(s) for s in revoked_serials)
            if revoked_serials is not None
            else frozenset()
        )
        self.revoked_serials: frozenset[str] = normalized_revoked
        self.require_spiffe_prefix: Optional[str] = (
            require_spiffe_prefix if require_spiffe_prefix else None
        )

        tls_inputs = (tls_cert, tls_key, tls_ca)
        any_tls = any(val is not None and str(val) != "" for val in tls_inputs)
        ssl_ctx: Optional[ssl.SSLContext] = None
        if any_tls:
            if not all(val is not None and str(val) != "" for val in tls_inputs):
                raise ValueError("tls_cert, tls_key, and tls_ca must all be provided when enabling mTLS")
            cert_path = Path(tls_cert)  # type: ignore[arg-type]
            key_path = Path(tls_key)  # type: ignore[arg-type]
            ca_path = Path(tls_ca)  # type: ignore[arg-type]
            for label, path_obj in (("tls_cert", cert_path), ("tls_key", key_path), ("tls_ca", ca_path)):
                if not path_obj.is_file():
                    raise ValueError(f"{label} file does not exist: {path_obj}")

            ssl_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ssl_ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            ssl_ctx.load_cert_chain(certfile=str(cert_path), keyfile=str(key_path))
            ssl_ctx.load_verify_locations(cafile=str(ca_path))
            ssl_ctx.verify_mode = ssl.CERT_REQUIRED

        self.tls_enabled = ssl_ctx is not None
        super().__init__(server_address, handler_cls)
        if ssl_ctx is not None:
            try:
                self.socket = ssl_ctx.wrap_socket(self.socket, server_side=True)
            except Exception:
                self.server_close()
                raise


class ArtifactRangeHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: ArtifactHTTPServer

    def log_message(self, format: str, *args: object) -> None:
        if not self.server.quiet:
            super().log_message(format, *args)

    def do_HEAD(self) -> None:
        self._serve(send_body=False)

    def do_GET(self) -> None:
        self._serve(send_body=True)

    def _send_error_empty(self, status: HTTPStatus, extra_headers: Optional[dict[str, str]] = None) -> None:
        self.send_response(status.value, status.phrase)
        self.send_header("Content-Length", "0")
        if extra_headers:
            for key, val in extra_headers.items():
                self.send_header(key, val)
        self.end_headers()

    def _is_mtls_peer_authorized(self) -> Tuple[bool, HTTPStatus, str]:
        if not self.server.tls_enabled:
            return True, HTTPStatus.OK, ""
        if not isinstance(self.connection, ssl.SSLSocket):
            return False, HTTPStatus.FORBIDDEN, "mTLS connection required"
        peercert = self.connection.getpeercert()
        if not peercert:
            return False, HTTPStatus.FORBIDDEN, "missing peer certificate"

        raw_serial = peercert.get("serialNumber")
        if not isinstance(raw_serial, str) or not raw_serial.strip():
            return False, HTTPStatus.FORBIDDEN, "missing peer certificate serial"
        try:
            serial_hex = normalize_serial_hex(raw_serial)
        except ValueError:
            return False, HTTPStatus.FORBIDDEN, "invalid peer certificate serial"
        if serial_hex in self.server.revoked_serials:
            return False, HTTPStatus.FORBIDDEN, "peer certificate revoked"

        if self.server.require_spiffe_prefix is not None:
            prefix = self.server.require_spiffe_prefix
            if prefix.startswith("spiffe://"):
                candidates = extract_peer_spiffe_uris(peercert)
            else:
                candidates = [
                    val
                    for entry in peercert.get("subjectAltName", ())
                    if isinstance(entry, (tuple, list))
                    and len(entry) >= 2
                    and entry[0] == "URI"
                    and isinstance(entry[1], str)
                    for val in (entry[1],)
                ]
            if not any(uri.startswith(prefix) for uri in candidates):
                return False, HTTPStatus.FORBIDDEN, "peer SPIFFE ID prefix mismatch"

        return True, HTTPStatus.OK, ""

    def _is_authorized(self) -> bool:
        expected = self.server.auth_token
        if expected is None:
            return True
        provided = extract_bearer_token(self.headers.get("Authorization"))
        if provided is None:
            return False
        return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))

    def _serve(self, *, send_body: bool) -> None:
        range_header = self.headers.get("Range")
        if self.server.request_hook is not None:
            self.server.request_hook(self.command, self.path, range_header)

        mtls_ok, mtls_status, _mtls_reason = self._is_mtls_peer_authorized()
        if not mtls_ok:
            self._send_error_empty(mtls_status)
            return

        if not self._is_authorized():
            self._send_error_empty(
                HTTPStatus.UNAUTHORIZED,
                extra_headers={"WWW-Authenticate": 'Bearer realm="gpumesh-artifacts"'},
            )
            return

        target, err_status = resolve_artifact_path(self.server.root_dir, self.path)
        if err_status is not None or target is None:
            self._send_error_empty(err_status or HTTPStatus.NOT_FOUND)
            return

        try:
            st = target.stat()
        except OSError:
            self._send_error_empty(HTTPStatus.NOT_FOUND)
            return

        total_size = st.st_size
        etag = compute_etag(total_size, st.st_mtime_ns)
        last_modified = email.utils.formatdate(st.st_mtime, usegmt=True)
        ctype = content_type_for(target.name)

        start = 0
        end = total_size - 1
        status = HTTPStatus.OK

        if range_header is not None:
            if_range_header = self.headers.get("If-Range")
            use_range = True
            if if_range_header is not None:
                use_range = if_range_matches(if_range_header, etag, st.st_mtime)

            if use_range:
                parsed_range = parse_single_range(range_header, total_size)
                if parsed_range is None:
                    self._send_error_empty(
                        HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE,
                        extra_headers={
                            "Accept-Ranges": "bytes",
                            "Content-Range": f"bytes */{total_size}",
                            "ETag": etag,
                        },
                    )
                    return
                start, end = parsed_range
                status = HTTPStatus.PARTIAL_CONTENT

        content_length = (end - start + 1) if total_size > 0 else 0

        manifest_hmac: Optional[str] = None
        if self.server.manifest_hmac_key is not None and target.name == "manifest.json":
            try:
                manifest_hmac = compute_file_hmac_sha256_hex(target, self.server.manifest_hmac_key)
            except OSError:
                self._send_error_empty(HTTPStatus.NOT_FOUND)
                return

        self.send_response(status.value, status.phrase)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_modified)
        self.send_header("Content-Length", str(content_length))
        if manifest_hmac is not None:
            self.send_header("X-GPUmesh-Manifest-HMAC", manifest_hmac)
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total_size}")
        self.end_headers()

        if not send_body or content_length == 0:
            return

        try:
            with target.open("rb") as fh:
                fh.seek(start)
                remaining = content_length
                while remaining > 0:
                    chunk = fh.read(min(COPY_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True


def create_server(
    root_dir: str | Path,
    host: str = "127.0.0.1",
    port: int = 8080,
    *,
    quiet: bool = False,
    request_hook: Optional[Callable[[str, str, Optional[str]], None]] = None,
    auth_token: Optional[str] = None,
    manifest_hmac_key: Optional[str | bytes] = None,
    tls_cert: Optional[str | Path] = None,
    tls_key: Optional[str | Path] = None,
    tls_ca: Optional[str | Path] = None,
    revoked_serials: Optional[Iterable[str]] = None,
    require_spiffe_prefix: Optional[str] = None,
) -> ArtifactHTTPServer:
    return ArtifactHTTPServer(
        (host, port),
        ArtifactRangeHandler,
        root_dir=Path(root_dir),
        quiet=quiet,
        request_hook=request_hook,
        auth_token=auth_token,
        manifest_hmac_key=manifest_hmac_key,
        tls_cert=tls_cert,
        tls_key=tls_key,
        tls_ca=tls_ca,
        revoked_serials=revoked_serials,
        require_spiffe_prefix=require_spiffe_prefix,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GPUmesh HTTP/1.1 Range Artifact Server")
    parser.add_argument("--root", required=True, help="Root directory containing <model_id>/ artifacts")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    parser.add_argument(
        "--auth-token",
        default=None,
        help="Optional Bearer token required on all GET/HEAD requests",
    )
    parser.add_argument(
        "--manifest-hmac-key",
        default=None,
        help="Optional HMAC-SHA256 secret key used to sign manifest.json responses via X-GPUmesh-Manifest-HMAC",
    )
    parser.add_argument(
        "--tls-cert",
        default=None,
        help="Path to server TLS certificate PEM (enables TLS 1.3 mTLS when set with --tls-key and --tls-ca)",
    )
    parser.add_argument(
        "--tls-key",
        default=None,
        help="Path to server TLS private key PEM",
    )
    parser.add_argument(
        "--tls-ca",
        default=None,
        help="Path to cluster CA certificate PEM used to verify client node certificates",
    )
    parser.add_argument(
        "--revoked-serial",
        action="append",
        default=[],
        help="Revoked client certificate serial hex (repeatable or comma-separated)",
    )
    parser.add_argument(
        "--require-spiffe-prefix",
        default=None,
        help="Required SPIFFE URI SAN prefix on client certificates (e.g., spiffe://gpumesh/cluster-1/node/)",
    )
    args = parser.parse_args(argv)

    root_path = Path(args.root)
    if not root_path.is_dir():
        print(f"error: artifact root directory does not exist: {root_path}", file=sys.stderr)
        return 1

    revoked_serials: list[str] = []
    for raw_item in args.revoked_serial:
        for part in raw_item.split(","):
            stripped = part.strip()
            if stripped:
                revoked_serials.append(stripped)

    try:
        server = create_server(
            root_path,
            host=args.host,
            port=args.port,
            quiet=args.quiet,
            auth_token=args.auth_token,
            manifest_hmac_key=args.manifest_hmac_key,
            tls_cert=args.tls_cert,
            tls_key=args.tls_key,
            tls_ca=args.tls_ca,
            revoked_serials=revoked_serials or None,
            require_spiffe_prefix=args.require_spiffe_prefix,
        )
    except (ValueError, ssl.SSLError, OSError) as exc:
        print(f"error: failed to start artifact server: {exc}", file=sys.stderr)
        return 1

    bound_host, bound_port = server.server_address[:2]
    scheme = "https" if server.tls_enabled else "http"
    if server.tls_enabled and server.auth_token is not None:
        auth_mode = "mtls+bearer"
    elif server.tls_enabled:
        auth_mode = "mtls"
    elif server.auth_token is not None:
        auth_mode = "bearer"
    else:
        auth_mode = "open"
    tls_mode = "mtls-tls1.3" if server.tls_enabled else "disabled"
    hmac_mode = "enabled" if server.manifest_hmac_key is not None else "disabled"
    print(
        f"GPUmesh artifact server listening on {scheme}://{bound_host}:{bound_port} "
        f"(root={root_path.resolve()}, auth={auth_mode}, tls={tls_mode}, manifest_hmac={hmac_mode})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
