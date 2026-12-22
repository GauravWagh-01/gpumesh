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
"""

from __future__ import annotations

import argparse
import email.utils
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import sys
from typing import Callable, Optional, Tuple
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
    ) -> None:
        self.root_dir = root_dir.resolve()
        self.quiet = quiet
        self.request_hook = request_hook
        super().__init__(server_address, handler_cls)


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

    def _serve(self, *, send_body: bool) -> None:
        range_header = self.headers.get("Range")
        if self.server.request_hook is not None:
            self.server.request_hook(self.command, self.path, range_header)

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

        self.send_response(status.value, status.phrase)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("ETag", etag)
        self.send_header("Last-Modified", last_modified)
        self.send_header("Content-Length", str(content_length))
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
) -> ArtifactHTTPServer:
    return ArtifactHTTPServer(
        (host, port),
        ArtifactRangeHandler,
        root_dir=Path(root_dir),
        quiet=quiet,
        request_hook=request_hook,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="GPUmesh HTTP/1.1 Range Artifact Server")
    parser.add_argument("--root", required=True, help="Root directory containing <model_id>/ artifacts")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8080, help="Bind port (default: 8080)")
    parser.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    args = parser.parse_args(argv)

    root_path = Path(args.root)
    if not root_path.is_dir():
        print(f"error: artifact root directory does not exist: {root_path}", file=sys.stderr)
        return 1

    server = create_server(root_path, host=args.host, port=args.port, quiet=args.quiet)
    bound_host, bound_port = server.server_address[:2]
    print(f"GPUmesh artifact server listening on http://{bound_host}:{bound_port} (root={root_path.resolve()})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
