#!/usr/bin/env python3
"""Launch and verify a 4-process GPUmesh mock worker P2P ring simulation.

Stdlib-only Python 3.12 script rooted relative to the repository root.
Prints a PASS/FAIL summary and exits 0 on pass, 1 on fail.
"""

from __future__ import annotations

import argparse
import queue
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXE = REPO_ROOT / "compute-engine" / "build" / "gpumesh_mock_worker.exe"


def allocate_free_ports(host: str, count: int) -> list[int]:
    """Bind `count` distinct ephemeral TCP ports simultaneously, then release them."""
    sockets: list[socket.socket] = []
    ports: list[int] = []
    try:
        for _ in range(count):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind((host, 0))
            ports.append(sock.getsockname()[1])
            sockets.append(sock)
        return ports
    finally:
        for sock in sockets:
            sock.close()


def parse_kv_tokens(line: str) -> dict[str, str]:
    """Parse `KEY k1=v1 k2=v2 ...` lines into a dictionary."""
    result: dict[str, str] = {}
    parts = line.strip().split()
    for part in parts[1:]:
        if "=" in part:
            key, val = part.split("=", 1)
            result[key] = val
    return result


def parse_int_list(raw: str) -> list[int]:
    raw = raw.strip()
    if not raw:
        return []
    return [int(item.strip()) for item in raw.split(",") if item.strip()]


@dataclass
class TokenEventRecord:
    session: int
    pos: int
    token: int
    final: bool
    status: str


@dataclass
class DoneRecord:
    session: int
    status: str
    error: str


@dataclass
class ManagedWorker:
    worker_id: str
    role: str
    port: int
    next_port: int
    start_layer: int
    end_layer: int
    proc: subprocess.Popen[str]
    lines: list[str] = field(default_factory=list)
    stderr_lines: list[str] = field(default_factory=list)
    line_queue: queue.Queue[Optional[str]] = field(default_factory=queue.Queue)
    ready: bool = False
    tokens: list[TokenEventRecord] = field(default_factory=list)
    done: Optional[DoneRecord] = None
    _stdout_thread: Optional[threading.Thread] = None
    _stderr_thread: Optional[threading.Thread] = None

    def start_readers(self) -> None:
        def _read_stdout() -> None:
            assert self.proc.stdout is not None
            for raw in self.proc.stdout:
                text = raw.rstrip("\r\n")
                self.lines.append(text)
                self.line_queue.put(text)
            self.line_queue.put(None)

        def _read_stderr() -> None:
            assert self.proc.stderr is not None
            for raw in self.proc.stderr:
                self.stderr_lines.append(raw.rstrip("\r\n"))

        self._stdout_thread = threading.Thread(target=_read_stdout, daemon=True)
        self._stderr_thread = threading.Thread(target=_read_stderr, daemon=True)
        self._stdout_thread.start()
        self._stderr_thread.start()

    def process_line(self, line: str) -> None:
        if line.startswith("READY"):
            self.ready = True
        elif line.startswith("TOKEN"):
            kv = parse_kv_tokens(line)
            final_raw = kv.get("final", "0").lower()
            is_final = final_raw in ("1", "true", "yes")
            self.tokens.append(
                TokenEventRecord(
                    session=int(kv.get("session", "0")),
                    pos=int(kv.get("pos", "0")),
                    token=int(kv.get("token", "0")),
                    final=is_final,
                    status=kv.get("status", ""),
                )
            )
        elif line.startswith("DONE"):
            kv = parse_kv_tokens(line)
            self.done = DoneRecord(
                session=int(kv.get("session", "0")),
                status=kv.get("status", ""),
                error=kv.get("error", ""),
            )

    def drain_until(self, predicate, timeout_sec: float) -> bool:
        deadline = time.monotonic() + timeout_sec
        eof = False
        while not predicate():
            if eof:
                return False
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                item = self.line_queue.get(timeout=min(remaining, 0.2))
            except queue.Empty:
                if self.proc.poll() is not None and self.line_queue.empty():
                    # Give reader thread a tiny moment to push sentinel.
                    if self._stdout_thread is not None:
                        self._stdout_thread.join(timeout=0.2)
                    while not self.line_queue.empty():
                        extra = self.line_queue.get_nowait()
                        if extra is None:
                            eof = True
                        else:
                            self.process_line(extra)
                    break
                continue
            if item is None:
                eof = True
            else:
                self.process_line(item)
        return predicate()

    def terminate_cleanly(self, wait_sec: float = 2.0) -> None:
        if self.proc.poll() is None:
            try:
                self.proc.wait(timeout=wait_sec)
            except subprocess.TimeoutExpired:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=wait_sec)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait(timeout=wait_sec)
        if self._stdout_thread is not None:
            self._stdout_thread.join(timeout=1.0)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.0)


def launch_worker(
    exe: Path,
    worker_id: str,
    role: str,
    host: str,
    port: int,
    next_host: str,
    next_port: int,
    start_layer: int,
    end_layer: int,
    hidden_size: int,
    latency_ms: int,
    max_tokens: int,
    eos_token: Optional[int],
    fixed_tokens_str: str,
    prompt_tokens_str: Optional[str],
    session_id: int,
) -> ManagedWorker:
    cmd = [
        str(exe),
        "--id",
        worker_id,
        "--role",
        role,
        "--host",
        host,
        "--port",
        str(port),
        "--next-host",
        next_host,
        "--next-port",
        str(next_port),
        "--start-layer",
        str(start_layer),
        "--end-layer",
        str(end_layer),
        "--hidden-size",
        str(hidden_size),
        "--latency-ms",
        str(latency_ms),
        "--max-tokens",
        str(max_tokens),
        "--fixed-tokens",
        fixed_tokens_str,
        "--session-id",
        str(session_id),
        "--auto-exit-after-session",
    ]
    if eos_token is not None:
        cmd.extend(["--eos-token", str(eos_token)])
    if prompt_tokens_str is not None:
        cmd.extend(["--prompt-tokens", prompt_tokens_str])

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    worker = ManagedWorker(
        worker_id=worker_id,
        role=role,
        port=port,
        next_port=next_port,
        start_layer=start_layer,
        end_layer=end_layer,
        proc=proc,
    )
    worker.start_readers()
    return worker


def compute_expected(
    prompt_tokens: list[int],
    fixed_tokens: list[int],
    max_tokens: int,
    eos_token: Optional[int],
) -> tuple[list[int], list[int], str]:
    tokens: list[int] = []
    positions: list[int] = []
    expected_status = "STOP_MAX_TOKENS"
    base_pos = len(prompt_tokens)
    for i in range(max_tokens):
        tok = fixed_tokens[i % len(fixed_tokens)]
        tokens.append(tok)
        positions.append(base_pos + i)
        if eos_token is not None and tok == eos_token:
            expected_status = "STOP_EOS"
            break
    return tokens, positions, expected_status


def is_clean_done_status(status: str) -> bool:
    return status in ("OK", "STOP_MAX_TOKENS", "STOP_EOS")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a 4-process GPUmesh mock worker P2P ring simulation."
    )
    parser.add_argument(
        "--exe",
        type=Path,
        default=DEFAULT_EXE,
        help="Path to gpumesh_mock_worker executable.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Loopback bind host.")
    parser.add_argument("--hidden-size", type=int, default=64, help="Hidden activation size.")
    parser.add_argument("--latency-ms", type=int, default=0, help="Mock compute latency (ms).")
    parser.add_argument("--max-tokens", type=int, default=4, help="Maximum tokens to generate.")
    parser.add_argument(
        "--eos-token",
        type=int,
        default=None,
        help="Optional EOS token ID to stop generation early.",
    )
    parser.add_argument(
        "--fixed-tokens",
        default="101,102,103,104,105",
        help="Comma-separated fixed token sequence for deterministic generation.",
    )
    parser.add_argument(
        "--prompt-tokens",
        default="1,2,3",
        help="Comma-separated prompt token IDs sent into FIRST stage.",
    )
    parser.add_argument("--session-id", type=int, default=1, help="Wire session ID.")
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=15.0,
        help="Per-phase timeout in seconds.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    exe: Path = args.exe.resolve()
    if not exe.is_file():
        print(f"[FAIL] Mock worker executable not found: {exe}", file=sys.stderr)
        return 1

    fixed_tokens = parse_int_list(args.fixed_tokens)
    prompt_tokens = parse_int_list(args.prompt_tokens)
    if not fixed_tokens:
        print("[FAIL] --fixed-tokens must contain at least one integer", file=sys.stderr)
        return 1
    if not prompt_tokens:
        print("[FAIL] --prompt-tokens must contain at least one integer", file=sys.stderr)
        return 1
    if args.max_tokens <= 0:
        print("[FAIL] --max-tokens must be positive", file=sys.stderr)
        return 1

    ports = allocate_free_ports(args.host, 4)
    # Ring: FIRST (0..7) -> MIDDLE-1 (8..15) -> MIDDLE-2 (16..23) -> LAST (24..31) -> FIRST
    stage_specs = [
        ("worker-first", "FIRST", ports[0], ports[1], 0, 7, args.prompt_tokens),
        ("worker-mid-1", "MIDDLE", ports[1], ports[2], 8, 15, None),
        ("worker-mid-2", "MIDDLE", ports[2], ports[3], 16, 23, None),
        ("worker-last", "LAST", ports[3], ports[0], 24, 31, None),
    ]

    workers_by_id: dict[str, ManagedWorker] = {}
    errors: list[str] = []

    try:
        # Start downstream listeners (LAST, MID-2, MID-1) before FIRST begins the prompt.
        for spec in reversed(stage_specs):
            worker_id, role, port, next_port, start_layer, end_layer, prompt_str = spec
            worker = launch_worker(
                exe=exe,
                worker_id=worker_id,
                role=role,
                host=args.host,
                port=port,
                next_host=args.host,
                next_port=next_port,
                start_layer=start_layer,
                end_layer=end_layer,
                hidden_size=args.hidden_size,
                latency_ms=args.latency_ms,
                max_tokens=args.max_tokens,
                eos_token=args.eos_token,
                fixed_tokens_str=args.fixed_tokens,
                prompt_tokens_str=prompt_str,
                session_id=args.session_id,
            )
            workers_by_id[worker_id] = worker
            if not worker.drain_until(lambda w=worker: w.ready, args.timeout_sec):
                errors.append(f"{worker_id} did not report READY within {args.timeout_sec}s")
                raise RuntimeError(errors[-1])
            print(
                f"[READY] {worker_id} ({role}) layers {start_layer}..{end_layer} "
                f"listen={args.host}:{port} -> next={args.host}:{next_port}"
            )

        first = workers_by_id["worker-first"]
        last = workers_by_id["worker-last"]

        # Wait for DONE on LAST and FIRST.
        if not last.drain_until(lambda: last.done is not None, args.timeout_sec):
            errors.append(f"worker-last did not emit DONE within {args.timeout_sec}s")
        if not first.drain_until(lambda: first.done is not None, args.timeout_sec):
            errors.append(f"worker-first did not emit DONE within {args.timeout_sec}s")

        # Drain remaining output from middle workers so they exit cleanly.
        for mid_id in ("worker-mid-1", "worker-mid-2"):
            mid = workers_by_id[mid_id]
            mid.drain_until(lambda w=mid: w.done is not None, args.timeout_sec)

        expected_tokens, expected_positions, expected_status = compute_expected(
            prompt_tokens=prompt_tokens,
            fixed_tokens=fixed_tokens,
            max_tokens=args.max_tokens,
            eos_token=args.eos_token,
        )

        actual_tokens = [t.token for t in last.tokens]
        actual_positions = [t.pos for t in last.tokens]

        if actual_tokens != expected_tokens:
            errors.append(
                f"Token mismatch on LAST: expected {expected_tokens}, got {actual_tokens}"
            )
        if actual_positions != expected_positions:
            errors.append(
                f"Position mismatch on LAST: expected {expected_positions}, got {actual_positions}"
            )

        if last.tokens:
            for idx, rec in enumerate(last.tokens):
                expect_final = idx == len(last.tokens) - 1
                if rec.final != expect_final:
                    errors.append(
                        f"Token[{idx}] final flag mismatch: expected {expect_final}, got {rec.final}"
                    )
            if last.tokens[-1].status != expected_status:
                errors.append(
                    f"Final token status mismatch: expected {expected_status}, "
                    f"got {last.tokens[-1].status}"
                )

        for label, worker in (("FIRST", first), ("LAST", last)):
            if worker.done is None:
                errors.append(f"{label} did not emit DONE")
            elif not is_clean_done_status(worker.done.status) or worker.done.error not in (
                "",
                "none",
                "NONE",
            ):
                errors.append(
                    f"{label} DONE indicates failure: status={worker.done.status!r} "
                    f"error={worker.done.error!r}"
                )

        if not errors:
            print(
                f"[PASS] 4-worker P2P ring simulation succeeded: "
                f"tokens={actual_tokens} positions={actual_positions} "
                f"status={expected_status}"
            )
            return 0

    except Exception as exc:
        if not errors:
            errors.append(str(exc))
    finally:
        for worker in workers_by_id.values():
            worker.terminate_cleanly()

    print("[FAIL] 4-worker P2P ring simulation failed:", file=sys.stderr)
    for err in errors:
        print(f"  - {err}", file=sys.stderr)
    for worker_id, worker in workers_by_id.items():
        if worker.lines:
            print(f"  [{worker_id} stdout] " + " | ".join(worker.lines[-5:]), file=sys.stderr)
        if worker.stderr_lines:
            print(
                f"  [{worker_id} stderr] " + " | ".join(worker.stderr_lines[-5:]),
                file=sys.stderr,
            )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
