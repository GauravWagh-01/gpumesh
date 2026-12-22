#!/usr/bin/env python3
"""GPUmesh Milestone 7 benchmark runner and Markdown/JSON reporter.

Pure Python 3 stdlib only. Executes the C++ pipeline transport benchmark binary,
parses `BENCH_JSON:` lines from stdout, prints a formatted Markdown metrics table,
optionally writes a structured JSON report, and optionally validates frozen specs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BENCH_BIN_WIN = REPO_ROOT / "compute-engine" / "build" / "gpumesh_bench_pipeline.exe"
DEFAULT_BENCH_BIN_POSIX = REPO_ROOT / "compute-engine" / "build" / "gpumesh_bench_pipeline"
VALIDATE_SPECS_SCRIPT = REPO_ROOT / "infrastructure" / "scripts" / "validate_specs.py"
BENCH_PREFIX = "BENCH_JSON:"

# Preferred display order for known M7 benchmark keys: (key_alias_lower, label, unit).
KNOWN_METRICS: list[tuple[tuple[str, ...], str, str]] = [
    (("token_ping_pong.p50_us", "token_rtt_p50_us", "token_round_trip_p50_us",
      "token_round_trip_us.p50", "rtt_p50_us"),
     "Token Round-Trip p50", "us"),
    (("token_ping_pong.p95_us", "token_rtt_p95_us", "token_round_trip_p95_us",
      "token_round_trip_us.p95", "rtt_p95_us"),
     "Token Round-Trip p95", "us"),
    (("token_ping_pong.p99_us", "token_rtt_p99_us", "token_round_trip_p99_us",
      "token_round_trip_us.p99", "rtt_p99_us"),
     "Token Round-Trip p99", "us"),
    (("token_ping_pong.mean_us", "token_rtt_mean_us"),
     "Token Round-Trip Mean", "us"),
    (("token_ping_pong.iters",),
     "Token Ping-Pong Iterations", "iters"),
    (("activation_64k.baseline_mb_s", "activation_throughput_naive_mb_s",
      "activation_naive_mb_s", "naive_throughput_mb_s", "naive_throughput_mbps",
      "activation_throughput_mb_s.naive"),
     "Activation Throughput (Baseline/Naive)", "MB/s"),
    (("activation_64k.tuned_mb_s", "activation_throughput_tuned_mb_s",
      "activation_tuned_mb_s", "tuned_throughput_mb_s", "tuned_throughput_mbps",
      "activation_throughput_mb_s.tuned"),
     "Activation Throughput (Tuned)", "MB/s"),
    (("activation_64k.speedup", "throughput_speedup", "activation_speedup", "speedup"),
     "Throughput Speedup", "x"),
    (("activation_64k.pool_hit_rate_pct", "buffer_pool_hit_rate_pct",
      "pool_hit_rate_pct", "hit_rate_pct", "buffer_pool.hit_rate_pct"),
     "Buffer Pool Hit Rate", "%"),
    (("activation_64k.pool_hits", "buffer_pool_hits", "pool_hits", "buffer_pool.hits"),
     "Buffer Pool Hits", "count"),
    (("activation_64k.pool_misses", "buffer_pool_misses", "pool_misses", "buffer_pool.misses"),
     "Buffer Pool Misses", "count"),
    (("activation_64k.pool_allocations", "buffer_pool_allocations", "pool_allocations"),
     "Buffer Pool Allocations", "count"),
    (("activation_64k.pool_evictions", "buffer_pool_evictions",
      "pool_evictions", "buffer_pool.evictions"),
     "Buffer Pool Evictions", "count"),
    (("activation_64k.payload_bytes",),
     "Activation Payload Size", "bytes"),
    (("activation_64k.iters",),
     "Activation Frames", "frames"),
    (("total_elapsed_ms",),
     "Total Benchmark Elapsed", "ms"),
]


def default_bench_bin() -> Path:
    if os.name == "nt":
        return DEFAULT_BENCH_BIN_WIN
    if DEFAULT_BENCH_BIN_POSIX.exists():
        return DEFAULT_BENCH_BIN_POSIX
    return DEFAULT_BENCH_BIN_WIN


def resolve_bench_bin(raw_path: str | None) -> Path:
    if not raw_path:
        return default_bench_bin()
    candidate = Path(raw_path)
    if candidate.is_file():
        return candidate.resolve()
    repo_relative = REPO_ROOT / candidate
    if repo_relative.is_file():
        return repo_relative.resolve()
    return candidate


def collect_platform_info() -> dict[str, str]:
    return {
        "system": platform.system(),
        "release": platform.release(),
        "version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }


def _flatten_value(prefix: str, value: Any, out: list[tuple[str, Any]]) -> None:
    if isinstance(value, dict):
        if not value:
            out.append((prefix, "{}"))
            return
        for k, v in value.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            _flatten_value(key, v, out)
    elif isinstance(value, list):
        if not value:
            out.append((prefix, "[]"))
        elif all(not isinstance(item, (dict, list)) for item in value):
            out.append((prefix, ", ".join(str(item) for item in value)))
        else:
            for idx, item in enumerate(value):
                _flatten_value(f"{prefix}[{idx}]", item, out)
    else:
        out.append((prefix, value))


def flatten_records(records: list[Any]) -> list[tuple[str, Any]]:
    """Flatten parsed BENCH_JSON records into ordered (key, scalar_value) pairs."""
    flat: list[tuple[str, Any]] = []
    seen_keys: set[str] = set()
    multi = len(records) > 1

    for idx, rec in enumerate(records):
        prefix = ""
        if isinstance(rec, dict):
            tag = None
            for tag_key in ("benchmark", "name", "suite", "stage"):
                val = rec.get(tag_key)
                if isinstance(val, str) and val.strip():
                    tag = val.strip()
                    break
            items: list[tuple[str, Any]] = []
            if multi and tag is not None:
                for k, v in rec.items():
                    if k in ("benchmark", "name", "suite", "stage") and v == tag:
                        continue
                    _flatten_value(f"{tag}.{k}", v, items)
                if not items:
                    items.append((tag, "ok"))
            else:
                _flatten_value(prefix, rec, items)
        else:
            items = []
            _flatten_value(f"record[{idx}]", rec, items)

        for key, val in items:
            unique_key = key
            if unique_key in seen_keys:
                unique_key = f"record_{idx}.{key}"
            seen_keys.add(unique_key)
            flat.append((unique_key, val))

    return flat


def infer_unit(key: str) -> str:
    lower = key.lower()
    if lower.endswith(("_us", ".us")):
        return "us"
    if lower.endswith(("_ms", ".ms")):
        return "ms"
    if lower.endswith(("_ns", ".ns")):
        return "ns"
    if lower.endswith(("_mb_s", "_mbps", ".mb_s", ".mbps")):
        return "MB/s"
    if lower.endswith(("_gb_s", "_gbps", ".gb_s", ".gbps")):
        return "GB/s"
    if lower.endswith(("_pct", "_percent", ".pct")):
        return "%"
    if lower.endswith(("_bytes", ".bytes")):
        return "bytes"
    if lower.endswith(("_tokens_s", "_tok_s")):
        return "tok/s"
    return "-"


def format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if abs(value) >= 1000.0:
            return f"{value:.2f}"
        if abs(value) >= 1.0:
            return f"{value:.3f}".rstrip("0").rstrip(".")
        return f"{value:.4f}".rstrip("0").rstrip(".")
    if value is None:
        return "null"
    return str(value).replace("\r", " ").replace("\n", " ")


def build_table_rows(flat_metrics: list[tuple[str, Any]]) -> list[tuple[str, str, str]]:
    """Order known metrics first, then append all remaining keys cleanly."""
    alias_lookup: dict[str, tuple[int, str, str]] = {}
    for order_idx, (aliases, label, unit) in enumerate(KNOWN_METRICS):
        for alias in aliases:
            alias_lookup[alias] = (order_idx, label, unit)

    known_rows: list[tuple[int, str, str, str]] = []
    other_rows: list[tuple[str, str, str]] = []

    for key, val in flat_metrics:
        lower_key = key.lower()
        formatted_val = format_scalar(val)
        if lower_key in alias_lookup:
            order_idx, label, unit = alias_lookup[lower_key]
            known_rows.append((order_idx, label, formatted_val, unit))
        else:
            other_rows.append((key, formatted_val, infer_unit(key)))

    known_rows.sort(key=lambda item: item[0])
    rows = [(label, val, unit) for _, label, val, unit in known_rows]
    rows.extend(other_rows)
    return rows


def render_markdown_table(rows: list[tuple[str, str, str]]) -> str:
    def esc(text: str) -> str:
        return text.replace("|", "\\|")

    headers = ("Metric", "Value", "Unit")
    escaped_rows = [(esc(m), esc(v), esc(u)) for m, v, u in rows]
    widths = [
        max(len(headers[0]), *(len(r[0]) for r in escaped_rows)) if escaped_rows else len(headers[0]),
        max(len(headers[1]), *(len(r[1]) for r in escaped_rows)) if escaped_rows else len(headers[1]),
        max(len(headers[2]), *(len(r[2]) for r in escaped_rows)) if escaped_rows else len(headers[2]),
    ]

    def fmt_row(cols: tuple[str, str, str]) -> str:
        return (
            f"| {cols[0].ljust(widths[0])} "
            f"| {cols[1].rjust(widths[1])} "
            f"| {cols[2].ljust(widths[2])} |"
        )

    sep = (
        f"| {'-' * widths[0]} "
        f"| {'-' * max(1, widths[1] - 1)}: "
        f"| {'-' * widths[2]} |"
    )
    lines = [fmt_row(headers), sep]
    lines.extend(fmt_row(r) for r in escaped_rows)
    return "\n".join(lines)


def parse_bench_json_lines(stdout: str) -> list[Any]:
    records: list[Any] = []
    for line_no, raw_line in enumerate(stdout.splitlines(), start=1):
        stripped = raw_line.lstrip()
        if not stripped.startswith(BENCH_PREFIX):
            continue
        payload = stripped[len(BENCH_PREFIX):].strip()
        if not payload:
            raise ValueError(f"Line {line_no}: empty {BENCH_PREFIX} payload")
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Line {line_no}: invalid JSON after {BENCH_PREFIX}: {exc} (line: {raw_line!r})"
            ) from exc
        records.append(parsed)
    return records


def run_benchmark_binary(bench_bin: Path, timeout_s: int) -> tuple[int, str, str]:
    if not bench_bin.is_file():
        raise FileNotFoundError(
            f"Benchmark binary not found: {bench_bin}\n"
            "Build it first (e.g., cmake --build compute-engine/build --target gpumesh_bench_pipeline) "
            "or pass --bench-bin <path>."
        )
    proc = subprocess.run(
        [str(bench_bin)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    return proc.returncode, proc.stdout, proc.stderr


def run_spec_validation(timeout_s: int) -> dict[str, Any]:
    if not VALIDATE_SPECS_SCRIPT.is_file():
        return {
            "script": str(VALIDATE_SPECS_SCRIPT),
            "passed": False,
            "exit_code": 1,
            "stdout": "",
            "stderr": f"Spec validator script not found: {VALIDATE_SPECS_SCRIPT}",
        }
    proc = subprocess.run(
        [sys.executable, str(VALIDATE_SPECS_SCRIPT)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout_s,
    )
    return {
        "script": str(VALIDATE_SPECS_SCRIPT.relative_to(REPO_ROOT)),
        "passed": proc.returncode == 0,
        "exit_code": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run GPUmesh Milestone 7 pipeline transport benchmarks and report metrics."
    )
    parser.add_argument(
        "--bench-bin",
        type=str,
        default=None,
        help=(
            "Path to the gpumesh_bench_pipeline executable "
            f"(default: {default_bench_bin()})."
        ),
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Optional output path to write structured JSON benchmark report.",
    )
    parser.add_argument(
        "--include-specs",
        action="store_true",
        help="Also run infrastructure/scripts/validate_specs.py and include status in output.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="Subprocess execution timeout in seconds (default: 120).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.timeout <= 0:
        print("Error: --timeout must be a positive integer.", file=sys.stderr)
        return 2

    bench_bin = resolve_bench_bin(args.bench_bin)

    try:
        exit_code, stdout, stderr = run_benchmark_binary(bench_bin, args.timeout)
    except FileNotFoundError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except subprocess.TimeoutExpired:
        print(f"Error: Benchmark binary timed out after {args.timeout}s: {bench_bin}", file=sys.stderr)
        return 1
    except OSError as exc:
        print(f"Error: Failed to execute benchmark binary {bench_bin}: {exc}", file=sys.stderr)
        return 1

    if exit_code != 0:
        print(f"Error: Benchmark binary exited with code {exit_code}: {bench_bin}", file=sys.stderr)
        if stderr.strip():
            print(stderr.strip(), file=sys.stderr)
        elif stdout.strip():
            print(stdout.strip(), file=sys.stderr)
        return exit_code if exit_code > 0 else 1

    try:
        records = parse_bench_json_lines(stdout)
    except ValueError as exc:
        print(f"Error: Failed to parse benchmark output: {exc}", file=sys.stderr)
        return 1

    if not records:
        print(
            f"Error: Benchmark binary {bench_bin} exited 0 but emitted no '{BENCH_PREFIX}' lines.",
            file=sys.stderr,
        )
        return 1

    flat_metrics = flatten_records(records)
    table_rows = build_table_rows(flat_metrics)

    print(f"### GPUmesh Milestone 7 Benchmark Results (`{bench_bin.name}`)\n")
    print(render_markdown_table(table_rows))

    spec_result: dict[str, Any] | None = None
    if args.include_specs:
        try:
            spec_result = run_spec_validation(args.timeout)
        except subprocess.TimeoutExpired:
            print(f"\nError: validate_specs.py timed out after {args.timeout}s.", file=sys.stderr)
            return 1
        print("\n### Frozen Spec Validation\n")
        if spec_result["stdout"].strip():
            print(spec_result["stdout"].strip())
        if spec_result["stderr"].strip():
            print(spec_result["stderr"].strip(), file=sys.stderr)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        report: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "platform": collect_platform_info(),
            "bench_bin": str(bench_bin),
            "exit_code": exit_code,
            "raw_records": records,
            "metrics": {k: v for k, v in flat_metrics},
        }
        if spec_result is not None:
            report["spec_validation"] = {
                "script": spec_result["script"],
                "passed": spec_result["passed"],
                "exit_code": spec_result["exit_code"],
            }
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote JSON report to {out_path}")

    if spec_result is not None and not spec_result["passed"]:
        print("\nError: Spec validation failed.", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
