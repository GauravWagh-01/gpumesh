# Milestone 7 — Transport, Memory Pooling & Telemetry Scheduling Optimization Notes (`v1.2-frozen`)

**Status:** Milestone 7 Baseline  
**Related Contracts:** [ARCHITECTURE_v1.2-frozen.md](./ARCHITECTURE_v1.2-frozen.md), [M3_LOADING_DECISION.md](./M3_LOADING_DECISION.md), [PROTOCOLS.md](../api/PROTOCOLS.md)

---

## 1. Overview

Milestone 7 optimizes GPUmesh's P2P binary data plane and control-plane worker placement without altering the frozen `v1.2-frozen` wire header (`54`-byte little-endian `"GPMS"` v1), gRPC control-plane schema, or canonical GGUF + `manifest.json` contract.

Four primary optimizations form the M7 baseline:

1. **Zero-copy `send_frame_view` & capacity-reusing `recv_frame_into`** (`compute-engine/synchronization/`)
2. **`SO_RCVBUF` / `SO_SNDBUF` socket buffer tuning (`set_socket_buffers`)** (`compute-engine/synchronization/`)
3. **Thread-safe `TensorBufferPool`** (`compute-engine/`)
4. **Telemetry-aware composite scoring in `PipelineScheduler.planWithMetrics`** (`backend/gpumesh-server/`)

---

## 2. Data-Plane & Memory Optimizations (`compute-engine/`)

### 2.1 Zero-Copy `send_frame_view` & Capacity-Reusing `recv_frame_into`

- **Location:** `gpumesh::net::TcpSocket` (`compute-engine/synchronization/include/gpumesh/tcp_transport.hpp`, `src/tcp_transport.cpp`)
- **Baseline bottleneck:** Calling `send_frame(header, std::vector<uint8_t>)` requires callers holding raw tensor pointers or pooled buffers to materialize an owning `std::vector<uint8_t>` copy before transmission, while `recv_frame(...)` allocates or resizes transient payload vectors without a dedicated pooled-buffer contract.
- **Optimization:**
  - `send_frame_view` encodes the `54`-byte `FrameHeader` (`encode_header` from `wire_protocol.hpp`) and transmits the caller's contiguous payload slice directly via `send_all(ptr, len)`, avoiding intermediate heap allocations and payload `memcpy`.
  - `recv_frame_into` reads and validates the `54`-byte header (`decode_header` + `validate_header`), resizes a caller-supplied `std::vector<uint8_t>` to `payload_length`, and reads directly into its backing storage. When the destination buffer already has sufficient `capacity()`, steady-state decode and activation transfers perform **zero heap reallocations**.

### 2.2 Socket Buffer Tuning (`set_socket_buffers`)

- **Location:** `gpumesh::net::TcpSocket::set_socket_buffers` (`tcp_transport.hpp` / `tcp_transport.cpp`)
- **Mechanism:** Applies `SO_RCVBUF` and `SO_SNDBUF` via `setsockopt(..., SOL_SOCKET, ...)` (cross-platform Winsock2 / POSIX sockets), complementing `set_nodelay(true)` (`TCP_NODELAY`) and `set_timeouts(...)`.
- **Rationale:**
  - During `PREFILL` and `DECODE`, `ACTIVATION_DATA` frames carry multi-kilobyte to multi-megabyte hidden-state tensors (`[P, H]` / `[1, H]`), where larger kernel socket buffers prevent TCP window stalls across `FIRST -> MIDDLE* -> LAST`.
  - Keeping `TCP_NODELAY` enabled simultaneously prevents Nagle buffering delays on small `58`-byte `TOKEN_ID` return frames (`54`-byte header + `4`-byte `INT32`).
- **OS note:** Operating systems may cap or double requested buffer sizes (e.g., Linux `net.core.rmem_max` / `net.core.wmem_max`, Windows Winsock2 TCP window auto-tuning).

### 2.3 Thread-Safe `TensorBufferPool`

- **Location:** `gpumesh::TensorBufferPool` (`compute-engine/`)
- **Mechanism:**
  - Mutex-guarded best-fit free list storing reusable byte buffers (`std::vector<uint8_t>`), bounded by a configurable pool memory budget / entry limit.
  - Returns **RAII buffer handles** that automatically return the underlying buffer to the pool upon scope exit (exception-safe, zero manual lifecycle management).
  - Performs **best-fit lookup** (selecting the smallest pooled buffer with `capacity >= requested_bytes`) to minimize internal fragmentation across varying prefill (`[P, H]`) and decode (`[1, H]`) activation sizes, evicting excess/stale buffers when capacity limits are exceeded.
  - Tracks **hit**, **miss**, and **eviction** counters (plus derived hit rate `%`) for observability and benchmark verification.

---

## 3. Control-Plane Telemetry Scheduling (`backend/gpumesh-server/`)

### 3.1 `PipelineScheduler.planWithMetrics`

- **Location:** [`PipelineScheduler.java`](../../backend/gpumesh-server/src/main/java/com/gpumesh/scheduler/PipelineScheduler.java)
- **Baseline behavior (`plan`):** Orders `AVAILABLE` workers solely by descending `vramAvailableBytes` (tie-broken by `workerId`).
- **M7 enhancement (`scoreWorker`, `rankWorkers`, `planWithMetrics`):**
  - Computes a deterministic higher-is-better composite score in `[0.0, 1.0]` combining five normalized terms weighted by `SchedulingWeights`:
    - `vramHeadroom` (`vramAvailableBytes / vramTotalBytes`, default weight `0.35`)
    - `gpuIdle` (`(100.0 - gpuUtilizationPct) / 100.0`, default weight `0.25`)
    - `cpuIdle` (`(100.0 - cpuUtilizationPct) / 100.0`, default weight `0.15`)
    - `sessionHeadroom` (`1.0 - (activeSessions / maxConcurrentSessions)`, default weight `0.15`)
    - `latencyScore` (`1.0 / (1.0 + (networkLatencyMs / 100.0))`, default weight `0.10`)
  - Applies neutral defaults when live telemetry is unavailable (`50.0%` GPU/CPU utilization, `50.0 ms` network latency) so missing telemetry never blocks scheduling.
  - `planWithMetrics` selects the highest-scoring worker that fits `singleWorkerRequiredBytes()` for `StageRole.SINGLE`; otherwise orders eligible workers by descending composite score (tie-breaking by `workerId`) and assigns contiguous non-overlapping `[0..totalLayers-1]` layers via Hamilton largest-remainder proportional allocation (`allocateProportionalLayers`).

---

## 4. Running & Interpreting Benchmarks

The Python 3 stdlib-only runner [`tests/performance/run_benchmarks.py`](../../tests/performance/run_benchmarks.py) executes the C++ benchmark binary (`gpumesh_bench_pipeline`), parses `BENCH_JSON:` output lines, renders a Markdown summary table, and optionally emits a JSON report.

### 4.1 Build & Run Commands (PowerShell / Windows)

```powershell
# 1. Configure and build the C++ compute-engine benchmark target
cmake -S compute-engine -B compute-engine/build
cmake --build compute-engine/build --target gpumesh_bench_pipeline

# 2. Run benchmark suite and print Markdown table
python tests/performance/run_benchmarks.py

# 3. Run with a custom binary path, JSON report output, and frozen spec validation
python tests/performance/run_benchmarks.py `
  --bench-bin compute-engine/build/gpumesh_bench_pipeline.exe `
  --out tests/performance/latest_bench.json `
  --include-specs
```

### 4.2 Interpreting Output Metrics

| Metric | What It Measures | Desired Direction |
|---|---|---|
| **Token Round-Trip (`p50` / `p95` / `p99`, `us`)** | End-to-end loopback `TOKEN_ID` / small-frame ping-pong latency percentiles across `TcpSocket` (`TCP_NODELAY` + tuned path). | Lower is better; tight `p99`/`p50` ratio indicates low jitter and no heap-allocation stalls. |
| **Activation Throughput (`Naive` vs `Tuned`, `MB/s`)** | Sustained `ACTIVATION_DATA` streaming rate comparing allocating `send_frame`/`recv_frame` against `send_frame_view` + `recv_frame_into` + `set_socket_buffers`. | Higher `Tuned` throughput and `> 1.0x` speedup over `Naive`. |
| **Buffer Pool Hit Rate (`%`) / Hits / Misses / Evictions** | `TensorBufferPool` reuse efficiency across repeated activation allocations. | High hit rate (`> 90%` in steady-state decode) with minimal evictions once warmed up. |

The `--out <json_path>` report captures `timestamp_utc`, host `platform` metadata (`system`, `release`, `machine`, `processor`, `python_version`), `raw_records`, flattened `metrics`, and optional `spec_validation` status (`validate_specs.py`) for longitudinal regression tracking.

### 4.3 2026-12-26 Refresh (v2.1 RC — Target 5B)

Measured locally on Windows (loopback; MSYS2 UCRT64 `g++ 15.2.0`, JDK `25.0.5.1`):

| Benchmark | Result |
| --- | --- |
| `gpumesh_bench_pipeline` `TOKEN_ID` ping-pong (500 iters) | `p50=42.40 us`, `p95=56.12 us`, `p99=62.51 us`, `mean=44.36 us` |
| `gpumesh_bench_pipeline` `ACTIVATION_DATA` 64 KiB (200 frames) | baseline `1287.96 MB/s`, tuned `1864.55 MB/s`, `1.45x`, pool hit rate `99.50%` |
| `gpumesh_bench_pipeline` total elapsed | `58.75 ms` |
| `gpumesh_bench_mtls` PING/PONG RTT (200 iters) | `min=54.80 us`, `p50=60.10 us`, `p99=119.83 us`, `max=235.90 us` |
| `gpumesh_bench_mtls` `ACTIVATIONS` 4 KiB | `99.48 MB/s`, `p50=45.90 us`, `p99=90.96 us` |
| `gpumesh_bench_mtls` `ACTIVATIONS` 64 KiB | `539.27 MB/s`, `p50=118.20 us`, `p99=201.97 us` |
| `gpumesh_bench_mtls` `ACTIVATIONS` 1 MiB (50 iters) | `611.72 MB/s`, `p50=1564.25 us`, `p99=2068.92 us` |
| `SchedulerOptimizationTest` micro-benchmark (5,000 plans x 8 workers) | `40.84`–`46.32 ms` (`107934`–`122438 plans/sec`) |

The mTLS 1 MiB result (~`612 MB/s`) remains above the 1 Gbit/s LAN wire rate (~`119 MB/s`), so TLS protocol overhead is not the bottleneck on loopback; physical LAN/Wi-Fi validation remains an external hardware gate. Negative security tests in the same refresh cover malformed GPMS v2 frames, expired/revoked/rogue certificates, wrong SPIFFE identity, token replay/expiry/rate-limit lockout, duplicate/conflicting token acks, malformed `Last-Event-ID`, and stale generation fencing.

---

## 5. Future Hardware-Specific Tuning Checklist

- [ ] **Multi-PC LAN MTU & Socket Buffer Sizing:** Enable 9000-byte jumbo frames consistently across NICs and switches on dedicated LAN links; size `set_socket_buffers` to at least `2 * BDP` (`bandwidth_bytes_per_sec * rtt_sec`), and raise Linux `net.core.rmem_max` / `net.core.wmem_max` or verify Windows TCP window auto-tuning (`netsh int tcp show global`).
- [ ] **GPU Backend Offload (`llama.cpp` CUDA / Vulkan):** Rebuild `third_party/llama.cpp` with `-DGGML_CUDA=ON` (NVIDIA) or `-DGGML_VULKAN=ON` (cross-vendor) and link via `GPUMESH_ENABLE_LLAMA_CPP=ON`; tune `n_gpu_layers` and `PipelineScheduler` `safetyMarginBytes` to prevent PCIe fallback on `FIRST`/`LAST` global tensors.
- [ ] **Pinned Host Staging Memory:** Allocate page-locked host staging buffers (e.g., `cudaHostAlloc` / Vulkan host-visible coherent buffers) behind `TensorBufferPool` to eliminate extra CPU-side copies during device-to-host and host-to-device activation handoffs.
- [ ] **ADR-023 Option B Evaluation:** Benchmark Direct GGML Buffer Population against Synthetic Local GGUF Assembly (`IShardLoader`) to reduce shard-loading latency and disk overhead during ADR-010 worker-failure recovery.
