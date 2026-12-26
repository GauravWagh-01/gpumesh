# GPUmesh v2.1 Freeze Verification & Benchmark Report

**Date:** 2026-12-23 (benchmark & hardening refresh 2026-12-26)  
**Scope:** Verification of all 5 items in [ARCHITECTURE_v2.1.md §22.1](file:///D:/GPU%20Project/GPUmesh/docs/architecture/ARCHITECTURE_v2.1.md#L1053-L1060) before freezing the v2.1 architecture.

---

## 1. GPMS v1 vs v2 Wire Protocol Reconciliation

Inspected [wire_protocol.hpp](file:///D:/GPU%20Project/GPUmesh/compute-engine/core/include/gpumesh/wire_protocol.hpp) (`kWireVersion = 1`) and [ARCHITECTURE_v2.1.md §12](file:///D:/GPU%20Project/GPUmesh/docs/architecture/ARCHITECTURE_v2.1.md#L551-L622) (`version = 2`).

### 1.1 Exact Prefix & Offset Compatibility

| Offset | Size | GPMS v1 (`wire_protocol.hpp`) | GPMS v2 (`ARCHITECTURE_v2.1.md §12.1`) | Compatibility |
| --- | --- | --- | --- | --- |
| `0` | 4 B (`uint32_t`) | `magic` = `0x47504D53u` (LE `"GPMS"`) | `magic` = bytes `G P M S` | **Identical** |
| `4` | 2 B (`uint16_t`) | `version` = `1` (`kWireVersion`) | `version` = `2` | **Identical** (version dispatch at byte 4) |
| `6` | 2 B (`uint16_t`) | `message_type` (`MessageType`: `1..8`) | `header_len` = `64` | **Diverges at offset 6** |

### 1.2 Frame Layout Comparison

- **GPMS v1 (`kWireHeaderSize = 54` bytes, single-entry):**
  - `0..3`: `magic` (`uint32_t`)
  - `4..5`: `version` (`uint16_t` = `1`)
  - `6..7`: `message_type` (`uint16_t`: `ACTIVATION_DATA=1`, `TOKEN_ID=2`, `PREFILL_COMPLETE=3`, `DECODE_COMPLETE=4`, `SESSION_ERROR=5`, `HEARTBEAT=6`, `CANCEL=7`, `TRANSFER_ACK=8`)
  - `8..15`: `session_id` (`uint64_t`)
  - `16..19`: `sequence_id` (`uint32_t`)
  - `20..23`: `sequence_pos` (`uint32_t`)
  - `24..25`: `stage_id` (`uint16_t`)
  - `26..27`: `tensor_id` (`uint16_t`)
  - `28..29`: `data_type` (`uint16_t`)
  - `30..45`: `dims[4]` (`4 × uint32_t`)
  - `46..53`: `payload_length` (`uint64_t`, max `kMaxPayloadBytes = 256 MiB`)
- **GPMS v2 (64-byte header + `entry_count × 64`-byte entry table + 64-byte-aligned payload):**
  - **Header (64 bytes):** `magic` (`0`, 4 B), `version=2` (`4`, 2 B), `header_len=64` (`6`, 2 B), `frame_type` (`8`, 2 B: `HELLO=1`, `ACTIVATIONS=2`, `TOKEN_ID=3`, `DECODE_COMPLETE=4`, `CREDIT=5`, `PING=6`, `PONG=7`, `ERROR=8`), `flags` (`10`, 2 B), `body_len` (`12`, 4 B, max `64 MiB`), `pipeline_id` UUID (`16`, 16 B), `pipeline_generation_id` (`32`, 8 B), `batch_id` (`40`, 8 B), `entry_count` (`48`, 4 B), `entry_len=64` (`52`, 2 B), `stage_index` (`54`, 1 B `uint8_t`), `dtype` (`55`, 1 B `uint8_t`: `1=F32`; `2=F16` and `3=BF16` reserved), `link_seq` (`56`, 8 B).
  - **Entry (64 bytes each):** `session_id` UUID (`0`, 16 B), `turn_id` UUID (`16`, 16 B), `sequence_id` (`32`, 4 B), `sequence_pos` (`36`, 4 B), `token_count` (`40`, 4 B), `token_index` (`44`, 4 B), `phase` (`48`, 1 B: `1=PREFILL`, `2=DECODE`), `entry_flags` (`49`, 1 B), `status` (`50`, 2 B), `payload_offset` (`52`, 4 B), `payload_len` (`56`, 4 B), reserved zero (`60`, 4 B).

### 1.3 Migration & Coexistence Rules (§14.4)

| Stage | Data Plane | Control Plane | Rules |
| --- | --- | --- | --- |
| `v1.2` | `GPMS` v1 + GPMA | Legacy | Baseline |
| `v2-M1` | `GPMS` v1 + GPMA | mTLS | Cluster CA + node enrollment active |
| `v2-M2` transition | `security.mode = gpma \| mtls` | mTLS | Coordinator selects mode per pipeline; **no in-band negotiation or fallback**; `GPMS` v2 runs **only** with `mtls`; mixed pipelines are never built; `gpma` requires explicit admin setting and logs a warning |
| `v2-M2` exit | `GPMS` v2 + mTLS only | mTLS | GPMA code and shared secrets removed |

**Status:** Reconciled. v1 and v2 share `magic` (`@0`, `uint32_t`) and `version` (`@4`, `uint16_t`), enabling clean codec dispatch without ambiguity.

---

## 2. Pinned `llama.cpp` Commit & API Readiness

- **Pinned commit (`git -C third_party/llama.cpp rev-parse HEAD`):** `892a853fd86852ea26e14c68d1202954b8b4b12d`

### 2.1 Split-Layer Execution ([0001-gpumesh-m4-partial-shard.patch](file:///D:/GPU%20Project/GPUmesh/third_party/patches/llama.cpp/0001-gpumesh-m4-partial-shard.patch))

Verified present in the M4 partial-shard patch:
- `llama_hparams` (`src/llama-hparams.h`): `n_layer_shard_end` (`gpumesh.shard_end_layer`) and `shard_intermediate` (`gpumesh.stage_role` in `{"FIRST", "MIDDLE"}`).
- `llama_context` (`src/llama-context.cpp`): forces `cparams.causal_attn = true` when `hparams.shard_intermediate` is true.
- `llama_model_llama::load_arch_tensors` (`src/models/llama.cpp`): marks `token_embd.weight` and `output_norm.weight` as `TENSOR_NOT_REQUIRED` (and aliases `output` to `tok_embd` only when `tok_embd != NULL`).
- `llm_graph_context::build_inp_embd` (`src/llama-graph.cpp`): guards `ggml_get_rows` and `has_mixed` on `tok_embd != nullptr`, allowing `MIDDLE`/`LAST` shards to accept raw hidden-state embeddings.
- `llama_model_llama::graph` (`src/models/llama.cpp`): selects `inp_out_ids` at `shard_end_layer` and skips `output_norm` / `lm_head` (`model.output`) when null on `FIRST`/`MIDDLE` shards.

### 2.2 Per-Sequence KV Truncation & Multi-Sequence Batching ([llama.h](file:///D:/GPU%20Project/GPUmesh/third_party/llama.cpp/include/llama.h))

- **Per-sequence KV truncation:**
  - `llama_get_memory(const struct llama_context * ctx)` (`llama.h:605`) returns `llama_memory_t`.
  - `llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1)` (`llama.h:806-810`) removes tokens in `[p0, p1)` for `seq_id` (passing `p1 < 0` truncates `[p0, inf)`).
- **Multi-sequence batching:**
  - `llama_context_params::n_seq_max` (`llama.h:382`) and `llama_n_seq_max(const struct llama_context * ctx)` (`llama.h:601`) expose `n_seq_max > 1` (with `swa_full` and `kv_unified` flags at `llama.h:428-433`).
  - `llama_batch_ext` APIs (`llama_batch_ext_init`, `llama_batch_ext_free`, `llama_batch_ext_clear`, `llama_batch_ext_add_token`, `llama_batch_ext_add_embd`, `llama_batch_ext_add_seq`, `llama_batch_ext_set_pos`, `llama_batch_ext_set_output_embd`, `llama_batch_ext_set_output_logits`, `llama_process`) are declared at `llama.h:1038-1128`.
- **Observed gap / caveat:** `llama.h:1122` contains `// TODO: implement get_embeddings() and get_logits() for llama_batch_ext`. M4 integration must verify whether `llama_get_logits_ith` / `llama_get_embeddings_ith` work with `llama_process` or whether `llama_batch` + `llama_decode` should be used until upstream completes `llama_batch_ext` output getters.

---

## 3. gRPC / Protobuf & Toolchain Versions

Inspected [pom.xml](file:///D:/GPU%20Project/GPUmesh/backend/gpumesh-server/pom.xml) and host PATH:

| Component | Pinned Version / Status | Notes |
| --- | --- | --- |
| Java (`maven.compiler.{source,target,release}`) | `25` | Default build is zero-dependency offline JDK 25 |
| `gpumesh.spec.version` | `1.2-frozen` | — |
| `spring-boot.version` | `3.5.16` | Opt-in `spring-boot` Maven profile |
| `grpc.version` | `1.86.0` | `grpc-netty-shaded`, `grpc-protobuf`, `grpc-stub`, `protoc-gen-grpc-java` |
| `protobuf.version` | `4.37.0` | `protobuf-java`, `protoc` artifact |
| `os-maven-plugin.version` | `1.7.1` | Classifier detection |
| `protobuf-maven-plugin.version` | `0.6.1` | `org.xolstice.maven.plugins`, proto root `../../shared/protobuf` |
| System `protoc` in `PATH` | **Not installed** | `Get-Command protoc -ErrorAction SilentlyContinue` returned nothing (exit 1); Maven `-Pspring-boot` resolves `protoc:4.37.0` via `protocArtifact` |

---

## 4. Live Baseline Benchmarks & v2.1 Numeric Targets

### 4.1 Measured Baseline (2026-12-26 refresh; `gpumesh_bench_pipeline.exe`)

Executed from `D:\GPU Project\GPUmesh` (`gpumesh_bench_pipeline.exe`):

| Metric | Measured Value | Unit |
| --- | ---: | --- |
| `TOKEN_ID` Round-Trip p50 | `42.40` | us |
| `TOKEN_ID` Round-Trip p95 | `56.12` | us |
| `TOKEN_ID` Round-Trip p99 | `62.51` | us |
| `TOKEN_ID` Round-Trip Mean (500 iters) | `44.36` | us |
| `ACTIVATION_DATA` Baseline/Naive (64 KiB, 200 frames) | `1287.96` | MB/s |
| `ACTIVATION_DATA` Tuned / Scatter-Gather (64 KiB, 200 frames) | `1864.55` | MB/s (`1.45x`) |
| `TensorBufferPool` Hit Rate | `99.5` | % (`398` hits, `2` misses, `2` allocs, `0` evictions) |
| Total Benchmark Elapsed | `58.75` | ms |
| Frozen Spec Validator (`python infrastructure/scripts/validate_specs.py`) | `ALL CHECKS PASSED` | 5/5 checks |

### 4.1b GPMS v2 mTLS Benchmark (`gpumesh_bench_mtls.exe`, TLS 1.3 ECDSA P-256, loopback)

| Metric | Measured Value | Unit |
| --- | ---: | --- |
| PING/PONG RTT p50 / p99 (200 iters) | `60.10` / `119.83` | us |
| GPMS v2 `ACTIVATIONS` 4 KiB p50 / p99 | `45.90` / `90.96` | us |
| GPMS v2 `ACTIVATIONS` 4 KiB throughput | `99.48` | MB/s |
| GPMS v2 `ACTIVATIONS` 64 KiB p50 / p99 | `118.20` / `201.97` | us |
| GPMS v2 `ACTIVATIONS` 64 KiB throughput | `539.27` | MB/s |
| GPMS v2 `ACTIVATIONS` 1 MiB p50 / p99 | `1564.25` / `2068.92` | us |
| GPMS v2 `ACTIVATIONS` 1 MiB throughput | `611.72` | MB/s |
| Java `SchedulerOptimizationTest` micro-benchmark | `107934`–`122438` | plans/sec |

Security negative tests refreshed in the same pass: `gpumesh_test_wire_v2` (truncated header/frame, bad magic/version/header_len/frame_type/entry_len/dtype/phase, entry-table bounds, payload bounds, overlapping/unaligned payloads), `gpumesh_test_mtls_transport` (expired peer certificate, revoked serial, wrong SPIFFE ID/SAN, rogue CA), and `V2NegativeHardeningTest` (enrollment token replay/expiry/rate-limit lockout and cooldown, `TokenCommitManager` stale generation/duplicate mismatch/malformed reconnect, `PipelineLifecycleManager` commandId idempotency and generation fencing).

### 4.2 v2.1 Numeric Performance Targets (§10.3 `T_step` + Baseline)

Per §10.3, `T_step = Σ stages (layers_i × ms_per_layer_i + stage_overhead_i) + Σ forward hops (p95_rtt/2 + activation_bytes / bandwidth) + return hop (p95_rtt/2)`. For Llama 3.2 1B (`n_embd = 2048`, `F32` wire):
- **Decode hop payload:** `1 × 2048 × 4 = 8 KiB`
- **Prefill chunk payload (512 tokens):** `512 × 2048 × 4 = 4 MiB` (~34 ms/hop at 1 Gbit/s, ~168 ms/hop at 200 Mbit/s per §10.3)

The targets below bound **data-plane transport & control-plane overhead** directly from the measured baseline and §10.3/§15.3 budgets, plus **end-to-end (E2E) targets** assuming a 2-stage pipeline on GPU-offloaded nodes (compute `ms_per_layer_i` to be validated in v2-M2/M3):

| Profile | TTFT Target (512-tok prompt, 2-stage) | Inter-Token Latency (ITL, decode) | Recovery Time (§15.3/§15.4) |
| --- | --- | --- | --- |
| **Single-Machine** (loopback / UDS, `1864.55 MB/s`, `p95_rtt = 56.12 us`; mTLS 1 MiB `611.72 MB/s`) | **≤ 250 ms** (wire hop ~2.1 ms for 4 MiB, ~6.5 ms over mTLS) | **≤ 15 ms/tok** (wire hop + return ~0.07 ms) | **≤ 10 s** (local process restart + 512-tok replay) |
| **1 Gbit/s LAN** (`p95_rtt ≤ 2 ms`, ~34 ms/hop @ 4 MiB) | **≤ 400 ms** (wire hop ~35 ms) | **≤ 25 ms/tok** (wire + return ~2.1 ms) | **≤ 15 s** (6 s `UNHEALTHY` §15.3 + rebuild + replay) |
| **200 Mbit/s Wi-Fi** (`p95_rtt ≤ 10 ms`, ~168 ms/hop @ 4 MiB) | **≤ 800 ms** (wire hop ~173 ms) | **≤ 45 ms/tok** (wire + return ~10.3 ms) | **≤ 20 s** (6 s `UNHEALTHY` §15.3 + rebuild + replay) |

---

## 5. Remaining External Gates Before Freeze Sign-Off

1. **GPMS v2 + mTLS TLS-write benchmark (v2-M2):** Loopback mTLS baseline captured via `gpumesh_bench_mtls` (§4.1b); measure `SSL_write` segmented-write overhead over physical 1 Gbit/s LAN and 200 Mbit/s Wi-Fi (§12.3, §22.1 #4) to confirm TLS does not exceed the wire budgets above.
2. **Windows AF_UNIX gRPC verification (§22.1 #3):** Test `grpc-netty-shaded:1.86.0` Unix domain sockets on target Windows versions.
3. **`llama_batch_ext` output getter check (v2-M4):** Verify `llama_get_logits_ith` / `llama_get_embeddings_ith` compatibility with `llama_process` given the `TODO` at `llama.h:1122`.
4. **End-to-end GPU `ms_per_layer_i` profiling:** Populate stage compute terms in §10.3 on target CUDA/Vulkan hardware to validate E2E TTFT and ITL against the targets in §4.2.
