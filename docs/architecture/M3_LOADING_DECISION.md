# Milestone 3 Decision: Tensor-Loading Strategy (ADR-023)

**Status:** Adopted (Milestone 3 Decision Gate)  
**Baseline:** GPUmesh Architecture Specification `v1.2-frozen` (Section 8.6 / Section 7)  
**Related Contracts:** [ARCHITECTURE_v1.2-frozen.md](./ARCHITECTURE_v1.2-frozen.md), [MANIFEST_SCHEMA.md](./MANIFEST_SCHEMA.md), [PROTOCOLS.md](../api/PROTOCOLS.md)  
**Target Milestones:** Initial implementation in **Milestone 4**; Option B benchmark & optional swap in **Milestone 7**

---

## 1. Context

GPUmesh stores **one canonical GGUF file plus one `manifest.json`** per model version (ADR-005, ADR-014, ADR-015). Static pre-sliced stage GGUF files are not produced. Workers dynamically fetch only their assigned global and layer byte ranges over HTTP Range (`206 Partial Content`), verify per-tensor and per-layer SHA-256 checksums, and persist them in the canonical worker cache layout:

```text
cache/models/<model_id>/
├── manifest.json
├── global/
│   ├── token_embd.weight.bin
│   ├── output_norm.weight.bin
│   ├── output.weight.bin          # omitted when tied_embeddings == true
│   └── checksums.json
└── layers/
    ├── layer-000/
    │   ├── tensors.bin            # concatenated layer tensors in ordinal name order
    │   └── checksums.json
    └── layer-NNN/
        ├── tensors.bin
        └── checksums.json
```

Role-specific tensor sets fetched per `ShardAssignment`:
- `FIRST`: `global/token_embd.weight` + layers `[start_layer..end_layer]`
- `MIDDLE`: layers `[start_layer..end_layer]` only
- `LAST`: layers `[start_layer..end_layer]` + `global/output_norm.weight` + (`global/output.weight` if `!tied_embeddings`, else `global/token_embd.weight`)
- `SINGLE`: all global tensors + all layers `[0..L-1]`

Milestone 3 must decide how a worker turns those cached canonical blobs into live `llama.cpp` / GGML backend tensors in Milestone 4:

- **Option A — Synthetic Local GGUF Assembly:** Fetch the canonical GGUF header metadata plus the assigned global and layer byte ranges, assemble a minimal valid local `.gguf` file per worker shard (rewriting header counts/offsets for the assigned subset), and invoke `llama.cpp`'s standard GGUF file loader (`llama_model_load_from_file`).
- **Option B — Direct GGML Buffer Population:** Skip local `.gguf` file assembly entirely; construct the `llama_model` metadata and GGML tensor graph from `manifest.json`, allocate backend buffers directly, and copy/map tensor payloads straight from `global/*.bin` and `layers/layer-NNN/tensors.bin`.

---

## 2. Evaluation Matrix

| Criterion | Option A: Synthetic Local GGUF Assembly | Option B: Direct GGML Buffer Population |
|---|---|---|
| **Implementation Complexity** | **Low–Moderate.** Requires a compact GGUF header/metadata writer that filters tensor info entries and recomputes relative `offset` values aligned to `general.alignment`. Standard `llama.cpp` parsing, validation, and quantization metadata handling are reused intact. | **High.** Must replicate `llama_model_loader` responsibilities: tensor naming/mapping per Llama 3/3.x architecture variant, exact GGML tensor shapes/strides, quantized block-size invariants, backend buffer type selection, and GPU offload placement. |
| **Maintainability with `llama.cpp` Updates** | **High.** Depends primarily on the stable GGUF v2/v3 file format contract and a minimal loader fork (needed only for partial-layer skips and ADR-018 graph patches). Rebasing onto newer `llama.cpp` commits touches very few files. | **Low–Moderate.** Tightly coupled to internal `llama.cpp` structs (`llama_model`, `llama_tensor_buft_overrides`, private `ml` loader helpers) that evolve frequently between upstream commits. |
| **Memory & Disk Overhead** | **Moderate disk overhead, low steady-state RAM.** Materializing a synthetic `.gguf` duplicates assigned shard bytes on local disk (unless replaced later by OS sparse/hardlink or tmpfs strategies). Once assembled, `llama.cpp` can `mmap` it directly with low heap pressure and standard page-cache behavior. | **Minimal disk overhead, lowest peak I/O.** Zero byte duplication on disk; reads or streams directly from `global/` and `layers/layer-NNN/tensors.bin` into host/device GGML buffers. |
| **Partial-Layer Compatibility (ADR-018)** | **Equivalent at runtime, simpler at load time.** Metadata declares the assigned `[start_layer..end_layer]` (and role-appropriate global tensors, honoring `tied_embeddings`). Still requires the two mandatory Milestone 4 `llama.cpp` patches: (1) `llama_set_causal_attn(ctx, true)` on intermediate shards, and (2) `inp_out_ids` output selection patched to fire at shard-final `end_layer`. | **Equivalent at runtime, more error-prone at load time.** Requires the exact same two ADR-018 patches (`llama_set_causal_attn` and `inp_out_ids` at `end_layer`), plus custom guards ensuring unset layers outside `[start_layer..end_layer]` are never dereferenced during graph build or buffer allocation. |
| **Recovery Speed (ADR-010)** | **Slightly slower on boundary changes.** When a worker fails and a replacement pipeline assigns *new* layer boundaries, the replacement worker must fetch any missing layer blobs and assemble a new synthetic local `.gguf` (linear local disk write proportional to the shard size) before loading. Caching the canonical `global/` + `layers/` blobs avoids re-downloading already-cached layers. | **Fastest on boundary changes.** No file reassembly step when layer boundaries shift during ADR-010 recovery; the worker immediately maps/copies the updated subset of cached `layers/layer-NNN/tensors.bin` straight into GGML backend buffers. |
| **Quantization & Integrity Safety** | **High.** `llama.cpp` validates GGUF magic, alignment, tensor dimensions, and quantized block sizes (`Q4_K`, `Q8_0`, `F16`, `BF16`, `F32`) during load, catching structural errors before inference starts. | **Moderate.** Loader code must explicitly enforce GGML block/row alignment for every supported quantization format and backend (CPU, CUDA, Vulkan, Metal). |

---

## 3. Adopted Decision

> **Decision (ADR-023):** Adopt **Option A (Synthetic Local GGUF Assembly)** for **Milestone 4**, isolated behind a dedicated `IShardLoader` interface, while retaining the canonical `cache/models/<model_id>/{manifest.json, global/*, layers/layer-NNN/{tensors.bin, checksums.json}}` on-disk cache layout so **Option B (Direct GGML Buffer Population)** can be implemented, benchmarked, and swapped in during **Milestone 7** with **zero changes** to the wire protocol, control-plane gRPC schema, or `manifest.json` format.

### Rationale

1. **De-risks Milestone 4 (Real Pipeline Runtime):** Milestone 4 already carries high-risk `llama.cpp` graph-execution work (`FIRST`/`MIDDLE`/`LAST`/`SINGLE` role execution, P2P hidden-state handoff, KV-cache management, RoPE `sequence_pos`, `llama_set_causal_attn(ctx, true)`, and the `inp_out_ids` shard-final patch). Using Option A ensures tensor deserialization, quantization compatibility, and GGUF validation work reliably out of the box via the standard `llama.cpp` load path.
2. **Low Maintenance Surface:** Pinning and minimally patching `llama.cpp` around a valid synthetic GGUF dramatically simplifies rebases compared to maintaining a parallel reimplementation of `llama_model_loader`.
3. **Preserves Future Performance Path:** Because Option A consumes the exact canonical `global/` and `layers/layer-NNN/` cache blobs (and never replaces them as the source of truth), Option B remains a pure internal backend swap behind `IShardLoader`. Milestone 6 (multi-PC networking) and Milestone 7 (optimization) inherit zero format migration debt.
4. **Acceptable Recovery Tradeoff for M4–M6:** During ADR-010 recovery, re-fetching missing ranges over the network and recomputing prefill for `prompt_tokens + committed_tokens` are expected to sit alongside local shard assembly. Retaining canonical layer blobs eliminates redundant downloads, and synthetic assembly time will be measured explicitly to decide whether Option B is warranted in Milestone 7.

---

## 4. `IShardLoader` Architectural Boundary

To keep Option A and Option B cleanly interchangeable, Milestone 4 isolates shard materialization behind a single loader boundary:

```cpp
// Conceptual contract (implemented in Milestone 4 inside compute-engine/model-loader/)
struct LoadedShardHandle {
    std::string model_id;
    std::string model_version;
    StageRole role;
    uint32_t start_layer;
    uint32_t end_layer;
    bool tied_embeddings;
    std::string synthetic_gguf_path; // Populated by Option A; empty for Option B.
};

class IShardLoader {
public:
    virtual ~IShardLoader() = default;

    // Reads verified blobs from cache/models/<model_id>/ and prepares a shard
    // consumable by the active llama.cpp / GGML compute backend.
    virtual bool prepare_shard(const ShardAssignment& assignment,
                               const std::string& cache_root,
                               LoadedShardHandle& out_handle,
                               std::string& error_out) = 0;

    // Releases temporary synthetic files or loader-owned staging buffers.
    virtual void release_shard(const LoadedShardHandle& handle) = 0;
};
```

- **Option A (`SyntheticGgufShardLoader`):** Assembles a temporary worker-local shard file (e.g., `cache/staging/<model_id>-<role>-<start>-<end>.gguf`), verifies header offsets and alignment, writes atomically via `.tmp` → fsync → rename, and exposes `synthetic_gguf_path` to `llama_model_load_from_file`. On boundary reassignment or eviction, `release_shard` cleans up unused synthetic files while leaving `global/` and `layers/` untouched.
- **Option B (`DirectGgmlShardLoader`, Milestone 7 candidate):** Leaves `synthetic_gguf_path` empty and feeds `ggml_tensor` backend buffers directly from `global/*.bin` and `layers/layer-NNN/tensors.bin` using `manifest.json` offsets and shapes.

### Synthetic GGUF Assembly Rules (Option A)

1. Verify `manifest.json` SHA-256 and cached per-tensor / per-layer SHA-256 checksums before assembling.
2. Copy canonical GGUF key-value metadata, keeping `general.architecture = "llama"` and `general.alignment` intact.
3. Include only tensors required for `assignment.role` and `[assignment.start_layer..assignment.end_layer]`, preserving `tied_embeddings` semantics (on `LAST`, reuse `token_embd.weight` when `tied_embeddings == true` and omit `output.weight`).
4. Recompute sequential tensor data `offset` values aligned to `general.alignment` and update `tensor_count` in the header.
5. Stream verified payloads from `global/` and `layers/layer-NNN/tensors.bin` into `<target>.tmp`, fsync, and atomically rename into place.

---

## 5. Consequences & Risks

- **Positive:** Faster time to first real distributed Llama 3 inference in Milestone 4; clean upstream `llama.cpp` rebase story; zero wire/manifest churn when switching loaders later; built-in quantization validation.
- **Negative / Mitigated:**
  - *Temporary disk amplification* (up to ~1× assigned shard size per active layer split). **Mitigation:** Store synthetic files in a dedicated staging directory cleaned on `release_shard()` and bounded by disk-cache quotas.
  - *Extra sequential write on ADR-010 boundary change.* **Mitigation:** Reuse existing synthetic file if `(model_id, model_version, role, start_layer, end_layer)` already exists; otherwise track assembly latency in telemetry to inform Milestone 7.

---

## 6. Milestone 4 Validation & Milestone 7 Re-Evaluation Criteria

Option A will be validated in **Milestone 4** and benchmarked head-to-head against Option B in **Milestone 7** using the following criteria (no synthetic benchmark numbers are assumed prior to measurement):

- **Milestone 4 Exit Gate (Option A):**
  - Load `FIRST`, `MIDDLE`, `LAST`, and `SINGLE` shards for a standard `llama` GGUF model (both `tied_embeddings = true` and `false` configurations where available).
  - Verify `llama_set_causal_attn(ctx, true)` and `inp_out_ids` shard-final `end_layer` patch produce logits matching single-node reference output within tolerance.
  - Confirm ADR-010 recovery with changed `[start_layer..end_layer]` boundaries reuses cached `layers/layer-NNN/` blobs without re-downloading them.
- **Milestone 7 Benchmark Trigger (Option B Swap Evaluation):**
  - Measure per-worker cold load latency, ADR-010 boundary-change recovery latency, peak disk usage, and peak host RAM across representative Llama 3 quantizations (e.g., `Q4_K_M`, `Q8_0`, `F16`).
  - Swap the default `IShardLoader` implementation to Option B only if it yields a material improvement in recovery latency or disk footprint while passing identical logit-equivalence and quantization regression tests.
