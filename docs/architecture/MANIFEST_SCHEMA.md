# GPUmesh Canonical GGUF Artifact & Manifest Schema (v1.2-frozen)

**Status:** Frozen Contract (Milestone 1)  
**JSON Schema (Draft 2020-12):** [manifest.schema.json](../../shared/schemas/manifest.schema.json)  
**Architecture Baseline:** [ARCHITECTURE_v1.2-frozen.md](./ARCHITECTURE_v1.2-frozen.md) (ADR-005, ADR-014, ADR-015, ADR-019, ADR-020)

GPUmesh stores **one canonical GGUF file plus one `manifest.json`** per model version. Static pre-sliced stage GGUF files are not produced; workers dynamically fetch only their assigned global and layer byte ranges over HTTP Range requests.

---

## 1. Key Schema Concepts

- **Scope:** `architecture` is frozen to `"llama"` (standard Llama 3 / 3.x); `format` is frozen to `"GGUF"`.
- **Dual Offsets:** Every tensor records **both**:
  - `offset`: GGUF-relative byte offset measured from the start of the GGUF tensor data section.
  - `absolute_offset`: absolute byte offset measured from byte `0` of the canonical GGUF file (`data_section_offset + offset`), used directly in HTTP `Range` headers.
- **`global_tensors` & `tied_embeddings`:**
  - Always includes `token_embd.weight` and `output_norm.weight`.
  - When `tied_embeddings == false`, `global_tensors["output.weight"]` **must** be present.
  - When `tied_embeddings == true`, `global_tensors["output.weight"]` **must** be omitted and `LAST`/`SINGLE` reuses `token_embd.weight` for the LM head.
- **`tensors`:** Flat array of every tensor in the GGUF (`layer: null` for globals, `layer: 0..L-1` for transformer blocks `blk.<layer>.*`).
- **`layers`:** Per-layer index (`0..L-1`) listing `tensor_names` sorted lexicographically, total `size_bytes`, and canonical per-layer `sha256`.

---

## 2. Two-Pass Manifest Generation Algorithm

Manifest generation runs once per canonical GGUF during ingestion (`REGISTERED` → `INSPECTING` → `MANIFEST_GENERATED` → `AVAILABLE`).

### Pass 1 — Header, Metadata & Offset Inspection (No Bulk Reads)

1. Open the canonical `.gguf` file for sequential read.
2. Validate GGUF magic (`"GGUF"`), version (`2` or `3`), `tensor_count`, and `metadata_kv_count`.
3. Parse key-value metadata:
   - Verify `general.architecture == "llama"`.
   - Extract `llama.block_count` (`L`), `general.alignment` (default `32`), context length, embedding size, vocab size, and EOS/BOS IDs (optional `metadata`).
4. Parse all `tensor_count` tensor info headers (`name`, `n_dims`, `shape`, `ggml_type`, relative `offset`).
5. Compute `data_section_offset = align_up(header_end_pos, alignment)`.
6. For each tensor:
   - Compute `size_bytes` from tensor shape and GGML block/type byte size.
   - Compute `absolute_offset = data_section_offset + offset`.
   - Assert `absolute_offset + size_bytes <= file_size_bytes` and verify tensor byte ranges do not overlap.
   - Classify tensor:
     - `blk.<N>.*` → `layer = N` (validate `0 <= N < L`).
     - `token_embd.weight`, `output_norm.weight`, `output.weight` → `global_tensors` (`layer = null`).
7. Set `tied_embeddings = !has_tensor("output.weight")`.

### Pass 2 — Streaming SHA-256 Digest Computation

1. Stream the canonical `.gguf` file sequentially from byte `0` to `file_size_bytes` using a bounded buffer (e.g., `4 MiB`):
   - Maintain a full-file SHA-256 hasher for `artifact.sha256`.
   - Feed each tensor's exact byte range `[absolute_offset, absolute_offset + size_bytes)` into that tensor's SHA-256 hasher (note: tensors sorted by `absolute_offset` allow a single linear pass through the file with zero seeks!).
   - Finalize lowercase 64-char hex digest `tensor.sha256`.
2. Populate matching digests in `global_tensors` and `tensors`.
3. For each layer `0..L-1`:
   - Sort `tensor_names` in ascending **UTF-8 / ASCII ordinal order**.
   - Sum `size_bytes` across the layer's tensors.
   - Compute per-layer `sha256` using the canonical formula in Section 3.
4. Validate the generated JSON against [manifest.schema.json](../../shared/schemas/manifest.schema.json).
5. Write `manifest.json` atomically (`manifest.json.tmp` → fsync → rename) and transition artifact state to `MANIFEST_GENERATED`.

---

## 3. Canonical Per-Layer SHA-256 Digest Formula

Given a layer's tensors sorted in ascending **UTF-8 / ASCII ordinal order** by `name` (standard byte-wise comparison, e.g., `strcmp` / `String.compareToOrdinal`):

```text
canonical_input = ""
for name in sort_ordinal_asc(layer.tensor_names):
    canonical_input += name + ":" + tensor_sha256_lowercase_hex[name] + "\n"

layer.sha256 = lowercase_hex(SHA256(utf8_bytes(canonical_input)))
```

**Format rules:**
- Separator is a single colon `:` (no spaces).
- Line ending is Unix LF `\n` (including after the final line).
- All hex digests are strictly lowercase (`^[0-9a-f]{64}$`).

**Worked Example (layer `0` subset):**

```text
blk.0.attn_k.weight:1111111111111111111111111111111111111111111111111111111111111111\n
blk.0.attn_norm.weight:2222222222222222222222222222222222222222222222222222222222222222\n
blk.0.attn_q.weight:3333333333333333333333333333333333333333333333333333333333333333\n
```

Hashing that exact UTF-8 byte sequence produces `layers[0].sha256`. Any mismatch between cached tensors and `layer.sha256` invalidates the layer cache and triggers re-download.

---

## 4. HTTP Range Request / `206 Partial Content` Contract

### 4.1 Endpoints

- Manifest: `GET /artifacts/{model_id}/manifest.json`
- Canonical GGUF: `GET /artifacts/{model_id}/{artifact.filename}`

### 4.2 Request Headers

```http
GET /artifacts/llama3-8b-q4/llama3-8b-q4.gguf HTTP/1.1
Host: coordinator.internal:8080
Range: bytes=1048576-2097151
If-Range: "a3f5...64hex"
```

- `Range` uses **inclusive** zero-based byte offsets: `bytes=<absolute_offset>-<absolute_offset + size_bytes - 1>`.
- `If-Range` carries the quoted `artifact.sha256` `ETag` so stale manifests never mix bytes from two revisions.

### 4.3 Response Codes & Headers

| Status | Meaning | Required Headers / Worker Action |
|---|---|---|
| `206 Partial Content` | Range served normally | `Accept-Ranges: bytes`, `Content-Range: bytes <start>-<end>/<total>`, `Content-Length: <end - start + 1>`, `ETag: "<artifact.sha256>"`. Worker streams bytes and verifies tensor SHA-256. |
| `200 OK` | Full file returned (e.g., manifest, or `If-Range` mismatch fallback) | For manifest, validate against schema. For GGUF when requesting a range, reject if body exceeds expected range unless full download was requested. |
| `416 Range Not Satisfiable` | Offset out of bounds | `Content-Range: bytes */<total>`. Worker marks manifest stale and re-fetches `manifest.json`. |
| `412 Precondition Failed` | Artifact revision changed | Worker re-fetches `manifest.json` before retrying. |
| `404 Not Found` | Artifact missing | Transition artifact state to `FAILED`, report via `ReportArtifactAvailability`. |

### 4.4 Retrieval & Integrity Rules

- Prefer one single-range request per tensor (or coalesced contiguous ranges within a layer when gaps are `<= 64 KiB`).
- Do **not** rely on `multipart/byteranges` support; servers are only required to support single byte ranges per request.
- Retry transient `5xx` / socket errors up to `3` times with exponential backoff (`500 ms`, `1 s`, `2 s`).
- Verify **per-tensor SHA-256** and **per-layer SHA-256** before moving staged files out of temporary locations (`VERIFYING` → `CACHED`).

---

## 5. Worker Cache Directory Layout

Matching v1.2-frozen Section 7:

```text
cache/models/<model_id>/
├── manifest.json
├── global/
│   ├── token_embd.weight.bin
│   ├── output_norm.weight.bin
│   ├── output.weight.bin          # present only when tied_embeddings == false
│   └── checksums.json             # per-file size_bytes + sha256 verified against manifest.json
└── layers/
    ├── layer-000/
    │   ├── tensors.bin            # concatenated layer tensors in sorted tensor_names order
    │   └── checksums.json         # local offset, size_bytes, tensor sha256, and layer sha256
    ├── layer-001/
    │   ├── tensors.bin
    │   └── checksums.json
    └── layer-NNN/                 # 3-digit zero-padded layer index (layer-000 .. layer-999)
        ├── tensors.bin
        └── checksums.json
```

### Staging & Cache-Hit Rules

1. **Atomic Writes:** Write downloaded payloads to `<target>.tmp`, fsync, verify SHA-256, then atomically rename into final path. Never expose partial files as `CACHED`.
2. **Cache Hit Check:** Before downloading a layer, confirm `manifest.json` matches `ShardAssignment.manifest_sha256`, `layers/layer-NNN/checksums.json` records the matching `layer.sha256`, and `tensors.bin` matches expected byte size and checksum.
3. **Role-Specific Downloads:**
   - `FIRST`: `global/token_embd.weight` + layers `[start_layer..end_layer]`
   - `MIDDLE`: layers `[start_layer..end_layer]` only (no global tensors)
   - `LAST`: layers `[start_layer..end_layer]` + `global/output_norm.weight` + (`global/output.weight` if `!tied_embeddings`, else `global/token_embd.weight`)
   - `SINGLE`: all global tensors + all layers `[0..L-1]`

---

## 6. Milestone 3 Loading Strategy Decision Stub

> **Status:** `PENDING — Milestone 3 Decision Gate`  
> **Owner:** Compute Engine / Artifact Loader Lead  
> **Target Milestone:** Milestone 3 (Artifact and Session Foundation)

Before integrating `llama.cpp` / GGML in Milestone 4, Milestone 3 must select and benchmark the shard loading strategy from the worker's `cache/models/<model_id>/` directory:

| Criterion | Option A: Synthetic Local GGUF Assembly | Option B: Direct GGML Buffer Population |
|---|---|---|
| **Approach** | Generate a lightweight local `.gguf` header + metadata on disk referencing/packing only assigned global + layer tensors, then call standard `llama_model_load_from_file`. | Initialize `llama_model` / GGML backend buffers directly in memory and populate tensor payloads straight from `global/*` and `layers/layer-NNN/tensors.bin`. |
| **Extra Disk Overhead** | Duplicates shard bytes into a temporary `.gguf` (unless mmap/hardlink tricks exist). | None — reads directly from cached `tensors.bin`. |
| **Peak RAM / Startup Latency** | Higher write I/O on shard boundary changes; fast subsequent `mmap`. | Lowest startup I/O; zero file reassembly when pipeline boundaries change during ADR-010 recovery. |
| **`llama.cpp` Coupling** | Lower — uses stock loader path (still requires skipping missing layers in metadata/loader). | Higher — depends on internal GGML tensor layout & `llama_model` structs (aligns with Milestone 4 fork/patch decision). |
| **Quantization Handling** | Handled natively by `llama.cpp` loader. | Must preserve exact GGML tensor shapes, strides, and quantized block alignment. |
| **Milestone 4 Patches** | Still requires `llama_set_causal_attn(ctx, true)` and `inp_out_ids` shard-final `end_layer` patch. | Still requires `llama_set_causal_attn(ctx, true)` and `inp_out_ids` shard-final `end_layer` patch. |

**Decision Checklist (to be completed in Milestone 3):**
- [ ] Prototype Option A on a small Llama 3 test shard and measure assembly time + peak disk/RAM.
- [ ] Prototype Option B against pinned `llama.cpp` commit and verify quantized tensor buffer alignment.
- [ ] Record final selection, ADR number, and benchmark numbers here.

---

## 7. Minimal Valid `manifest.json` Example

```json
{
  "model_id": "llama3-tiny-test",
  "architecture": "llama",
  "format": "GGUF",
  "version": "1.0.0",
  "tied_embeddings": false,
  "artifact": {
    "filename": "llama3-tiny-test.gguf",
    "size_bytes": 1048576,
    "sha256": "0000000000000000000000000000000000000000000000000000000000000000",
    "gguf_version": 3,
    "alignment": 32,
    "data_section_offset": 4096
  },
  "global_tensors": {
    "token_embd.weight": {
      "name": "token_embd.weight",
      "layer": null,
      "shape": [128, 1280],
      "data_type": "F16",
      "offset": 0,
      "absolute_offset": 4096,
      "size_bytes": 327680,
      "sha256": "1111111111111111111111111111111111111111111111111111111111111111"
    },
    "output_norm.weight": {
      "name": "output_norm.weight",
      "layer": null,
      "shape": [128],
      "data_type": "F32",
      "offset": 327680,
      "absolute_offset": 331776,
      "size_bytes": 512,
      "sha256": "2222222222222222222222222222222222222222222222222222222222222222"
    },
    "output.weight": {
      "name": "output.weight",
      "layer": null,
      "shape": [128, 1280],
      "data_type": "F16",
      "offset": 328192,
      "absolute_offset": 332288,
      "size_bytes": 327680,
      "sha256": "3333333333333333333333333333333333333333333333333333333333333333"
    }
  },
  "tensors": [
    {
      "name": "blk.0.attn_q.weight",
      "layer": 0,
      "shape": [128, 128],
      "data_type": "F16",
      "offset": 655872,
      "absolute_offset": 659968,
      "size_bytes": 32768,
      "sha256": "4444444444444444444444444444444444444444444444444444444444444444"
    }
  ],
  "layers": [
    {
      "layer": 0,
      "tensor_names": ["blk.0.attn_q.weight"],
      "size_bytes": 32768,
      "sha256": "5555555555555555555555555555555555555555555555555555555555555555"
    }
  ]
}
```
