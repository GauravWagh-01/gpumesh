# Milestone 4 Design: `llama.cpp` Runtime Integration (ADR-018)

**Status:** Live M4 partial-shard runtime integrated — pinned fork patch applied; real Llama 3.2 1B `SINGLE` and 4-shard `FIRST→MIDDLE→MIDDLE→LAST` inference validated  
**Baseline:** GPUmesh Architecture Specification `v1.2-frozen`  
**Related Contracts:** [ARCHITECTURE_v1.2-frozen.md](./ARCHITECTURE_v1.2-frozen.md), [M3_LOADING_DECISION.md](./M3_LOADING_DECISION.md), [MANIFEST_SCHEMA.md](./MANIFEST_SCHEMA.md)  
**Default Build Flag:** `GPUMESH_ENABLE_LLAMA_CPP=OFF` (safe build and error-returning stub when no local `llama.cpp` clone is present)

---

## 1. Purpose

This document records the Milestone 4 design decision for executing partial Llama 3 / 3.x transformer shards (`FIRST`, `MIDDLE`, `LAST`, `SINGLE`) inside `IComputeBackend` using `llama.cpp` / GGML, specifies the exact minimal patches required for partial-layer pipeline execution, and lists the exact build and validation steps once a local `llama.cpp` clone and Llama 3.x GGUF artifact are available.

The build-independent runtime prep implemented in this repository includes:
- `compute-engine/adapters/llama-cpp/include/gpumesh/shard_loader.hpp` (`IShardLoader` / `SyntheticGgufShardLoader`)
- `compute-engine/adapters/llama-cpp/src/synthetic_gguf_loader.cpp` (streaming GGUF v3 shard assembler, ADR-023 Option A)
- `compute-engine/adapters/llama-cpp/include/gpumesh/llama_cpp_backend.hpp` (`LlamaCppBackend`)
- `compute-engine/adapters/llama-cpp/src/llama_cpp_backend.cpp` (safe disabled implementation + guarded `#ifdef GPUMESH_ENABLE_LLAMA_CPP` hooks)
- `tests/unit/test_synthetic_gguf_loader.cpp` (4-layer untied + tied shard assembly verification)

---

## 2. ADR-018 Decision: Minimal `llama.cpp` Fork vs. Custom GGML Graph Builder

GPUmesh restricts Milestone 4 real-model execution to the **standard `llama` GGUF architecture only** (ADR-017: Llama 3 / 3.x). Two runtime approaches were evaluated:

| Criterion | Option 1: Minimal `llama.cpp` Fork | Option 2: Custom GGML Graph Builder |
|---|---|---|
| **Implementation Complexity** | **Low.** Reuses upstream GGUF loader, tokenizer, KV cache, RoPE, RMSNorm, attention kernels, quantization dispatch, and sampling. Only 2 targeted graph/attention changes are needed. | **High.** Must manually reconstruct Llama 3/3.x GQA attention, RoPE scaling, SwiGLU FFN, RMSNorm, KV-cache ring/paged buffers, and backend graph scheduling directly against low-level `ggml.h`. |
| **Maintainability & Rebase Burden** | **Low.** Two small, localized hunks in a pinned `llama.cpp` commit are straightforward to inspect, test, and rebase. | **Moderate–High.** Even though `ggml` changes more slowly than `llama.cpp`, duplicating upstream model logic risks subtle numerical divergence on every new Llama 3.x variant (e.g., RoPE scaling keys). |
| **Quantization & Backend Coverage** | **Full.** Inherits CPU, CUDA, Vulkan, and Metal execution plus all GGML quant types (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `F16`, `BF16`, `F32`) out of the box. | **Partial until re-verified.** Every quantization type and backend placement path must be explicitly wired and regression-tested. |
| **Pipeline Hook Control** | **Sufficient.** Adding explicit hidden-state input/output boundaries and the two ADR-018 patches gives full control over `FIRST`, `MIDDLE`, `LAST`, and `SINGLE` execution. | **Total.** Full control over graph topology, intermediate buffers, and memory layout without touching upstream `llama.cpp`. |
| **Risk to Milestone 4 Exit Gate** | **Low.** Fast path to logit-equivalent distributed Llama 3 inference. | **High.** High likelihood of numerical or memory-layout bugs delaying multi-worker runtime validation. |

> **Decision (ADR-018):** Adopt a **minimal, pinned `llama.cpp` fork** paired with **ADR-023 Option A (`SyntheticGgufShardLoader`)** for Milestone 4. Keep all `llama.cpp`-specific code isolated inside `compute-engine/adapters/llama-cpp/` behind `IComputeBackend` and `IShardLoader` so upstream upgrades and any future direct-GGML optimization (Milestone 7) do not leak into the scheduler, worker runtime, or wire protocol.

---

## 3. Mandatory `llama.cpp` Fork Patch Specification

### 3.1 Patch 1 — Causal Attention on Intermediate Shards (`llama_set_causal_attn(ctx, true)`)

**Problem:** In upstream `llama.cpp`, causal masking behavior can be disabled or altered when a context is configured for embedding / hidden-state extraction rather than logits generation. On `FIRST` and `MIDDLE` shards, the model emits hidden states instead of logits, so failing to enforce causal attention silently corrupts self-attention across prompt tokens during prefill and causes severe numerical divergence downstream.

**Required behavior:**
- Immediately after creating the `llama_context` for any shard with `role == FIRST` or `role == MIDDLE`, explicitly call:

```cpp
llama_set_causal_attn(ctx, true);
```

- Verify causal masking across all roles:

| `StageRole` | Output Type | `llama_set_causal_attn(ctx, true)` | Global Tensors Loaded |
|---|---|---|---|
| `FIRST` | Hidden state activation `[P, H]` / `[1, H]` | **Required (explicit)** | `token_embd.weight` |
| `MIDDLE` | Hidden state activation `[P, H]` / `[1, H]` | **Required (explicit)** | *(none)* |
| `LAST` | Sampled `int32_t` token ID | Enabled (standard causal decode) | `output_norm.weight`, plus `output.weight` if `!tied_embeddings` else `token_embd.weight` |
| `SINGLE` | Sampled `int32_t` token ID | Enabled (standard causal decode) | All global tensors (`token_embd.weight`, `output_norm.weight`, and `output.weight` if `!tied_embeddings`) |

### 3.2 Patch 2 — Shard-Final `inp_out_ids` Output Selection (`il == shard_end_layer`)

**Problem:** In upstream `llama.cpp`'s Llama graph builder (`llm_build_llama`, located in `src/models/llama.cpp` or `src/llama-graph.cpp` / `src/llama.cpp` depending on the pinned commit), `inp_out_ids` row selection is gated on the final layer of a *full* model:

```cpp
// Upstream (full-model assumption):
if (il == n_layer - 1 && inp_out_ids) {
    cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
    inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
}
```

When a worker hosts only a partial shard (`[start_layer..end_layer]`):
1. If `n_layer` reflects the canonical full model layer count while the loop runs only through `shard_end_layer`, the condition `il == n_layer - 1` never fires on `FIRST` or `MIDDLE`, causing output tensor shape mismatch or missing selected rows.
2. In synthetic-shard loading where `llama.block_count` is set to the local layer count (`end_layer - start_layer + 1`), the graph builder must explicitly apply `inp_out_ids` on the **shard-final** transformer block (`il == shard_end_layer`, equivalent to local index `local_n_layer - 1`).

**Patch specification:**

```cpp
// Patched (partial-layer aware):
const int shard_end_layer = (hparams.n_layer_shard_end >= 0)
    ? hparams.n_layer_shard_end
    : (n_layer - 1);

if (il == shard_end_layer && inp_out_ids) {
    cur   = ggml_get_rows(ctx0, cur, inp_out_ids);
    inpSA = ggml_get_rows(ctx0, inpSA, inp_out_ids);
}
```

**Notes for shard boundary execution:**
- On `FIRST` and `MIDDLE` during prefill, all prompt rows `[0..P-1]` must be forwarded to the next pipeline stage, so `inp_out_ids` selects all `P` rows (`[P, hidden_dim]`).
- On `LAST` and `SINGLE` during prefill, `inp_out_ids` selects **only index `P - 1`** (see Section 4).
- On all stages during single-token decode, only the single token row is present (`[1, hidden_dim]`).
- When re-numbering `blk.<start..end>.*` into local `blk.<0..(end-start)>.*` for `llama_model_load_from_file` (or mapping tensor names in the minimal loader patch), preserve exact layer ordering so KV-cache slots align 1:1 with the shard's layers.

---

## 4. Prefill Final-Token-Only LM Head (`P - 1`)

Per `ARCHITECTURE_v1.2-frozen.md` Section 2:
- On **`LAST`** and **`SINGLE`**, prefill processes all `P` prompt tokens through transformer layers `[start_layer..end_layer]` so every layer's KV cache contains entries for positions `[0..P-1]`.
- Final RMSNorm (`output_norm.weight`), LM head projection (`output.weight` or tied `token_embd.weight`), logit extraction, and sampling run **only for the final prompt token (`P - 1`)**.
- In `llama.cpp` batch setup, this corresponds to setting `batch.logits[i] = false` for `0 <= i < P - 1` and `batch.logits[P - 1] = true` (paired with `inp_out_ids` on `shard_end_layer` selecting only row `P - 1`).
- This avoids computing and allocating `(P - 1) * vocab_size` unused logits on `LAST` / `SINGLE`, reducing both prefill latency and peak VRAM.

---

## 5. RoPE, `sequence_pos`, and `llama_token` Parity

1. **`sequence_pos` consistency across stages:**
   - `ExecutionRequest::sequence_pos` is the canonical `uint32_t` token offset (`n_past`) shared by every stage in a session.
   - Prefill passes contiguous positions `[sequence_pos .. sequence_pos + P - 1]`.
   - Each decode step increments `sequence_pos` by `1`.
   - All stages **must** use identical RoPE hyperparameters (`llama.rope.freq_base`, `llama.rope.dimension_count`, `llama.rope.scaling.*`, `llama.attention.head_count`, `llama.attention.head_count_kv`, `llama.embedding_length`, `llama.attention.layer_norm_rms_epsilon`).
   - *Implementation note for live M4 loading:* `SyntheticGgufShardLoader` currently writes the minimal required header metadata (`general.architecture`, `general.alignment`, `llama.block_count`, `gpumesh.stage_role`, `gpumesh.start_layer`, `gpumesh.end_layer`, `gpumesh.tied_embeddings`). Before calling `llama_model_load_from_file` on a real Llama 3.x GGUF, extend the metadata copy step to also forward the canonical `llama.*` hyperparameters verbatim from the source GGUF header (updating only `llama.block_count` and adding `gpumesh.*` keys).

2. **`int32_t` `llama_token` parity (ADR-021):**
   - Token IDs on the wire (`INT32`), in `IComputeBackend` (`ExecutionResult::sampled_token_id` and `FIRST`/`SINGLE` input payloads), and in `llama.cpp` (`llama_token`) are strictly signed 32-bit integers.
   - The `GPUMESH_ENABLE_LLAMA_CPP` adapter build must enforce:
     ```cpp
     static_assert(sizeof(llama_token) == sizeof(int32_t),
                   "GPUmesh requires 32-bit signed llama_token parity");
     ```

3. **Safe disabled behavior:**
   - When `GPUMESH_ENABLE_LLAMA_CPP` is **not** defined, every `LlamaCppBackend` method fails explicitly (`false` / `ExecutionStatus::ERROR`, error code `-1`, message pointing to this document) and never crashes or fabricates tokens.

---

## 6. Build & Validation Steps (Once `llama.cpp` + Model Are Available)

**Pinned upstream commit:** `892a853fd86852ea26e14c68d1202954b8b4b12d` (`892a853`, 2026-12-22, “CUDA: allow non contiguous src0 in IM2COL (#35469)”) in `third_party/llama.cpp` (not tracked by git; see `.gitignore`).

1. **Clone and pin `llama.cpp`:**
   ```bash
   git clone --depth 1 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
   git -C third_party/llama.cpp checkout 892a853fd86852ea26e14c68d1202954b8b4b12d
   ```
2. **Apply the Milestone 4 fork patch** (tracked at `third_party/patches/llama.cpp/0001-gpumesh-m4-partial-shard.patch`):
   ```bash
   git -C third_party/llama.cpp apply "$(pwd)/third_party/patches/llama.cpp/0001-gpumesh-m4-partial-shard.patch"
   ```
   The patch implements:
   - Patch 1 — intermediate (`FIRST`/`MIDDLE`) shards force causal attention (`hparams.shard_intermediate` from `gpumesh.stage_role`), plus the adapter's explicit `llama_set_causal_attn(ctx, true)` on every stage.
   - Patch 2 — shard-final `inp_out_ids` selection through `hparams.n_layer_shard_end` (from `gpumesh.shard_end_layer`).
   - Partial-shard tensors: `token_embd.weight`, `output_norm.weight` and `output.weight` are optional; `FIRST`/`MIDDLE` shards skip the final norm and LM head and emit raw hidden states; `MIDDLE`/`LAST` shards accept raw hidden-state rows through the batch embedding input.
   - Custom `gpumesh.*` metadata keys are readable from the model loader.
3. **Build `llama.cpp` (CPU baseline first, then GPU backend):**
   ```bash
   cmake -S third_party/llama.cpp -B third_party/llama.cpp/build \
     -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release \
     -DBUILD_SHARED_LIBS=OFF -DGGML_CCACHE=OFF \
     -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
     -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_APP=OFF \
     -DGGML_NATIVE=ON
   cmake --build third_party/llama.cpp/build --config Release -j 8
   ```
   On Windows, the `MinGW Makefiles` generator needs `mingw32-make` (MSYS2 UCRT64) and `g++` on `PATH`.
4. **Build GPUmesh with `GPUMESH_ENABLE_LLAMA_CPP=ON`:**
   ```bash
   cmake -S compute-engine -B compute-engine/build \
     -DGPUMESH_ENABLE_LLAMA_CPP=ON \
     -DGPUMESH_LLAMA_CPP_DIR="D:/GPU Project/GPUmesh/third_party/llama.cpp"
   cmake --build compute-engine/build -j
   ```
   `GPUMESH_LLAMA_CPP_BUILD_DIR` defaults to `${GPUMESH_LLAMA_CPP_DIR}/build`; set it if `llama.cpp` was built into a different directory.
5. **Run unit tests (works with zero external model):**
   - `gpumesh_test_synthetic_gguf_loader` verifies GGUF v3 header validity, 32-byte alignment, exact tensor membership for `FIRST`/`MIDDLE`/`LAST`/`SINGLE` (untied and tied), metadata keys, local tensor renumbering (`blk.<global>` → `blk.<local>`), and byte-for-byte SHA-256 payload parity.
   - `gpumesh_test_llama_cpp_live` (built only with `GPUMESH_ENABLE_LLAMA_CPP=ON`; skips when the model file is absent) runs greedy `SINGLE` generation on the real Llama 3.2 1B model (checking `STOP_MAX_TOKENS` and `evict_session`) and checks that the 4-shard `FIRST 0..3 → MIDDLE 4..7 → MIDDLE 8..11 → LAST 12..15` pipeline picks the same tokens as `SINGLE`.
6. **Run real-model parity validation (requires Llama 3.x GGUF):**
   - Compare single-node reference `llama.cpp` logits vs. GPUmesh `SINGLE` mode (tolerance check).
   - Compare `SINGLE` logits vs. multi-stage `FIRST -> MIDDLE -> LAST` pipeline across:
     - Prefill with `P > 1` (confirming only position `P - 1` executes the LM head on `LAST`).
     - Multi-step decode (`sequence_pos` advancing cleanly with local KV caches).
     - Both untied (`output.weight` present) and tied (`tied_embeddings = true`) models if available.
     - Synchronous `STOP_EOS`, `STOP_MAX_TOKENS`, and `evict_session()` KV cleanup.
     - ADR-010 recovery with shifted `[start_layer..end_layer]` boundaries reusing cached `layers/layer-NNN/` blobs.
