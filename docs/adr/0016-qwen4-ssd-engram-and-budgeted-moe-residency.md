# ADR-0016: Qwen4-MoE SSD Engram, Budgeted MoE Residency, and Paged QSA State

- **Status:** Accepted
- **Date:** 2026-12-06

## Context

`unsloth/Qwen4-35B-A3B-MLX-4bit` (`Qwen4MoeForConditionalGeneration`) stores
31.67 GiB (34.01 GB) of text tensors across seven safetensors shards plus a
0.89 GB `model-vision.safetensors` shard:

- 10.73 GiB for the 16 n-gram Per-Layer Embedding (PLE / Engram) tables at
  layer 1 (`model.layers.1.ple.ple_embedding.ngram_embedding.0..15`), of which
  each token reads only 16 rows (1,152 bytes);
- 0.50 GiB for `model.embed_tokens` (one row = 2,176 bytes per token);
- 18.13 GiB for 40 layers of 256-expert `switch_mlp` weights (4-bit gate/up,
  5-bit down), of which each token activates 8 experts (580 MiB total);
- 2.31 GiB for always-active dense weights (`linear_attn`, `lm_head`,
  `hyper_connection`, `self_attn`, `shared_expert`, routers, and PLE
  projections).

On a 24 GiB Apple M4 Pro, Metal's `max_recommended_working_set_size` is
17.76 GiB. Even with 100% of the 10.73 GiB Engram offloaded to SSD, the
remaining 20.94 GiB of weights exceed the working set by 3.18 GiB and leave no
headroom for macOS, activations, DeltaNet recurrent state, or the QSA KV pool.

Furthermore, Qwen4 adds per-request state beyond Gated DeltaNet: PLE dilated
convolution history, n-gram token history, and QSA compressed block keys.

## Decision

1. **Isolated execution bundle (`cache_family = "qwen4"`):**
   `qwen4_cache.py` (`Qwen4PagedKVCacheBackend`, `Qwen4BatchReservation`,
   `Qwen4RequestCache`) and `qwen4_attention.py`
   (`Qwen4PagedMetalAttentionBackend`, `Qwen4LayerAttentionContext`) isolate
   PLE and QSA state from pure-KV, hybrid, and windowed models. QSA stores
   only completed compressed block keys and a `< compress_ratio` tail per
   request rather than retaining full raw indexer keys, and uses
   `paged_decode_attention` directly while context fits inside
   `indexer_budget` (2,048 tokens) before switching to paged-slot sparse
   gather.
2. **Direct safetensors SSD store (`qwen4_store.py`):**
   `load_qwen4_weight_index` ignores `vision_tower.` / `mtp.` shards so
   text-only serving does not require `model-vision.safetensors`, and
   `bootstrap._resolve_cached_text_snapshot` resolves HF cache snapshots
   downloaded without `model-vision.safetensors`. `SafetensorsTensorStore`
   reads tensor byte offsets from safetensors JSON headers only.
3. **Engram reads use `F_NOCACHE` + overlapped prefetch:**
   `Qwen4NGramEmbedding.start_prefetch` launches parallel `os.pread` reads over
   `F_NOCACHE` file descriptors before Layer 0 runs on Metal so the 10.73 GiB
   Engram never pollutes macOS's clean file page cache and overlaps I/O with
   Layer 0 compute.
4. **Budget-aware MoE residency with Metal wiring and GIL-releasing `os.pread`:**
   `plan_qwen4_residency` keeps all 40 MoE layers GPU-resident when they fit
   inside `0.82 * max_recommended_working_set_size` (e.g., ≥32 GiB Macs). When
   they exceed the budget, it offloads `embed_tokens` and tail MoE layers to
   `OffloadedSwitchGLU` with a 64-expert per-layer GPU LRU cache (23 resident
   + 17 offloaded layers ≈ 14.32 GiB weights on a 24 GiB M4 Pro), wires the
   resident allocations with `mx.set_wired_limit`, keeps OS page caching on
   MoE file descriptors, reads misses via GIL-releasing parallel `os.pread`
   overlapped with `mx.async_eval` GPU execution of cached hit experts, and
   uses direct single-token `mx.quantized_matmul` instead of `mx.stack` +
   `mx.gather_qmm`.
5. **Rejected alternatives recorded here:**
   - `mmap.mmap` for MoE shards regressed decode 4×–6× because Python
     page-fault loops hold the GIL and kernel read-ahead balloons process RSS
     and VM swap-ins.
   - `F_NOCACHE` on MoE shards regressed decode 1.7× by bypassing macOS's
     clean file page cache for repeated cold experts.
   - Unwired Metal buffers caused macOS VM to compress/decompress ~14.4 GiB of
     weights on every decode step (672–2,900 ms/tok).
   - Lazy `mx.contiguous(batched[pos])` cache seeding during prefill retained
     full prefill batch tensors in the MLX graph (+1.0 GiB leak), pushing
     active memory past the 24 GiB compressor cliff.

## Consequences

- `unsloth/Qwen4-35B-A3B-MLX-4bit` serves reliably on 24 GiB Apple Silicon
  Macs inside the 17.76 GiB Metal working set (`14.32 GiB` weights, `0.25 GiB`
  KV pool holding 13,107 tokens) at ~14.4 tok/s over HTTP/SSE and ~17–19 tok/s
  direct decode, while ≥32 GiB Macs run 100% GPU-resident MoE automatically.
- Existing architectures (`Qwen2`, `Qwen3`, `Gemma3`, `LFM2`, `Qwen3.5`,
  `Inkling-2`) incur zero hot-path changes; `registry.py` resolves `qwen4`
  lazily and `bootstrap.py` calls `plan.load_weights` which defaults to
  `load_mapped_weights`.
- Tuning knobs (`MLX_RUNTIME_QWEN4_GPU_WEIGHT_FRACTION`,
  `MLX_RUNTIME_QWEN4_RESIDENT_MOE_LAYERS`,
  `MLX_RUNTIME_QWEN4_MOE_CACHE_EXPERTS`, `MLX_RUNTIME_QWEN4_OFFLOAD_EMBED`,
  `MLX_RUNTIME_QWEN4_OFFLOAD_ENGRAM`) allow controlled A/B benchmarking without
  code edits.
