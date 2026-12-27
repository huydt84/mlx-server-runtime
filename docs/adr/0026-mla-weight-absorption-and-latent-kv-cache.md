# 0026. MLA Weight Absorption, Latent KV Pool, and Shared-Latent Decode Kernel

- Status: Accepted
- Date: 2026-12-27

## Context

DeepSeek-V2 and DeepSeek-V3 use Multi-Head Latent Attention (MLA): each token
is compressed to a 512-wide latent `c_KV` plus a 64-wide rotary key `k_R`, and
`kv_b_proj` expands `c_KV` into per-head keys and values. Serving
`DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx` with those expanded keys and values
in the ordinary paged pool cost 331,776 bytes per token. On a 24 GB M4 Pro the
pool for 16K tokens left 19% to 20% of system memory free, and decode took
30.1 ms per token.

Three facts shaped the design:

1. `kv_b_proj` is linear, so its key half can move into the query
   (`q @ W_UK`) and its value half after attention (`@ W_UV`). All 16 heads then
   attend to the same 576-wide vector.
2. Absorption makes each score 576 wide instead of 192. That is cheaper for a
   few query tokens over a long cache and dearer for a long prefill chunk. With
   4,096 cached tokens on one layer, absorbed attention took 0.317 ms against
   4.179 ms for one token, and 37.495 ms against 16.638 ms for 1,024 tokens.
3. The strided-key layout of `paged_decode.metal` keeps a full output per head
   in every simdgroup. For 16 heads of width 512 and 8 simdgroups that is
   256 KiB, and Apple GPUs offer 32 KiB of threadgroup memory.

## Decision

- The `mla` cache family stores one buffer per layer of `[c_KV || k_R]`
  vectors, 31,104 bytes per token over 27 layers. Values are the first 512
  columns of the keys, so nothing is stored twice. Pages keep the same
  reservation, copy-on-write, and radix-reuse contract as the other pools.
- `W_UK` and `W_UV` are dequantized once at load, 108 MiB in total.
- A step uses the absorbed form when it has fewer than 128 tokens per row and
  is either a decode token or has cached tokens. Longer steps expand the
  latents. `MLX_RUNTIME_MLA_ABSORB_CROSSOVER` moves the limit; `0` disables
  absorption.
- One-token steps run `paged_mla_decode.metal`, which reads the pool through
  the block tables. A threadgroup serves up to 16 heads. Its 8 simdgroups score
  64 keys as 8×8 matrix products, compute the online softmax, and then each owns
  64 value columns of the output instead of a full copy. Key ranges are split
  over threadgroups and merged by the kernel `paged_decode` uses.
- MLA models prefill one prompt per step, 1,024 tokens while nothing decodes
  and 512 otherwise. Every prefill step expands all cached latents of its rows
  again, so four 256-token rows pay for that four times over.
- A reservation drops its references to the pool when it commits. MLX updates
  the pool in place only while nothing else refers to it, and the next
  overlapped step is built before the committed one has finished.
- Geometries the kernel does not support (heads not a multiple of 8, a value
  width not a multiple of 64, a 32-bit pool) gather the latents and use MLX's
  attention.

## Consequences

- KV memory per token is 10.67 times smaller, and decode cost grows slowly with
  context because the kernel copies nothing.
- The latents are read twice per step, once for scores and once for values.
  This costs bandwidth but keeps the scratch at 22.2 KiB.
- Absorbed and expanded attention round differently. Greedy output matches
  `mlx-lm` until the two best logits are within one float16 step; host
  validation accepts a divergence only there.
- Prefill still expands every cached latent for every chunk, so its cost grows
  with the square of the prompt. A 31,055-token prompt took 86 seconds.
  Prefill is what to revisit next.
- Checkpoints with 128 heads need eight threadgroups per row and split, so they
  use fewer key splits. This has only been checked on synthetic tensors.

## Code

- `python/mlx_worker/native_mlx/models/deepseek_v2_mla.py` — `DeepseekV2Attention.prepare_absorbed_weights`, `load_deepseek_v2_config`: absorbed weights, and the pool dtype taken from the checkpoint tensors.
- `python/mlx_worker/native_mlx/mla_cache.py` — `MlaPagedKVCacheBackend`, `MlaBatchReservation`, `MlaBatchReservation.release_staged`: latent pool, page accounting, block tables, and dropping pool references at commit.
- `python/mlx_worker/native_mlx/worker.py` — `_prefill_schedule`, with `ArchitectureSpec.rereads_prompt_when_prefilling`: one long chunk per prefill step.
- `python/mlx_worker/native_mlx/mla_attention.py` — `MlaPagedLayerAttentionContext`, `_should_use_absorbed`: choice between the kernel, absorbed attention, and expanded attention.
- `python/mlx_worker/native_mlx/paged_mla_decode.py` — `paged_mla_decode_attention`, `heads_per_group`: launch geometry and support test.
- `python/mlx_worker/native_mlx/kernels/paged_mla_decode.metal` — `paged_mla_decode_attention`: the shared-latent kernel.
- `python/mlx_worker/native_mlx/paged_decode.py` — `merge_split_partials`: split merge shared by both decode kernels.
- `mlx-host-validation/scripts/native_mla.sh` — parity, reuse, cancellation, and recall checks.
