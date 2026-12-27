# 0027. Block-Diffusion Scheduler, In-Place Block KV Pages, and Grouped Experts

- Status: Accepted
- Date: 2026-12-27

## Context

`LLaDA2.1-mini` does not generate one token at a time. It fills a block of 32
masked tokens and rewrites the block until a pass changes nothing. Every token
sees its whole block and all earlier blocks. The published loop runs the whole
sequence through the model on every pass, so its cost grows with the prompt and
with every finished block.

Four facts shaped the design:

1. Only the active block changes between passes. Earlier blocks are final, so
   their keys and values can be cached. The pass that ends a block changes no
   token, which means it has already computed the keys and values of the final
   tokens.
2. A token sees later tokens of its own block. A cached page is therefore valid
   for another request only when that request has the same whole block.
3. `LLaDA2.1-mini` has 256 experts and routes each token to 8. A block makes 256
   token-expert pairs, one per expert on average, and MLX groups equal experts
   only from four pairs per expert. Below that it read a 1.5 MB expert for every
   pair, which took 26 ms of a 41 ms pass.
4. Four-bit experts make the logits depend on tensor shapes. In `mlx-vlm`'s own
   graph, one extra invisible block moved logits by up to 5.1 and changed 54 of
   1,820 best tokens.

## Decision

- The `block_diffusion` cache family reuses the paged pool with a page size
  equal to the block size. A request owns pages for its finalized tokens and for
  its active block. Passes overwrite the active block's pages, and a block that
  ends without a change is published to the prefix cache without a copy.
- A block that reaches the refinement limit while still changing goes through
  prefill once, so that the cache matches the emitted tokens.
- The scheduler runs one pass per tick. It denoises the active blocks of all
  running requests together and alternates that with prefill chunks of one
  prompt: 256 tokens while other blocks wait, more when nothing else runs.
- Tokens are emitted only when their block is final, because any pass may
  rewrite them. Streaming therefore sends up to 32 tokens at once.
- A pass over a block that still has masks always decides a token, so another
  pass must follow. The executor queues it before reading the current tokens.
- `grouped_experts.metal` serves expert layers with fewer than eight pairs per
  expert. It reads each distinct expert once, and uses vector arithmetic for one
  or two rows and 8×8 matrix tiles for more. Longer prefill chunks keep MLX's
  path.
- `block_diffusion_attention.metal` attends a block through the page table. It
  needs a half-precision pool and a single block per row. Prefill chunks and
  other geometries gather the pages and use MLX's attention.
- `MLX_RUNTIME_DIFFUSION_MODE` selects the published thresholds: `speed` accepts
  masked tokens at 0.5 and edits at any confidence, `quality` uses 0.7 and 0.5.

## Consequences

- The cost of a pass no longer depends on the output length and barely depends
  on the prompt length.
- Output matches the published loop token for token in 32-bit synthetic models,
  but not on the four-bit checkpoint, where shapes alone change close decisions.
  Host validation instead checks that a reference pass over each finished block
  would keep every token except those whose lead is below 1.0.
- `MLX_RUNTIME_DIFFUSION_BLOCK_SIZE` accepts 8, 16, or 32. LLaDA2.1 was trained
  with 32, and only that size was checked on the real model. 64 is rejected.
- Sampling uses the pass number, so a sampled answer depends on how many passes
  a block takes.
- Four requests share a pass, but each distinct expert still costs a read. The
  gain from batching is smaller than for a dense model.

## Code

- `python/mlx_worker/native_mlx/diffusion.py` — `DiffusionSettings`, `denoise_block`: thresholds and the token update.
- `python/mlx_worker/native_mlx/diffusion_cache.py` — `BlockDiffusionCacheBackend`, `BlockSpan`, `BlockAttentionContext`: in-place pages and the choice of attention path.
- `python/mlx_worker/native_mlx/diffusion_scheduler.py` — `BlockDiffusionScheduler`: alternation, admission by pages, and block emission.
- `python/mlx_worker/native_mlx/diffusion_executor.py` — `DiffusionExecutor.denoise`, `_QueuedPass`: passes and the queued next pass.
- `python/mlx_worker/native_mlx/grouped_experts.py`, `kernels/grouped_experts.metal` — expert layers grouped by expert.
- `python/mlx_worker/native_mlx/block_attention.py`, `kernels/block_diffusion_attention.metal` — paged block attention.
- `mlx-host-validation/scripts/native_block_diffusion.sh` — reference, streaming, reuse, and cancellation checks.
