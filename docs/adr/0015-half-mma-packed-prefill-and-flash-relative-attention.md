# 0015. Half-precision MMA tiles, 13-bit trellis pair LUTs, MMA rotations, and tiled FlashAttention for Inkling-2

- Status: Accepted
- Date: 2026-11-30

## Context

[ADR-0014](0014-blocked-packed-products.md) replaced per-lane long-step packed
products with 16-row by 32-column `simdgroup_matrix` tiles. On an M4 Pro 16-core
GPU (251.5 GB/s sustained DRAM read bandwidth, 3.11 TMAC/s half-to-float MMA
ceiling), profiling a 256-token prefill step and 1-token decode step of the
5.4 GB Inkling-2-Mini pack exposed four remaining bottlenecks:

1. **Packed tile shape and register pressure**: The 16-accumulator register cliff
   measured in ADR-0014 occurs with `float8x8` matrix inputs, not with `half8x8`
   inputs. Microbenchmarks on M4 Pro measured 3.11 TMAC/s for 4x4
   `simdgroup_matrix<half, 8, 8>` inputs accumulated into sixteen
   `simdgroup_matrix<float, 8, 8>` tiles, versus 2.89 TMAC/s for 2x4 `float8x8`.
   Using 32-row by 16-column tiles for half-precision banks cuts threadgroup
   tile storage in half (12 KB instead of 24 KB for four SIMD groups) and
   doubles weight rows per decoded K-slice.
2. **Threadgroup gather bound on 1-bit trellis (`rtr1`)**: At 1-token decode,
   4.81 billion weights per token make packed matmuls threadgroup-memory
   gather-bound rather than DRAM-bound. Expanded LUTs in device memory thrash
   Apple M4's ~16 KB per-core L1 cache and run 2x–5x slower. For `rtr1`
   (`bits = 1`), two consecutive 12-bit trellis states share 11 overlap bits, so
   a 13-bit pair LUT (`8,192` `half2` entries = 32 KB) fits in threadgroup SRAM
   and halves random gathers per 16-weight chunk from 16 to 8. Higher-bit
   trellis formats (`rtr2`–`rtr4`) require 64–256 KB for pair LUTs and do not
   fit in threadgroup SRAM.
3. **Long-step Hadamard rotations and shader recompiles**: Factorized 72x72
   Paley rotations accounted for ~1.0 s of a 3,725-token prefill, and baking
   `TOKENS` into Metal kernel template parameters forced ~160–250 ms Metal
   shader recompilations on each unseen prompt tail length.
4. **Long-step relative paged attention**: Per-query decode attention took
   ~1.8 s across a 3,725-token prefill because each query head reread K/V pages
   and relative position projections independently without GQA sharing or
   `simdgroup_matrix` tiling.

## Decision

- **Half-precision MMA tiles for packed long steps (`T > 8`)**:
  `packed_rows_blocked` switches on `HALF_MMA = (sizeof(W) == 2 && sizeof(X) == 2)`.
  Half-precision formats decode 32-row by 16-column tiles (four 8x8 row blocks
  by up to four 8x8 token blocks, accumulated in float) across four SIMD groups
  per threadgroup. Banks that include float-valued Lloyd-Max formats (`lm6`,
  `lm8`) or receive `float32` inputs keep 16-row by 32-column tiles (at most
  eight accumulators) so mixed banks avoid the `float8x8` register cliff.
- **13-bit pair LUT for `rtr1` at 16 SIMD groups and small-bank dense row splitting**:
  `build_trellis_luts` appends a 16,384-half (32 KB) `rtr1` pair LUT after the
  seven standard tables. Short-step kernels (`T <= 8`) enable `USE_PAIR` on
  banks whose `format_mask` contains `PACKED_RTR1`, reading `half2` pairs in
  eight gathers per 16-weight chunk. Because 32 KB threadgroup storage limits
  Apple M4 cores to one resident threadgroup per core, `USE_PAIR` launches use
  `_PAIR_SIMDGROUPS = 16` (512 threads/TG instead of 256) to double per-core
  occupancy while halving LUT load iterations; non-`USE_PAIR` banks keep
  8 SIMD groups (four resident TGs/core). Small non-`rtr1` dense banks
  (`groups <= 32`, `groups % 16 != 0`, such as `output`) split each 128-row
  group across two threadgroups (`ROW_SPLITS = 2`, four SIMD groups each) to
  balance GPU wave tails.
- **DSpark drafter MMA8 kernel, `float16` path, async prefetch, and controller calibration**:
  `dspark_qmm8_4bit_g64` multiplies the fixed 8-token DSpark draft block with
  4-bit `group_size=64` weights using `simdgroup_matrix<half, 8, 8> → float8x8`
  (32 output rows per SIMD group, 4 SIMD groups/TG) without the 32-row padding
  overhead of general quantized matmul, and drafter weights/activations run in
  `float16`. In overlap mode (`MlxOverlapGenerationExecutor`), `resolve_batch`
  asynchronously launches `Speculator.read` + `Speculator.prefetch` via
  `mx.async_eval` before returning to the scheduler so drafting overlaps with
  host IPC streaming. `DraftLengthController` caps initial measurements of
  unseen draft lengths at `1.5x` prior cost to prevent compile/preemption
  outliers from permanently poisoning long verification lengths, and uses
  non-uniform confidence bins (`_BIN_EDGES`) with finer resolution above `0.90`
  to separate `>= 0.985` proposals (~97% acceptance) from `0.90–0.985` (~78%).
- **Dynamic-token rotations with MMA Paley-72 and register-fused A=256/B=12**:
  All rotation kernels read the token count from `x_shape[1]` rather than a
  compile-time `TOKENS` template parameter. For `float16` inputs with
  `b_size == 72` and `a_size in (16, 32)`, long steps dispatch
  `rotate_input_b72_mma` (Walsh-Hadamard transform via `simd_shuffle_xor` into
  a `half` threadgroup tile, then `half8x8 -> float8x8` multiply by the
  transposed `±1.0h` 72x72 Paley matrix). Soft-gated expert-down inputs pass
  `step_tokens * 8` slots, so `_SOFT` uses a `>= 65` slot threshold while other
  modes use `>= 9` tokens, keeping steps of at most 8 tokens bit-identical to
  1-token steps. `a_size == 256, b_size == 12` (`output` projection) uses
  `rotate_input_a256_b12` in pure `float32` across all step lengths.
- **GQA-shared tiled FlashAttention for long-step relative attention (`T > 8`)**:
  `flash_relative_paged_attention` tiles 16 queries across all GQA query heads
  sharing one KV head (`BQ = 16`, `BK = 16`), cooperatively loading transposed
  K/V tiles and active relative projections into threadgroup memory, skipping
  relative bias reads whenever tile distances exceed `EXTENT`, and maintaining
  register-only online softmax with the sink logit. Steps of at most 8 tokens
  remain on the exact decode kernel.
- **Launch fusion for short steps and causal convolutions**:
  `causal_keys_values` fuses history updates into the KV convolution kernel,
  and `inkling2_route_tokens` fuses router dot products with top-k routing for
  `tokens <= 16`.

## Consequences

- Steps of at most 8 tokens remain bit-identical to 1-token steps (verified by
  `short_steps_ok=1` and `speculation_ok=1` in
  `mlx-host-validation/scripts/native_packed_checkpoints.sh`), preserving
  speculative verification invariants.
- Prompt tail lengths no longer trigger Metal rotation shader recompiles,
  removing first-request TTFT variance on short and interactive prompts.
- Pure 1-token decode of `rtr2`–`rtr4` weights remains bounded by Apple M4
  threadgroup SRAM gather throughput because 2-weight pair LUTs for `bits >= 2`
  exceed 32 KB threadgroup memory.
- At `prefill_step_size = 256`, small expert units still incur ~18.7% padding
  overhead; larger chunk sizes reduce padding at the cost of concurrent decode
  inter-token latency.

## Code

- `python/mlx_worker/native_mlx/kernels/packed_formats.metal` —
  `PACKED_RTR1_PAIR_HALVES`, `PACKED_RTR1_PAIR_OFFSET`, `packed_decode_rtr1_pair`,
  `packed_decode_chunk`: 13-bit `rtr1` pair decoder and direct word-aligned
  bit-shift decoders.
- `python/mlx_worker/native_mlx/kernels/packed_matmul.metal` —
  `packed_rows_blocked`, `packed_dense_matmul`, `packed_load_table`:
  `HALF_MMA` 32x16 tiles, `USE_RTR1_PAIR` short-step path, `ROW_SPLITS`, and
  vectorized `uint4` LUT loads.
- `python/mlx_worker/native_mlx/packed_matmul.py` — `build_trellis_luts`,
  `PackedBank.dense`, `PackedBank.expert`: pair LUT table construction and
  kernel specialization flags.
- `python/mlx_worker/native_mlx/kernels/rotation.metal`,
  `python/mlx_worker/native_mlx/rotation.py` — `rotate_input_b72_mma`,
  `rotate_input_a256_b12`, `_MMA_MIN_TOKENS`, `_MMA_SOFT_MIN_TOKENS`:
  dynamic-token MMA and fused rotation dispatch.
- `python/mlx_worker/native_mlx/kernels/relative_attention.metal`,
  `python/mlx_worker/native_mlx/relative_attention.py`,
  `python/mlx_worker/native_mlx/windowed_attention.py` —
  `flash_relative_paged_attention`, `relative_paged_attention`: GQA-shared
  tiled prefill attention.
- `python/mlx_worker/native_mlx/causal_conv.py`,
  `python/mlx_worker/native_mlx/kernels/inkling2.metal`,
  `python/mlx_worker/native_mlx/inkling2_kernels.py`,
  `python/mlx_worker/native_mlx/models/inkling2.py` —
  `TokenLayout.query_blocks`, `causal_keys_values`, `inkling2_route_tokens`,
  `inkling2_clip_head`: block descriptors, fused history/routing, and vectorized
  head clipping.
- `python/mlx_worker/native_mlx/kernels/dspark.metal`,
  `python/mlx_worker/native_mlx/models/inkling2_drafter.py`,
  `python/mlx_worker/native_mlx/speculative.py`,
  `python/mlx_worker/native_mlx/executor.py` — `dspark_qmm8_4bit_g64`,
  `Speculator.prefetch`, `DraftLengthController._BIN_EDGES`,
  `DraftLengthController._INITIAL_OUTLIER_CAP`: M=8 MMA drafter matmul, async
  drafter prefetch, outlier-capped cost tracking, and high-confidence bins.
