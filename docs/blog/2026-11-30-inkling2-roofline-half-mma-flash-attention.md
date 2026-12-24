---
layout: post
title: "Pushing Inkling-2-Mini Toward the M4 Pro Roofline: Half-MMA Tiles, Trellis Pair LUTs, Flash Attention, and DSpark Speculation"
author: "MLX Air Team"
date: 2026-11-30
tags: [performance, prefill, decode, metal, quantization, attention, speculation, kernels, roofline]
excerpt: "After blocked packed matmuls cut 3,725-token prefill to 9.7 s, Inkling-2-Mini still sat 40% below the M4 Pro dense matrix ceiling, interactive prompts swung by 11.6%–14.9% CV from dynamic shader recompiles, and 1-token decode ran 5x slower than its DRAM floor. Profiling exposed the threadgroup-SRAM gather wall on trellis decode, pushed prefill to 8.10 s (460 tok/s) and plain decode to 29.65 ms/tok (33.7 tok/s), and tuned DSpark speculative decoding to 18.79 ms/tok (53.2 tok/s) on decode_128_c1 and 16.03 ms/tok (62.4 tok/s) on interactive_stream_c1 with 100% SHA-256 output parity."
---

**Table of contents**

- [Introduction](#introduction)
- [Benchmark and Profiling Setup](#benchmark-and-profiling-setup)
- [The M4 Pro Roofline for Inkling-2-Mini (5.4 GB)](#the-m4-pro-roofline-for-inkling-2-mini-54-gb)
- [Runtime Improvements](#runtime-improvements)
- [Cache and Kernel Improvements](#cache-and-kernel-improvements)
- [Breaking Past the Decode Gather Wall with DSpark Speculation](#breaking-past-the-decode-gather-wall-with-dspark-speculation)
- [What We Tried and Rejected](#what-we-tried-and-rejected)
- [Results](#results)
- [Next Steps](#next-steps)

## Introduction

After [ADR-0014](../adr/0014-blocked-packed-products.md) introduced blocked
`simdgroup_matrix` prefill, three bad observations remained on the 5.4 GB
Inkling-2-Mini pack running on an Apple M4 Pro:

1. **Long-prompt prefill still stalled at 9,718 ms.** A 3,725-token prompt
   prefilled at 383 tokens/s—roughly 60% of the M4 Pro's dense matrix ceiling
   for the model's 4.35 GMAC/token workload.
2. **Short interactive prompts had unacceptable TTFT jitter.** Both
   `interactive_stream_c1` (CV 11.56%, min–max 282.0–374.5 ms) and
   `decode_128_c1` TTFT (CV 14.93%, min–max 303.0–418.6 ms) failed the 5%
   stability bar because unseen prompt tail lengths triggered Metal shader
   recompilations mid-run.
3. **Single-stream decode sat at 31.63 ms/token despite a 6.24 ms DRAM floor.**
   Each decode token reads only 1,568 MB of packed weights across 48 layer
   visits and the LM head. At the M4 Pro's 251.5 GB/s sustained DRAM read rate,
   reading those bytes takes 6.24 ms—five times faster than observed decode.

Before rewriting kernels, we set out to answer three concrete questions:

1. Why is 1-token decode 5x slower than DRAM bandwidth—is it dispatch overhead,
   cache misses, or an instruction/SRAM bottleneck inside the packed decoders?
2. Is the 16-accumulator `simdgroup_matrix` register cliff from ADR-0014 a hard
   hardware limit, or specific to `float8x8` inputs?
3. How much of the remaining ~4 s gap above the silicon prefill floor lives in
   packed matmuls versus rotations, relative paged attention, and MoE padding?

## Benchmark and Profiling Setup

All official before/after latency and throughput numbers come from the
`packed_prefill` suite in `benchmarks/config/default.toml`, executed through
`mlx-air bench run` against the public OpenAI-compatible HTTP server
(`native-mlx` backend, `packed` runtime configuration, greedy decoding
`temperature=0.0`, `top_p=1.0`, profiling disabled):

- **Hardware:** Apple M4 Pro (12-core CPU, 16-core GPU, 24 GB unified memory).
- **Checkpoint:** `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB`
  (24 physical layers, 48 visits with layers 6–17 looped 3×, 128 experts with
  `top_k=8`, 24 query heads, 8 KV heads, `head_dim=128`, `rel_dim=16`,
  `window_size=1024` on 40/48 visits, `vocab=201024`).
- **Workloads (2 rounds × 3 trials = 6 trials each, sequential concurrency 1):**
  - `cold_prefill_2k_c1`: 4 requests/trial (24 total), prompt lengths
    3,678–3,760 tokens, 16 output tokens, streaming. Primary metric: **TTFT**.
  - `interactive_stream_c1`: 6 requests/trial (36 total), prompt lengths
    71–76 tokens, 32 output tokens, streaming. Primary metric: **TTFT**.
  - `decode_128_c1`: 4 requests/trial (24 total), prompt lengths 82–86 tokens,
    128 output tokens, streaming. Primary metric: **TPOT**.
- **Cross-run disclosure:** The baseline
  [`benchmarks/results/packed-prefill-blocked`](../../benchmarks/results/packed-prefill-blocked/)
  ran on Nov 26, 2026 and the candidate
  [`benchmarks/results/packed-prefill-roofline`](../../benchmarks/results/packed-prefill-roofline/)
  ran on Nov 30, 2026 on the same machine, checkpoint, fixtures, and suite.
  Because they are separate runs rather than an interleaved same-session A/B,
  rows with small margins should be interpreted cautiously; here the primary
  TTFT improvements exceed 16% with sub-1.4% candidate CVs.
- **Diagnostic probes:** Synthetic GPU probes, per-format kernel benchmarks,
  layer-10 op breakdowns, and chunk-size sweeps below are diagnostic
  measurements run outside the serving benchmark and excluded from the fair
  latency table.
- **Correctness gate:** End-to-end step-shape KL, bit-identical short steps
  (`<= 8` tokens vs 1-token steps), sliding-window page accounting, and
  speculative decoding with `Inkling-2-Mini-LookAtMyQuant-drafter` were
  validated with `mlx-host-validation/scripts/native_packed_checkpoints.sh`.

## The M4 Pro Roofline for Inkling-2-Mini (5.4 GB)

### Decode (`T = 1`): Threadgroup-SRAM Gather-Bound, Not DRAM-Bound

Summing the actual packed bytes touched per decode token across all 48 visits
and the LM head gives a 6.24 ms memory floor at M4 Pro's 251.5 GB/s sustained
DRAM read bandwidth:

| Component (48 visits + LM head) | Active weight bytes | DRAM floor @ 251.5 GB/s |
| --- | ---: | ---: |
| Projections (`Q/K/V/rel/gate`) | 483.45 MB | 1.92 ms |
| Expert gate-up (`8/128` experts) | 368.71 MB | 1.47 ms |
| Expert down (`8/128` experts) | 205.81 MB | 0.82 ms |
| Output projection | 167.44 MB | 0.67 ms |
| LM head | 149.25 MB | 0.59 ms |
| Message gates (passes 1–2) | 113.25 MB | 0.45 ms |
| Misc (router, sinks, conv, rel) | 80.22 MB | 0.32 ms |
| **Total** | **1,568.12 MB** | **6.24 ms** |

*Table 1: Active weight bytes per decode token on the 5.4 GB pack.*

To see why decode took 31.63 ms instead of ~8 ms, we benchmarked every packed
weight format in isolation on a single `M=8192, N=2304` (64-group) bank at
`T=1`, `T=32`, and `T=256`:

| Format | Bits | Bank size | `T=1` time (effective BW) | `T=32` (TMAC/s) | `T=256` (TMAC/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `nvfp4` | 4 | 10.62 MB | 0.044 ms (241.0 GB/s) | 0.230 ms (2.63) | 1.723 ms (2.80) |
| `ht2` | 2 | 4.73 MB | 0.040 ms (119.3 GB/s) | 0.226 ms (2.67) | 1.697 ms (2.85) |
| `ht3` | 3 | 7.09 MB | 0.068 ms (103.9 GB/s) | 0.229 ms (2.64) | 1.717 ms (2.81) |
| `lm6` | 6 | 14.17 MB | 0.070 ms (202.9 GB/s) | 0.248 ms (2.43) | 1.864 ms (2.59) |
| `rtr1` | 1 | 2.38 MB | 0.114 ms (20.8 GB/s) | 0.256 ms (2.36) | 1.832 ms (2.64) |
| `rtr2` | 2 | 4.73 MB | 0.109 ms (43.3 GB/s) | 0.232 ms (2.60) | 1.741 ms (2.77) |
| `rtr3` | 3 | 7.09 MB | 0.117 ms (60.9 GB/s) | 0.240 ms (2.51) | 1.765 ms (2.74) |
| `rtr4` | 4 | 9.45 MB | 0.111 ms (85.5 GB/s) | 0.234 ms (2.58) | 1.736 ms (2.78) |

*Table 2: Diagnostic per-format packed matmul benchmark (`M=8192, N=2304`, warmed
up). Lower ms is better; higher GB/s and TMAC/s are better.*

That table explains the entire decode gap:

- `nvfp4` has no lookup table and reaches **241.0 GB/s**—96% of DRAM peak.
- `ht2` decodes 4 weights per `half4` threadgroup lookup (4 gathers per
  16-weight chunk) and runs in **0.040 ms**.
- `rtr1`, `rtr2`, `rtr3`, and `rtr4` all take **0.109–0.117 ms** regardless of
  whether they read 2.38 MB or 9.45 MB from DRAM. Every 16-weight chunk issues
  16 random scalar `half` gathers from an 8 KB 12-bit trellis table in
  threadgroup memory. Across 4.81 billion active weights per token, `T=1`
  packed decode is **threadgroup-SRAM gather-bound** (~180B weights/s on
  `rtr1`–`rtr4`), not DRAM-bound.

### Prefill (`T = 256`): Half-Input MMA Has No 16-Accumulator Cliff

Next we re-probed raw `simdgroup_multiply_accumulate` throughput on the M4 Pro
with both `float8x8` and `half8x8` inputs:

| MMA operands → accumulator | Live accumulators | Measured throughput |
| --- | ---: | ---: |
| `float8x8 × float8x8 → float8x8` | `2 × 4 = 8` | 2.89 TMAC/s (5.77 TFLOPS) |
| `half8x8 × half8x8 → float8x8` | `2 × 2 = 4` | 3.07 TMAC/s (6.14 TFLOPS) |
| `half8x8 × half8x8 → float8x8` | `2 × 4 = 8` | 3.08 TMAC/s (6.16 TFLOPS) |
| `half8x8 × half8x8 → float8x8` | `4 × 4 = 16` | **3.11 TMAC/s (6.21 TFLOPS)** |
| `half8x8 × half8x8 → half8x8` | `2 × 4 = 8` | 3.15 TMAC/s (6.31 TFLOPS) |
| `half8x8 × half8x8 → half8x8` | `4 × 4 = 16` | 0.89 TMAC/s (1.79 TFLOPS) |

*Table 3: Diagnostic raw `simdgroup_multiply_accumulate` probe on M4 Pro. Higher
TMAC/s is better.*

The 16-accumulator register cliff documented in ADR-0014 occurs with `float8x8`
inputs or `half8x8` 4×4 accumulators, **not** with `half8x8` inputs feeding
sixteen `float8x8` accumulators. At 3.11 TMAC/s, the bare silicon matrix floor
for 3,725 prompt tokens (16.20 TMACs) is **5,210 ms** (715 tokens/s); at our
dense `packed_rows_blocked` throughput (~2.85 TMAC/s), it is **5,685 ms** (655
tokens/s). The remaining gap to 9,718 ms lived in four places: suboptimal
`float8x8` tiles, ~1.8 s of per-query relative paged attention, ~1.0 s of
scalar Paley-72 Hadamard rotations, and ~1.1 s of MoE unit padding at
`chunk=256`.

## Runtime Improvements

### 1. Eliminating Dynamic Metal Recompiles on Prompt Tail Lengths

In `python/mlx_worker/native_mlx/rotation.py`, every rotation kernel passed
`("TOKENS", tokens)` as a Metal compile-time template parameter. Whenever a
request arrived with a new prompt length (for example 71, 72, 73, 74, or 76
tokens in `interactive_stream_c1`, or 82–86 tokens in `decode_128_c1`), Metal
compiled fresh shader binaries for all four rotation variants—costing roughly
160–250 ms on the first request of each length.

We removed `TOKENS` from all rotation kernel template lists and read `x_shape[1]`
dynamically in `rotation.py`. That single runtime change collapsed TTFT CV on
`interactive_stream_c1` from **11.56% to 1.37%** and on `decode_128_c1` from
**14.93% to 1.33%**.

### 2. Launch Fusion for Short Steps and Causal Convolutions

Each decode step executes 48 layer visits, so even tiny per-visit launches
multiply by 48× or 96×:

- **Fused causal KV history update** (`causal_keys_values` in
  `python/mlx_worker/native_mlx/causal_conv.py`): merged `_history_kernel` into
  `_kv_kernel`, removing 48 kernel launches per step.
- **Fused router projection + top-k routing** (`inkling2_route_tokens` in
  `python/mlx_worker/native_mlx/kernels/inkling2.metal`,
  `python/mlx_worker/native_mlx/inkling2_kernels.py`,
  `python/mlx_worker/native_mlx/models/inkling2.py`): for `tokens <= 16`, one
  launch computes the 128-expert router dot products and selects the top-8
  experts with bit-exact parity against `row_products` + `route_experts`,
  removing another 48 launches per decode step.
- **Zero-sync query block descriptors** (`TokenLayout.query_blocks` in
  `causal_conv.py`): builds `(blocks, 4)` int32 `(tok_start, q_count, row, pos0)`
  descriptors once per layout for tiled prefill attention with no GPU-to-CPU
  synchronization.
- **Head clipping & message blending**: vectorized `inkling2_clip_head` with
  `float4` across 4 simdgroups (`_CLIP_SIMDGROUPS = 4`) and raised
  `blend_messages` shares to 16 when `gates == 1`.

### 3. Preserving Bit-Exact Short Steps (`T <= 8`) for Speculative Decoding

Speculative verification requires steps of 1–8 tokens to compute bit-identically
to 1-token steps (`short_steps_ok=1`). Our first integration broke
`short_steps_ok=1` on a subtle shape mismatch: the soft-gated expert-down
rotation receives `step_tokens * 8` slots, so a 5-token verification step passed
40 rows and entered the new `half`-staged MMA rotation while a 1-token step
(8 rows) stayed on the `float32` kernel. Setting `_MMA_SOFT_MIN_TOKENS = 65`
for `_SOFT` mode (while other rotation modes use `_MMA_MIN_TOKENS = 9`)
restored bit-exact short steps and `speculation_ok=1`.

## Cache and Kernel Improvements

### 1. Half-Precision `32×16` MMA Tiles for Packed Prefill (`packed_rows_blocked`)

In `python/mlx_worker/native_mlx/kernels/packed_matmul.metal` and
`python/mlx_worker/native_mlx/packed_matmul.py`, `packed_rows_blocked` (`T > 8`)
now branches on `constexpr bool HALF_MMA = (sizeof(W) == 2 && sizeof(X) == 2)`:

- **Half-precision banks (`rtr*`, `ht*`, `nvfp4` with `float16` inputs):**
  Each of 4 simdgroups owns **32 rows × 16 columns** per K-iteration, running
  `4 × TB` (up to 16) `simdgroup_matrix<float, 8, 8>` accumulators fed by
  `simdgroup_matrix<half, 8, 8>` weight and input fragments. Threadgroup tile
  memory drops in half (`24 KB → 12 KB` per threadgroup), and small units
  (`T=8`, `TB=1`) speed up by 1.20×–1.75× (`ht2` `0.155 → 0.089 ms`, `rtr4`
  `0.179 → 0.149 ms`), while dense `T=256` reaches 2.84–2.90 TMAC/s.
- **Float-weight banks (`lm6`/`lm8`) or `float32` inputs:** Kept on
  `16 rows × 32 cols` (`2 × TB <= 8` accumulators). Because `projections` mixes
  `lm6` with `rtr4`/`ht3` in one `switch`, putting `lm6` on 16 `float8x8`
  accumulators triggered the register cliff across the entire kernel
  (`219.70 ms` across 48 visits vs `103.1 ms` baseline); capping `float`
  formats at 8 accumulators dropped `projections` to **94.38 ms**
  (`1.966 ms/visit`).
- **LUT copy vectorization & alignment:** Trellis LUT loads into threadgroup
  memory use 16-byte `uint4` copies backed by aligned `threadgroup uint4`
  storage, while `lm6`/`lm8` `levels` (4-byte aligned in the packed blob) stay
  on scalar `float` loads.

### 2. 13-Bit Pair LUT for `rtr1`, Fibonacci Hash Trellis (`ht*`), and Small-Bank Row Splitting (`T <= 8`)

Inspecting `rtr1`–`rtr4` codebooks showed no algebraic or sign symmetry
(3,168–3,335 unique fp16 values out of 4,096). However, in `rtr1` (`bits = 1`),
two consecutive 12-bit trellis states overlap by 11 bits, so a 2-weight pair is
addressed by a single **13-bit** index (`8,192 × half2 = 32,768 bytes = 32 KB`)
— which fits **exactly** inside Apple M4's 32 KB threadgroup SRAM:

```text
16-weight rtr1 chunk (16 new bits + 11 trailing overlap bits in bits32[26:0]):
  Scalar 12-bit LUT (16 gathers):  bits32[26:15], [25:14], [24:13], ..., [11:0]
  Pair   13-bit LUT ( 8 gathers):  bits32[26:14] -> half2(w0, w1)
                                   bits32[24:12] -> half2(w2, w3)
                                   ...
                                   bits32[12:0]  -> half2(w14, w15)
```

Meanwhile, the hash-trellis formats (`ht1`/`ht2`/`ht3` in
`python/mlx_worker/native_mlx/kernels/packed_formats.metal`) avoid large
codebooks by compressing every 12-bit state through a single-instruction
**Knuth / Fibonacci multiplicative hash** (`0x9E3779B1u ≈ 2^32 / φ`) into a
tiny 4 KB threadgroup table that yields **2 or 4 weights per gather**:

```metal
// ht2: 4 weights per single half4 threadgroup gather (512 entries = 4 KB TG SRAM)
w[0] = lut4[(((p12 >> 8) & 0xFFFu) * 0x9E3779B1u) >> 23u];
```

- `build_trellis_luts` appends the 16,384-half `rtr1` pair LUT at
  `PACKED_RTR1_PAIR_OFFSET = 22528`.
- `packed_decode_rtr1_pair` in
  `python/mlx_worker/native_mlx/kernels/packed_formats.metal` halves `rtr1`
  threadgroup gathers from 16 to 8 per 16-weight chunk with `0.0e+00` error,
  cutting warmed `rtr1` `T=1` latency from **0.105–0.114 ms to 0.073–0.074 ms**
  (1.5× faster on `rtr1`).
- For `rtr2`–`rtr4` (`bits = 2..4`), a 2-weight pair LUT requires 64–256 KB
  and does not fit in threadgroup SRAM. We still specialized their decoders with
  word-aligned direct bit-shift `uint` loads.
- Small non-`rtr1` dense banks (`groups <= 32` and `groups % 16 != 0`, notably
  the 18-group `output` projection) split each 128-row group across 2
  threadgroups (`ROW_SPLITS = 2`, 4 simdgroups each) to fill the 16-core GPU
  evenly.

### 3. SIMD-Group Matrix Paley-72 & Register-Fused `A=256, B=12` Rotations

In `python/mlx_worker/native_mlx/kernels/rotation.metal`:

- `rotate_input_b72_mma` handles `float16` inputs with `b_size == 72` and
  `a_size in (16, 32)` (`N=1152` and `N=2304`): each simdgroup performs the
  power-of-two Walsh-Hadamard transform via `simd_shuffle_xor` into a `half`
  threadgroup tile, then multiplies by the transposed exact `±1.0h` 72×72 Paley
  matrix using `simdgroup_matrix<half, 8, 8> → float8x8`.
- `rotate_input_a256_b12` handles `N=3072` (`output` projection) in pure
  `float32` across all step lengths, evaluating input/sigmoid once in registers
  followed by a warp-shuffle `WHT_32` and 4 KB threadgroup `WHT_8`.

Diagnostic `T=256` rotation latency across 48 visits:

| Rotation (48 visits, `T=256`) | Baseline (ms) | New (ms) | Speedup | Max abs err |
| --- | ---: | ---: | ---: | ---: |
| Projections (`5 mat, N=2304, A=32, B=72`) | 18.8 ms | **10.4 ms** | 1.80× | `3.91e-03` |
| Expert gate-up (`1 mat, N=2304, A=32, B=72`) | 4.6 ms | **2.8 ms** | 1.65× | `3.91e-03` |
| Expert down (`2048 slots, N=1152, SOFT`) | 21.8 ms | **12.8 ms** | 1.70× | `1.95e-03` |
| Output (`1 mat, N=3072, A=256, SIGMOID`) | 7.8 ms | **4.0 ms** | 1.96× | `9.77e-04` |

*Table 4: Diagnostic `T=256` rotation microbenchmark (48 visits). Lower ms is
better.*

### 4. GQA-Shared Tiled FlashAttention for Relative Paged Attention

The previous `relative_paged_attention` kernel processed each query head
independently—re-reading KV pages 3× across the GQA group (`24 / 8 = 3`),
loading relative projections even beyond `EXTENT = 1024`, and running scalar
dot products.

`flash_relative_paged_attention` in
`python/mlx_worker/native_mlx/kernels/relative_attention.metal` (dispatched for
`tokens > 8` on `float16` KV pages in `relative_attention.py` and
`windowed_attention.py`) tiles `BQ = 16` queries across all `GQA = 3` query
heads sharing one KV head (6 simdgroups per threadgroup):

- Cooperatively loads transposed `BK = 16` `K` and `V` tiles and only the
  active `rel_proj` window into threadgroup memory, skipping `rel_proj` reads
  entirely whenever tile query–key distances exceed `EXTENT`.
- Accumulates `Q·K^T`, `Q_rel·R_proj^T`, and `P·V` with
  `simdgroup_matrix<half, 8, 8> → float8x8`.
- Maintains **register-only online softmax directly inside the 8×8 MMA fragment
  layout** with the per-head sink logit folded into the running max/sum.
  Because Apple's `simdgroup_matrix<T, 8, 8>` maps lane `l ∈ [0, 31]` to
  `row = ((l >> 4) & 1) * 4 + ((l >> 1) & 3)` (bits 4, 2, 1) and
  `col = ((l >> 3) & 1) * 4 + (l & 1) * 2` (bits 3, 0), the four lanes holding
  the 8 columns of any given matrix row differ **only in bit 0 and bit 3**:

```text
Apple GPU 8×8 simdgroup_matrix lane ownership (each lane owns a 2-col pair):
  row 0:  lane 0 [c0,c1] | lane 1 [c2,c3] | lane 8 [c4,c5] | lane 9 [c6,c7]
          <-- xor 1 swaps {0,1} & {8,9} --> <-- xor 8 swaps {0,8} & {1,9} -->

  float rel_fa_row_max(float v) {
    v = max(v, simd_shuffle_xor(v, 1u));   // combine cols {0..3} and {4..7}
    v = max(v, simd_shuffle_xor(v, 8u));   // combine all 8 columns of this row
    return v;                              // zero threadgroup memory, zero barriers!
  }
```

  So `flash_relative_paged_attention` reduces tile row-max and row-sum,
  rescales `o_frag[d].thread_elements()`, and converts `P` into `half2`
  fragments **entirely in registers** without ever spilling `S` or `P` to
  threadgroup memory.

Diagnostic `T=256` attention latency (40 windowed visits, 8 global visits):

| Context window (`T=256`) | Baseline (ms) | FlashAttention (ms) | Speedup | Max abs err |
| --- | ---: | ---: | ---: | ---: |
| Windowed `0..256` (×40) | 17.1 ms | **5.9 ms** | 2.89× | `8.51e-05` |
| Windowed `1024..1280` (×40) | 97.2 ms | **32.0 ms** | 3.04× | `6.75e-06` |
| Windowed `3584..3840` (×40) | 97.1 ms | **32.0 ms** | 3.04× | `7.01e-06` |
| Global `0..256` (×8) | 3.0 ms | **1.2 ms** | 2.56× | `7.87e-05` |
| Global `2304..2560` (×8) | 45.3 ms | **13.4 ms** | 3.38× | `3.86e-06` |
| Global `3584..3840` (×8) | 71.5 ms | **20.1 ms** | 3.55× | `2.84e-06` |

*Table 5: Diagnostic `T=256` relative paged attention microbenchmark. Lower ms
is better.*

Across a 15-chunk 3,725-token prefill, relative attention drops from ~1.8 s to
~0.45 s.

## Breaking Past the Decode Gather Wall with DSpark Speculation

Because `rtr2`–`rtr4` weights at `T = 1` are fundamentally bounded by M4
threadgroup SRAM gather throughput, pushing single-stream decode well past
33 tokens/s requires verifying multiple drafted tokens per target pass using the
distilled DSpark drafter (`mtp_4bit_5p4gb_v2.safetensors`, 178.9 MB, 3
transformer layers, `block_size = 8`, `taps = [5, 23, 41, 48]`). Profiling
`packed_drafter` exposed four bottlenecks in both verification (`T = 1..8`) and
drafting:

1. **Occupancy collapse on 32 KB `rtr1` pair-LUT banks (`_PAIR_SIMDGROUPS = 16`):**
   With `USE_PAIR = True`, the 32 KB threadgroup LUT limits Apple M4 cores to
   one resident threadgroup per core, so launching 8 simdgroups (256 threads/TG)
   used only 25% of each core's 1,024-thread capacity. Doubling
   `SIMDGROUPS` to **16** (512 threads/TG, halving LUT copy iterations) on
   `USE_PAIR = True` banks cut 48-visit expert time across all 24 real layers
   from **10.40 → 9.25 ms** at `T = 1` (-1.15 ms, speeding up plain decode too),
   **31.34 → 28.35 ms** at `T = 4` (-2.99 ms), and **51.25 → 50.16 ms** at
   `T = 8` (-1.09 ms), while remaining bit-identical (`0.0e+00` error).
2. **`M = 8` MMA kernel + `float16` path for the DSpark drafter (`dspark.metal`):**
   DSpark's 3-layer transformer always runs at `M = block_size = 8`, where MLX's
   general `bfloat16` `quantized_matmul` padded `M = 8` into 32-row tiles and
   ran at only 39–62 GB/s. Writing a dedicated `simdgroup_matrix<half, 8, 8> →
   float8x8` 4-bit `group_size=64` kernel (`dspark_qmm8_4bit_g64`, 32 output
   rows per simdgroup, 4 simdgroups/TG, `uint2` weight loads) and switching
   drafter weights/norms to `float16` took advantage of two Metal shortcuts:
   - **Zero threadgroup staging for `X`:** Using the same Apple GPU 8×8 lane
     mapping (`dspark_block_row(lane)`, `dspark_block_col(lane)`), each lane
     loads its exact `half2` slice straight from device memory into
     `a_frag.thread_elements()` (`x_ptr[(k_off + c * 8u) / 2u]`), staging only
     the 32×16 dequantized weights in per-simdgroup scratch.
   - **`simdgroup_barrier` instead of `threadgroup_barrier`:** Because each of
     the 4 simdgroups owns its own private 1 KB (`16 × 32 × 2 B`) weight tile,
     no cross-simdgroup synchronization is ever needed inside the K-loop.

   Together these cut chained layer-0 matmuls from:
   - `qkv` (`8×2304 → 5120`): `0.169 → 0.094 ms` (1.80× faster)
   - `gate_up` (`8×2304 → 18432`): `0.414 → 0.191 ms` (2.17× faster, 125.3 GB/s)
   - `down` (`8×9216 → 2304`): `0.193 → 0.113 ms` (1.71× faster)
   - Full `drafter._block(size=8)`: `2.736 → 2.491 ms` (remaining ~1.0 ms is
     SDPA/norms/RoPE/KV updates).
3. **Asynchronous drafter prefetch in overlap mode (`speculative.py`, `executor.py`):**
   Previously, `resolve_batch` appended accepted taps lazily via
   `speculator.read(...)` without launching GPU work, leaving the GPU idle while
   the scheduler streamed SSE chunks over IPC and prepared the next step. In
   `MlxOverlapGenerationExecutor.resolve_batch`, we now launch `speculator.read`
   and `speculator.prefetch` (proposing from the newly sampled token) via
   `mx.async_eval` before returning to the scheduler. When the next step enters
   `_propose`, matching prefetches are already in flight or finished on the GPU.
4. **Fixing `DraftLengthController` outlier poisoning and high-confidence bins:**
   In our initial 4-prompt trace, a single second-step spike locked
   `_cost_ms[7]` at **143.7 ms** (nearly 2× the true ~80 ms cost), permanently
   suppressing 7-token verification. Capping initial measurements of unseen
   lengths at `1.5×` prior cost brought `_cost_ms[7]` to **84.17 ms** cleanly.
   Separately, an oracle sweep over 508 tokens showed proposals with
   `confidence >= 0.99` had **96.8% acceptance** (184/190) while `[0.90, 0.99)`
   had **77.5%** (62/80), yet uniform 0.10 bins merged both into bin 9.
   Switching to non-uniform `_BIN_EDGES = (0.20, 0.40, 0.55, 0.70, 0.80, 0.87,
   0.92, 0.96, 0.985)` isolated the ~97%-accurate tail.

## What We Tried and Rejected

- **Device-memory expanded trellis LUTs (rejected):** Expanding `rtr1` to a
  13-bit pair table (32 KB) or 15-bit quad table (256 KB) in device memory
  thrashed Apple M4's ~16 KB per-core L1 cache: `0.117 ms` (20.4 GB/s) and
  `0.312 ms` (7.6 GB/s) versus `0.074 ms` (32.1 GB/s) in threadgroup SRAM.
- **Cooperative multi-simdgroup tile sharing in `packed_rows_blocked`
  (rejected):** Sharing decoded weight tiles across 2–4 simdgroups (`64` or
  `128` tokens/TG) cut decode work by 2×–4×, but `threadgroup_barrier` inside
  the K-loop cost more than the saved decodes: `1.795–2.037 ms` versus
  `1.703–1.721 ms` for independent 4-simdgroup `simdgroup_barrier` tiles.
- **Staging the 72×72 Paley matrix in threadgroup memory (rejected):** Reading
  the 10 KB transposed `half` factor straight from L1 in `rotate_input_b72_mma`
  (`10.4–12.8 ms`) beat staging it in threadgroup memory across 4–8 tokens
  (`11.5–19.6 ms`).
- **Multi-token `mix_states` caching queries in registers (rejected):**
  Processing 4 tokens/TG slowed down the 3-query state mixer from `0.150 ms` to
  `0.258 ms`.
- **`@mx.compile` on the DSpark drafter RNN + shortlist (rejected):** Measured
  `3.89 ms` versus `3.84 ms` baseline; the drafter RNN is already near DRAM.
- **`ROW_BLOCK = 1` for `COUNT >= 5` in `packed_rows_multi` + dynamic expert
  `max_tokens` (rejected):** Chained 48-visit benchmarks regressed `-0.57` to
  `-2.45 ms` across `T = 4..8` (e.g., `T = 8` `proj` `9.37 → 11.25 ms`).
- **Fused SwiGLU inside `dspark_qmm8_4bit_g64` (rejected):** Holding both gate
  and up `float8x8` accumulators (8 accs/SG) ran at `0.223 ms` versus
  `0.194 ms` for separate `dspark_qmm8_4bit_g64` + `swiglu`.
- **Custom 2-stage fused Metal `TokenShortlist` (rejected):** 7× chained
  `TokenShortlist` ran in `1.533 ms` versus `1.441 ms` (`0.206 ms/tok`,
  206 GB/s) for MLX's `quantized_matmul`. Dropping shortlist bucket 4
  (`16,384..32,768`) was also rejected because bucket 4 accounts for `4.7%` of
  real emitted tokens (24/508).
- **Changing `device_idle` mid-forward flush cadence `_VISITS_PER_LAUNCH`
  (rejected):** At `T = 6`, flushing every 4 visits (`60.39 ms`) beat every 8
  (`63.83 ms`), every 16 (`63.85 ms`), and no mid-flush (`65.27 ms`).
- **`SIMDGROUPS = 16` on non-`USE_PAIR` banks (rejected):** On `lm_head`
  (`8 KB` TG SRAM, no `rtr1`), `SG = 16` regressed `2.697 → 2.765 ms` at `T=1`
  and `2.918 → 3.192 ms` at `T=4`, so `SG = 16` is restricted strictly to
  `USE_PAIR = True` banks.
- **Unaligned `uint2`/`uint4` loads on packed blobs (fixed):** `blob + offset`
  is only 4-byte aligned, so `uint2`/`uint4` casts silently truncated odd word
  offsets; replaced with 4-byte `uint` loads in `PACKED_RTR4`/`PACKED_NVFP4`
  and scalar `float` copies for `lm6`/`lm8` `levels`.

## Results

Official `packed_prefill` suite comparing
[`benchmarks/results/packed-prefill-blocked`](../../benchmarks/results/packed-prefill-blocked/)
(Nov 26, 2026) against
[`benchmarks/results/packed-prefill-roofline`](../../benchmarks/results/packed-prefill-roofline/)
(Nov 30, 2026). Both runs used 2 rounds × 3 trials, `packed_small`/`packed`,
profiling off, greedy decoding. **Bold** rows are each workload's primary
metric.

### Latency (lower ms is better)

| Workload | Metric | Baseline mean (CV) | Candidate mean (CV) | Candidate p95 | Delta (baseline → candidate) |
| --- | --- | ---: | ---: | ---: | --- |
| `cold_prefill_2k_c1` | **TTFT (ms)** | 9,717.67 (0.73%) | **8,103.26 (0.63%)** | 8,181.42 | **-16.61% (better)** |
| `cold_prefill_2k_c1` | TPOT (ms) | 33.17 (0.61%) | **31.53 (0.24%)** | 31.69 | **-4.95% (better)** |
| `cold_prefill_2k_c1` | End-to-end (ms) | 10,253.13 (0.70%) | **8,615.35 (0.58%)** | 8,696.00 | **-15.97% (better)** |
| `interactive_stream_c1` | **TTFT (ms)** | 305.27 (11.56%) | **254.23 (1.37%)** | 270.18 | **-16.72% (better)** |
| `interactive_stream_c1` | TPOT (ms) | 31.45 (0.07%) | **30.00 (0.15%)** | 30.13 | **-4.63% (better)** |
| `interactive_stream_c1` | End-to-end (ms) | 1,324.23 (2.31%) | **1,206.87 (0.60%)** | 1,228.25 | **-8.86% (better)** |
| `decode_128_c1` | **TPOT (ms)** | 31.63 (0.10%) | **30.06 (0.15%)** | 30.14 | **-4.96% (better)** |
| `decode_128_c1` | TTFT (ms) | 340.32 (14.93%) | **280.32 (1.33%)** | 291.64 | **-17.63% (better)** |
| `decode_128_c1` | End-to-end (ms) | 4,399.83 (1.16%) | **4,142.95 (0.30%)** | 4,165.14 | **-5.84% (better)** |

*Table 6: Cross-run `packed_prefill` latency comparison. Lower ms is better.*

### Throughput (higher tokens/s is better)

| Workload | Metric | Baseline | Candidate | Delta (baseline → candidate) |
| --- | --- | ---: | ---: | --- |
| `cold_prefill_2k_c1` | Prompt prefill throughput (3,725 tok / TTFT) | 383.3 tok/s | **459.7 tok/s** | **+19.9% (better)** |
| `cold_prefill_2k_c1` | Aggregate output throughput | 1.561 tok/s | **1.857 tok/s** | **+19.0% (better)** |
| `interactive_stream_c1` | Aggregate output throughput | 24.173 tok/s | **26.514 tok/s** | **+9.7% (better)** |
| `decode_128_c1` | Decode throughput (`1000 / TPOT`) | 31.61 tok/s | **33.26 tok/s** | **+5.2% (better)** |
| `decode_128_c1` | Aggregate output throughput | 29.095 tok/s | **30.895 tok/s** | **+6.2% (better)** |

*Table 7: Throughput corresponding to Table 6. Higher tokens/s is better.*

### Same-Run `speculation` Suite (`packed` vs `packed_drafter` on 5.4 GB Pack)

Order-alternated same-run comparison from
[`benchmarks/results/packed-speculation-dspark`](../../benchmarks/results/packed-speculation-dspark/)
(2 rounds × 2 trials = 4 trials per workload, profiling off, greedy decoding,
after adding `_PAIR_SIMDGROUPS = 16`, `dspark_qmm8_4bit_g64`, async prefetch,
and controller calibration). **Bold** rows are each workload's primary metric.

| Workload | Metric | `packed` mean (CV) | `packed_drafter` mean (CV) | Delta (`packed` → `packed_drafter`) |
| --- | --- | ---: | ---: | --- |
| `decode_128_c1` | **TPOT (ms, lower is better)** | 29.646 (0.76%) | **18.785 (0.99%)** | **-36.64% (better; 33.7 → 53.2 tok/s)** |
| `decode_128_c1` | End-to-end (ms, lower is better) | 4,081.93 (0.77%) | **2,712.46 (0.87%)** | **-33.55% (better)** |
| `decode_128_c1` | Aggregate output (tok/s, higher is better) | 31.358 (0.77%) | **47.191 (0.87%)** | **+50.49% (better)** |
| `decode_128_c1` | TTFT (ms, lower is better) | 281.58 (1.16%) | 290.48 (1.65%) | +3.16% (worse; drafter prefill tap read) |
| `interactive_stream_c1` | **TTFT (ms, lower is better)** | 259.46 (2.27%) | 265.64 (1.81%) | +2.38% (worse; drafter prefill tap read) |
| `interactive_stream_c1` | TPOT (ms, lower is better) | 29.552 (0.86%) | **16.029 (3.15%)** | **-45.76% (better; 33.8 → 62.4 tok/s)** |
| `interactive_stream_c1` | End-to-end (ms, lower is better) | 1,210.33 (0.55%) | **798.87 (2.82%)** | **-34.00% (better)** |
| `interactive_stream_c1` | Aggregate output (tok/s, higher is better) | 26.438 (0.55%) | **40.075 (2.76%)** | **+51.58% (better)** |
| `mail_assistant_c1` | **End-to-end (ms, lower is better)** | 15,373.92 (1.15%) | **11,193.85 (4.26%)** | **-27.19% (better)** |
| `mail_assistant_c1` | Aggregate output (tok/s, higher is better) | 25.246 (4.55%) | **34.748 (7.79%)** | **+37.64% (better)** |
| `steady_short_c4` | **Aggregate output (tok/s, higher is better)** | 60.934 (7.20%*) | **64.378 (3.81%)** | +5.65% (*`packed` CV > 5%, unstable) |

*Table 8: Same-run `speculation` comparison on `packed_small` (5.4 GB pack).
Every single request matched 100% SHA-256 output parity between `packed` and
`packed_drafter`: `decode_128_c1` 16/16, `interactive_stream_c1` 24/24,
`mail_assistant_c1` (256–400 output tokens) 24/24, `steady_short_c4` 64/64.
`packed_large` (12.8 GB pack) was not cached locally and was skipped.*

### Parity and Validation Signals

- **`packed_prefill` prompt parity:** 24/24 matched on `cold_prefill_2k_c1`,
  36/36 on `interactive_stream_c1`, 24/24 on `decode_128_c1`.
- **`packed_prefill` greedy output SHA-256 parity:** 36/36 identical on
  `interactive_stream_c1`, 22/24 identical on `cold_prefill_2k_c1`, 14/24
  identical on `decode_128_c1` (chunked-prefill fp16 MMA rounding divergence on
  82–86 token prompts, matching the behavior observed in ADR-0014).
- **`speculation` greedy output SHA-256 parity (`packed` vs `packed_drafter`):**
  **128/128 identical** across all four workloads.
- **Unit tests:** `uv --directory python run pytest` → **994 passed**.
- **Comment ratchet & lint:** `python3 scripts/check_comments.py` →
  `0 baseline comment lines in 0 files`; `ruff format --check` and `ruff check`
  passed across 104 files.
- **Host validation:**
  ```bash
  bash mlx-host-validation/scripts/native_packed_checkpoints.sh \
    --skip-sync \
    --checkpoint <local-5.4GB-snapshot> \
    --drafter <local-drafter-snapshot>
  ```
  Observed signals: `step_shapes_mean_kl=0.000983`,
  `step_shapes_argmax_agreement=1.0000`, `step_shapes_ok=1`, `short_steps_ok=1`,
  `answer_ok=1`, `window_pages_ok=1` (`65 <= 81`), `other_layout_rejected_ok=1`,
  `speculation_ok=1` (`37/43` drafted tokens kept), `packed_checkpoints_ok=1`.
- **Benchmark reproduction:**
  ```bash
  mlx-air bench run --suite packed_prefill --config benchmarks/config/default.toml
  mlx-air bench run --suite speculation --config benchmarks/config/default.toml
  ```

## Next Steps

1. **Prefill chunk size vs. concurrent decode ITL:** In a diagnostic
   3,725-token sweep, raising `prefill_step_size` reduced MoE unit padding from
   18.7% (`chunk=256`: 8,513.8 ms / 437.5 tok/s, 6.67 GiB peak) to
   `chunk=512` (7,981.6 ms / 466.7 tok/s, 6.99 GiB) and `chunk=768`
   (7,724.9 ms / 482.2 tok/s, 7.07 GiB). Default stays at 256 to protect
   concurrent decode ITL, but single-tenant or prefill-heavy deployments could
   tune `--prefill-step-size` explicitly.
2. **12.8 GB pack validation:** The 12.8 GB checkpoint shares all target and
   drafter kernels here but was not benchmarked because only the 5.4 GB pack
   and drafter were cached locally.
3. **Tree-structured verification for uncertain draft positions:** When the top
   draft proposal has moderate confidence (`0.40–0.75`), verifying two branches
   at position 0 could recover rejected steps, at the cost of tree causal masks
   in `relative_attention.metal` and extra MoE experts activated per step.

The architecture decisions are recorded in
[ADR-0015](../adr/0015-half-mma-packed-prefill-and-flash-relative-attention.md).
