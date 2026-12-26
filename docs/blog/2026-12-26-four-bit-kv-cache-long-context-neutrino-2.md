---
layout: post
title: "Four-Bit Full-Context KV Cache for Neutrino-2: Breaking the 2-Byte Load Wall, Settling 60K Recall, and Comparing to Fermion-KV"
author: "MLX Air"
date: 2026-12-26
tags: [apple-silicon, mlx, metal, kv-cache, quantization, long-context, inkling2, kernels]
excerpt: "At 58,081 prompt tokens on an M4 Pro, Neutrino-2's float16 KV cache took 1,979 MiB and stretched decode TPOT from 27.56 ms to 37.74 ms — and our first 4-bit kernel still stalled at 91–97 GB/s on a 273 GB/s GPU while leaving a 60K needle-recall failure unexplained. How a hybrid single-buffer page layout with 128-bit uint4 value loads cut 60K attention from 5.80 ms to 3.41 ms and decode TPOT to 32.84 ms (-13.0%), how four-seed forced-recall probing settled the 60K question (40/40 at 0.0001–0.0010 nats), and how the result compares to Fermion-KV."
---

## Introduction

`FermionResearch/Neutrino-2` (and `Inkling-2-Mini`) executes 48 attention visits
per token: 40 visits use a 1,024-token sliding window, while the remaining 8
keep the entire context. In float16 those 8 global visits cost 32 KiB per token
— 1.86 GiB at 60,000 tokens and 4.00 GiB at 131,072 tokens. On an Apple M4 Pro
(24 GB unified memory, 273 GB/s bandwidth), extending a Neutrino-2 prompt from
~104 tokens to 58,081 tokens stretched end-to-end decode time per output token
(TPOT) from **27.56 ms to 37.74 ms** (lower is better), adding **+10.17 ms** to
every generated token while holding **1,979 MiB** of active KV pages.

Shrinking those 8 global visits from 16 bits to 4 bits (9 KiB per token, 3.56×
smaller) did not automatically deliver a proportional speedup:

1. Reading 4-bit rows through the existing float16 `relative_paged_attention`
   kernel took **9.3 ms** per token across the 8 global visits at 65,536 tokens,
   barely ahead of float16's **9.7 ms**.
2. A first blocked 4-bit kernel (`blocked_relative_paged_attention` over the
   original token-major page layout) brought 60,000-token attention down to
   **5.77–6.05 ms**, but that was still only **91–97 GB/s** against the float16
   kernel's **230 GB/s** (84% of DRAM ceiling).
3. On one initial 60,237-token needle-in-a-haystack prompt, greedy 4-bit
   generation fell into a repetition loop and returned only 1 of 10 hidden codes
   (vs 9 of 10 in float16), leaving open whether 4-bit quantization broke
   long-context retrieval.

This post isolates where the missing 130 GB/s went in the Metal kernel, why a
single-buffer hybrid page layout (`K` row-major, `V` transposed for 128-bit
`uint4` loads) recovered it, how four-seed forced-recall probing settled the
60K recall question, and how our open implementation compares to Fermion
Research's closed Fermion-KV.

Powered by Neutrino, Fermion Research. The weights are distributed under the
Fermion Community License.

## Benchmark and Profiling Setup

Official serving numbers come from the `long_context` suite of
[`benchmarks/config/default.toml`](../../benchmarks/config/default.toml) through
the public HTTP/SSE endpoint, with profiling disabled:

- **Machine**: Apple M4 Pro, 24 GB unified memory (17.76 GiB recommended Metal
  working set, 273 GB/s memory bandwidth), on AC power, 79% free memory before
  launch.
- **Model**: `FermionResearch/Neutrino-2` (`packed_tiled`).
- **Configurations**: native-mlx `overlap` with a 4.50 GiB KV pool at 16-bit
  (`long_kv16`) and 4-bit (`long_kv4`, `MLX_RUNTIME_NATIVE_KV_BITS=4`). Both run
  in the same invocation with alternating order across two rounds.
- **Workloads**:
  - `decode_128_c1`: 4 sequential short prompts (~104 prompt tokens), 128 output
    tokens, primary metric **TPOT**.
  - `context_30k_c1`: 1 sequential 29,763-token prompt, 128 output tokens,
    primary metric **TPOT**.
  - `context_60k_c1`: 1 sequential 58,081-token prompt, 128 output tokens,
    primary metric **TPOT**.
- **Calibration threshold**: coefficient of variation (CV) ≤ 5.0% across trials
  for every primary metric row.

Microbenchmarks (8-visit isolated Metal launches), direct in-process decode
sweeps (2K–120K tokens), and 60K needle-in-a-haystack recall runs are
diagnostic and kept strictly separate from the official `mlx-air bench run`
table.

## Runtime Improvements

### Resumable long-context benchmarks (`mlx-air bench run --resume`)

One `long_context` run takes about 38 minutes on an M4 Pro because each round
prefills 30K and 60K warmup and measured prompts for both configurations. An
interrupted run previously discarded completed trials. `mlx-air bench run
--resume` (in `python/mlx_benchmark/resume.py`) hashes the gateway binary plus
all `.py` and `.metal` sources of `mlx_worker` and `mlx_benchmark`, refuses to
mix different distributions, hosts, or configurations, keeps valid prefix
trials, and measures only the missing ones. The official result checked in below
completed all 12/12 trials cleanly in one uninterrupted run with zero
resumptions.

### Zero-copy MLX buffer donation when staging hybrid 4-bit pages

Writing quantized `K` and `V` separately into a single preallocated page pool
requires two in-place slice assignments per layer (`pool[page, 0, :, off, :]`
for row-major `K` and `pool.reshape(...)[page, 1, :, :, off]` for transposed
`V`). In MLX, slice assignment only donates a buffer in place when its reference
count is 1. Leaving `backend.kv_pages[layer_index]` pointing to `pool` while
mutating a reshaped view caused MLX to copy the entire layer pool on every step:
in an 8-layer 576 MiB micro-test, active memory spiked by **+76 MiB** (one full
72 MiB layer buffer) and 8-layer single-token staging took **0.975 ms**.

Clearing `backend.kv_pages[layer_index]` to a zero-size sentinel inside a
`try`/`finally` block in `WindowedBatchReservation._stage_quantized_layer`
(`python/mlx_worker/native_mlx/windowed_cache.py`) drops the extra reference
before mutation. Active and peak memory stayed flat (**580.0 MiB** on the same
576 MiB pool, zero pool copy) and 8-layer decode staging dropped to **0.482 ms**
(and **0.949 ms** for a 1,024-token page-aligned prefill chunk).

## Cache / Kernel Improvements

### Quantization format selection

Only the 8 global visits are quantized; the 40 sliding-window visits hold at
most 1,024 tokens plus one step and stay in float16. Comparing 4-bit formats on
4,096 tokens of reference text and Python source (KL against float16, lower is
better; [ADR-0023](../adr/0023-four-bit-full-context-kv.md)):

| Format | KL vs float16 | Top-1 agreement |
| --- | ---: | ---: |
| 4 bits, 1 float16 step per 128 values | 0.0125 | 96.2% |
| **4 bits, 1 float16 step per 32 values (chosen)** | **0.0093** | **96.8%** |
| 4 bits, min/max per 128 values | 0.0098 | 97.1% |
| 4 bits, Hadamard rotation, 1 step per 128 values | 0.0082 | 97.0% |
| 4-bit K / 3-bit V, Hadamard rotation | 0.0107 | 96.8% |

Group-32 symmetric mid-riser quantization encodes each 128-element head row as
32 `uint16` code words (four 4-bit codes per word, reconstructing `(c - 7.5) *
step`) plus 4 `float16` steps: **72 bytes** instead of 256 bytes (**9 KiB/token**
across 8 global visits × 8 KV heads × K and V, vs **32 KiB/token** in float16).
Rows encode independently of step shape, so verified speculative-decoding
proposals reproduce plain 4-bit decoding token for token.

### Profiling the 91 GB/s wall: K vs V decomposition

Running isolated 8-visit attention microbenchmarks (Neutrino-2 geometry: 24 Q
heads, 8 KV heads, `head_dim=128`, `page_size=16`, 8 distinct pools so L2/SLC
does not fake bandwidth) showed why the initial blocked 4-bit kernel lagged so
far behind the 273 GB/s ceiling:

| 60,000 tokens (8 visits, 553.0 MB 4-bit / 1,966.1 MB 16-bit) | Median (ms) | Effective BW | Max error vs float32 |
| --- | ---: | ---: | ---: |
| Float16 `relative_paged_attention` | 8.547 ms | 230.0 GB/s | — |
| Initial 4-bit `blocked_relative_paged_attention` (token-major) | 5.802–6.137 ms | 90.1–95.3 GB/s | 0.0 (ref) |
| Initial 4-bit — **K-only** (V loop skipped) | 2.822 ms | — | — |
| Initial 4-bit — **V-only** (K dot skipped) | **4.208 ms** | — | — |

The **V pass alone took 4.208 ms — 69% of the entire kernel** — to read just
276.5 MB of values (65.7 GB/s of V bytes). Two hardware effects caused this:

1. **2-byte scalar load bottleneck:** In the token-major layout
   `(pages, page_size, 2, kv_heads, 36)`, each lane loaded one `ushort` (2 bytes)
   of V codes plus one `ushort` (2 bytes) of scale per token — 64 narrow loads
   per 32 tokens, plus 32 page-table lookups and 96 `simd_shuffle` weight
   broadcasts. On Apple GPUs, issuing a 2-byte load consumes the same load-unit
   issue slot as a 16-byte `uint4` load.
2. **Cache-line pollution between K, V, and neighboring KV heads:** A 72-byte
   row sits beside 7 other KV heads and V inside a 1,152-byte token stride, so
   strided 32-token blocks touch 36 KB per simdgroup (288 KB across 8
   simdgroups), evicting cache lines between the K and V passes.

### Rejected kernel experiments

Before landing on the final layout, we measured seven alternatives on the exact
60,000-token 8-visit microbenchmark (lower ms is better):

| Experiment (60,000 tokens, 8 visits) | Median (ms) | Effective BW | Max error | Why rejected |
| --- | ---: | ---: | ---: | --- |
| Head-first row-major `(pages, 2, kv_heads, 16, 36)` + `ushort4` K | 5.747 ms | 96.2 GB/s | 1.1e-6 | V still issued 2-byte scalar loads |
| 4 lanes/key, register-resident `half4` Q | 8.844–9.411 ms | 58.8–62.5 GB/s | 4.7e-3 | >100 regs/thread collapsed occupancy and spilled |
| Unrolled single-pass coalesced K+V (`U=4` / `U=8`) | 6.181 / 9.227 ms | 89.5 / 59.9 GB/s | 3.5e-6 | Still 2-byte loads; `U=8` spilled registers |
| Both K and V transposed `(pages, 2, kv_heads, 36, 16)` (`CHUNK=4` / `8`) | 5.012 / 5.356 ms | 110.3 / 103.2 GB/s | 3.6e-6 | V-only dropped to 1.86 ms, but K paid 24 `simd_sum`s per 8 keys |
| 2 lanes/key K + transposed `uint4` V | 5.168 ms | 107.0 GB/s | 2.1e-6 | Cross-lane shuffle overhead in K |
| Hybrid + `half4` K dot | 3.223 ms | 171.6 GB/s | 3.8e-3 | Faster, but 11-bit mantissa added 3.8e-3 output error |
| Hybrid + normalized `half4` V accumulation | 3.611 ms | 153.1 GB/s | 5.5e-4 | Slightly slower than fp32 V with higher error |
| Hybrid + sparse V-skip (`w < 1e-7 * sum_exp`) | 3.522–3.610 ms | 153–157 GB/s | 6.2e-6 | Branch/division cost offset skipping on synthetic queries |

### Chosen design: hybrid single-buffer page layout with 128-bit `uint4` V loads

Quantized global pools now store shape `(num_pages, 2, kv_heads, page_size,
width)` (`9 KiB/token` unchanged, zero extra memory):

- **Keys (`kind = 0`)** stay row-major `(page_size, width)` per `(page,
  kv_head)`. Each thread of `blocked_relative_paged_attention` scores one key
  with zero `simd_sum` reductions, streaming one 8-byte `ushort4` at a time in
  `KVRow<ushort, HEAD_DIM>::dot` (`python/mlx_worker/native_mlx/kernels/kv_codec.metal`)
  to keep register usage low.
- **Values (`kind = 1`)** are stored transposed `(width, page_size)` inside the
  same `page_size * width` slice. Every row of 8 consecutive tokens is 16-byte
  aligned for all `page_size ∈ {8, 16, 32}` and `head_dim ∈ {32, 64, 128}`, so
  32 lanes cooperatively load 8 tokens of V codes and 8 scales in two 128-bit
  `uint4` coalesced loads (`unpack_uint4_to_ushort8` / `unpack_uint4_to_half8`).
- **Threadgroup softmax weights (`w_tg`)** replace 96 per-block `simd_shuffle`
  calls with a single broadcast read per token, and `simdgroups` is capped at 4
  for quantized blocked launches to keep threadgroup memory well under 32 KB.
- **Prefill (`flash_relative_paged_attention`)** dispatches through
  `KVRow::load4_from_pool` to read row-major keys and transposed values without
  touching the float16 path.

Isolated 8-visit attention microbenchmark comparison (M4 Pro, lower ms and higher
GB/s are better):

| Context | Float16 | Initial 4-bit blocked | **Hybrid `uint4` 4-bit** | Hybrid vs Initial 4-bit / Float16 | Max error vs float32 |
| --- | ---: | ---: | ---: | --- | ---: |
| 30,000 | 4.593 ms (214 GB/s) | 2.918–3.088 ms (90–95 GB/s) | **1.82–1.84 ms (150 GB/s)** | **1.60–1.69× / 2.51× faster** | 1.4e-6 |
| 60,000 | 8.547 ms (230 GB/s) | 5.769–6.052 ms (91–97 GB/s) | **3.410 ms (162 GB/s)** | **1.69–1.77× / 2.51× faster** | 1.7e-6 |
| 120,000 | 18.043 ms (218 GB/s) | 11.393–11.428 ms (97 GB/s) | **6.653 ms (166 GB/s)** | **1.71–1.72× / 2.71× faster** | 1.3e-6 |

## Settling the 60K Recall Question

Inspecting the global K and V activations at 8,236 tokens showed steep outliers
(V p99 crest factors up to 11.09 and channel-RMS ratios up to 8.3×; K per-channel
DC energy 21%–34%), so the initial 1/10 greedy recall failure on `seed=0` needed
a direct test separating KV memory fidelity from greedy-decoding loop
sensitivity.

We evaluated four 60,237-token prompts (`seed=0, 1, 2, 3`), each embedding ten
unique 6-digit vault access codes distributed across repository markdown and
Python files. After prefilling all 60,237 tokens, we measured both **forced
recall** (teacher-forcing the prompt prefix for each vault and checking exact
argmax recovery and mean NLL over the 6 code digits, both raw and inside the
assistant text header) and **1,200-token greedy generation**:

| Seed | Format | Forced recall (raw) | Forced recall (formatted) | Greedy generation (1,200 tok) | Direct decode med |
| --- | --- | --- | --- | --- | ---: |
| `0` | 4-bit | **10/10** (0.0010 nats) | **10/10** (0.0002 nats) | Earlier run looped on header (1/10) | — |
| `1` | 16-bit | **10/10** (0.0001 nats) | **10/10** (0.0001 nats) | 10/10 in thinking (hit 1,200 cap) | 40.40 ms |
| `1` | 4-bit | **10/10** (0.0001 nats) | **10/10** (0.0001 nats) | 10/10 in thinking (hit 1,200 cap) | 36.21 ms* |
| `2` | 16-bit | **10/10** (0.0001 nats) | **10/10** (0.0002 nats) | 10/10, then **looped counting ADRs** | 40.99 ms |
| `2` | 4-bit | **10/10** (0.0002 nats) | **10/10** (0.0003 nats) | **10/10, finished cleanly** (1,117 tok) | 36.48 ms |
| `3` | 16-bit | **10/10** (0.0001 nats) | **10/10** (0.0001 nats) | **10/10, finished cleanly** (694 tok) | 40.17 ms |
| `3` | 4-bit | **10/10** (0.0002 nats) | **10/10** (0.0004 nats) | 0/10 (looped debating "sensitive credentials") | 34.69 ms |

*\*`seed=1` 4-bit ran before the hybrid kernel change; `seed=2` and `seed=3` ran on the hybrid kernel.*

Two conclusions follow directly:

1. **4-bit KV does not lose 60K needle recall.** Across all four 60,237-token
   prompts (40 hidden codes), 4-bit recovered **40/40 (100%)** under forced
   recall at **0.0001–0.0010 nats** per code token (>99.9% per-token
   probability), matching 16-bit's **30/30 (100%)** at **0.0001–0.0002 nats**.
2. **Greedy repetition loops happen in both formats on this prompt.** The chat
   template emitted `<|message_model|><|content_text|>` while thinking effort
   was 0.45, so both 16-bit and 4-bit emitted ten placeholder `Name: code` lines
   before reopening `<|content_thinking|>`. On `seed=2`, 4-bit finished cleanly
   with all 10 codes while 16-bit fell into an ADR-counting loop; on `seed=3`,
   16-bit finished cleanly while 4-bit looped over whether "vault access codes"
   were sensitive credentials. Because 4-bit still shifts greedy trajectories,
   it remains opt-in (`MLX_RUNTIME_NATIVE_KV_BITS=4`).

## Results

### Official `long_context` benchmark (same-run, public HTTP/SSE)

Mean over 2 trials per row (alternating runtime order across 2 rounds, 0
errors, 0 resumptions). Lower latency (ms) and higher throughput (tokens/s) are
better. Every primary metric row (`tpot`) has CV ≤ 1.11% (well under the 5%
calibration limit):

| Workload (prompt tokens) | Metric | 16-bit (`long_kv16`) | CV | 4-bit Hybrid (`long_kv4`) | CV | Change (4-bit vs 16-bit) | Active KV |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `decode_128_c1` (~104 tok) | **TPOT (ms)** | 27.564 ms | 1.11% | 28.125 ms | 0.49% | +0.561 ms (+2.0% higher, worse) | 42.0 → 39.6 MiB |
| `decode_128_c1` (~104 tok) | Throughput | 32.289 tok/s | 1.14% | 31.681 tok/s | 0.06% | -0.608 tok/s (-1.9% lower, worse) | — |
| `context_30k_c1` (29,763 tok) | **TPOT (ms)** | 31.929 ms | 0.12% | 31.513 ms | 0.77% | -0.416 ms (-1.3% lower, better)* | 1,094.0 → 425.3 MiB (-61.1%) |
| `context_30k_c1` (29,763 tok) | TTFT (ms) | 84,954 ms | 1.96% | 81,983 ms | 1.46% | -2,970 ms (-3.5% lower, better) | — |
| `context_60k_c1` (58,081 tok) | **TPOT (ms)** | **37.738 ms** | 0.89% | **32.844 ms** | 0.38% | **-4.894 ms (-13.0% lower, better)** | **1,979.0 → 671.6 MiB (-66.1%)** |
| `context_60k_c1` (58,081 tok) | Decode rate (`1000/TPOT`) | 26.50 tok/s | — | 30.45 tok/s | — | +3.95 tok/s (+14.9% higher, better) | — |
| `context_60k_c1` (58,081 tok) | TTFT (ms) | 184,842 ms | 6.28% | 182,943 ms | 1.59% | -1,899 ms (no conclusion; 16-bit CV > 5%) | — |
| `context_60k_c1` (58,081 tok) | End-to-end (ms) | 189,673 ms | 6.09% | 187,155 ms | 1.57% | -2,517 ms (no conclusion; 16-bit CV > 5%) | — |

*\*On `context_30k_c1`, 16-bit stopped at EOS after 35 output tokens while 4-bit generated all 128 tokens (`aggregate_output_tokens_per_second` therefore reflects output length differences as well as TTFT).*

Moving from ~104 tokens to 58,081 tokens added **+10.174 ms/tok** in 16-bit
(`27.564 → 37.738 ms`) vs **+4.719 ms/tok** in 4-bit (`28.125 → 32.844 ms`), a
**2.16× smaller long-context decode penalty**. On tiny prompts (`decode_128_c1`),
4-bit is 0.561 ms/tok slower (+2.0%) due to quantized staging overhead. Output
SHA-256 hashes matched identically between Round 1 and Round 2 for every request
in both configurations.

Raw results: [`benchmarks/results/long-context-kv4/report.md`](../../benchmarks/results/long-context-kv4/report.md).

### Diagnostic direct decode sweep up to 120,000 tokens

In-process Neutrino-2 decode latency (all 48 visits, median of 22 tokens after
warmup, synthetic KV lengths; diagnostic only, not a `mlx-air bench run` row):

| Context | 16-bit decode (ms) | Initial 4-bit (ms) | **Hybrid `uint4` 4-bit (ms)** | Savings vs 16-bit |
| --- | ---: | ---: | ---: | --- |
| 2,048 | 32.29 ms | 31.3 ms | **32.12 ms** | -0.17 ms |
| 32,768 | 36.68 ms | 34.3 ms | **34.07 ms** | -2.61 ms (-7.1%) |
| 65,536 | 42.15 ms | 37.5 ms | **35.63 ms** | **-6.52 ms (-15.5%, 1.18×)** |
| 120,000 | 50.48 ms | 43.5 ms | **38.84 ms** | **-11.64 ms (-23.1%, 1.30×)** |

### Comparison with Fermion-KV

Fermion Research's `FermionResearch/Neutrino-2` model card publishes figures
for its closed runtime's **Fermion-KV** (`Balanced` for 32K–65K contexts and
`Compact` for ≥98K up to 131,072 tokens). Absolute throughput numbers are **not**
directly comparable across runtimes or chips (Fermion's Apple Silicon figures
use a closed runtime on an M5 MacBook Air), so the table separates memory
footprint, relative speedups vs each runtime's own FP16 KV baseline, and
openness:

| Property | MLX Air 4-bit Hybrid KV | Fermion-KV Balanced | Fermion-KV Compact |
| --- | --- | --- | --- |
| Implementation | Open source (Metal + MLX) | Closed (`fermion-research`) | Closed (`fermion-research`) |
| 131K KV cache memory | **1.125 GiB (1.21 GB)** global + ~0.16 GiB FP16 sliding ≈ **1.37 GB** active (vs 4.16 GiB FP16) | **1.01 GB** (~6.5 GB total RAM incl. 4.8 GB weights) | **0.85 GB** (~6.3 GB total RAM incl. 4.8 GB weights) |
| Decode speedup vs FP16 KV (no drafter) | **1.15×** at 58K (official HTTP/SSE), **1.30×** at 120K (direct); **2.5–2.7×** attention kernel | Up to **1.35×** (published) | Not published separately |
| Prefill speedup vs FP16 KV | **~1.01×** (flat; matmul-compute-bound) | Up to **1.85×** (published) | Not published separately |
| Speculative decoding parity | Exact token parity with plain 4-bit (`Neutrino-2-Draft` and Inkling-2 drafter) | Supported (`Neutrino-2-Draft`) | Supported |
| 60K recall verification | 40/40 forced recall across 4 seeds (0.0001–0.0010 nats) | Reports strong NIAH recall | Reports precise 131K NIAH |

Two gaps remain visible against Fermion-KV:

1. **~200–350 MB at 131K**: MLX Air keeps the 40 sliding-window visits in FP16
   (~160 MiB) and stores one float16 scale per 32 elements (0.5 bits/element of
   scale overhead). Moving to per-128 scales or a 3-bit compact mode would close
   that memory gap toward Fermion-KV Compact's 0.85 GB.
2. **Prefill speed**: Our 4-bit cache does not speed up 58K prefill (~183 s vs
   ~185 s), because prefill in MLX Air is dominated by packed-weight matmuls and
   dense flash attention over all tokens rather than KV memory bandwidth.

### Reproduction and validation

```bash
mlx-air bench run --suite long_context
bash mlx-host-validation/scripts/native_packed_checkpoints.sh \
  --checkpoint FermionResearch/Neutrino-2 \
  --drafter FermionResearch/Neutrino-2-Draft --kv-bits 4
bash mlx-host-validation/scripts/native_packed_checkpoints.sh \
  --checkpoint shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB --kv-bits 4
```

Host validation passed on `FermionResearch/Neutrino-2` (4-bit `step_shapes_mean_kl = 0.007556`, `speculation_ok = 1`, `2.32` tokens per speculative step; 16-bit `0.007349`) and on `Inkling-2-Mini-LookAtMyQuant-5.4GB` (4-bit `step_shapes_mean_kl = 0.001640`, `argmax_agreement = 1.0000`, `speculation_ok = 1`).

## Next Steps

1. **Reduce short-prompt staging overhead (+0.56 ms at ~104 tokens).** Replacing
   the two MLX slice assignments per layer with a fused in-place quantize-and-
   write path (once MLX exposes buffer donation for custom kernels) would remove
   the 2% short-context regression.
2. **Eliminate the K-pass ALU gap (162 GB/s vs 230 GB/s).** The hybrid kernel
   now runs near 166 GB/s at 120K; fusing nibble unpacking or revisiting a
   low-register 128-bit K layout without `simd_sum` could push 60K attention
   from 3.41 ms toward the 2.2 ms DRAM ceiling.
3. **Optional 3-bit compact mode for 16 GB Macs.** Matching Fermion-KV Compact's
   0.85 GB at 131K would let Neutrino-2 serve full 131K contexts comfortably on
   16 GB Apple Silicon machines.
4. **Windowed-pool sizing for single-request long contexts.**
   `WindowedPagedKVCacheBackend._window_pages` still reserves up to half of
   `MLX_RUNTIME_KV_CACHE_BYTES` for concurrent sliding windows (2.25 GiB out of
   4.50 GiB), even when `max_active_requests = 1`. Bounding the windowed pool by
   `max_active_requests` would cut the required 60K KV budget from 4.50 GiB to
   under 1.0 GiB in 4-bit.
