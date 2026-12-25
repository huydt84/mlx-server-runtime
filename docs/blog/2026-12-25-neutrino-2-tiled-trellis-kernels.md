---
layout: post
title: "Serving Neutrino-2 on Apple M4 Pro: Smaller Tables, Split Routing, and Two Optimizations That Changed the Output"
author: "MLX Air"
date: 2026-12-25
tags: [apple-silicon, mlx, metal, moe, trellis, quantization, inkling2, kernels]
excerpt: "Our first correct Neutrino-2 decoded at 32.39 ms per token, slower than the larger 5.4 GB pack of the same graph. How an 8 KB codebook, routing split over GPU cores, and a fused low-rank correction reached 27.12 ms with identical single-stream outputs, and why a faster kernel was rejected for changing them."
---

## Introduction

`FermionResearch/Neutrino-2` stores the Inkling-2-Mini graph in 4.84 GB. Our
first correct implementation decoded it at **32.39 ms per token** and needed
**10.10 s** to first token on a 3,750-token prompt. In a direct scheduler check
it was slower than the 5.4 GB pack of the same graph: 33.24 against 29.82 ms per
token, although it reads fewer bytes.

So bandwidth was not the first limit. This post asks where the time went, which
kernel changes removed it, and whether they kept the output.

Powered by Neutrino, Fermion Research. The weights are distributed under the
Fermion Community License.

## Benchmark and Profiling Setup

The verdict uses the `tiled_weights` suite of `benchmarks/config/default.toml`
through the public HTTP endpoint, with profiling disabled:

- **Machine**: Apple M4 Pro, 16 GPU cores, 24 GB, on AC power for both runs.
- **Baseline**: commit `2544729`. **Candidate**: commit `24f968a`. Each was
  built from a clean export with its own Python environment.
- **Configurations**: native-mlx `overlap` alone (`packed`) and with the
  Inkling-2-Mini drafter (`packed_drafter`).
- **Workloads**: 128-token decode, interactive streaming, cold prefill of about
  3,750 tokens, and four concurrent short requests; two rounds of two trials.

Kernel numbers below are diagnostic. They time chained launches of one module in
process and never enter the result tables.

At one token, the two expert banks of a layer visit took about 175 and 90 µs, and a
token makes 48 visits. Replacing parts of the trellis decode showed why: both
banks together took 262.6 µs, 160.5 µs without hashing, rotation, and signs, and
40.0 µs with constant weights. The kernel was limited by arithmetic.

## Runtime Improvements

### Prompts borrow the idle part of a step

Each expert is decoded once per prefill step, so larger chunks spread that cost
over more tokens. A 2,048-token prompt in a direct scheduler run took 5,672 ms
with chunks of 256 tokens, 5,035 ms with 512, and 4,707 ms with 1,024 (lower is
better). A larger default would also pause every decoding stream for a whole
chunk, about 2.4 s at 1,024 tokens instead of 0.7 s.

The memory plan already reserves a step of four prompts times 256 tokens, and a
lone prompt used a quarter of it. While no request decodes, the selected prompts
now split that full step ([ADR-0021](../adr/0021-idle-prefill-budget.md)): one
reads 1,024 tokens, two read 512 each, four read 256. Once a request decodes,
chunks return to 256.

- **Decoding streams are not paused longer.** With a 2,048-token prompt arriving
  beside a stream, its longest gap was 0.80 s before and after.
- **New arrivals can wait longer.** A request that arrives while a lone prompt is
  read waits for its current chunk.

## Cache / Kernel Improvements

### The smaller table won

Each trellis symbol hashes a 16-bit window into a 1024-row codebook, then
rotates the four values and flips signs. We tried to precompute that work:

| Codebook for short steps | Both expert banks |
|---|---:|
| 1024 int8 rows, work in the shader (baseline) | 262 µs |
| 64K int8 rows, everything precomputed (256 KB) | 329 µs |
| 64K half rows, everything precomputed (512 KB) | 651 µs |
| 4096 half rows, rotation precomputed (32 KB) | 210 µs |
| 1024 half rows, rotation in the shader (8 KB) | 182 µs |
| 1024 half rows, signs through `select` | 173 µs |

The first four rows are averages of two layers from an earlier session; the last
two come from a later one whose 4096-row control was 205 to 209 µs.

Storing halves removes the int8 conversion. Beyond that, a larger table cost
more than the instructions it saved. Threadgroup copies, 32-bit hashing, and
half-precision dot products gave nothing or were slower.

**Prefill wanted the opposite.** The 8 KB table made a 1,024-token prompt 2.2%
slower, 2,884 against 2,822 ms. `expand_book` therefore stores both forms: short
steps read the first 1024 rows, longer steps the 4096 rotated ones. That took
2,807 ms.

### Routing was one threadgroup's latency

Choosing 8 of 128 experts took about 45 µs per visit for 0.3 million
multiplications. One threadgroup computed all scores, and one thread sorted
them. Selecting with SIMD reductions inside that same threadgroup made it worse,
about 69 µs.

Two launches fixed it: `row_products` spreads the rows over GPU cores and reads
the float16 weights the checkpoint already stores, and `route_experts` selects
with `simd_max`. With a similar split, the measured cost fell from 47 µs to
between 0 and 13 µs. Experts and weights are bit-identical.

### Fusing the correction

Looped layers add a rank-32 product to the query and output projections. It ran
as separate launches. `TiledCorrection` adds it inside the bank's launch. Decode
fell from 27.5 to 26.0 ms per token in interleaved direct runs that still
included the column split below.

### Two changes that altered the output

A full benchmark of the first candidate looked better than the final one: 26.36
ms per token, partly measured on battery power. It failed the parity check, with 2 of 16 decode outputs equal to
the baseline's. Replaying recorded activations through both versions found sums
taken in a different order:

- **Column split.** Up to four SIMD groups shared a tile and added partial sums.
  This changed results by about 1e-7, and greedy decoding amplified it into
  different text. It was 0.9 ms per token faster (26.1 against 27.0 ms), and we
  rejected it.
- **Correction.** Its first fused form summed in another order, and its gate for
  long steps used a different expression. Both now follow the original
  arithmetic, at no measurable cost.

Our earlier checks missed this because they compared each change with the
previous commit instead of the baseline.

## Results

### Kernels

Mean over four trials. Lower latency is better.

| Configuration | Workload, metric | Baseline `2544729` | Candidate `24f968a` | Change |
|---|---|---:|---:|---|
| `packed` | `decode_128_c1`, TPOT | 32.39 ms | 27.12 ms | 16.3% lower, better |
| `packed` | `interactive_stream_c1`, TTFT | 418.4 ms | 372.3 ms | 11.0% lower, better |
| `packed` | `cold_prefill_2k_c1`, TTFT | 10,098 ms | 9,525 ms | 5.7% lower, better |
| `packed_drafter` | `decode_128_c1`, TPOT | 27.94 ms | 23.58 ms | 15.6% lower, better |
| `packed_drafter` | `interactive_stream_c1`, TTFT | 426.8 ms | 373.5 ms | 12.5% lower, better |
| `packed_drafter` | `cold_prefill_2k_c1`, TTFT | 10,286 ms | 9,595 ms | 6.7% lower, better |

On `decode_128_c1`, output throughput rose from 27.71 to 32.90 tokens/s without
the drafter and from 31.54 to 37.19 tokens/s with it (higher is better).

**Parity**: all 112 single-stream requests had equal prompts and equal outputs.

**No conclusion for concurrency.** `steady_short_c4` measured 42.41 and 46.07
tokens/s without the drafter, and 39.03 and 45.52 with it, but the candidate
varied by 5.4% and 5.2%, above the 5% limit. Its outputs also depend on how
requests are batched: 16 of 32 prompts gave more than one output within the
baseline itself, so parity cannot be judged there.

### Shared prefill step

This is a separate comparison: baseline `98803db`, candidate `5a82e61`, both on
AC power with no other GPU job. The 5.4 GB Inkling-2-Mini pack ran the
`packed_prefill` suite, six trials per row. TTFT on `cold_prefill_2k_c1`, about
3,750 tokens (lower is better):

| Model, configuration | Baseline | Candidate | Change | Equal outputs |
|---|---:|---:|---|---:|
| Neutrino-2, `packed` | 9,663 ms | 8,582 ms | 11.2% lower, better | 4 of 16 |
| Neutrino-2, `packed_drafter` | 9,850 ms | 8,618 ms | 12.5% lower, better | 4 of 16 |
| Inkling-2-Mini 5.4 GB, `packed` | 8,015 ms | 7,408 ms | 7.6% lower, better | 24 of 24 |

**This change does not keep Neutrino-2's long-prompt text.** Chunk boundaries
change rounding, and expert routing can flip on near-ties. Mean negative
log-likelihood over three 1,024-token texts was 1.3206 nats with 256-token
chunks, 1.3203 with 128, and 1.3193 with 1,024, so we accepted a different text
of equal quality. The kernel changes above were held to exact parity because
there a difference could have hidden a bug.

Prompts shorter than one chunk are unaffected: all 140 outputs of the decode and
interactive workloads were equal. Their primary metrics moved by at most 3.0%,
except decode with the drafter, 24.90 to 23.47 ms per token. No code on that path
changed and its baseline varied by 4.2%, so we claim nothing from it. The same
holds for `steady_short_c4`, whose baseline varied by 6.1% to 7.2%, above the 5%
limit.

Raw results, kernels: [baseline](../../benchmarks/results/tiled-weights-2544729/report.md),
[candidate](../../benchmarks/results/tiled-weights-24f968a/report.md). Shared
step, Neutrino-2: [baseline](../../benchmarks/results/tiled-weights-98803db/report.md),
[candidate](../../benchmarks/results/tiled-weights-5a82e61/report.md); 5.4 GB pack:
[baseline](../../benchmarks/results/packed-prefill-98803db/report.md),
[candidate](../../benchmarks/results/packed-prefill-5a82e61/report.md).

```bash
mlx-air bench run --suite tiled_weights
mlx-air bench run --suite packed_prefill
bash mlx-host-validation/scripts/native_packed_checkpoints.sh --checkpoint FermionResearch/Neutrino-2
```

The host validation passed on the candidate for Neutrino-2 and for the 5.4 GB
Inkling-2-Mini pack, which shares the routing change.

## Next Steps

1. **Prefill.** A 2,048-token chunk took 4,573 ms against 4,707 ms, so the next
   gain has to come from the expert kernel rather than from larger chunks.
2. **Expert banks.** They are still the largest part of a short step.
3. **Concurrency.** `steady_short_c4` needs more trials before it can support a
   claim.
