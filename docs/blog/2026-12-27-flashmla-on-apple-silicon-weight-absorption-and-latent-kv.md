---
layout: post
title: "FlashMLA on Apple Silicon: Weight Absorption, a Latent KV Pool, and a Pool Copied on Every Step"
author: "MLX Air"
date: 2026-12-27
tags: [apple-silicon, mlx, metal, mla, deepseek, kv-cache, kernels, long-context]
excerpt: "How storing DeepSeek's compressed attention vectors halved time per output token at 16K context from 30.1 ms to 15.3–15.8 ms, why the first correct version copied its whole KV pool on every step, and how a Flash MLA prefill kernel with sliced latent expansion cut 16K time to first token from 33.1 s to 28.3 s while restoring the default 20% free-memory guard."
---

## Introduction

DeepSeek-Coder-V2-Lite is a small mixture-of-experts model that should decode
quickly on a Mac. Served through our ordinary paged KV cache at 16K tokens of
context, it took **30.1 ms per token**, and four concurrent 8K sessions took
**86.7 ms per token** each. The KV pool alone needed 5.2 GiB, which left macOS
with 19% to 20% of memory free. One benchmark trial only ran after we lowered
the memory guard.

The model was designed to avoid this. Its Multi-Head Latent Attention (MLA)
compresses each token to 576 numbers per layer. We were expanding those numbers
into keys and values for 16 heads and storing the result: 331,776 bytes per
token instead of 31,104.

We wanted to know three things:

1. When is it faster to attend to the compressed vectors directly?
2. Can one Metal kernel read a compressed page once and use it for every head?
3. What limits decoding after that?

The third question had an answer we did not expect. The first version of the
latent cache was correct and fast in a test harness, and still copied the whole
KV pool on every step in the real server.

## Benchmark and Profiling Setup

All numbers come from a 24 GB M4 Pro running
`mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx`.

The before/after comparison uses `mlx-air bench run --suite mla`, which sends
streaming requests to the public HTTP endpoint with profiling off:

| Workload | Load | Primary metric |
| --- | --- | --- |
| `mla_long_context_16k_c1` | One cold request, about 16,270 prompt tokens, up to 128 output tokens | Time per output token (TPOT) |
| `mla_long_context_32k_c4` | Four requests at once, about 8K tokens each, sharing a 5,984-token cached prefix | Aggregate output throughput |

Both versions get the same 5.2 GiB pool, the size the expanded cache needs.

Two diagnostic tools are kept apart from those results. A single-layer
microbenchmark times attention alone. A synchronous harness runs the full model
one step at a time without the server and compares tokens with `mlx-lm`.

## Runtime Improvements

### The pool that was copied on every step

The first attempts to benchmark the finished kernel failed. The benchmark
stopped itself during warmup: free memory had fallen to 8% and macOS was
swapping. We first blamed other applications. Closing them did not help.

Sampling memory once a second showed that the server settled at 23% free after
loading and then lost about 4 GB as soon as it processed a prompt.

The server overlaps steps: it builds step N+1 while the GPU runs step N. MLX can
write new keys into the existing pool in place only when nothing else refers to
that pool. Our ordinary cache drops its references when a step commits. The new
latent cache kept them until the step had finished, so step N+1 always found the
pool shared and copied it, all 5.2 GiB, layer by layer.

The harness never showed this because it finished each step before starting the
next. Exact token parity did not show it either, since a copy produces the same
tokens. The fix is one method, `MlaBatchReservation.release_staged`, and a test
that fails if appending a token after an unfinished step raises peak memory by
half a pool.

### A dispatch rule that made prompts slower

Attending to compressed vectors makes each score 576 numbers wide instead of 192.
That is cheaper for a few new tokens over a long cache and dearer for a large
prompt chunk. Time for one attention layer with 4,096 cached tokens, lower is
better:

| New tokens | Compressed | Expanded |
| ---: | ---: | ---: |
| 1 | **0.317 ms** | 4.179 ms |
| 16 | **0.827 ms** | 4.763 ms |
| 64 | **2.205 ms** | 4.859 ms |
| 256 | 7.831 ms | **7.162 ms** |
| 1,024 | 37.495 ms | **16.638 ms** |

Our first rule compared new tokens with total length and used the compressed form
whenever the total was at least four times larger. It picked the compressed form
for 1,024-token chunks of an 8K prompt, and time to first token rose from 10.70 s
to 14.84 s. We rejected it. The rule we ship looks only at the number of new
tokens: below 128, use the compressed form.

### Four small prompt chunks cost more than one large one

With both fixes in place, a full benchmark run showed faster decoding but slower
prompts: time to first token at 16K was 40.9 s, against 33.1 s before the latent
cache. Four concurrent requests produced 21.7 tokens/s, slightly fewer than the
22.7 tokens/s we started from.

Every prompt step expands all of the cached vectors again. Our scheduler gave
four prompts 256 tokens each per step, and a lone prompt also advanced 256 tokens
at a time. Each token of progress therefore paid for the expansion four times
over. MLA models now process one prompt per step: 1,024 tokens while nothing is
decoding, 512 otherwise. In a separate
in-process run with a 3 GiB pool, four requests sharing a prefix gave:

| Prompts per step × tokens each (alone / while decoding) | Output throughput | Mean time to first token |
| --- | ---: | ---: |
| 4 × 256 / 4 × 256 | 26.7 tokens/s | 15.8 s |
| 1 × 1,024 / 1 × 256 | 25.9 tokens/s | 9.9 s |
| **1 × 1,024 / 1 × 512** | **29.2 tokens/s** | **8.7 s** |

## Cache / Kernel Improvements

### One vector per token

The latent pool stores 576 numbers per token and layer: 512 that yield the
content part of keys and all of the values, and 64 for the rotary part of the
key. The values are the first 512 columns of the keys, so nothing is stored
twice. That is 31,104 bytes per token over 27 layers, 10.67 times less than
before. Pages are still shared between requests and reused by the prefix cache.

The matrices that expand a compressed vector are dequantized once at startup and
take 108 MiB. During decoding the key half is applied to the query and the value
half to the result, so the cache is never expanded.

### Reading each page once for 16 heads

With absorption alone, decoding at 8K still took 26.90 ms per token in the
harness. Every layer first gathered its pages into one contiguous array, 243 MiB
of copying per token.

The new kernel, `paged_mla_decode.metal`, reads pages through the block table. In
MLA all heads attend to the same vectors, so one threadgroup can serve 16 heads
from a single read. The layout we use for ordinary attention does not fit: each of
8 SIMD groups would hold a full output for 16 heads of width 512, or 256 KiB, and
Apple GPUs offer 32 KiB of threadgroup memory. Instead, the 8 SIMD groups score 64
keys together as 8×8 matrix products, share one softmax, and then each computes 64
of the 512 output columns. That takes 22.2 KiB.

One attention layer, paged kernel against gathering and calling MLX's attention,
lower is better:

| Cached tokens | Paged kernel | Gather + MLX |
| ---: | ---: | ---: |
| 1,000 | **0.250 ms** | 0.394 ms |
| 4,097 | 0.386 ms | **0.359 ms** |
| 8,193 | **0.236 ms** | 0.409 ms |
| 16,385 | **0.309 ms** | 0.715 ms |
| 32,001 | **0.462 ms** | 1.164 ms |
| 4 requests × 8,193 | **0.499 ms** | 2.195 ms |

At 4,097 tokens the kernel loses by 0.03 ms. We kept it there because switching
methods around one length is not worth a second code path.

In the harness, a decode step at 8K fell from 18.23 ms to 12.90 ms, and at 16K
from 24.97 ms to 15.85 ms.

### What we left alone on decode

With decode attention this cheap, the experts dominate: 6.2 ms to 6.3 ms of a
single-token step, most of it reading expert weights from memory. We tried three
changes and kept none:

| Change | Expert time, 1 token | Verdict |
| --- | ---: | --- |
| Current code | 6.2–6.3 ms | |
| Compile the router | 6.16–6.19 ms | At most about 2%, rejected |
| Weighted sum as a matrix product | 6.15–6.23 ms | At most about 2%, rejected |
| Sort experts for one token | 6.77–6.82 ms | About 8% slower, rejected |

We also switched `paged_mla_decode.py` from hardcoded `float16` MMA tiles to
matching `bfloat16` when the pool or query is `bfloat16`, eliminating silent
overflow above 65,504 on `bfloat16` checkpoints without changing the `float16`
DeepSeek-Coder-V2-Lite path.

### Flash MLA prefill and sliced latent expansion

After `d80b7a0`, prompt processing was the remaining bottleneck and memory spike:
16K TTFT took 30.98 s, the 31,055-token recall check took 86.0 s, and peak
temporary memory forced us to lower the benchmark free-memory guard from 20% to
15%.

Profiling a single layer at the final chunk of a 16K prompt (`Q=1024, K=16384`)
showed why: MLX's fused Steel FlashAttention supports `d_qk = d_v <= 128`
(136 MB peak at `128/128`), so MLA's asymmetric `d_qk = 192, d_v = 128` fell
back to materializing the full `(1, 16, 1024, 16384)` score matrix — spiking
peak memory from 136 MB to 720 MB per call and taking 39.86 ms (4.2 TFLOP/s).
On top of that, every chunk re-expanded all cached latents through 4-bit
`kv_b_proj` (13.16 ms) and copied `k_nope || broadcast(k_pe)` into a contiguous
192-wide key buffer.

`flash_mla_prefill.metal` and `flash_mla_prefill.py` fix both problems:

- **Fused FlashAttention for `d_qk = 192, d_v = 128`:** Streams `K_nope` and `V`
  in 32-token blocks through threadgroup memory with 16-byte `uint4` loads,
  reads the shared single-head `K_pe` directly without broadcasting, keeps
  `Q_nope` in threadgroup memory and the 8-tile `Q_pe` in registers, and reduces
  online softmax inside each simdgroup with two `simd_shuffle_xor` instructions.
- **Sliced FP16 expansion (`k_slice = 4096`):** Expands cached latents in
  4,096-token slices using the already-resident FP16 `W_UK` and `W_UV` matrices
  (zero extra weight memory) and merges slices in `float32` via `logaddexp`,
  bounding temporary expansion buffers at 32 MiB regardless of prompt length.
- **Larger idle prefill chunks (`2,048` tokens):** With the score-matrix spike
  gone, idle single-prompt prefill can safely double from 1,024 to 2,048 tokens
  per step, halving how many times cached latents and MoE weights are re-read.

Single-layer diagnostic microbenchmarks (`float16`, `H = 16`, causal, lower
latency and peak memory are better):

| Variant (`Q × K`) | Time | Peak memory | Verdict |
| --- | ---: | ---: | --- |
| MLX SDPA (`1024 × 16384`, unfused fallback) | 40.28 ms | 782 MB | Baseline |
| Flash MLA, `Q` in registers (`BQ=32, BK=32`) | 59.60 ms | 152 MB | Register spill, rejected |
| Flash MLA, `Q` in registers (`BQ=64, SG=4`) | 227.97 ms | 152 MB | Severe spill (0.73 TFLOP/s), rejected |
| Flash MLA, zero-barrier L1-direct `K/V` (`BQ=64, BK=32`) | 48.49 ms | 152 MB | Slower than SMEM staging, rejected |
| Flash MLA, `Q_nope` in SMEM (`BQ=64, BK=64`) | 41.43 ms | 152 MB | Slower than `BK=32`, rejected |
| **Flash MLA (`BQ=64, BK=32, PAD=8`, `K_pe` direct)** | **37.63 ms** | **152 MB (-630 MB)** | **Shipped (4.42 TFLOP/s)** |
| MLX SDPA (`2048 × 16384`) vs **shipped Flash MLA** | 80.52 ms → **72.10 ms** | 1,330 MB → **174 MB (-1,156 MB)** | **1.12× faster** |
| MLX SDPA (`1024 × 32768`) vs **shipped Flash MLA** | 81.43 ms → **76.71 ms** | 1,544 MB → **282 MB (-1,262 MB)** | **1.06× faster** |

In a full 27-layer 16K prefill harness, peak memory dropped from 11.95 GiB to
11.18 GiB at 1,024-token chunks (32.09 s → 28.14 s) and reached 26.41 s at
11.69 GiB peak with 2,048-token chunks.

## Results

Same machine, same suite, same prompts, 5.2 GiB pool, four trials per workload.
Lower latency is better; higher throughput is better.

| Workload and metric | Baseline (`535b90a`) | Latent decode (`d80b7a0`) | Flash MLA prefill (`c55fc68`) | `c55fc68` vs `535b90a` |
| --- | ---: | ---: | ---: | --- |
| Free-memory host guard | 15% (trial 8 lowered) | 15% (trials 5–8 lowered) | **20% (default)** | Restored default |
| 16K, one request: **time per output token** | 30.128 ms (CV 1.40%) | **15.325 ms** (CV 3.01%) | 15.750 ms (CV 3.69%) | 48% lower, better |
| 16K, one request: time to first token | 33,085 ms | 30,976 ms (CV 0.77%) | **28,346 ms** (CV 0.22%) | 14% lower, better |
| 16K, one request: end-to-end latency | 35,583 ms | 32,458 ms (CV 2.06%) | **29,948 ms** (CV 1.41%) | 16% lower, better |
| 4 × 8K: **output throughput** | 22.711 tokens/s (CV 5.34%) | 26.217 tokens/s (CV 1.43%) | **27.165 tokens/s** (CV 0.81%) | 20% higher, better |
| 4 × 8K: time per output token | 86.734 ms | 74.859 ms (CV 1.88%) | **73.470 ms** (CV 0.88%) | 15% lower, better |
| 4 × 8K: time to first token | 10,711 ms | 9,652 ms (CV 1.64%) | **9,318 ms** (CV 1.46%) | 13% lower, better |
| 4 × 8K: end-to-end latency | 21,314 ms | 18,983 ms (CV 1.36%) | **18,624 ms** (CV 0.85%) | 13% lower, better |

KV memory per token fell from 331,776 to 31,104 bytes. Compared directly with
`d80b7a0`, `c55fc68` lowered 16K TTFT by 2,630 ms (-8.5%, better), lowered 16K
end-to-end latency by 2,510 ms (-7.7%, better), raised 4 × 8K aggregate output
throughput by 0.948 tokens/s (+3.6%, better), and raised post-trial host free
memory from 22%–24% to 24%–27%. The 0.425 ms difference in 16K single-stream
TPOT (15.750 ms vs 15.325 ms) is within run-to-run variation (CV 3.69% vs 3.01%).

Caveats. The throughput row of the baseline (`535b90a`) varied by 5.34%, just
above our 5% limit, so read gains against `535b90a` on that row as approximate.
While `535b90a` and `d80b7a0` required lowering the free-memory guard from 20%
to 15% on later trials, all eight kept trials of `c55fc68` completed under the
default 20% guard with 0.0 MiB swap I/O (a single round-2 server-restart warmup
hit a transient macOS swap spike and was resumed once idle with unchanged
default limits). Because the pool is fixed at 5.2 GiB for comparability, these
runs do not show the memory a smaller latent pool would save.

Results: [`mla-baseline-535b90a`](../../benchmarks/results/mla-baseline-535b90a/),
[`mla-optimized-57766c2`](../../benchmarks/results/mla-optimized-57766c2/) (before
the prompt schedule changed),
[`mla-optimized-d80b7a0`](../../benchmarks/results/mla-optimized-d80b7a0/) (latent
decode + 1,024-token prefill), and
[`mla-optimized-c55fc68`](../../benchmarks/results/mla-optimized-c55fc68/) (Flash
MLA prefill + sliced FP16 expansion + 2,048-token idle prefill).

### Correctness

The new build does not reproduce the baseline's text byte for byte. Prompts were
identical in both runs, but only 3 of 20 outputs were. We wanted to know whether
the new cache was wrong or only rounded differently, so we took `mlx-lm` as the
reference and counted how many of its greedy tokens each configuration reproduced
before first differing. This covers three of the 8K benchmark prompts, 346 tokens
in all:

| | 256-token prompt chunks | 1,024-token prompt chunks |
| --- | ---: | ---: |
| Compressed attention off | 185 of 346 | 346 of 346 |
| Compressed attention on | 205 of 346 | 268 of 346 |

Prompt chunk length matters more than the new attention. The baseline used
256-token chunks and already departed from `mlx-lm`. With 1,024-token chunks and
compressed attention off, all tokens match, so the latent cache itself loses
nothing. Compressed attention adds a little rounding: at the shipped chunk length
it caused one difference among these prompts, where `mlx-lm`'s two best scores
were 0.0625 apart. The 16K prompt also differed once, at an exact tie. With
256-token chunks some differences came at larger gaps, up to 0.47, so chunk length
is not just a matter of ties.

`native_mla.sh` turns this into a check. It compares greedy output with `mlx-lm`
and accepts a difference only where the two best scores are within 0.0625.
On `d80b7a0` all 288 compared tokens matched; on `c55fc68` (with 2,048-token
idle prefill chunks and Flash MLA prefill) 252 of 288 tokens matched before
diverging only at `mlx-lm` score margins of 0.0312 (well within 0.0625). The
same 8K prompt answered from the prefix cache matched 42 of 48 and differed at
the same margin of 0.0312. We had first required the cached and uncached answers
to be identical, which is stricter than the model allows: in `mlx-lm` itself,
processing the last prompt token separately moves some scores by up to 0.77.

The script also checks that a repeated prompt reuses 8,176 cached tokens, that
cancelling a request returns its pages, and that a fact is recalled from a
31,055-token prompt. That prompt used 972 MiB of a 1.5 GiB pool and fell from
122 s (256-token chunks) to 86.0 s (`d80b7a0`) to **79.2 s** (`c55fc68`).

### Reproduce

```bash
bash scripts/stage-mlx-air.sh --output-dir /tmp/mlx-air-mla
/tmp/mlx-air-mla/bin/mlx-air bench run --suite mla --output-dir /tmp/mla-results
bash mlx-host-validation/scripts/native_mla.sh
```

## Next Steps

1. **Eliminating cached latent re-expansion across prefill chunks.** Sliced
   FP16 expansion and `flash_mla_prefill.metal` removed the score-matrix memory
   spike and brought 16K TTFT down to 28.3 s (and 31K recall to 79.2 s), but
   each chunk still re-expands earlier chunks' latents. On prompts longer than
   16K, either expanding directly from paged latents inside the Flash kernel or
   trading small temporary K/V buffers against chunk size could cut remaining
   prefill work further.
2. **MoE prefill throughput.** At 2,048-token chunks, the 26 MoE layers take
   roughly half of total 16K prefill time.
3. **Larger models.** DeepSeek-V3 has 128 heads. Both `paged_mla_decode.metal`
   and `flash_mla_prefill.metal` support them and `bfloat16` MMA tiles and are
   tested on synthetic tensors, but no such checkpoint fits this machine.
