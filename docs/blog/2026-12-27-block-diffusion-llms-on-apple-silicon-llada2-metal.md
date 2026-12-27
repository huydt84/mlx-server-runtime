---
layout: post
title: "Block-Diffusion LLMs on Apple Silicon: Caching a Block That Keeps Changing"
author: "MLX Air"
date: 2026-12-27
tags: [apple-silicon, mlx, metal, diffusion, llada, moe, kv-cache, kernels, scheduling]
excerpt: "LLaDA2.1-mini writes 32 tokens at a time but spent about 135 ms on each pass over the whole sequence. In-place KV pages for the active block and one read per distinct expert brought a pass to about 31 ms."
---

## Introduction

LLaDA2.1-mini does not write one token at a time. It starts from a block of 32
masked tokens, fills in the ones it is sure of, and repeats until a pass changes
nothing. Producing up to 32 tokens in a few passes should be fast.

Our first version, a direct port of the published loop, was not. A single request
for 256 tokens took 7.7 s, and four concurrent requests together
produced 38.0 tokens/s. In our harness each pass took about **135 ms**.

The published loop runs the whole sequence through the model on every pass: the
prompt, every finished block, and the active block. Nothing is cached, because
the active block keeps changing.

We wanted to know three things:

1. What can be cached when the newest 32 tokens are rewritten on every pass?
2. What limits a pass once the rest is cached?
3. Can several requests share a pass?

## Benchmark and Profiling Setup

All numbers come from a 24 GB M4 Pro running `mlx-community/LLaDA2.1-mini-4bit`.

The before/after comparison uses `mlx-air bench run --suite block_diffusion`,
which sends streaming requests to the public HTTP endpoint with profiling off.
Both builds use the same configuration file and prompts.

| Workload | Load | Primary metric |
| --- | --- | --- |
| `diffusion_code_c1` | One request at a time, 256 output tokens, 8 requests per trial | End-to-end latency |
| `diffusion_batch_c4` | Four requests at a time, 128 output tokens, 24 requests per trial | Aggregate output throughput |

Each runs in the model's two published settings. `speed` accepts a masked token at
a confidence of 0.5 and may edit any token. `quality` needs 0.7 to accept and 0.5
to edit.

### Why we count passes

Tokens per second is a poor way to compare kernels for this model. Its 4-bit
expert weights make the scores depend slightly on tensor shapes, and a changed
decision changes how many passes the block needs. One kernel change took one
prompt from 60 passes to 28. Another prompt went from 28 to 42.

We therefore judge kernels by **milliseconds per pass** in a harness, and use the
benchmark for what a user sees. The kernel tables below are diagnostic and are
not part of the benchmark.

The same effect made our first benchmark runs of the four-request workload
unstable. When requests arrive a little earlier or later, different blocks share a
pass and the text changes. With 8 requests per trial, throughput varied by 5.4%
and 5.2%, above our 5% limit, although trials that produced the same text agreed
within about 1%. We raised it to 24 requests per trial and measured both builds
again.

## Runtime Improvements

### Sharing passes, and showing only finished blocks

The scheduler runs one pass per tick over the active blocks of all running
requests. Between passes it processes prompts in chunks: 256 tokens while other
blocks wait, more when nothing else runs.

Any pass may rewrite any token of the active block, so nothing is sent to the
client until the block is final. A stream therefore delivers up to 32 tokens at
once. In the validation run the first text arrived after 0.07 s and the last after
0.61 s.

### Queueing a pass before reading the last one

The server has to read a block's tokens to know whether it is finished, and the
GPU sat idle during that read. But if a block still has masks when a pass starts,
that pass always decides at least one token, so another pass must follow. We now
queue that next pass before reading the tokens. In a synthetic loop this took a
pass from 33.5 ms to 32.0 ms.

## Cache / Kernel Improvements

### Pages that the active block writes in place

Finished blocks never change, so their keys and values can be cached. The
question is what to do with the active block, whose keys and values change on
every pass.

We made a cache page hold exactly one block of 32 tokens. A request owns the page
of its active block and every pass overwrites it. The pass that ends a block is
the one that changes nothing, so by definition the page already holds the keys
and values of the final tokens. Finishing a block therefore costs no extra pass
and no copy: the page is published to the prefix cache as it is.

The prefix cache can only match whole blocks. A token sees the later tokens of
its own block, so half a block from another request is not valid.

### One read per expert instead of one per token

With the cache in place, a pass took 43.4 ms in our harness with a fully masked
block. Evaluating each part of the model separately gave:

| Part of one pass | Time |
| --- | ---: |
| **Routed experts, 19 layers** | **28.1 ms** |
| Output projection | 3.95 ms |
| Shared experts | 1.68 ms |
| Routers | 1.37 ms |
| Token decisions | 0.67 ms |
| Attention, norms, and the rest | about 7 ms |

LLaDA2.1-mini has 256 experts per layer and sends every token to 8 of them, so a
block makes 256 token-expert pairs. MLX sorts the pairs and can group equal
experts, but only does so from four pairs per expert. We had one per expert on
average, so it read a whole expert layer for every pair: 7.6 GB per pass, which
takes 28 ms at this machine's 273 GB/s. That matches the measurement.

The pairs were not evenly spread, though. Each layer used only 29 to 115 distinct
experts. `grouped_experts.metal` sorts the pairs and reads each distinct expert
once. It took three attempts. Expert layers of one pass, lower is better:

| Version | Masked block | Half-filled block | Verdict |
| --- | ---: | ---: | --- |
| MLX `gather_qmm` | 26.2 ms | 26.5 ms | |
| Loop over the rows of an expert | 57 to 105 ms | | Rejected |
| 8×8 matrix tiles, 64 columns per SIMD group | 33 ms | 51 ms | Rejected |
| 8×8 matrix tiles, 32 columns | 16.1 ms | 23.1 ms | Improved below |
| **Tiles, plus vector arithmetic for 1 or 2 rows** | **13.6 ms** | **17.7 ms** | Shipped |

The first version was two to four times slower than MLX. Its loop bound depended
on how many rows shared the expert, and small arrays indexed by such a loop end up
in memory rather than in registers. Fixed 8×8 matrix products removed that. They
cost the same for one row as for eight, and most experts serve one or two rows, so
those cases got their own path with fixed row counts.

Longer steps do not need any of this. For a 1,024-token prefill chunk the kernel
is slower than MLX, 573 ms against 411 ms, so it only runs below eight pairs per
expert.

### Attention that reads pages directly

Every pass gathered all of a request's pages into one array before calling MLX's
attention. `block_diffusion_attention.metal` follows the page table instead. One
layer, lower is better:

| Requests × cached tokens | Gather + MLX | Paged kernel |
| ---: | ---: | ---: |
| 1 × 256 | **43 µs** | 45 µs |
| 1 × 1,024 | 139 µs | **106 µs** |
| 1 × 4,096 | 533 µs | **355 µs** |
| 1 × 16,384 | 2,674 µs | **1,418 µs** |
| 4 × 1,024 | **293 µs** | 312 µs |
| 4 × 4,096 | 1,424 µs | **1,237 µs** |

This matters only for long prompts. A whole pass got 7% faster at 4,096 cached
tokens and 11% faster at 8,192, and did not change at 1,024 or fewer. The
benchmark below uses short prompts, so almost none of its gain comes from here.

### Pass time after each change

Twelve prompts, 256 output tokens each, one request at a time, lower is better:

| Build | Time per pass | Passes |
| --- | ---: | ---: |
| `040cfde` whole sequence, no cache (first 6 prompts) | 134.8 ms | 420 |
| `6373baf` cached pages | 42.4 ms | 666 |
| `49060a6` paged attention kernel | 41.9 ms | 723 |
| `025740e` grouped experts | 32.3 ms | 750 |
| `98d29be` queued pass | **31.0 ms** | 750 |

The number of passes rose from 666 to 750 along the way. This is the shape
sensitivity described above and goes both ways: one prompt went from 28 to 42
passes, another from 129 to 110. It hides part of the gain on these prompts, and
we do not claim the kernels change the pass count in either direction.

With four requests sharing passes, a pass went from 275.2 ms uncached to about
60 ms, for 2.0 to 2.4 active blocks per pass on average.

## Results

Same machine, same suite, same prompts, four trials per row. `040cfde` runs the
whole sequence on every pass; `98d29be` has everything described above. Lower
latency is better; higher throughput is better.

| Setting, load, and metric | Before (`040cfde`) | After (`98d29be`) | Change |
| --- | ---: | ---: | --- |
| `speed`, one request: **end-to-end latency** | 7,697 ms (CV 1.14%) | **1,969 ms** (CV 0.37%) | 74% lower, better |
| `speed`, one request: time to first token | 247 ms | **211 ms** | 15% lower, better |
| `speed`, one request: time per output token | 29.2 ms | **6.9 ms** | 76% lower, better |
| `quality`, one request: **end-to-end latency** | 8,286 ms (CV 0.56%) | **2,143 ms** (CV 0.17%) | 74% lower, better |
| `quality`, one request: time to first token | 321 ms | **169 ms** | 47% lower, better |
| `quality`, one request: time per output token | 31.2 ms | **7.7 ms** | 75% lower, better |
| `speed`, four requests: **output throughput** | 38.0 tokens/s (CV 0.65%) | **164.4 tokens/s** (CV 3.12%) | 4.3 times higher, better |
| `speed`, four requests: time to first token | 1,451 ms | **416 ms** | 71% lower, better |
| `quality`, four requests: **output throughput** | 33.3 tokens/s (CV 0.60%) | **147.7 tokens/s** (CV 1.63%) | 4.4 times higher, better |
| `quality`, four requests: time to first token | 1,638 ms | **491 ms** | 70% lower, better |

These numbers include changes in the number of passes. Milliseconds per pass, in the
section above, isolate the work we did. Serving four requests together gives
about 1.2 to 1.3 times the throughput of one, although the two workloads also differ
in output length. Passes are shared, but each distinct expert
still has to be read, and four blocks need more of them.

Results: [`block-diffusion-baseline-040cfde`](../../benchmarks/results/block-diffusion-baseline-040cfde/)
and [`block-diffusion-optimized-98d29be`](../../benchmarks/results/block-diffusion-optimized-98d29be/).

### Correctness

The two builds received identical prompts but returned the same text for only 24 of
256 requests. A 32-bit synthetic model matches the published loop token for token,
so the algorithm is the same. The 4-bit checkpoint is sensitive to shapes even in
the reference: in `mlx-vlm`'s own graph, one extra block that no token can see moved
scores by up to 5.12 and changed 54 of 1,820 best tokens.

`native_block_diffusion.sh` therefore asks a different question. For each finished
block, would a reference pass keep every token, except those whose lead is below
1.0? In both settings 380 of 380 tokens passed. This shows that finished blocks are
stable under the reference model. It does not measure answer quality, and we have
not run a quality benchmark.

The script also checks that a repeated 5,260-token prompt reuses 5,248 cached
tokens (2.46 s cold, 0.09 s warm) and that cancelling a request returns its pages.

### Reproduce

```bash
bash scripts/stage-mlx-air.sh --output-dir /tmp/mlx-air-diffusion
/tmp/mlx-air-diffusion/bin/mlx-air bench run --suite block_diffusion --output-dir /tmp/diffusion-results
bash mlx-host-validation/scripts/native_block_diffusion.sh
```

## Next Steps

1. **Fewer distinct experts per pass.** Reading experts is still the largest part of
   a pass. Whether tokens that are already decided can skip layers is untested.
2. **Answer quality.** A task benchmark would show whether the shape sensitivity of
   the 4-bit checkpoint matters to users.
3. **Gather for mid-size batches.** At four requests with 1,024 cached tokens, the
   paged attention kernel is 6% slower than gathering. It is a small loss, but a
   dispatch rule could avoid it.
