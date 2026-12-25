---
layout: post
title: "Drafting for Neutrino-2 with Its Own Head: Recovering the Graph and Knowing When to Stop"
author: "MLX Air"
date: 2026-12-25
tags: [apple-silicon, mlx, speculative-decoding, eagle, quantization, inkling2]
excerpt: "Neutrino-2's published draft head comes without a description of its graph. How prediction loss on recorded states recovered it, why it drafts three tokens at a time, and how it took decode to 22.42 ms per token, against 23.49 ms with a third-party drafter and 26.68 ms without one."
---

## Introduction

A verified token costs Neutrino-2 much less than a separate step, so a drafter
that guesses well makes decoding faster. MLX Air already used a third-party
drafter made for the base model. It took decode from **26.68 to 23.49 ms per
token** and proposes seven tokens in one pass of about 4 ms.

Fermion Research publishes a head trained for Neutrino-2 itself. This post
covers how we found out what it computes, what limited its speed, and whether it
beats the other drafter.

Powered by Neutrino, Fermion Research. The weights are distributed under the
Fermion Community License.

## Benchmark and Profiling Setup

The verdict uses the `tiled_weights` suite of `benchmarks/config/default.toml`
through the public HTTP endpoint, with profiling disabled:

- **Machine**: Apple M4 Pro, 16 GPU cores, 24 GB, on AC power.
- **Version**: commit `a3a99d1` for all three configurations, in one run.
- **Configurations**: native-mlx `overlap` without a drafter (`packed`), with
  the Inkling-2-Mini drafter (`packed_drafter`), and with the Neutrino-2 draft
  head (`packed_draft_head`).
- **Workloads**: two rounds of two trials each.

Numbers for single design choices are diagnostic. They come from direct
scheduler runs over four prompts of up to 128 tokens and never enter the result
tables.

## Recovering the graph

The container names its tensors but not how they combine. We recorded
Neutrino-2's hidden states over eight replies and scored candidate graphs by how
well they predicted the tokens it chose.

That loss separated choices that acceptance counts could not. An early candidate
predicted 57% of first tokens at 1.72 nats, and moving positions by one seemed to
help. The real mistake was in our prototype: rotary embedding paired neighboring
columns instead of the two halves. Fixing it gave 73% at 0.75 nats.
[ADR-0022](../adr/0022-neutrino-2-draft-head.md) lists the alternatives and their
losses.

## Runtime Improvements

The head proposes one token after another at about 1.4 ms each. Computing all
seven proposals took 9.9 ms, and on a story prompt only about 0.6 of them were
worth verifying per step.

MLX computes only what is evaluated, so `Speculator.propose` now evaluates
proposals in groups and stops after a group that ends in a token not worth
verifying:

| Proposals per group | Mean TPOT, four prompts |
|---|---:|
| 7 (always all) | 19.30 ms |
| 1 | 19.14 ms |
| 2 | 18.36 ms |
| 3 | 17.73 ms |

Lower is better. Small groups also stopped drafts that would have been accepted:
on a code prompt, groups of one kept 3.26 tokens per step and groups of three
5.08.

The head stores a small network that predicts acceptance, with three unnamed
inputs. Its best reading had a log loss of 0.322, against 0.268 for the proposed
token's own probability, so we left it out.

## Cache / Kernel Improvements

No kernel was added. The head's matrices use the 4-bit tiles that Neutrino-2's
attention uses, and its vocabulary is the first two tiers of the target's output
head, so proposals are scored with rows that are already in memory. The head adds
129 MiB of active memory, against 212 MiB for the other drafter.

## Results

Mean over four trials. Lower latency and higher throughput are better.

| Workload, metric | No drafter | Inkling-2-Mini drafter | Draft head |
|---|---:|---:|---:|
| `decode_128_c1`, TPOT | 26.68 ms | 23.49 ms | 22.42 ms |
| `decode_128_c1`, throughput | 33.32 tokens/s | 37.14 tokens/s | 38.65 tokens/s |
| `decode_128_c1`, end to end | 3,777 ms | 3,389 ms | 3,257 ms |
| `interactive_stream_c1`, TTFT | 375.6 ms | 387.3 ms | 384.9 ms |
| `interactive_stream_c1`, TPOT | 26.62 ms | 24.07 ms | 23.25 ms |
| `cold_prefill_2k_c1`, TTFT | 9,477 ms | 9,570 ms | 9,593 ms |

On `decode_128_c1`, TPOT with the head is 16.0% lower (better) than without a
drafter and 4.6% lower (better) than with the other one. The ranges of the four
trials do not overlap: 21.97 to 22.84 ms against 23.20 to 23.80 ms. Reading the
prompt into the head makes TTFT 1.2% to 2.5% higher (worse) than without a
drafter.

**The gain depends on the text.** In the direct runs, TPOT was 14.18 ms on code
and 24.10 ms on a story, against 18.33 and 25.18 ms with the other drafter. Over
the four prompts, the head kept 90% of the tokens it had verified and 2.68 tokens
per drafted step; the other drafter kept 71% and 2.29.

**Parity**: all 168 single-stream requests returned the output that the original
Neutrino-2 baseline `2544729` returned for the same prompt.

**No conclusion for concurrency.** Drafters only run while one request decodes.
`steady_short_c4` measured 46.01, 45.83, and 44.85 tokens/s with overlapping
trials.

These numbers are not comparable with the publisher's, which come from another
runtime and an M5 MacBook Air.

Raw results: [report](../../benchmarks/results/tiled-weights-a3a99d1/report.md).

```bash
mlx-air bench run --suite tiled_weights
bash mlx-host-validation/scripts/native_packed_checkpoints.sh --checkpoint FermionResearch/Neutrino-2 --drafter FermionResearch/Neutrino-2-Draft
```

The host validation passed with both drafters.

## Next Steps

1. **Cost per proposed token.** Every token runs three layers as separate
   launches; fusing some of them would let drafts run longer.
2. **Group size.** Three is a constant. A size that follows recent acceptance
   might suit both code and prose.
