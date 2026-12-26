---
layout: post
title: "Embeddings and Reranking on a Mac: Removing Padding, Repeated Prompts, and Hidden Waits"
author: "MLX Air"
date: 2026-12-26
tags: [apple-silicon, mlx, embeddings, reranking, batching, performance]
excerpt: "Embedding 64 code chunks took 23.8 seconds and a single search query 69 ms. Removing padding, computing the shared prompt of a rerank request once, and fixing two polling waits in the gateway took them to 6.9 seconds and 14.7 ms, without a new Metal kernel."
---

## Introduction

Retrieval needs two small models: an embedder that turns texts into vectors and
a reranker that scores passages against a query. MLX Air now serves both, on
`/v1/embeddings` and `/v1/rerank`.

The first version was correct and slow. Embedding 64 code chunks took
**23,844 ms**. A search query of about 33 tokens took **69.2 ms**, although the
model needs about 10 ms for it. This post covers where that time went. None of the
fixes is a new Metal kernel. We wrote one and it lost.

## Benchmark and Profiling Setup

The verdict uses the `retrieval` suite of `benchmarks/config/default.toml` through
the public HTTP endpoint, with profiling disabled:

- **Machine**: Apple M4 Pro, 16 GPU cores, 24 GB, on AC power.
- **Versions**: baseline `c8a2b29`, optimized `92bb403`, each staged on its own.
- **Models**: `mlx-community/Qwen3-Embedding-0.6B-bf16` and
  `mlx-community/Qwen3-Reranker-0.6B-4bit`.
- **Trials**: two rounds of two trials for each workload.

| Workload | One request | In flight |
|---|---|---:|
| `embed_codebase_mixed` | 64 texts of 64 to 2,048 tokens | 1 |
| `embed_query_c1` | 1 text of about 33 tokens | 1 |
| `embed_single_c16` | 1 text of about 265 tokens | 16 |
| `rerank_rag_top64` | 64 passages of 256 to 512 tokens | 1 |

Numbers for single design choices are diagnostic. They time the forward pass
alone, alternate between variants, and never enter the result table.

## Where the time goes

An embedder reads each text once and generates nothing, so it is limited by
arithmetic and not by memory bandwidth. For 5,859 tokens, one of the 28 layers
took 42.7 ms:

| Part of a layer | Time | Rate |
|---|---:|---:|
| Linear layers | 31.1 ms | 5.9 TFLOPS |
| Attention | 9.3 ms | 5.1 TFLOPS |
| Norms, rotation, activation, additions | under 2.5 ms | — |

Lower time and higher rate are better. A matrix product with nothing around it
also reaches 5.9 TFLOPS on this GPU, so the operations had little left to give.
The remaining way to go faster is to compute less.

## Runtime Improvements

**No padding.** The first version padded 16 texts to the longest one. With lengths
from 64 to 2,048 tokens, most of that batch is padding. The new forward pass lays
the texts end to end. Linear layers see one long matrix, and attention runs on
each text's slice. Together with the shorter last layer described below, this took
twenty mixed texts from 8,068 to 2,187 ms.

**One copy of the prompt.** Every passage of a rerank request follows the same
instruction and query. A step now computes those tokens once, and each passage
attends to them before its own tokens. Sixteen passages went from 1,282 to 1,099 ms.
Nothing is kept after the step, so there is no cache to manage.

**Only the answers.** One token per text decides the result, so the last layer
computes a single query for each. The reranker compares two words, so it multiplies
by two rows of the vocabulary instead of all 151,669.

**Steps shared by requests.** A step holds up to 4,096 tokens from all waiting
requests, one text from each in turn. Small requests run together, and a query does
not wait for a whole codebase to be indexed.

**Two hidden waits in the gateway.** The model explained only a small part of the
69.2 ms query. Before answering, the gateway waited for a thread that watches for
client disconnects, and that thread slept in a 50 ms poll. Before accepting a
connection, it could sleep for 20 ms. Both now wake at once. The second change
applies to every endpoint, and the first to every response that is not streamed.

## Cache / Kernel Improvements

No kernel was added. These did not make it:

| Experiment | Time | Kept instead |
|---|---:|---:|
| Batching texts of similar length for attention | 2,513 ms | 2,187 ms |
| Metal kernel fusing norm and rotation, reranker | 1,121 ms | 1,099 ms |
| Steps of 2,048 tokens, reranker | 1,184 ms | 1,099 ms |
| Steps of 8,192 tokens, reranker | 1,108 ms | 1,099 ms |

Lower is better. A custom attention kernel for texts of different lengths was the
original plan. We measured its ceiling first: from 256 tokens up, attention over
texts in one batched call was at most 4% faster than one call per text, and
attention is about a fifth of a layer. We did not write it.

The 4-bit reranker had one more surprise. Multiplying by 4-bit weights is slower
than by plain ones: 1,530 against 1,433 ms for 8,333 tokens. Plain weights would take
about 0.9 GB more memory. Expanding each matrix only for its own product took
1,426 ms and holds no extra memory between steps. Below 512 tokens the expansion
costs more than it saves, so short steps keep the 4-bit product.

## Results

Mean over four trials. Lower latency and higher throughput are better.

| Workload, metric | Baseline | Optimized |
|---|---:|---:|
| `embed_codebase_mixed`, end to end | 23,844 ms | 6,938 ms |
| `embed_codebase_mixed`, input throughput | 1,583 tokens/s | 5,438 tokens/s |
| `embed_query_c1`, end to end | 69.2 ms | 14.7 ms |
| `embed_single_c16`, end to end | 859 ms | 703 ms |
| `embed_single_c16`, throughput | 17.5 requests/s | 22.5 requests/s |
| `rerank_rag_top64`, end to end | 7,852 ms | 4,525 ms |
| `rerank_rag_top64`, input throughput | 3,927 tokens/s | 6,812 tokens/s |

Latency is 70.9% lower (better) for the 64 chunks, 78.8% lower for the query, and
42.4% lower for reranking. Sixteen concurrent texts gain 28.6% throughput. They have
equal lengths, so the baseline wasted nothing on padding there. The coefficient of
variation was at most 2.5% for every metric in the table except 2.63% for the
baseline's rerank throughput, and no trial ranges overlap.

Rerank throughput counts the shared prompt once per passage, as the baseline
computes it. It is higher than the embedder's because the optimized version
computes that prompt once per step.

**Parity**: all 660 requests read the same number of tokens in both versions.
The outputs are close but not identical, because the activations changed from
`bfloat16` to `float16`. The largest difference was 0.0031 in a cosine, 0.0032 in a
vector component, and 0.0011 in a rerank score. The new type is the more accurate
one: against a 32-bit run, the lowest cosine was 0.999997 with `float16` and
0.999858 with `bfloat16`.

Against MLX LM's graph in 32-bit floats, the lowest cosine of an embedding was
0.999984 and the largest difference of a rerank score 0.00005.

Raw results: [baseline](../../benchmarks/results/retrieval-c8a2b29/report.md) and
[optimized](../../benchmarks/results/retrieval-92bb403/report.md).

```bash
mlx-air bench run --suite retrieval
bash mlx-host-validation/scripts/native_embeddings.sh
bash mlx-host-validation/scripts/native_rerank.sh
```

Both host validations passed.
[ADR-0024](../adr/0024-packed-forward-for-retrieval-models.md) records the design.

## Next Steps

1. **Long texts.** A text longer than 4,096 tokens still runs in one step, and
   other requests wait for it.
2. **Larger models.** Only the 0.6B models were measured. The 4B and 8B versions
   have the same graph, but `float16` must first be shown to hold their activations.
