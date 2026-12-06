---
layout: post
title: "Running Qwen4-35B-A3B-MLX-4bit on a 24 GB Mac: From 673 ms Compressor Thrashing to 52.5 ms/tok"
author: "MLX Air"
date: 2026-12-06
tags: [apple-silicon, mlx, moe, ssd-offload, qwen4, memory]
excerpt: "Even after offloading Qwen4's 10.73 GiB Engram table to SSD, 20.94 GiB of weights still exceed a 24 GiB M4 Pro's 17.76 GiB Metal working set. How Metal wiring, GIL-releasing parallel pread, direct decode qmm, and an overlapped GPU LRU expert cache took steady decode from 672.9 ms/tok (1.49 tok/s) to 52.5–56.8 ms/tok (17.6–19.0 tok/s) direct and 14.39 tok/s over HTTP/SSE."
---

## Introduction

Our first working native execution of `unsloth/Qwen4-35B-A3B-MLX-4bit` on a
24 GiB Apple M4 Pro produced coherent English at 14.49 GiB active Metal memory,
and decoded at **672.9 ms/tok (1.49 tok/s)** — with a 40-token prompt taking
**22.9 seconds** (`1.7 tok/s`). In a follow-up `vm_stat` diagnostic run on the
same machine, decode slowed further to **2,670–3,277 ms/tok (`0.34 tok/s`)**.

A 3B-active MoE model should not take 673 ms to emit one token on an M4 Pro.
The hardware measurements and safetensors byte breakdown quickly showed why:

| Tensor group (`unsloth/Qwen4-35B-A3B-MLX-4bit`) | Size (GiB) | Size (GB) | Access pattern per decode token |
|---|---:|---:|---|
| MoE `switch_mlp` (40 layers × 256 experts: 4-bit gate/up, 5-bit down) | 18.125 | 19.462 | 8/256 experts/layer = 580 MiB active |
| Engram (`ngram_embedding`, 16 heads at layer 1, 4-bit) | 10.729 | 11.520 | 16 rows = 1,152 bytes active |
| `linear_attn` (30 Gated DeltaNet layers, 8-bit) | 1.002 | 1.076 | Dense |
| `embed_tokens` (248,320 × 2,048, 8-bit) | 0.503 | 0.540 | 1 row = 2,176 bytes active |
| `lm_head` (248,320 × 2,048, 8-bit) | 0.503 | 0.540 | Dense |
| `hyper_connection` (81 four-branch blocks, 8-bit) | 0.340 | 0.365 | Dense |
| `self_attn` (10 QSA layers, 8-bit) | 0.283 | 0.304 | Dense |
| `shared_expert` + MoE routers + PLE projections | 0.185 | 0.198 | Dense |
| **Non-engram total** | **20.941** | **22.485** | **3.16 GB active GPU reads** |
| **Total text safetensors (7 shards)** | **31.670** | **34.005** | (excludes 0.89 GB `model-vision.safetensors`) |

Two constraints collide on a 24 GiB Apple M4 Pro:

1. Metal reports `max_recommended_working_set_size = 17.76 GiB`
   (`19,069,665,280` bytes) out of `24.00 GiB` unified memory. Even with 100%
   of the 10.73 GiB Engram and 0.50 GiB `embed_tokens` offloaded to SSD, the
   remaining **20.44 GiB** of weights still exceed the working set by 2.68 GiB.
2. When we split the 40 MoE layers so 25 stayed GPU-resident (`13.64 GiB` total
   weights) and 15 streamed from SSD, the per-layer profiler showed a bimodal
   mystery: **median decode was 87.6 ms/tok**, yet **mean decode was 791.5 ms/tok**
   with `691.9 ms/tok` spent inside `mx.eval(indices)`.

Our target was to make `unsloth/Qwen4-35B-A3B-MLX-4bit` serve reliably through
the full Rust gateway and Python `native-mlx` stack inside the 17.76 GiB Metal
working set without swap thrashing, and push steady decode as close as possible
to the physical ceiling.

## Benchmark and Profiling Setup

- **Hardware:** Apple M4 Pro, 24.00 GiB unified memory, Metal working set
  `17.76 GiB`, measured device copy bandwidth **178.5 GB/s** (`166.2 GiB/s` on
  a 256 MiB R+W buffer).
- **Checkpoint:** `unsloth/Qwen4-35B-A3B-MLX-4bit` (7 text shards, 34.01 GB;
  `model-vision.safetensors` omitted; zero `mtp.*` tensors in the checkpoint).
- **Theoretical decode ceilings:**
  - Pure GPU-resident floor (requires ≥32 GiB RAM): `3.16 GB active / 178.5 GB/s`
    = **17.7 ms/tok (56.5 tok/s)**.
  - Hybrid 24-resident / 16-offloaded floor with 0% cache hit at 5 GB/s NVMe:
    `16 × 14.5 MiB / 5 GB/s` = `46.4 ms` SSD + `~15 ms` GPU ≈ **61 ms/tok (16.4 tok/s)**.
  - Hybrid with a 64-expert GPU LRU cache (~50–65% hit rate):
    `~20–25 ms` SSD + `~15–20 ms` GPU ≈ **35–45 ms/tok (22–28 tok/s)**.
- **Harness disclosure:** `Qwen4MoeForConditionalGeneration` does not yet have
  an `mlx-air bench` suite in `benchmarks/config/default.toml`. All direct
  executor A/B timings below were collected in isolated fresh Python processes
  on the same 40-token greedy prompt (`temperature=0.0`, `enable_thinking=False`,
  `kv_cache_bytes=256 MiB`, `max_total_tokens=4096`), and end-to-end serving
  numbers were measured through the full Rust gateway + HTTP/SSE path via
  `mlx-host-validation/scripts/native_qwen4.sh`. Profiling runs were kept
  separate from timed runs.
- **Correctness parity:** Native `Qwen4MoeForCausalLM` was verified against
  Apple's upstream `mlx-lm` `qwen4_exp` reference on a deterministic 4-layer
  model crossing the QSA sparse-attention boundary (`kv_len > indexer_budget`):
  prefill max abs diff `8.94e-08`, forced decode step 1 `0.00e+00`, step 2
  `0.00e+00`. Quantized SSD-offloaded execution (`offload_engram=True`,
  `offload_embed=True`, offloaded MoE with `cache_experts=0` and `4`) matched
  resident logits within `1e-4` in `python/tests/test_native_mlx_qwen4.py`.

## Runtime Improvements

### 1. Diagnosing the 14.4 GiB-per-token macOS Compressor Loop

Instrumenting `vm_stat` around every decode step immediately explained the
multi-second spikes:

```text
tok 1: 2745.0 ms | decomp=941732 comp=983994 swapin=3350 wired=7970MiB
tok 2: 2669.9 ms | decomp=819313 comp=964298 swapin=2412 wired=5353MiB
```

`941,732` 16 KiB pages is **14.37 GiB decompressed and re-compressed on every
single token**. Because `mx.set_wired_limit` was never set, macOS unwired our
13.64 GiB of resident Metal weights between command buffers and immediately
compressed them as soon as `os.pread` grew the OS file page cache.

Calling `mx.set_wired_limit(working_set_bytes)` in `load_qwen4_weights` and
opening dedicated `F_NOCACHE` file descriptors exclusively for the 10.73 GiB
Engram tables cut steady decode at `L=25, C=0` from **672.9 ms/tok (`1.49 tok/s`)**
to **81.7 ms/tok mean (`12.24 tok/s`, median `82.2 ms`, p95 `90.8 ms`)** — an
**8.2× reduction in decode latency** — and dropped 40-token prefill from
**22,915.7 ms** to **3,184 ms (`7.2×` lower latency)**.

### 2. Rejected Runtime Experiments

Three plausible optimizations regressed end-to-end latency and were reverted:

1. **`F_NOCACHE` on MoE shards (rejected):** Bypassing the OS clean file page
   cache on `model-00005..00007.safetensors` increased steady decode latency at
   `L=25, C=0` from **82.2 ms/tok (`12.17 tok/s`)** to **140.3 ms/tok
   (`7.13 tok/s`)**, a **1.71× regression** (higher latency is worse), because
   repeated cold experts could no longer hit clean file-backed RAM.
2. **`mmap.mmap` replacing `os.pread` for MoE reads (rejected):** Despite a
   2.17× microbenchmark win on a warm 5 MiB slice (`0.105 ms` vs `0.228 ms`),
   end-to-end decode at `L=25, C=64` regressed from **59.3 ms/tok
   (`16.86 tok/s`)** to **220.6–335.4 ms/tok (`2.98–4.53 tok/s`)** and prefill
   jumped to **11.8–21.4 s**. Python page-fault loops held the GIL (destroying
   8-way parallel NVMe reads), while `mmap` kernel read-ahead bloated RSS and
   increased VM `swapin`s 6×–9× (`24K–37K` vs `4K`).
3. **Batched prefill + LRU cache seeding (rejected):**
   - Lazy `mx.contiguous(batched[pos])` slices retained graph references to the
     entire 150-expert prefill batches (+1.0 GiB leak), pushing active memory
     to `15.83 GiB` and triggering **4,003,178 VM decompressions**
     (`689.5 ms/tok` median).
   - Even after fixing the leak by slicing raw `bytes`, eagerly populating all
     16 × 64 = 1,024 cached experts during prefill increased prefill latency
     (`3,216 ms` vs `2,459 ms`) and degraded decode to **502.9 ms/tok** vs
     incremental `_fetch_experts`. Reverted cleanly.

### 3. Finding the 24 GiB Compressor Knee

Sweeping resident MoE layer count `L` and per-layer GPU LRU cache capacity `C`
revealed a sharp physical cliff around **15.8 GiB active GPU memory** on a
24 GiB Mac running macOS:

- `L=28, C=0` (`15.31 GiB` active): **70.2 ms/tok median (`14.25 tok/s`)**,
  `decomp=58K`.
- `L=30, C=0` (`16.22 GiB` active): **100.2 ms/tok median (`9.98 tok/s`)**,
  prefill **17,352 ms**, `decomp=240K` (over the cliff).
- `L=32, C=0` (`17.13 GiB` active): **262.6 ms/tok median (`3.81 tok/s`)**,
  `decomp=409K`.
- `L=25, C=64` (`15.65 GiB` active): **59.3 ms/tok median (`16.86 tok/s`)**,
  but under the full Rust gateway's 768-token startup warmup it brushed the
  knee (`stream_decode_tok_s = 2.89 tok/s`, `stream_ttft_ms = 4,069.1 ms`).
- Lowering `_DEFAULT_GPU_WEIGHT_FRACTION` to `0.82` (`L=23, C=64`, `14.32 GiB`
  weights + `0.25 GiB` KV pool = `14.57 GiB`) kept a ~1 GiB safety margin
  below the knee even after 768-token warmup, jumping full gateway HTTP/SSE
  streaming from **2.89 tok/s** to **14.39 tok/s** and cutting TTFT from
  **4,069.1 ms** to **1,463.8 ms** (**2.78× lower TTFT**).

## Cache / Kernel Improvements

1. **Compact QSA Indexer State (`qwen4_cache.py`, `qwen4.py`):** Instead of
   retaining full un-compressed raw indexer keys alongside block keys,
   `Qwen4QSAIndexer` keeps only completed compressed block keys (`compress_ratio=4`,
   4× smaller) and a `< 4`-token raw tail per request, and delegates decode
   attention directly to `paged_decode_attention` while `kv_len <= 2048`.
2. **Overlapped Engram Prefetch (`Qwen4Backbone`):** Before Layer 0 executes on
   Metal, `Qwen4NGramEmbedding.start_prefetch` hashes the incoming tokens and
   launches 16 parallel `F_NOCACHE` `os.pread` calls (1,152 bytes total) on
   background threads so Engram I/O overlaps with Layer 0 GPU compute.
3. **Zero-`mx.stack` Direct Decode `mx.quantized_matmul` + Hit/Miss Overlap
   (`OffloadedSwitchGLU`):**
   - Microbenchmarking showed direct `8× mx.quantized_matmul` on cached single-token
     experts matches `mx.stack` + `mx.gather_qmm` with **0.0** numerical diff
     while running **30% faster** (`0.276 ms` vs `0.394 ms`/layer) by eliminating
     217.5 MiB/token of redundant `mx.stack` GPU copies.
   - Partitioning the 8 routed experts into cache hits and misses lets
     `OffloadedSwitchGLU` submit GIL-releasing parallel `os.pread` calls for
     misses while immediately dispatching `mx.quantized_matmul` + `mx.async_eval`
     for cached hit experts on Metal.
4. **Compiled Residual and Norm Subgraphs (`qwen4.py`):** Compiling
   `Qwen4GatedResidual` (81 calls/token), `Qwen4RMSNormGated` (30 calls/token),
   and `_inject` (80 calls/token) with `@mx.compile` reduced mean decode at
   `L=25, C=64` from **63.7 ms** to **59.8 ms/tok** and cut p95 from
   **94.6 ms** to **80.9 ms** (`-14.5%`).

## Results

### Direct Executor Progression (40-token prompt, greedy decode, Apple M4 Pro 24 GiB)

Lower latency (`ms/tok`) is better; higher throughput (`tok/s`) is better.

| Stage | Config (`L`, `C`) | Active GPU | Prefill (40t) | Decode Median | Decode Mean | Decode p95 | Verdict |
|---|---|---:|---:|---:|---:|---:|---|
| Baseline (unwired `os.pread`) | `L=25, C=0` | 14.49 GiB | 22,916 ms | 672.9 ms (1.49 tok/s) | — | — | Baseline |
| + `mx.set_wired_limit` + `F_NOCACHE` Engram | `L=25, C=0` | 13.95 GiB | 3,184 ms | 82.2 ms (12.17 tok/s) | 81.7 ms (12.24 tok/s) | 90.8 ms | Kept (**8.2×** faster) |
| + `F_NOCACHE` on MoE shards | `L=25, C=0` | 13.95 GiB | 3,416 ms | 140.3 ms (7.13 tok/s) | 143.4 ms (6.97 tok/s) | 162.2 ms | **Rejected** |
| + 64-expert GPU LRU cache | `L=25, C=64` | 15.65 GiB | 3,471 ms | 59.3 ms (16.86 tok/s) | 59.0 ms (16.95 tok/s) | 68.5 ms | Kept |
| + `mmap.mmap` MoE reader | `L=25, C=64` | 15.65 GiB | 11,771 ms | 335.4 ms (2.98 tok/s) | 407.8 ms (2.45 tok/s) | 804.6 ms | **Rejected** |
| + Direct `8× qmm` + `shared_expert` overlap | `L=25, C=64` | 15.65 GiB | 2,735 ms | 55.3 ms (18.08 tok/s) | 63.7 ms (15.71 tok/s) | 94.6 ms | Kept |
| + `@mx.compile` residual/norm fusion | `L=25, C=64` | 15.65 GiB | 2,792 ms | 56.0 ms (17.87 tok/s) | 59.8 ms (16.73 tok/s) | 80.9 ms | Kept |
| + Overlapped GPU-hit / SSD-miss MoE | `L=24, C=64` | 15.31 GiB | 2,459 ms | **52.5 ms (19.04 tok/s)** | **54.0 ms (18.52 tok/s)** | **67.4 ms** | Kept (**12.4×** faster) |
| + Overlapped GPU-hit / SSD-miss (`overlap` mode) | `L=25, C=64` | 15.65 GiB | 2,738 ms | **52.1 ms (19.19 tok/s)** | 57.4 ms (17.44 tok/s) | 78.1 ms | Kept |
| + Batched prefill byte-seeding | `L=24, C=64` | 15.31 GiB | 3,216 ms | 502.9 ms (1.99 tok/s) | 460.4 ms (2.17 tok/s) | 611.9 ms | **Rejected** |

### Full Rust Gateway End-to-End Serving (`native_qwen4.sh`, HTTP/SSE, `overlap` mode)

| Gateway residency fraction | Weights | `stream_ttft_ms` (lower is better) | `stream_decode_tok_s` (higher is better) | `non_stream` 48t latency | Status |
|---|---:|---:|---:|---:|---|
| `0.85` (`L=24, C=64`, on knee after 768t warmup) | 15.00 GiB | 4,069.1 ms | 2.89 tok/s | 11,264 ms | Brushed knee |
| **`0.82` (`L=23, C=64`, default)** | **14.32 GiB** | **1,463.8 ms** | **14.39 tok/s** | **4,910 ms** | **`qwen4_ok=1`** |

Reproduce end-to-end serving validation on Apple Silicon:

```bash
bash mlx-host-validation/scripts/native_qwen4.sh --skip-build
```

## Next Steps

1. **Custom Metal sparse-paged decode kernel for contexts > 2,048 tokens:**
   Extend `paged_decode.metal` to accept QSA's selected block indices directly
   instead of gathering selected K/V rows into a temporary buffer before SDPA.
2. **Async next-layer expert prefetching / frequency-aware residency:** Profile
   per-layer expert reuse across long agentic sessions to test pinning a small
   static set of globally hot experts per offloaded layer instead of pure LRU.
3. **Add a dedicated `mlx-air bench` workload for offloaded MoE models:** Track
   cold vs. warm LRU decode and >2,048-token QSA sparse attention in
   `benchmarks/results/`.
