---
layout: post
title: "Closing the Gap to Fermion-KV: RHT-128 3-Bit & 4-Bit KV, Non-Blocked INT8 Windows, and the M4 Pro Prefill Roofline"
author: "MLX Air"
date: 2026-12-27
tags: [apple-silicon, mlx, metal, kv-cache, quantization, long-context, prefill, roofline, inkling2, kernels]
excerpt: "Our first 4-bit hybrid KV cache still left two concrete gaps against Fermion Research's closed Fermion-KV: 1.378 GB of active KV at 131K (vs 1.01 GB Balanced and 0.85 GB Compact) plus up to 2.25 GiB of reserved sliding-window pages, and a flat 183–185 s 58K prefill. Measuring the M4 Pro's 5.88 TFLOP/s GEMM and 4.88 TFLOP/s SDPA ceilings, shrinking 131K active KV to 1.194 GB (4-bit RHT-128 + INT8) and 0.925 GB (3-bit RHT-128 Lloyd-Max + INT8) with 40/40 60K forced recall, catching a 1.2 ms/tok sequential INT8 kernel trap, adding a live host-contention guard to mlx-air bench, and cutting official 58K prefill TTFT from 182.9 s to 158.9 s (-13.2%, CV 0.07%) while slashing 58K active KV from 1,979 MiB to 551 MiB (-72.2%)."
---

## Introduction

Our [first 4-bit KV cache post](2026-12-26-four-bit-kv-cache-long-context-neutrino-2.md)
brought Neutrino-2's 58,081-token decode TPOT down from 37.74 ms to 32.84 ms on
an M4 Pro and settled the 60K needle-recall question, but it ended with two
uncomfortable gaps against Fermion Research's closed **Fermion-KV**:

1. **A 200–530 MB KV footprint gap at 131,072 tokens — plus a hidden pool-sizing
   tax.** Group-32 4-bit global KV (`9.0 KiB/token`) plus FP16 sliding windows
   (`160 KiB/token`) still required **1.378 GB** of active KV at 131K (vs
   Fermion-KV Balanced **1.01 GB** and Compact **0.85 GB**). Worse,
   `WindowedPagedKVCacheBackend._window_pages` reserved up to half of
   `MLX_RUNTIME_KV_CACHE_BYTES` for 16 concurrent sliding windows (**2.25 GiB**
   out of 4.50 GiB) even when serving a single user (`max_active_requests = 1`).
2. **Flat 58K prefill latency (~183–185 s, ~314 tok/s).** Fermion-KV publishes
   up to **1.85×** prefill speedup vs FP16 KV, while our 4-bit cache left 58K
   prefill virtually unchanged.

Before writing another Metal kernel, we measured the physical roofline of the
16-core M4 Pro GPU, checked whether Neutrino-2's global attention is sparse
enough to skip pages, and then attacked both the KV memory/bandwidth path and
the packed-weight prefill path with noise-controlled A/B microbenchmarks.

Powered by Neutrino, Fermion Research. The weights are distributed under the
Fermion Community License.

## Benchmark and Profiling Setup

- **Hardware**: Apple M4 Pro (16-core GPU, 24 GB unified memory, 17.76 GiB
  recommended Metal working set, 273 GB/s theoretical / 213.6 GB/s measured
  device copy bandwidth), AC power.
- **Checkpoints**: `FermionResearch/Neutrino-2` with `FermionResearch/Neutrino-2-Draft`
  and `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB` with its distilled
  drafter (`native_packed_checkpoints.sh`).
- **Evidence boundary**:
  - **Official serving numbers** come from the unchanged `long_context` suite of
    [`benchmarks/config/default.toml`](../../benchmarks/config/default.toml)
    through the public HTTP/SSE endpoint, checked in at
    [`benchmarks/results/long-context-rht-kv/`](../../benchmarks/results/long-context-rht-kv/report.md)
    (12/12 trials, 0 errors, 0 resumptions, 0.0 MiB swap I/O, max CV **2.02%**
    across all 24 primary and secondary metric rows). Baseline comparisons use
    the prior checked-in run
    [`benchmarks/results/long-context-kv4/`](../../benchmarks/results/long-context-kv4/report.md).
  - Hardware ceilings, 2,048-token KL sweeps, isolated 8-visit and 40-visit
    Metal kernel timings, per-visit `chunk=1024` prefill op timings, the
    25-token full-model direct decode sweep (`2K–120K`), and the 4-seed
    60,236-token forced-recall gate are **diagnostic** and kept strictly
    separate from the official HTTP/SSE serving tables.

## Measuring the M4 Pro Ceiling Before Touching Prefill

To test whether Fermion-KV's published "up to 1.85× prefill speedup" was
physically achievable through KV compression on an M4 Pro, we measured the raw
silicon ceilings of MLX on this exact GPU:

| Ceiling benchmark (M4 Pro 16-core GPU) | Measured | Notes |
| --- | ---: | --- |
| Device copy bandwidth (256 MB R+W) | **213.6 GB/s** | 78% of 273 GB/s spec |
| FP16 `mx.matmul` (`4096 × 4096 × 4096`) | **5.86 TFLOP/s** | Peak `5.88 TFLOP/s` |
| Neutrino-2 `Proj` shape (`1024 × 2304 @ 2304 × 8576`) | 6.89 ms (**5.87 TFLOP/s**) | Dense FP16 floor |
| Neutrino-2 `Out` shape (`1024 × 3072 @ 3072 × 2304`) | 2.66 ms (**5.45 TFLOP/s**) | Dense FP16 floor |
| Neutrino-2 `Exp1` (`128 × (64 × 2304 @ 2304 × 2304)`) | 15.09 ms (**5.76 TFLOP/s**) | Dense FP16 floor |
| Neutrino-2 `Exp2` (`128 × (64 × 1152 @ 1152 × 2304)`) | 7.48 ms (**5.82 TFLOP/s**) | Dense FP16 floor |
| Apple MLX `scaled_dot_product_attention` (8 visits, 58K, `chunk=1024`) | 1,192.6 ms (**4.88 TFLOP/s**) | Built-in SDPA ceiling |
| Existing `flash_relative_paged_attention` (8 visits, 58K, `chunk=1024`) | 1,278.0 ms (**4.55 TFLOP/s**) | **93.4% of MLX SDPA** |

That table immediately rules out two dead ends:

1. **58K prefill on an M4 Pro is FLOP-bound in packed linear layers, not
   KV-bandwidth-bound.** Over 58,081 tokens, Neutrino-2's linear projections and
   MoE experts require **504.9 TFLOPs** (an absolute physical floor of
   **85.9 s** at 100% of 5.88 TFLOP/s), while dense causal attention across all
   48 visits requires **165.8 TFLOPs** (28.2 s floor; **36.7 s** measured in
   `flash_relative_paged_attention`, already at 93.4% of Apple's own SDPA). Even
   zero-second attention could not exceed `1.30×` total prefill speedup on a
   16-core M4 Pro. Fermion-KV's `1.85×` figure comes from an M5 MacBook Air
   (4× higher neural-accelerator matrix compute, 16 GB RAM, 153 GB/s bandwidth),
   where linear FLOPs shrink and KV traffic dominates.
2. **Global attention is diffuse, so lossless page skipping does not apply.**
   Probing 8,192 real Neutrino-2 tokens across all 8 global visits (448
   historical pages):
   - Exact Quest bounding-box skipping (`box_ub < row_max - 9` or `-12`):
     **0.0% of pages skipped** across all 8 visits.
   - Oracle page attention mass `< 1e-5`: only **4.2%** mean (`< 1e-4`: 16.5%;
     top 10% of pages hold 71.4%, top 20% hold 83.2%).

## Runtime Improvements

### Concurrency-bounded windowed-pool sizing

Previously, `WindowedPagedKVCacheBackend._window_pages` always reserved up to
`min(half_budget, 16 * single_window)` pages for the 40 sliding-window visits.
At `MLX_RUNTIME_KV_CACHE_BYTES = 4.50 GiB`, that locked **2.25 GiB** into the
windowed pool even when `limits.max_active_requests = 1`.

The Rust gateway (`rust/crates/gateway/src/supervisor.rs`) now forwards
`limits.max_active_requests` via `MLX_RUNTIME_MAX_ACTIVE_REQUESTS` through
`WorkerConfig`, `KVMemorySettings`, `KVCacheGeometry`, and
`WindowedPagedKVCacheBackend.max_window_requests`. At `max_active_requests = 1`
inside the unchanged 4.50 GiB `long_context` pool:

- **16-bit global pool capacity** rises from **73,776** to **137,136 tokens**
  (`1.86×`).
- **4-bit global pool capacity** rises from **262,304** to **551,616 tokens**
  (`2.10×`).
- **3-bit 86K context** + one full 2,048-token sliding window fits inside
  **691.5 MiB** total KV pool (and 131K fits under ~1.1 GiB).

### Live host-contention guard and `--resume` recovery in `mlx-air bench`

While running the 36-minute `long_context` suite on a shared workstation, two
early runs collided mid-suite with an external Playwright E2E + VM workload
(CPU load 17–22, `10.5–10.8 GB` swap), triggering `305–585 ms/tok` swap stalls
and `36%–127%` CV only discovered after the full 40-minute run finished.

`mlx_benchmark/host_guard.py` now monitors host health pre-run (with a 0.5 s
swap-rate probe), pre-warmup/pre-trial, live every 2.0 s via an async watchdog
during active warmups and trials, and post-trial:

- **Triggers:** CPU 1-minute load `> 0.75 × CPU count`, macOS free memory
  `< 20%`, thermal throttling (`CPU_Speed_Limit < 100`), active swap I/O
  `> 64 MiB/trial` or `> 16 MiB/s`, or net swap growth `> 128 MiB/trial`.
- **Swap-reclamation false positive caught in live testing:** After external
  browsers exited, macOS lazily paged back in `119.2 MiB` of old swap files
  with **0 swap-outs**, shrinking swap usage by `-136.0 MiB` while `load_1m`
  sat at `2.90` and free memory rose from `35%` to `41%`. Counting pure
  `swapins` when `swapouts == 0` and swap usage is shrinking falsely aborted
  warmup; ignoring zero-swapout reclamation fixed the false positive while
  still catching real `192.0 MiB/s` (`+420.6 MiB`) swap spikes within 2 seconds.
- **Clean abort + resume:** On contention, `mlx-air bench run` cancels the
  in-flight trial, reaps the server, preserves all prior valid trials in
  `results.json` (`failure_stage = "host_contention"`), invalidates any
  contended post-trial record so `mlx-air bench run --resume` drops only that
  trial, and prints the exact `--resume` command.

## Cache / Kernel Improvements

### 1. RHT-128 4-bit and 3-bit Lloyd-Max global KV + INT8 sliding windows

To eliminate the 0.5 bits/element group-32 scale overhead and cut sliding-window
memory in half without degrading logits, we ran a 2,048-token real Neutrino-2
format sweep (KL and top-1 agreement vs FP16; active KV computed for 131,072
global + 1,040 decode sliding tokens):

| Format | 131K active KV | KL vs FP16 | Top-1 vs FP16 | Decision |
| --- | ---: | ---: | ---: | --- |
| FP16 global + FP16 window | 4.465 GB | 0.00000 | 100.00% | Default |
| Prior `u4_g32` + FP16 window | 1.378 GB | 0.01014 | 94.34% | Baseline |
| `u4_g32` + `u4_g32` window | 1.256 GB | **0.02985** | 91.21% | **Rejected** (tripled KL) |
| `rht_u4_g128` + FP16 window | 1.278 GB | 0.00856 | 96.09% | Superseded by INT8 window |
| **Metal-sign `rht_u4_g128` + `int8_g128` window (`kv_bits=4`)** | **1.194 GB** | **0.01051** | **96.68%** | **Shipped** (-184 MB, +2.3 pp top-1) |
| **Metal-sign `rht_lm3opt_g128` + `int8_g128` window (`kv_bits=3`)** | **0.925 GB** | **0.02010** | **92.19%** | **Shipped** (-453 MB, below Balanced 1.01 GB) |

Key implementation details in `python/mlx_worker/native_mlx/kernels/kv_codec.metal`
and `relative_attention.metal`:

- **Zero-memory RHT-128 rotation (`kv_rht_sign4`, `kv_wht128_4`)**: a
  deterministic Murmur-style 32-lane Rademacher sign hash plus an in-register
  128-point normalized Walsh-Hadamard transform requires zero weight tables and
  zero threadgroup memory. Queries rotate in-register during decode (and via
  `rht128_transform` around `flash_relative_paged_attention` during prefill),
  and `merge_simdgroups_128<..., APPLY_RHT>` applies the inverse RHT before
  split division so `SPLITS = 1` and `SPLITS > 1` stay bit-identical for short
  steps.
- **4-bit RHT (`KV_RHT4_WIDTH = 33` `uint16`s = 66 B/row = 8.25 KiB/tok)**:
  row-major K uses `packed_ushort4` loads (handling 2-byte alignment of odd
  33-word strides with zero padding bytes) and `half4` threadgroup queries
  (`q_words_h`), while transposed V keeps 128-bit `uint4` coalesced loads.
- **3-bit RHT Lloyd-Max (`KV_RHT3_WIDTH = 25` `uint16`s = 50 B/row = 6.25
  KiB/tok)**: packs four 3-bit Gaussian Lloyd-Max indices (`KV_LLOYD3`) per
  12-bit quad with a least-squares optimal `float16` scale. Decoding via a
  64-entry `half2` threadgroup pair LUT (`lut_tg`, 256 bytes) beat a bitplane
  `select` decoder (`2.91 ms` proto / `3.32 ms` prod vs `3.21 ms` proto at 60K,
  avoiding 128 `select` ops per key).
- **The 1.2 ms/tok sequential INT8 sliding-window trap (caught and fixed)**:
  Our first INT8 sliding-window implementation (`KV_INT8_WIDTH = 65` `uint16`s
  = 130 B/row = `81.25 KiB/tok` across 40 visits) looked **0.25 ms faster** than
  FP16 when all 40 layers were evaluated in parallel (`1.75 ms` vs `2.00 ms`),
  yet regressed full-model decode by **+1.20 ms/tok** at every context length
  (`32K`: `33.88 ms` vs `32.68 ms` with FP16 windows). Chaining the 40 layers
  sequentially with a data dependency exposed the root cause immediately:

| 40 sequential sliding visits (`window=1024`, diagnostic) | Attn-only (ms) | Stage + Attn (ms) |
| --- | ---: | ---: |
| FP16 non-blocked (`SIMDGROUPS=8`, coalesced `rel_proj`) | 1.54 ms | 1.96 ms |
| INT8 in `blocked_relative_paged_attention` (`SIMDGROUPS=4`) | **2.71 ms** | **3.23 ms** |

  Because every key in a sliding window satisfies `distance < EXTENT`, the
  blocked kernel's scalar `rel_proj` loop issued 1,024 uncoalesced global loads
  per simdgroup per 32-key block at half threadgroup occupancy (`SIMDGROUPS=4`).
  Routing INT8 decode (`POOL_WIDTH == 65`) through the non-blocked
  `relative_paged_attention` kernel (`SIMDGROUPS=8`, coalesced `packed_char4`
  K/V loads, coalesced `rel_proj` loads) recovered **1.2–1.3 ms/tok** across
  every context length from 2K to 120K.

### 2. Prefill linear core: Dual-stream 2-SG `BM=64` `tiled_matmul`, fused LoRA, split `MessageGates`

Since dense attention already ran at 93.4% of MLX SDPA, we attacked the 504.9
TFLOPs of packed linear layers in `tiled_matmul.metal`, `tiled_matmul.py`,
`packed_matmul.py`, `neutrino2.py`, and `inkling2.py`:

- **Dual-stream 2-simdgroup `BM=64` tiles (`tiled_rows_dual_bm64`,
  `tiled_rows_dual_splitk`)**: two simdgroups share an 8 KB threadgroup tile
  and decode two independent trellis streams (`STREAM_LEN=9`) or alternating
  level chunks in parallel (`block_tokens = 64` when `input_width % 1152 == 0`).
  Added `TOKEN_BLOCKS = 3` (`count <= 24`) and split-K merge when `count <= 32`
  so tail expert units never waste simdgroup 1. Short steps (`tokens <= 8`) stay
  untouched for bit-exact speculative decoding.
- **Fused blocked low-rank correction (`TiledCorrection`)**: fused the
  `y.at[:, :Q].add(low @ up.T)` LoRA epilogue directly into `tiled_rows_blocked`,
  `tiled_rows_dual_bm64`, and `tiled_rows_dual_splitk`, eliminating a 35 MB
  copy across all 36 looped visits. During implementation we hit a Metal LLVM
  miscompilation where passing `thread simdgroup_matrix<float, 8, 8> (*acc)[ROW_BLOCKS]`
  into a helper dropped the `[r]` index; keeping the MMA loop inline over local
  `acc[t][r]` resolved it cleanly.
- **Split `MessageGates`**: splitting `self.down` into `down_hidden` and
  `down_message` in `inkling2.py` eliminated a 56.6 MB float32 `concatenate`
  and cast copy on every visit.

### Rejected experiments

| Experiment | Measured | Why rejected |
| --- | --- | --- |
| 4-bit sliding windows (`u4_g32`) | KL `0.02985` (vs `0.01014`) | Tripled logit KL |
| Token-major INT8 sliding window | `1.24–1.27 ms` vs `0.79 ms` head-first | Cache-line thrashing across 8 heads |
| 3-bit bitplane `select` K decode | `3.21 ms` at 60K (proto) | Slower than 64-entry `half2` LUT (`2.91 ms` proto) |
| Quest bounding-box sparse attention | `0.0%` pages skipped (8K real tokens) | Global attention too diffuse |
| Flash attention `q_reg[16]` + `LOG2E` | `1,322 ms` vs `1,278 ms`, `2.16e-2` err | Spilled past 64-register cliff |
| Flash attention `BK=64` shared tile | `2,339 ms` vs `1,321 ms` (`2.49 TFLOP/s`) | Spilled `s_frag[8] + p_frag[8]` |
| Flash attention `QG=4` / `fast::exp` | `1,332–1,349 ms` vs `1,321 ms` | No gain / slightly slower |
| 4-SG `64×64` `tiled_expert` (`staged_x`) | `GateUp` `25.74 ms` vs `20.10 ms` (`0.78×`) | Wasted MMA on tail units + 17.4 KB TG occupancy drop |
| Quad-stream 4-SG `BM=128` at `chunk=1024` | `GateUp` `19.26 ms` vs `18.40 ms` `dual_bm64` | Only wins at `chunk=2048` (`16.94 ms`), which inflates window pages +50% |
| `dequant + mx.matmul` for dense `Proj`/`Out` | `7.52 / 2.91 ms`, `1.95e-3` err | Only ~0.3 ms over fused `dual_bm64` with FP16 rounding loss |
| `gated_products` for LoRA at `tokens=1024` | `0.94–1.02 ms` vs `0.47–0.56 ms` | Slower than `gate_inputs + @` at large M |

## Results

### Official `long_context` HTTP/SSE benchmark (same-run & before/after, M4 Pro)

Run checked in at [`benchmarks/results/long-context-rht-kv/report.md`](../../benchmarks/results/long-context-rht-kv/report.md)
(unchanged `benchmarks/config/default.toml`, 2 rounds × 1 trial, alternating
runtime order, 12/12 trials succeeded, 0 errors, 0.0 MiB swap I/O, host load
`1.66–2.78`, 100% round-to-round SHA-256 parity). Every primary and secondary
metric row has **CV ≤ 2.02%**. Lower latency (ms) and higher throughput
(tokens/s) are better:

**Same-run comparison (`long-context-rht-kv`: 4-bit RHT4+INT8 vs 16-bit FP16):**

| Workload (prompt tokens) | Metric | 16-bit (`long_kv16`) | CV | 4-bit RHT4+INT8 (`long_kv4`) | CV | Delta (4-bit vs 16-bit) | Active KV |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `decode_128_c1` (~104 tok) | **TPOT (ms)** | 28.312 ms | 1.13% | 28.949 ms | 0.23% | +0.637 ms (+2.25% higher, worse) | 39.0 → 21.0 MiB (-46.2%) |
| `decode_128_c1` (~104 tok) | TTFT (ms) | 364.995 ms | 1.08% | 367.117 ms | 0.60% | +2.122 ms (+0.58%) | — |
| `context_30k_c1` (29,763 tok) | **TPOT (ms)** | 32.696 ms | 0.01% | **31.078 ms** | 0.52% | **-1.618 ms (-4.95% lower, better)** | **1,094.0 → 323.4 MiB (-70.4%)** |
| `context_30k_c1` (29,763 tok) | TTFT (ms) | 71,729 ms | 0.33% | 71,875 ms | 0.02% | +146 ms (+0.20%, flat) | — |
| `context_60k_c1` (58,081 tok) | **TPOT (ms)** | 36.975 ms | 0.13% | **33.867 ms*** | 2.02% | **-3.108 ms (-8.40% lower, better)** | **1,979.0 → 550.8 MiB (-72.2%)** |
| `context_60k_c1` (58,081 tok) | TTFT (ms) | 159,736 ms | 1.60% | **158,876 ms** | 0.07% | -860 ms (-0.54%, flat) | — |

*\*On `context_60k_c1`, `long_kv4` emitted EOS after 36 completion tokens (35 decode intervals; steady-state executor decode `disp = 26 ms, eval = 0 ms`) vs 128 completion tokens for `long_kv16` (`disp = 30–31 ms, eval = 3 ms`). Shorter outputs amortize the post-prefill transition over fewer tokens, which raises mean TPOT relative to 128-token runs.*

**Cross-run before/after (`long-context-kv4` → `long-context-rht-kv`, same config and host):**

| Workload | Runtime | Metric | Before (`long-context-kv4`) | After (`long-context-rht-kv`) | Change |
| --- | --- | --- | ---: | ---: | --- |
| `decode_128_c1` | `long_kv16` | TTFT (ms) | 407.52 ms (CV 0.23%) | **364.99 ms** (CV 1.08%) | **-42.53 ms (-10.44% lower, 1.12× faster)** |
| `decode_128_c1` | `long_kv4` | TTFT (ms) | 407.05 ms (CV 0.37%) | **367.12 ms** (CV 0.60%) | **-39.93 ms (-9.81% lower, 1.11× faster)** |
| `context_30k_c1` | `long_kv16` | TTFT (ms) | 84,954 ms (CV 1.96%) | **71,729 ms** (CV 0.33%) | **-13.22 s (-15.57% lower, 1.18× faster)** |
| `context_30k_c1` | `long_kv4` | TTFT (ms) | 81,983 ms (CV 1.46%) | **71,875 ms** (CV 0.02%) | **-10.11 s (-12.33% lower, 1.14× faster)** |
| `context_30k_c1` | `long_kv4` | **TPOT (ms)** | 31.51 ms (CV 0.77%) | **31.08 ms** (CV 0.52%) | **-0.43 ms (-1.38% lower, better)** |
| `context_30k_c1` | `long_kv4` | Active KV | 425.3 MiB | **323.4 MiB** | **-101.9 MiB (-24.0% lower, better)** |
| `context_60k_c1` | `long_kv16` | TTFT (ms) | 184,842 ms (CV 6.28%*) | **159,736 ms** (CV 1.60%) | **-25.11 s (-13.58% lower, 1.16× faster)** |
| `context_60k_c1` | `long_kv4` | TTFT (ms) | 182,943 ms (CV 1.59%) | **158,876 ms** (CV 0.07%) | **-24.07 s (-13.16% lower, 1.15× faster)** |
| `context_60k_c1` | `long_kv4` | Active KV | 671.6 MiB | **550.8 MiB** | **-120.8 MiB (-18.0% lower, better)** |
| Global capacity (4.50 GiB) | `long_kv16` / `long_kv4` | Max tokens | 73,776 / 262,304 | **137,136 / 551,616** | **1.86× / 2.10× capacity** |

*\*Before `context_60k_c1` `long_kv16` TTFT had CV 6.28% (> 5%); `long_kv4` TTFT was stable in both runs (CV 1.59% → 0.07%). Note also that cross-run short-prompt TPOT shifted by +0.75 ms on unchanged 16-bit (`27.56 → 28.31 ms`), so cross-run TPOT deltas are weaker than same-run deltas.*

### Isolated 8-visit global decode attention (diagnostic, M4 Pro)

Lower latency (ms) is better:

| Context | Float16 | Prior 4-bit g32 | **RHT-128 4-bit** | **RHT-128 3-bit** | RHT4 vs FP16 / g32 | RHT3 vs FP16 |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 60,000 | 8.33 ms | 3.41 ms | **3.02 ms** | **3.32 ms** | **2.76× faster (-11.4% vs g32)** | **2.51× faster** |
| 120,000 | 16.85 ms | 6.54 ms | **5.74 ms** | **6.14 ms** | **2.94× faster (-12.2% vs g32)** | **2.74× faster** |

### Full 48-visit Neutrino-2 direct decode sweep (diagnostic, median of 25 tokens)

Clean AC-power idle-host run (`verify_neutrino2_gains.py`, diagnostic only, not
an official `mlx-air bench run` row). Lower ms/tok and higher tok/s are better:

| Context | Float16 (FP16 win) | **RHT4 + INT8 (`kv_bits=4`)** | **RHT3 + INT8 (`kv_bits=3`)** | Active KV (16 / 4 / 3-bit) |
| --- | ---: | ---: | ---: | ---: |
| 2,048 | 30.88 ms (32.39 tok/s) | 31.45 ms (31.80 tok/s) | 31.18 ms (32.07 tok/s) | 227.5 / 99.3 / 95.2 MiB |
| 32,768 | 35.56 ms (28.12 tok/s) | **32.67 ms (30.61 tok/s, -8.1%)** | **33.25 ms (30.08 tok/s, -6.5%)** | 1,187.5 / 346.8 / 282.7 MiB |
| 65,536 | 40.36 ms (24.78 tok/s) | **34.58 ms (28.92 tok/s, -14.3%)** | **35.13 ms (28.47 tok/s, -13.0%)** | 2,211.5 / 610.8 / 482.7 MiB |
| **120,000** | 47.92 ms (20.87 tok/s) | **37.66 ms (26.55 tok/s, -21.4%, 1.27×)** | **37.77 ms (26.47 tok/s, -21.2%, 1.27×)** | 3,913.5 / 1,049.6 / 815.1 MiB |
| **131,072 active KV** | 4.465 GB | **1.194 GB (3.74× smaller)** | **0.925 GB (4.83× smaller)** | — |

### Per-visit prefill operations (`chunk=1024`, diagnostic, Neutrino-2)

| Operation (per visit, `chunk=1024`) | Before | After | Delta |
| --- | ---: | ---: | ---: |
| `proj (L6 looped + LoRA)` | 9.29 ms | **7.85 ms** | -1.44 ms (-15.5% lower, better) |
| `out (L6 looped + LoRA)` | 5.30 ms | **4.04 ms** | -1.26 ms (-23.8% lower, better) |
| `experts (L0)` | 31.80 ms | **28.95 ms** | -2.85 ms (-9.0% lower, better) |
| Extrapolated 48-visit linear core | 2,223.6 ms | **1,960.2 ms** | **-263.4 ms (1.13× faster)** |

### 4-seed 60,236-token forced-recall gate (diagnostic, 40 hidden 6-digit codes each)

| Format | Active KV at 60K | Forced recall (raw) | Forced recall (formatted) | Median decode at 60K |
| --- | ---: | --- | --- | ---: |
| Prior 4-bit g32 + FP16 win | 677 MiB | 40/40 (`mean_nll = 0.0007`) | 40/40 (`mean_nll = 0.0002`) | ~36.2 ms |
| **RHT4 + INT8 (`kv_bits=4`)** | **567.9 MiB** | **40/40 (`mean_nll = 0.0003`, worst `0.002`)** | **40/40 (`mean_nll = 0.0002`, worst `0.001`)** | **34.75–34.91 ms** |
| **RHT3 + INT8 (`kv_bits=3`)** | **450.2 MiB** | **40/40 (`mean_nll = 0.0006`, worst `0.007`)** | **40/40 (`mean_nll = 0.0002`, worst `0.002`)** | **34.87–35.61 ms** |

RHT-128 3-bit Lloyd-Max achieved lower raw forced-recall NLL (`0.0006` vs
`0.0007`) than the previous group-32 4-bit format while cutting active 60K KV by
an additional 227 MiB (`677 → 450.2 MiB`).

### Updated comparison with Fermion-KV

| Property | MLX Air `kv_bits=4` (RHT4+INT8) | MLX Air `kv_bits=3` (RHT3+INT8) | Fermion-KV Balanced | Fermion-KV Compact |
| --- | --- | --- | --- | --- |
| Implementation | Open source (Metal + MLX) | Open source (Metal + MLX) | Closed | Closed |
| 131K active KV memory | **1.194 GB** (3.74× vs FP16; **550.8 MiB** official at 58K) | **0.925 GB** (4.83× vs FP16; **450.2 MiB** at 60K) | 1.01 GB | 0.85 GB |
| 58K prefill speed (M4 Pro) | **158.9 s** (`365.6 tok/s`, **1.15×** vs prior baseline) | ~190 s (diagnostic 60.2K) | Up to 1.85× vs FP16 (M5 Air) | Not published |
| Long-context decode vs FP16 (M4 Pro) | **1.09×** at 58K official (36 tok), **1.27×** at 120K direct | **1.27×** at 120K direct (`37.77` vs `47.92 ms/tok`) | Up to 1.35× (M5 Air) | Not published |
| 60K forced needle recall (40 codes) | **40/40** (`0.0003` raw / `0.0002` fmt) | **40/40** (`0.0006` raw / `0.0002` fmt) | Reports strong NIAH | Reports 131K NIAH |
| Speculative decoding parity | Exact (`2.72` tok/step Neutrino-2) | Exact (`2.49` tok/step Neutrino-2) | Supported | Supported |

### Validation signals and reproduction

- **Unit & workspace tests:** `python3 scripts/check_comments.py` (`0` baseline
  lines), `ruff format --check .`, `ruff check .`, `pytest` (`1,363` passed),
  `cargo fmt --check`, `cargo clippy --workspace --all-targets --all-features -- -D warnings`,
  and `cargo test --workspace --all-features` (`308` passed, including
  `host_contention_stops_immediately_and_resumes_once_clear`).
- **Host-only checkpoint validation (`native_packed_checkpoints.sh`):**
  - `FermionResearch/Neutrino-2` + `Neutrino-2-Draft`: `--kv-bits 4` (`KL=0.0229`,
    `argmax=0.9792`, `2.72` tok/step), `--kv-bits 3` (`KL=0.0210`, `argmax=0.9167`,
    `2.49` tok/step), `--kv-bits 16` (`KL=0.0030`, `argmax=0.9792`, `2.54` tok/step).
  - `Inkling-2-Mini-LookAtMyQuant-5.4GB` + distilled drafter: `--kv-bits 4`
    (`KL=0.0044`, `argmax=1.0000`), `--kv-bits 3` (`KL=0.0097`, `argmax=1.0000`,
    `2.01` tok/step).
- **Official HTTP/SSE benchmark reproduction (checked in at
  [`benchmarks/results/long-context-rht-kv/`](../../benchmarks/results/long-context-rht-kv/report.md)):**

```bash
bash scripts/stage-mlx-air.sh --output-dir /tmp/mlx-air-rht-kv
caffeinate -dims /tmp/mlx-air-rht-kv/bin/mlx-air bench run \
  --suite long_context --output-dir benchmarks/results/long-context-rht-kv
```

## Next Steps

1. **Add an optional `long_kv3` runtime configuration to a follow-up benchmark
   suite** to record end-to-end HTTP/SSE serving rows for `MLX_RUNTIME_NATIVE_KV_BITS=3`
   alongside the checked-in `long_kv16` and `long_kv4` results.
2. **Mixed 4-bit K / 3-bit V (`1.060 GB` at 131K, `KL = 0.0126`, `94.9%` top-1)**
   if an intermediate operating point between `kv_bits=4` and `kv_bits=3` is
   desired.
3. **Chunked prefill scheduling without inflating sliding-window pages** to
   capture quad-stream `BM=128` expert throughput (`16.94 ms` at `M=2048`) on
   high-memory Macs without raising the 16 GB Mac window floor.
