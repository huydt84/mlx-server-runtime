---
layout: post
title: "Serving Loyal-6GB (27B Ternary GGUF) at 39.1 ms/tok on Apple M4 Pro: Bit-Trick TQ2_0, MMA Prefill, and Fused Hadamard Kernels"
author: "MLX Air"
date: 2026-12-24
tags: [apple-silicon, mlx, metal, gguf, ternary, hadamard, qwen35, roofline]
excerpt: "Our first correct native MLX execution of LoyalAI/loyal-6gb (26.9B Qwen3.8-27B in a 6.16 GB TQ1_0 GGUF) decoded at 131.04 ms/tok (7.63 tok/s) and prefilled a 69-token prompt in 8.04 s (8.6 tok/s). How lossless GPU TQ1_0-to-TQ2_0 unpacking, FP16 bit-trick Metal kernels (195–229 GB/s), four-regime MMA dispatch, and fused block-1024 Walsh-Hadamard transforms reached 39.08 ms/tok (25.59 tok/s) end-to-end over HTTP/SSE."
---

## Introduction

Our first working native MLX execution of `LoyalAI/loyal-6gb` (a 26.90B-parameter
Qwen3.8-27B hybrid Gated DeltaNet + full-attention model stored as a single
6.16 GB GGUF) produced exact reasoning and arithmetic output at 5.73 GiB active
memory, and decoded at **131.04 ms/tok (7.63 tok/s)** — while prefilling a
69-token prompt took **8,038.2 ms (8.6 tok/s)**.

On an Apple M4 Pro (24 GiB unified memory, `applegpu_g16s`), a 6.16 GB model
should not take 131 ms to emit a single token or 8 seconds to read 69 tokens.
Measuring the machine directly set the hardware ceilings before we tuned a
single line of Metal:

| Hardware measurement (`Apple M4 Pro`, 24 GiB, 17.76 GiB working set) | Measured value |
|---|---:|
| Device-copy bandwidth (R+W 512 MiB) | **208.4 GB/s** |
| MLX FP16 matvec read bandwidth (128 MiB) | **186.7 GB/s** |
| FP16 GEMM (`4096 × 4096 × 4096`) | **6.04 TFLOPS** |
| BF16 GEMM (`4096 × 4096 × 4096`) | **6.03 TFLOPS** |

Counting bytes read per decode token on `LoyalAI/loyal-6gb` gives the exact
roofline:

- 400 `TQ1_0` decoder weights (54 bytes / 256 weights = 1.6875 bpw): **5.134 GB**
- 1 `Q3_K` output head (`248,320 × 5,120`): **0.546 GB**
- 96 F16 `ssm_alpha`/`ssm_beta` + 353 F32 norms and conv1d weights: **0.056 GB**
- 48 Gated DeltaNet float32 recurrent states (`48 × 48 × 128 × 128 × 4 B` R+W): **0.302 GB**
- Total short-context traffic per `c=1` decode token: **~6.04 GB/token**

At 208.4 GB/s measured copy bandwidth, the `c=1` decode floor is **29.0 ms/tok
(34.5 tok/s)** (or **32.4 ms/tok = 30.9 tok/s** at 186.7 GB/s matvec bandwidth).
Decoder prefill executes **48.65 GFLOPs/token**, giving a peak compute ceiling
of **124.1 tok/s** at 6.04 TFLOPS. Our baseline was running at **22% of decode
bandwidth ceiling** and **7% of prefill compute ceiling**.

This post covers how we implemented native single-file GGUF serving for
`LoyalAI/loyal-6gb` (with its `explicit-post` Hadamard rotation and embedded
BPE tokenizer), why base-3 `TQ1_0` decoding stalled on Apple Silicon, the
experiments we rejected, and how lossless GPU-unpacked `TQ2_0` bit-trick
kernels and MMA prefill closed the gap to **39.08 ms/tok (25.59 tok/s)** over
HTTP/SSE.

## Benchmark and Profiling Setup

We separated microbenchmarks, direct model-step checks, and fair end-to-end
HTTP/SSE measurements:

- **Direct microbenchmarks and kernel ablations** measured individual Metal
  kernels on the model's exact fused projection shapes (`34,816 × 5,120`,
  `5,120 × 17,408`, `5,120 × 6,144`, `248,320 × 5,120`) across 10-call batched
  `mx.eval` loops (median of 15 iterations after warmup).
- **Direct model-step parity and progression checks** ran `LoyalAI/loyal-6gb`
  through `build_native_artifacts(..., execution_mode="serial")` on a fixed
  69-token arithmetic prompt, a 512-token prompt, and `c=4`/`c=8` decode
  batches, verifying `float16`/`bfloat16` logit and greedy-token parity against
  the `float32` baseline.
- **Fair end-to-end serving benchmark** ran the official `loyal_gguf` suite
  defined in `benchmarks/config/default.toml` through the Rust gateway and
  Python `native-mlx` `overlap` worker, with profiling disabled and checked-in
  artifacts at [`benchmarks/results/loyal-6gb-gguf-roofline/results.json`](../../benchmarks/results/loyal-6gb-gguf-roofline/results.json)
  (and `report.md`).
- **End-to-end host validation** ran
  `bash mlx-host-validation/scripts/native_loyal_6gb.sh`, checking readiness,
  non-streaming arithmetic (`126`), SSE streaming, `qwen3_coder` tool calling
  (`get_weather({'city': 'Lisbon'})`), mid-stream cancellation, follow-up
  recovery, and `/metrics` KV page reclamation.

## Runtime Improvements

### Direct GGUF v3 Loading, Embedded Tokenizer, and GDN Head Un-Tiling

`LoyalAI/loyal-6gb` ships as one `.gguf` file with no `config.json`,
`tokenizer.json`, or `tokenizer_config.json`. We added a pure-Python + `mmap`
GGUF v3 reader (`python/mlx_worker/native_mlx/gguf.py`) that parses the 11 MB
header in **54.7 ms**, synthesizes a `Qwen3_5ForConditionalGeneration` config
(dropping `qwen35.nextn_predict_layers = 1` from `block_count = 65` to yield
the 64 trunk layers), and builds an `mlx_lm`-compatible `TokenizerWrapper`
with `BPEStreamingDetokenizer` and auto-inferred `qwen3_coder` tool parser
directly from `tokenizer.ggml.*` metadata in **626 ms** (verified bit-exact
against Qwen3.5's `tokenizer.json` on English, code, Unicode NFC, `<think>`,
and `<tool_call>` markers).

Two Qwen3.5 GGUF subtleties matter for correctness:

1. **`prism.hadamard.sign_mode = "explicit-post"`:** Folded weights satisfy
   `W_f = W * H * D`, so activations must apply the normalized block-1024
   Walsh-Hadamard transform *before* multiplying by the per-width `±1` signs
   (`D * (H * x)`), the reverse of `prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`'s
   `"explicit"` mode (`H * (D * x)`).
2. **`prism.hadamard.gdn_v_grouped = true` and `ssm_a`:** `llama.cpp`'s
   converter permutes Gated DeltaNet V heads from grouped `(16, 3, 128)` to
   tiled `(3, 16, 128)` on `attn_qkv` V rows, `attn_gate`, `ssm_alpha`,
   `ssm_beta`, `ssm_a`, `ssm_dt.bias`, and `ssm_conv1d` V channels, while
   leaving Hadamard-folded `ssm_out.weight` in grouped order. Because
   `mlx_lm.models.gated_delta.gated_delta_update` already uses grouped order,
   `qwen3_5_gguf.py` un-tiles those seven tensors once at load time (and
   converts `ssm_a = -exp(A_log)` into `A_log = log(-ssm_a)`), avoiding any
   runtime permutation.

### Activation Precision Parity (`float16` vs `bfloat16` vs `float32`)

All norms and `conv1d` weights in `loyal-6gb.gguf` are stored as `float32`,
which kept our baseline residual stream and KV cache in `float32`. Before
switching to 16-bit activations and KV cache, we checked logit and 48-token
greedy parity against `float32` on two real prompts (arithmetic and tool
calling):

| Activation & norm dtype | Math max logit diff | Math greedy match | Tool max logit diff | Tool greedy match | Decision |
|---|---:|---:|---:|---:|---|
| `float32` (baseline) | `0.0000` | `48/48` | `0.0000` | `48/48` | Reference |
| **`float16`** | **`0.0024`** | **`48/48`** | **`0.0044`** | **`48/48`** | **Kept** (2× smaller KV, native `half2`/MMA) |
| `bfloat16` | `0.0304` | `28/48` | `0.0527` | `48/48` | **Rejected** (7-bit mantissa drifted at token 28) |

### Fused Projection Banks and Batched Load Flushes

All 400 `TQ1_0` projections share only three sign vectors (`5120`, `6144`,
`17408`). Concatenating parallel projections along row axis 0 at load time
(`in_proj_qkv + in_proj_z -> in_proj_qkvz`, `in_proj_a + in_proj_b ->
in_proj_ab`, `q_proj + k_proj + v_proj -> qkv_proj`, `gate_proj + up_proj ->
gate_up_proj`) cut ternary matmul launches per step from **400 to 256** and
Hadamard rotations from **400 to 192**.

One load-time regression showed up during optimization: calling `mx.eval()`
inside per-tensor GPU unpacking and per-bank concatenation created 576
synchronous CPU-GPU flushes and strided CPU byte copies, raising load time
from **5.02 s** to **14.17 s**. Moving raw 54-byte `TQ1_0` parsing directly
into the GPU unpack kernel (`ggml_tq1_0_raw_to_tq2_0`) and batching GPU
evaluations reduced load time to **12.97 s** (the remaining time is dominated
by `mmap` page faults and bank concatenation copies of 6.27 GB).

## Cache / Kernel Improvements

### Why Base-3 `TQ1_0` Stalled — and Why Lossless `TQ2_0` Hit 195–201 GB/s

Baseline profiling on the fused `gate_up` shape (`34,816 × 5,120`) exposed the
dominant bottleneck immediately: our scalar `TQ1_0` matvec sustained only
**45.1 GB/s (`0.833 ms`)** — 21.6% of hardware copy bandwidth. A load-only
ablation with contiguous `uint4` planes reached **215.0 GB/s (`0.175 ms`)**,
proving the stall was decode ALU and lookup contention, not DRAM.

We ran a controlled kernel ablation on `(34,816, 5,120)` (`M=1`, median of 15
batched runs):

| Kernel variant on `(34,816 × 5,120)`, `M=1` | Weight size | Latency (lower is better) | Effective BW (higher is better) | Verdict |
|---|---:|---:|---:|---|
| Baseline `TQ1_0` scalar arithmetic (`f32`) | 37.60 MB | `0.833 ms` | 45.1 GB/s | Baseline |
| `TQ1_0` 10-bit `ushort` TG LUT (`512 B`) | 37.60 MB | `0.502 ms` | 75.0 GB/s | **Rejected** (`uint -> half` cast bound) |
| `TQ1_0` `constant` LUT (`8L/row`) | 37.60 MB | `0.423 ms` | 88.8 GB/s | **Rejected** (divergent constant-cache stalls) |
| `TQ1_0` `half4` TG LUT (`4L/blk`) | 37.60 MB | `0.320 ms` | 117.6 GB/s | **Rejected** (TG-memory LUT contention) |
| `TQ1_0` `half4` TG LUT (`16L/blk`, `rps=4`) | 37.60 MB | `0.289 ms` | 130.1 GB/s | Best `TQ1_0`, still 62% ceiling |
| `TQ2_0` naive `half(v & 3u)` casts (`2.0625 bpw`) | 45.96 MB | `0.480 ms` | 95.8 GB/s | **Rejected** (`uint -> half` cast bound) |
| Built-in `mx.quantized_matmul(bits=2, g=128)` | 50.14 MB | `0.323 ms` | 155.1 GB/s | **Rejected** (`+1.71 GB` RAM, slower at `M=1`) |
| **`TQ2_0` `0x64006400u` `half2` bit-trick (`4L/blk`)** | **45.96 MB** | **`0.235 ms`** | **195.4 GB/s** | **Kept** (93.7% copy ceiling, lossless) |

The winning representation (`TQ2_0`, 66 bytes / 256 weights = 2.0625 bpw,
`+1.14 GiB` total weight residency) is a **100% bit-exact lossless** unpack of
`TQ1_0` performed on GPU at load time. Each `uint32` stores 8 even trits (`0, 1,
2`) in bits `0..15` and 8 odd trits in bits `16..31`. In IEEE-754 FP16,
`0x6400` encodes `1024.0h`, so `as_type<half2>(((v >> 2k) & 0x00030003u) |
0x64006400u) + half2(-1025.0h)` decodes two consecutive weights in `{-1, 0,
+1}` using pure bitwise + FP16 ALU with zero LUTs and zero integer-to-half
casts. For `5,120`-row matrices (`down_proj`, `out_proj`, `o_proj`), switching
to `sg=4, L=16, rps=2` raised `down_proj` (`5,120 × 17,408`) to **201.4 GB/s
(`0.114 ms`, 96.6% of copy ceiling)**.

### Fixing the `c=4` Register-Spill Cliff and Adding MMA Prefill

Our first multi-token `TQ2_0` kernel kept `half2 xv[TOKENS][32]` in registers.
At `M=1` that used 32 registers and ran at 195 GB/s; at `M=4` it allocated 128
registers per thread, spilled to local memory, and dragged `c=4` decode down to
**270.10 ms/step (14.81 agg tok/s)** — 6.2× slower per step than `c=1`.

Separating `TQ2_0` into four dispatch regimes eliminated the spill and unlocked
hardware MMA across prefill and higher concurrency:

- **`M == 1`**: register-cached `half2` matvec (`0.235 ms` on `34,816 × 5,120`).
- **`2 <= M <= 4`**: streaming `g`-loop `ggml_tq2_0_matvec_multi` (`0.667 ms`,
  2.14 TFLOPS on `M=4`), cutting end-to-end `c=4` step time from **270.10 ms**
  to **117.52 ms (34.04 agg tok/s — 2.30× faster)**.
- **`5 <= M <= 8`**: `8 × 64` `simdgroup_matrix` MMA (`ggml_tq2_0_mma_m8`),
  reaching **3.65 TFLOPS (`0.781 ms`)** at `M=8` vs `1.805 ms` for matvec
  (**2.31× faster**), delivering **46.47 agg tok/s** at `c=8`.
- **`M > 8`**: `32 × 32 × 32` `simdgroup_matrix` (`half8x8 -> float8x8`) MMA
  (`ggml_tq2_0_mma`), reaching **4.88 TFLOPS (80.8% of the 6.04 TFLOPS FP16
  GEMM ceiling)** at `M=512` and speeding up 512-token prefill to **98.5 tok/s**.

### Vectorized `Q3_K` Output Head (`lm_head`) and Fused FWHT-1024

- **`Q3_K` `lm_head` (`248,320 × 5,120`):** Baseline scalar `Q3_K` took
  **10.825 ms (50.5 GB/s)** — almost a quarter of the optimized step budget.
  Pre-decoding the 16 6-bit sub-block scales into `float16` at load time
  (`+89 MB`, `635.7 MB` total) and applying the same `0x64006400u` `half2`
  bit-trick (`- 1028.0h` with `hmask` bit shifted into bit 2) at `sg=4, L=16,
  rps=2` cut `lm_head` latency from **10.825 ms to 2.778 ms (228.8 GB/s —
  3.90× faster)**.
- **Fused block-1024 Walsh-Hadamard (`FWHT1024`):** Replacing `mx.hadamard_transform`
  + `* signs` + cast (`26.9 µs` per 5120-wide vector) with a single-barrier
  128-thread in-register + `simd_shuffle_xor` Metal kernel dropped standalone
  cost to **11.2 µs (2.4× faster)**, and fusing it into `RMSNorm`, `SwiGLU`,
  `sigmoid` gate, and `RMSNorm128 * SiLU` removed all standalone rotation
  launches. Noticeably, fusing the final 64 attention/GDN output rotations gave
  a **null result on `c=1` decode** (`43.57 ms` -> `43.92 ms`, within ±1% noise),
  confirming `c=1` had already hit the memory-bandwidth wall.

## Results

### Direct Model-Step Progression (`serial`, Apple M4 Pro 24 GiB)

These measurements isolate the native `Qwen3_5ForCausalLM` forward pass on
`LoyalAI/loyal-6gb` (lower ms is better; higher tok/s is better):

| Metric | Baseline (`F32` + `TQ1_0`) | Optimized v1 (spilled `M=4`) | Optimized final (`F16` + `TQ2_0` + MMA + `Q3_K`) | Improvement |
|---|---:|---:|---:|---|
| Active weight memory | `5.73 GiB` | `6.87 GiB` | `6.87 GiB` | `+1.14 GiB` (lossless `TQ2_0` + `Q3_K` scales) |
| KV cache dtype | `float32` | `float16` | `float16` | **2× KV capacity** |
| Prefill (69 tokens) | `8,038.2 ms` (`8.6 tok/s`) | `989.6 ms` (`69.7 tok/s`) | **`987.7 ms` (`69.9 tok/s`)** | **8.1× faster** |
| Prefill (512 tokens) | ~`60,000 ms` (~`8.5 tok/s`) | `5,214.2 ms` (`98.2 tok/s`) | **`5,199.4 ms` (`98.5 tok/s`)** | **11.5× faster** |
| Decode `c=1` median TPOT | `131.04 ms` (`7.63 tok/s`) | `43.59 ms` (`22.94 tok/s`) | **`43.57 ms` (`22.95 tok/s`)** | **3.01× faster** |
| Decode `c=4` median step | — | `270.10 ms` (`14.81 agg tok/s`) | **`117.52 ms` (`34.04 agg tok/s`)** | **2.30× faster** vs v1 |
| Decode `c=8` median step | — | — | **`172.17 ms` (`46.47 agg tok/s`)** | `5.81 tok/s/req` |

### Official End-to-End HTTP/SSE Benchmark (`mlx-air bench run`)

Recorded with `suite = loyal_gguf` (`overlap` execution mode, profiling off) in
[`benchmarks/results/loyal-6gb-gguf-roofline/results.json`](../../benchmarks/results/loyal-6gb-gguf-roofline/results.json).
Lower ms is better; higher tokens/s is better. **Bold** values are each
workload's primary metric.

| Workload | Primary metric | Mean / Median | Min–Max | CV | Request p95 | Secondary highlights |
|---|---|---:|---:|---:|---:|---|
| `decode_128_c1` | **TPOT (ms)** | **39.08 ms** (`25.59 tok/s`) | `38.74–39.42 ms` | 1.23% | `39.56 ms` | TTFT `1,337.0 ms`, agg `20.20 tok/s` |
| `interactive_stream_c1` | **TTFT (ms)** | **1,216.8 ms** | `1,192.0–1,241.5 ms` | 2.88% | `1,375.4 ms` | TPOT `40.03 ms` (`24.98 tok/s`, CV 0.01%) |
| `steady_short_c4` | **Agg output (tok/s)** | **14.06 tok/s** | `13.54–14.58 tok/s` | 5.23% | — | TTFT `4,067.4 ms`, TPOT `161.5 ms` |
| `cold_prefill_2k_c1` | **TTFT (ms)** | **34,453.7 ms** | `33,442.3–35,465.2 ms` | 4.15% | `37,555.2 ms` | TPOT `44.57 ms` (`22.44 tok/s`) |

In `overlap` mode over HTTP/SSE, `decode_128_c1` drops a further **4.5 ms/tok**
below serial (`43.57 ms -> 39.08 ms`, **25.59 tok/s**), sustaining **184.5 GB/s**
end-to-end effective bandwidth across `6.27 GB` `TQ2_0` weights, `0.64 GB`
`Q3_K` `lm_head`, and `0.30 GB` Gated DeltaNet state R+W — **88.5% of M4 Pro's
208.4 GB/s measured copy bandwidth** and **98.8% of MLX's 186.7 GB/s FP16
matvec bandwidth**.

Note that `steady_short_c4` shows `CV = 5.23%` (slightly above the 5.0%
calibration target) and includes full prefill + decode queueing under
closed-loop load, so it should be treated as directional rather than calibrated.

### Reproduction and Validation

```bash
# Unit tests (GGUF parser, TQ1_0/TQ2_0/Q3_K/Q2_K kernels, fused FWHT1024, synthetic model)
cd python && uv run pytest tests/test_native_mlx_gguf_loyal.py tests/test_native_mlx_qwen3_5.py

# End-to-end host validation (readiness, non-stream, SSE stream, qwen3_coder tool call, cancel, /metrics)
bash mlx-host-validation/scripts/native_loyal_6gb.sh

# Official benchmark suite
MLX_AIR_GATEWAY_EXECUTABLE="$PWD/target/debug/mlx_runtime_gateway" \
MLX_AIR_DEFAULT_BENCHMARK_CONFIG="$PWD/benchmarks/config/default.toml" \
MLX_AIR_INVOCATION_DIRECTORY="$PWD" \
uv --directory python run python -m mlx_benchmark run \
  --suite loyal_gguf --output-dir benchmarks/results/loyal-6gb-gguf-roofline
```

## Next Steps

1. **Chunked Gated DeltaNet prefill (`cold_prefill_2k_c1`):** While 512-token
   prefill runs at 98.5 tok/s, 2K cold prefill averaged `34.45 s` (~60 tok/s)
   because `gated_delta_update` runs sequentially across 1,024-token chunks in
   48 layers alongside full attention. Replacing sequential recurrence on long
   prefills with chunkwise WY-representation Gated DeltaNet will target the
   2K+ TTFT gap directly.
2. **Direct fused GPU load (reducing cold startup from 13.0 s to ~4 s):**
   Unpacking `TQ1_0` slices directly into pre-allocated fused bank buffers
   eliminates the second 6.27 GB copy inside `_fuse_parallel_banks`.
3. **Optional 1.6875 bpw `TQ1_0` low-RAM mode:** On 16 GiB Macs where saving
   1.14 GiB of weight RAM matters more than ~15% decode speed, exposing a
   config toggle for the `16L/blk` `TQ1_0` TG-LUT kernel (`130 GB/s`) keeps
   weights at `5.73 GiB`.
