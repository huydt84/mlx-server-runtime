---
layout: post
title: "Accelerating Supertonic 3 Text-to-Speech on Apple M4 Pro: Fused Metal Kernels, Ragged Multi-Chunk Batching, FP16, and Fast Opus"
author: "MLX Air Team"
date: 2026-12-25
tags: [performance, tts, supertonic, audio, metal, kernels, batching]
excerpt: "Synthesizing a 4,096-character response with Supertonic 3 took 6.72 seconds end-to-end (4.22 s in MLX plus 2.50 s in FFmpeg Opus), and a 6-chunk Vietnamese note took 817 ms. Moving TextEncoder, Denoiser, and Vocoder to FP16 with FP32 kernel reductions, fusing edge-padded depthwise Conv1d + LayerNorm and split-RoPE in Metal, batching length-sorted chunks without padding leakage, and tuning libopus cut total latency by 1.83x to 2.36x and halved resident weights from 397.6 MB to 207.6 MB."
---

**Table of contents**

- [Introduction](#introduction)
- [Benchmark and Profiling Setup](#benchmark-and-profiling-setup)
- [The M4 Pro Roofline for Supertonic 3](#the-m4-pro-roofline-for-supertonic-3)
- [Runtime Improvements](#runtime-improvements)
- [Cache and Kernel Improvements](#cache-and-kernel-improvements)
- [What We Tried and Rejected](#what-we-tried-and-rejected)
- [Results](#results)
- [Next Steps](#next-steps)

## Introduction

A 4,096-character English reply took **6,724.0 ms** end-to-end on an Apple M4 Pro (`4,223.2 ms` in MLX synthesis plus `2,500.8 ms` in FFmpeg OGG/Opus encoding), and a 6-chunk Vietnamese message took **817.3 ms** (`544.8 ms` MLX plus `272.5 ms` Opus). Because a standalone text-to-speech instance serves requests one at a time, any queued caller waits behind the full synthesis and encode duration.

The initial Supertonic 3 implementation (`ambassadia/supertonic-3-mlx`) prioritized graph correctness and strict weight loading over throughput: all 99.21M parameters ran in eager `float32` (`397.6 MB` resident), every Euler denoising step called synchronous `mx.eval(latent)`, every chunk recomputed static voice-style and time projections, and multi-chunk texts iterated strictly one chunk at a time.

Before changing code, we asked three questions:

1. Where do the milliseconds go across Supertonic 3's four networks (`DurationPredictor`, `TextEncoder`, `Denoiser`, `Vocoder`) and OGG/Opus encoding?
2. Which memory, graph, and Metal kernel optimizations speed up single-chunk and multi-chunk workloads without breaking determinism or speech intelligibility across English, Vietnamese, and Japanese?
3. How much precision reduction (`float16`, `bfloat16`, `int8`, approximate GELU) can an 8-step flow-matching denoiser and 44.1 kHz vocoder tolerate before degrading audio quality?

## Benchmark and Profiling Setup

All measurements ran on the same Apple M4 Pro (16-core GPU, 24 GB unified memory, AC power, MLX `0.32.4`) against `ambassadia/supertonic-3-mlx` with the worker's 256 MiB MLX cache limit (`mx.set_cache_limit(256 * 1024 * 1024)`), `DENOISING_STEPS = 8`, `NOISE_SEED = 0`, and identical `spell_numbers` / `split_text` / `LANGUAGE_PACING` preprocessing.

- **Workloads (voice `F1`):**
  - `en_short`: 76 chars, 1 chunk, `9.39 s` audio (English with time and currency).
  - `en_medium`: 296 chars, 2 chunks, `29.56 s` audio (English financial summary).
  - `vi_medium`: 253 chars, 6 chunks (`max_chars=90`, `speed=1.55`), `34.44 s` audio (Vietnamese with dates, currency, percentages, and English terms).
  - `ja_medium`: 93 chars, 1 chunk (`max_chars=120`), `20.66 s` audio (Japanese with dates, yen, and time).
  - `en_long_4k`: 3,870 chars, 20 chunks, `341.81 s` audio (near the 4,096-character API ceiling).
- **Comparison methodology:** standalone baseline (`1c954ae` eager FP32 + default FFmpeg `libopus`) and optimized candidate measured on an idle GPU after warmup, reporting median of 7 runs (5 runs for `en_long_4k`) separately for neural inference (`synth_ms`) and OGG/Opus encoding (`opus_ms`).
- **Quality and parity gates:** bit-exact repeat determinism (`np.array_equal` across repeated calls), finite output across all 10 preset voices (`F1`–`F5`, `M1`–`M5`), phase-invariant log-magnitude STFT spectral difference (dB), and transcription parity through `mlx-community/whisper-large-v3-turbo-asr-fp16` on encoded OGG/Opus clips.
- **Scope disclosure:** `mlx-air bench run` currently covers chat/text suites only, so these TTS latency tables come from a standalone same-machine harness rather than a checked-in `benchmarks/results/` suite. End-to-end HTTP serving, determinism, cancellation, privacy, and metrics were validated separately through `mlx-host-validation/scripts/native_speech_synthesis.sh`. Diagnostic op-level timings are reported separately from the end-to-end table.

## The M4 Pro Roofline for Supertonic 3

Inspecting the safetensors checkpoint shows where the parameters and work live:

| Network | Tensors | Parameters | FP32 Size | FP16 Size | Role per Chunk |
| --- | ---: | ---: | ---: | ---: | --- |
| `duration_predictor` | 98 | 0.86M | 3.46 MB | kept FP32 | 1 pass (`mx.exp` duration) |
| `text_encoder` | 146 | 9.00M | 36.00 MB | 18.00 MB | 1 pass (character + style) |
| `vector_estimator` | 351 | 64.00M | 256.01 MB | 128.01 MB | **8 Euler steps, CFG `B=2`** |
| `vocoder` | 103 | 25.34M | 101.35 MB | 50.68 MB | 1 pass at `6×` latent rate |
| **Total** | **698** | **99.21M** | **396.83 MB** | **200.15 MB** | — |

At `L = 150` latent frames (`~10.4 s` clip, `B = 2` CFG -> `N = 300` tokens):

- **Denoiser (`vector_estimator`):** 28 `ConvNeXtBlock(512 -> 2048 -> 512)` blocks account for `58.72M` of its `64.00M` parameters (`91.7%`). Each Euler step executes ~`37.3 GFLOPs` and reads `248.8 MB` of weights in FP32 (`124.4 MB` in FP16). Across 8 steps, the baseline read `1.99 GB` of weights per chunk — and `39.8 GB` across a 20-chunk 4K-character request.
- **Vocoder (`WaveformDecoder`):** 10 causal `ConvNeXtBlock(512 -> 2048 -> 512, k=7)` blocks plus `WaveformHead` at `6L = 900` frames execute ~`45.4 GFLOPs`.
- **Op-level diagnostic profile (baseline eager FP32, `L = 150`):**
  - `DurationPredictor`: `~3.1 ms`
  - `TextEncoder`: `~2.0 ms`
  - `Denoiser` 8 steps: `~14.2 ms/step × 8 = ~113.6 ms` (`~78%` of ML time)
  - `Vocoder`: `~14.0 ms` (`~10%` of ML time)
  - Inside each `ConvNeXtBlock`, unfused `EdgePaddedConv` + `LayerNorm` consumed `0.168 ms` (`×28 = 4.70 ms/step`) while `pwconv1 + GELU + pwconv2 + gamma + residual` consumed `0.756 ms` (`×28 = 21.17 ms/step` isolated).

## Runtime Improvements

### Removing per-step host syncs and precomputing static projections

The baseline `Denoiser.__call__` called `mx.eval(latent)` on every Euler step, stalling CPU-to-GPU submission 8 times per chunk. Replacing it with `mx.async_eval(latent)` keeps the Metal command queue fed across all 8 steps and into the vocoder.

At checkpoint load and voice registration (`SupertonicNetworks._prepare_fast_inference` and `prepare_voices`), we eliminate redundant work that previously ran on every chunk:

- **Voice style K/V cache:** All 10 preset voices (`F1`–`F5`, `M1`–`M5`) plus the unconditional style tokens are projected once for both `TextEncoder` attention layers and all four `VectorField` `StyleConditioning` blocks.
- **Time-conditioning biases:** `TimeEncoder(step / 8)` and all four `TimeConditioning.linear` projections are precomputed into an `8 × 4` table at startup.
- **Absent-text K/V projections:** Instead of running `W_key` and `W_value` on `B = 2` for the broadcast unconditional text token, the single token's K/V is projected once at startup and broadcast.
- **Per-chunk RoPE tables:** Fractional rotary angles `(arange(L) / L) * theta` were previously recomputed 32 times per chunk (4 `TextConditioning` blocks × 8 steps). They are now computed once per batch in `float32`.
- **Algebraic weight folding:** Each `ConvNeXtBlock.gamma` is folded into `pwconv2.weight` and `pwconv2.bias`, `FrozenBatchNorm` running stats are folded into a single affine `x * scale + shift`, and `Vocoder.normalizer.scale` is folded into `latent_std`.

### Length-sorted ragged multi-chunk batching with Vocoder sub-batching

Vietnamese (`max_chars=90`) splits a short paragraph into 6 chunks (`L ≈ 79`), and a 4,096-character English request splits into 20 chunks. Running one chunk at a time re-reads the entire 64M-parameter denoiser 48 to 160 times per request and underutilizes M4 Pro GEMM tiles at `B × L ≈ 158`.

`SupertonicEngine._synthesize_batched` predicts durations across chunks, sorts chunks by latent length `L` to minimize padding waste, and packs them into batches bounded by both chunk count (`MAX_DENOISER_BATCH = 6`) and total padded latents (`MAX_BATCH_LATENTS = 768`). Exact single-chunk equivalence is preserved across padded batches by:

1. Passing a per-row `lengths` int32 vector into the fused depthwise-conv kernel so each row edge-clamps at `[0, lengths[b] - 1]`.
2. Computing per-row fractional RoPE tables (`arange(L_max) / L_b`) and passing an additive `(2K, 1, 1, T_max)` mask to `mx.fast.scaled_dot_product_attention` for text cross-attention.
3. Running the strictly causal `Vocoder` in bounded sub-batches (`MAX_VOCODER_BATCH = 2`, checking `should_cancel` between sub-batches) so right-padding never leaks into earlier frames while capping peak activation memory.

### FFmpeg libopus compression level

Once MLX synthesis dropped below 100 ms on short clips and 2.5 s on 4K-character clips, FFmpeg's default `libopus` setting (`-compression_level 10`) accounted for 40–50% of total request latency (`89.5 ms` on `en_short`, `2,500.8 ms` on `en_long_4k`). Setting `-compression_level 0` in `python/mlx_worker/audio_codec.py` reduced Opus encoding time by **2.48×** on `en_short` (`89.5 ms -> 36.1 ms`) and **6.19×** on `en_long_4k` (`2,500.8 ms -> 404.2 ms`), with only `+4.4%` larger output files and identical Whisper transcription output.

## Cache and Kernel Improvements

### Fused Metal `edge_dwconv_layernorm` kernel

`mx.pad(..., mode="edge")` followed by `nn.Conv1d(groups=C)` and `nn.LayerNorm(C)` allocated a padded copy and made six full DRAM passes per `ConvNeXtBlock` (234 executions per chunk across Denoiser and Vocoder).

`fused_edge_dwconv_layernorm` in `python/mlx_worker/supertonic/kernels.py` fuses all three operations into a single Metal kernel:

- Pre-transposes depthwise weights to `(K, C)` so 128 threads (`4` contiguous channels per thread for `C = 512`) perform coalesced `float4` loads.
- Clamps each dilated tap `t_eff + (k * dilation - left_pad)` to `[0, lengths[b] - 1]` in registers with zero padding buffer allocation.
- Accumulates depthwise convolutions and computes the LayerNorm `simd_sum` mean/variance reduction in `float32` inside threadgroup memory before writing `float16` output once.
- Microbenchmark (`B = 2, L = 150, K = 5`): **`0.107 ms`** vs `0.168 ms` unfused (**1.57× faster**), with `< 1e-4` error in FP32 unit tests across ragged batch lengths.

### Fused Metal `split_rope` kernel and compiled elementwise ops

`TextAttention` previously executed `_split_heads` (transpose view), `mx.split`, four trig elementwise ops, and `mx.concatenate` on every attention layer. `fused_split_rope` reads contiguous `(B, L, H × D)` directly from `W_query(x)`, applies fractional RoPE in `float32`, and writes contiguous `(B, H, L, D)` in one dispatch (`0.112 ms` vs `0.171 ms` eager at `B = 12, L = 90`, **1.53× faster**).

`nn.gelu` and `WaveformHead`'s `PReLU` are wrapped in `mx.compile(..., shapeless=True)` so they fuse cleanly across arbitrary chunk lengths without recompilation, and `ConvNeXtBlock.forward_fast` folds the residual addition into `mx.addmm(x + pwconv2.bias, hidden, pwconv2.weight.T)`.

### Mixed precision (`FP16` weights with `FP32` reductions and duration)

Casting `TextEncoder`, `Denoiser`, and `Vocoder` to `float16` while keeping `DurationPredictor` in `float32` (3.5 MB, uses `mx.exp`) and accumulating `edge_dwconv_layernorm` / `split_rope` in `float32` halved resident active weights (**`397.6 MB -> 207.6 MB`, 1.92× smaller**) and cut memory bandwidth and GEMM latency across every workload while maintaining `0.76–1.14 dB` phase-invariant STFT spectral difference and Whisper transcription parity.

## What We Tried and Rejected

| Experiment | Measured Result | Verdict & Reason |
| --- | --- | --- |
| `mx.compile(vf, shapeless=True)` on full `VectorField` | `ValueError: Slice/Split cannot infer output shapes` | **Rejected.** MLX shapeless compile cannot trace `mx.pad(..., mode="edge")`, `mx.split`, or `CustomKernel`. Kept `shapeless=True` only for `GELU` and `PReLU`. |
| `bfloat16` for Denoiser + Vocoder + TextEncoder | `en_short` waveform SNR `2.58 dB`, `vi_medium` `3.70 dB`, max abs diff `0.51` | **Rejected.** 7-bit mantissa is too coarse for 8-step Euler diffusion and 44.1 kHz waveform synthesis. |
| `nn.gelu_fast_approx` (`sigmoid(1.702x)`) | `en_short` SNR `-1.40 dB`, STFT diff `8.448 dB` (vs `0.77 dB` exact GELU) | **Rejected.** Approximation error compounds across 28 ConvNeXt blocks × 8 steps. |
| `INT8` affine quantization (`bits=8, group_size=64`) on `VectorField` MLPs | `vi_medium`: `502.9 ms` vs `324.5 ms` FP16; `en_long_4k`: `3,719.6 ms` vs `3,279.2 ms`; STFT diff degraded to `2.318 dB` | **Rejected.** At batched `M = 600–1400`, FP16 MMA beats `quantized_matmul` dequant overhead and keeps better spectral fidelity. |
| Unbounded `Vocoder` batching (`K = 6` on 4K text) | Standalone peak memory jumped to `~1,400–1,700 MB` from `6×` upsampled `(K, 1500, 2048)` buffers | **Rejected.** Sub-batching the vocoder to `MAX_VOCODER_BATCH = 2` kept full speed while lowering peak memory to `1,150.6 MB`. |

## Results

Same-machine, idle-GPU comparison on Apple M4 Pro (`ambassadia/supertonic-3-mlx`, 256 MiB MLX cache cap, median of 7 runs / 5 runs for `en_long_4k`). Lower latency (ms) and lower memory (MB) are better; higher RTFx throughput is better.

| Workload | Audio (s) | Base ML (ms) | Opt ML (ms) | ML Speedup | Base Opus (ms) | Opt Opus (ms) | Base Total (ms) | Opt Total (ms) | Total Speedup | Opt ML RTFx | Base Peak (MB) | Opt Peak (MB) | STFT Diff (dB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en_short` (1 chk) | 9.39 | 130.6 | **83.8** | **1.56×** | 89.5 | **36.1** | 220.1 | **119.9** | **1.83×** | 112.1× | 609.1 | **557.2** | 0.91 |
| `en_medium` (2 chk) | 29.56 | 370.8 | **268.4** | **1.38×** | 242.3 | **58.1** | 613.1 | **326.5** | **1.88×** | 110.1× | 852.0 | 1,182.6 | 0.81 |
| `vi_medium` (6 chk) | 34.44 | 544.8 | **326.4** | **1.67×** | 272.5 | **62.7** | 817.3 | **389.1** | **2.10×** | 105.5× | 567.2 | 1,108.9 | 0.76 |
| `ja_medium` (1 chk) | 20.66 | 240.7 | **154.8** | **1.56×** | 182.8 | **48.9** | 423.5 | **203.6** | **2.08×** | 133.5× | 843.2 | **831.5** | 0.99 |
| `en_long_4k` (20 chk) | 341.81 | 4,223.2 | **2,448.0** | **1.73×** | 2,500.8 | **404.2** | 6,724.0 | **2,852.2** | **2.36×** | 139.6× | 902.5 | 1,150.6 | 1.14 |

- **Resident active model memory:** `397.6 MB` baseline -> **`207.6 MB`** optimized (**1.92× smaller**, saving `190.0 MB` resident; one-time model load/prepare time increased from `61.4 ms` to `443.9 ms` due to static folding and precomputing all 10 voice style caches).
- **Whisper Large-V3-Turbo parity:** `vi_medium` produced character-for-character identical transcription between baseline (`FP32 + comp=10`) and optimized (`FP16 + comp=0`); `ja_medium` and `en_short` preserved every spoken word and figure.
- **Validation commands and observed results:**
  - `python3 scripts/check_comments.py` -> `comment ratchet ok: 0 baseline comment lines in 0 files`
  - `cd python && uv run ruff format --check . && uv run ruff check .` -> passed
  - `cd python && uv run pytest -q` -> `1133 passed` (including new ragged-batch Metal kernel, split-RoPE, and batched ordering unit tests)
  - `bash mlx-host-validation/scripts/native_speech_synthesis.sh --port 18229` -> `speech_privacy_ok=1`, `speech_ready_ok=1`, `speech_opus_ok=1`, `speech_wav_ok=1`, `speech_errors_ok=1`, `speech_metrics_ok=1`, `speech_synthesis_validation_ok=1`

## Next Steps

1. **Overlapped chunk-level Opus encoding / streaming:** On `en_long_4k`, `404 ms` of FFmpeg Opus encoding still runs synchronously after all chunks finish; encoding finished chunks on a background worker or streaming OGG pages would hide remaining encode latency on long responses.
2. **Fused `pwconv1 + GELU` Metal epilogue:** The remaining time inside `VectorField` is dominated by the 28 `512 -> 2048 -> 512` FP16 ConvNeXt MLPs; fusing the GELU epilogue into the first GEMM would cut the `(2K, L, 2048)` intermediate DRAM round-trip.
3. **Add a TTS workload suite to `mlx-air bench`:** Adding fixed-text speech workloads to `benchmarks/config/default.toml` will bring TTS under the same calibrated `results.json` harness as chat completions.
