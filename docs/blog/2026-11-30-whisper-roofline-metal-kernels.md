---
layout: post
title: "Pushing Whisper Toward the M4 Pro Roofline: Redundant Encoders, Static KV, and Metal Kernels"
author: "MLX Air Team"
date: 2026-11-30
tags: [performance, whisper, audio, metal, kernels, roofline]
excerpt: "Transcribing 7 seconds of English with auto language detection or word timestamps took over a second on an M4 Pro, and an 85-second recording took 6.4 seconds. Measuring the silicon ceiling showed why: redundant 32-layer encoder passes, per-token host syncs in timestamp filtering, materialized attention matrices, and Python DTW loops. Fixing them cut common audio paths by 2.0x to 2.7x while keeping greedy text and word timings intact."
---

**Table of contents**

- [Introduction](#introduction)
- [Benchmark and Profiling Setup](#benchmark-and-profiling-setup)
- [The M4 Pro Roofline for Whisper Large V3 Turbo](#the-m4-pro-roofline-for-whisper-large-v3-turbo)
- [Runtime Improvements](#runtime-improvements)
- [Cache and Kernel Improvements](#cache-and-kernel-improvements)
- [What We Tried and Rejected](#what-we-tried-and-rejected)
- [Results](#results)
- [Update: Silero VAD Batched Long-Audio Decoding, 8-Bit Quantization, and the `transcription` Suite](#update-silero-vad-batched-long-audio-decoding-8-bit-quantization-and-the-transcription-suite)

## Introduction

A 7-second English clip took 1,078 ms to transcribe on an Apple M4 Pro whenever the caller omitted `language` (the default on `POST /v1/audio/transcriptions`), and 1,085 ms whenever the caller asked for word timestamps. An 85-second clip took 6,418 ms — barely 13.2x real time on a 16-core GPU serving a turbo model with only four decoder layers.

That latency was unacceptable for local speech-to-text serving, especially because Whisper runs synchronously on the worker's model thread and stalls concurrent chat requests while it executes. The initial Whisper integration wrapped upstream `mlx-audio` directly (`model.generate(...)`), so every request inherited an unoptimized port of OpenAI's reference loop.

Before changing code, we asked three questions:

1. What is the actual hardware floor for `whisper-large-v3-turbo-asr-fp16` on this M4 Pro GPU — both compute (encoder) and memory bandwidth (decoder)?
2. Where are the milliseconds above that floor actually going?
3. Which optimizations hold exact transcription and timestamp parity, and which shortcuts break Whisper's trained behavior?

## Benchmark and Profiling Setup

All measurements ran on the same Apple M4 Pro (12-core CPU, 16-core GPU, 24 GB unified memory) against the same checkpoint, `mlx-community/whisper-large-v3-turbo-asr-fp16` (32 encoder layers, 4 decoder layers, `d_model=1280`, 20 heads, `n_vocab=51866`, `float16`).

- **Audio fixtures:** three non-repetitive spoken English WAV recordings synthesized with macOS `say` at 16 kHz mono: `short` (`7.04 s`), `medium` (`35.61 s`, two 30 s windows), and `long` (`84.73 s`, three+ windows with a fallback trigger on the final window when `word_timestamps=False`).
- **Request parameters:** identical across baseline (`mlx-audio` `Model.generate`) and candidate (`FastWhisperModel.generate`), with `temperature=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`, `verbose=None`, and the same Hugging Face `WhisperProcessor` tokenizer.
- **Comparison methodology:** same-process A/B runs after warmup, reporting the median of 3 runs per workload with explicit `mx.synchronize()` boundaries.
- **Scope disclosure:** `mlx-air bench run` currently covers chat/text suites only, so these audio latency tables come from our direct same-process harness rather than a checked-in `benchmarks/results/` suite. End-to-end gateway, IPC, format rendering, and metrics behavior were validated separately through the host-only script `mlx-host-validation/scripts/native_audio_transcription.sh`. Component microbenchmarks and hardware probes below are diagnostic and separate from the end-to-end table.

## The M4 Pro Roofline for Whisper Large V3 Turbo

`whisper-large-v3-turbo-asr-fp16` splits cleanly into two opposite hardware regimes:

- **Audio encoder:** 635.05M parameters (`1,270.10 MB`), 32 transformer layers over 1,500 frames (30 seconds). Total work is **2.274 TFLOPs** per 30-second window (2.067 TFLOPs linear GEMMs, 0.184 TFLOPs self-attention, 0.023 TFLOPs convolutions). Strictly **compute-bound**.
- **Text decoder:** 171.91M parameters (`343.82 MB`), of which `132.78 MB` is the tied `token_embedding` / LM head. Cross-attention `key` and `value` projections (`26.21 MB`) are computed once per window. Each generated token at batch size 1 reads `183.50 MB` of active 4-layer weights, `132.78 MB` for the LM head, and `30.72 MB` of cached cross-attention KV — **`347.00 MB` per token**. Strictly **memory-bandwidth-bound**.

Chained GPU microbenchmarks (no per-op host synchronization) measured the practical ceiling of this M4 Pro GPU:

| Silicon Probe | Measured Rate | Time |
| --- | ---: | ---: |
| Sustained read bandwidth (`256 MB` sum) | `251.5 GB/s` | `1.067 ms` |
| Sustained LM head `M=1` (`132.8 MB`) | `242.4 GB/s` | `0.548 ms` |
| Sustained cross-attention SDPA `M=1` (`30.7 MB`, 4 layers) | `236.5 GB/s` | `0.130 ms` |
| Sustained FP16 GEMM (`1500×1280 @ 1280×5120`) | `5.50 TFLOPS` | `3.578 ms` |
| Encoder SDPA (`T=1500`, 32 layers) | `5.14 TFLOPS` | `71.8 ms` |
| Raw Metal `simdgroup_half8x8` peak (FP16 accum) | `5.91 TFLOPS` | — |
| Raw Metal `simdgroup_float8x8` peak (FP32 accum) | `5.92 TFLOPS` | — |

*Table 1: Diagnostic hardware ceilings on the 16-core Apple M4 Pro GPU. Higher TFLOPS and GB/s are better.*

That pins down both theoretical floors before writing a line of code:

- **30-second encoder floor:** `2.274 TFLOPs / 5.92 TFLOPS = 384 ms` bare silicon (`~414 ms` at MLX's `5.50 TFLOPS` GEMM rate). Note that `simdgroup_half8x8` and `simdgroup_float8x8` execute at the exact same rate (`5.91` vs `5.92 TFLOPS`) on this GPU.
- **Single-stream decoder floor:** `347.0 MB / 251.5 GB/s = 1.38 ms/tok` (`725 tok/s`) bare DRAM (`1.79 ms/tok` sum of standalone MLX kernels).

Baseline `mlx-audio` was far from both bounds:

- Single 30-second encoder pass: `464.7 ms` (and ran **2x to 6x per window** on auto-language, word timestamps, and fallback).
- Single-stream decoder loop (101 tokens): **`3.12 ms/tok` (`320.6 tok/s`)** — less than 45% of memory bandwidth.
- Word alignment (`16×100×1500` median filter + `100×1500` DTW): **`177.4 ms` + `48.3 ms` = `225.7 ms`** in Python on top of a second `465 ms` encoder pass.

## Runtime Improvements

The largest wall-clock waste sat above the kernels, in control flow and host-device synchronization.

### Single-pass window encoding and cross-KV caching

In upstream `mlx-audio`, `AudioEncoder` ran repeatedly on the exact same mel spectrogram:

- `language=None` called `_detect_language(mel)`, ran all 32 encoder layers on window 0, predicted one language token, and discarded `audio_features`. The main loop immediately encoded window 0 again (+`465 ms`).
- `decode_with_fallback` passed `mel_segment` into `self.decode(...)` for every temperature in `(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)`, re-running the 32-layer encoder up to 6 times per window (+`2,325 ms` on a full fallback ladder).
- `word_timestamps=True` called `model.forward_with_cross_qk(mel, tokens)`, which ran `self.encoder(mel)` a third time (+`465 ms` per window).

`FastWhisperModel` (`python/mlx_worker/whisper_fast.py`) encodes each 30-second window once into an `_EncodedWindow` holding `audio_features` plus every decoder layer's cross-attention `(K, V)` already projected and transposed into SDPA layout `(1, n_head, n_audio_ctx, head_dim)`. That cache is reused across language detection (now ~`2 ms`), every fallback temperature, and word-timestamp alignment.

### Eliminating per-token GPU-to-CPU stalls

Upstream `mlx-audio`'s `_main_loop` tried to pipeline steps with `mx.async_eval(...)`, but `ApplyTimestampRules.apply()` called `tokens.tolist()` on every single token to run Python list logic, allocated a `51,866`-float NumPy mask (`207 KB`), and copied it back to MLX. That forced a full GPU synchronization barrier on every step, completely defeating `async_eval`.

We moved all suppression and timestamp rules onto the GPU inside `@mx.compile`:

- Static masks (`non_speech_tokens`, special tokens, `no_timestamps`, and step-0 blank/initial-timestamp constraints) are precomputed once per `(language, task)` and cached, eliminating 120+ tokenizer `encode()` calls per window.
- `ApplyTimestampRules` tracks three device scalars (`last_was_ts`, `penult_was_ts`, `last_ts`) and applies the pair and monotonicity constraints with vectorized `mx.where` masks.
- The timestamp-vs-text probability rule compares `mx.logsumexp(logits[ts_begin:]) > mx.max(logits[:ts_begin])` directly instead of materializing a full `51,866`-element `logprobs = logits - logsumexp(logits)` tensor and running `logsumexp` twice.
- The decode loop dispatches adaptive chunks (2 -> 4 -> 8 compiled steps) with 1-chunk `mx.async_eval` lookahead, checking `prev_done` only after the next chunk is already queued on the GPU. Post-EOT steps are masked out of `sum_lp` and trimmed at the first EOT token so tokens and `avg_logprob` stay exact.

We also cached the Hann window and Slaney mel filterbanks on engine init, projected only the `[sot_index, last]` hidden states at prefill instead of the entire prompt prefix, and removed the `mx.clear_cache()` call at the end of every request that destroyed Metal's buffer pool between transcriptions.

## Cache and Kernel Improvements

### Encoder: SDPA and compiled blocks

Upstream `MultiHeadAttention.qkv_attention` materialized `qk = q @ k`, ran `mx.softmax(..., precise=True)`, and multiplied `w @ v`. At `T=1500` and 20 heads, `qk` and `w` occupy `90 MB` per layer — roughly `2.88 GB` of unnecessary intermediate traffic across 32 layers (`103.1 ms` naive attention vs `71.8 ms` sustained with `mx.fast.scaled_dot_product_attention`).

Packing dense encoder `Q/K/V` weights into a single tensor and running each block through `@mx.compile` with `mx.fast.layer_norm` and `mx.fast.scaled_dot_product_attention` brought the 32-layer encoder from `466.2 ms` down to `439.4 ms` (~87% of bare-metal `5.92 TFLOPS` peak and ~94% of MLX's GEMM floor).

### Decoder: static per-layer KV cache and fused Metal GEMV

Upstream `TextDecoder` had two cache-layout penalties on every decode step:

1. Self-attention concatenated `k` and `v` with `mx.concatenate` on every step, reallocating buffers and changing tensor shapes so `@mx.compile` could not keep a static graph.
2. Cross-attention stored raw `(1, 1500, 1280)` tensors in `kv_cache` and re-reshaped, re-transposed, and re-scaled all `30.7 MB` on every single generated token (+`61.4 MB/tok` of wasted copies).

Pre-transposing cross-attention `(K, V)` once per window and using fixed-shape per-layer self-KV caches (`256` slots when `sample_begin + sample_len <= 256`, else `448`) updated via `mx.slice_update` dropped the compiled decoder step from `3.12 ms/tok` to `2.02 ms/tok`.

Sub-op profiling of the 4 decoder layers showed that while MLX's LM head already achieved `242.4 GB/s`, the smaller `M=1` projections (`QKV`, `O`, `Cross-Q`, `Cross-O`, totaling `78.6 MB`) ran at `163.2 GB/s` and `MLP1 + GELU + MLP2` (`104.9 MB`) ran at `190.2 GB/s`. We added three vectorized `half4` Metal kernels in `python/mlx_worker/native_mlx/kernels/whisper.metal` (1 simdgroup per output row, 4 simdgroups per threadgroup, 4x unrolled `half4` loads):

- `whisper_gemv_bias` (`x @ W.T + bias`)
- `whisper_gemv_bias_residual` (`residual + x @ W.T + bias`)
- `whisper_gemv_bias_gelu` (`gelu(x @ W.T + bias)`): Metal has no built-in
  `erf()` intrinsic, so `whisper_exact_gelu` evaluates the 5th-order
  Abramowitz–Stegun rational polynomial in Horner form (`t = 1 / (1 + 0.3275911
  * |v|/sqrt(2))`, `erf(|v|/sqrt(2)) ≈ 1 - P_5(t) * exp(-v^2 / 2)`) directly in
  registers before the single `half` store (max fp16 diff `0.00195` vs
  `nn.gelu`).

| Decoder 4-Layer Group | MLX `matmul + bias` | Custom Metal Fused GEMV | Speedup |
| --- | ---: | ---: | ---: |
| `QKV + O + Cross-Q + Cross-O` (`78.6 MB`) | `0.4819 ms` (`163.2 GB/s`) | `0.4350 ms` (`180.8 GB/s`) | `1.11x` |
| `MLP1 + GELU + MLP2` (`104.9 MB`) | `0.5513 ms` (`190.2 GB/s`) | `0.4958 ms` (`211.5 GB/s`) | `1.11x` |
| `LM Head` (`132.8 MB`) | `0.5813 ms` (`228.4 GB/s`) | `0.5975 ms` (`222.2 GB/s`) | `0.97x` (kept MLX) |

*Table 2: Diagnostic `M=1` weight-projection breakdown across 4 decoder layers. Lower latency and higher GB/s are better.*

### Word timestamps: Metal median filter and anti-diagonal DTW

Instead of re-running the encoder for `word_timestamps=True`, `_find_alignment` runs only the 4-layer decoder prefill against the cached cross-KV, computing `cross_qk` solely for the layers in `model.alignment_heads`. Then two Metal kernels in `whisper.metal` / `whisper_kernels.py` replace the Python post-processing:

- `whisper_median_filter`: reflect-padded register insertion sort (`16×100×1500` dropped from `177.36 ms` in Python and `92.23 ms` in NumPy `np.partition` to **`6.93 ms`**, exact bit-for-bit match).
- `whisper_dtw`: single-threadgroup **anti-diagonal wavefront dynamic programming** in threadgroup SRAM with exact tie-breaking (`100×1500` dropped from `48.34 ms` in Python and `17.86 ms` in anti-diagonal NumPy to **`3.17 ms`**, exact path match). Each DP cell `(i, j)` on anti-diagonal `d = i + j` depends only on `(i-1, j-1)` (diagonal `d - 2`), `(i-1, j)` (diagonal `d - 1`), and `(i, j-1)` (diagonal `d - 1`):

```text
Anti-diagonal wavefront DP (1 threadgroup, thread i owns row i):
  DP grid cell (i, j) on diagonal d = i + j:
    c0 = (i-1, j-1)  lives in buf[p2][i - 1]   (diagonal d - 2)
    c1 = (i-1, j  )  lives in buf[p1][i - 1]   (diagonal d - 1)
    c2 = (i,   j-1)  lives in buf[p1][i    ]   (diagonal d - 1)
    buf[cur][i] = cost[i-1, j-1] + min(c0, c1, c2)

  3-row rotating ring buffer: threadgroup float buf[3][514] = 6.17 KB SRAM
  Entire 100×1500 DP finishes in 1,600 barriers with zero global-memory DP reads!
```

## What We Tried and Rejected

Several plausible ideas failed empirical verification and were rejected:

1. **Truncating the encoder on short audio (`T < 1500`).** Reducing `T` from 1,500 to 250 cut encoder time from `443 ms` to `71 ms`, so we tested parity on 2.5 s, 7.0 s, and 14.8 s clips. `whisper-large-v3-turbo` relies on the 30-second zero-padded tail as an EOT/attention sink: the 2.5 s clip looped for all 224 tokens at `T=128` (+0 s) and `T=192` (+1 s), and the 7.0 s clip looped for 224 tokens at `T=352` (+0 s) and duplicated its sentence at `T=480` (+2 s). Rejected to preserve Whisper accuracy.
2. **Custom fused `add + bias + LayerNorm` Metal kernel for the encoder.** Across 64 encoder calls on `(1, 1500, 1280)`, our strided Metal kernel took `4.55 ms` vs MLX's compiled `x + (y + bias)` + `mx.fast.layer_norm` at `2.24 ms` (2x slower). Rejected.
3. **Pre-transposing encoder weights (`mx.contiguous(W.T)`).** A standalone GEMM probe showed a tiny `0.05 ms` edge for `trans_b=False`, but end-to-end compiled 32-layer encoder time regressed from `444.53 ms` to `448.06 ms`. Rejected.
4. **4-row-per-simdgroup Metal GEMV.** Sharing `x` loads across 4 output rows per simdgroup lowered occupancy on the 16-core GPU and slowed `Proj4 + MLP4 + LM` from `1.528 ms` to `1.607 ms` (`196.8 GB/s`). Kept the 1-row-per-simdgroup kernel for `Proj4 + MLP4` and MLX for `LM Head`.
5. **Stacked 4-layer self-KV cache (`mx.slice_update` + `mx.stack`).** Stacking 4 layers into `(4, 1, 20, 448, 64)` copied `18.35 MB` per token and cost `0.1788 ms/step`, vs `0.0300 ms/step` with separate per-layer `256`-slot buffers (6x faster). Replaced.
6. **`mx.addmm` on `M=1` decoder steps.** Chained decoder MLP benchmark measured `0.1369 ms/layer` (`191.5 GB/s`) with `mx.addmm` vs `0.1304 ms/layer` (`201.1 GB/s`) with `x @ W.T + bias` (and `0.1240 ms/layer`, `211.5 GB/s` with our custom Metal kernel). Replaced.

## Results

Same-process A/B comparison on Apple M4 Pro (16-core GPU, 24 GB) serving `mlx-community/whisper-large-v3-turbo-asr-fp16` (median of 3 runs after warmup). Lower latency is better; higher `RTFx` and `tok/s` are better.

| Workload | Baseline `mlx-audio` Latency | `FastWhisperModel` Latency | Speedup | Fast RTFx | Parity vs Baseline |
| --- | ---: | ---: | ---: | ---: | --- |
| Short (`7.0s`), `language="en"` | `589.5 ms` | `526.0 ms` | `1.12x` | `13.4x` | Exact text match |
| Short (`7.0s`), `language=None` | `1,077.7 ms` | `529.9 ms` | `2.03x` | `13.3x` | Exact text match |
| Short (`7.0s`), `word_timestamps=True` | `1,084.8 ms` | `509.8 ms` | `2.13x` | `13.8x` | Exact text match, `0.000 s` max word diff (`19` words) |
| Short (`7.0s`), `task="translate"` | `568.4 ms` | `512.3 ms` | `1.11x` | `13.7x` | Exact text match |
| Medium (`35.6s`), `language="en"` | `1,315.1 ms` | `1,178.9 ms` | `1.12x` | `30.2x` | Exact text match |
| Medium (`35.6s`), `language=None` | `1,796.3 ms` | `1,174.3 ms` | `1.53x` | `30.3x` | Exact text match |
| Medium (`35.6s`), `word_timestamps=True` | `2,374.2 ms` | `1,196.3 ms` | `1.98x` | `29.8x` | Exact text match, `0.020 s` max word diff (`77` words) |
| Long (`84.7s`), `language="en"` (fallback) | `6,418.4 ms` | `2,527.5 ms` | `2.54x` | `33.5x` | Stochastic (`T=1.0` fallback on final window) |
| Long (`84.7s`), `language=None` (fallback) | `6,850.7 ms` | `2,565.0 ms` | `2.67x` | `33.0x` | Stochastic (`T=1.0` fallback on final window) |
| Long (`84.7s`), `word_timestamps=True` | `4,918.9 ms` | `2,449.5 ms` | `2.01x` | `34.6x` | Exact text match, `0.000 s` max word diff (`195` words) |

*Table 3: Same-run end-to-end Whisper transcription and translation latencies (`FastWhisperModel` vs upstream `mlx-audio`).*

- **Steady-state decoder throughput (101 tokens, single 30 s window):** improved from `3.12 ms/tok` (`320.6 tok/s`) in `mlx-audio` to **`2.00 ms/tok` (`501.0 tok/s`)** — **1.56x higher throughput** (`35.9%` lower per-token latency).
- **Word-timestamp overhead:** on the `35.6 s` clip, enabling `word_timestamps=True` added `1,059.1 ms` in baseline (`1,315.1 -> 2,374.2 ms`) vs **`17.4 ms`** in `FastWhisperModel` (`1,178.9 -> 1,196.3 ms`) — a **61x reduction** in alignment overhead.

### Validation

- Unit and GPU Metal kernel parity suite: `uv run pytest` (`983 passed in 24.04s`, including `test_whisper_metal_kernels_match_reference_ops` and `test_whisper_dtw_numpy_matches_reference_dp_and_tie_breaking` in `python/tests/test_transcription.py`).
- Host-only gateway validation:

```bash
bash mlx-host-validation/scripts/native_audio_transcription.sh --skip-build --port 18205
```

Observed signals: `transcription_ready_ok=1`, `transcription_json_ok=1`, `transcription_formats_ok=1`, `transcription_verbose_ok=1`, `translation_ok=1`, `ffmpeg_format_ok=1`, `audio_errors_ok=1`, `chat_after_audio_ok=1`, `audio_metrics_ok=1`, `audio_transcription_validation_ok=1`.

## Update: Silero VAD Batched Long-Audio Decoding, 8-Bit Quantization, and the `transcription` Suite

All three follow-up tracks above are now implemented in `FastWhisperModel` and measured through `mlx-air bench run --suite transcription` against a standalone Whisper instance (`benchmarks/config/default.toml`, checked-in results at [`benchmarks/results/transcription-vad-batched/`](../../benchmarks/results/transcription-vad-batched/report.md)):

- **Silero VAD + batched multi-window decoding (`transcription_vad = "auto"`):** For uploads longer than 30 seconds, `python/mlx_worker/whisper_vad.py` batches Silero VAD's convolutional front-end across all 32 ms frames and runs its LSTM through `@mx.compile` (cutting 235 s VAD scoring from `187.6 ms` to `105.0 ms` with `0.00` max diff against `mlx-audio`). `FastWhisperModel` then encodes up to 16 speech chunks in one compiled encoder pass, evaluates the encoded batch + cross-KV once before language detection (avoiding a split graph evaluation), and decodes all chunks together in a compiled batched decode step that shares the `316 MB` decoder + LM head weight reads across chunks. Short audio (`<= 30 s`) skips VAD completely and stays on the `B=1` Metal GEMV path.
- **Opt-in weight quantization (`transcription_quantization = "8bit"` or `"4bit"`):** Applies `nn.quantize(..., group_size=64)` at load time before `FastWhisperModel` wraps the checkpoint.
- **Timestamp-rule ordering fix:** Applying invalid-timestamp masks (`rule_invalid`) before evaluating the forced-timestamp threshold matches OpenAI Whisper and avoids all-`-inf` rows when two consecutive timestamps are followed by temperature sampling.

End-to-end `mlx-air bench run --suite transcription` results on Apple M4 Pro (release gateway binary, standalone `mlx-community/whisper-large-v3-turbo-asr-fp16`, 2 rounds × 2 trials, `4` trials per cell). Lower `end_to_end_latency (ms)` and lower WER are better; higher `audio_seconds_per_second (audio s/s)` is better.

| Workload | Runtime Configuration | Mean Latency (ms) | Median Latency (ms) | CV | Mean Throughput (audio s/s) | WER | Distinct Outputs |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `transcribe_short_c1` (~13.5 s) | `transcription_sequential` (`VAD=off`) | `620.749` | `619.387` | `2.24%` | `21.767` | `0.00%` | `1` |
| `transcribe_short_c1` (~13.5 s) | `transcription_default` (`VAD=auto`, fp16) | `610.873` | `612.415` | `2.79%` | `22.125` | `0.00%` | `1` |
| `transcribe_short_c1` (~13.5 s) | `transcription_8bit` (`VAD=auto`, 8-bit) | `586.622` | `586.289` | `1.59%` | `23.034` | `0.00%` | `1` |
| `transcribe_long_c1` (~235 s) | `transcription_sequential` (`VAD=off`) | `7,878.895` | `7,848.618` | `1.36%` | `29.878` | `4.63%` | `4` |
| `transcribe_long_c1` (~235 s) | `transcription_default` (`VAD=auto`, fp16) | `5,188.017` | `5,192.101` | `4.10%` | `45.390` | `2.59%` | `1` |
| `transcribe_long_c1` (~235 s) | `transcription_8bit` (`VAD=auto`, 8-bit) | `5,510.554` | `5,551.438` | `2.52%` | `42.716` | `2.59%` | `1` |

*Table 4: `mlx-air bench run --suite transcription` results from [`benchmarks/results/transcription-vad-batched/results.json`](../../benchmarks/results/transcription-vad-batched/results.json).*

Key takeaways:

- On `transcribe_long_c1`, `transcription_default` (VAD + batched `FastWhisperModel`) improves over `transcription_sequential` from `7,878.9 ms` (`29.88 audio s/s`) to **`5,188.0 ms` (`45.39 audio s/s`)** — **`34.2%` lower latency (`1.52x` faster) and `51.9%` higher audio throughput** — while cutting WER from `4.63%` (with 4 non-deterministic outputs from fallback sampling) to **`2.59%` (`1` deterministic output)**.
- `transcription_8bit` matches `transcription_default`'s `2.59%` / `0.00%` WER while cutting weight memory roughly in half. On `transcribe_short_c1` (where `M=1` decoder bandwidth is a larger share of total time), `transcription_8bit` reduces mean latency from `610.9 ms` to **`586.6 ms`** (`4.0%` lower latency, better). On `transcribe_long_c1` (9 batched chunks, dominated by the compute-bound 32-layer encoder), dequantization inside the encoder GEMMs increases mean latency from `5,188.0 ms` to `5,510.6 ms` (`6.2%` higher latency, worse).

Implementation files: `python/mlx_worker/whisper_fast.py`, `python/mlx_worker/whisper_vad.py`, `python/mlx_worker/native_mlx/whisper_kernels.py`, `python/mlx_worker/native_mlx/kernels/whisper.metal`, `python/mlx_worker/transcription.py`, and `python/mlx_benchmark/speech.py`.
