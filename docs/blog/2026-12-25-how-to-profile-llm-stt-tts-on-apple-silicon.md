---
layout: post
title: "How to Profile Any MLX Model on Apple Silicon: A Step-by-Step Field Guide for LLMs, STT, and TTS"
author: "MLX Air Team"
date: 2026-12-25
tags: [learning, profiling, roofline, llm, whisper, tts, mlx, metal]
excerpt: "Before optimizing a model, you have to know whether you are fighting memory bandwidth, compute, kernel launches, or Python sync stalls. Here is the exact five-step profiling playbook we use on Apple Silicon — worked side by side for LLMs, Whisper STT, and Supertonic 3 TTS so you can run it yourself."
---

**Table of contents**

- [Why guess when you can measure in five steps](#why-guess-when-you-can-measure-in-five-steps)
- [Step 1: Verify the machine is quiet and measure your silicon ceiling](#step-1-verify-the-machine-is-quiet-and-measure-your-silicon-ceiling)
- [Step 2: Inventory the checkpoint and compute the roofline floor](#step-2-inventory-the-checkpoint-and-compute-the-roofline-floor)
- [Step 3: Measure clean end-to-end latency first](#step-3-measure-clean-end-to-end-latency-first)
- [Step 4: Zoom in — pipeline, stages, then individual ops](#step-4-zoom-in--pipeline-stages-then-individual-ops)
  - [Path A: Profiling an LLM (Chat / VLM)](#path-a-profiling-an-llm-chat--vlm)
  - [Path B: Profiling Speech-to-Text (Whisper)](#path-b-profiling-speech-to-text-whisper)
  - [Path C: Profiling Text-to-Speech (Supertonic 3)](#path-c-profiling-text-to-speech-supertonic-3)
- [Step 5: Classify the bottleneck and prove the win with A/B + parity](#step-5-classify-the-bottleneck-and-prove-the-win-with-ab--parity)
- [The five mistakes that fool almost everyone](#the-five-mistakes-that-fool-almost-everyone)
- [Cheat sheet: which tool to reach for](#cheat-sheet-which-tool-to-reach-for)

## Why guess when you can measure in five steps

When a local model feels slow on a Mac, intuition is almost always wrong. People
reach for a custom Metal kernel when the real culprit is a `tokens.tolist()`
stall in Python; or they spend a day tuning `mx.compile` on a model that is
already pinned at 95% of DRAM bandwidth; or they shrink neural inference by 3x
without noticing that `ffmpeg` Opus encoding now takes half the request.

Every optimization post in this repository — dense LLMs, Mixture-of-Experts,
ternary GGUF, Whisper speech-to-text, and Supertonic 3 text-to-speech — starts
with the same five-step funnel:

```text
1. Check host & measure silicon ceilings   (GB/s and TFLOPS on THIS Mac today)
        │
        ▼
2. Inventory weights & compute the floor   (how fast is physically possible?)
        │
        ▼
3. Measure clean end-to-end latency        (NO extra mx.eval() or trace hooks!)
        │
        ▼
4. Zoom in: pipeline → stages → ops        (find where time above the floor goes)
        │
        ▼
5. Interleaved A/B + parity check          (prove the fix beats noise & keeps accuracy)
```

The tools differ slightly across LLMs, STT, and TTS because their execution
shapes differ, but the mental model is identical. Below is the exact workflow
you can copy and run yourself.

---

## Step 1: Verify the machine is quiet and measure your silicon ceiling

### 1a. Check for GPU contention first

On unified-memory Apple Silicon, another local model server, browser WebGPU tab,
or background VM silently time-slices Metal. A single contending LLM decode job
can turn a `14 ms` denoising step into `153 ms` — a 10x distortion that makes
every experiment meaningless.

Before timing anything, check power, memory pressure, and active processes:

```bash
pmset -g batt
memory_pressure | tail -3
ps -axo pid,pcpu,rss,comm | grep -E "mlx|python|llama|ollama" | grep -v grep
```

Stay on AC power, and stop or wait for any other GPU workload to go idle.

### 1b. Measure practical bandwidth and GEMM TFLOPS

Spec sheets quote theoretical peaks. MLX runs slightly below bare Metal peaks,
and thermal state matters. Run a 5-second microbenchmark right before your
profiling session using **real random tensors** (never `mx.ones`, which MLX can
fold or simplify):

```python
import statistics, time, mlx.core as mx

def bench(fn, warmup=5, iters=15):
    for _ in range(warmup):
        mx.eval(fn())
    times = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mx.eval(fn())
        times.append((time.perf_counter() - t0) * 1000)
    return statistics.median(times), min(times), max(times)

# 1. Memory bandwidth (triad: read a, read b, write a+b = 3 * nbytes)
a = mx.random.normal((64 * 1024 * 1024,), dtype=mx.float32)
b = mx.random.normal((64 * 1024 * 1024,), dtype=mx.float32)
mx.eval(a, b)
med, mn, mx_t = bench(lambda: a + b)
print(f"Bandwidth: {3 * a.nbytes / (med / 1000) / 1e9:.1f} GB/s  (min={mn:.2f}ms med={med:.2f}ms max={mx_t:.2f}ms)")

# 2. Compute throughput (GEMM: 2 * M * N * K FLOPs)
for label, dt in (("fp32", mx.float32), ("fp16", mx.float16), ("bf16", mx.bfloat16)):
    x = mx.random.normal((4096, 4096), dtype=dt)
    y = mx.random.normal((4096, 4096), dtype=dt)
    mx.eval(x, y)
    med, mn, mx_t = bench(lambda: x @ y)
    print(f"GEMM {label}: {2 * 4096**3 / (med / 1000) / 1e12:.2f} TFLOPS  (min={mn:.2f}ms med={med:.2f}ms)")
```

Always print `min`, `median`, and `max`. On an idle Mac, `min` and `median` sit
within ~3–5% of each other. If `median` is 2x higher than `min`, something else
is hitting the GPU — do not trust any latency number until the host is quiet.

---

## Step 2: Inventory the checkpoint and compute the roofline floor

Before running a single forward pass, look at the weights on disk. This takes
one second and immediately tells you what dtype the model runs in and how many
bytes every step has to haul from memory:

```python
import pathlib, mlx.core as mx

root = pathlib.Path("/path/to/checkpoint")
for path in sorted(root.rglob("*.safetensors")):
    tensors = mx.load(str(path))
    params = sum(t.size for t in tensors.values())
    nbytes = sum(t.nbytes for t in tensors.values())
    dtypes = sorted({str(t.dtype) for t in tensors.values()})
    print(f"{path.name:28s} {params/1e6:7.2f}M  {nbytes/1e6:8.2f} MB  {dtypes}")
```

Now divide the work into two questions — **how many bytes** and **how many
FLOPs** — to get the physical floor:

| Modality | Dominant stage | Regime | Floor formula |
| --- | --- | --- | --- |
| **LLM** | Prefill (`N` prompt tokens) | Compute-bound | `(2 × active_params × N + attn_flops) / gemm_tflops` |
| **LLM** | Single-user decode (`c=1`) | Memory-bandwidth-bound | `(active_weight_bytes + kv_read_bytes) / bandwidth_gbs` |
| **STT (Whisper)** | 30 s audio encoder (`T=1500`) | Compute-bound | `encoder_flops / gemm_tflops` |
| **STT (Whisper)** | Text decoder (`M=1` per token) | Memory-bandwidth-bound | `(decoder_weights + lm_head + cross_kv) / bandwidth_gbs` |
| **TTS (Supertonic 3)** | 8-step denoiser (`B=2, L≈80–250`) | Mixed (MLPs compute-bound; conv/norm/RoPE bandwidth-bound) | `8 × max(step_bytes / bw, step_flops / tflops)` |
| **TTS (Supertonic 3)** | Vocoder (`6×L` frames) | Compute + conv/norm bandwidth | `max(voc_bytes / bw, voc_flops / tflops)` |

### Concrete example: why the weight inventory immediately exposed a Supertonic 3 opportunity

When we inspected `ambassadia/supertonic-3-mlx`, the weight table printed:

- `duration_predictor`: `0.86M` params (`3.46 MB`, `float32`)
- `text_encoder`: `9.00M` params (`36.00 MB`, `float32`)
- `vector_estimator` (denoiser): `64.00M` params (`256.01 MB`, `float32`)
- `vocoder`: `25.34M` params (`101.35 MB`, `float32`)
- **Total:** `99.21M` params (`396.83 MB`, **all FP32**)

Before running any profiler, those five lines already told us three things:

1. Almost all the work lives in `vector_estimator` (64M params × **8 steps** =
   `2.05 GB` of FP32 weight reads per chunk) and `vocoder` (25.3M params at 6x
   the sequence length).
2. `duration_predictor` (3.5 MB) and `text_encoder` (36 MB, run once per chunk)
   cannot be the main bottleneck unless something is broken in Python.
3. Because every tensor is `float32`, halving weight/activation precision (if
   audio parity holds) cuts DRAM traffic in half and raises Apple GPU throughput.

---

## Step 3: Measure clean end-to-end latency first

MLX is **lazily evaluated**: calling a model only builds a compute graph until
`mx.eval()`, `mx.synchronize()`, `.item()`, or `np.array(...)` forces execution.

That creates two strict rules:

1. **Always measure clean end-to-end latency first, with zero extra `mx.eval()`
   calls inside the model.** Adding `mx.eval()` between layers lets you attribute
   time, but it breaks overlap and slows down the pipeline.
2. **Always include realistic non-model work in a separate column.** For an LLM,
   that is gateway/IPC/detokenization. For STT, it is `ffmpeg` or `miniaudio`
   upload decoding. For TTS, it is `ffmpeg` OGG/Opus encoding (which can take
   multiple seconds on a 4,096-character request).

For every workload, warm up the exact code path once (so Metal shaders compile
and buffer caches populate), reset peak memory with `mx.reset_peak_memory()`,
and record at least 5–7 timed iterations (`median`, `min`, `max`, plus
`mx.get_active_memory()` and `mx.get_peak_memory()`).

*(Note on benchmark scope: in this repository, `mlx-air bench run` currently
covers chat/LLM suites and writes checked-in `results.json` files under
`benchmarks/results/`. STT and TTS do not have `mlx-air bench` suites yet, so
their end-to-end timings come from direct harnesses and the host-validation
scripts `mlx-host-validation/scripts/native_audio_transcription.sh` and
`native_speech_synthesis.sh`.)*

---

## Step 4: Zoom in — pipeline, stages, then individual ops

Once you know the gap between your Step 3 baseline and your Step 2 roofline
floor, peel the onion from the outside in.

### Path A: Profiling an LLM (Chat / VLM)

LLMs in MLX Air have built-in profiling at all three zoom levels (see
[docs/how-to/profiling.md](../how-to/profiling.md) for every flag):

1. **Whole-pipeline trace (gateway → IPC → scheduler → executor → MLX):**
   ```bash
   mlx-air profile run \
     --model mlx-community/Qwen2.5-7B-Instruct-4bit \
     --requests 4 --concurrency 2 --max-tokens 64 --stream --open
   ```
   Open `profile.html` (or `pipeline-trace.json` in Perfetto). Look for:
   - **Gaps between `mlx/synchronize_eval` spans** → Python/scheduler/detokenizer
     bubble stalling the GPU.
   - **Long `queue_wait` or `admission` spans** → batching or KV pool pressure.
   - **Solid GPU execution with no bubbles** → the bottleneck is inside the
     model graph; go to zoom level 2.

2. **Model-graph module breakdown (inside a single step):**
   ```bash
   MLX_RUNTIME_NATIVE_GRAPH_PROFILE=1 cargo run -p mlx_runtime_gateway
   ```
   Send a 4-token greedy request to `/v1/chat/completions`, then run:
   ```bash
   curl -s http://127.0.0.1:8000/metrics | grep -E 'model_graph|executor_stage'
   ```
   This attributes step time to `embedding`, `projections`, `attention`, `mlp`,
   `norm`, `lm_head`, and the worst layer index.

3. **Metal kernel trace (GPU timeline & occupancy):**
   ```bash
   MTL_CAPTURE_ENABLED=1 mlx-air profile run \
     --model mlx-community/Qwen2.5-7B-Instruct-4bit \
     --requests 2 --max-tokens 8 --metal
   ```
   Open `pipeline.gputrace` in Xcode to inspect individual Metal shaders,
   memory throughput, and kernel launch gaps.

### Path B: Profiling Speech-to-Text (Whisper)

Whisper runs synchronously through `FastWhisperModel` (`python/mlx_worker/whisper_fast.py`)
and `TranscriptionService` (`python/mlx_worker/transcription.py`).

1. **Zoom level 1 — live server `/metrics`:**
   Start a standalone Whisper server, send a clip, and read the three audio
   gauges:
   - `mlx_latency_by_backend_ms{backend="gateway",modality="audio",kind="gateway_queue"}`
   - `mlx_latency_by_backend_ms{backend="mlx-audio",modality="audio",kind="audio_decode"}`
   - `mlx_latency_by_backend_ms{backend="mlx-audio",modality="audio",kind="audio_inference"}`

2. **Zoom level 2 — stage breakdown in Python:**
   Split `audio_inference` into its four distinct phases with `mx.eval()`
   barriers after each stage:
   - **Upload decode + mel spectrogram:** `read_audio()` + log-mel STFT.
   - **30-second audio encoder:** compute-bound 32-layer Transformer. Check how
     many times the encoder runs per window (a classic bug is re-encoding for
     language detection, temperature fallback, and word timestamps).
   - **Autoregressive text decoder:** measure `ms/tok` (`decode_ms / n_tokens`).
     Compare directly against `(decoder_weights + lm_head + cross_kv) / bw`.
     Watch for any `.tolist()` or NumPy conversion inside the token loop that
     forces a GPU-to-CPU stall every token.
   - **Post-processing / alignment:** median filter and DTW when
     `word_timestamps=True`.

3. **Zoom level 3 — op-level breakdown:**
   Time standalone sub-blocks with `bench(fn)`: encoder self-attention vs. MLP,
   decoder `M=1` QKV/O projections vs. MLP vs. LM head vs. cross-attention SDPA.
   For a full worked example, see
   [Pushing Whisper Toward the M4 Pro Roofline](2026-11-30-whisper-roofline-metal-kernels.md).

### Path C: Profiling Text-to-Speech (Supertonic 3)

Supertonic 3 (`python/mlx_worker/supertonic/`) is a non-autoregressive
flow-matching pipeline with four separate networks run per text chunk.

1. **Zoom level 1 — live server `/metrics`:**
   Start a standalone Supertonic 3 server, send a request to `/v1/audio/speech`,
   and read:
   - `mlx_latency_by_backend_ms{backend="gateway",modality="audio",kind="gateway_queue"}`
   - `mlx_latency_by_backend_ms{backend="mlx-speech",modality="audio",kind="speech_inference"}`
   - `mlx_latency_by_backend_ms{backend="mlx-speech",modality="audio",kind="speech_encode"}`

   Never skip `speech_encode`: on a 4,096-character request (~340 s of audio),
   `ffmpeg` `libopus` encoding runs on CPU and can exceed 2.5 s all by itself.

2. **Zoom level 2 — stage breakdown in Python:**
   Wrap each of the five neural stages with `mx.eval()` in a diagnostic script
   (see the copy-paste script in [docs/how-to/profiling.md](../how-to/profiling.md#profile-text-to-speech-supertonic-3)):
   - `dur`: `DurationPredictor` (predicts chunk length in seconds).
   - `txt`: `TextEncoder` (character ConvNeXt + relative self-attention + voice style attention).
   - `proj`: `VectorField.project_conditions` (projects text and voice K/V once per chunk).
   - `denoise`: `Denoiser` (8 Euler steps of `VectorField` with `B=2` classifier-free guidance).
   - `voc`: `Vocoder` (`WaveformDecoder` at 6x the latent length).

   Test **multiple languages and lengths** (short English, medium EN/VI/JA, and
   a 4,096-character multi-chunk prompt). In Supertonic 3, Vietnamese uses
   shorter chunks (`max_chars=90`) than English (`max_chars=300`), so a 250-char
   Vietnamese prompt runs 6 chunks with small `L` (~75 latents) where kernel
   launch and memory-bandwidth overhead matter far more than on a long English
   chunk.

3. **Zoom level 3 — block & op breakdown inside the dominant network:**
   Once `denoise` and `voc` account for ~90% of neural time, isolate a single
   `VectorField` step and time every block type with `bench(fn)` at a fixed
   representative shape (for example `L=150, B=2`), multiplying by how many
   times each block runs per step:
   - `ConvNeXtBlock` (×28 per step): split further into `EdgePaddedConv`
     (padding copy + depthwise conv), `LayerNorm`, and `pwconv1 + GELU + pwconv2`.
   - `TextConditioning` (×4 per step): Q projection, fractional RoPE `cos`/`sin`,
     SDPA, O projection.
   - `StyleConditioning` (×4 per step).
   - `TimeConditioning` (×4 per step).
   - `Vocoder` ConvNeXt (×10 at `6×L`) and `WaveformHead` (×1).

   Compare `sum(block_times)` against `full_step_time`. Any excess is graph
   construction, launch overhead, or inter-step synchronization (such as an
   `mx.eval(latent)` inside the 8-step loop).

---

## Step 5: Classify the bottleneck and prove the win with A/B + parity

Every op-level profile falls into one of four buckets:

1. **Sync / launch bound** (`full_time >> sum(op_times)` or many tiny ops):
   - Remove mid-loop `mx.eval()` / `.tolist()` calls; use `mx.async_eval()`.
   - Precompute constants that do not change per step or per chunk (static
     attention masks, voice style K/V projections, fixed denoising-step time
     biases, per-chunk RoPE `cos`/`sin`).
   - Use `mx.compile` on elementwise chains (`GELU`, RoPE, norms). Note that
     `mx.compile(..., shapeless=True)` rejects dynamic slices (`mx.pad(..., mode="edge")`),
     `mx.split`, and custom Metal kernels — compile only the shapeless-safe
     subgraphs, or replace the dynamic-shape sequence with a single Metal kernel.
2. **Memory-bandwidth bound** (many intermediate buffer reads/writes, `M=1` GEMVs,
   depthwise convolutions, elementwise scaling):
   - Fold static multipliers algebraically (e.g., fold ConvNeXt `gamma` into
     `pwconv2.weight` and `pwconv2.bias`, pre-fuse `FrozenBatchNorm` into
     `scale * x + shift`).
   - Fuse adjacent bandwidth-bound ops into one Metal kernel (for example,
     fusing `edge pad + depthwise Conv1d + bias + LayerNorm` eliminates the
     padding copy and two intermediate DRAM round trips).
   - Narrow precision (`fp16` / `bf16` / quantization) when parity allows.
3. **Compute bound** (large GEMMs above the GPU ridge point):
   - Eliminate redundant passes first (cache encoder outputs, prefix KV,
     unconditional token projections).
   - Test narrower precision (`fp16` / `bf16`), verifying hardware TFLOPS in
     Step 1 first.
4. **Outside MLX** (`audio_decode`, `speech_encode`, HTTP/IPC):
   - Profile CPU time with `time.perf_counter()` or `cProfile` before touching
     GPU code.

### Never skip interleaved A/B and parity

Even a 5% thermal drift or a brief background process can fake a speedup. Test
every lever with **one change at a time** in an interleaved loop:

```python
for _ in range(7):
    t0 = time.perf_counter(); out_base = run_baseline(); bt = (time.perf_counter() - t0) * 1000
    t1 = time.perf_counter(); out_cand = run_candidate(); ct = (time.perf_counter() - t1) * 1000
    ratios.append(bt / ct)
```

And pair every timing table with a **parity check**:

- **LLM:** exact greedy token ID match (`temperature=0.0`).
- **STT:** exact greedy transcript and timestamp comparison across test clips.
- **TTS:** waveform `max_abs_diff`, RMSE, and SNR in dB (`10 * log10(signal_power / error_power)`),
  plus Whisper round-trip transcription checks on numbers and dates. In our
  Supertonic 3 experiments, for example, a fused FP32 Metal `edge_dwconv_ln`
  kernel stayed at `66–86 dB` SNR (perceptually indistinguishable), while
  casting the denoiser and vocoder naively to `bfloat16` dropped waveform SNR to
  `2.6–6.2 dB` because 7 mantissa bits caused phase drift — a bug that a speed
  table alone would have hidden.

---

## The five mistakes that fool almost everyone

1. **Timing without `mx.eval()` / `mx.synchronize()`.** Without synchronization,
   `time.perf_counter()` only measures how long Python took to queue the graph,
   not how long the GPU took to execute it.
2. **Keeping diagnostic `mx.eval()` in your "after" benchmark.** Always separate
   the clean end-to-end run from the stage-attribution run.
3. **Ignoring `min` vs. `median`.** If `median` is much higher than `min`, you
   are measuring GPU contention, not your code.
4. **Testing only one shape or language.** A `20`-chunk 4K English prompt, a
   `6`-chunk short Vietnamese prompt, and a single-sentence prompt stress
   different parts of the pipeline (launch overhead vs. GEMM throughput vs.
   `ffmpeg` encode).
5. **Forgetting warmup.** The first MLX call compiles Metal shaders and
   populates the allocator pool. Measure steady state and startup time
   separately.

---

## Cheat sheet: which tool to reach for

| Goal | LLM (Chat / VLM) | STT (Whisper) | TTS (Supertonic 3) |
| --- | --- | --- | --- |
| Live server stage timings | `mlx-air profile run` | `GET /metrics` (`audio_decode`, `audio_inference`) | `GET /metrics` (`speech_inference`, `speech_encode`) |
| Submodule / stage attribution | `MLX_RUNTIME_NATIVE_GRAPH_PROFILE=1` | Direct Python stage script (`whisper_fast.py`) | Direct Python stage script (`supertonic/network.py`) |
| GPU shader & buffer trace | `MTL_CAPTURE_ENABLED=1 mlx-air profile run --metal` | Xcode Metal capture around `FastWhisperModel` | Xcode Metal capture around `SupertonicNetworks` |
| End-to-end validation | `mlx-air bench run` | `mlx-host-validation/scripts/native_audio_transcription.sh` | `mlx-host-validation/scripts/native_speech_synthesis.sh` |
| Detailed how-to recipes | [Profile Inference](../how-to/profiling.md) | [Profile Inference](../how-to/profiling.md#profile-speech-to-text-whisper) | [Profile Inference](../how-to/profiling.md#profile-text-to-speech-supertonic-3) |
