# Profile Inference

Use profiling when you need to explain where request latency and memory go
before changing any model or runtime code.

This guide covers all three model kinds MLX Air serves:

- **LLM (chat / VLM):** whole-pipeline traces (`mlx-air profile` and
  `scripts/profile.sh`), per-module graph profiling
  (`MLX_RUNTIME_NATIVE_GRAPH_PROFILE=1`), and Metal `.gputrace` captures.
- **STT (Whisper):** live server gauges (`/metrics`) plus a direct Python
  stage-and-op harness for audio decode, encoder, decoder, and alignment.
- **TTS (Supertonic 3):** live server gauges (`/metrics`) plus a direct Python
  stage-and-op harness for text prep, duration predictor, text encoder,
  8-step denoiser, vocoder, and Opus/WAV encoding.

Profiling is diagnostic and disabled by default. Because adding `mx.eval()`
barriers or trace hooks changes scheduling and adds overhead, never compare a
profiled number against a normal benchmark result.

## Requirements

- Apple Silicon with a working MLX environment
- `cargo` and the repository Python environment managed by `uv`
- A locally accessible model checkpoint
- Sufficient free space for trace artifacts
- Full Xcode when capturing a Metal `.gputrace`

## Step 0: Check the Machine and Compute a Ceiling

Every profiling session starts the same way regardless of whether the model is
an LLM, STT, or TTS checkpoint:

1. **Make sure the GPU is idle and on AC power.** Another local server or
   background MLX worker time-slices Metal and can add 5x–10x latency spikes.
   ```bash
   pmset -g batt
   memory_pressure | tail -3
   ps -axo pid,pcpu,rss,comm | grep -E "mlx|python|llama|ollama" | grep -v grep
   ```
2. **Inventory the checkpoint weights.** Before timing anything, inspect parameter
   counts, dtypes, and total weight bytes — this tells you the memory-bandwidth
   floor immediately:
   ```bash
   cd python && uv run python - <<'PY'
   import pathlib, mlx.core as mx
   root = pathlib.Path("/path/to/checkpoint")
   total_params = total_bytes = 0
   for path in sorted(root.rglob("*.safetensors")):
       tensors = mx.load(str(path))
       params = sum(t.size for t in tensors.values())
       nbytes = sum(t.nbytes for t in tensors.values())
       dtypes = sorted({str(t.dtype) for t in tensors.values()})
       total_params += params
       total_bytes += nbytes
       print(f"{path.name:28s} {params/1e6:7.2f}M  {nbytes/1e6:8.2f} MB  {dtypes}")
   print(f"{'TOTAL':28s} {total_params/1e6:7.2f}M  {total_bytes/1e6:8.2f} MB")
   PY
   ```
3. **Measure your silicon ceiling on the same machine** (never rely only on
   spec sheets). Use random arrays so MLX cannot fold constants, warm up first,
   and report `median` alongside `min` and `max` — a large gap between `min` and
   `median` warns you that something else is contending for the GPU:
   ```bash
   cd python && uv run python - <<'PY'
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

   a = mx.random.normal((64 * 1024 * 1024,), dtype=mx.float32)
   b = mx.random.normal((64 * 1024 * 1024,), dtype=mx.float32)
   mx.eval(a, b)
   med, mn, mx_t = bench(lambda: a + b)
   print(f"Triad BW: {3 * a.nbytes / (med / 1000) / 1e9:.1f} GB/s (med={med:.2f}ms min={mn:.2f}ms max={mx_t:.2f}ms)")

   for label, dt in (("fp32", mx.float32), ("fp16", mx.float16), ("bf16", mx.bfloat16)):
       x = mx.random.normal((4096, 4096), dtype=dt)
       y = mx.random.normal((4096, 4096), dtype=dt)
       mx.eval(x, y)
       med, mn, mx_t = bench(lambda: x @ y)
       print(f"GEMM 4096^3 ({label}): {2 * 4096**3 / (med / 1000) / 1e12:.2f} TFLOPS (med={med:.2f}ms min={mn:.2f}ms)")
   PY
   ```

With those two numbers in hand:
- **Memory-bandwidth floor** (LLM `c=1` decode, Whisper decoder, small-batch
  projections): `bytes_read_per_step / measured_bandwidth`.
- **Compute floor** (LLM long prefill, Whisper 30 s encoder, wide TTS MLPs):
  `flops_per_step / measured_gemm_tflops`.

## Profile an LLM (Chat / VLM)

LLM profiling has three zoom levels: whole-pipeline (`mlx-air profile` or
`scripts/profile.sh`), per-module graph (`MLX_RUNTIME_NATIVE_GRAPH_PROFILE=1`),
and Metal GPU trace (`--metal`). Start at the top and only zoom in where the
previous level shows time is spent.

### 1. Whole-pipeline with `mlx-air profile`

`mlx-air profile` is the profiling entrypoint of the installed CLI;
`mlx-air profiler` is an alias. It runs in the same managed Python environment
as `mlx-air bench`.

#### Capture

```bash
mlx-air profile run --model mlx-community/Qwen2.5-7B-Instruct-4bit \
    --requests 4 --concurrency 2 --max-tokens 64 --stream --open
```

`run` starts its own native-mlx gateway on a free loopback port with pipeline
profiling enabled, waits for readiness, sends the requested number of
greedy chat requests (`temperature` 0) through `/v1/chat/completions`, stops
the gateway, and joins the client-side HTTP round trip of each request with
the worker events. Profiling must be enabled before the worker starts, so
`run` cannot attach to a server that is already running.

| Option | Default | Meaning |
| --- | --- | --- |
| `--model` | required | Checkpoint or local model path. |
| `--prompt` | fixed prompt | User message sent with every request. |
| `--max-tokens` | 64 | Completion tokens per request (1–8192). |
| `--requests` | 1 | Profiled requests (1–1000). |
| `--concurrency` | 1 | Requests in flight at once (1–64, at most `--requests`). |
| `--stream` | off | Use streaming chat completions. |
| `--metal` | off | Capture `pipeline.gputrace` for the first request; needs `MTL_CAPTURE_ENABLED=1`. |
| `--output-dir` | `./profiles/<run id>` | New or empty artifact directory. |
| `--readiness-timeout` | 900 | Seconds to wait for readiness. |
| `--request-timeout` | 600 | Seconds allowed per request. |
| `--open` | off | Open `profile.html` when finished. |

With `--metal`, only the first request runs under Metal frame capture. That
request runs many times slower, and the `.gputrace` can take several GiB even
for a few tokens (about 9 GiB for 8 tokens of a 7B 4-bit model). When other
requests exist, the captured request stays in the timeline and request table
but is excluded from the means and stage totals; use `--requests 2` or more
so a measured request remains.

The command prints the path of `profile.html` on stdout and a short stage
summary on stderr. It exits 0 when every request succeeded, 50 when the
server failed to start or any request failed, and 128 plus the signal number
when interrupted; the gateway is stopped in every case.

#### Visualize

`profile.html` loads nothing from the network. It shows:

- request count, mean worker latency, mean HTTP round trip, mean TTFT, and
  generated tokens;
- mean milliseconds per request for each pipeline stage, largest first;
- a zoomable timeline with one block per request and one row per component
  (scroll to zoom, drag to pan, hover for a span's duration, phase, and state);
- per-request and per-stage tables.

Rebuild the page for any profile directory, including ones captured with
`scripts/profile.sh` or `mlx-air bench diagnose`:

```bash
mlx-air profile view profiles/<run-id> --open
```

Worker warmup requests (request IDs starting with `warmup`) are excluded
unless you pass `--include-warmup`.

#### Compare

```bash
mlx-air profile compare profiles/before profiles/after --output compare.md
```

`compare` prints a Markdown table of mean milliseconds per request for request
latency, TTFT, and every stage. Each delta is candidate minus baseline, with a
percentage relative to the baseline; lower time is better, so a negative delta
is labeled `better (lower)`. Capture both profiles with the same model,
prompt, token count, request count, and concurrency: a stage that runs once
per batch is counted once for each request in the batch, so per-request means
are only comparable at the same concurrency. A profile comparison points at
where to look; confirm any performance conclusion with `mlx-air bench run`.

#### Profile from a Repository Checkout

The default validation checkpoint is
`mlx-community/Qwen2.5-7B-Instruct-4bit`. Override it when necessary:

```bash
bash scripts/profile.sh --checkpoint /path/to/checkpoint
```

Run `bash scripts/profile.sh --help` to list every option. Each flag also has
an `MLX_PROFILE_*` environment variable; a flag wins over its variable.

##### Capture a Pipeline Profile

Run the bounded public-gateway workload from the repository root:

```bash
bash scripts/profile.sh
```

By default, artifacts are written below the system temporary directory and
the gateway listens on port 18016. Choose a durable location, or another port
when 18016 is taken, with:

```bash
bash scripts/profile.sh --artifacts-dir "$PWD/profiles/native-mlx" --port 18516
```

The command starts the gateway with profiling enabled, waits for readiness,
sends a bounded request through `/v1/chat/completions`, joins gateway and worker
events, validates the required pipeline components, and shuts the gateway down.

#### Inspect the Artifacts

The trace directory contains:

- `pipeline-events.jsonl`: request-correlated stage events for scripts and
  detailed inspection.
- `pipeline-trace.json`: a Chrome Trace/Perfetto-compatible joined timeline.
- `pipeline-report.md`: stage totals ordered by their contribution to observed
  time.
- `gateway.log`: gateway and worker startup or failure output.

`mlx-air profile run` also writes `profile.html`, `profile-summary.json`
(per-request and per-stage totals), `runtime.toml`, and `worker.log`.

The worker writes these files incrementally while it serves requests: each
flush appends only the events recorded since the previous flush and re-renders
the report from running stage totals, so profiler overhead per request stays
constant over long profiled runs instead of growing with the stored event count.

Every event includes the run ID, request ID, backend, model, workload,
component, stage, monotonic timestamp, duration, and relevant token or terminal
metadata.

Open `pipeline-trace.json` in Perfetto or another Chrome Trace-compatible
viewer. Start with long `mlx/synchronize_eval` spans and gaps between model
steps, then compare them with scheduler selection, cache work, model dispatch,
detokenization, and transport events.

### 3. Capture a Metal Trace

Metal capture is heavier and must be enabled before the worker starts:

```bash
MTL_CAPTURE_ENABLED=1 bash scripts/profile.sh --metal
```

The profiler brackets only the bounded public request and writes
`pipeline.gputrace` in the trace directory. Open it with Xcode to inspect Metal
kernels and buffer activity.

Captured wall-clock includes profiler overhead. Treat it as diagnostic evidence,
not benchmark latency.

For lower-overhead whole-process CPU/GPU utilization, stalls, thermals, and
overlap analysis, capture a Metal System Trace with Instruments or `xctrace`
around the same bounded workflow.

#### Configure Profiling Manually

The host workflow sets these worker environment variables automatically:

| Variable | Purpose |
| --- | --- |
| `MLX_RUNTIME_NATIVE_PIPELINE_PROFILE=1` | Enables pipeline event collection. |
| `MLX_RUNTIME_NATIVE_PIPELINE_PROFILE_DIR` | Selects the artifact directory. |
| `MLX_RUNTIME_NATIVE_PIPELINE_PROFILE_RUN_ID` | Correlates gateway and worker events. |
| `MLX_RUNTIME_NATIVE_PIPELINE_PROFILE_WORKLOAD` | Labels the captured workload. |
| `MLX_RUNTIME_NATIVE_METAL_CAPTURE=1` | Enables bounded Metal capture. |

When profiling manually, set the variables before starting the Rust gateway so
the supervisor can forward them to the Python worker.

### 2. Per-module graph profiling (`MLX_RUNTIME_NATIVE_GRAPH_PROFILE=1`)

Once the pipeline timeline points at `model/forward` or `mlx/synchronize_eval`
rather than gateway/scheduler overhead, enable the model-agnostic graph
profiler (`python/mlx_worker/native_mlx/graph_profile.py`) to break down time
by embedding, projections, attention, MLP, normalization, LM head, and worst
layer:

```bash
MLX_RUNTIME_NATIVE_GRAPH_PROFILE=1 cargo run -p mlx_runtime_gateway
```

Send a short greedy request and read the graph gauges from `/metrics`:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mlx-community/Qwen2.5-7B-Instruct-4bit","messages":[{"role":"user","content":"Write four short tokens."}],"temperature":0.0,"max_tokens":4}' >/dev/null
curl -s http://127.0.0.1:8000/metrics | grep -E 'model_graph|executor_stage'
```

Graph profiling inserts `mx.eval()` around selected submodules, so treat its
numbers as diagnostic attribution only.

## Profile Speech-to-Text (Whisper)

`mlx-air profile` targets `/v1/chat/completions`. For Whisper, combine live
`/metrics` gauges (end-to-end serving) with a direct Python stage breakdown
(model internals).

### 1. Live server breakdown via `/metrics`

Start a standalone Whisper instance (or combined chat + `--transcription-model`
instance), send a representative audio clip, and query `/metrics`:

```bash
mlx-air serve --model mlx-community/whisper-large-v3-turbo-asr-fp16 --port 8310 --detach --name prof-stt
curl -s -X POST http://127.0.0.1:8310/v1/audio/transcriptions \
  -F "model=mlx-community/whisper-large-v3-turbo-asr-fp16" \
  -F "file=@sample.ogg" \
  -F "language=en" >/dev/null
curl -s http://127.0.0.1:8310/metrics | grep -E 'mlx_latency_by_backend_ms|mlx_audio_input_ms'
```

Look at the three gauges:
- `kind="gateway_queue"` — admission wait before the worker started the clip.
- `kind="audio_decode"` — decoding the upload (`miniaudio` or `ffmpeg` pipe) into 16 kHz PCM.
- `kind="audio_inference"` — Whisper inference (`FastWhisperModel`).

Stop the instance when finished (`mlx-air stop prof-stt`).

### 2. Direct Python stage-and-op breakdown

To split `audio_inference` into its hardware regimes (compute-bound 32-layer
encoder vs. memory-bandwidth-bound 4-layer decoder vs. word-timestamp
alignment), time each stage explicitly with `mx.eval()` barriers after warmup:

```bash
cd python && uv run python - <<'PY'
import pathlib, statistics, time, mlx.core as mx
from mlx_worker.transcription import load_whisper_model, read_audio

MODEL = "mlx-community/whisper-large-v3-turbo-asr-fp16"
wav_bytes = pathlib.Path("/path/to/sample.wav").read_bytes()

t0 = time.perf_counter()
samples = read_audio(wav_bytes)
decode_ms = (time.perf_counter() - t0) * 1000

model = load_whisper_model(MODEL)
_ = model.generate(samples, language="en", temperature=0.0, verbose=None)

mx.reset_peak_memory()
runs = []
for _ in range(5):
    t0 = time.perf_counter()
    out = model.generate(samples, language="en", temperature=0.0, verbose=None)
    mx.synchronize()
    runs.append((time.perf_counter() - t0) * 1000)

audio_s = samples.size / 16_000
med = statistics.median(runs)
print(
    f"audio={audio_s:.2f}s  decode={decode_ms:.1f}ms  "
    f"infer_med={med:.1f}ms (min={min(runs):.1f}, max={max(runs):.1f})  "
    f"RTFx={audio_s / (med / 1000):.1f}x  peak={mx.get_peak_memory()/1e6:.1f}MB"
)
PY
```

To inspect individual Whisper stages (encoder pass, cross-KV projection,
single-token decode loop, DTW alignment), time `model._encode_window(mel)` and
`model._decode_tokens(...)` inside `python/mlx_worker/whisper_fast.py` using
the same `bench(fn)` helper from Step 0.

## Profile Text-to-Speech (Supertonic 3)

Like Whisper, Supertonic 3 is profiled in two layers: live `/metrics` gauges
for serving overhead and a direct Python stage-and-op harness for the four
neural networks (`DurationPredictor`, `TextEncoder`, 8-step `Denoiser`, and
`Vocoder`).

### 1. Live server breakdown via `/metrics`

Start a standalone Supertonic 3 instance, send a clip, and inspect `/metrics`:

```bash
mlx-air serve --model ambassadia/supertonic-3-mlx --port 8311 --detach --name prof-tts
curl -s -X POST http://127.0.0.1:8311/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"ambassadia/supertonic-3-mlx","input":"Your flight departs at 14:30 from Gate 12.","voice":"F1","language":"en","response_format":"opus"}' \
  -o /tmp/sample.ogg
curl -s http://127.0.0.1:8311/metrics | grep -E 'mlx_latency_by_backend_ms|mlx_audio_output_ms'
```

Look at the three gauges:
- `kind="gateway_queue"` — time spent waiting behind an earlier request.
- `kind="speech_inference"` — all four Supertonic networks across every text chunk.
- `kind="speech_encode"` — `ffmpeg` OGG/Opus or WAV encoding (can become a major share of wall time on long 4,096-character texts).

Stop the instance when finished (`mlx-air stop prof-tts`).

### 2. Direct Python stage-and-op breakdown

Measure the full request first (without internal syncs), then run a separate
stage-breakdown pass that inserts `mx.eval()` between networks so you can see
which network dominates:

```bash
cd python && uv run python - <<'PY'
import statistics, time, mlx.core as mx
from mlx_worker.audio_codec import encode_clip, ensure_ffmpeg_on_path
from mlx_worker.supertonic.engine import (
    DENOISING_STEPS, MIN_CHUNK_SECONDS, NOISE_SEED, SAMPLE_RATE, load_supertonic_engine,
)
from mlx_worker.supertonic.network import LATENT_CHANNELS, SAMPLES_PER_LATENT
from mlx_worker.supertonic.number_words import spell_numbers
from mlx_worker.supertonic.text import DEFAULT_PACING, LANGUAGE_PACING, split_text

ensure_ffmpeg_on_path()
mx.set_cache_limit(256 * 1024 * 1024)
engine = load_supertonic_engine("ambassadia/supertonic-3-mlx")
text, voice, lang = "Your flight departs at 14:30 from Gate 12, total $245.50.", "F1", "en"
_ = engine.synthesize(text, voice=voice, language=lang, should_cancel=lambda: False)

# 1. End-to-end (no extra syncs)
mx.reset_peak_memory()
synth_ms, opus_ms = [], []
for _ in range(7):
    t0 = time.perf_counter()
    samples = engine.synthesize(text, voice=voice, language=lang, should_cancel=lambda: False)
    synth_ms.append((time.perf_counter() - t0) * 1000)
    t1 = time.perf_counter()
    _ = encode_clip(samples, SAMPLE_RATE, "opus")
    opus_ms.append((time.perf_counter() - t1) * 1000)

audio_s = samples.size / SAMPLE_RATE
med = statistics.median(synth_ms)
print(
    f"E2E: audio={audio_s:.2f}s  synth={med:.1f}ms (min={min(synth_ms):.1f}, max={max(synth_ms):.1f})  "
    f"opus={statistics.median(opus_ms):.1f}ms  RTFx={audio_s/(med/1000):.1f}x  peak={mx.get_peak_memory()/1e6:.1f}MB"
)

# 2. Diagnostic stage breakdown (adds mx.eval between stages)
nets, style = engine._networks, engine._styles[voice]
pacing = LANGUAGE_PACING.get(lang, DEFAULT_PACING)
chunks = [ids for c in split_text(spell_numbers(text, lang), pacing.max_chars)
          if (ids := engine._tokenizer.encode(c, lang))]
stage = {k: 0.0 for k in ("dur", "txt", "proj", "denoise", "voc")}
for text_ids in chunks:
    ids = mx.array([text_ids])
    t0 = time.perf_counter(); secs = nets._duration(ids, style.duration).item() / pacing.speed
    stage["dur"] += (time.perf_counter() - t0) * 1000

    n_samples = int(max(secs, MIN_CHUNK_SECONDS) * SAMPLE_RATE)
    latents = -(-n_samples // SAMPLES_PER_LATENT)
    noise = mx.random.normal((1, latents, LATENT_CHANNELS), key=mx.random.key(NOISE_SEED))

    t0 = time.perf_counter(); txt = nets._text(ids, style.speech); mx.eval(txt)
    stage["txt"] += (time.perf_counter() - t0) * 1000

    absent = nets._denoiser.uncond_masker
    absent_txt = mx.broadcast_to(absent.text_special_token.swapaxes(1, 2), txt.shape)
    t0 = time.perf_counter()
    conds = nets._denoiser.vector_field.project_conditions(
        mx.concatenate([txt, absent_txt]),
        mx.concatenate([nets._text.style_key, absent.style_key_special_token]),
        mx.concatenate([style.speech, absent.style_value_special_token]),
    )
    mx.eval([c for c in conds if c is not None])
    stage["proj"] += (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    latent = nets._denoiser(noise, txt, nets._text.style_key, style.speech, DENOISING_STEPS)
    mx.eval(latent)
    stage["denoise"] += (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter(); audio = nets._vocoder(latent); mx.eval(audio)
    stage["voc"] += (time.perf_counter() - t0) * 1000

print("Stages (ms):", {k: round(v, 2) for k, v in stage.items()})
PY
```

Once a stage dominates (typically the 8-step `VectorField` and then `Vocoder`),
zoom in one level further by timing individual blocks (`ConvNeXtBlock`,
`EdgePaddedConv`, `LayerNorm`, `pwconv1/gelu/pwconv2`, `TextConditioning`,
`StyleConditioning`) with the `bench(fn)` helper from Step 0.

## Interpret the Profile and Verify Changes

Use the profile to classify the bottleneck before picking an optimization:

| Symptom | Likely bottleneck | Typical levers |
| --- | --- | --- |
| `sum(op times) << stage time` or big gaps in `pipeline-trace.json` | Host dispatch, Python loops, or forced `mx.eval()` / `.tolist()` syncs | Remove mid-loop `mx.eval()`, use `mx.async_eval()`, precompute static masks/projections, compile subgraphs |
| Dominated by `EdgePaddedConv`, `LayerNorm`, `GELU`, elementwise ops, or `M=1` GEMVs | Memory bandwidth and intermediate buffer copies | Fold static weights (`gamma` into linear, batch-norm scale/shift), fuse into Metal kernels, quantize/narrow dtype |
| Dominated by large GEMMs (`B*L` above the GPU ridge point) | Compute (TFLOPS) | Narrow precision (`fp16`/`bf16` if parity holds), reduce redundant passes (cache encoder/prefix/voice projections) |
| Dominated by `speech_encode` / `audio_decode` / gateway wait | CPU / I/O outside MLX | Tune codec flags, avoid temp files, overlap CPU/GPU work |

When testing any optimization:
1. **Change one lever at a time.**
2. **Interleave baseline and candidate** (`[base, cand, base, cand, ...]`) in
   the same process so background thermal or GPU drift affects both sides
   equally; report median, min, and max.
3. **Check parity before celebrating speed:**
   - **LLM:** greedy token ID match against reference.
   - **STT:** greedy transcript and word-timestamp match across EN/VI/JA clips.
   - **TTS:** waveform `max_abs_diff`, RMSE, SNR (dB), plus Whisper round-trip
     transcription parity on numbers, dates, and mixed-language sentences.
4. **Confirm on the real serving path** with `mlx-air bench run` (for LLMs) or
   the capability's host-validation script (`native_audio_transcription.sh`,
   `native_speech_synthesis.sh`) with profiling disabled.

## Troubleshoot a Failed Capture

- If the script rejects the host architecture, run it on an Apple Silicon Mac.
- If Metal capture reports a missing startup flag, restart with
  `MTL_CAPTURE_ENABLED=1` in the gateway environment.
- If readiness times out, inspect `gateway.log` for checkpoint, tokenizer, or
  MLX startup errors.
- If a required component is missing, inspect `pipeline-events.jsonl` for the
  request ID printed by the script. Warmup events have a different request ID
  and do not satisfy public-request validation.
- If the trace is too large, reduce the workload instead of profiling a full
  benchmark suite.

After diagnosis, disable profiling and reproduce any performance comparison
with the normal benchmark workflow.
