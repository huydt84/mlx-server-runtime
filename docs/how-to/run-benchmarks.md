# How to Run Benchmarks

`mlx-air bench` is the benchmark entrypoint. A run measures every workload its
suite covers on each (model, runtime configuration) pair, and stores the
selected configuration next to its measurements.

## Run a Suite

```bash
mlx-air bench run --suite smoke
mlx-air bench run --suite optimization --focus scheduler
```

Suites, focuses, workloads, and models are defined in
[`benchmarks/config/default.toml`](../../benchmarks/config/default.toml):

| Suite | Rounds × trials | Coverage |
|-------|-----------------|----------|
| `smoke` | 2 × 1 | Four workloads on the primary model. A wiring check only; not enough for an optimization claim. |
| `optimization` | 2 × 2 | Each model role on the workloads it is meant to exercise. |
| `release` | 2 × 3 | Release-gate coverage. |
| `exhaustive` | 2 × 4 | Every workload on every model role. |
| `mlx_lm_comparison` | 2 × 2 | native-mlx `overlap` against the `mlx_lm` baseline on the Qwen3.5 hybrid checkpoints (`hybrid_binary`, `hybrid_ternary`). |
| `mail_assistant` | 2 × 2 | A local mail assistant's traffic on Qwen3-8B: `mail_v1` (the v1 backend with every worker default, as `mlx-air serve --backend v1` runs it) against `mail_native` (native-mlx with its defaults, the default backend). |
| `packed_prefill` | 2 × 3 | Long-prompt prefill on the 5.4 GB Inkling-2-Mini pack (`cold_prefill_2k_c1`), with `interactive_stream_c1` and `decode_128_c1` to check short steps, on the `packed` configuration. |
| `speculation` | 2 × 2 | Inkling-2-Mini's 5.4 GB and 12.8 GB packs (`packed_small`, `packed_large`): native-mlx `overlap` without (`packed`) and with (`packed_drafter`) the drafter. |
| `tiled_weights` | 2 × 2 | `FermionResearch/Neutrino-2` (`packed_tiled`) without a drafter (`packed`), with the Inkling-2-Mini drafter (`packed_drafter`), and with its own draft head (`packed_draft_head`): 128-token decode, interactive TTFT, 2K cold prefill, and 4-request concurrent decode. |
| `long_context` | 2 × 1 | `FermionResearch/Neutrino-2` (`packed_tiled`) with 16-bit (`long_kv16`) and 4-bit (`long_kv4`) KV: 128-token decode after prompts of about 30,000 and 59,000 tokens, and after short prompts. Takes about 40 minutes on an M4 Pro. |
| `loyal_gguf` | 1 × 2 | `LoyalAI/loyal-6gb` GGUF ternary checkpoint (`hybrid_loyal_gguf`) on native-mlx `overlap`: interactive TTFT, 128-token decode TPOT, 4-request concurrent decode, and 2K cold prefill. |
| `transcription` | 2 × 2 | Standalone Whisper (`mlx-community/whisper-large-v3-turbo-asr-fp16`) across `transcription_default` (VAD batched chunks), `transcription_sequential` (`MLX_RUNTIME_TRANSCRIPTION_VAD=off`), and `transcription_8bit` (`MLX_RUNTIME_TRANSCRIPTION_QUANTIZATION=8bit`) on short and long synthesized English speech, reporting latency, throughput (`audio s/s`), and WER. |
| `retrieval` | 2 × 2 | Text embedding (`mlx-community/Qwen3-Embedding-0.6B-bf16`) on 64 texts of 64 to 2,048 tokens, a 24-token query, and 16 concurrent 256-token texts; reranking (`mlx-community/Qwen3-Reranker-0.6B-4bit`) of 64 passages of 256 to 512 tokens. |
| `image_generation` | 2 × 2 | FLUX.2-klein (`image_flux2`) drawing (`image_flux2_1024_c1`) and editing (`image_edit_1024_c1`) 1024×1024 images in 4 steps, and Z-Image-Turbo (`image_z`) drawing them in 8 (`image_z_1024_c1`), one at a time: end-to-end latency. |
| `vlm` | 2 × 2 | Native vision-language and document OCR on `mlx-community/Qwen3-VL-4B-Instruct-4bit` (`vlm_screenshot_ttft_c1` cold `1440×900` UI screenshot TTFT, `vlm_multiturn_cached_image` warm-prefix follow-up turn) and `mlx-community/DeepSeek-OCR-2-4bit` (`ocr_dense_pdf_page` `1024×1448` multi-crop PDF OCR end-to-end latency). |
| `mla` | 2 × 2 | Long-context decode on `mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx` with a latent KV pool: 128 tokens after a prompt of about 16,000 tokens (`mla_long_context_16k_c1`, TPOT), and four concurrent sessions of about 8,000 tokens sharing a prefix (`mla_long_context_32k_c4`, output throughput). |
| `block_diffusion` | 2 × 2 | Block diffusion on `mlx-community/LLaDA2.1-mini-4bit` with the published speed (`diffusion_speed`) and quality (`diffusion_quality`) thresholds: 256 tokens for one request at a time (`diffusion_code_c1`, end-to-end latency) and 128 tokens for four at once (`diffusion_batch_c4`, output throughput). |
| `world_model` | 2 × 2 | Native JEPA world models on `mlx-community/V-JEPA2-AC-vitg` (`world_ac_encode_c1`, `world_ac_rollout_h4_c1`, `world_ac_plan_h2_c1`) and `mnmly/vjepa2.1-vit-large-384` (`world_v21_encode_video_c1`, `world_v21_masked_predict_c1`): end-to-end latency and request throughput over `/v1/world/{encode,predict,plan}`. |

The `smoke`, `optimization`, `release`, and `exhaustive` suites run the native
`serial` and `overlap` runtime configurations. The `mlx_lm` runtime
configuration runs the v1 backend, which serves through `mlx-lm`'s
`BatchGenerator` behind the same gateway, so it measures `mlx-lm` under the
same load generator, prompts, and HTTP path as native-mlx. Its prompt cache
is off, because native-mlx keeps no prefix cache for hybrid models and the v1
backend does not clear its cache before cold-cache trials. Each
round starts one server per (model, runtime configuration) pair, and the
runtime order alternates between rounds and models to cancel order bias.
Before measuring, each workload runs once with distinct warmup prompts of the
same shape; warmup requests are recorded but never measured.

While it runs, the command prints one progress line per completed trial to
stderr, for example `[12/176] round 1 primary/serial decode_128_c1 trial 1: 4
ok, 0 errors`. `results.json` and `report.md` are rewritten after every trial.

The run stops at the first failure instead of measuring the remaining
workloads: a server whose startup fails (the gateway exits or `/startup`
reports `failed`) ends it at `readiness`, and the first trial with a failed
request or a broken measurement contract ends it at `measurement` or
`validation`. `results.json` keeps the trials completed so far, marks the run
`failed`, and names the first error; the command exits with status 50.

Cold-cache workloads clear the prefix cache before each trial and fail
validation if a request reuses cached tokens. A model whose chat template puts
the same prefix before every prompt sets `cold_cache_allowance_tokens` to the
number of cached tokens that prefix produces. `warm-prefix` and `primed`
workloads send each shared prefix once before every trial; `warm-prefix`
fails validation unless every request reuses part of its prompt, while
`primed` records whatever the backend reuses, so a backend without prefix
reuse can be compared on the same traffic.

The `mail_assistant` prompts use a mail client's real system prompt and its
summary, triage, and digest task prompts, with synthetic emails generated from
the configured seed; bodies range up to the client's 2000-token cap. Requests
are non-streaming with a 400-token output cap, one at a time
(`mail_assistant_c1`) and two in flight (`mail_assistant_c2`). The suite keeps
`[sampling] temperature = 0`, so outputs are comparable token for token; the
client itself samples at 0.2 and retries malformed JSON at 0.

`--focus` is optional. A focus (`gateway`, `prefill`, `decode`, `scheduler`,
`cache`, `mail_assistant`, `embedding`, `rerank`, `transcription`, `vlm`, `mla`, `block_diffusion`) narrows the suite to the focus's
models and workloads.

Use `--benchmark-config PATH` to load a different TOML file. Use
`--server-mode external --base-url URL` to measure an already running server
instead of letting the command launch one; the selection must then resolve to
exactly one model and runtime configuration.

## Metrics

Every workload reports each metric it can measure. Its `primary_metric` is
shown in bold in `report.md` and is the one calibration tracks.

| Metric | Unit | Better | Notes |
|--------|------|--------|-------|
| `ttft` | ms | lower | Streaming workloads only. |
| `tpot` | ms | lower | Streaming workloads only. |
| `end_to_end_latency` | ms | lower | |
| `aggregate_output_tokens_per_second` | tokens/s | higher | Per trial. |
| `audio_seconds_per_second` | audio s/s | higher | Per trial; transcription workloads only. |
| `input_tokens_per_second` | tokens/s | higher | Per trial; embedding and rerank workloads only. |
| `requests_per_second` | requests/s | higher | Per trial; embedding and rerank workloads only. |

Each trial's mean is one observation. A summary row gives the mean, median,
min–max, and coefficient of variation across trials, plus a request-level p95
that pools all requests in those trials.

## Artifacts

Results are written beneath `artifacts/benchmark/<timestamp>-<pid>/` in the
invocation directory, or under `--output-dir`. `results.json` holds the
configuration, raw request samples, summaries, environment, and runtime
counters. `report.md` is the readable summary.

## Host Contention Guard

`mlx-air bench run` monitors host health before starting servers, before and
after every warmup and trial, and live every two seconds while a trial is in
flight. If competing host load threatens measurement validity — CPU 1-minute
load average above `0.75 × CPU count`, system-wide free memory below 20%,
active swap I/O above 64 MiB per trial (or 16 MiB/s), swap usage growing by
more than 128 MiB during a trial, or macOS thermal throttling
(`CPU_Speed_Limit < 100`) — the run aborts immediately at
`failure_stage = "host_contention"`, stops the server, preserves all earlier
clean trials in `results.json`, and prints the exact `--resume` command.

Pass `--no-host-guard` (or `MLX_AIR_BENCH_HOST_GUARD=0`) to disable the guard.
Individual limits can be tuned with `MLX_AIR_BENCH_MAX_LOAD_RATIO`,
`MLX_AIR_BENCH_MIN_FREE_MEMORY_PERCENT`, `MLX_AIR_BENCH_MAX_SWAP_IO_MIB`,
`MLX_AIR_BENCH_MAX_SWAP_USED_DELTA_MIB`, `MLX_AIR_BENCH_MAX_SWAP_RATE_MIB_S`,
`MLX_AIR_BENCH_MIN_CPU_SPEED_LIMIT_PERCENT`, `MLX_AIR_BENCH_HOST_POLL_SECONDS`,
and `MLX_AIR_BENCH_HOST_PREFLIGHT_SECONDS`.

## Resume an Unfinished Run

Results are saved after every trial. Continue a failed, host-contended, or
interrupted run with the same selection and its output directory:

```bash
mlx-air bench run --suite long_context --output-dir results/long-context --resume
```

Valid trials are kept and only the missing ones run, after a new warmup. Any
trial with failed requests or host contention is dropped and measured again. The
command refuses to resume when the configuration, the MLX Air distribution, or
the host differs, because one result must not mix them. `results.json` lists
each continuation under `resumptions`.

## Profiling and Diagnostics

Performance rows are always collected with profiling disabled. Diagnostics run
afterwards in separate server processes:

```bash
mlx-air bench run --suite optimization --profile representative
```

`--profile representative` runs the first target of each diagnostic family the
suite lists; `--profile all` runs every target. With `--focus`, only the
diagnostic family of the same name runs. To collect diagnostics for an existing
result:

```bash
mlx-air bench diagnose --result artifacts/benchmark/<run>/results.json --workload-family decode
mlx-air bench diagnose --result artifacts/benchmark/<run>/results.json --all
```

Diagnostic timings never become benchmark rows.

## Calibrate Repeatability

```bash
mlx-air bench calibrate --suite optimization --focus scheduler --repetitions 5
```

Calibration repeats the same run and reports the coefficient of variation of
each primary metric's mean across repetitions. A row is unstable when it
exceeds `[calibration] max_cv_percent`.

## Compare Two Versions

Prepare each distribution independently, run the same suite, focus, and
configuration against both, and compare their `results.json` files with
`mlx-air bench compare`:

```bash
mlx-air bench compare artifacts/benchmark/baseline artifacts/benchmark/candidate --require-parity
```

For floating-point modalities (such as embeddings or world models), pass
`--max-rel-l2 TOL` with `--require-parity` to verify `output_values` stay
within tolerance while reporting `max_abs_diff` and `rel_l2`.

From a source checkout, use `scripts/dev-bench.sh` so benchmarks always build
and run against the release gateway binary (`target/release/mlx_runtime_gateway`):

```bash
scripts/dev-bench.sh run --suite optimization --focus scheduler
scripts/dev-bench.sh compare benchmarks/results/before benchmarks/results/after
```

Require matching workload inputs and output/token parity, and state the exact
suite, focus, models, and workloads covered by the verdict. Do not claim an
optimization from a smoke run or a profiled timing.

Run `mlx-air bench run --help` for the full argument list.
