# MLX Server Runtime

Rust control plane + Python MLX worker for local Apple Silicon inference.

> A serious local MLX inference service for Apple Silicon.
> This is **not** a proxy around `mlx_lm.server`.
> Rust owns serving. Python owns model execution.

## Documentation

Full documentation is in the [`docs/`](docs/) directory:

| Document | Description |
|----------|-------------|
| [Getting Started](docs/tutorial/getting-started.md) | Zero to first inference in 10 steps |
| [Architecture](docs/explanation/architecture.md) | Design rationale and system design |
| [Architecture Decision Records](docs/adr/README.md) | Individual decisions, with context and consequences |
| [Blog](docs/blog/README.md) | Inference optimization deep dives, in general and on Apple Silicon |
| [Changelog](CHANGELOG.md) | Notable changes per release |
| [HTTP API Reference](docs/reference/api.md) | All endpoints, schemas, error codes |
| [Configuration Reference](docs/reference/configuration.md) | All TOML fields and defaults |
| [IPC Protocol](docs/reference/protocol.md) | UDS handshake and frame format |
| [Profile Inference](docs/how-to/profiling.md) | Capture and interpret whole-pipeline timing |
| [Contributing](CONTRIBUTING.md) | Add model architectures, debug layer output, and profile model graphs |

## Quick Start

Install the latest Apple Silicon release:

```bash
curl -fsSL \
  https://github.com/huydt84/mlx-server-runtime/releases/latest/download/install.sh |
  sh

~/.local/bin/mlx-air version
~/.local/bin/mlx-air doctor
```

`mlx-air doctor` checks that the configured port (8000 by default) is free.
Pass `--port` to check the port you will serve on, for example
`mlx-air doctor --port 8080`, or `--config` to read it from a runtime config.

Serve a model. `--memory-utilization` (default `0.5`) is the share of the
Mac's Metal working set for the weights and KV cache together, like vLLM's
`--gpu-memory-utilization`; `--kv-cache-memory 4GiB` pins the KV pool instead
(see [`[memory]`](docs/reference/configuration.md#memory)):

```bash
~/.local/bin/mlx-air serve --model mlx-community/Qwen3-8B-4bit \
  --memory-utilization 0.6
```

The default backend is `native-mlx`, which serves the architectures listed in
[native-mlx](docs/reference/native-mlx-v2.md#support-boundary) with a paged KV
cache, including native vision-language and document OCR models
(`Qwen3-VL-4B-Instruct-4bit`, `DeepSeek-OCR-2-4bit`), DeepSeek MLA models
(`DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx`), and block-diffusion models
(`LLaDA2.1-mini-4bit`) directly via `--model`.
Add `--backend v1` to serve any other `mlx-lm` checkpoint or a legacy
`--vlm-model` sidecar; a checkpoint native-mlx does not implement fails at
startup and names that flag.

Add `--transcription-model` to serve Whisper speech-to-text next to the chat
model on `/v1/audio/transcriptions` and `/v1/audio/translations`. WAV, MP3,
and FLAC work out of the box; m4a, mp4, ogg, and webm uploads need `ffmpeg`
(`brew install ffmpeg`):

```bash
~/.local/bin/mlx-air serve --model mlx-community/Qwen3-8B-4bit \
  --transcription-model mlx-community/whisper-large-v3-turbo-asr-fp16
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=mlx-community/whisper-large-v3-turbo-asr-fp16 -F file=@speech.wav
```

To run speech-to-text on its own, pass the Whisper checkpoint as `--model`. The
instance loads nothing else and answers 404 on the chat endpoint:

```bash
~/.local/bin/mlx-air serve --model mlx-community/whisper-large-v3-turbo-asr-fp16 \
  --port 8001 --detach --name whisper
```

Text-to-speech works the same way with a Supertonic 3 checkpoint. It serves
`/v1/audio/speech` in 31 languages and needs `ffmpeg`:

```bash
~/.local/bin/mlx-air serve --model ambassadia/supertonic-3-mlx \
  --port 8002 --detach --name speech
curl http://127.0.0.1:8002/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"model": "ambassadia/supertonic-3-mlx", "voice": "F1", "language": "en", "input": "Hello there."}' \
  -o hello.ogg
```

Embedding and reranking for retrieval work the same way with a Qwen3 embedder or
reranker, on `/v1/embeddings` and `/v1/rerank`:

```bash
~/.local/bin/mlx-air serve --model mlx-community/Qwen3-Embedding-0.6B-bf16 \
  --port 8003 --detach --name embeddings
~/.local/bin/mlx-air serve --model mlx-community/Qwen3-Reranker-0.6B-4bit \
  --port 8004 --detach --name rerank
curl http://127.0.0.1:8003/v1/embeddings -H 'Content-Type: application/json' \
  -d '{"model": "mlx-community/Qwen3-Embedding-0.6B-bf16", "input": ["def add(a, b): return a + b"]}'
```

Image generation works with FLUX.2-klein, which also edits images, or
Z-Image-Turbo, on `/v1/images/generations` and `/v1/images/edits`:

```bash
~/.local/bin/mlx-air serve --model mflux-community/flux2-klein-4b-mflux-q4 \
  --port 8005 --detach --name images
curl http://127.0.0.1:8005/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"model": "mflux-community/flux2-klein-4b-mflux-q4", "prompt": "A red fox resting in fresh snow"}' \
  | python3 -c 'import base64, json, sys; open("fox.png", "wb").write(base64.b64decode(json.load(sys.stdin)["data"][0]["b64_json"]))'
```

JEPA world models work with V-JEPA 2-AC (`mlx-community/V-JEPA2-AC-vitg`),
V-JEPA 2.1 (`mnmly/vjepa2.1-vit-large-384`, `apiantonio/vjepa2.1-vit-base-384`),
and official V-JEPA 2 (`facebook/vjepa2-vitl-fpc64-256`) checkpoints on
`/v1/world/encode`, `/v1/world/predict`, and `/v1/world/plan`:

```bash
~/.local/bin/mlx-air serve --model mlx-community/V-JEPA2-AC-vitg \
  --port 8006 --detach --name world
```

With `--detach --name NAME --port PORT` the command returns once the instance
is ready. If the worker cannot start (for example the memory settings cannot
hold the model), it stops the launchd service and reports the error right
away instead of waiting for the startup timeout.

Run the same command again to update. To install or roll back to a specific
release, pass its version to the installer:

```bash
curl -fsSL \
  https://github.com/huydt84/mlx-server-runtime/releases/latest/download/install.sh |
  sh -s -- --version 0.1.0
```

Uninstall the distribution while preserving models, runtime state, logs, and
benchmark results:

```bash
curl -fsSL \
  https://github.com/huydt84/mlx-server-runtime/releases/latest/download/install.sh |
  sh -s -- --uninstall
```

To build from source instead:

```bash
# Build
cargo build --workspace
cd python && uv sync && cd ..

# Run
cargo run --bin gateway

# In another terminal
curl http://127.0.0.1:8000/ready
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"mlx-community/Qwen2.5-7B-Instruct-4bit","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

## Endpoints

- `GET /live` checks whether HTTP process is alive.
- `GET /ready` checks whether current model can serve requests.
- `GET /startup` reports startup phase.
- `GET /health` remains backwards-compatible with liveness-style checks.
- `GET /version` reports the gateway package version.
- `GET /models` lists configured model state.
- `GET /models/{model}/status` returns detailed model lifecycle state.
- `GET /models/{model}/ready` returns model-specific readiness.
- `GET /metrics` exposes Prometheus metrics.
- `POST /v1/chat/completions` serves OpenAI-compatible chat completions.
- `POST /v1/audio/transcriptions` and `POST /v1/audio/translations` serve
  OpenAI-compatible Whisper speech-to-text when the main model is a Whisper
  checkpoint or a transcription model is configured.
- `POST /v1/audio/speech` serves OpenAI-compatible text-to-speech when the main
  model is a Supertonic 3 checkpoint.
- `POST /v1/embeddings` serves OpenAI-compatible text embeddings when the main
  model is a Qwen3 embedder.
- `POST /v1/rerank` serves Cohere- and Jina-compatible reranking when the main
  model is a Qwen3 reranker.
- `POST /v1/images/generations` and `POST /v1/images/edits` serve
  OpenAI-compatible image generation and editing when the main model is
  FLUX.2-klein or Z-Image-Turbo (generation only).
- `POST /v1/world/encode`, `POST /v1/world/predict`, and `POST /v1/world/plan`
  serve latent encoding, action-conditioned or masked latent prediction, and
  CEM trajectory planning when the main model is a V-JEPA 2, V-JEPA 2-AC, or
  V-JEPA 2.1 world model.

## Telemetry

Default config enables Prometheus metrics:

```toml
[telemetry]
enable_prometheus = true
metrics_path = "/metrics"
```

Request logs are structured JSON lines written by the Rust gateway and include:

- `request_id`
- `model`
- `prompt_tokens`
- `max_tokens`
- `stream`
- `queue_time_ms`
- `ttft_ms`
- `latency_ms`
- `completion_tokens`
- `finish_reason`
- `cancelled`
- `error`

## Benchmarks

`mlx-air bench` is the benchmark entrypoint:

```bash
mlx-air bench run --suite smoke
mlx-air bench run --suite optimization --focus scheduler
```

Fair performance runs keep profiling disabled; diagnostics run as separate
processes and never become benchmark rows. Suites, focuses, profiling,
calibration, and the two-version comparison workflow are described in
[Run benchmarks](docs/how-to/run-benchmarks.md).

## Profiling

Whole-pipeline profiling helps explain latency across the Rust gateway, worker
transport, Python runtime, scheduler, executor, cache, model, MLX
synchronization, detokenization, and response streaming. It is disabled by
default and must remain off during fair benchmark runs.

`mlx-air profile` (alias `mlx-air profiler`) captures, visualizes, and
compares profiles on an Apple Silicon host:

```bash
mlx-air profile run --model mlx-community/Qwen2.5-7B-Instruct-4bit --requests 4 --concurrency 2 --open
mlx-air profile view profiles/<run-id> --open
mlx-air profile compare profiles/before profiles/after
```

`run` writes request-correlated JSONL events, a Chrome Trace/Perfetto
timeline, a Markdown stage report, and a self-contained interactive
`profile.html`. For options, optional Metal capture, artifact interpretation,
and failure handling, see [Profile inference](docs/how-to/profiling.md).
