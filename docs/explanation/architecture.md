# Architecture

## Why Rust + Python?

The decision to use two languages rather than one is deliberate. Each language owns what it does best.

**Rust handles serving.** The control plane needs concurrency, predictable latency, and strong resource isolation. Rust provides:

- Thread-per-connection with no GC pauses.
- Precise control over memory and blocking behavior.
- A type system that prevents data races across shared scheduler state.
- A mature HTTP/SSE ecosystem (even with raw TCP in this implementation).

**Python handles inference.** MLX is a Python-native framework. The model ecosystem, tokenizer integrations, and generation primitives are all in Python. Trying to port model execution to Rust would:

- Duplicate thousands of lines of model code.
- Create a permanent lag behind `mlx-lm` upstream changes.
- Lose access to the MLX community's optimized kernels.

The boundary between them is the IPC protocol — a contract, not a shared address space.

## Why Not Proxy to `mlx_lm.server`?

The naive approach would be an HTTP proxy:

```
Client → Rust → HTTP → mlx_lm.server → MLX
```

This is simple to implement but introduces:

- **Duplicate serving logic.** Both Rust and `mlx_lm.server` would parse requests, manage queues, and handle streaming.
- **Double HTTP overhead.** Every request passes through two HTTP stacks with separate serialization.
- **No worker supervision.** Rust cannot distinguish between `mlx_lm.server` being slow vs. crashed.
- **No end-to-end cancellation.** The proxy model makes clean cancellation difficult — the Rust layer can drop its connection, but the upstream `mlx_lm.server` may continue generating.

The project instead uses a custom Python worker that calls `mlx-lm` APIs directly:

```
Client → Rust (HTTP/SSE) → Unix Socket (JSON) → Python Worker → mlx-lm (direct calls)
```

Rust owns the client-facing experience. Python owns inference. The IPC contract between them is minimal.

## Control Plane vs. Worker Boundary

The boundary is defined by responsibility, not performance.

| Owned by Rust | Owned by Python |
|--------------|-----------------|
| HTTP parsing and response | Model loading and caching |
| SSE frame formatting | Tokenization |
| Queue admission and backpressure | Generation loop |
| Request cancellation | KV cache management |
| Client disconnect detection | Sampling |
| Worker process lifecycle | MLX tensor operations |
| Prometheus metrics | Batching |
| Structured logging | Prompt caching |

Rust never touches a tensor. Python never reads an HTTP header.

## Backend-Specific Generation

The Python worker now has two serving paths with different ownership splits:

| Backend | Execution primitive | Scheduling behavior |
|---------|---------------------|---------------------|
| Text LLM (`native-mlx`) | Repo-owned native runtime, scheduler, executor, and registered MLX architecture plans | Iteration-level continuous batching with chunked prefill, alternating decode and prefill steps |
| VLM | `mlx_vlm.generate.BatchGenerator` plus repo-owned worker lifecycle/cache policy | Continuous batching with APC reuse and vision-feature caching |
| Speech-to-text (either backend) | `mlx_audio` Whisper (`model.generate`) | One request at a time, run to completion; next to a chat model, between text/VLM scheduler steps |
| Text-to-speech (either backend) | Repo-owned Supertonic 3 networks (`mlx_worker/supertonic`) | One request at a time, one sentence-sized chunk after another |
| Embedding and reranking (either backend) | Native Qwen3 weights in a cache-free packed forward pass (`mlx_worker/retrieval`) | Texts of all waiting requests share steps of up to 4,096 tokens |
| Image generation (either backend) | Repo-owned FLUX.2-klein and Z-Image-Turbo networks (`mlx_worker/images`) | One request at a time, one image after another |
| World models (either backend) | Repo-owned V-JEPA 2, V-JEPA 2-AC, and V-JEPA 2.1 networks (`mlx_worker/world_model`) | One request at a time; CEM planning runs microbatched rollouts in-worker |

For native text serving, Rust still owns HTTP/SSE, outer admission, worker
supervision, and telemetry projection. Python owns prompt construction,
tokenization, request lifecycle, scheduling, KV cache lifecycle policy,
executor batch preparation, and native MLX model execution. Bootstrap resolves
one lazy architecture manifest into a frozen execution plan, so unrelated model
families are not imported or inspected on the request path. Pure transformer
families use the pure paged-KV/attention bundle; LFM2 selects its separate
hybrid convolution-state bundle at startup, and Inkling-2-Mini its windowed
two-pool bundle. Shared batch packing, sampling,
diagnostics orchestration, and request lifecycle remain outside `models/`, so
another compatible model does not require another executor or scheduler.

The executor exposes an explicit prepare/dispatch/resolve seam.
`MLX_RUNTIME_NATIVE_EXECUTION_MODE=overlap` is the default; `serial` resolves
every step before building the next. `overlap` mode runs on the owner thread with
MLX asynchronous evaluation and dispatches step N+1 before step N resolves
whenever N+1 does not need N's resolved state, so at most two steps are
outstanding.
N's cache append is published without waiting for the GPU. A decode step
after N reads the sampled tokens of N's rows directly on the device; rows that
were not in N use their resolved tokens. A prefill step after a decode step
does not depend on it. A decode step after a decode step is enqueued on the
GPU before N resolves. Any other chained step is only built before N resolves
and is enqueued after N's events are returned, because enqueueing behind a
long prefill blocks while Metal's command queue is full. Decode and prefill steps still alternate; a prefill step
with no decode work to follow is resolved before the next step is selected.
Rows known to stop after N (cancelled, finished, or at `max_tokens`) are not
chained; a row that N ends with a terminal token runs one extra token in N+1,
which is discarded. A request that arrives while N+1 is already queued starts
after N+1, so overlap trades up to one step of time-to-first-token for no GPU
idle time between steps. Result-independent detokenization and
transport work for step N runs while step N+1 is outstanding. No background
Python executor thread is used.

For VLMs, the runtime still exposes continuous batching, upstream APC reuse,
and repeated-image feature caching through the worker. This is not
PagedAttention and not literal vLLM parity; it is the closest Apple Silicon
implementation of the same serving shape. Mixed text+VLM serving uses the same
worker process under bounded arbitration.

The optional transcription model runs inside the same worker process. Rust
parses the OpenAI multipart upload, enforces the size limit, and sends the file
base64-encoded over IPC; Python decodes the audio and runs Whisper. Because a
transcription runs synchronously on the worker's model thread, chat scheduling
pauses for its inference time. The gateway loads the model with a one-second
silent warmup request right after the worker reports ready.

A Whisper or Supertonic 3 checkpoint can also be the main model. The worker reads the model's
`config.json` before it imports a text engine; for a speech model it runs a
separate loop (`mlx_worker/speech_worker.py`) that loads only that model, warms
it up before reporting ready, and names the model kind in its status messages.
The gateway serves only the endpoints of that kind
([ADR-0018](../adr/0018-speech-models-as-standalone-instances.md)).

Supertonic 3 turns text into speech with four small networks: a duration
predictor, a text encoder, a flow-matching denoiser, and a vocoder. The worker
writes numbers out as words, splits the text into chunks, and synthesizes them
in order, polling for cancellation in between
([ADR-0019](../adr/0019-supertonic-3-text-to-speech.md)).

A Qwen3 embedder or reranker is served the same way, by
`mlx_worker/retrieval_worker.py`. It needs one forward pass per text and no
KV cache, so it does not use the chat scheduler. A step lays whole texts end to
end without padding and attends within each text. The documents of a rerank
request share one copy of the instruction and query in each step
([ADR-0024](../adr/0024-packed-forward-for-retrieval-models.md)).

An image checkpoint is served by `mlx_worker/image_worker.py`. A Qwen3 text
encoder turns the prompt into features, a transformer removes noise from a latent
image in 4 or 8 steps, and an autoencoder turns the result into pixels. The
worker polls for cancellation between steps.

A JEPA world-model checkpoint (V-JEPA 2, V-JEPA 2-AC, or V-JEPA 2.1) is served
by `mlx_worker/world_model_worker.py`. A 3D-RoPE Vision Transformer encodes
images or video clips into latent patch grids, while an optional action-conditioned
or masked latent predictor forecasts future or missing latent tokens. For
V-JEPA 2-AC, Cross-Entropy Method (CEM) trajectory planning runs microbatched
rollouts inside the Python worker, polling for cancellation between iterations
([ADR-0029](../adr/0029-jepa-world-models-and-cem-planning.md)).

Worker scheduling and cache behavior are controlled with backend-specific
environment variables:

- `MLX_RUNTIME_TEXT_PROMPT_CONCURRENCY`
- `MLX_RUNTIME_TEXT_DECODE_CONCURRENCY`
- `MLX_RUNTIME_TEXT_PREFILL_CHUNK_SIZE`
- `MLX_RUNTIME_VLM_PROMPT_CONCURRENCY`
- `MLX_RUNTIME_VLM_DECODE_CONCURRENCY`
- `MLX_RUNTIME_VLM_PREFILL_CHUNK_SIZE`
- `MLX_RUNTIME_TEXT_CACHE_BUDGET_BYTES`
- `MLX_RUNTIME_VLM_APC_BUDGET_BYTES`
- `MLX_RUNTIME_VISION_FEATURE_CACHE_BUDGET_BYTES`

The old generic prompt/decode/prefill variables remain as compatibility aliases
when the backend-specific values are unset.

## IPC Design

The IPC uses a **Unix domain socket** with **newline-delimited JSON frames**.

### Why UDS + JSON?

- **UDS** provides lower latency and higher throughput than TCP loopback on macOS. No port allocation, no kernel TCP stack overhead.
- **UDS flow:** Rust binds a `UnixListener`, spawns the worker, the worker connects, bootstrap handshake completes, then all inference traffic flows over the same connection.
- **JSON** (not MessagePack, not Protobuf) is used in the current phase for debuggability. Every frame can be inspected with `nc -U` or a text editor. Encoding and decoding are trivial in both languages. The frame format is a single JSON object terminated by `\n` — no streaming parser required.
- **MessagePack** can replace JSON later if profiling shows serialization as a bottleneck. The protocol is designed so that only the encode/decode layer changes, not the message shapes.

### Bootstrap Sequence

```
1. Rust: bind UnixListener, set non-blocking
2. Rust: spawn worker (python -m mlx_worker.main)
3. Worker: connect to socket
4. Worker: send STATUS frames (loading_weights → initializing_runtime → warming_up)
5. Worker: warm up model (v1: 1-token generation; native-mlx: the requests
   described under "Startup Warmup" in docs/reference/native-mlx-v2.md)
6. Worker: send READY frame
7. Rust: create WorkerClient, mark service healthy
   (If step 3–6 fails or times out: Rust kills worker, returns 503)
```

### Message Flow

For non-streaming: Rust sends one `ChatCompletion` command, reads events until a `ChatCompletionResponse` or `Error` matches the `request_id`.

For streaming: Same structure, but intermediate `ChatCompletionDelta` events arrive before the final `ChatCompletionResponse`.

For cancellation: Rust sends a `CancelRequest` frame. The worker checks for cancellation at generation step boundaries by polling the socket (non-blocking) before each `mlx-lm` `stream_generate` step.

## Request Lifecycle

```
Client                  Rust Gateway                 Python Worker
  │                         │                             │
  │── POST /v1/chat/ ──────→│                             │
  │    completions          │                             │
  │                         │── validate request ─────────│
  │                         │── acquire admission permit  │
  │                         │── record RequestTracker     │
  │                         │                             │
  │                         │── IPC: ChatCompletion ─────→│
  │                         │       (JSON over UDS)       │── build_prompt_tokens()
  │                         │                             │── validate_token_limits()
  │                         │                             │── model.generate()
  │                         │                             │
  │     (streaming)         │◌─ IPC: Delta ───────────────│ (per token)
  │←── SSE: chunk ─────────│                             │
  │                         │                             │
  │                         │◌─ IPC: Final / Error ──────│
  │←── SSE: [DONE] ────────│                             │
  │                         │── finish RequestTracker     │
  │                         │── release admission permit  │
```

## Backpressure Model

Backpressure is implemented at the Rust admission layer, not at the worker.

```
                     ┌──────────────┐
  Request → Validate → Queue (FIFO) → Worker
                     │              │
                     │ max_pending  │ max_active
                     │ timeout      │
                     └──────────────┘
```

- If `max_active` slots are full, new requests wait in the queue.
- If the queue exceeds `max_pending`, the request gets **HTTP 429** immediately.
- If the queue wait exceeds `request_timeout_seconds`, the request gets **HTTP 429** with `QUEUE_TIMEOUT`.
- The worker itself is unaware of queue depth — it only receives one request at a time (sequential `request_lock` in the `WorkerClient`). This simplifies the Python side and avoids cascading worker-side queuing.

### Why Sequential Worker Dispatch?

The current implementation holds a mutex (`request_lock`) in `WorkerClient` that serializes requests to the Python worker. This is intentional:

1. It simplifies the Python worker — it never needs to handle concurrent IPC reads.
2. It makes backpressure predictable — the queue is fully visible in Rust.
3. With serialized dispatch, the worker receives one IPC command at a time. The
   native text runtime then multiplexes accepted requests inside Python with a
   long-lived scheduler and batched executor steps; VLM continues using its
   backend-specific generator path.

Future iterations can move to concurrent IPC dispatch when the worker supports it natively.

## Cancellation Semantics

When a streaming client disconnects:

1. The `DisconnectMonitor` thread detects EOF or socket error via `peek()`.
2. A `DisconnectCancellation` thread sends `CancelRequest` via IPC.
3. The Python worker, at the next `should_cancel()` call in the generation loop, stops generating and returns a `ChatCompletionResponse` with `finish_reason = "cancelled"`.
4. The Rust gateway discards the response, decrements the `RequestTracker`, and updates `mlx_requests_cancelled_total`.

Cancellation is **cooperative at generation step boundaries**. If the worker is inside an MLX forward pass, cancellation waits for that step to complete. This avoids crashing the MLX process and keeps the Metal device in a consistent state.

Non-streaming requests cannot be cancelled mid-flight (no client feedback channel), but the client disconnect is still detected and cleaned up.

## Worker Supervision

Rust owns the Python worker's lifecycle:

- **Startup:** Spawns worker, waits for `READY` frame, sets `mlx_worker_up = 1`.
- **Crash detection:** A watcher thread calls `child.wait()`. If the worker exits, Rust sets `mlx_worker_up = 0`, clears the client, and marks the model as failed.
- **Model loading failure:** If the worker sends `ERROR` or fails to send `READY` within the timeout, Rust kills the process and returns 503 for all requests.
- **Shutdown:** On `SIGTERM`/`SIGINT`, Rust kills the worker, waits for exit, and cleans up the socket file.

Worker restart is reserved for future iterations.

## Telemetry Design

Metrics and logging are separate concerns.

**Metrics** are atomic counters, gauges, and histograms in Rust exposed as Prometheus text:

- Counters: request totals, error totals, token totals, IPC message totals.
- Gauges: active requests, queue depth, worker up, throughput.
- Histograms: TTFT, request latency.

The `MetricsRegistry` is shared across threads via `Arc`. Every request creates a `RequestTracker` that records timing, logs on completion, and updates metrics atomically.

**Logging** is structured JSON to stderr. Each request produces one log line on completion:

```json
{
  "request_id": "req-1",
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "prompt_tokens": 19,
  "max_tokens": 256,
  "stream": false,
  "queue_time_ms": 0,
  "ttft_ms": null,
  "latency_ms": 120,
  "completion_tokens": 8,
  "finish_reason": "stop",
  "cancelled": false,
  "error": null
}
```

The runtime does not bundle a log collector. Pipe stderr to your preferred collector (Vector, Fluentd, journald) for structured ingestion.

## Comparison with Alternatives

### vs. `mlx_lm.server`

| Aspect | `mlx_lm.server` | This Runtime |
|--------|----------------|--------------|
| Telemetry | Basic stdout | Prometheus + structured logs |
| Cancellation | Not supported | Step-boundary cancellation |
| Backpressure | None | Queue + admission control |
| Worker supervision | None | Process lifecycle management |
| Extensibility | Monolithic | Modular Rust/Python split |

### vs. Raw `mlx-lm` script

| Aspect | Raw `mlx-lm` | This Runtime |
|--------|-------------|--------------|
| HTTP client | None | OpenAI-compatible API |
| Streaming | stdout | SSE |
| Concurrency | None | Queue + worker dispatch |
| Observability | None | Full metrics |
| Reliability | None | Supervision + error handling |

## Decision Records

Individual decisions behind the components above are recorded as ADRs in
[`docs/adr/`](../adr/README.md):

- [0002](../adr/0002-model-first-vlm-routing-and-lazy-lifecycle.md) — VLM
  routing by model name and lazy VLM loading;
- [0003](../adr/0003-gateway-socket-and-sse-writes.md) — gateway socket mode
  and SSE writes;
- [0004](../adr/0004-native-scheduler-and-sampling.md) — native scheduler
  admission, decode chaining, and sampling;
- [0005](../adr/0005-paged-kv-cache-writes-and-buffer-lifetime.md) — paged KV
  writes and buffer donation;
- [0006](../adr/0006-paged-decode-attention-kernel.md) — the paged decode
  Metal kernel;
- [0007](../adr/0007-worker-startup-failure-handling.md) — fail-fast worker
  startup;
- [0008](../adr/0008-checkpoint-loading-compatibility.md) — checkpoint loading
  compatibility;
- [0009](../adr/0009-benchmark-measurement-integrity.md) — benchmark
  measurement integrity; and
- [0010](../adr/0010-pipeline-profile-timing.md) — pipeline profile timing.

## Future Design Considerations

The architecture is designed to evolve without rewrites:

- **Concurrent worker dispatch:** Replace `request_lock` with a concurrent IPC channel when the worker supports it.
- **Additional native models:** Add one architecture module and one registry
  entry while reusing the native runtime, scheduler, executor, cache backend,
  and diagnostics.
- **Multiple workers:** Run one Python process per model for multi-model serving.
- **Rust tokenizer:** Optionally move tokenization to Rust for prompt length estimation before IPC.
- **Persistent KV cache:** Keep KV cache across requests for session-based applications.
