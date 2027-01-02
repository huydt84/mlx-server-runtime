# HTTP API Reference

All endpoints are served on the configured host:port (default `127.0.0.1:8000`).

## Endpoints

### GET /live

Process health check. Always returns 200 while the gateway is running.

**Response 200:**

```json
{
  "status": "live",
  "uptime_seconds": 1234,
  "pid": 98765
}
```

---

### GET /ready

Model readiness probe. Returns 200 only when the model is loaded, warmed up, and servable.

**Response 200:**

```json
{
  "status": "ready",
  "ready": true,
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "revision": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "loaded_at": 1718000000,
  "device": null,
  "dtype": null,
  "warmup_passed": true
}
```

**Response 503:**

```json
{
  "status": "not_ready",
  "ready": false,
  "reason": "model_loading",
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "state": "loading_weights",
  "last_error": null
}
```

---

### GET /startup

Startup phase probe. Reports the current bootstrap phase.

**Response 200 (starting):**

```json
{
  "status": "starting",
  "phase": "loading_weights",
  "elapsed_seconds": 5
}
```

**Response 200 (ready):**

```json
{
  "status": "started"
}
```

**Response 503 (failed):**

```json
{
  "status": "failed",
  "phase": "failed",
  "elapsed_seconds": 10,
  "error": { "code": "MODEL_LOAD_FAILED", "message": "..." }
}
```

---

### GET /health

Legacy health check. Plain text, backward-compatible.

**Response 200:** `healthy`

**Response 503:** `unhealthy`

---

### GET /version

Gateway package version used by clients that need to record the serving binary.

**Response 200:**

```json
{
  "gateway_version": "0.1.0"
}
```

---

### GET /models

List configured models and their status. The transcription model, when
configured, is listed with its own state: it is `warming_up` while the worker
loads it after startup, and audio endpoints return 503 until it is `ready`.

**Response 200:**

```json
{
  "models": [
    {
      "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
      "ready": true,
      "state": "ready"
    }
  ]
}
```

---

### GET /models/{model}/status

Detailed model lifecycle status. Model name is percent-encoded.

**Response 200:**

```json
{
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "state": "ready",
  "ready": true,
  "progress": null,
  "device": null,
  "dtype": null,
  "loaded_at": 1718000000,
  "started_loading_at": 1717999990,
  "last_transition_at": 1718000000,
  "last_error": null,
  "warmup_passed": true,
  "last_warmup_at": 1718000000,
  "last_warmup_latency_ms": 123
}
```

**Possible states:** `not_loaded`, `downloading`, `verifying`, `loading_weights`, `initializing_runtime`, `warming_up`, `ready`, `degraded`, `failed`, `unloading`

**Response 404:** Unknown model name.

---

### GET /models/{model}/ready

Model-specific readiness check.

**Response 200:**

```json
{ "model": "mlx-community/Qwen2.5-7B-Instruct-4bit", "ready": true, "state": "ready" }
```

**Response 503:**

```json
{ "model": "mlx-community/Qwen2.5-7B-Instruct-4bit", "ready": false, "state": "loading_weights", "reason": "model_loading" }
```

**Response 404:** Unknown model name.

---

### GET /metrics

Prometheus metrics exposition (configurable via `telemetry.metrics_path`). Disabled when `telemetry.enable_prometheus = false`.

**Response 200:** `text/plain; version=0.0.4; charset=utf-8` with Prometheus-formatted metrics.

**Response 404:** When Prometheus is disabled and path does not match.

---

### POST /v1/chat/completions

Generate a chat completion. Supports streaming and non-streaming modes.

**Request body:**

```json
{
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "messages": [
    { "role": "system", "content": "You are a helpful assistant." },
    { "role": "user", "content": "What is the capital of France?" }
  ],
  "max_tokens": 256,
  "temperature": 0.7,
  "top_p": 0.9,
  "stream": false
}
```

**Fields:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `model` | string | yes | — | Must match configured `worker.model` |
| `messages` | array | yes | — | Chat messages with role `system`, `user`, `assistant` or `tool`. `content` is a string or a list of parts (`text` and, on VLM instances, `image_url`); text parts are joined. It may be empty or null only on `tool` messages and on `assistant` messages with `tool_calls` or `reasoning_content` |
| `max_tokens` | integer | no | config default | Max generation tokens |
| `temperature` | float | no | config default | Sampling temperature |
| `top_p` | float | no | config default | Nucleus sampling threshold |
| `stream` | boolean | no | false | Enable SSE streaming |
| `tools` | array | no | — | Functions the model may call; see [Tool calling](#tool-calling) |
| `tool_choice` | string | no | `"auto"` | `"auto"`, or `"none"` to hide the tools from the model |
| `parallel_tool_calls` | boolean | no | true | `false` ends the reply after one call |

**Response 200 (non-streaming):**

```json
{
  "id": "chatcmpl-req-1",
  "object": "chat.completion",
  "created": 1718000000,
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 19,
    "completion_tokens": 8,
    "total_tokens": 27
  }
}
```

**Response 200 (streaming):** SSE stream. Each chunk:

```
data: {"id":"chatcmpl-req-2","object":"chat.completion.chunk","created":1718000000,"model":"...","choices":[{"index":0,"delta":{"role":"assistant","content":"token"},"finish_reason":null}]}
```

Final chunk has empty `delta` and a `finish_reason`. Stream ends with `data: [DONE]`.

#### Tool calling

Available for text models with a tool-call parser, on native-mlx and v1.
[Tool Calling](../explanation/tool-calling.md) describes parser selection,
malformed and unfinished calls, and the reasons behind the limits.

**Request:**

```json
{
  "model": "mlx-community/Qwen2.5-7B-Instruct-4bit",
  "messages": [{ "role": "user", "content": "What is the weather in Hanoi?" }],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
          "type": "object",
          "properties": { "city": { "type": "string" } },
          "required": ["city"]
        }
      }
    }
  ]
}
```

**Response choice:**

```json
{
  "index": 0,
  "message": {
    "role": "assistant",
    "content": null,
    "tool_calls": [
      {
        "id": "call_0f8a3c5d7e9b1a2c4d6e8f0a",
        "type": "function",
        "function": { "name": "get_weather", "arguments": "{\"city\": \"Hanoi\"}" }
      }
    ]
  },
  "finish_reason": "tool_calls"
}
```

`content` is null only when the reply holds calls and no text. With tools,
thinking is returned in `reasoning_content` on the message instead of in
`content`. `arguments` is JSON text of an object; it is not checked against the
schema.

**Next request,** with the assistant message returned as received and one `tool`
message per call:

```json
{
  "messages": [
    { "role": "user", "content": "What is the weather in Hanoi?" },
    { "role": "assistant", "content": null, "tool_calls": [{ "id": "call_0f8a3c5d7e9b1a2c4d6e8f0a", "type": "function", "function": { "name": "get_weather", "arguments": "{\"city\": \"Hanoi\"}" } }] },
    { "role": "tool", "tool_call_id": "call_0f8a3c5d7e9b1a2c4d6e8f0a", "content": "31 degrees, sunny" }
  ]
}
```

A `tool` message may also carry the function `name`, and an `assistant` message
its earlier `reasoning_content`.

**Streaming** sends each call whole, in one delta, once it is complete:

```
data: {"choices":[{"index":0,"delta":{"role":"assistant","tool_calls":[{"index":0,"id":"call_0f8a3c5d7e9b1a2c4d6e8f0a","type":"function","function":{"name":"get_weather","arguments":"{\"city\": \"Hanoi\"}"}}]},"finish_reason":null}], ...}
```

Thinking deltas carry `reasoning_content`. `content` is left out of a delta that
only carries thinking or calls.

`tool_choice: "required"`, a named function, `functions` and `function_call` are
rejected with `INVALID_REQUEST`. `strict` and `reasoning_effort` are accepted
and have no effect.

#### Multimodal images (native VLMs)

When `worker.model` is a supported native vision-language or OCR architecture
(`Qwen3VLForConditionalGeneration` or `DeepseekOCR2ForCausalLM`), `/v1/chat/completions`
accepts OpenAI `image_url` content parts alongside text parts in the same
instance:

- Inline base64 data URIs (`data:image/png;base64,...`, `image/jpeg`, `image/webp`)
  are accepted up to `limits.max_chat_body_bytes` (default 32 MiB), up to
  `limits.max_vlm_images` images per request, and up to 33.5M decoded pixels per
  image (67.1M pixels total per request).
- Remote `http(s)://` and `file://` image URLs are rejected to avoid SSRF and
  arbitrary local file reads. Bare local file paths are rejected unless
  `limits.allow_local_image_paths = true` (`MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS=1`).
- Repeated turns over the same image share KV pages through collision-free
  content-hashed radix keys, and cross-system-prompt requests reuse projected
  vision features from the bounded `VisionFeatureCache`.

### POST /v1/audio/transcriptions

Transcribe an audio file with Whisper. OpenAI-compatible
`multipart/form-data` request. An instance serves this endpoint when either

- its main model is a Whisper checkpoint (`mlx-air serve --model
  mlx-community/whisper-large-v3-turbo-asr-fp16`). Only Whisper is loaded,
  `GET /ready` reports it, and `/v1/chat/completions` returns 404; or
- a Whisper checkpoint runs next to a chat model
  (`worker.transcription_model`, or `mlx-air serve --transcription-model`).

Any other instance returns 404. See
[Endpoints by Model Kind](#endpoints-by-model-kind).

```bash
curl http://127.0.0.1:8000/v1/audio/transcriptions \
  -F model=mlx-community/whisper-large-v3-turbo-asr-fp16 \
  -F file=@speech.mp3 \
  -F response_format=verbose_json \
  -F "timestamp_granularities[]=word"
```

**Form fields:**

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `file` | file | yes | — | Audio file, at most `limits.max_audio_bytes` (25 MiB by default). WAV, MP3, and FLAC decode in the worker; m4a, mp4, ogg (Opus or Vorbis), and webm need `ffmpeg` on the worker's `PATH` or in `/opt/homebrew/bin` or `/usr/local/bin` (detached instances run with launchd's minimal `PATH`) |
| `model` | string | yes | — | Must match the Whisper model the instance serves |
| `language` | string | no | detected | Input language as an ISO-639-1 code (`en`) or Whisper language name (`english`) |
| `prompt` | string | no | — | Text that conditions the first 30-second window, such as names or vocabulary |
| `response_format` | string | no | `json` | `json`, `text`, `srt`, `verbose_json`, or `vtt` |
| `temperature` | float | no | `0` | Between 0 and 1. `0` retries each window at 0.2, 0.4, … 1.0 when the decode looks repetitive or unlikely; any other value decodes at that temperature only |
| `timestamp_granularities[]` | string | no | `segment` | `segment` and/or `word`; requires `response_format=verbose_json`. `word` adds word-level timestamps |

`stream=true` is rejected with 400: Whisper transcription is not streamed.
Other OpenAI fields are ignored.

**Response 200 (`json`):**

```json
{
  "text": "Hello there.",
  "language": "en",
  "duration": 1.62,
  "usage": { "type": "duration", "seconds": 2 }
}
```

`language` is the spoken language as an ISO 639-1 code, detected unless the
request names it. Two Whisper languages have no ISO 639-1 code and keep
Whisper's: `haw` (Hawaiian) and `yue` (Cantonese). `duration` is the decoded
length in seconds. OpenAI's `json` format has neither field. `verbose_json`
reports `language` as Whisper's English name instead, like OpenAI.

**Response 200 (`verbose_json`):**

```json
{
  "task": "transcribe",
  "language": "english",
  "duration": 1.62,
  "text": "Hello there.",
  "usage": { "type": "duration", "seconds": 2 },
  "segments": [
    {
      "id": 0, "seek": 0, "start": 0.0, "end": 1.62, "text": " Hello there.",
      "tokens": [50365, 2425, 456, 13], "temperature": 0.0,
      "avg_logprob": -0.21, "compression_ratio": 0.75, "no_speech_prob": 0.01
    }
  ],
  "words": [
    { "word": " Hello", "start": 0.0, "end": 0.52 },
    { "word": " there.", "start": 0.52, "end": 1.62 }
  ]
}
```

`segments` is present unless only `word` granularity was requested; `words`
is present only when `word` granularity was requested.

`text` returns the transcript followed by a newline (`text/plain`). `srt`
(`text/plain`) and `vtt` (`text/vtt`) return one cue per segment.

The worker runs a transcription to completion before it advances chat
scheduling again, so concurrent chat requests wait for the transcription's
inference time. Audio requests share the gateway admission queue
(`max_active_requests`, `max_pending_requests`) with chat requests.

Transcripts and audio are never logged. WAV, MP3, FLAC, ogg, and webm uploads
are decoded in memory. For m4a, mp4, and other containers `ffmpeg` has to seek
in the file, so the worker keeps the upload in a temporary file until it is
decoded, then deletes it.

### POST /v1/audio/translations

Translate speech in any supported language into English text. Same form
fields and response formats as `/v1/audio/transcriptions`, except `language`
is rejected (the output is always English) and `verbose_json` reports
`"task": "translate"` with the detected source `language`.

### POST /v1/audio/speech

Read a text aloud. OpenAI-compatible JSON request, served only by an instance
whose main model is a Supertonic 3 checkpoint in the MLX layout (`mlx-air serve
--model ambassadia/supertonic-3-mlx`). The instance needs `ffmpeg` with
`libopus` and does not start without it.

```bash
curl http://127.0.0.1:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model": "ambassadia/supertonic-3-mlx", "voice": "F1", "language": "en",
       "input": "The meeting moved to Thursday.", "response_format": "opus"}' \
  -o speech.ogg
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `model` | string | yes | — | Must match the served model |
| `input` | string | yes | — | Plain text, at most 4,096 characters |
| `voice` | string | yes | — | `F1` to `F5` or `M1` to `M5`. Every voice speaks every language |
| `language` | string | no | guessed | ISO 639-1 code: `ar`, `bg`, `cs`, `da`, `de`, `el`, `en`, `es`, `et`, `fi`, `fr`, `hi`, `hr`, `hu`, `id`, `it`, `ja`, `ko`, `lt`, `lv`, `nl`, `pl`, `pt`, `ro`, `ru`, `sk`, `sl`, `sv`, `tr`, `uk`, `vi`. Send it when you know it: without it only Japanese, Korean, and Vietnamese are recognized, by their letters |
| `response_format` | string | no | `opus` | `opus` or `wav` |

**Response 200:** the audio bytes, mono. `opus` is an OGG container with 48 kHz
Opus at about 32 kbit/s (`audio/ogg`), which Telegram plays as a voice note;
`wav` is 16-bit PCM at 44.1 kHz (`audio/wav`). The same request always returns
the same speech.

In English, Japanese, and Vietnamese, numbers, percentages, amounts, dates, and
times are written out as words first, because the model misreads long digit
strings. `14/3` is a day and month in Vietnamese and `3/14` a month and day in
Japanese; in English a date with slashes is read as plain numbers. Emoji and
characters the model does not know are left out. A text with nothing left to
speak returns 400.

Vietnamese is one of the model's weaker languages: a word is sometimes repeated
or slurred, above all in long numbers. Show the text next to the audio when the
exact figures matter.

Requests run one at a time; others wait in the admission queue. A request whose
client disconnects is dropped. The input is never logged, and neither text nor
audio is written to disk.

The model's license (BigScience Open RAIL-M) restricts some uses, also of the
generated audio, and asks you to tell listeners that the speech is
machine-generated.

### POST /v1/embeddings

Turn texts into vectors. OpenAI-compatible, served only by an instance whose
main model is a Qwen3 embedder (`mlx-air serve --model
mlx-community/Qwen3-Embedding-0.6B-bf16`).

```bash
curl http://127.0.0.1:8000/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model": "mlx-community/Qwen3-Embedding-0.6B-bf16",
       "input": ["def add(a, b): return a + b", "The sky is blue."]}'
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `model` | string | yes | — | Must match the served model |
| `input` | string or array of strings | yes | — | 1 to 2,048 non-empty texts. Arrays of token ids are not accepted |
| `dimensions` | int | no | model width | Keep only the first values of each vector and normalize it again. At most the model width (1,024 for the 0.6B model) |
| `encoding_format` | string | no | `float` | `float`, or `base64` for little-endian 32-bit floats |

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.0123, -0.0456]},
    {"object": "embedding", "index": 1, "embedding": [0.0789, 0.0012]}
  ],
  "model": "mlx-community/Qwen3-Embedding-0.6B-bf16",
  "usage": {"prompt_tokens": 19, "total_tokens": 19}
}
```

Vectors have length 1, so their dot product is their cosine similarity. Qwen3
embedders expect an instruction in front of search queries, but not in front of
documents. The server sends texts as they are, so write it yourself:
`Instruct: Given a web search query, retrieve relevant passages that answer the
query\nQuery:how do I add numbers?`.

A text longer than the model's context returns 400 and names its position. Texts
are never logged or cut.

### POST /v1/rerank

Score documents against a query. Compatible with the Cohere and Jina request
shape, served only by an instance whose main model is a Qwen3 reranker
(`mlx-air serve --model mlx-community/Qwen3-Reranker-0.6B-4bit`).

```bash
curl http://127.0.0.1:8000/v1/rerank \
  -H 'Content-Type: application/json' \
  -d '{"model": "mlx-community/Qwen3-Reranker-0.6B-4bit",
       "query": "What is the capital of China?",
       "documents": ["Gravity attracts bodies.", "The capital of China is Beijing."],
       "top_n": 1, "return_documents": true}'
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `model` | string | yes | — | Must match the served model |
| `query` | string | yes | — | What the documents are judged against |
| `documents` | array | yes | — | 1 to 1,000 strings, or objects with a `text` string |
| `top_n` | int | no | all | Number of best results to return. All documents are scored |
| `return_documents` | bool | no | `false` | Repeat each document in its result |
| `instruction` | string | no | web search | What counts as relevant, in one sentence |

```json
{
  "id": "rerank-1",
  "model": "mlx-community/Qwen3-Reranker-0.6B-4bit",
  "results": [
    {"index": 1, "relevance_score": 0.99, "document": {"text": "The capital of China is Beijing."}}
  ],
  "usage": {"prompt_tokens": 180, "total_tokens": 180}
}
```

Results are sorted from best to worst; `index` is the document's position in the
request. `relevance_score` is the model's probability, from 0 to 1, that the
document is relevant.

Both endpoints accept bodies up to 16 MiB and answer once the whole request is
done. Requests that wait at the same time share model steps, so a single query
does not wait for a large batch to finish. A request whose client disconnects
stops after the current step.

### POST /v1/images/generations

Draw images from a text. OpenAI-compatible JSON request, served only by an
instance whose main model is FLUX.2-klein or Z-Image-Turbo in mflux format, such
as `mlx-air serve --model mflux-community/flux2-klein-4b-mflux-q4`.

```bash
curl http://127.0.0.1:8000/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"model": "mflux-community/flux2-klein-4b-mflux-q4", "size": "1024x1024",
       "prompt": "A red fox resting in fresh snow", "seed": 7}'
```

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `model` | string | yes | — | Must match the served model |
| `prompt` | string | yes | — | At most 8,192 characters; the model reads the first 512 tokens |
| `size` | string | no | `auto` | `<width>x<height>`, each side from 256 to 2048 and a multiple of 16. `auto` is 1024x1024 |
| `n` | integer | no | `1` | Images to draw, at most 4. They are drawn one after another |
| `seed` | integer | no | random | Not part of the OpenAI schema. Image `i` uses `seed + i`; the same seed draws the same image |
| `steps` | integer | no | `4` or `8` | Not part of the OpenAI schema. Denoising steps, at most 50. FLUX.2-klein was trained for 4 and Z-Image-Turbo for 8 |
| `response_format` | string | no | `b64_json` | Only `b64_json` |
| `output_format` | string | no | `png` | Only `png` |

**Response 200:**

```json
{
  "created": 1766800000,
  "size": "1024x1024",
  "output_format": "png",
  "seed": 7,
  "data": [{"b64_json": "iVBORw0KGgo..."}]
}
```

Requests run one at a time; others wait in the admission queue. A request whose
client disconnects stops after the current step. Prompts are never logged.

### POST /v1/images/edits

Change one or more uploaded images as the prompt says. A multipart form with the
fields above plus one to four `image` (or `image[]`) files in PNG, JPEG, or WebP
format. Only FLUX.2-klein edits images; Z-Image-Turbo returns 400. `mask` is not
supported.

```bash
curl http://127.0.0.1:8000/v1/images/edits \
  -F model=mflux-community/flux2-klein-4b-mflux-q4 \
  -F prompt="Turn the scene into a snowy night" -F image=@house.png
```

With `size` `auto`, the result has the shape of the first image, scaled down to
at most one megapixel. All images are resized to the size of the result. The
response is that of `/v1/images/generations`.

### Endpoints by Model Kind

The worker reads the main model's `config.json` and reports what the model
does. The gateway then serves only the endpoints that model provides:

| Main model | `/v1/chat/completions` | `/v1/audio/transcriptions`, `/v1/audio/translations` | `/v1/audio/speech` | `/v1/embeddings` | `/v1/rerank` | `/v1/images/generations`, `/v1/images/edits` |
|------------|------------------------|------------------------------------------------------|--------------------|------------------|--------------|--------------|
| Chat | yes | only with a transcription model | 404 | 404 | 404 | 404 |
| Speech-to-text (Whisper) | 404 | yes | 404 | 404 | 404 | 404 |
| Text-to-speech (Supertonic 3) | 404 | 404 | yes | 404 | 404 | 404 |
| Embedding (Qwen3-Embedding) | 404 | 404 | 404 | yes | 404 | 404 |
| Reranking (Qwen3-Reranker) | 404 | 404 | 404 | 404 | yes | 404 |
| Image generation (FLUX.2-klein, Z-Image-Turbo) | 404 | 404 | 404 | 404 | 404 | yes |

Chat models, embedders, and rerankers of the Qwen3 family have the same
`config.json`. A checkpoint is an embedder when its `modules.json` lists a pooling
module, and a reranker when `modules.json` lists `LogitScore` or its chat template
reads `query` and `document` messages. A checkpoint with none of these files is
served as a chat model, which includes some quantized conversions of
Qwen3-Embedding. An image checkpoint has no `config.json` of its own and is
recognized by the tensors of its `transformer` folder.

A 404 from these endpoints means the instance is running the wrong kind of
model. While the kind is still unknown, right after startup, an endpoint that
might be served returns 503 instead. A speech, embedding, reranking, or image model is
served alone: combining it with `transcription_model`, `vlm_model`, or `drafter` fails at startup.

## World Models

Served when the main model is a JEPA world model: V-JEPA 2-AC
(`mlx-community/V-JEPA2-AC-vitg`), V-JEPA 2.1 (`mnmly/vjepa2.1-vit-large-384`,
`apiantonio/vjepa2.1-vit-base-384`), or V-JEPA 2
(`facebook/vjepa2-vitl-fpc64-256`). World-model instances run alone and return
`404 ENDPOINT_NOT_SERVED` on chat, audio, retrieval, and image routes. Request
bodies may be up to 64 MiB.

### `POST /v1/world/encode`

Encodes 1 to 64 PNG, JPEG, or WebP frames (raw base64 or `data:image/...;base64,...`)
into latent embeddings.

- `model` (string, required): configured world-model identifier.
- `frames` (array of strings, required): base64-encoded frames in temporal order.
- `pooling` (string, optional): `"mean"` (default) or `"tokens"` (`"none"` alias).
- `hierarchical` (bool, optional): return concatenated multi-level dense features
  (V-JEPA 2.1 checkpoints only).
- `normalize` (bool, optional): apply token-wise layer normalization.
- `encoding_format` (string, optional): `"float"` (default) or `"base64"`
  (little-endian `float32`).

### `POST /v1/world/predict`

Predicts future latent states from actions and states (V-JEPA 2-AC) or masked
patch tokens from context/target indices (V-JEPA 2 / V-JEPA 2.1).

- Action-conditioned mode: `frames`, `states` (`[T, 7]`), `actions` (`[H, 7]`),
  optional `goal_frames` (returns mean L1 latent `energy` and rolled-out
  `predicted_states`).
- Masked mode: `frames`, `context_indices`, `target_indices`, optional
  `mask_index` (returns predicted target latents and L1 `energy` against the
  full encoder target tokens when dimensions match).

### `POST /v1/world/plan`

Runs Cross-Entropy Method (CEM) trajectory optimization in latent space for
action-conditioned world models (V-JEPA 2-AC). Non-AC models return HTTP 400
`INVALID_REQUEST`.

- `model`, `frames` (current observation), `goal_frames` (target observation),
  `state` (initial 7-DoF pose `[x, y, z, rx, ry, rz, gripper]`).
- Optional tuning: `horizon` (1–8, default 1), `samples` (4–512, default 64),
  `topk` (1–`samples`, default 10), `cem_steps` (1–25, default 5), `max_norm`
  (0–1.0, default 0.05), `seed` (optional uint32 for deterministic planning).

## Error Responses

| Status | Code | Meaning |
|--------|------|---------|
| 400 | `INVALID_REQUEST` | Malformed JSON, empty model/message, malformed tools or tool history, unsupported `tool_choice`, token limits exceeded |
| 400 | `TOOLS_NOT_SUPPORTED` | Tools sent to a model without a tool-call parser or to a VLM |
| 404 | — | Unknown endpoint or model |
| 404 | `ENDPOINT_NOT_SERVED` | The instance's model does not provide this endpoint |
| 404 | `TRANSCRIPTION_NOT_CONFIGURED` | Audio endpoint called on a chat instance without a transcription model |
| 413 | `AUDIO_TOO_LARGE` | Audio upload exceeds `limits.max_audio_bytes` |
| 413 | `REQUEST_TOO_LARGE` | The body of a speech request exceeds 1 MiB, an embedding or rerank request exceeds 16 MiB, an image generation request exceeds 1 MiB, an image edit exceeds 32 MiB, a world-model request exceeds 64 MiB, or `/v1/chat/completions` exceeds `limits.max_chat_body_bytes` (32 MiB by default) |
| 429 | `QUEUE_FULL` | Max pending requests exceeded |
| 429 | `QUEUE_TIMEOUT` | Queue wait exceeded `request_timeout_seconds` |
| 503 | `MODEL_NOT_READY` | Model not yet loaded or warming up |
| 503 | `MODEL_LOAD_FAILED` | Worker failed to load the model |
| 500 | `INTERNAL_ERROR` | Unexpected server or protocol error |
| 502 | `MODEL_FAILED` | The model of a speech, embedding, reranking, image, or world-model instance failed on this request |

Error body:

```json
{
  "error": {
    "code": "INVALID_REQUEST",
    "type": "invalid_request_error",
    "message": "model must not be empty"
  }
}
```

`type` is `invalid_request_error` for 4xx, `rate_limit_error` for 429, and
`server_error` for 5xx.
