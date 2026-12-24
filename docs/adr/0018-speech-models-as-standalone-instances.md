# 0018. Speech models as standalone instances

- Status: Accepted
- Date: 2026-12-24

## Context

A client that only needs speech should not have to load a chat model.
`--transcription-model` always adds Whisper to a chat instance. A client also
has to tell a wrongly configured instance from one that is still starting, and
its users' voice messages and texts are private.

## Decision

- An instance has one main model, `worker.model`, whatever that model does.
  There is no flag for the kind of model.
- The worker decides the kind from the checkpoint's `config.json` before it
  imports a text engine, and reports it in its status messages. The gateway
  does not read checkpoints. A checkpoint that cannot be inspected counts as
  chat, so the chat loaders report what is wrong with it.
- The gateway returns 404 on the chat, transcription, translation and speech
  endpoints the kind does not provide, and 503 while the kind is unknown and
  the endpoint might still be served.
- A speech model is served alone. Combining it with a transcription model, a
  VLM, or a drafter is a startup failure.
- Speech requests run one at a time to completion. The gateway admission queue
  holds the others.
- ogg and webm audio passes through `ffmpeg` pipes, never through a file. Error
  messages about speech input are fixed text, and a text-to-speech failure
  names only the exception type, because messages reach the request log.
- A model failure on a speech instance is a 502. The older
  `--transcription-model` path keeps its 500.

## Consequences

- Serving speech-to-text, text-to-speech and chat takes three instances, each
  with its own Python process. In return each can be started, stopped and
  replaced alone.
- Starting a model from the Hub that is not cached fetches its `config.json`
  first.
- m4a, mp4 and other containers that `ffmpeg` must seek in still use the
  temporary file `mlx-audio` creates and deletes. Decoding them in memory would
  need a demuxer that can seek in a buffer.
- Batching speech requests would need a scheduler in the speech worker loop.

## Code

- `python/mlx_worker/model_kind.py` — `detect_model_kind`: the kind of a
  checkpoint.
- `python/mlx_worker/main.py` — `main`: dispatch before the text engine.
- `python/mlx_worker/speech_worker.py` — `run_speech_worker`: loading, status,
  and the command loop.
- `python/mlx_worker/audio_codec.py` — `decode_stream`, `encode_clip`: audio
  through pipes.
- `python/mlx_worker/speech.py` — `SpeechService.handle`: errors without input
  text.
- `rust/crates/protocol/src/status.rs` — `ModelKind`: the kind on the wire.
- `rust/crates/gateway/src/http.rs` — `require_endpoint`: 404 and 503 by kind;
  `speech_model_error_response`: the 502.
