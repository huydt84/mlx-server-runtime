"""Worker loop of an instance whose only model is a speech model."""

from __future__ import annotations

import base64
import io
import socket
import sys
import time
import wave
from collections.abc import Callable
from typing import Any

import numpy as np

from .audio_codec import OPUS_SAMPLE_RATE, encode_clip, ensure_ffmpeg_on_path
from .command_stream import (
    drain_commands,
    is_cancelled_while_queued,
    make_should_cancel,
    read_command_line,
)
from .config import WorkerConfig
from .ipc import (
    BenchmarkResetRequest,
    BenchmarkResetState,
    CancelRequest,
    ModelError,
    ModelKind,
    ModelLoadProgress,
    ModelState,
    ModelStatus,
    SpeechRequest,
    SpeechResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    WorkerCommandError,
    WorkerError,
    WorkerReady,
    decode_command,
    encode_bootstrap_message,
    encode_event,
)

WARMUP_REQUEST_ID = "speech-warmup"
SPEECH_CACHE_LIMIT_BYTES = 256 * 1024 * 1024
"""Synthesis is no faster with more: its buffers are small and vary in size."""

WARMUP_TEXT = "Ready."

ShouldCancel = Callable[[], bool]
CommandHandler = Callable[
    [object, ShouldCancel],
    TranscriptionResponse | SpeechResponse | WorkerCommandError,
]


def run_speech_worker(
    client: socket.socket,
    config: WorkerConfig,
    kind: ModelKind,
    *,
    transcription_engine_factory: Callable[[str], Any] | None = None,
    speech_engine_factory: Callable[[str], Any] | None = None,
) -> int:
    """Load one speech model, report readiness, and serve its requests.

    Args:
        client: Connected gateway socket.
        config: Worker configuration.
        kind: ``"speech-to-text"`` or ``"text-to-speech"``.
        transcription_engine_factory: Builds the speech-to-text engine.
        speech_engine_factory: Builds the text-to-speech engine.

    Returns:
        The process exit status.
    """

    status = _StatusReporter(client, config.model, kind)
    try:
        _reject_companion_models(config, kind)
        status.send("loading_weights")
        _limit_mlx_cache(getattr(config, "native_mlx_cache_limit_bytes", None), kind)
        started = time.perf_counter()
        if kind == "speech-to-text":
            handler = _load_transcription(config, transcription_engine_factory, status)
        else:
            handler = _load_speech(config.model, speech_engine_factory, status)
        status.send_ready(int((time.perf_counter() - started) * 1000))
    except Exception as exc:
        status.send_failure(str(exc))
        return 1

    client.sendall(encode_bootstrap_message(WorkerReady()))
    _serve(client, handler, kind)
    return 0


def _reject_companion_models(config: WorkerConfig, kind: ModelKind) -> None:
    for name in ("vlm_model", "transcription_model", "drafter"):
        if getattr(config, name, None):
            raise RuntimeError(
                f"{config.model} is a {kind} model and is served alone; "
                f"remove the {name} setting"
            )


def _limit_mlx_cache(limit_bytes: int | None, kind: ModelKind) -> None:
    if limit_bytes is None:
        return
    if kind == "text-to-speech":
        limit_bytes = min(limit_bytes, SPEECH_CACHE_LIMIT_BYTES)
    import mlx.core as mx

    mx.set_cache_limit(limit_bytes)


def _load_transcription(
    config: WorkerConfig,
    engine_factory: Callable[[str], Any] | None,
    status: _StatusReporter,
) -> CommandHandler:
    from .transcription import TranscriptionService

    model_ref = config.model
    if not ensure_ffmpeg_on_path():
        print(
            "ffmpeg not found: only WAV, MP3, and FLAC uploads can be transcribed",
            file=sys.stderr,
            flush=True,
        )
    service = TranscriptionService.from_config(
        config, model_ref=model_ref, engine_factory=engine_factory
    )
    status.send("warming_up")
    _require_success(
        service.handle(
            TranscriptionRequest(
                request_id=WARMUP_REQUEST_ID,
                model=model_ref,
                task="transcribe",
                audio_base64=base64.b64encode(_silent_wav()).decode("ascii"),
                language="en",
            )
        )
    )

    def handle(
        command: object, _should_cancel: ShouldCancel
    ) -> TranscriptionResponse | WorkerCommandError:
        if not isinstance(command, TranscriptionRequest):
            return _unsupported(command, "speech-to-text")
        return service.handle(command)

    return handle


def _load_speech(
    model_ref: str,
    engine_factory: Callable[[str], Any] | None,
    status: _StatusReporter,
) -> CommandHandler:
    from .speech import SpeechService, load_speech_engine

    if not ensure_ffmpeg_on_path():
        raise RuntimeError(
            "text-to-speech needs ffmpeg with libopus to encode OGG/Opus; "
            "install it with `brew install ffmpeg`"
        )
    encode_clip(np.zeros(OPUS_SAMPLE_RATE // 10), OPUS_SAMPLE_RATE, "opus")
    engine = (engine_factory or load_speech_engine)(model_ref)
    service = SpeechService(model_ref, engine)
    status.send("warming_up")
    _require_success(
        service.handle(
            SpeechRequest(
                request_id=WARMUP_REQUEST_ID,
                model=model_ref,
                input=WARMUP_TEXT,
                voice=engine.voices[0],
                language="en",
            )
        )
    )

    def handle(
        command: object, should_cancel: ShouldCancel
    ) -> SpeechResponse | WorkerCommandError:
        if not isinstance(command, SpeechRequest):
            return _unsupported(command, "text-to-speech")
        return service.handle(command, should_cancel)

    return handle


def _serve(client: socket.socket, handler: CommandHandler, kind: ModelKind) -> None:
    read_buffer = bytearray()
    pending_lines: list[bytes] = []
    while True:
        if pending_lines:
            raw_line = pending_lines.pop(0)
        else:
            raw_line = read_command_line(client, read_buffer, block=True)
        if not raw_line:
            return
        try:
            command = decode_command(raw_line)
        except (KeyError, TypeError, ValueError) as exc:
            event = WorkerCommandError(
                code="INVALID_REQUEST",
                request_id="unknown",
                message=f"undecodable worker command ({type(exc).__name__})",
            )
        else:
            if isinstance(command, CancelRequest):
                continue
            if isinstance(command, BenchmarkResetRequest):
                event: object = BenchmarkResetState(
                    request_id=command.request_id,
                    scheduler_idle=True,
                    cache_state={},
                )
                client.sendall(encode_event(event))
                continue
            drain_commands(client, read_buffer, pending_lines)
            if command is None:
                event = _unsupported(command, kind)
            elif is_cancelled_while_queued(pending_lines, command.request_id):
                event = WorkerCommandError(
                    code="WORKER_ERROR",
                    request_id=command.request_id,
                    message="request was cancelled while queued",
                )
            else:
                event = handler(
                    command,
                    make_should_cancel(
                        client, read_buffer, pending_lines, command.request_id
                    ),
                )
        client.sendall(encode_event(event))


def _unsupported(command: object, kind: ModelKind) -> WorkerCommandError:
    return WorkerCommandError(
        code="INVALID_REQUEST",
        request_id=getattr(command, "request_id", "unknown"),
        message=f"this worker serves only {kind} requests",
    )


def _require_success(event: object) -> None:
    if isinstance(event, WorkerCommandError):
        raise RuntimeError(f"warmup failed: {event.message}")


def _silent_wav(sample_rate: int = 16_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * sample_rate)
    return buffer.getvalue()


class _StatusReporter:
    def __init__(self, client: socket.socket, model: str, kind: ModelKind) -> None:
        self._client = client
        self._model = model
        self._kind = kind
        self._started = _now()

    def send(self, state: ModelState) -> None:
        self._send(state, progress=ModelLoadProgress(current_phase=state))

    def send_ready(self, warmup_latency_ms: int) -> None:
        self._send("ready", ready=True, warmup_latency_ms=warmup_latency_ms)

    def send_failure(self, message: str) -> None:
        error = ModelError(code="MODEL_LOAD_FAILED", message=message, at=_now())
        self._send("failed", error=error)
        self._client.sendall(
            encode_bootstrap_message(WorkerError(message, error=error))
        )

    def _send(
        self,
        state: ModelState,
        *,
        ready: bool = False,
        progress: ModelLoadProgress | None = None,
        warmup_latency_ms: int | None = None,
        error: ModelError | None = None,
    ) -> None:
        now = _now()
        self._client.sendall(
            encode_bootstrap_message(
                ModelStatus(
                    model=self._model,
                    revision=self._model,
                    state=state,
                    ready=ready,
                    servable=ready,
                    progress=progress,
                    device="mps" if ready else None,
                    dtype=None,
                    loaded_at=now if ready else None,
                    started_loading_at=self._started,
                    last_transition_at=now,
                    last_error=error,
                    warmup_passed=ready,
                    last_warmup_at=now if ready else None,
                    last_warmup_latency_ms=warmup_latency_ms,
                    kind=self._kind,
                )
            )
        )


def _now() -> int:
    return int(time.time())
