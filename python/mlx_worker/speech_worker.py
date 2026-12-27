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
from .config import WorkerConfig
from .ipc import (
    ModelKind,
    SpeechRequest,
    SpeechResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    WorkerCommandError,
    WorkerReady,
    encode_bootstrap_message,
)
from .standalone import (
    CommandHandler,
    ShouldCancel,
    StatusReporter,
    reject_companion_models,
    require_success,
    serve_requests,
    unsupported_command,
)

WARMUP_REQUEST_ID = "speech-warmup"
SPEECH_CACHE_LIMIT_BYTES = 256 * 1024 * 1024
"""Synthesis is no faster with more: its buffers are small and vary in size."""

WARMUP_TEXT = "Ready."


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

    status = StatusReporter(client, config.model, kind)
    try:
        reject_companion_models(config, kind)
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
    serve_requests(client, handler, kind)
    return 0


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
    status: StatusReporter,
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
    require_success(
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
            return unsupported_command(command, "speech-to-text")
        return service.handle(command)

    return handle


def _load_speech(
    model_ref: str,
    engine_factory: Callable[[str], Any] | None,
    status: StatusReporter,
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
    require_success(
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
            return unsupported_command(command, "text-to-speech")
        return service.handle(command, should_cancel)

    return handle


def _silent_wav(sample_rate: int = 16_000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x00" * sample_rate)
    return buffer.getvalue()
