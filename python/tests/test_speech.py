from __future__ import annotations

import base64
import contextlib
import json
import socket
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from mlx_worker import speech_worker
from mlx_worker.audio_codec import ensure_ffmpeg_on_path
from mlx_worker.config import WorkerConfig
from mlx_worker.ipc import (
    CancelRequest,
    ModelStatus,
    SpeechRequest,
    SpeechResponse,
    TranscriptionResponse,
    WorkerCommandError,
    WorkerError,
    WorkerReady,
    decode_bootstrap_message,
    decode_command,
    decode_event,
    encode_event,
)
from mlx_worker.speech import (
    SpeechCancelledError,
    SpeechInputError,
    SpeechService,
)
from mlx_worker.standalone import serve_requests

needs_ffmpeg = pytest.mark.skipif(
    not ensure_ffmpeg_on_path(), reason="ffmpeg is not installed"
)


class ToneEngine:
    voices = ("F1", "M1")
    languages = ("en", "vi", "ja")
    sample_rate = 16_000

    def __init__(self, model_ref: str = "tts") -> None:
        self.model_ref = model_ref
        self.calls: list[dict[str, Any]] = []

    def synthesize(self, text: str, **options: Any) -> np.ndarray:
        should_cancel = options.pop("should_cancel")
        self.calls.append({"text": text, **options})
        if should_cancel():
            raise SpeechCancelledError
        if text == "???":
            raise SpeechInputError("field 'input' has nothing to speak")
        if text == "explode":
            raise ValueError(f"cannot process {text}")
        return 0.2 * np.sin(np.arange(8_000) / 5)


def _request(**overrides: Any) -> SpeechRequest:
    values: dict[str, Any] = {
        "request_id": "speech-1",
        "model": "tts",
        "input": "private words",
        "voice": "F1",
        "language": "en",
        "response_format": "wav",
    }
    values.update(overrides)
    return SpeechRequest(**values)


def _speech_line(request: SpeechRequest) -> bytes:
    fields = {name: getattr(request, name) for name in request.__dataclass_fields__}
    return (json.dumps({"type": "speech", "request": fields}) + "\n").encode()


def test_speech_command_and_event_round_trip() -> None:
    request = _request(response_format="opus", language=None)
    assert decode_command(_speech_line(request)) == request
    with pytest.raises(ValueError, match="unsupported speech format"):
        decode_command(_speech_line(_request(response_format="mp3")))

    response = SpeechResponse(
        request_id="speech-1", model="tts", audio_base64="AAAA", duration=0.5
    )
    assert decode_event(encode_event(response)) == response


def test_request_repr_hides_the_input_text() -> None:
    assert "private" not in repr(_request())


def test_service_returns_an_encoded_clip() -> None:
    engine = ToneEngine()
    event = SpeechService("tts", engine).handle(_request(language="vi"))
    assert isinstance(event, SpeechResponse)
    assert event.duration == 0.5
    assert base64.b64decode(event.audio_base64).startswith(b"RIFF")
    assert engine.calls == [{"text": "private words", "voice": "F1", "language": "vi"}]


@pytest.mark.parametrize(
    ("overrides", "code", "expected"),
    [
        ({"model": "other"}, "INVALID_REQUEST", "not served"),
        ({"voice": "private words"}, "INVALID_REQUEST", "voices: F1, M1"),
        ({"language": "xx"}, "INVALID_REQUEST", "languages: en, vi, ja"),
        ({"input": " \n"}, "INVALID_REQUEST", "'input'"),
        ({"input": "???"}, "INVALID_REQUEST", "nothing to speak"),
        ({"input": "explode"}, "WORKER_ERROR", "(ValueError)"),
    ],
)
def test_service_errors_never_quote_the_request(
    overrides: dict[str, str], code: str, expected: str
) -> None:
    event = SpeechService("tts", ToneEngine()).handle(_request(**overrides))
    assert isinstance(event, WorkerCommandError)
    assert event.code == code
    assert expected in event.message
    assert "private" not in event.message
    assert "explode" not in event.message


def test_service_rejects_unusable_samples() -> None:
    engine = ToneEngine()
    engine.synthesize = lambda *_a, **_k: np.array([np.nan])  # type: ignore[method-assign]
    event = SpeechService("tts", engine).handle(_request())
    assert isinstance(event, WorkerCommandError)
    assert event.code == "WORKER_ERROR"


class FakeTranscriptionEngine:
    def __init__(self, _model_ref: str) -> None:
        return None

    def transcribe(self, request: Any) -> TranscriptionResponse:
        return TranscriptionResponse(
            request_id=request.request_id,
            model=request.model,
            task=request.task,
            text="ok",
            language="english",
            language_code="en",
            duration=1.0,
        )


def _run_worker(
    lines: list[bytes], kind: str, config: Any = None, **factories: Any
) -> tuple[int, list[Any], list[Any]]:
    worker_end, gateway_end = socket.socketpair()
    received = bytearray()

    gateway_end.sendall(b"".join(lines))
    expected_events = sum(b"cancel_request" not in line for line in lines)

    def gateway() -> None:
        hung_up = False
        while chunk := gateway_end.recv(65536):
            received.extend(chunk)
            events = sum(raw[:1] == b"{" for raw in received.split(b"\n")[:-1])
            if events >= expected_events and not hung_up:
                hung_up = True
                with contextlib.suppress(OSError):
                    gateway_end.shutdown(socket.SHUT_WR)

    thread = threading.Thread(target=gateway)
    thread.start()
    status = speech_worker.run_speech_worker(
        worker_end,
        config or WorkerConfig(socket_path="unused", model="tts"),
        kind,
        **factories,
    )
    worker_end.close()
    thread.join(timeout=10)
    gateway_end.close()
    raw_lines = bytes(received).splitlines()
    return (
        status,
        [decode_bootstrap_message(raw) for raw in raw_lines if raw[:1] != b"{"],
        [decode_event(raw) for raw in raw_lines if raw[:1] == b"{"],
    )


def _transcription_line(model: str) -> bytes:
    request = {
        "request_id": "audio-1",
        "model": model,
        "task": "transcribe",
        "audio_base64": "AAAA",
    }
    return (json.dumps({"type": "transcription", "request": request}) + "\n").encode()


def test_transcription_worker_loads_only_whisper_and_reports_its_kind() -> None:
    status, bootstrap, events = _run_worker(
        [_transcription_line("tts"), _speech_line(_request()), b"not json\n"],
        "speech-to-text",
        transcription_engine_factory=FakeTranscriptionEngine,
    )

    assert status == 0
    statuses = [item for item in bootstrap if isinstance(item, ModelStatus)]
    assert [item.state for item in statuses] == [
        "loading_weights",
        "warming_up",
        "ready",
    ]
    assert {item.kind for item in statuses} == {"speech-to-text"}
    assert statuses[-1].ready
    assert bootstrap[-1] == WorkerReady()
    assert isinstance(events[0], TranscriptionResponse)
    assert [event.code for event in events[1:]] == ["INVALID_REQUEST"] * 2
    assert "private" not in events[1].message


@needs_ffmpeg
def test_speech_worker_serves_clips_and_skips_stale_cancels() -> None:
    engine = ToneEngine()
    cancel = b'{"type":"cancel_request","request_id":"speech-0"}\n'
    assert decode_command(cancel) == CancelRequest(request_id="speech-0")
    status, bootstrap, events = _run_worker(
        [
            cancel,
            _speech_line(_request(response_format="opus")),
            _speech_line(_request(request_id="speech-2")),
            _transcription_line("tts"),
        ],
        "text-to-speech",
        speech_engine_factory=lambda _ref: engine,
    )

    assert status == 0
    assert bootstrap[-1] == WorkerReady()
    assert bootstrap[-2].kind == "text-to-speech"
    assert [type(event) for event in events] == [
        SpeechResponse,
        SpeechResponse,
        WorkerCommandError,
    ]
    assert base64.b64decode(events[0].audio_base64).startswith(b"OggS")
    assert engine.calls[0]["text"] == speech_worker.WARMUP_TEXT


def _cancel_line(request_id: str) -> bytes:
    cancel = {"type": "cancel_request", "request_id": request_id}
    return (json.dumps(cancel) + "\n").encode()


@needs_ffmpeg
def test_speech_worker_skips_requests_cancelled_while_queued() -> None:
    engine = ToneEngine()
    _status, _bootstrap, events = _run_worker(
        [
            _speech_line(_request(request_id="speech-1")),
            _speech_line(_request(request_id="speech-2")),
            _cancel_line("speech-2"),
            _speech_line(_request(request_id="speech-3")),
        ],
        "text-to-speech",
        speech_engine_factory=lambda _ref: engine,
    )

    assert [(event.request_id, type(event)) for event in events] == [
        ("speech-1", SpeechResponse),
        ("speech-2", WorkerCommandError),
        ("speech-3", SpeechResponse),
    ]
    assert events[1].message == "request was cancelled while queued"
    assert len(engine.calls) == 3


def test_speech_worker_cancels_the_active_request() -> None:
    worker_end, gateway_end = socket.socketpair()
    service = SpeechService("tts", ToneEngine())

    def cancel_once_started(command: Any, should_cancel: Any) -> Any:
        gateway_end.sendall(_cancel_line(command.request_id))
        gateway_end.shutdown(socket.SHUT_WR)
        return service.handle(command, should_cancel)

    with worker_end, gateway_end:
        gateway_end.sendall(_speech_line(_request()))
        serve_requests(worker_end, cancel_once_started, "text-to-speech")
        event = decode_event(gateway_end.recv(65536))

    assert event.message == "speech synthesis was cancelled"


def test_speech_cache_is_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    import mlx.core as mx

    limits: list[int] = []
    monkeypatch.setattr(mx, "set_cache_limit", limits.append)

    speech_worker._limit_mlx_cache(2**30, "speech-to-text")
    speech_worker._limit_mlx_cache(2**30, "text-to-speech")
    speech_worker._limit_mlx_cache(2**20, "text-to-speech")
    speech_worker._limit_mlx_cache(None, "text-to-speech")

    assert limits == [2**30, speech_worker.SPEECH_CACHE_LIMIT_BYTES, 2**20]


def test_speech_worker_fails_clearly_without_ffmpeg(monkeypatch) -> None:
    monkeypatch.setattr(speech_worker, "ensure_ffmpeg_on_path", lambda: False)
    status, bootstrap, _events = _run_worker(
        [], "text-to-speech", speech_engine_factory=ToneEngine
    )
    assert status == 1
    assert isinstance(bootstrap[-1], WorkerError)
    assert "ffmpeg" in bootstrap[-1].message
    assert bootstrap[-2].state == "failed"
    assert bootstrap[-2].kind == "text-to-speech"


@pytest.mark.parametrize("setting", ["vlm_model", "transcription_model", "drafter"])
def test_speech_model_refuses_companion_models(setting: str) -> None:
    config = SimpleNamespace(model="whisper", **{setting: "other"})
    status, bootstrap, _events = _run_worker(
        [],
        "speech-to-text",
        config=config,
        transcription_engine_factory=FakeTranscriptionEngine,
    )
    assert status == 1
    assert setting in bootstrap[-1].message


@pytest.mark.parametrize("backend", ["native-mlx", "v1"])
def test_main_dispatches_speech_models_before_the_text_engine(
    monkeypatch, backend: str
) -> None:
    from mlx_worker import main as worker_main

    seen: list[tuple[str, str]] = []

    class ConnectedSocket:
        def __enter__(self) -> socket.socket:
            return SimpleNamespace(connect=lambda _path: None)  # type: ignore[return-value]

        def __exit__(self, *_args: object) -> None:
            return None

    def run(_client: object, config: Any, kind: str) -> int:
        seen.append((config.model, kind))
        return 0

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a speech instance must not build a text engine")

    monkeypatch.setattr(speech_worker, "run_speech_worker", run)
    monkeypatch.setattr(worker_main, "detect_model_kind", lambda _m: "speech-to-text")
    monkeypatch.setattr(
        worker_main.socket, "socket", lambda *_a, **_k: ConnectedSocket()
    )
    monkeypatch.setattr(
        worker_main,
        "load_config",
        lambda: SimpleNamespace(socket_path="s", backend=backend, model="whisper"),
    )
    status = worker_main.main(engine_factory=refuse, native_worker_factory=refuse)
    assert status == 0
    assert seen == [("whisper", "speech-to-text")]
