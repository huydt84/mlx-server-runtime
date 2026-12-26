from __future__ import annotations

import base64
import io
import json
import os
import shutil
import socket
import sys
import threading
import wave
from types import SimpleNamespace
from typing import Any, Self

import numpy as np
import pytest

from mlx_worker.audio_codec import ensure_ffmpeg_on_path
from mlx_worker.ipc import (
    TranscriptionRequest,
    TranscriptionResponse,
    WorkerCommandError,
    decode_command,
    decode_event,
    encode_event,
)
from mlx_worker.transcription import (
    FALLBACK_TEMPERATURES,
    TranscriptionService,
    WhisperTranscriptionEngine,
    read_audio,
)

LANGUAGES = ({"en": "english", "fr": "french"}, {"english": "en", "french": "fr"})


def _request(**overrides: Any) -> TranscriptionRequest:
    values: dict[str, Any] = {
        "request_id": "audio-1",
        "model": "whisper",
        "task": "transcribe",
        "audio_base64": base64.b64encode(b"RIFF....WAVE").decode(),
    }
    values.update(overrides)
    return TranscriptionRequest(**values)


def _command_line(request: TranscriptionRequest) -> bytes:
    payload = {
        "type": "transcription",
        "request": {
            "request_id": request.request_id,
            "model": request.model,
            "task": request.task,
            "audio_base64": request.audio_base64,
            "temperature": request.temperature,
        },
    }
    return (json.dumps(payload) + "\n").encode()


class FakeWhisper:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def generate(self, audio: np.ndarray, **kwargs: Any) -> SimpleNamespace:
        self.calls.append({"samples": audio.size, **kwargs})
        return SimpleNamespace(
            text=" Bonjour.",
            language="fr",
            segments=[
                {
                    "id": 0,
                    "seek": 0,
                    "start": 0.0,
                    "end": 1.0,
                    "text": " Bonjour.",
                    "tokens": [50365, 12],
                    "temperature": 0.0,
                    "avg_logprob": -0.25,
                    "compression_ratio": 0.7,
                    "no_speech_prob": 0.02,
                    "words": [
                        {
                            "word": " Bonjour.",
                            "start": 0.1,
                            "end": 0.9,
                            "probability": 1,
                        }
                    ],
                }
            ],
        )


def _engine(model: FakeWhisper, reader: Any = None) -> WhisperTranscriptionEngine:
    return WhisperTranscriptionEngine(
        "whisper",
        loader=lambda _ref: model,
        audio_reader=reader or (lambda _data: np.zeros(32_000, dtype=np.float32)),
        languages=LANGUAGES,
    )


def _wav_bytes(sample_rate: int, channels: int, frames: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(b"\x00\x01" * frames * channels)
    return buffer.getvalue()


def test_transcription_command_and_event_round_trip() -> None:
    line = (
        b'{"type":"transcription","request":{"request_id":"audio-7","model":"w",'
        b'"task":"translate","audio_base64":"AAAA","filename":"a.wav",'
        b'"prompt":"names","temperature":0.4,"word_timestamps":true}}\n'
    )
    command = decode_command(line)
    assert command == TranscriptionRequest(
        request_id="audio-7",
        model="w",
        task="translate",
        audio_base64="AAAA",
        filename="a.wav",
        prompt="names",
        temperature=0.4,
        word_timestamps=True,
    )

    response = _engine(FakeWhisper()).transcribe(_request(word_timestamps=True))
    encoded = encode_event(response)
    payload = json.loads(encoded)
    assert payload["type"] == "transcription"
    assert payload["response"]["segments"][0]["tokens"] == [50365, 12]
    assert decode_event(encoded) == response


def test_decode_command_rejects_unknown_task() -> None:
    line = (
        b'{"type":"transcription","request":{"request_id":"a","model":"w",'
        b'"task":"speak","audio_base64":"AAAA"}}\n'
    )
    with pytest.raises(ValueError, match="unsupported transcription task"):
        decode_command(line)


def test_engine_maps_openai_options_to_whisper() -> None:
    model = FakeWhisper()
    engine = _engine(model)

    response = engine.transcribe(
        _request(language="French", prompt="Paris", word_timestamps=True)
    )
    engine.transcribe(_request(temperature=0.3))

    first, second = model.calls
    assert first["task"] == "transcribe"
    assert first["language"] == "fr"
    assert first["initial_prompt"] == "Paris"
    assert first["temperature"] == FALLBACK_TEMPERATURES
    assert first["word_timestamps"] is True
    assert first["samples"] == 32_000
    assert second["temperature"] == pytest.approx(0.3)
    assert second["language"] is None
    assert response.language == "french"
    assert response.duration == 2.0
    assert response.text == " Bonjour."
    assert response.segments[0].no_speech_prob == pytest.approx(0.02)
    assert [word.word for word in response.words] == [" Bonjour."]


def test_engine_replaces_non_finite_segment_statistics() -> None:
    model = FakeWhisper()
    original = model.generate

    def generate(audio: np.ndarray, **kwargs: Any) -> SimpleNamespace:
        output = original(audio, **kwargs)
        output.segments[0].update(
            no_speech_prob=float("nan"), avg_logprob=float("-inf")
        )
        output.segments[0]["words"][0]["end"] = float("inf")
        return output

    model.generate = generate  # type: ignore[method-assign]
    response = _engine(model).transcribe(_request(word_timestamps=True))

    payload = json.loads(encode_event(response), parse_constant=pytest.fail)
    segment = payload["response"]["segments"][0]
    assert segment["no_speech_prob"] == 0.0
    assert segment["avg_logprob"] == -sys.float_info.max
    assert segment["compression_ratio"] == pytest.approx(0.7)
    assert payload["response"]["words"][0]["end"] == sys.float_info.max


def test_engine_omits_words_unless_requested() -> None:
    response = _engine(FakeWhisper()).transcribe(_request(task="translate"))
    assert response.task == "translate"
    assert response.words == ()


def test_engine_rejects_bad_input_before_loading_the_model() -> None:
    loads: list[str] = []
    engine = WhisperTranscriptionEngine(
        "whisper",
        loader=lambda ref: loads.append(ref) or FakeWhisper(),
        audio_reader=lambda _data: np.zeros(10, dtype=np.float32),
        languages=LANGUAGES,
    )

    with pytest.raises(ValueError, match="base64"):
        engine.transcribe(_request(audio_base64="not base64!"))
    with pytest.raises(ValueError, match="unsupported language"):
        engine.transcribe(_request(language="klingon"))
    assert loads == []


def test_service_returns_typed_errors_and_builds_engine_once() -> None:
    built: list[str] = []

    class FailingEngine:
        def __init__(self, model_ref: str) -> None:
            built.append(model_ref)

        def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
            if request.request_id == "bad-input":
                raise ValueError("unable to decode audio: junk")
            raise RuntimeError("metal exploded")

    service = TranscriptionService("whisper", engine_factory=FailingEngine)

    wrong = service.handle(_request(model="other"))
    bad = service.handle(_request(request_id="bad-input"))
    crash = service.handle(_request(request_id="crash"))

    assert isinstance(wrong, WorkerCommandError)
    assert wrong.code == "INVALID_REQUEST"
    assert "not served" in wrong.message
    assert isinstance(bad, WorkerCommandError)
    assert (bad.code, bad.request_id) == ("INVALID_REQUEST", "bad-input")
    assert isinstance(crash, WorkerCommandError)
    assert crash.code == "WORKER_ERROR"
    assert "metal exploded" in crash.message
    assert built == ["whisper"]


def test_service_without_configured_model_rejects_requests() -> None:
    event = TranscriptionService(None).handle(_request())
    assert isinstance(event, WorkerCommandError)
    assert "transcription='<none>'" in event.message


def test_read_audio_resamples_wav_to_16k_mono() -> None:
    samples = read_audio(_wav_bytes(sample_rate=8_000, channels=2, frames=8_000))

    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert abs(samples.size - 16_000) <= 32


def test_read_audio_rejects_non_audio_bytes() -> None:
    with pytest.raises(ValueError, match="unable to decode audio"):
        read_audio(b"definitely not audio")


def test_read_audio_names_ffmpeg_when_a_container_needs_it(monkeypatch) -> None:
    from mlx_worker import transcription as transcription_module

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(transcription_module, "ensure_ffmpeg_on_path", lambda: False)
    ogg = b"OggS" + b"\x00" * 60

    with pytest.raises(ValueError, match="requires ffmpeg"):
        read_audio(ogg)


def test_ensure_ffmpeg_on_path_adds_homebrew_directory(monkeypatch, tmp_path) -> None:
    empty = tmp_path / "empty"
    brew = tmp_path / "brew"
    empty.mkdir()
    brew.mkdir()
    ffmpeg = brew / "ffmpeg"
    ffmpeg.write_text("#!/bin/sh\n")
    ffmpeg.chmod(0o755)
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.setattr(
        shutil, "which", lambda name: None if name == "ffmpeg" else "/x"
    )

    assert ensure_ffmpeg_on_path((str(empty), str(brew))) is True
    assert os.environ["PATH"] == f"/usr/bin:/bin:{brew}"
    assert ensure_ffmpeg_on_path((str(empty),)) is False


def test_config_reads_transcription_model(monkeypatch) -> None:
    from mlx_worker.config import load_config

    monkeypatch.setenv("MLX_RUNTIME_TRANSCRIPTION_MODEL", "  ")
    assert load_config().transcription_model is None
    monkeypatch.setenv("MLX_RUNTIME_TRANSCRIPTION_MODEL", "whisper-model")
    assert load_config().transcription_model == "whisper-model"


class _FakeRuntime:
    last_warmup_latency_ms = 1

    def __init__(self) -> None:
        self.submitted: list[object] = []
        self.closed = False

    def warmup(self) -> None:
        return None

    def idle(self) -> bool:
        return True

    def submit(self, command: object) -> None:
        self.submitted.append(command)

    def cancel(self, _request_id: str) -> bool:
        return False

    def close(self) -> None:
        self.closed = True


def test_native_worker_serves_multi_megabyte_transcription_line(monkeypatch) -> None:
    from mlx_worker import transcription as transcription_module
    from mlx_worker.config import WorkerConfig
    from mlx_worker.native_mlx.worker import run_native_worker

    seen: list[TranscriptionRequest] = []

    class RecordingEngine:
        def __init__(self, model_ref: str) -> None:
            self.model_ref = model_ref

        def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
            seen.append(request)
            return TranscriptionResponse(
                request_id=request.request_id,
                model=request.model,
                task=request.task,
                text="ok",
                language="english",
                language_code="en",
                duration=1.0,
            )

    monkeypatch.setattr(
        transcription_module, "WhisperTranscriptionEngine", RecordingEngine
    )
    worker_end, gateway_end = socket.socketpair()
    runtime = _FakeRuntime()
    audio = base64.b64encode(b"\x01" * (3 * 1024 * 1024)).decode()
    line = _command_line(_request(audio_base64=audio))
    received = bytearray()

    def gateway() -> None:
        gateway_end.sendall(line)
        gateway_end.shutdown(socket.SHUT_WR)
        while chunk := gateway_end.recv(65536):
            received.extend(chunk)

    thread = threading.Thread(target=gateway)
    thread.start()
    status = run_native_worker(
        worker_end,
        WorkerConfig(
            socket_path="unused",
            model="text-model",
            transcription_model="whisper",
        ),
        native_worker_factory=lambda _config: runtime,
    )
    worker_end.close()
    thread.join(timeout=10)
    gateway_end.close()

    assert status == 0
    assert runtime.closed
    assert runtime.submitted == []
    assert len(seen) == 1
    assert seen[0].audio_base64 == audio
    events = [
        decode_event(raw)
        for raw in bytes(received).splitlines()
        if raw.startswith(b"{")
    ]
    responses = [event for event in events if isinstance(event, TranscriptionResponse)]
    assert [response.text for response in responses] == ["ok"]


def test_v1_worker_routes_transcription_without_touching_text_engine(
    monkeypatch,
) -> None:
    from mlx_worker import main as worker_main
    from mlx_worker import transcription as transcription_module

    class FakeSocket:
        def __init__(self, data: bytes) -> None:
            self.reader = io.BytesIO(data)
            self.sent: list[bytes] = []

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def connect(self, _path: str) -> None:
            return None

        def sendall(self, data: bytes) -> None:
            self.sent.append(data)

        def recv(self, size: int) -> bytes:
            return self.reader.read(size)

        def shutdown(self, _how: int) -> None:
            return None

    class TextEngine:
        def __init__(self, _model: str) -> None:
            return None

        def warmup(self) -> None:
            return None

        def complete_chat(self, _request: object) -> object:
            raise AssertionError("text engine must not serve audio")

    class RecordingEngine:
        def __init__(self, _model_ref: str) -> None:
            return None

        def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
            return TranscriptionResponse(
                request_id=request.request_id,
                model=request.model,
                task=request.task,
                text="v1 ok",
                language="english",
                language_code="en",
                duration=0.5,
            )

    monkeypatch.setattr(
        transcription_module, "WhisperTranscriptionEngine", RecordingEngine
    )
    fake_socket = FakeSocket(
        _command_line(_request()) + _command_line(_request(model="other"))
    )
    monkeypatch.setattr(worker_main.socket, "socket", lambda *_a, **_k: fake_socket)
    monkeypatch.setattr(
        worker_main,
        "load_config",
        lambda: SimpleNamespace(
            socket_path="/tmp/test.sock",
            backend="v1",
            model="text-model",
            transcription_model="whisper",
        ),
    )

    assert worker_main.main(engine_factory=TextEngine) == 0

    events = [decode_event(raw) for raw in fake_socket.sent if raw.startswith(b"{")]
    assert isinstance(events[0], TranscriptionResponse)
    assert events[0].text == "v1 ok"
    assert isinstance(events[1], WorkerCommandError)
    assert events[1].code == "INVALID_REQUEST"


def test_whisper_metal_header_loads_and_contains_kernels() -> None:
    from mlx_worker.native_mlx.metal_source import metal_header

    source = metal_header("whisper.metal")
    assert "whisper_gemv_row_dot" in source
    assert "whisper_exact_gelu" in source
    assert "whisper_reflect_index" in source


def test_whisper_dtw_numpy_matches_reference_dp_and_tie_breaking() -> None:
    from mlx_worker.native_mlx.whisper_kernels import _dtw_numpy

    rng = np.random.default_rng(123)
    matrix = rng.standard_normal((12, 25)).astype(np.float32)
    matrix[3, 7] = matrix[3, 8]

    n_rows, n_cols = matrix.shape
    cost = np.full((n_rows + 1, n_cols + 1), np.inf, dtype=np.float32)
    trace = np.full((n_rows + 1, n_cols + 1), -1, dtype=np.int8)
    cost[0, 0] = 0.0
    for j in range(1, n_cols + 1):
        for i in range(1, n_rows + 1):
            c0 = cost[i - 1, j - 1]
            c1 = cost[i - 1, j]
            c2 = cost[i, j - 1]
            if c0 < c1 and c0 < c2:
                c, t = c0, 0
            elif c1 < c0 and c1 < c2:
                c, t = c1, 1
            else:
                c, t = c2, 2
            cost[i, j] = matrix[i - 1, j - 1] + c
            trace[i, j] = t
    trace[0, :] = 2
    trace[:, 0] = 1
    ref_path = []
    i, j = n_rows, n_cols
    while i > 0 or j > 0:
        ref_path.append((i - 1, j - 1))
        step = int(trace[i, j])
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    expected = np.array(ref_path[::-1], dtype=np.int64).T

    got = _dtw_numpy(matrix)
    assert np.array_equal(got, expected)


def test_whisper_metal_kernels_match_reference_ops() -> None:
    import mlx.core as mx
    from mlx import nn

    from mlx_worker.native_mlx.whisper_kernels import (
        _dtw_numpy,
        gemv_bias,
        gemv_bias_gelu,
        gemv_bias_residual,
        gpu_dtw,
        gpu_median_filter,
    )

    mx.random.seed(0)
    x = mx.random.normal((1, 1, 256), dtype=mx.float16) * mx.array(
        0.1, dtype=mx.float16
    )
    w1 = mx.random.normal((512, 256), dtype=mx.float16) * mx.array(
        0.1, dtype=mx.float16
    )
    b1 = mx.random.normal((512,), dtype=mx.float16) * mx.array(0.1, dtype=mx.float16)
    w2 = mx.random.normal((256, 512), dtype=mx.float16) * mx.array(
        0.1, dtype=mx.float16
    )
    b2 = mx.random.normal((256,), dtype=mx.float16) * mx.array(0.1, dtype=mx.float16)
    mx.eval(x, w1, b1, w2, b2)

    got_bias = gemv_bias(x, w1, b1)
    ref_bias = x @ w1.T + b1
    got_gelu = gemv_bias_gelu(x, w1, b1)
    ref_gelu = nn.gelu(ref_bias)
    got_res = gemv_bias_residual(got_gelu, w2, b2, x)
    ref_res = x + (ref_gelu @ w2.T + b2)
    mx.eval(got_bias, ref_bias, got_gelu, ref_gelu, got_res, ref_res)

    assert float(mx.max(mx.abs(got_bias - ref_bias)).item()) < 0.02
    assert float(mx.max(mx.abs(got_gelu - ref_gelu)).item()) < 0.02
    assert float(mx.max(mx.abs(got_res - ref_res)).item()) < 0.05

    rng = np.random.default_rng(17)
    data = rng.standard_normal((3, 5, 21)).astype(np.float32)
    padded = np.pad(data, ((0, 0), (0, 0), (3, 3)), mode="reflect")
    expected_mf = np.stack(
        [np.median(padded[..., i : i + 7], axis=-1) for i in range(21)], axis=-1
    ).astype(np.float32)
    got_mf = gpu_median_filter(mx.array(data), 7)
    mx.eval(got_mf)
    assert np.array_equal(np.array(got_mf), expected_mf)

    dtw_mat = rng.standard_normal((16, 40)).astype(np.float32)
    assert np.array_equal(gpu_dtw(mx.array(dtw_mat)), _dtw_numpy(dtw_mat))


def test_load_whisper_model_wraps_whisper_and_rejects_other_models(monkeypatch) -> None:
    import sys
    import types

    from mlx_worker import transcription as transcription_module
    from mlx_worker import whisper_fast as whisper_fast_module

    class StubWhisper:
        pass

    StubWhisper.__module__ = "mlx_audio.stt.models.whisper.whisper"

    class StubOther:
        pass

    StubOther.__module__ = "mlx_audio.stt.models.parakeet.parakeet"

    wrapped: list[object] = []

    class FakeFastModel:
        def __init__(self, inner: object, *, vad_loader: object = None) -> None:
            wrapped.append(inner)
            self.inner = inner
            self.vad_loader = vad_loader

    stub_stt = types.ModuleType("mlx_audio.stt")
    returned: list[object] = [StubWhisper(), StubOther()]
    stub_stt.load = lambda _ref: returned.pop(0)  # type: ignore[attr-defined]
    stub_pkg = types.ModuleType("mlx_audio")
    stub_pkg.stt = stub_stt  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_audio", stub_pkg)
    monkeypatch.setitem(sys.modules, "mlx_audio.stt", stub_stt)
    monkeypatch.setattr(whisper_fast_module, "FastWhisperModel", FakeFastModel)

    model = transcription_module.load_whisper_model("whisper-repo")
    assert isinstance(model, FakeFastModel)
    assert len(wrapped) == 1

    with pytest.raises(RuntimeError, match="only Whisper checkpoints are supported"):
        transcription_module.load_whisper_model("parakeet-repo")
