from __future__ import annotations

import io
import shutil
import subprocess
import tempfile
import wave

import numpy as np
import pytest

from mlx_worker.audio_codec import (
    decode_stream,
    encode_clip,
    ensure_ffmpeg_on_path,
    streamable_container,
)
from mlx_worker.transcription import read_audio

needs_ffmpeg = pytest.mark.skipif(
    not ensure_ffmpeg_on_path(), reason="ffmpeg is not installed"
)


def _tone(sample_rate: int, seconds: float) -> np.ndarray:
    time = np.arange(int(sample_rate * seconds)) / sample_rate
    return 0.5 * np.sin(2 * np.pi * 440 * time)


@needs_ffmpeg
def test_opus_clip_is_mono_ogg_and_decodes_to_the_same_length() -> None:
    clip = encode_clip(_tone(44_100, 1.5), 44_100, "opus")

    assert clip.startswith(b"OggS")
    header = clip.index(b"OpusHead")
    assert clip[header + 9] == 1
    samples = read_audio(clip)
    assert samples.dtype == np.float32
    assert samples.size / 16_000 == pytest.approx(1.5, abs=0.03)
    assert 0.3 < float(np.abs(samples).max()) < 0.8


@needs_ffmpeg
def test_ogg_upload_is_decoded_without_a_temporary_file(monkeypatch) -> None:
    clip = encode_clip(_tone(16_000, 0.5), 16_000, "opus")

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("audio must not be written to disk")

    monkeypatch.setattr(tempfile, "mkstemp", refuse)
    monkeypatch.setattr(tempfile, "NamedTemporaryFile", refuse)
    assert read_audio(clip).size > 0


@needs_ffmpeg
def test_broken_ogg_is_a_value_error_with_a_fixed_message() -> None:
    clip = encode_clip(_tone(16_000, 0.5), 16_000, "opus")
    for broken in (b"OggS" + b"\x00" * 60, clip[:40]):
        with pytest.raises(ValueError, match="holds no readable audio"):
            read_audio(broken)


def test_broken_wav_is_a_value_error() -> None:
    with pytest.raises(ValueError, match="unable to decode audio"):
        read_audio(b"RIFF\x24\x00\x00\x00WAVEjunkjunkjunk")


def test_wav_clip_keeps_the_sample_rate_and_clips_peaks() -> None:
    clip = encode_clip(np.array([0.0, 2.0, -2.0]), 44_100, "wav")
    with wave.open(io.BytesIO(clip)) as handle:
        assert (handle.getnchannels(), handle.getsampwidth()) == (1, 2)
        assert handle.getframerate() == 44_100
        frames = np.frombuffer(handle.readframes(3), dtype="<i2")
    assert frames.tolist() == [0, 32767, -32767]


def test_failed_opus_encoding_names_libopus(monkeypatch) -> None:
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_k: subprocess.CompletedProcess([], 1, stdout=b""),
    )
    with pytest.raises(RuntimeError, match="libopus"):
        encode_clip(np.zeros(10), 16_000, "opus")
    with pytest.raises(ValueError, match="holds no readable audio"):
        decode_stream(b"OggS", "ogg", 16_000)


def test_streamable_container_recognizes_ogg_and_webm_only() -> None:
    assert streamable_container(b"OggS....") == "ogg"
    assert streamable_container(b"\x1a\x45\xdf\xa3....") == "matroska"
    assert streamable_container(b"RIFF....WAVE") is None


def test_ogg_without_ffmpeg_names_the_missing_tool(monkeypatch) -> None:
    from mlx_worker import transcription

    monkeypatch.setattr(shutil, "which", lambda _name: None)
    monkeypatch.setattr(transcription, "ensure_ffmpeg_on_path", lambda: False)
    with pytest.raises(ValueError, match="requires ffmpeg"):
        read_audio(b"OggS" + b"\x00" * 60)
