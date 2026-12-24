"""Converts between audio files and samples through in-memory ``ffmpeg`` pipes.

Nothing here writes audio to disk, and no error message carries ``ffmpeg``
output, which can quote metadata from an uploaded file.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import wave

import numpy as np

from .ipc import SpeechFormat

HOMEBREW_BIN_DIRS = ("/opt/homebrew/bin", "/usr/local/bin")
"""Homebrew prefixes searched for ffmpeg when it is not on ``PATH``.

A detached instance runs under launchd, whose ``PATH`` omits Homebrew.
"""

FFMPEG_TIMEOUT_SECONDS = 120
"""Longest time one conversion may take."""

OPUS_SAMPLE_RATE = 48_000
OPUS_BIT_RATE = "32k"
OPUS_COMPRESSION_LEVEL = "0"

_STREAMABLE_CONTAINERS = ((b"OggS", "ogg"), (b"\x1a\x45\xdf\xa3", "matroska"))


def ensure_ffmpeg_on_path(
    candidates: tuple[str, ...] = HOMEBREW_BIN_DIRS,
) -> bool:
    """Append a Homebrew directory holding ffmpeg to ``PATH`` when needed.

    Args:
        candidates: Directories to search, in order.

    Returns:
        Whether ``ffmpeg`` is reachable through ``PATH`` afterwards.
    """

    if shutil.which("ffmpeg") is not None:
        return True
    for directory in candidates:
        if os.access(os.path.join(directory, "ffmpeg"), os.X_OK):
            current = os.environ.get("PATH", "")
            os.environ["PATH"] = (
                f"{current}{os.pathsep}{directory}" if current else directory
            )
            return True
    return False


def streamable_container(data: bytes) -> str | None:
    """Name the ffmpeg demuxer of a file that decodes without seeking.

    Args:
        data: Raw file bytes.

    Returns:
        ``"ogg"`` or ``"matroska"``, or ``None`` for any other file.
    """

    for magic, demuxer in _STREAMABLE_CONTAINERS:
        if data.startswith(magic):
            return demuxer
    return None


def decode_stream(data: bytes, demuxer: str, sample_rate: int) -> np.ndarray:
    """Decode a streamable container into mono float32 samples.

    Args:
        data: Raw file bytes.
        demuxer: Name from :func:`streamable_container`.
        sample_rate: Output sample rate in Hz.

    Returns:
        A one-dimensional float32 array.

    Raises:
        ValueError: The bytes hold no decodable audio.
        FileNotFoundError: ``ffmpeg`` is not on ``PATH``.
    """

    output = _run_ffmpeg(
        [
            "-protocol_whitelist",
            "pipe",
            "-f",
            demuxer,
            "-i",
            "pipe:0",
            "-map",
            "0:a:0",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ],
        data,
    )
    if not output:
        raise ValueError("unable to decode audio: the file holds no readable audio")
    return np.frombuffer(output, dtype="<f4").astype(np.float32, copy=False)


def encode_clip(
    samples: np.ndarray, sample_rate: int, response_format: SpeechFormat
) -> bytes:
    """Encode mono samples as a complete audio file.

    Args:
        samples: One-dimensional float samples in [-1, 1].
        sample_rate: Sample rate of ``samples`` in Hz.
        response_format: ``"opus"`` for mono OGG/Opus, ``"wav"`` for mono
            16-bit PCM WAV.

    Returns:
        The file bytes.

    Raises:
        RuntimeError: ``ffmpeg`` produced no output.
        FileNotFoundError: ``ffmpeg`` is not on ``PATH``.
    """

    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()
    if response_format == "wav":
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as handle:
            handle.setnchannels(1)
            handle.setsampwidth(2)
            handle.setframerate(sample_rate)
            handle.writeframes(pcm)
        return buffer.getvalue()

    encoded = _run_ffmpeg(
        [
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-b:a",
            OPUS_BIT_RATE,
            "-compression_level",
            OPUS_COMPRESSION_LEVEL,
            "-ar",
            str(OPUS_SAMPLE_RATE),
            "-ac",
            "1",
            "-f",
            "ogg",
            "pipe:1",
        ],
        pcm,
    )
    if not encoded:
        raise RuntimeError("ffmpeg could not encode Opus; it needs libopus support")
    return encoded


def _run_ffmpeg(arguments: list[str], data: bytes) -> bytes | None:
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "quiet", *arguments],
        input=data,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=FFMPEG_TIMEOUT_SECONDS,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None
