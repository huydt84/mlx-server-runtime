"""Voice activity detection that cuts long audio into Whisper-sized chunks.

Silero VAD scores each 32 ms frame (512 samples at 16 kHz) with a small
convolutional encoder followed by an LSTM. ``mlx-audio`` runs the whole model
once per frame from Python, which costs seconds on a few minutes of audio.
Here the convolutional encoder, which looks at one frame plus 64 samples of
context, runs on every frame as one batch; only the 128-unit LSTM steps
through the frames in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

SILERO_VAD_MODEL = "mlx-community/silero-vad"
"""Hugging Face repository of the MLX Silero VAD weights."""

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
MAX_CHUNK_SAMPLES = 30 * SAMPLE_RATE
"""Longest chunk handed to Whisper: one 30-second window."""

_LSTM_STEPS_PER_EVAL = 256


@mx.compile
def _lstm_step(
    projected_row: mx.array,
    hidden: mx.array,
    cell: mx.array,
    wh_t: mx.array,
) -> tuple[mx.array, mx.array]:
    gates = mx.addmm(projected_row, hidden, wh_t)
    i, f, g, o = mx.split(gates, 4, axis=-1)
    cell = mx.sigmoid(f) * cell + mx.sigmoid(i) * mx.tanh(g)
    hidden = mx.sigmoid(o) * mx.tanh(cell)
    return hidden, cell


@dataclass(frozen=True)
class SpeechChunk:
    """A span of the input, in samples, that contains speech.

    Attributes:
        start: First sample of the chunk.
        end: One past the last sample of the chunk.
    """

    start: int
    end: int


def load_vad_model(model_ref: str = SILERO_VAD_MODEL) -> Any:
    """Load the MLX Silero VAD model through ``mlx-audio``."""

    from mlx_audio.vad import load

    return load(model_ref)


def speech_probabilities(model: Any, samples: np.ndarray) -> np.ndarray:
    """Score every 512-sample frame of 16 kHz audio for speech.

    Matches ``mlx-audio``'s ``predict_proba`` frame for frame.

    Args:
        model: Loaded Silero VAD model.
        samples: One-dimensional float32 samples at 16 kHz.

    Returns:
        One speech probability per frame.
    """

    branch = model.vad_16k
    dtype = model.dtype
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return np.zeros((0,), dtype=np.float32)
    pad = (-audio.size) % FRAME_SAMPLES
    audio = np.concatenate(
        [np.zeros(CONTEXT_SAMPLES, np.float32), audio, np.zeros(pad, np.float32)]
    )
    frames = (audio.size - CONTEXT_SAMPLES) // FRAME_SAMPLES
    starts = np.arange(frames) * FRAME_SAMPLES
    index = starts[:, None] + np.arange(CONTEXT_SAMPLES + FRAME_SAMPLES)[None, :]
    windows = mx.array(audio[index], dtype=dtype)

    reflect = mx.arange(
        windows.shape[-1] - 2, windows.shape[-1] - branch.config.pad - 2, -1
    )
    x = mx.concatenate([windows, mx.take(windows, reflect, axis=-1)], axis=-1)
    x = branch.stft_conv(x[..., None])
    cutoff = branch.config.cutoff
    real, imag = x[..., :cutoff], x[..., cutoff:]
    x = mx.sqrt(real * real + imag * imag)
    for conv in (branch.conv1, branch.conv2, branch.conv3, branch.conv4):
        x = nn.relu(conv(x))
    features = x[:, -1, :]

    lstm = branch.lstm
    bias = getattr(lstm, "bias", None)
    projected = (
        features @ lstm.Wx.T if bias is None else mx.addmm(bias, features, lstm.Wx.T)
    )
    hidden = mx.zeros((1, lstm.Wh.shape[-1]), dtype=dtype)
    cell = mx.zeros((1, lstm.Wh.shape[-1]), dtype=dtype)
    wh_t = lstm.Wh.T
    outputs = []
    for step in range(frames):
        hidden, cell = _lstm_step(projected[step : step + 1], hidden, cell, wh_t)
        outputs.append(hidden)
        if (step + 1) % _LSTM_STEPS_PER_EVAL == 0:
            mx.async_eval(hidden, cell)
    hidden_seq = mx.concatenate(outputs, axis=0)[:, None, :]
    probabilities = mx.sigmoid(branch.final_conv(nn.relu(hidden_seq)))
    return np.array(probabilities.reshape(-1).astype(mx.float32))


def speech_chunks(
    model: Any,
    samples: np.ndarray,
    *,
    max_samples: int = MAX_CHUNK_SAMPLES,
) -> list[SpeechChunk]:
    """Split audio into chunks of speech no longer than ``max_samples``.

    Speech spans come from Silero's default thresholds (0.5 onset, 250 ms
    minimum speech, 100 ms minimum silence, 30 ms padding). A span longer than
    ``max_samples`` is cut at its least speech-like frame in the last third
    of each window. Neighbouring spans then merge while the merged chunk,
    including the silence between them, still fits ``max_samples``, so chunk
    times stay on the original timeline.

    Args:
        model: Loaded Silero VAD model.
        samples: One-dimensional float32 samples at 16 kHz.
        max_samples: Longest allowed chunk.

    Returns:
        Chunks in order; empty when no speech is found.
    """

    probabilities = speech_probabilities(model, samples)
    config = model.config
    spans = model._probs_to_timestamps(
        probabilities,
        audio_len=int(np.asarray(samples).size),
        sample_rate=SAMPLE_RATE,
        threshold=config.threshold,
        min_speech_duration_ms=config.min_speech_duration_ms,
        min_silence_duration_ms=config.min_silence_duration_ms,
        speech_pad_ms=config.speech_pad_ms,
        return_seconds=False,
    )
    return merge_speech_spans(
        [(int(span["start"]), int(span["end"])) for span in spans],
        probabilities,
        max_samples=max_samples,
    )


def merge_speech_spans(
    spans: list[tuple[int, int]],
    probabilities: np.ndarray,
    *,
    max_samples: int = MAX_CHUNK_SAMPLES,
) -> list[SpeechChunk]:
    """Split overlong speech spans and merge short ones into chunks.

    Args:
        spans: ``(start, end)`` speech spans in samples, in order.
        probabilities: Per-frame speech probabilities used to choose cut
            points inside overlong spans.
        max_samples: Longest allowed chunk.

    Returns:
        Chunks in order, each at most ``max_samples`` long.
    """

    pieces: list[tuple[int, int]] = []
    for start, end in spans:
        while end - start > max_samples:
            low = (start + max_samples * 2 // 3) // FRAME_SAMPLES
            high = (start + max_samples) // FRAME_SAMPLES
            window = probabilities[low:high]
            cut = (low + int(np.argmin(window))) * FRAME_SAMPLES if window.size else 0
            if not start < cut <= start + max_samples:
                cut = start + max_samples
            pieces.append((start, cut))
            start = cut
        pieces.append((start, end))

    chunks: list[SpeechChunk] = []
    for start, end in pieces:
        if chunks and end - chunks[-1].start <= max_samples:
            chunks[-1] = SpeechChunk(chunks[-1].start, end)
        else:
            chunks.append(SpeechChunk(start, end))
    return chunks
