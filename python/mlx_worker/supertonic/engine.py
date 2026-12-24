"""Text-to-speech engine for Supertonic 3 checkpoints."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import mlx.core as mx
import numpy as np

from ..speech import ShouldCancel, SpeechCancelledError, SpeechInputError
from .network import LATENT_CHANNELS, SAMPLES_PER_LATENT, SupertonicNetworks
from .number_words import spell_numbers
from .text import (
    DEFAULT_PACING,
    LANGUAGE_PACING,
    LANGUAGES,
    CharacterTokenizer,
    guess_language,
    split_text,
)

SAMPLE_RATE = 44_100
VOICES = tuple(f"{group}{number}" for group in "FM" for number in range(1, 6))
DENOISING_STEPS = 8
MIN_CHUNK_SECONDS = 0.5
PAUSE_SECONDS = 0.3
NOISE_SEED = 0
MAX_DENOISER_BATCH = 6
MAX_BATCH_LATENTS = 768

CHECKPOINT_FILES = (
    "config.json",
    "unicode_indexer.json",
    "weights/*.safetensors",
    *(f"voice_styles/{voice}.json" for voice in VOICES),
)


@dataclass(frozen=True)
class VoiceStyle:
    """Conditioning tensors of one voice.

    Attributes:
        speech: Style of the sound, ``(1, 50, 256)``.
        duration: Style of the pace, ``(1, 8, 16)``.
    """

    speech: mx.array
    duration: mx.array


class Networks(Protocol):
    """The model calls the engine makes."""

    def predict_seconds(self, text_ids: mx.array, duration_style: mx.array) -> float:
        """Return the duration of a text at normal speed."""

    def speak(
        self, text_ids: mx.array, style: mx.array, noise: mx.array, steps: int
    ) -> mx.array:
        """Return mono samples that speak a text."""


class SupertonicEngine:
    """Speaks texts of any length, one chunk at a time.

    The same text, voice and language always give the same samples.

    Args:
        networks: The loaded networks.
        tokenizer: The checkpoint's tokenizer.
        voices: Styles by voice name.
    """

    sample_rate = SAMPLE_RATE
    languages = LANGUAGES

    def __init__(
        self,
        networks: Networks,
        tokenizer: CharacterTokenizer,
        voices: Mapping[str, VoiceStyle],
    ) -> None:
        self._networks = networks
        self._tokenizer = tokenizer
        self._styles = voices
        self.voices = tuple(voices)
        prepare_voices = getattr(networks, "prepare_voices", None)
        if callable(prepare_voices):
            prepare_voices(voices)

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str | None,
        should_cancel: ShouldCancel,
    ) -> np.ndarray:
        """Return mono samples speaking ``text``. See :class:`SpeechEngine`."""

        language = language or guess_language(text)
        pacing = LANGUAGE_PACING.get(language or "", DEFAULT_PACING)
        text = spell_numbers(text, language)
        style = self._styles[voice]
        encoded_chunks = [
            ids
            for chunk in split_text(text, pacing.max_chars)
            if (ids := self._tokenizer.encode(chunk, language))
        ]
        if not encoded_chunks:
            raise SpeechInputError("field 'input' has no text that can be spoken")

        speak_batch = getattr(self._networks, "speak_batch", None)
        if callable(speak_batch):
            waveforms = self._synthesize_batched(
                encoded_chunks, voice, style, pacing.speed, should_cancel, speak_batch
            )
        else:
            waveforms = []
            for text_ids in encoded_chunks:
                if should_cancel():
                    raise SpeechCancelledError
                waveforms.append(self._speak(text_ids, style, pacing.speed))

        if len(waveforms) == 1:
            return waveforms[0]
        pause = np.zeros(int(PAUSE_SECONDS * SAMPLE_RATE), dtype=np.float32)
        parts: list[np.ndarray] = []
        for wav in waveforms:
            if parts:
                parts.append(pause)
            parts.append(wav)
        return np.concatenate(parts)

    def _synthesize_batched(
        self,
        encoded_chunks: list[list[int]],
        voice: str,
        style: VoiceStyle,
        speed: float,
        should_cancel: ShouldCancel,
        speak_batch: object,
    ) -> list[np.ndarray]:
        prepared: list[tuple[int, list[int], int, int]] = []
        for idx, text_ids in enumerate(encoded_chunks):
            if should_cancel():
                raise SpeechCancelledError
            seconds = (
                self._networks.predict_seconds(mx.array([text_ids]), style.duration)
                / speed
            )
            samples = int(max(seconds, MIN_CHUNK_SECONDS) * SAMPLE_RATE)
            latents = -(-samples // SAMPLES_PER_LATENT)
            prepared.append((idx, text_ids, samples, latents))

        ordered = sorted(prepared, key=lambda item: item[3])
        batches = _pack_latent_batches(ordered)
        results: list[np.ndarray | None] = [None] * len(prepared)
        for batch in batches:
            if should_cancel():
                raise SpeechCancelledError
            waveforms = speak_batch(
                [item[1] for item in batch],
                [item[2] for item in batch],
                [item[3] for item in batch],
                voice=voice,
                style=style.speech,
                steps=DENOISING_STEPS,
                should_cancel=should_cancel,
            )
            for item, wav in zip(batch, waveforms, strict=True):
                results[item[0]] = wav
        return [wav for wav in results if wav is not None]

    def _speak(
        self, text_ids: list[int], style: VoiceStyle, speed: float
    ) -> np.ndarray:
        ids = mx.array([text_ids])
        seconds = self._networks.predict_seconds(ids, style.duration) / speed
        samples = int(max(seconds, MIN_CHUNK_SECONDS) * SAMPLE_RATE)
        latents = -(-samples // SAMPLES_PER_LATENT)
        noise = mx.random.normal(
            (1, latents, LATENT_CHANNELS), key=mx.random.key(NOISE_SEED)
        )
        audio = self._networks.speak(ids, style.speech, noise, DENOISING_STEPS)
        return np.array(audio[:samples], dtype=np.float32)


def load_supertonic_engine(model_ref: str) -> SupertonicEngine:
    """Load a Supertonic 3 checkpoint in the MLX layout.

    Args:
        model_ref: Hugging Face repository id or local directory.

    Returns:
        The engine with the ten preset voices.
    """

    root = _checkpoint_dir(model_ref)
    index = json.loads((root / "unicode_indexer.json").read_text(encoding="utf-8"))
    return SupertonicEngine(
        SupertonicNetworks(root / "weights"),
        CharacterTokenizer(index),
        {voice: _load_voice(root, voice) for voice in VOICES},
    )


def _pack_latent_batches(
    ordered: list[tuple[int, list[int], int, int]],
) -> list[list[tuple[int, list[int], int, int]]]:
    """Group length-sorted chunks into batches bounded by count and total latents."""

    batches: list[list[tuple[int, list[int], int, int]]] = []
    current: list[tuple[int, list[int], int, int]] = []
    for item in ordered:
        proposed_count = len(current) + 1
        proposed_latents = proposed_count * item[3]
        if current and (
            proposed_count > MAX_DENOISER_BATCH or proposed_latents > MAX_BATCH_LATENTS
        ):
            batches.append(current)
            current = [item]
        else:
            current.append(item)
    if current:
        batches.append(current)
    return batches


def _checkpoint_dir(model_ref: str) -> Path:
    local = Path(model_ref).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_ref, allow_patterns=list(CHECKPOINT_FILES)))


def _load_voice(root: Path, voice: str) -> VoiceStyle:
    path = root / "voice_styles" / f"{voice}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return VoiceStyle(
        speech=mx.array(data["style_ttl"]["data"], dtype=mx.float32),
        duration=mx.array(data["style_dp"]["data"], dtype=mx.float32),
    )
