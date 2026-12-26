"""Deterministic synthesized-speech inputs for transcription workloads.

Speech prompts pair a seeded English transcript with audio rendered by the
macOS ``say`` command as 16 kHz mono 16-bit WAV. The transcript is the
reference used to score word error rate; the audio bytes are the workload
input, identified by their SHA-256 digest.
"""

from __future__ import annotations

import hashlib
import io
import random
import re
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

DEFAULT_VOICE = "Samantha"
"""Voice used when a speech prompt group does not name one."""

_SUBJECTS = (
    "the engineer",
    "my neighbor",
    "a small team",
    "the river guide",
    "our teacher",
    "the night nurse",
    "a quiet student",
    "the city council",
    "my older brother",
    "the delivery driver",
    "a local farmer",
    "the museum curator",
)
_VERBS = (
    "checked",
    "painted",
    "carried",
    "repaired",
    "described",
    "measured",
    "cleaned",
    "photographed",
    "delivered",
    "inspected",
    "ordered",
    "explained",
)
_OBJECTS = (
    "the old bridge",
    "a wooden table",
    "the morning report",
    "a broken window",
    "the new schedule",
    "a heavy suitcase",
    "the garden fence",
    "a set of maps",
    "the kitchen floor",
    "a long letter",
    "the train timetable",
    "a box of tools",
)
_TAILS = (
    "before lunch",
    "near the station",
    "after the storm",
    "on Tuesday morning",
    "for the second time",
    "without any help",
    "during the meeting",
    "at the end of the day",
    "in the pouring rain",
    "while everyone waited",
    "next to the library",
    "early this year",
)
_WORDS_PER_SENTENCE = 9

_SYNTHESIS_CACHE: dict[tuple[str, str, int], bytes] = {}


class SpeechSynthesisError(RuntimeError):
    """The host cannot render a speech prompt."""


def speech_transcript(rng: random.Random, target_words: int) -> list[str]:
    """Generate seeded English sentences totalling about ``target_words``.

    Args:
        rng: Seeded random source for this prompt.
        target_words: Approximate number of words to produce.

    Returns:
        Sentences, each ending with a period.
    """

    count = max(1, round(target_words / _WORDS_PER_SENTENCE))
    sentences = []
    for _ in range(count):
        sentence = (
            f"{rng.choice(_SUBJECTS)} {rng.choice(_VERBS)} "
            f"{rng.choice(_OBJECTS)} {rng.choice(_TAILS)}."
        )
        sentences.append(sentence[0].upper() + sentence[1:])
    return sentences


def synthesize_speech(sentences: list[str], *, voice: str, pause_ms: int) -> bytes:
    """Render sentences to 16 kHz mono 16-bit WAV bytes with ``say``.

    Identical inputs return the cached bytes, so warmup and measured prompts
    are rendered once per process.

    Args:
        sentences: Sentences to speak in order.
        voice: ``say`` voice name.
        pause_ms: Silence inserted between sentences, in milliseconds.

    Returns:
        The WAV file bytes.

    Raises:
        SpeechSynthesisError: ``say`` is missing or fails.
    """

    separator = f" [[slnc {pause_ms}]] " if pause_ms > 0 else " "
    text = separator.join(sentences)
    key = (text, voice, pause_ms)
    cached = _SYNTHESIS_CACHE.get(key)
    if cached is not None:
        return cached
    say = shutil.which("say")
    if say is None:
        raise SpeechSynthesisError(
            "speech prompts need the macOS `say` command to render audio"
        )
    with tempfile.TemporaryDirectory(prefix="mlx-air-speech-") as directory:
        text_path = Path(directory) / "speech.txt"
        audio_path = Path(directory) / "speech.wav"
        text_path.write_text(text, encoding="utf-8")
        completed = subprocess.run(
            [
                say,
                "-v",
                voice,
                "--file-format=WAVE",
                "--data-format=LEI16@16000",
                "-o",
                str(audio_path),
                "-f",
                str(text_path),
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
        if completed.returncode != 0 or not audio_path.exists():
            raise SpeechSynthesisError(
                f"`say -v {voice}` failed with status {completed.returncode}: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        audio = audio_path.read_bytes()
    _SYNTHESIS_CACHE[key] = audio
    return audio


def wav_duration_seconds(audio: bytes) -> float:
    """Return the duration of WAV bytes in seconds."""

    with wave.open(io.BytesIO(audio), "rb") as reader:
        return reader.getnframes() / float(reader.getframerate())


def audio_digest(audio: bytes) -> str:
    """Return the SHA-256 hex digest that identifies a speech input."""

    return hashlib.sha256(audio).hexdigest()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """Count word-level edit operations between two transcripts.

    Both transcripts are lowercased and stripped of punctuation before the
    Levenshtein distance over words is computed.

    Args:
        reference: Ground-truth transcript.
        hypothesis: Transcript returned by the server.

    Returns:
        ``(errors, reference_words)``; word error rate is their ratio.
    """

    reference_words = _normalized_words(reference)
    hypothesis_words = _normalized_words(hypothesis)
    previous = list(range(len(hypothesis_words) + 1))
    for row, reference_word in enumerate(reference_words, start=1):
        current = [row]
        for column, hypothesis_word in enumerate(hypothesis_words, start=1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (reference_word != hypothesis_word),
                )
            )
        previous = current
    return previous[-1], len(reference_words)


def _normalized_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())
