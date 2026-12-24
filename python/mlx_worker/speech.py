"""Text-to-speech serving: engine interface, validation, and clip encoding."""

from __future__ import annotations

import base64
import time
from collections.abc import Callable
from typing import Protocol

import numpy as np

from .audio_codec import encode_clip
from .ipc import SpeechRequest, SpeechResponse, WorkerCommandError

ShouldCancel = Callable[[], bool]


class SpeechInputError(ValueError):
    """A request the client must change. The message never quotes the input."""


class SpeechCancelledError(RuntimeError):
    """The client went away before synthesis finished."""


class SpeechEngine(Protocol):
    """A loaded text-to-speech model.

    Attributes:
        voices: Accepted voice names.
        languages: Accepted ISO 639-1 language codes.
        sample_rate: Sample rate of the synthesized audio in Hz.
    """

    voices: tuple[str, ...]
    languages: tuple[str, ...]
    sample_rate: int

    def synthesize(
        self,
        text: str,
        *,
        voice: str,
        language: str | None,
        should_cancel: ShouldCancel,
    ) -> np.ndarray:
        """Return mono float samples in [-1, 1] speaking ``text``.

        Args:
            text: Plain text in any supported language.
            voice: One of :attr:`voices`.
            language: One of :attr:`languages`, or ``None`` when unknown.
            should_cancel: Polled between chunks of a long text.

        Raises:
            SpeechInputError: The text has nothing the model can speak.
            SpeechCancelledError: ``should_cancel`` returned true.
        """


class SpeechService:
    """Serves text-to-speech requests with one loaded model.

    Args:
        model_ref: Configured model, which requests must name.
        engine: The loaded model.
    """

    def __init__(self, model_ref: str, engine: SpeechEngine) -> None:
        self.model_ref = model_ref
        self._engine = engine

    def handle(
        self, request: SpeechRequest, should_cancel: ShouldCancel = lambda: False
    ) -> SpeechResponse | WorkerCommandError:
        """Serve one request and return the event to send to the gateway.

        Args:
            request: The decoded gateway request.
            should_cancel: Returns true once the client is gone.

        Returns:
            The encoded clip, an ``INVALID_REQUEST`` error for bad input, or a
            ``WORKER_ERROR`` error for model failures. A model failure names
            only the exception type, because its message could quote the input.
        """

        try:
            return self._synthesize(request, should_cancel)
        except SpeechInputError as exc:
            code, message = "INVALID_REQUEST", str(exc)
        except SpeechCancelledError:
            code, message = "WORKER_ERROR", "speech synthesis was cancelled"
        except Exception as exc:
            code = "WORKER_ERROR"
            message = f"speech synthesis failed ({type(exc).__name__})"
        return WorkerCommandError(
            code=code, request_id=request.request_id, message=message
        )

    def _synthesize(
        self, request: SpeechRequest, should_cancel: ShouldCancel
    ) -> SpeechResponse:
        engine = self._engine
        if request.model != self.model_ref:
            raise SpeechInputError(
                f"requested model is not served by this worker "
                f"(serves speech='{self.model_ref}')"
            )
        if request.voice not in engine.voices:
            raise SpeechInputError(
                f"unknown voice; available voices: {', '.join(engine.voices)}"
            )
        if request.language is not None and request.language not in engine.languages:
            raise SpeechInputError(
                "unsupported language; available languages: "
                + ", ".join(engine.languages)
            )
        if not request.input.strip():
            raise SpeechInputError("field 'input' is required and must not be empty")

        inference_started = time.perf_counter()
        samples = engine.synthesize(
            request.input,
            voice=request.voice,
            language=request.language,
            should_cancel=should_cancel,
        )
        inference_latency_ms = _elapsed_ms(inference_started)
        if samples.size == 0 or not np.isfinite(samples).all():
            raise RuntimeError("model produced unusable samples")

        encode_started = time.perf_counter()
        clip = encode_clip(samples, engine.sample_rate, request.response_format)
        return SpeechResponse(
            request_id=request.request_id,
            model=request.model,
            audio_base64=base64.b64encode(clip).decode("ascii"),
            duration=round(samples.size / engine.sample_rate, 3),
            inference_latency_ms=inference_latency_ms,
            audio_encode_latency_ms=_elapsed_ms(encode_started),
        )


def load_speech_engine(model_ref: str) -> SpeechEngine:
    """Load the text-to-speech model of an instance.

    Args:
        model_ref: Hugging Face repository id or local checkpoint path.

    Raises:
        RuntimeError: No engine supports the checkpoint.
    """

    from .model_kind import detect_model_kind

    if detect_model_kind(model_ref) != "text-to-speech":
        raise RuntimeError(f"no text-to-speech engine supports {model_ref!r}")

    from .supertonic import load_supertonic_engine

    return load_supertonic_engine(model_ref)


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
