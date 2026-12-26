"""Whisper speech-to-text serving through ``mlx-audio``.

The worker runs each transcription to completion on its model thread. While a
transcription runs, the worker does not advance text or VLM scheduling, so a
long upload delays concurrent chat requests by its inference time.
"""

from __future__ import annotations

import base64
import binascii
import io
import math
import shutil
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

from .audio_codec import (
    decode_stream,
    ensure_ffmpeg_on_path,
    streamable_container,
)
from .ipc import (
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionSegment,
    TranscriptionWord,
    WorkerCommandError,
)

SAMPLE_RATE = 16_000
"""Whisper input sample rate in Hz."""

FALLBACK_TEMPERATURES = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
"""Temperatures tried in order when a request asks for temperature 0."""

FFMPEG_REQUIRED = (
    "decoding this audio format requires ffmpeg on PATH "
    "(install it with `brew install ffmpeg`), or upload WAV, MP3, or FLAC"
)

ISO_639_1_REPLACEMENTS = {"jw": "jv"}
"""Whisper language codes that differ from ISO 639-1."""

AudioReader = Callable[[bytes], np.ndarray]


ModelLoader = Callable[[str], Any]


def read_audio(data: bytes) -> np.ndarray:
    """Decode an uploaded audio file into 16 kHz mono float32 samples.

    WAV, MP3, and FLAC decode in-process with ``miniaudio``. Ogg and WebM are
    piped through ``ffmpeg``. M4A/MP4 and other containers also need
    ``ffmpeg``, which must seek in them, so ``mlx-audio`` keeps the upload in a
    temporary file until it is decoded.

    Args:
        data: Raw uploaded file bytes.

    Returns:
        A one-dimensional float32 array sampled at 16 kHz.

    Raises:
        ValueError: The bytes are not a decodable audio file, or decoding needs
            ``ffmpeg`` and it is not installed.
    """

    ensure_ffmpeg_on_path()
    demuxer = streamable_container(data)
    if demuxer is not None:
        if shutil.which("ffmpeg") is None:
            raise ValueError(FFMPEG_REQUIRED)
        return decode_stream(data, demuxer, SAMPLE_RATE)

    from miniaudio import MiniaudioError
    from mlx_audio.audio_io import read

    try:
        samples, _ = read(
            io.BytesIO(data),
            dtype="float32",
            sample_rate=SAMPLE_RATE,
            nchannels=1,
        )
    except (ValueError, RuntimeError, OSError, MiniaudioError) as exc:
        message = " ".join(str(exc).split())
        if "ffmpeg" in message.lower() and shutil.which("ffmpeg") is None:
            raise ValueError(FFMPEG_REQUIRED) from exc
        raise ValueError(f"unable to decode audio: {message}") from exc
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        raise ValueError("uploaded audio contains no samples")
    return samples


def load_whisper_model(
    model_ref: str,
    *,
    quantization: str = "none",
    vad: str = "auto",
    vad_loader: Callable[[], Any] | None = None,
) -> Any:
    """Load a Whisper checkpoint with ``mlx_audio.stt.load`` and accelerate it.

    Args:
        model_ref: Hugging Face repository id or local checkpoint path.
        quantization: Weight quantization mode applied at load (``none``,
            ``8bit``, or ``4bit``).
        vad: Long-audio voice-activity chunking mode (``auto`` or ``off``).
        vad_loader: Optional Silero VAD loader override.

    Returns:
        An accelerated :class:`FastWhisperModel` wrapping the loaded
        ``mlx-audio`` Whisper checkpoint.

    Raises:
        RuntimeError: The checkpoint is not a Whisper model.
        ValueError: ``quantization`` or ``vad`` is not supported.
    """

    if vad not in {"auto", "off"}:
        raise ValueError(f"unsupported transcription VAD mode {vad!r}; use auto or off")
    if quantization not in {"none", "8bit", "4bit"}:
        raise ValueError(
            f"unsupported transcription quantization {quantization!r}; "
            "use none, 8bit, or 4bit"
        )

    from mlx_audio.stt import load

    from .whisper_fast import FastWhisperModel, quantize_whisper
    from .whisper_vad import load_vad_model

    model = load(model_ref)
    if ".whisper." not in type(model).__module__:
        raise RuntimeError(
            f"transcription model {model_ref!r} loaded as "
            f"{type(model).__module__}.{type(model).__name__}; only Whisper "
            "checkpoints are supported"
        )
    quantize_whisper(model, quantization)
    return FastWhisperModel(
        model,
        vad_loader=(vad_loader or load_vad_model) if vad == "auto" else None,
    )


def _whisper_languages() -> tuple[dict[str, str], dict[str, str]]:
    from mlx_audio.stt.models.whisper.tokenizer import LANGUAGES, TO_LANGUAGE_CODE

    return LANGUAGES, TO_LANGUAGE_CODE


class WhisperTranscriptionEngine:
    """Lazily loaded Whisper model that serves transcription requests.

    Args:
        model_ref: Hugging Face repository id or local checkpoint path.
        loader: Loads the model; defaults to :func:`load_whisper_model`.
        audio_reader: Decodes uploads; defaults to :func:`read_audio`.
        languages: ``(code -> name, name -> code)`` tables; default to
            Whisper's tokenizer tables.
    """

    def __init__(
        self,
        model_ref: str,
        *,
        loader: ModelLoader | None = None,
        audio_reader: AudioReader | None = None,
        languages: tuple[dict[str, str], dict[str, str]] | None = None,
        quantization: str = "none",
        vad: str = "auto",
    ) -> None:
        self.model_ref = model_ref
        self._loader = loader or (
            lambda ref: load_whisper_model(ref, quantization=quantization, vad=vad)
        )
        self._audio_reader = audio_reader or read_audio
        self._languages = languages
        self.quantization = quantization
        self.vad = vad
        self._model: Any | None = None

    def _ensure_model(self) -> Any:
        if self._model is None:
            self._model = self._loader(self.model_ref)
        return self._model

    def _language_tables(self) -> tuple[dict[str, str], dict[str, str]]:
        if self._languages is None:
            self._languages = _whisper_languages()
        return self._languages

    def _language_code(self, language: str | None) -> str | None:
        if language is None:
            return None
        names, codes = self._language_tables()
        normalized = language.strip().lower()
        if normalized in names:
            return normalized
        if normalized in codes:
            return codes[normalized]
        raise ValueError(f"unsupported language {language!r} for Whisper")

    def transcribe(self, request: TranscriptionRequest) -> TranscriptionResponse:
        """Run one transcription or translation to completion.

        Args:
            request: The decoded gateway request.

        Returns:
            The transcription result with segment and optional word timings.

        Raises:
            ValueError: The request is invalid (bad base64, undecodable audio,
                unsupported language).
        """

        language = self._language_code(request.language)
        try:
            data = base64.b64decode(request.audio_base64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("audio_base64 is not valid base64") from exc
        if not data:
            raise ValueError("uploaded audio file is empty")

        decode_started = time.perf_counter()
        samples = self._audio_reader(data)
        audio_decode_latency_ms = _elapsed_ms(decode_started)

        model = self._ensure_model()
        inference_started = time.perf_counter()
        output = model.generate(
            samples,
            task=request.task,
            language=language,
            initial_prompt=request.prompt,
            temperature=(
                FALLBACK_TEMPERATURES
                if request.temperature <= 0.0
                else float(request.temperature)
            ),
            word_timestamps=request.word_timestamps,
            verbose=None,
        )
        inference_latency_ms = _elapsed_ms(inference_started)

        raw_segments = list(getattr(output, "segments", None) or [])
        segments = tuple(
            TranscriptionSegment(
                id=index,
                seek=int(segment.get("seek", 0)),
                start=_finite(segment.get("start", 0.0)),
                end=_finite(segment.get("end", 0.0)),
                text=str(segment.get("text", "")),
                tokens=tuple(int(token) for token in segment.get("tokens", [])),
                temperature=_finite(segment.get("temperature", 0.0)),
                avg_logprob=_finite(segment.get("avg_logprob", 0.0)),
                compression_ratio=_finite(segment.get("compression_ratio", 0.0)),
                no_speech_prob=_finite(segment.get("no_speech_prob", 0.0)),
            )
            for index, segment in enumerate(raw_segments)
        )
        words = tuple(
            TranscriptionWord(
                word=str(word.get("word", "")),
                start=_finite(word.get("start", 0.0)),
                end=_finite(word.get("end", 0.0)),
            )
            for segment in raw_segments
            for word in segment.get("words", None) or []
        )
        names, codes = self._language_tables()
        detected = str(getattr(output, "language", None) or language or "en")
        return TranscriptionResponse(
            request_id=request.request_id,
            model=request.model,
            task=request.task,
            text=str(getattr(output, "text", "")),
            language=names.get(detected, detected),
            language_code=_iso_639_1(codes.get(detected, detected)),
            duration=round(samples.size / SAMPLE_RATE, 3),
            segments=segments,
            words=words if request.word_timestamps else (),
            audio_decode_latency_ms=audio_decode_latency_ms,
            inference_latency_ms=inference_latency_ms,
        )


class TranscriptionService:
    """Routes transcription commands to the configured Whisper model.

    The engine is created on the first request, normally the gateway's
    startup warmup, so a worker without a transcription model never imports
    ``mlx-audio``.

    Args:
        model_ref: Configured transcription model, or ``None`` when audio
            endpoints are disabled.
        engine_factory: Builds the engine; defaults to
            :class:`WhisperTranscriptionEngine`.
    """

    def __init__(
        self,
        model_ref: str | None,
        *,
        engine_factory: Callable[[str], Any] | None = None,
        quantization: str = "none",
        vad: str = "auto",
    ) -> None:
        self.model_ref = model_ref
        if engine_factory is not None:
            self._engine_factory = engine_factory
        elif quantization == "none" and vad == "auto":
            self._engine_factory = lambda ref: WhisperTranscriptionEngine(ref)
        else:
            self._engine_factory = lambda ref: WhisperTranscriptionEngine(
                ref, quantization=quantization, vad=vad
            )
        self._engine: Any | None = None

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        model_ref: str | None = None,
        engine_factory: Callable[[str], Any] | None = None,
    ) -> TranscriptionService:
        """Build a service from worker configuration attributes."""

        resolved_model = (
            model_ref
            if model_ref is not None
            else getattr(config, "transcription_model", None)
        )
        return cls(
            resolved_model,
            engine_factory=engine_factory,
            quantization=getattr(config, "transcription_quantization", "none"),
            vad=getattr(config, "transcription_vad", "auto"),
        )

    def handle(
        self, request: TranscriptionRequest
    ) -> TranscriptionResponse | WorkerCommandError:
        """Serve one request and return the event to send to the gateway.

        Args:
            request: The decoded gateway request.

        Returns:
            The transcription result, or an ``INVALID_REQUEST`` error for bad
            input and a ``WORKER_ERROR`` error for model failures.
        """

        if self.model_ref is None or request.model != self.model_ref:
            served = self.model_ref or "<none>"
            return WorkerCommandError(
                code="INVALID_REQUEST",
                request_id=request.request_id,
                message=(
                    f"model '{request.model}' is not served by this worker "
                    f"(serves transcription='{served}')"
                ),
            )
        try:
            if self._engine is None:
                self._engine = self._engine_factory(self.model_ref)
            return self._engine.transcribe(request)
        except ValueError as exc:
            code = "INVALID_REQUEST"
            message = str(exc)
        except Exception as exc:
            code = "WORKER_ERROR"
            message = f"transcription failed: {exc}"
        return WorkerCommandError(
            code=code, request_id=request.request_id, message=message
        )


def _iso_639_1(whisper_code: str) -> str:
    return ISO_639_1_REPLACEMENTS.get(whisper_code, whisper_code)


def _finite(value: Any) -> float:
    """Convert a segment statistic to a float that JSON can carry.

    ``json.dumps`` writes NaN and infinity as bare ``NaN``/``Infinity`` tokens,
    which the gateway rejects. The decoder reports a NaN ``no_speech_prob``
    when the checkpoint has no no-speech token or no tokens were decoded.

    Args:
        value: A number from a decoded segment or word.

    Returns:
        The value; NaN becomes 0.0 and infinities become the largest finite
        float with the same sign.
    """

    number = float(value)
    if math.isnan(number):
        return 0.0
    if math.isinf(number):
        return math.copysign(sys.float_info.max, number)
    return number


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
