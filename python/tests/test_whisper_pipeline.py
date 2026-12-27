"""Tests for FastWhisperModel batched decoding, Silero VAD chunking, and quantization."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker import whisper_fast
from mlx_worker.config import WorkerConfig, load_config
from mlx_worker.ipc import (
    BenchmarkResetState,
    decode_event,
)
from mlx_worker.standalone import serve_requests
from mlx_worker.transcription import (
    TranscriptionService,
    WhisperTranscriptionEngine,
    load_whisper_model,
)
from mlx_worker.whisper_fast import (
    FastWhisperModel,
    _EncodedWindow,
    quantize_whisper,
)
from mlx_worker.whisper_vad import SpeechChunk, merge_speech_spans, speech_probabilities

N_VOCAB = 51866
SOT = 50258
EOT = 50257
TRANSLATE = 50359
TRANSCRIBE = 50360
SOT_LM = 50361
SOT_PREV = 50362
NO_SPEECH = 50363
NO_TIMESTAMPS = 50364
TIMESTAMP_BEGIN = 50365
ENGLISH = 50259


class FakeTokenizer:
    """Minimal Whisper tokenizer double shared by reference and fast decoders."""

    sot = SOT
    eot = EOT
    translate = TRANSLATE
    transcribe = TRANSCRIBE
    sot_lm = SOT_LM
    sot_prev = SOT_PREV
    no_speech = NO_SPEECH
    no_timestamps = NO_TIMESTAMPS
    timestamp_begin = TIMESTAMP_BEGIN
    language = "en"
    language_token = ENGLISH
    sot_sequence = (SOT, ENGLISH, TRANSCRIBE)
    sot_sequence_including_notimestamps = (SOT, ENGLISH, TRANSCRIBE, NO_TIMESTAMPS)
    non_speech_tokens = (5, 6, 7)
    all_language_tokens = (ENGLISH, ENGLISH + 1, ENGLISH + 2)
    all_language_codes = ("en", "zh", "de")

    def encode(self, text: str) -> list[int]:
        return [220] if text == " " else [ord(char) % 200 + 300 for char in text]

    def decode(self, tokens: list[int]) -> str:
        return " ".join(str(token) for token in tokens if token < TIMESTAMP_BEGIN)


class UpstreamTimestampRules:
    """OpenAI Whisper's ``ApplyTimestampRules``, ported to NumPy."""

    def __init__(
        self, tokenizer: Any, sample_begin: int, max_initial_timestamp_index: int
    ) -> None:
        self.tokenizer = tokenizer
        self.sample_begin = sample_begin
        self.max_initial_timestamp_index = max_initial_timestamp_index

    def apply(self, logits: mx.array, tokens: mx.array) -> mx.array:
        tok = self.tokenizer
        begin = tok.timestamp_begin
        out = np.array(logits.astype(mx.float32))
        out[:, tok.no_timestamps] = -np.inf
        for k, row in enumerate(np.array(tokens).tolist()):
            seq = row[self.sample_begin :]
            last = len(seq) >= 1 and seq[-1] >= begin
            penultimate = len(seq) < 2 or seq[-2] >= begin
            if last:
                if penultimate:
                    out[k, begin:] = -np.inf
                else:
                    out[k, : tok.eot] = -np.inf
            timestamps = [token for token in seq if token >= begin]
            if timestamps:
                bound = (
                    timestamps[-1] if last and not penultimate else timestamps[-1] + 1
                )
                out[k, begin:bound] = -np.inf
        if tokens.shape[1] == self.sample_begin:
            out[:, :begin] = -np.inf
            out[:, begin + self.max_initial_timestamp_index + 1 :] = -np.inf
        masked = mx.array(out)
        logprobs = masked - mx.logsumexp(masked, axis=-1, keepdims=True)
        timestamp = mx.logsumexp(logprobs[:, begin:], axis=-1)
        best_text = mx.max(logprobs[:, :begin], axis=-1)
        force = np.array(timestamp > best_text)
        out[force, :begin] = -np.inf
        return mx.array(out)


@pytest.fixture(scope="module")
def tiny_model() -> Any:
    from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions

    mx.random.seed(7)
    dims = ModelDimensions(
        n_mels=80,
        n_audio_ctx=1500,
        n_audio_state=64,
        n_audio_head=2,
        n_audio_layer=1,
        n_vocab=N_VOCAB,
        n_text_ctx=448,
        n_text_state=64,
        n_text_head=2,
        n_text_layer=2,
    )
    model = Model(dims, dtype=mx.float32)
    model.decoder.positional_embedding = mx.random.normal((448, 64)) * 0.1
    tokenizer = FakeTokenizer()
    model.get_tokenizer = lambda language=None, task="transcribe": tokenizer
    mx.eval(model.parameters())
    return model


def _mel(seed: int) -> mx.array:
    return mx.random.normal((3000, 80), key=mx.random.key(seed))


def _reference(model: Any, mel: mx.array, prompt: list[int]) -> Any:
    from mlx_audio.stt.models.whisper import decoding
    from mlx_audio.stt.models.whisper.decoding import DecodingOptions, decode

    original = decoding.ApplyTimestampRules
    decoding.ApplyTimestampRules = UpstreamTimestampRules
    try:
        return decode(
            model,
            mel,
            DecodingOptions(language="en", temperature=0.0, prompt=prompt, fp16=False),
        )
    finally:
        decoding.ApplyTimestampRules = original


@pytest.mark.parametrize("prompt", [[], [400, 401, 402]])
def test_fast_whisper_single_decode_matches_mlx_audio_reference(
    tiny_model: Any, prompt: list[int]
) -> None:
    fast = FastWhisperModel(tiny_model)
    mel = _mel(1)
    expected = _reference(tiny_model, mel, prompt)
    window = fast.encode_window(mel)
    rules = fast._get_rule_cache("en", "transcribe", "-1", 1.0)
    result = fast._decode_window(
        window,
        rules,
        language="en",
        temperature=0.0,
        prompt=prompt,
        without_timestamps=False,
        repetition_penalty=None,
        sample_len=None,
    )

    assert result.tokens == expected.tokens
    assert result.text == expected.text
    assert math.isfinite(result.avg_logprob)
    assert result.avg_logprob == pytest.approx(expected.avg_logprob, rel=1e-4)
    assert result.no_speech_prob == pytest.approx(expected.no_speech_prob, rel=1e-4)
    assert result.compression_ratio == pytest.approx(expected.compression_ratio)


def test_fast_whisper_batched_encoder_matches_mlx_audio_encoder(
    tiny_model: Any,
) -> None:
    mel = mx.stack([_mel(2), _mel(3)])
    expected = tiny_model.encoder(mel)
    actual = FastWhisperModel(tiny_model).encode_window(mel).audio_features
    assert mx.allclose(actual, expected, atol=1e-4).item()


def test_fast_whisper_batched_decode_equals_single_window_decode(
    tiny_model: Any,
) -> None:
    fast = FastWhisperModel(tiny_model)
    mel = mx.stack([_mel(4), _mel(5), _mel(6)])
    window = fast.encode_window(mel)
    rules = fast._get_rule_cache("en", "transcribe", "-1", 1.0)
    batched = fast._decode_windows_batch(
        window,
        rules,
        language="en",
        temperature=0.0,
        prompt=None,
        without_timestamps=False,
        repetition_penalty=None,
        sample_len=None,
    )
    single = [
        fast._decode_window(
            window.slice(index),
            rules,
            language="en",
            temperature=0.0,
            prompt=None,
            without_timestamps=False,
            repetition_penalty=None,
            sample_len=None,
        )
        for index in range(3)
    ]
    assert [result.tokens for result in batched] == [result.tokens for result in single]
    assert [result.avg_logprob for result in batched] == pytest.approx(
        [result.avg_logprob for result in single], rel=1e-4
    )
    assert [result.no_speech_prob for result in batched] == pytest.approx(
        [result.no_speech_prob for result in single], rel=1e-4
    )


def test_fast_whisper_batched_sampling_returns_well_formed_results(
    tiny_model: Any,
) -> None:
    fast = FastWhisperModel(tiny_model)
    window = fast.encode_window(mx.stack([_mel(7), _mel(8)]))
    rules = fast._get_rule_cache("en", "transcribe", "-1", 1.0)
    results = fast._decode_windows_batch(
        window,
        rules,
        language="en",
        temperature=0.6,
        prompt=None,
        without_timestamps=False,
        repetition_penalty=None,
        sample_len=None,
    )
    assert len(results) == 2
    for result in results:
        assert result.temperature == 0.6
        assert EOT not in result.tokens
        assert len(result.tokens) <= tiny_model.dims.n_text_ctx // 2
        assert result.tokens and result.tokens[0] >= TIMESTAMP_BEGIN


def test_fast_whisper_quantized_batched_decode_runs(tiny_model: Any) -> None:
    from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions

    mx.random.seed(9)
    dims = ModelDimensions(80, 1500, 64, 2, 1, N_VOCAB, 448, 64, 2, 1)
    model = Model(dims, dtype=mx.float16)
    model.decoder.positional_embedding = mx.random.normal((448, 64)).astype(mx.float16)
    tokenizer = FakeTokenizer()
    model.get_tokenizer = lambda language=None, task="transcribe": tokenizer
    quantize_whisper(model, "8bit")
    mx.eval(model.parameters())

    fast = FastWhisperModel(model)
    assert fast._dense_encoder_layers is None
    assert fast._dense_decoder_layers is None
    window = fast.encode_window(mx.stack([_mel(10), _mel(11)]).astype(mx.float16))
    rules = fast._get_rule_cache("en", "transcribe", "-1", 1.0)
    batched = fast._decode_windows_batch(
        window,
        rules,
        language="en",
        temperature=0.0,
        prompt=None,
        without_timestamps=False,
        repetition_penalty=None,
        sample_len=16,
    )
    assert len(batched) == 2
    assert all(
        result.tokens and result.tokens[0] >= TIMESTAMP_BEGIN for result in batched
    )


def test_merge_speech_spans_merges_and_splits_within_limit() -> None:
    probabilities = np.ones(20_000, dtype=np.float32)
    probabilities[1500] = 0.0
    spans = [(0, 16_000), (32_000, 48_000), (100_000, 900_000)]
    chunks = merge_speech_spans(spans, probabilities, max_samples=480_000)

    assert chunks == [
        SpeechChunk(0, 820 * 512),
        SpeechChunk(820 * 512, 1500 * 512),
        SpeechChunk(1500 * 512, 900_000),
    ]
    assert all(chunk.end - chunk.start <= 480_000 for chunk in chunks)


def test_merge_speech_spans_starts_a_new_chunk_past_the_limit() -> None:
    probabilities = np.ones(4000, dtype=np.float32)
    chunks = merge_speech_spans(
        [(0, 100_000), (400_000, 600_000)], probabilities, max_samples=480_000
    )
    assert chunks == [SpeechChunk(0, 100_000), SpeechChunk(400_000, 600_000)]


def test_vad_probabilities_match_mlx_audio_frame_by_frame() -> None:
    from mlx_audio.vad.models.silero_vad.config import ModelConfig
    from mlx_audio.vad.models.silero_vad.silero_vad import Model

    mx.random.seed(11)
    model = Model(ModelConfig())
    mx.eval(model.parameters())
    audio = np.random.default_rng(5).normal(scale=0.1, size=16_000 + 300)
    expected = np.array(
        model.predict_proba(audio.astype(np.float32), sample_rate=16_000)
    )
    actual = speech_probabilities(model, audio.astype(np.float32))
    np.testing.assert_allclose(actual, expected.reshape(-1), rtol=1e-4, atol=1e-5)


def _ts(seconds: float) -> int:
    return TIMESTAMP_BEGIN + round(seconds / 0.02)


def _fake_encoded_window(batch_size: int) -> _EncodedWindow:
    return _EncodedWindow(
        audio_features=mx.zeros((batch_size, 1500, 4)),
        cross_k=(),
        cross_v=(),
    )


def _scripted_fast_model(
    results: list[list[int]],
    *,
    vad_model: Any = None,
    vad_loader: Any = None,
    batch_size: int = 2,
) -> tuple[FastWhisperModel, list[int], list[tuple[int, float]]]:
    encoded_sizes: list[int] = []
    decoded_calls: list[tuple[int, float]] = []
    pending_results = list(results)
    tokenizer = FakeTokenizer()
    model = SimpleNamespace(
        dims=SimpleNamespace(
            n_mels=80,
            n_audio_ctx=1500,
            n_audio_state=64,
            n_audio_head=2,
            n_text_ctx=448,
            n_text_state=64,
            n_text_head=2,
            n_vocab=N_VOCAB,
        ),
        dtype=mx.float32,
        is_multilingual=True,
        get_tokenizer=lambda language=None, task="transcribe": tokenizer,
    )
    fast = FastWhisperModel.__new__(FastWhisperModel)
    fast.model = model
    fast.dims = model.dims
    fast.dtype = mx.float32
    fast._vad_model = vad_model
    fast._vad_loader = vad_loader
    fast._vad_batch_size = batch_size
    fast._rule_cache = {}
    fast._lang_mask_cache = None

    def log_mel(audio: Any, padding: int = 480_000) -> mx.array:
        length = int(np.asarray(audio).size)
        frames = (length + padding) // 160
        return mx.zeros((frames, 80), dtype=mx.float32)

    def encode_window(mel_segment: mx.array) -> _EncodedWindow:
        batch = 1 if mel_segment.ndim == 2 else int(mel_segment.shape[0])
        encoded_sizes.append(batch)
        return _fake_encoded_window(batch)

    def decode_window(
        window: _EncodedWindow,
        rules: Any,
        *,
        language: str,
        temperature: float,
        **_kwargs: Any,
    ) -> Any:
        decoded_calls.append((1, temperature))
        tokens = pending_results.pop(0)
        return SimpleNamespace(
            audio_features=window.audio_features[0],
            language=language,
            tokens=tokens,
            text=rules.tokenizer.decode(tokens),
            avg_logprob=-0.2,
            no_speech_prob=0.01,
            temperature=temperature,
            compression_ratio=1.0,
        )

    def decode_windows_batch(
        window: _EncodedWindow,
        rules: Any,
        *,
        language: str,
        temperature: float,
        **_kwargs: Any,
    ) -> list[Any]:
        batch = int(window.audio_features.shape[0])
        decoded_calls.append((batch, temperature))
        rows = pending_results[:batch]
        del pending_results[:batch]
        return [
            SimpleNamespace(
                audio_features=window.audio_features[index],
                language=language,
                tokens=row,
                text=rules.tokenizer.decode(row),
                avg_logprob=-0.2,
                no_speech_prob=0.01,
                temperature=temperature,
                compression_ratio=1.0,
            )
            for index, row in enumerate(rows)
        ]

    fast.log_mel_spectrogram = log_mel  # type: ignore[method-assign]
    fast.encode_window = encode_window  # type: ignore[method-assign]
    fast._detect_language_from_window = lambda _window: "de"  # type: ignore[method-assign]
    fast._decode_window = decode_window  # type: ignore[method-assign]
    fast._decode_windows_batch = decode_windows_batch  # type: ignore[method-assign]
    fast._get_rule_cache = lambda *_args: SimpleNamespace(tokenizer=tokenizer)  # type: ignore[method-assign]
    return fast, encoded_sizes, decoded_calls


def test_short_audio_stays_sequential_and_never_loads_vad() -> None:
    vad_loads: list[str] = []
    fast, encoded, decoded = _scripted_fast_model(
        [[_ts(0), 400, 401, _ts(2.0)]],
        vad_loader=lambda: vad_loads.append("vad") or object(),
    )
    output = fast.generate(np.zeros(16_000 * 3, dtype=np.float32))

    assert vad_loads == []
    assert output.language == "de"
    assert encoded == [1]
    assert decoded == [(1, 0.0)]
    assert output.text == "400 401"
    assert output.segments[0]["start"] == 0.0
    assert output.segments[0]["end"] == pytest.approx(2.0)


def test_long_audio_without_vad_stays_sequential() -> None:
    fast, encoded, decoded = _scripted_fast_model(
        [[_ts(0), 400, _ts(29.0), _ts(29.0)], [_ts(0), 401, _ts(5.0)]]
    )
    output = fast.generate(np.zeros(16_000 * 40, dtype=np.float32), language="en")

    assert encoded == [1, 1]
    assert [size for size, _ in decoded] == [1, 1]
    assert output.text == "400 401"
    assert output.segments[1]["start"] == pytest.approx(29.0)


def test_long_audio_with_vad_decodes_chunks_in_batches(monkeypatch) -> None:
    chunks = [
        SpeechChunk(0, 16_000 * 10),
        SpeechChunk(16_000 * 20, 16_000 * 45),
        SpeechChunk(16_000 * 50, 16_000 * 58),
    ]
    monkeypatch.setattr(whisper_fast, "speech_chunks", lambda _model, _s: chunks)
    vad_loads: list[str] = []
    fast, encoded, decoded = _scripted_fast_model(
        [
            [_ts(0), 400, _ts(4.0), _ts(4.0), 401, _ts(9.0), _ts(9.0)],
            [_ts(0), 402, _ts(3.0), _ts(3.0), 403],
            [_ts(1.0), 404, _ts(2.0)],
        ],
        vad_loader=lambda: vad_loads.append("vad") or object(),
        batch_size=2,
    )
    output = fast.generate(np.zeros(16_000 * 60, dtype=np.float32))

    assert vad_loads == ["vad"]
    assert output.language == "de"
    assert encoded == [2, 1]
    assert [size for size, _ in decoded] == [2, 1]
    assert output.text == "400 401 402 403 404"
    starts = [segment["start"] for segment in output.segments]
    assert starts == pytest.approx([0.0, 4.0, 20.0, 23.0, 50.0])
    assert output.segments[3]["end"] == pytest.approx(45.0)
    assert [segment["id"] for segment in output.segments] == [0, 1, 2, 3, 4]


def test_fallback_retries_only_failing_windows() -> None:
    fast, _, _ = _scripted_fast_model([])
    calls: list[tuple[int, float]] = []

    def decode_batch(
        window: _EncodedWindow,
        rules: Any,
        *,
        language: str,
        temperature: float,
        **_kwargs: Any,
    ) -> list[Any]:
        batch = int(window.audio_features.shape[0])
        calls.append((batch, temperature))
        return [
            SimpleNamespace(
                audio_features=window.audio_features[index],
                language=language,
                tokens=[400],
                text="x",
                avg_logprob=-2.0 if temperature == 0.0 and index == 1 else -0.1,
                no_speech_prob=0.0,
                temperature=temperature,
                compression_ratio=1.0,
            )
            for index in range(batch)
        ]

    fast._decode_windows_batch = decode_batch  # type: ignore[method-assign]
    rules = SimpleNamespace(tokenizer=FakeTokenizer())
    results = fast._decode_batch_with_fallback(
        _fake_encoded_window(3),
        rules,
        language="en",
        temperatures=(0.0, 0.2, 0.4),
        prompt=None,
        without_timestamps=False,
        repetition_penalty=None,
        sample_len=None,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
    )
    assert calls == [(3, 0.0), (1, 0.2)]
    assert [result.temperature for result in results] == [0.0, 0.2, 0.0]


def test_quantize_whisper_rejects_unknown_modes(tiny_model: Any) -> None:
    quantize_whisper(tiny_model, "none")
    with pytest.raises(ValueError, match="quantization"):
        quantize_whisper(tiny_model, "2bit")


def test_quantize_whisper_converts_linear_and_embedding_layers() -> None:
    from mlx_audio.stt.models.whisper.whisper import Model, ModelDimensions

    dims = ModelDimensions(80, 1500, 64, 2, 1, N_VOCAB, 448, 64, 2, 1)
    model = Model(dims, dtype=mx.float16)
    quantize_whisper(model, "8bit")
    assert type(model.decoder.blocks[0].mlp1).__name__ == "QuantizedLinear"
    assert type(model.decoder.token_embedding).__name__ == "QuantizedEmbedding"
    assert type(model.encoder.conv1).__name__ == "Conv1d"


def test_load_whisper_model_validates_modes() -> None:
    with pytest.raises(ValueError, match="VAD"):
        load_whisper_model("whisper", vad="sometimes")
    with pytest.raises(ValueError, match="quantization"):
        load_whisper_model("whisper", quantization="2bit")


def test_config_and_service_forward_transcription_modes(monkeypatch) -> None:
    monkeypatch.setenv("MLX_RUNTIME_TRANSCRIPTION_MODEL", "whisper-large")
    monkeypatch.setenv("MLX_RUNTIME_TRANSCRIPTION_QUANTIZATION", "8bit")
    monkeypatch.setenv("MLX_RUNTIME_TRANSCRIPTION_VAD", "off")
    config = load_config()
    assert config.transcription_quantization == "8bit"
    assert config.transcription_vad == "off"

    service = TranscriptionService.from_config(config)
    engine = service._engine_factory("whisper-large")
    assert isinstance(engine, WhisperTranscriptionEngine)
    assert engine.quantization == "8bit"
    assert engine.vad == "off"

    monkeypatch.setenv("MLX_RUNTIME_TRANSCRIPTION_VAD", "never")
    with pytest.raises(ValueError, match="TRANSCRIPTION_VAD"):
        load_config()


def test_speech_worker_handles_benchmark_reset() -> None:
    import json
    import socket

    left, right = socket.socketpair()
    try:
        payload = (
            json.dumps(
                {
                    "type": "benchmark_reset",
                    "request_id": "reset-1",
                    "clear_cache": True,
                    "reset_counters": False,
                }
            ).encode()
            + b"\n"
        )
        right.sendall(payload)
        right.shutdown(socket.SHUT_WR)
        serve_requests(left, lambda _cmd, _cancel: None, "speech-to-text")  # type: ignore[arg-type]
        raw = right.recv(4096)
    finally:
        left.close()
        right.close()

    event = decode_event(raw)
    assert isinstance(event, BenchmarkResetState)
    assert event.request_id == "reset-1"
    assert event.scheduler_idle is True
    assert event.cache_state == {}


def test_from_config_allows_standalone_model_override() -> None:
    config = WorkerConfig(
        socket_path="/tmp/test.sock",
        model="whisper-standalone",
        transcription_quantization="4bit",
        transcription_vad="off",
    )
    service = TranscriptionService.from_config(config, model_ref=config.model)
    assert service.model_ref == "whisper-standalone"
    engine = service._engine_factory(config.model)
    assert engine.quantization == "4bit"
    assert engine.vad == "off"
