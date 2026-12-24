"""Tests for the Supertonic engine and networks, without a checkpoint."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.utils import tree_flatten

from mlx_worker.speech import (
    SpeechCancelledError,
    SpeechInputError,
    load_speech_engine,
)
from mlx_worker.supertonic.engine import (
    MIN_CHUNK_SECONDS,
    PAUSE_SECONDS,
    SAMPLE_RATE,
    SupertonicEngine,
    VoiceStyle,
)
from mlx_worker.supertonic.network import (
    LATENT_CHANNELS,
    SAMPLES_PER_LATENT,
    Denoiser,
    DurationPredictor,
    RelativeAttention,
    TextEncoder,
    Vocoder,
    convert_weights,
)
from mlx_worker.supertonic.text import LANGUAGE_PACING, CharacterTokenizer


class FakeNetworks:
    """Speaks a constant tone for one second per chunk."""

    def __init__(self, seconds: float = 1.0) -> None:
        self.seconds = seconds
        self.texts: list[str] = []

    def predict_seconds(self, text_ids: mx.array, duration_style: mx.array) -> float:
        """Record the text and return the fixed duration."""

        self.texts.append("".join(map(chr, text_ids[0].tolist())))
        return self.seconds

    def speak(
        self, text_ids: mx.array, style: mx.array, noise: mx.array, steps: int
    ) -> mx.array:
        """Return a constant signal as long as the noise."""

        assert noise.shape[::2] == (1, LATENT_CHANNELS)
        return mx.full((noise.shape[1] * SAMPLES_PER_LATENT,), 0.5)


def _engine(networks: FakeNetworks) -> SupertonicEngine:
    style = VoiceStyle(speech=mx.zeros((1, 50, 256)), duration=mx.zeros((1, 8, 16)))
    known = [code if code < 0x2600 else -1 for code in range(0x10000)]
    return SupertonicEngine(networks, CharacterTokenizer(known), {"F1": style})


def _never() -> bool:
    return False


def test_speaks_paragraphs_with_a_pause_between_them() -> None:
    networks = FakeNetworks(seconds=1.05)

    samples = _engine(networks).synthesize(
        "Hello.\n\nBye.", voice="F1", language="en", should_cancel=_never
    )

    pause = int(PAUSE_SECONDS * SAMPLE_RATE)
    assert networks.texts == ["<en>Hello.</en>", "<en>Bye.</en>"]
    assert samples.shape == (2 * SAMPLE_RATE + pause,)
    assert not samples[SAMPLE_RATE : SAMPLE_RATE + pause].any()
    assert samples.dtype == np.float32


def test_vietnamese_is_faster_and_spells_numbers() -> None:
    networks = FakeNetworks(seconds=LANGUAGE_PACING["vi"].speed)

    samples = _engine(networks).synthesize(
        "Có 3 đơn.", voice="F1", language="vi", should_cancel=_never
    )

    assert samples.shape == (SAMPLE_RATE,)
    assert "3" not in networks.texts[0]


def test_unknown_language_is_guessed_from_the_letters() -> None:
    networks = FakeNetworks()

    _engine(networks).synthesize(
        "Cảm ơn.", voice="F1", language=None, should_cancel=_never
    )

    assert networks.texts[0].startswith("<vi>")


def test_very_short_predictions_are_lengthened() -> None:
    samples = _engine(FakeNetworks(seconds=0.01)).synthesize(
        "Ok.", voice="F1", language="en", should_cancel=_never
    )

    assert samples.shape == (int(MIN_CHUNK_SECONDS * SAMPLE_RATE),)


def test_text_without_speakable_characters_is_rejected() -> None:
    with pytest.raises(SpeechInputError):
        _engine(FakeNetworks()).synthesize(
            "🎉🎉", voice="F1", language=None, should_cancel=_never
        )


def test_cancellation_stops_between_chunks() -> None:
    networks = FakeNetworks()
    answers = iter([False, True])

    with pytest.raises(SpeechCancelledError):
        _engine(networks).synthesize(
            "One.\n\nTwo.\n\nThree.",
            voice="F1",
            language="en",
            should_cancel=lambda: next(answers),
        )

    assert len(networks.texts) == 1


def test_networks_connect_with_matching_shapes() -> None:
    text_ids = mx.array([[1, 2, 3, 4, 5, 6, 7]])
    style = mx.zeros((1, 50, 256))
    encoder = TextEncoder()

    seconds = DurationPredictor()(text_ids, mx.zeros((1, 8, 16)))
    text = encoder(text_ids, style)
    latent = Denoiser()(
        mx.zeros((1, 3, LATENT_CHANNELS)), text, encoder.style_key, style, 2
    )
    audio = Vocoder()(latent)

    assert seconds.shape == ()
    assert text.shape == (1, 7, 256)
    assert latent.shape == (1, 3, LATENT_CHANNELS)
    assert audio.shape == (3 * SAMPLES_PER_LATENT,)


def test_relative_attention_values_follow_nearby_offsets() -> None:
    attention = RelativeAttention(2, 1)
    identity = mx.eye(2)
    zero = mx.zeros((2, 2))
    offsets = mx.arange(9).astype(mx.float32)
    attention.update(
        {
            "conv_q": {"weight": zero, "bias": mx.zeros(2)},
            "conv_k": {"weight": zero, "bias": mx.zeros(2)},
            "conv_v": {"weight": zero, "bias": mx.zeros(2)},
            "conv_o": {"weight": identity, "bias": mx.zeros(2)},
            "emb_rel_v": mx.stack([offsets, offsets], axis=-1)[None],
        }
    )

    attended = attention(mx.zeros((1, 6, 2)))[0, :, 0]

    first = (4 + 5 + 6 + 7 + 8) / 6
    last = (0 + 1 + 2 + 3 + 4) / 6
    assert attended[0].item() == pytest.approx(first)
    assert attended[5].item() == pytest.approx(last)


def test_checkpoint_names_map_to_parameters() -> None:
    matrix, pointwise = mx.zeros((4, 4)), mx.zeros((4, 1, 4))
    names = {
        "tts.ttl.text_encoder.text_embedder.char_embedder.weight": matrix,
        "tts.ttl.text_encoder.convnext.convnext.0.norm.norm.weight": matrix,
        "tts.ttl.text_encoder.attn_encoder.attn_layers.0.conv_q.weight": pointwise,
        "tts.ttl.text_encoder.attn_encoder.norm_layers_1.0.norm.bias": matrix,
        "tts.ttl.speech_prompted_text_encoder.attention1.W_key.linear.weight": matrix,
        "tts.ttl.speech_prompted_text_encoder.norm.norm.weight": matrix,
        "tts.ttl.style_encoder.style_token_layer.style_key": matrix,
    }

    converted = dict(convert_weights(names))

    assert converted.keys() <= dict(tree_flatten(TextEncoder().parameters())).keys()
    assert converted["text_encoder.attn_layers.0.conv_q.weight"].shape == (4, 4)


def test_position_table_is_not_a_parameter() -> None:
    converted = dict(
        convert_weights(
            {
                "vector_field.main_blocks.3.attn.theta": mx.zeros((1, 1, 32)),
                "vector_field.main_blocks.3.attn.increments": mx.zeros((1, 9, 1)),
            }
        )
    )

    assert list(converted) == ["vector_field.theta"]


def test_engine_loader_rejects_other_checkpoints(tmp_path: Path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "llama"}))

    with pytest.raises(RuntimeError, match="no text-to-speech engine"):
        load_speech_engine(str(tmp_path))
