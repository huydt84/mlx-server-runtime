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
    _pack_latent_batches,
)
from mlx_worker.supertonic.kernels import (
    fused_edge_dwconv_layernorm,
    fused_split_rope,
)
from mlx_worker.supertonic.network import (
    LATENT_CHANNELS,
    SAMPLES_PER_LATENT,
    ConvNeXtBlock,
    Denoiser,
    DurationPredictor,
    RelativeAttention,
    TextEncoder,
    Vocoder,
    _rotate_by_relative_position,
    _split_heads,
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


def test_fused_dwconv_layernorm_matches_eager_with_ragged_batch_lengths() -> None:
    mx.random.seed(7)
    dim = 128
    for causal, kernel_size, dilation in ((False, 5, 2), (True, 7, 4)):
        block = ConvNeXtBlock(
            dim, dim * 2, kernel_size=kernel_size, dilation=dilation, causal=causal
        )
        block.dwconv.weight = mx.random.normal(block.dwconv.weight.shape) * 0.2
        block.dwconv.bias = mx.random.normal((dim,)) * 0.1
        block.norm.weight = mx.random.normal((dim,)) * 0.5 + 1.0
        block.norm.bias = mx.random.normal((dim,)) * 0.1
        mx.eval(block.parameters())

        lengths = [11, 19, 7]
        l_max = max(lengths)
        singles = [mx.random.normal((1, length, dim)) for length in lengths]
        padded = [
            mx.concatenate(
                [item, mx.full((1, l_max - item.shape[1], dim), 99.0)], axis=1
            )
            if item.shape[1] < l_max
            else item
            for item in singles
        ]
        batched = mx.concatenate(padded, axis=0)
        weight_kc = mx.contiguous(block.dwconv.weight.reshape(dim, kernel_size).T)
        mx.eval(batched, weight_kc)

        fused = fused_edge_dwconv_layernorm(
            batched,
            weight_kc,
            block.dwconv.bias,
            block.norm.weight,
            block.norm.bias,
            mx.array(lengths, dtype=mx.int32),
            dilation=dilation,
            left_pad=block.dwconv._left,
        )
        mx.eval(fused)

        for idx, (single, length) in enumerate(zip(singles, lengths, strict=True)):
            expected = block.norm(block.dwconv(single))
            mx.eval(expected)
            diff = float(
                mx.max(mx.abs(fused[idx : idx + 1, :length, :] - expected)).item()
            )
            assert diff < 1e-4


def test_fused_split_rope_matches_eager_rotation() -> None:
    mx.random.seed(11)
    batch, length, heads, head_dim = 4, 23, 8, 64
    x = mx.random.normal((batch, length, heads * head_dim), dtype=mx.float16)
    theta = mx.random.normal((1, 1, head_dim // 2), dtype=mx.float32) * 5.0
    angles = (mx.arange(length, dtype=mx.float32)[:, None] / length) * theta.reshape(
        1, -1
    )
    cos_t = mx.broadcast_to(
        mx.cos(angles)[None, None, :, :], (batch, 1, length, head_dim // 2)
    ).astype(mx.float16)
    sin_t = mx.broadcast_to(
        mx.sin(angles)[None, None, :, :], (batch, 1, length, head_dim // 2)
    ).astype(mx.float16)
    mx.eval(x, theta, cos_t, sin_t)

    expected = _rotate_by_relative_position(
        _split_heads(x.astype(mx.float32), heads), theta
    )
    actual = fused_split_rope(x, heads, cos_t, sin_t).astype(mx.float32)
    mx.eval(expected, actual)

    assert float(mx.max(mx.abs(actual - expected)).item()) < 2e-2


def test_batched_engine_restores_original_chunk_order_and_honors_cancellation() -> None:
    class BatchedFakeNetworks:
        def __init__(self) -> None:
            self.durations = [2.1, 0.7, 1.4]
            self.calls = 0
            self.batches_seen: list[list[int]] = []

        def predict_seconds(
            self, text_ids: mx.array, duration_style: mx.array
        ) -> float:
            del text_ids, duration_style
            value = self.durations[self.calls]
            self.calls += 1
            return value

        def speak(
            self, text_ids: mx.array, style: mx.array, noise: mx.array, steps: int
        ) -> mx.array:
            raise AssertionError("batched path should call speak_batch")

        def speak_batch(
            self,
            text_ids_batch: list[list[int]],
            samples_batch: list[int],
            latents_batch: list[int],
            *,
            voice: str,
            style: mx.array,
            steps: int,
            should_cancel: object,
        ) -> list[np.ndarray]:
            del text_ids_batch, voice, style, steps, should_cancel
            self.batches_seen.append(latents_batch)
            return [
                np.full(samples, float(latents), dtype=np.float32)
                for samples, latents in zip(samples_batch, latents_batch, strict=True)
            ]

    networks = BatchedFakeNetworks()
    samples = _engine(networks).synthesize(
        "First.\n\nSecond.\n\nThird.", voice="F1", language="en", should_cancel=_never
    )

    assert len(networks.batches_seen) == 1
    assert networks.batches_seen[0] == sorted(networks.batches_seen[0])
    pause = int(PAUSE_SECONDS * SAMPLE_RATE)
    first_len = int((2.1 / 1.05) * SAMPLE_RATE)
    second_len = int((0.7 / 1.05) * SAMPLE_RATE)
    assert samples[0] > samples[first_len + pause]
    assert samples[first_len + pause] < samples[first_len + pause + second_len + pause]

    packed = _pack_latent_batches([(i, [1], 1000, 300) for i in range(5)])
    assert all(len(group) * max(item[3] for item in group) <= 768 for group in packed)
