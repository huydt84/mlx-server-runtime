"""The four Supertonic 3 networks, for one utterance at a time.

Arrays are channels-last ``(batch, time, channels)``. No network takes a
padding mask, because every sequence in a batch has the same length.
"""

from __future__ import annotations

import re
from pathlib import Path

import mlx.core as mx
from mlx import nn

VOCAB_SIZE = 8322
STYLE_TOKENS = 50
STYLE_DIM = 256
TEXT_DIM = 256
LATENT_CHANNELS = 144
CODEC_CHANNELS = 24
FRAMES_PER_LATENT = 6
SAMPLES_PER_FRAME = 512
SAMPLES_PER_LATENT = FRAMES_PER_LATENT * SAMPLES_PER_FRAME
DURATION_STYLE_TOKENS = 8
DURATION_STYLE_DIM = 16

NORM_EPS = 1e-6
BATCH_NORM_EPS = 1e-5
RELATIVE_WINDOW = 4
CROSS_ATTENTION_SCALE = 1 / 16
CONDITIONAL_WEIGHT = 4.0
UNCONDITIONAL_WEIGHT = 3.0

KeysValues = tuple[mx.array, mx.array]


def _split_heads(x: mx.array, heads: int) -> mx.array:
    batch, length, units = x.shape
    return x.reshape(batch, length, heads, units // heads).transpose(0, 2, 1, 3)


def _merge_heads(x: mx.array) -> mx.array:
    batch, heads, length, head_dim = x.shape
    return x.transpose(0, 2, 1, 3).reshape(batch, length, heads * head_dim)


class EdgePaddedConv(nn.Conv1d):
    """A length-preserving convolution that repeats the edge frames."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        dilation: int = 1,
        groups: int = 1,
        causal: bool = False,
    ) -> None:
        super().__init__(
            in_channels, out_channels, kernel_size, dilation=dilation, groups=groups
        )
        context = dilation * (kernel_size - 1)
        self._left = context if causal else context // 2
        self._right = context - self._left

    def __call__(self, x: mx.array) -> mx.array:
        """Convolve ``x`` over time."""

        widths = [(0, 0), (self._left, self._right), (0, 0)]
        return super().__call__(mx.pad(x, widths, mode="edge"))


class ConvNeXtBlock(nn.Module):
    """Depthwise convolution and a pointwise MLP around a residual."""

    def __init__(
        self,
        dim: int,
        hidden: int,
        *,
        kernel_size: int = 5,
        dilation: int = 1,
        causal: bool = False,
    ) -> None:
        super().__init__()
        self.dwconv = EdgePaddedConv(
            dim, dim, kernel_size, dilation=dilation, groups=dim, causal=causal
        )
        self.norm = nn.LayerNorm(dim, eps=NORM_EPS)
        self.pwconv1 = nn.Linear(dim, hidden)
        self.pwconv2 = nn.Linear(hidden, dim)
        self.gamma = mx.zeros((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        """Transform ``x``, keeping its shape."""

        y = self.pwconv1(self.norm(self.dwconv(x)))
        return x + self.pwconv2(nn.gelu(y)) * self.gamma


class PReLU(nn.Module):
    """A leaky ReLU with one learned slope."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = mx.zeros((1,))

    def __call__(self, x: mx.array) -> mx.array:
        """Scale the negative part of ``x``."""

        return mx.maximum(x, 0) + self.weight * mx.minimum(x, 0)


class RelativeAttention(nn.Module):
    """Self-attention with learned embeddings for nearby offsets."""

    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self._heads = heads
        head_dim = dim // heads
        self.conv_q = nn.Linear(dim, dim)
        self.conv_k = nn.Linear(dim, dim)
        self.conv_v = nn.Linear(dim, dim)
        self.conv_o = nn.Linear(dim, dim)
        self.emb_rel_k = mx.zeros((1, 2 * RELATIVE_WINDOW + 1, head_dim))
        self.emb_rel_v = mx.zeros((1, 2 * RELATIVE_WINDOW + 1, head_dim))

    def __call__(self, x: mx.array) -> mx.array:
        """Attend over all positions of ``x``."""

        queries = _split_heads(self.conv_q(x), self._heads)
        keys = _split_heads(self.conv_k(x), self._heads)
        values = _split_heads(self.conv_v(x), self._heads)
        queries = queries * queries.shape[-1] ** -0.5

        positions = mx.arange(x.shape[1])
        offsets = positions[None, :] - positions[:, None]
        nearby = (mx.abs(offsets) <= RELATIVE_WINDOW)[..., None]
        index = mx.clip(offsets, -RELATIVE_WINDOW, RELATIVE_WINDOW) + RELATIVE_WINDOW
        relative_keys = self.emb_rel_k[0][index] * nearby
        relative_values = self.emb_rel_v[0][index] * nearby

        scores = queries @ keys.swapaxes(-1, -2)
        scores = scores + mx.einsum("bhqd,qkd->bhqk", queries, relative_keys)
        weights = mx.softmax(scores, axis=-1)
        attended = weights @ values
        attended = attended + mx.einsum("bhqk,qkd->bhqd", weights, relative_values)
        return self.conv_o(_merge_heads(attended))


class FeedForward(nn.Module):
    """A two-layer ReLU network."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.conv_1 = nn.Linear(dim, hidden)
        self.conv_2 = nn.Linear(hidden, dim)

    def __call__(self, x: mx.array) -> mx.array:
        """Transform each position of ``x``."""

        return self.conv_2(nn.relu(self.conv_1(x)))


class CharacterEncoder(nn.Module):
    """Character embeddings, ConvNeXt blocks and self-attention layers."""

    def __init__(
        self, dim: int, *, dilations: tuple[int, ...], heads: int, layers: int
    ) -> None:
        super().__init__()
        hidden = 4 * dim
        self.embedding = nn.Embedding(VOCAB_SIZE, dim)
        self.convnext = [ConvNeXtBlock(dim, hidden, dilation=d) for d in dilations]
        self.attn_layers = [RelativeAttention(dim, heads) for _ in range(layers)]
        self.norm_layers_1 = [nn.LayerNorm(dim, eps=NORM_EPS) for _ in range(layers)]
        self.ffn_layers = [FeedForward(dim, hidden) for _ in range(layers)]
        self.norm_layers_2 = [nn.LayerNorm(dim, eps=NORM_EPS) for _ in range(layers)]

    def encode(self, embedded: mx.array) -> mx.array:
        """Return contextual features of embedded characters."""

        local = embedded
        for block in self.convnext:
            local = block(local)
        x = local
        layers = zip(
            self.attn_layers,
            self.norm_layers_1,
            self.ffn_layers,
            self.norm_layers_2,
            strict=True,
        )
        for attention, attention_norm, feed_forward, feed_forward_norm in layers:
            x = attention_norm(x + attention(x))
            x = feed_forward_norm(x + feed_forward(x))
        return x + local


class SentenceEncoder(CharacterEncoder):
    """Summarizes a text in the slot of a learned leading token."""

    def __init__(self, dim: int) -> None:
        super().__init__(dim, dilations=(1,) * 6, heads=2, layers=2)
        self.sentence_token = mx.zeros((1, dim, 1))
        self.proj_out = nn.Linear(dim, dim, bias=False)

    def __call__(self, text_ids: mx.array) -> mx.array:
        """Return one vector for ``text_ids`` of shape ``(1, time)``."""

        token = self.sentence_token.swapaxes(1, 2)
        embedded = mx.concatenate([token, self.embedding(text_ids)], axis=1)
        return self.proj_out(self.encode(embedded)[:, 0])


class DurationHead(nn.Module):
    """Maps a sentence and a voice to a log duration."""

    def __init__(self, in_dim: int, hidden: int) -> None:
        super().__init__()
        self.layers = [nn.Linear(in_dim, hidden), nn.Linear(hidden, 1)]
        self.activation = PReLU()

    def __call__(self, x: mx.array) -> mx.array:
        """Return the log duration in seconds."""

        return self.layers[1](self.activation(self.layers[0](x)))


class DurationPredictor(nn.Module):
    """Predicts how long a voice takes to speak a text."""

    def __init__(self) -> None:
        super().__init__()
        dim = 64
        self.sentence_encoder = SentenceEncoder(dim)
        style_size = DURATION_STYLE_TOKENS * DURATION_STYLE_DIM
        self.predictor = DurationHead(dim + style_size, 128)

    def __call__(self, text_ids: mx.array, style: mx.array) -> mx.array:
        """Return the duration in seconds at normal speed.

        Args:
            text_ids: Characters of shape ``(1, time)``.
            style: Duration style of the voice, ``(1, 8, 16)``.
        """

        sentence = self.sentence_encoder(text_ids)
        features = mx.concatenate([sentence, style.reshape(1, -1)], axis=-1)
        return mx.exp(self.predictor(features)).reshape(())


class StyleAttention(nn.Module):
    """Two-head attention from a sequence to the voice style tokens."""

    HEADS = 2

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.W_query = nn.Linear(dim, STYLE_DIM)
        self.W_key = nn.Linear(STYLE_DIM, STYLE_DIM)
        self.W_value = nn.Linear(STYLE_DIM, STYLE_DIM)
        self.out_fc = nn.Linear(STYLE_DIM, dim)

    def project(self, style_keys: mx.array, style_values: mx.array) -> KeysValues:
        """Return the keys and values of a style, reusable across calls."""

        keys = mx.tanh(self.W_key(style_keys))
        values = self.W_value(style_values)
        return _split_heads(keys, self.HEADS), _split_heads(values, self.HEADS)

    def __call__(self, x: mx.array, style: KeysValues) -> mx.array:
        """Attend from ``x`` to projected style tokens."""

        queries = _split_heads(self.W_query(x), self.HEADS)
        attended = mx.fast.scaled_dot_product_attention(
            queries, *style, scale=CROSS_ATTENTION_SCALE
        )
        return self.out_fc(_merge_heads(attended))


class SpeechPromptedEncoder(nn.Module):
    """Adds the voice style to text features."""

    def __init__(self) -> None:
        super().__init__()
        self.attention1 = StyleAttention(TEXT_DIM)
        self.attention2 = StyleAttention(TEXT_DIM)
        self.norm = nn.LayerNorm(TEXT_DIM, eps=NORM_EPS)

    def __call__(
        self, text: mx.array, style_keys: mx.array, style: mx.array
    ) -> mx.array:
        """Return text features spoken in ``style``.

        Both attention layers add to the original text features.
        """

        first = self.attention1(text, self.attention1.project(style_keys, style))
        second = self.attention2(
            text + first, self.attention2.project(style_keys, style)
        )
        return self.norm(text + second)


class TextEncoder(nn.Module):
    """Encodes characters as features that condition the denoiser."""

    def __init__(self) -> None:
        super().__init__()
        self.text_encoder = CharacterEncoder(
            TEXT_DIM, dilations=(1, 1, 2, 2, 4, 4), heads=4, layers=4
        )
        self.speech_prompted_text_encoder = SpeechPromptedEncoder()
        self.style_key = mx.zeros((1, STYLE_TOKENS, STYLE_DIM))

    def __call__(self, text_ids: mx.array, style: mx.array) -> mx.array:
        """Return features of shape ``(1, time, 256)``.

        Args:
            text_ids: Characters of shape ``(1, time)``.
            style: Voice style of shape ``(1, 50, 256)``.
        """

        text = self.text_encoder.encode(self.text_encoder.embedding(text_ids))
        return self.speech_prompted_text_encoder(text, self.style_key, style)


class TextAttention(nn.Module):
    """Eight-head attention from the latent sequence to the text.

    Rotary positions are fractions of the sequence length, which aligns the
    start and end of the audio with the start and end of the text.
    """

    HEADS = 8

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.W_query = nn.Linear(dim, dim)
        self.W_key = nn.Linear(TEXT_DIM, dim)
        self.W_value = nn.Linear(TEXT_DIM, dim)
        self.out_fc = nn.Linear(dim, dim)

    def project(self, text: mx.array, theta: mx.array) -> KeysValues:
        """Return the keys and values of a text, reusable across calls."""

        keys = _split_heads(self.W_key(text), self.HEADS)
        values = _split_heads(self.W_value(text), self.HEADS)
        return _rotate_by_relative_position(keys, theta), values

    def __call__(self, x: mx.array, text: KeysValues, theta: mx.array) -> mx.array:
        """Attend from ``x`` to projected text features."""

        queries = _split_heads(self.W_query(x), self.HEADS)
        attended = mx.fast.scaled_dot_product_attention(
            _rotate_by_relative_position(queries, theta),
            *text,
            scale=CROSS_ATTENTION_SCALE,
        )
        return self.out_fc(_merge_heads(attended))


def _rotate_by_relative_position(x: mx.array, theta: mx.array) -> mx.array:
    length = x.shape[-2]
    angles = (mx.arange(length) / length)[:, None] * theta.reshape(1, -1)
    cos, sin = mx.cos(angles), mx.sin(angles)
    first, second = mx.split(x, 2, axis=-1)
    return mx.concatenate(
        [first * cos - second * sin, first * sin + second * cos], axis=-1
    )


class ConvNeXtStack(nn.Module):
    """ConvNeXt blocks of the denoiser."""

    def __init__(self, dim: int, dilations: tuple[int, ...]) -> None:
        super().__init__()
        self.convnext = [ConvNeXtBlock(dim, 4 * dim, dilation=d) for d in dilations]

    def __call__(self, x: mx.array) -> mx.array:
        """Transform ``x``, keeping its shape."""

        for block in self.convnext:
            x = block(x)
        return x


class TimeConditioning(nn.Module):
    """Adds the denoising time to every position."""

    def __init__(self, dim: int, time_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(time_dim, dim)

    def __call__(self, x: mx.array, time: mx.array) -> mx.array:
        """Return ``x`` shifted by the projected time embedding."""

        return x + self.linear(time)


class TextConditioning(nn.Module):
    """Attention to the text around a residual."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attn = TextAttention(dim)
        self.norm = nn.LayerNorm(dim, eps=NORM_EPS)

    def __call__(self, x: mx.array, text: KeysValues, theta: mx.array) -> mx.array:
        """Return ``x`` updated from the text."""

        return self.norm(x + self.attn(x, text, theta))


class StyleConditioning(nn.Module):
    """Attention to the voice style around a residual."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.attention = StyleAttention(dim)
        self.norm = nn.LayerNorm(dim, eps=NORM_EPS)

    def __call__(self, x: mx.array, style: KeysValues) -> mx.array:
        """Return ``x`` updated from the style."""

        return self.norm(x + self.attention(x, style))


class TimeEncoder(nn.Module):
    """Embeds the denoising time."""

    def __init__(self, time_dim: int) -> None:
        super().__init__()
        self._half = time_dim // 2
        self.mlp = [
            nn.Linear(time_dim, 4 * time_dim),
            nn.Mish(),
            nn.Linear(4 * time_dim, time_dim),
        ]

    def __call__(self, time: float) -> mx.array:
        """Return the embedding of a time in ``[0, 1)``."""

        exponents = mx.arange(self._half) / (self._half - 1)
        angles = 1000.0 * time * mx.power(10_000.0, -exponents)
        x = mx.concatenate([mx.sin(angles), mx.cos(angles)])
        for layer in self.mlp:
            x = layer(x)
        return x


class VectorField(nn.Module):
    """Predicts the direction from noise to speech latents."""

    CYCLES = 4

    def __init__(self) -> None:
        super().__init__()
        dim, time_dim = 512, 64
        self.proj_in = nn.Linear(LATENT_CHANNELS, dim, bias=False)
        self.main_blocks = [
            block
            for _ in range(self.CYCLES)
            for block in (
                ConvNeXtStack(dim, (1, 2, 4, 8)),
                TimeConditioning(dim, time_dim),
                ConvNeXtStack(dim, (1,)),
                TextConditioning(dim),
                ConvNeXtStack(dim, (1,)),
                StyleConditioning(dim),
            )
        ]
        self.last_convnext = ConvNeXtStack(dim, (1, 1, 1, 1))
        self.proj_out = nn.Linear(dim, LATENT_CHANNELS, bias=False)
        self.time_encoder = TimeEncoder(time_dim)
        self.theta = mx.zeros((1, 1, dim // TextAttention.HEADS // 2))

    def project_conditions(
        self, text: mx.array, style_keys: mx.array, style_values: mx.array
    ) -> list[KeysValues | None]:
        """Return the attention inputs of each block, constant over all steps."""

        conditions: list[KeysValues | None] = []
        for block in self.main_blocks:
            if isinstance(block, TextConditioning):
                conditions.append(block.attn.project(text, self.theta))
            elif isinstance(block, StyleConditioning):
                conditions.append(block.attention.project(style_keys, style_values))
            else:
                conditions.append(None)
        return conditions

    def __call__(
        self, latent: mx.array, time: float, conditions: list[KeysValues | None]
    ) -> mx.array:
        """Return the velocity of ``latent`` at ``time``."""

        time_embedding = self.time_encoder(time)
        x = self.proj_in(latent)
        for block, condition in zip(self.main_blocks, conditions, strict=True):
            if isinstance(block, TimeConditioning):
                x = block(x, time_embedding)
            elif isinstance(block, TextConditioning):
                x = block(x, condition, self.theta)
            elif isinstance(block, StyleConditioning):
                x = block(x, condition)
            else:
                x = block(x)
        return self.proj_out(self.last_convnext(x))


class UnconditionalTokens(nn.Module):
    """Learned stand-ins for a missing text and voice."""

    def __init__(self) -> None:
        super().__init__()
        self.text_special_token = mx.zeros((1, TEXT_DIM, 1))
        self.style_key_special_token = mx.zeros((1, STYLE_TOKENS, STYLE_DIM))
        self.style_value_special_token = mx.zeros((1, STYLE_TOKENS, STYLE_DIM))


class Denoiser(nn.Module):
    """Turns noise into speech latents with classifier-free guidance."""

    def __init__(self) -> None:
        super().__init__()
        self.vector_field = VectorField()
        self.uncond_masker = UnconditionalTokens()

    def __call__(
        self,
        noise: mx.array,
        text: mx.array,
        style_keys: mx.array,
        style: mx.array,
        steps: int,
    ) -> mx.array:
        """Return denoised latents.

        Args:
            noise: Gaussian noise of shape ``(1, time, 144)``.
            text: Output of :class:`TextEncoder`.
            style_keys: Shared style keys, :attr:`TextEncoder.style_key`.
            style: Voice style of shape ``(1, 50, 256)``.
            steps: Number of Euler steps.
        """

        absent = self.uncond_masker
        absent_text = mx.broadcast_to(
            absent.text_special_token.swapaxes(1, 2), text.shape
        )
        conditions = self.vector_field.project_conditions(
            mx.concatenate([text, absent_text]),
            mx.concatenate([style_keys, absent.style_key_special_token]),
            mx.concatenate([style, absent.style_value_special_token]),
        )
        latent = noise
        for step in range(steps):
            velocity = self.vector_field(
                mx.concatenate([latent, latent]), step / steps, conditions
            )
            conditional, unconditional = mx.split(velocity, 2)
            guided = (
                CONDITIONAL_WEIGHT * conditional - UNCONDITIONAL_WEIGHT * unconditional
            )
            latent = latent + guided / steps
            mx.eval(latent)
        return latent


class FrozenBatchNorm(nn.Module):
    """Batch normalization with the statistics of the training data."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.weight = mx.ones((dim,))
        self.bias = mx.zeros((dim,))
        self.running_mean = mx.zeros((dim,))
        self.running_var = mx.ones((dim,))

    def __call__(self, x: mx.array) -> mx.array:
        """Normalize each channel of ``x``."""

        scale = self.weight * mx.rsqrt(self.running_var + BATCH_NORM_EPS)
        return (x - self.running_mean) * scale + self.bias


class WaveformHead(nn.Module):
    """Maps each frame to its audio samples."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.layer1 = EdgePaddedConv(dim, 4 * dim, 3, causal=True)
        self.act = PReLU()
        self.layer2 = nn.Linear(4 * dim, SAMPLES_PER_FRAME, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        """Return ``(batch, frames, samples per frame)``."""

        return self.layer2(self.act(self.layer1(x)))


class WaveformDecoder(nn.Module):
    """Causal ConvNeXt decoder from codec frames to audio."""

    DILATIONS = (1, 2, 4, 1, 2, 4, 1, 1, 1, 1)

    def __init__(self) -> None:
        super().__init__()
        dim = 512
        self.embed = EdgePaddedConv(CODEC_CHANNELS, dim, 7, causal=True)
        self.convnext = [
            ConvNeXtBlock(dim, 4 * dim, kernel_size=7, dilation=d, causal=True)
            for d in self.DILATIONS
        ]
        self.final_norm = FrozenBatchNorm(dim)
        self.head = WaveformHead(dim)

    def __call__(self, frames: mx.array) -> mx.array:
        """Return the audio samples of ``frames`` in frame order."""

        x = self.embed(frames)
        for block in self.convnext:
            x = block(x)
        return self.head(self.final_norm(x)).reshape(-1)


class LatentScale(nn.Module):
    """The factor between denoiser latents and codec frames."""

    def __init__(self) -> None:
        super().__init__()
        self.scale = mx.array(1.0)


class Vocoder(nn.Module):
    """Decodes speech latents to a 44.1 kHz waveform."""

    def __init__(self) -> None:
        super().__init__()
        self.normalizer = LatentScale()
        self.latent_mean = mx.zeros((1, CODEC_CHANNELS, 1))
        self.latent_std = mx.ones((1, CODEC_CHANNELS, 1))
        self.decoder = WaveformDecoder()

    def __call__(self, latent: mx.array) -> mx.array:
        """Return mono samples for latents of shape ``(1, time, 144)``."""

        length = latent.shape[1]
        frames = (latent / self.normalizer.scale).reshape(
            1, length, CODEC_CHANNELS, FRAMES_PER_LATENT
        )
        frames = frames.swapaxes(2, 3).reshape(1, -1, CODEC_CHANNELS)
        std = self.latent_std.swapaxes(1, 2)
        mean = self.latent_mean.swapaxes(1, 2)
        return self.decoder(frames * std + mean)


class SupertonicNetworks:
    """The networks of one checkpoint, loaded from its safetensors files.

    Args:
        weights_dir: Directory with one safetensors file per network.

    Raises:
        ValueError: A tensor is missing, unexpected, or has another shape.
    """

    def __init__(self, weights_dir: Path) -> None:
        self._duration = DurationPredictor()
        self._text = TextEncoder()
        self._denoiser = Denoiser()
        self._vocoder = Vocoder()
        for name, network in (
            ("duration_predictor", self._duration),
            ("text_encoder", self._text),
            ("vector_estimator", self._denoiser),
            ("vocoder", self._vocoder),
        ):
            tensors = mx.load(str(weights_dir / f"{name}.safetensors"))
            network.load_weights(convert_weights(tensors), strict=True)
            mx.eval(network.parameters())

    def predict_seconds(self, text_ids: mx.array, duration_style: mx.array) -> float:
        """Return the duration of a text at normal speed."""

        return self._duration(text_ids, duration_style).item()

    def speak(
        self, text_ids: mx.array, style: mx.array, noise: mx.array, steps: int
    ) -> mx.array:
        """Return mono samples that speak ``text_ids`` in a voice.

        Args:
            text_ids: Characters of shape ``(1, time)``.
            style: Voice style of shape ``(1, 50, 256)``.
            noise: Gaussian noise; its length sets the audio length.
            steps: Number of denoising steps.
        """

        text = self._text(text_ids, style)
        latent = self._denoiser(noise, text, self._text.style_key, style, steps)
        return self._vocoder(latent)


_NAMESPACE = re.compile(r"^tts\.(?:dp|ttl|ae)\.")
_WRAPPER = re.compile(r"\.(?:linear|norm|net)(?=\.(?:weight|bias|running_\w+)$)")
_RENAMES = (
    ("text_embedder.char_embedder.", "embedding."),
    ("encoder.convnext.convnext.", "encoder.convnext."),
    ("attn_encoder.", ""),
    ("style_encoder.style_token_layer.style_key", "style_key"),
    ("main_blocks.3.attn.theta", "theta"),
)


def convert_weights(tensors: dict[str, mx.array]) -> list[tuple[str, mx.array]]:
    """Rename checkpoint tensors to the parameters of these networks.

    Args:
        tensors: Tensors of one safetensors file.

    Returns:
        Parameter names and values. Pointwise convolutions become matrices,
        and the table of position numbers is left out.
    """

    converted = []
    for name, tensor in tensors.items():
        if name.endswith(".attn.increments"):
            continue
        name = _WRAPPER.sub("", _NAMESPACE.sub("", name))
        for old, new in _RENAMES:
            name = name.replace(old, new)
        pointwise = tensor.ndim == 3 and tensor.shape[1] == 1
        if pointwise and name.endswith(".weight"):
            tensor = tensor.squeeze(1)
        converted.append((name, tensor))
    return converted
