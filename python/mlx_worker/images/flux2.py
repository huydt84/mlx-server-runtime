"""FLUX.2-klein transformer: two-stream blocks followed by one-stream blocks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
from mlx import nn

from .flow import grid_positions, rotary_table, timestep_features
from .kernels import rotate_heads
from .weights import Projection, load_component, read_component, renamer

HEADS = 24
HEAD_DIM = 128
WIDTH = HEADS * HEAD_DIM
FEED_FORWARD_WIDTH = 3 * WIDTH
LATENT_CHANNELS = 128
CAPTION_WIDTH = 7680
DOUBLE_LAYERS = 5
SINGLE_LAYERS = 20
ROPE_AXES = (32, 32, 32, 32)
ROPE_BASE = 2000.0
REFERENCE_FRAME_STEP = 10


@dataclass(frozen=True)
class Modulation:
    """Shift, scale, and gate of one sub-block, shared by all layers."""

    shift: mx.array
    scale: mx.array
    gate: mx.array


@dataclass(frozen=True)
class StepConditioning:
    """Everything the blocks derive from the timestep alone."""

    image: tuple[Modulation, Modulation]
    caption: tuple[Modulation, Modulation]
    joint: Modulation
    output_scale: mx.array
    output_shift: mx.array


def _heads(x: mx.array) -> mx.array:
    batch, tokens, _ = x.shape
    return x.reshape(batch, tokens, HEADS, HEAD_DIM)


def _attend(
    queries: mx.array, keys: mx.array, values: mx.array, rotary: mx.array
) -> mx.array:
    output = mx.fast.scaled_dot_product_attention(
        rotate_heads(queries, rotary),
        rotate_heads(keys, rotary),
        values.transpose(0, 2, 1, 3),
        scale=HEAD_DIM**-0.5,
    )
    batch, _, tokens, _ = output.shape
    return output.transpose(0, 2, 1, 3).reshape(batch, tokens, WIDTH)


@mx.compile
def _modulate(x: mx.array, scale: mx.array, shift: mx.array) -> mx.array:
    return (1 + scale) * x + shift


@mx.compile
def _add_gated(x: mx.array, gate: mx.array, update: mx.array) -> mx.array:
    return x + gate * update


@mx.compile
def _gated_silu(x: mx.array) -> mx.array:
    gate, value = mx.split(x, 2, axis=-1)
    return mx.sigmoid(gate) * gate * value


def _layer_norm(x: mx.array) -> mx.array:
    return mx.fast.layer_norm(x, None, None, 1e-6)


class _FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_in = Projection(WIDTH, 2 * FEED_FORWARD_WIDTH, bias=False)
        self.linear_out = Projection(FEED_FORWARD_WIDTH, WIDTH, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_out(_gated_silu(self.linear_in(x)))


class _JointAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        for name in ("to_q", "to_k", "to_v", "to_out"):
            self[name] = Projection(WIDTH, WIDTH, bias=False)
        for name in ("add_q_proj", "add_k_proj", "add_v_proj", "to_add_out"):
            self[name] = Projection(WIDTH, WIDTH, bias=False)
        for name in ("norm_q", "norm_k", "norm_added_q", "norm_added_k"):
            self[name] = nn.RMSNorm(HEAD_DIM, eps=1e-5)

    def __call__(
        self, image: mx.array, caption: mx.array, rotary: mx.array
    ) -> tuple[mx.array, mx.array]:
        queries = mx.concatenate(
            [
                self.norm_added_q(_heads(self.add_q_proj(caption))),
                self.norm_q(_heads(self.to_q(image))),
            ],
            axis=1,
        )
        keys = mx.concatenate(
            [
                self.norm_added_k(_heads(self.add_k_proj(caption))),
                self.norm_k(_heads(self.to_k(image))),
            ],
            axis=1,
        )
        values = mx.concatenate(
            [_heads(self.add_v_proj(caption)), _heads(self.to_v(image))], axis=1
        )
        output = _attend(queries, keys, values, rotary)
        captions = caption.shape[1]
        return self.to_out(output[:, captions:]), self.to_add_out(output[:, :captions])


class _DoubleBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _JointAttention()
        self.ff = _FeedForward()
        self.ff_context = _FeedForward()

    def __call__(
        self,
        image: mx.array,
        caption: mx.array,
        step: StepConditioning,
        rotary: mx.array,
    ) -> tuple[mx.array, mx.array]:
        (image_attention, image_mlp), (caption_attention, caption_mlp) = (
            step.image,
            step.caption,
        )
        image_update, caption_update = self.attn(
            _modulate(_layer_norm(image), image_attention.scale, image_attention.shift),
            _modulate(
                _layer_norm(caption), caption_attention.scale, caption_attention.shift
            ),
            rotary,
        )
        image = _add_gated(image, image_attention.gate, image_update)
        caption = _add_gated(caption, caption_attention.gate, caption_update)
        image = _add_gated(
            image,
            image_mlp.gate,
            self.ff(_modulate(_layer_norm(image), image_mlp.scale, image_mlp.shift)),
        )
        caption = _add_gated(
            caption,
            caption_mlp.gate,
            self.ff_context(
                _modulate(_layer_norm(caption), caption_mlp.scale, caption_mlp.shift)
            ),
        )
        return image, caption


class _ParallelAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_qkv_mlp_proj = Projection(
            WIDTH, 3 * WIDTH + 2 * FEED_FORWARD_WIDTH, bias=False
        )
        self.norm_q = nn.RMSNorm(HEAD_DIM, eps=1e-5)
        self.norm_k = nn.RMSNorm(HEAD_DIM, eps=1e-5)
        self.to_out = Projection(WIDTH + FEED_FORWARD_WIDTH, WIDTH, bias=False)

    def __call__(self, x: mx.array, rotary: mx.array) -> mx.array:
        queries, keys, values, feed_forward = mx.split(
            self.to_qkv_mlp_proj(x), [WIDTH, 2 * WIDTH, 3 * WIDTH], axis=-1
        )
        attended = _attend(
            self.norm_q(_heads(queries)),
            self.norm_k(_heads(keys)),
            _heads(values),
            rotary,
        )
        return self.to_out(
            mx.concatenate([attended, _gated_silu(feed_forward)], axis=-1)
        )


class _SingleBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn = _ParallelAttention()

    def __call__(
        self, x: mx.array, modulation: Modulation, rotary: mx.array
    ) -> mx.array:
        update = self.attn(
            _modulate(_layer_norm(x), modulation.scale, modulation.shift), rotary
        )
        return _add_gated(x, modulation.gate, update)


class _Projection(nn.Module):
    def __init__(self, sets: int) -> None:
        super().__init__()
        self.linear = Projection(WIDTH, 3 * sets * WIDTH, bias=False)
        self._sets = sets

    def __call__(self, embedding: mx.array) -> tuple[Modulation, ...]:
        parts = mx.split(
            self.linear(nn.silu(embedding))[:, None], 3 * self._sets, axis=-1
        )
        return tuple(
            Modulation(*parts[3 * index : 3 * index + 3]) for index in range(self._sets)
        )


class _TimestepEmbedding(nn.Module):
    """Embeds a timestep rounded to the model's type, as the reference does."""

    def __init__(self) -> None:
        super().__init__()
        self.linear_1 = Projection(256, WIDTH, bias=False)
        self.linear_2 = Projection(WIDTH, WIDTH, bias=False)

    def __call__(self, timestep: float, dtype: mx.Dtype) -> mx.array:
        features = timestep_features(float(mx.array(timestep, dtype=dtype)))
        return self.linear_2(nn.silu(self.linear_1(features))).astype(dtype)


class _OutputNorm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = Projection(WIDTH, 2 * WIDTH, bias=False)


class Flux2Transformer(nn.Module):
    """Predicts the flow from image to noise for packed latents."""

    def __init__(self, dtype: mx.Dtype) -> None:
        super().__init__()
        self.dtype = dtype
        self.time_guidance_embed = _TimestepEmbedding()
        self.double_stream_modulation_img = _Projection(2)
        self.double_stream_modulation_txt = _Projection(2)
        self.single_stream_modulation = _Projection(1)
        self.x_embedder = Projection(LATENT_CHANNELS, WIDTH, bias=False)
        self.context_embedder = Projection(CAPTION_WIDTH, WIDTH, bias=False)
        self.transformer_blocks = [_DoubleBlock() for _ in range(DOUBLE_LAYERS)]
        self.single_transformer_blocks = [_SingleBlock() for _ in range(SINGLE_LAYERS)]
        self.norm_out = _OutputNorm()
        self.proj_out = Projection(WIDTH, LATENT_CHANNELS, bias=False)

    def condition(self, sigma: float) -> StepConditioning:
        """Return what the blocks need to know about one noise level."""

        embedding = self.time_guidance_embed(1000.0 * sigma, self.dtype)
        scale, shift = mx.split(self.norm_out.linear(nn.silu(embedding)), 2, axis=-1)
        return StepConditioning(
            image=self.double_stream_modulation_img(embedding),
            caption=self.double_stream_modulation_txt(embedding),
            joint=self.single_stream_modulation(embedding)[0],
            output_scale=scale[:, None],
            output_shift=shift[:, None],
        )

    def first_block_input(self, latents: mx.array, step: StepConditioning) -> mx.array:
        """Return the modulated image tokens the first block attends over."""

        modulation = step.image[0]
        image = _layer_norm(self.x_embedder(latents))
        return _modulate(image, modulation.scale, modulation.shift)

    def __call__(
        self,
        latents: mx.array,
        caption: mx.array,
        step: StepConditioning,
        rotary: mx.array,
    ) -> mx.array:
        """Return the flow of every latent token.

        Args:
            latents: ``(batch, tokens, 128)`` packed latents.
            caption: ``(batch, length, 7680)`` text features.
            step: Result of :meth:`condition` for the current noise level.
            rotary: Result of :func:`rotary_positions` for this layout.
        """

        image = self.x_embedder(latents)
        caption = self.context_embedder(caption)
        for block in self.transformer_blocks:
            image, caption = block(image, caption, step, rotary)
        captions = caption.shape[1]
        joint = mx.concatenate([caption, image], axis=1)
        for block in self.single_transformer_blocks:
            joint = block(joint, step.joint, rotary)
        image = _modulate(
            _layer_norm(joint[:, captions:]), step.output_scale, step.output_shift
        )
        return self.proj_out(image)


def rotary_positions(
    caption_length: int, grid: tuple[int, int], references: int
) -> mx.array:
    """Return rotations for a caption, an image, and its reference images.

    Every reference has the size of the image and its own frame coordinate.
    """

    order = mx.arange(caption_length)
    zeros = mx.zeros_like(order)
    caption = mx.stack([zeros, zeros, zeros, order], axis=-1)
    images = mx.concatenate(
        [
            grid_positions(*grid, frame=REFERENCE_FRAME_STEP * index)
            for index in range(references + 1)
        ]
    )
    images = mx.concatenate([images, mx.zeros((images.shape[0], 1), mx.int32)], axis=-1)
    return rotary_table(mx.concatenate([caption, images]), ROPE_AXES, ROPE_BASE)


def load_flux2_transformer(
    folder: Path, dtype: mx.Dtype = mx.bfloat16
) -> Flux2Transformer:
    """Load the transformer of a FLUX.2-klein-4B checkpoint."""

    rename = renamer(
        (
            (r"^time_guidance_embed\.timestep_embedder\.", "time_guidance_embed."),
            (r"\.to_out\.0\.", ".to_out."),
        ),
        drop=r"guidance_linear",
    )
    model = Flux2Transformer(dtype)
    load_component(model, read_component(folder, rename, dtype))
    return model
