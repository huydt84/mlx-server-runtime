"""Z-Image transformer: one stream of image and caption tokens."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx import nn

from .flow import grid_positions, rotary_table, timestep_features
from .kernels import rotate_heads
from .weights import Projection, load_component, read_component, renamer

WIDTH = 3840
HEADS = 30
HEAD_DIM = WIDTH // HEADS
FEED_FORWARD_WIDTH = 10240
CAPTION_WIDTH = 2560
CONDITIONING_WIDTH = 256
LAYERS = 30
REFINER_LAYERS = 2
PATCH_CHANNELS = 64
ROPE_AXES = (32, 48, 48)
ROPE_BASE = 256.0
LENGTH_MULTIPLE = 32


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q = Projection(WIDTH, WIDTH, bias=False)
        self.to_k = Projection(WIDTH, WIDTH, bias=False)
        self.to_v = Projection(WIDTH, WIDTH, bias=False)
        self.to_out = Projection(WIDTH, WIDTH, bias=False)
        self.norm_q = nn.RMSNorm(HEAD_DIM)
        self.norm_k = nn.RMSNorm(HEAD_DIM)

    def __call__(self, x: mx.array, rotary: mx.array) -> mx.array:
        batch, tokens, _ = x.shape
        shape = (batch, tokens, HEADS, HEAD_DIM)
        queries = self.norm_q(self.to_q(x).reshape(shape))
        keys = self.norm_k(self.to_k(x).reshape(shape))
        output = mx.fast.scaled_dot_product_attention(
            rotate_heads(queries, rotary),
            rotate_heads(keys, rotary),
            self.to_v(x).reshape(shape).transpose(0, 2, 1, 3),
            scale=HEAD_DIM**-0.5,
        )
        return self.to_out(output.transpose(0, 2, 1, 3).reshape(batch, tokens, WIDTH))


@mx.compile
def _silu_product(gate: mx.array, value: mx.array) -> mx.array:
    return mx.sigmoid(gate) * gate * value


class _FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w1 = Projection(WIDTH, FEED_FORWARD_WIDTH, bias=False)
        self.w2 = Projection(FEED_FORWARD_WIDTH, WIDTH, bias=False)
        self.w3 = Projection(WIDTH, FEED_FORWARD_WIDTH, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w2(_silu_product(self.w1(x), self.w3(x)))


class _Block(nn.Module):
    def __init__(self, *, modulated: bool) -> None:
        super().__init__()
        self.attention = _Attention()
        self.feed_forward = _FeedForward()
        self.attention_norm1 = nn.RMSNorm(WIDTH)
        self.attention_norm2 = nn.RMSNorm(WIDTH)
        self.ffn_norm1 = nn.RMSNorm(WIDTH)
        self.ffn_norm2 = nn.RMSNorm(WIDTH)
        if modulated:
            self.adaLN_modulation = Projection(CONDITIONING_WIDTH, 4 * WIDTH)

    def modulation(self, embedding: mx.array) -> tuple[mx.array, ...]:
        """Return attention and feed-forward scales and gates of one timestep."""

        parts = mx.split(self.adaLN_modulation(embedding)[:, None], 4, axis=-1)
        attention_scale, attention_gate, mlp_scale, mlp_gate = parts
        return (
            1 + attention_scale,
            mx.tanh(attention_gate),
            1 + mlp_scale,
            mx.tanh(mlp_gate),
        )

    def __call__(
        self,
        x: mx.array,
        rotary: mx.array,
        modulation: tuple[mx.array, ...] | None = None,
    ) -> mx.array:
        if modulation is None:
            x = x + self.attention_norm2(
                self.attention(self.attention_norm1(x), rotary)
            )
            return x + self.ffn_norm2(self.feed_forward(self.ffn_norm1(x)))
        attention_scale, attention_gate, mlp_scale, mlp_gate = modulation
        update = self.attention(self.attention_norm1(x) * attention_scale, rotary)
        x = x + attention_gate * self.attention_norm2(update)
        update = self.feed_forward(self.ffn_norm1(x) * mlp_scale)
        return x + mlp_gate * self.ffn_norm2(update)


class _TimestepEmbedding(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear1 = Projection(256, 1024)
        self.linear2 = Projection(1024, CONDITIONING_WIDTH)


class _FinalLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = Projection(WIDTH, PATCH_CHANNELS)
        self.adaLN_modulation = Projection(CONDITIONING_WIDTH, WIDTH)


class ZImageTransformer(nn.Module):
    """Predicts the flow from noise to image for patched latents."""

    def __init__(self, dtype: mx.Dtype) -> None:
        super().__init__()
        self.dtype = dtype
        self.t_embedder = _TimestepEmbedding()
        self.cap_norm = nn.RMSNorm(CAPTION_WIDTH, eps=1e-5)
        self.cap_projection = Projection(CAPTION_WIDTH, WIDTH)
        self.x_embedder = Projection(PATCH_CHANNELS, WIDTH)
        self.noise_refiner = [_Block(modulated=True) for _ in range(REFINER_LAYERS)]
        self.context_refiner = [_Block(modulated=False) for _ in range(REFINER_LAYERS)]
        self.layers = [_Block(modulated=True) for _ in range(LAYERS)]
        self.final_layer = _FinalLayer()
        self.x_pad_token = mx.zeros((1, WIDTH))
        self.cap_pad_token = mx.zeros((1, WIDTH))

    def embed_timestep(self, sigma: float) -> mx.array:
        """Return the embedding of one noise level."""

        features = timestep_features(1000.0 * (1.0 - sigma)).astype(self.dtype)
        return self.t_embedder.linear2(nn.silu(self.t_embedder.linear1(features)))

    def refine_caption(self, caption: mx.array) -> mx.array:
        """Return caption tokens, which do not depend on the timestep.

        Args:
            caption: ``(1, length, 2560)`` text features without padding.
        """

        tokens = _pad(self.cap_projection(self.cap_norm(caption)), self.cap_pad_token)
        rotary = rotary_table(_caption_positions(tokens.shape[1]), ROPE_AXES, ROPE_BASE)
        for block in self.context_refiner:
            tokens = block(tokens, rotary)
        return tokens

    def first_block_input(self, patches: mx.array, embedding: mx.array) -> mx.array:
        """Return the modulated image tokens the first block attends over."""

        block = self.noise_refiner[0]
        scale = block.modulation(embedding)[0]
        return block.attention_norm1(self.x_embedder(patches)) * scale

    def __call__(
        self,
        patches: mx.array,
        caption: mx.array,
        embedding: mx.array,
        rotary: mx.array,
    ) -> mx.array:
        """Return the flow of every patch.

        Args:
            patches: ``(batch, tokens, 64)`` patched latents.
            caption: Result of :meth:`refine_caption`.
            embedding: Result of :meth:`embed_timestep`.
            rotary: Result of :func:`rotary_positions` for this layout.
        """

        image = _pad(self.x_embedder(patches), self.x_pad_token)
        padded = image.shape[1]
        for block in self.noise_refiner:
            image = block(image, rotary[:padded], block.modulation(embedding))
        caption = mx.broadcast_to(caption, (image.shape[0], *caption.shape[1:]))
        joint = mx.concatenate([image, caption], axis=1)
        for block in self.layers:
            joint = block(joint, rotary, block.modulation(embedding))
        output = mx.fast.layer_norm(joint[:, : patches.shape[1]], None, None, 1e-6)
        scale = 1 + self.final_layer.adaLN_modulation(nn.silu(embedding))[:, None]
        return self.final_layer.linear(output * scale)


def _pad(tokens: mx.array, filler: mx.array) -> mx.array:
    missing = -tokens.shape[1] % LENGTH_MULTIPLE
    if not missing:
        return tokens
    shape = (tokens.shape[0], missing, WIDTH)
    return mx.concatenate([tokens, mx.broadcast_to(filler, shape)], axis=1)


def _caption_positions(length: int) -> mx.array:
    order = mx.arange(1, length + 1)
    return mx.stack([order, mx.zeros_like(order), mx.zeros_like(order)], axis=-1)


def rotary_positions(caption_length: int, grid: tuple[int, int]) -> mx.array:
    """Return rotations for an image followed by its caption, both padded.

    Args:
        caption_length: Caption tokens after padding.
        grid: Rows and columns of patches.
    """

    image = grid_positions(*grid, frame=caption_length + 1)
    padding = mx.zeros((-image.shape[0] % LENGTH_MULTIPLE, 3), image.dtype)
    return rotary_table(
        mx.concatenate([image, padding, _caption_positions(caption_length)]),
        ROPE_AXES,
        ROPE_BASE,
    )


def load_z_image_transformer(
    folder: Path, dtype: mx.Dtype = mx.bfloat16
) -> ZImageTransformer:
    """Load the transformer of a Z-Image checkpoint."""

    rename = renamer(
        (
            (r"^all_x_embedder\.2-1\.", "x_embedder."),
            (r"^all_final_layer\.2-1\.", "final_layer."),
            (r"^cap_embedder\.0\.", "cap_norm."),
            (r"^cap_embedder\.1\.", "cap_projection."),
            (r"^t_embedder\.mlp\.0\.", "t_embedder.linear1."),
            (r"^t_embedder\.mlp\.2\.", "t_embedder.linear2."),
            (r"\.adaLN_modulation\.[01]\.", ".adaLN_modulation."),
            (r"\.to_out\.0\.", ".to_out."),
        ),
        drop=r"^$",
    )
    model = ZImageTransformer(dtype)
    load_component(model, read_component(folder, rename, dtype))
    return model
