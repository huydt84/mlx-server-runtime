"""Qwen3 text encoder that returns hidden states of chosen layers."""

from __future__ import annotations

import re
from pathlib import Path

import mlx.core as mx
from mlx import nn

from .weights import load_component, read_component

HIDDEN_SIZE = 2560
INTERMEDIATE_SIZE = 9728
QUERY_HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
VOCABULARY = 151936
ROPE_BASE = 1_000_000.0
NORM_EPS = 1e-6


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN_SIZE, QUERY_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN_SIZE, KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN_SIZE, KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(QUERY_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False)
        self.q_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)
        self.k_norm = nn.RMSNorm(HEAD_DIM, eps=NORM_EPS)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        batch, length, _ = x.shape
        queries = self.q_proj(x).reshape(batch, length, QUERY_HEADS, HEAD_DIM)
        keys = self.k_proj(x).reshape(batch, length, KV_HEADS, HEAD_DIM)
        values = self.v_proj(x).reshape(batch, length, KV_HEADS, HEAD_DIM)
        output = mx.fast.scaled_dot_product_attention(
            _rotate(self.q_norm(queries)),
            _rotate(self.k_norm(keys)),
            values.transpose(0, 2, 1, 3),
            scale=HEAD_DIM**-0.5,
            mask=mask,
        )
        return self.o_proj(output.transpose(0, 2, 1, 3).reshape(batch, length, -1))


def _rotate(x: mx.array) -> mx.array:
    return mx.fast.rope(
        x.transpose(0, 2, 1, 3),
        HEAD_DIM,
        traditional=False,
        base=ROPE_BASE,
        scale=1.0,
        offset=0,
    )


class _FeedForward(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()
        self.mlp = _FeedForward()
        self.input_layernorm = nn.RMSNorm(HIDDEN_SIZE, eps=NORM_EPS)
        self.post_attention_layernorm = nn.RMSNorm(HIDDEN_SIZE, eps=NORM_EPS)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), mask)
        return x + self.mlp(self.post_attention_layernorm(x))


class TextEncoder(nn.Module):
    """The first layers of Qwen3-4B, as far as a caption needs them."""

    def __init__(self, num_layers: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCABULARY, HIDDEN_SIZE)
        self.layers = [_Layer() for _ in range(num_layers)]

    def __call__(
        self, token_ids: mx.array, valid_length: int, taps: tuple[int, ...]
    ) -> mx.array:
        """Encode one right-padded caption.

        Args:
            token_ids: ``(1, length)`` token ids.
            valid_length: Tokens before the padding.
            taps: Numbers of layers after which to read the hidden states.

        Returns:
            ``(1, length, len(taps) * 2560)`` hidden states.
        """

        positions = mx.arange(token_ids.shape[1])
        mask = (positions <= positions[:, None]) & (positions < valid_length)
        hidden = self.embed_tokens(token_ids)
        tapped = []
        for index, layer in enumerate(self.layers, start=1):
            hidden = layer(hidden, mask)
            if index in taps:
                tapped.append(hidden)
        return mx.concatenate(tapped, axis=-1)


def load_text_encoder(
    folder: Path, num_layers: int, dtype: mx.Dtype = mx.bfloat16
) -> TextEncoder:
    """Load the first ``num_layers`` layers of a checkpoint's text encoder."""

    layer = re.compile(r"^layers\.(\d+)\.")

    def rename(name: str) -> str | None:
        name = name.removeprefix("model.")
        match = layer.match(name)
        if match:
            return name if int(match.group(1)) < num_layers else None
        return name if name.startswith("embed_tokens.") else None

    encoder = TextEncoder(num_layers)
    load_component(encoder, read_component(folder, rename, dtype))
    return encoder
