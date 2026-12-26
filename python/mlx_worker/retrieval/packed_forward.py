"""Forward pass of the Qwen3 graph over a pack of whole texts.

A pack lays its texts end to end, so every projection and MLP sees one
``(tokens, hidden)`` matrix without padding. Attention runs per text on slices
of that matrix. Texts of one request may share a prefix, which the pack holds
once: its keys and values are put in front of those of each text that uses it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx import nn

from ..native_mlx.activations import swiglu
from ..native_mlx.models.qwen3 import Qwen3ForCausalLM

EXPAND_WEIGHTS_TOKENS = 512
"""Pack size from which quantized weights are expanded for each product."""


@dataclass(frozen=True)
class PackedText:
    """One text of a pack.

    Attributes:
        tokens: Token ids after the prefix, at least one.
        prefix: Token ids the text shares with others of the pack. Texts share
            a prefix when they hold the same tuple.
    """

    tokens: Sequence[int]
    prefix: tuple[int, ...] = ()

    @property
    def total_tokens(self) -> int:
        """Return the length of the whole text."""

        return len(self.prefix) + len(self.tokens)


@dataclass(frozen=True)
class _Segment:
    """A run of pack tokens; its keys follow those of ``prefix``, if any."""

    start: int
    stop: int
    prefix: _Segment | None = None

    @property
    def position(self) -> int:
        """Return the position of the first token in its text."""

        return self.prefix.stop - self.prefix.start if self.prefix else 0


@dataclass(frozen=True)
class _Layout:
    tokens: list[int]
    segments: list[_Segment]
    texts: list[_Segment]


def last_hidden_states(
    model: Qwen3ForCausalLM, texts: Sequence[PackedText]
) -> mx.array:
    """Return the final hidden state of each text's last token.

    Args:
        model: Native Qwen3 graph.
        texts: Texts to run together.

    Returns:
        Unevaluated array of shape ``(len(texts), hidden_size)``.
    """

    layout = _lay_out(texts)
    hidden = model.model.embed_tokens(mx.array(layout.tokens))
    expand = len(layout.tokens) >= EXPAND_WEIGHTS_TOKENS
    *layers, final_layer = model.model.layers
    for layer in layers:
        attended = _attend(layer, hidden, layout, expand)
        hidden = _feed_forward(layer, hidden + attended, expand)
    attended = _attend_from_last_tokens(final_layer, hidden, layout, expand)
    last_tokens = _last_tokens(layout)
    hidden = _feed_forward(final_layer, hidden[last_tokens] + attended, expand)
    return model.model.norm(hidden)


def _lay_out(texts: Sequence[PackedText]) -> _Layout:
    tokens: list[int] = []
    segments: list[_Segment] = []
    prefixes: dict[tuple[int, ...], _Segment] = {}

    def append(values: Sequence[int], prefix: _Segment | None = None) -> _Segment:
        segment = _Segment(len(tokens), len(tokens) + len(values), prefix)
        tokens.extend(values)
        segments.append(segment)
        return segment

    packed = []
    for text in texts:
        if text.prefix and text.prefix not in prefixes:
            prefixes[text.prefix] = append(text.prefix)
        packed.append(append(text.tokens, prefixes.get(text.prefix)))
    return _Layout(tokens, segments, packed)


def _last_tokens(layout: _Layout) -> mx.array:
    return mx.array([text.stop - 1 for text in layout.texts])


def _attend(layer: Any, hidden: mx.array, layout: _Layout, expand: bool) -> mx.array:
    """Attend from every token of the pack."""

    attention = layer.self_attn
    hidden = layer.input_layernorm(hidden)
    queries = _queries(attention, hidden, expand)
    keys, values = _keys_and_values(attention, hidden, layout, expand)
    outputs = [
        mx.fast.scaled_dot_product_attention(
            attention.rope(
                queries[:, :, segment.start : segment.stop], offset=segment.position
            ),
            keys[segment],
            values[segment],
            scale=attention.scale,
            mask="causal",
        )
        for segment in layout.segments
    ]
    return _merge_heads(attention, mx.concatenate(outputs, axis=2), expand)


def _attend_from_last_tokens(
    layer: Any, hidden: mx.array, layout: _Layout, expand: bool
) -> mx.array:
    """Attend only from the last token of each text."""

    attention = layer.self_attn
    hidden = layer.input_layernorm(hidden)
    queries = _queries(attention, hidden[_last_tokens(layout)], expand)
    keys, values = _keys_and_values(attention, hidden, layout, expand)
    outputs = [
        mx.fast.scaled_dot_product_attention(
            attention.rope(
                queries[:, :, index : index + 1],
                offset=text.position + text.stop - text.start - 1,
            ),
            keys[text],
            values[text],
            scale=attention.scale,
        )
        for index, text in enumerate(layout.texts)
    ]
    return _merge_heads(attention, mx.concatenate(outputs, axis=2), expand)


def _queries(attention: Any, hidden: mx.array, expand: bool) -> mx.array:
    projected = _project(attention.q_proj, hidden, expand)
    split = projected.reshape(1, -1, attention.n_heads, attention.head_dim)
    return attention.q_norm(split).transpose(0, 2, 1, 3)


def _keys_and_values(
    attention: Any, hidden: mx.array, layout: _Layout, expand: bool
) -> tuple[dict[_Segment, mx.array], dict[_Segment, mx.array]]:
    """Return the keys and values each segment attends to, prefix first."""

    shape = (1, -1, attention.n_kv_heads, attention.head_dim)
    all_keys = attention.k_norm(
        _project(attention.k_proj, hidden, expand).reshape(shape)
    ).transpose(0, 2, 1, 3)
    all_values = (
        _project(attention.v_proj, hidden, expand).reshape(shape).transpose(0, 2, 1, 3)
    )
    keys: dict[_Segment, mx.array] = {}
    values: dict[_Segment, mx.array] = {}
    for segment in layout.segments:
        tokens = slice(segment.start, segment.stop)
        own_keys = attention.rope(all_keys[:, :, tokens], offset=segment.position)
        own_values = all_values[:, :, tokens]
        if segment.prefix is not None:
            own_keys = mx.concatenate([keys[segment.prefix], own_keys], axis=2)
            own_values = mx.concatenate([values[segment.prefix], own_values], axis=2)
        keys[segment], values[segment] = own_keys, own_values
    return keys, values


def _merge_heads(attention: Any, output: mx.array, expand: bool) -> mx.array:
    merged = output.transpose(0, 2, 1, 3).flatten(2)[0]
    return _project(attention.o_proj, merged, expand)


def _feed_forward(layer: Any, hidden: mx.array, expand: bool) -> mx.array:
    mlp = layer.mlp
    normalized = layer.post_attention_layernorm(hidden)
    gated = swiglu(
        _project(mlp.gate_proj, normalized, expand),
        _project(mlp.up_proj, normalized, expand),
    )
    return hidden + _project(mlp.down_proj, gated, expand)


def _project(linear: nn.Module, x: mx.array, expand: bool) -> mx.array:
    """Apply a projection, multiplying with expanded weights when asked.

    A plain product is about 10% faster than a quantized one, which over a
    large pack outweighs expanding the matrix. The expanded matrix lives only
    until the product has run.
    """

    if not (expand and isinstance(linear, nn.QuantizedLinear)):
        return linear(x)
    weight = mx.dequantize(
        linear.weight,
        linear.scales,
        linear.biases,
        group_size=linear.group_size,
        bits=linear.bits,
        mode=linear.mode,
    )
    return x @ weight.T
