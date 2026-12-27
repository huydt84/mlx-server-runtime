"""Expert layers for passes that route many tokens at once.

The kernel source is ``kernels/grouped_experts.metal``. A pass over a block of
32 tokens with eight experts each has 256 token-expert pairs, but often fewer
than 80 distinct experts. The kernel reads the weights of each distinct expert
once instead of once per pair.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from .activations import swiglu
from .metal_source import metal_header

_SIMD_WIDTH = 32
_BITS = 4
_COLUMNS = 32
"""Output columns computed by one simdgroup."""

_VECTOR_ROWS = 2
"""Most rows of one expert that vector arithmetic serves faster than tiles."""

_MAX_PAIRS_PER_EXPERT = 8
"""Load from which MLX's own grouping of sorted experts is faster."""

_SOURCE = """
    mlx_air::grouped_experts<INPUTS, OUTPUTS, GROUP, VECTOR_ROWS, COLUMNS>(
        x, rows, experts, experts_shape[0], weight, scales, biases, out,
        threadgroup_position_in_grid.xy, thread_index_in_simdgroup);
"""


@lru_cache(maxsize=1)
def _kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_grouped_experts",
        input_names=["x", "rows", "experts", "weight", "scales", "biases"],
        output_names=["out"],
        source=_SOURCE,
        header=metal_header("grouped_experts.metal"),
    )


def supports_grouped_experts(switch: Any, dtype: mx.Dtype, pairs: int) -> bool:
    """Return whether :func:`grouped_expert_glu` is the faster way to run a layer.

    Args:
        switch: Layer with ``gate_proj``, ``up_proj``, and ``down_proj``.
        dtype: Dtype of the activations.
        pairs: Token-expert pairs of the pass.
    """

    return (
        pairs < _MAX_PAIRS_PER_EXPERT * switch.gate_proj.weight.shape[0]
        and dtype in (mx.float16, mx.bfloat16)
        and mx.metal.is_available()
        and all(
            _is_supported(layer, dtype)
            for layer in (switch.gate_proj, switch.up_proj, switch.down_proj)
        )
    )


def _is_supported(layer: Any, dtype: mx.Dtype) -> bool:
    return (
        getattr(layer, "bits", None) == _BITS
        and layer.mode == "affine"
        and "bias" not in layer
        and layer.group_size % 8 == 0
        and layer.scales.dtype == dtype
        and layer.weight.shape[1] % _COLUMNS == 0
    )


def grouped_expert_glu(switch: Any, x: mx.array, experts: mx.array) -> mx.array:
    """Apply a SwiGLU expert layer to tokens grouped by expert.

    Args:
        switch: Layer with ``gate_proj``, ``up_proj``, and ``down_proj``, each
            as :func:`supports_grouped_experts` checks.
        x: ``(..., inputs)`` activations.
        experts: ``(..., experts_per_token)`` expert ids of every token.

    Returns:
        ``(..., experts_per_token, inputs)`` expert outputs.
    """

    pairs = experts.flatten()
    order = mx.argsort(pairs)
    grouped = pairs[order].astype(mx.uint32)
    tokens = x.reshape(-1, x.shape[-1])
    rows = (order // experts.shape[-1]).astype(mx.uint32)
    hidden = swiglu(
        _multiply(switch.gate_proj, tokens, rows, grouped),
        _multiply(switch.up_proj, tokens, rows, grouped),
    )
    output = _multiply(
        switch.down_proj, hidden, mx.arange(pairs.size, dtype=mx.uint32), grouped
    )
    return output[mx.argsort(order)].reshape(*experts.shape, -1)


def _multiply(layer: Any, x: mx.array, rows: mx.array, experts: mx.array) -> mx.array:
    _, outputs, _ = layer.weight.shape
    return _kernel()(
        inputs=[x, rows, experts, layer.weight, layer.scales, layer.biases],
        template=[
            ("T", x.dtype),
            ("INPUTS", int(x.shape[-1])),
            ("OUTPUTS", int(outputs)),
            ("GROUP", int(layer.group_size)),
            ("VECTOR_ROWS", _VECTOR_ROWS),
            ("COLUMNS", _COLUMNS),
        ],
        grid=(int(experts.size) * _SIMD_WIDTH, int(outputs) // _COLUMNS, 1),
        threadgroup=(_SIMD_WIDTH, 1, 1),
        output_shapes=[(int(experts.size), int(outputs))],
        output_dtypes=[x.dtype],
    )[0]
