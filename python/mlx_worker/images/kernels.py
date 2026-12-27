"""Metal kernels of the image networks.

The sources are ``axial_rope.metal`` and ``group_statistics.metal`` under
``native_mlx/kernels``.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from ..native_mlx.metal_source import metal_header

STATISTICS_PIXELS = 256
"""Pixels one SIMD group reduces to a mean and a sum of squares."""

_LANES = 32

_ROTATE = """
    mlx_air::axial_rope<HEADS, TOKENS, WIDTH>(x, table, out, thread_position_in_grid);
"""

_GROUP_STATISTICS = """
    mlx_air::group_statistics<PIXELS, TOTAL, CHANNELS, PER_GROUP>(
        x, means, squares, threadgroup_position_in_grid.x, thread_index_in_simdgroup);
"""


@lru_cache(maxsize=1)
def _rotate_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="image_axial_rope",
        input_names=["x", "table"],
        output_names=["out"],
        source=_ROTATE,
        header=metal_header("axial_rope.metal"),
    )


@lru_cache(maxsize=1)
def _group_statistics_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="image_group_statistics",
        input_names=["x"],
        output_names=["means", "squares"],
        source=_GROUP_STATISTICS,
        header=metal_header("group_statistics.metal"),
    )


def rotate_heads(x: mx.array, table: mx.array) -> mx.array:
    """Rotate channel pairs and move the heads in front of the tokens.

    Args:
        x: ``(batch, tokens, heads, channels)`` queries or keys.
        table: ``(tokens, channels // 2, 2)`` cosines and sines.

    Returns:
        ``(batch, heads, tokens, channels)`` rotated values.
    """

    batch, tokens, heads, width = x.shape
    return _rotate_kernel()(
        inputs=[x, table],
        template=[
            ("T", x.dtype),
            ("HEADS", heads),
            ("TOKENS", tokens),
            ("WIDTH", width),
        ],
        grid=(width // 2, tokens, batch * heads),
        threadgroup=(width // 2, 4, 1),
        output_shapes=[(batch, heads, tokens, width)],
        output_dtypes=[x.dtype],
    )[0]


def group_statistics(x: mx.array) -> tuple[mx.array, mx.array]:
    """Return the float32 mean and variance of 32 channel groups.

    Args:
        x: ``(1, rows, columns, channels)`` activations.

    Returns:
        Two ``(32,)`` arrays.
    """

    batch, rows, columns, channels = x.shape
    if batch != 1:
        raise ValueError(f"group_statistics expects batch size 1, got {batch}")
    total = rows * columns
    chunks = -(-total // STATISTICS_PIXELS)
    means, squares = _group_statistics_kernel()(
        inputs=[x],
        template=[
            ("T", x.dtype),
            ("TOTAL", total),
            ("CHANNELS", channels),
            ("PER_GROUP", channels // _LANES),
            ("PIXELS", STATISTICS_PIXELS),
        ],
        grid=(chunks * _LANES, 1, 1),
        threadgroup=(_LANES, 1, 1),
        output_shapes=[(chunks, _LANES), (chunks, _LANES)],
        output_dtypes=[mx.float32, mx.float32],
    )
    pixels = mx.full((chunks, 1), STATISTICS_PIXELS, mx.float32)
    pixels[-1] = total - (chunks - 1) * STATISTICS_PIXELS
    share = pixels / total
    mean = (means * share).sum(axis=0)
    spread = (share * (means - mean) ** 2).sum(axis=0)
    return mean, squares.sum(axis=0) / (total * (channels // _LANES)) + spread
