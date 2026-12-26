"""Four-bit storage of keys and values.

A row of ``head_dim`` floats becomes ``head_dim / 4`` words of four codes and
one float16 step per 32 values. Code ``c`` stands for ``(c - 7.5) * step``, and
the step maps the largest magnitude of its group to the outermost level. Rows
are encoded independently, so a token's stored form does not depend on the step
that appended it. ``KVRow`` in ``kernels/kv_codec.metal`` reads both this layout
and plain floats.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from .metal_source import metal_header

KV_BITS = (4, 16)
"""Selectable bits per stored key or value element."""
QUANTIZED_DTYPE = mx.uint16
"""Dtype of pools that hold four-bit rows."""

_GROUP = 32
_WORD = 4

_SOURCE = """
    mlx_air::quantize_kv_group<T, HEAD_DIM>(kv, out, thread_position_in_grid.x);
"""


@lru_cache(maxsize=1)
def _kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_quantize_kv",
        input_names=["kv"],
        output_names=["out"],
        source=_SOURCE,
        header=metal_header("kv_codec.metal"),
    )


def quantized_width(head_dim: int) -> int:
    """Return the 16-bit words that store one four-bit row.

    Args:
        head_dim: Elements of the row.

    Returns:
        Code words plus one step per group.

    Raises:
        ValueError: If the row cannot be split into whole groups.
    """

    if head_dim <= 0 or head_dim % _GROUP:
        raise ValueError(f"four-bit KV needs a head size divisible by {_GROUP}")
    return head_dim // _WORD + head_dim // _GROUP


def quantize_kv(kv: mx.array) -> mx.array:
    """Encode the last axis of float keys and values.

    Args:
        kv: ``(..., head_dim)`` floats.

    Returns:
        ``(..., quantized_width(head_dim))`` words.
    """

    head_dim = int(kv.shape[-1])
    width = quantized_width(head_dim)
    return _kernel()(
        inputs=[kv],
        template=[("T", kv.dtype), ("HEAD_DIM", head_dim)],
        grid=(kv.size // _GROUP, 1, 1),
        threadgroup=(64, 1, 1),
        output_shapes=[(*kv.shape[:-1], width)],
        output_dtypes=[QUANTIZED_DTYPE],
    )[0]
