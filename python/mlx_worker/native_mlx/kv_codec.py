"""Compact quantized storage of keys and values.

Global full-context layers support 4-bit and 3-bit storage, and sliding-window
layers can store 8-bit rows alongside them.

For ``head_dim == 128``:

- 4-bit rows apply a deterministic 128-point Randomized Walsh-Hadamard
  Transform (RHT-128) and store 32 uint16 code words plus 1 float16 step
  (33 words, 66 bytes per row).
- 3-bit rows apply RHT-128 and store 24 uint16 words of packed 3-bit Gaussian
  Lloyd-Max indices plus 1 optimal least-squares float16 step (25 words, 50
  bytes per row).
- 8-bit rows store 64 uint16 words of symmetric int8 codes plus 1 float16 step
  (65 words, 130 bytes per row).

Other head dimensions divisible by 32 use group-32 4-bit encoding. Every row
encodes independently so stored values never depend on step batching.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from .metal_source import metal_header

KV_BITS = (3, 4, 16)
"""Selectable bits per stored key or value element of full-context layers."""
WINDOW_QUANTIZED_BITS = 8
"""Bits per stored element of quantized sliding-window layers."""
QUANTIZED_DTYPE = mx.uint16
"""Dtype of pools that hold quantized KV rows."""

_GROUP = 32
_WORD = 4
_RHT_DIM = 128
_SIMD_WIDTH = 32

_GROUP32_SOURCE = """
    mlx_air::quantize_kv_group<T, HEAD_DIM>(kv, out, thread_position_in_grid.x);
"""

_RHT4_SOURCE = """
    mlx_air::quantize_rht4_g128_row<T>(
        kv, out, threadgroup_position_in_grid.x, thread_index_in_simdgroup);
"""

_RHT3_SOURCE = """
    mlx_air::quantize_rht3_g128_row<T>(
        kv, out, threadgroup_position_in_grid.x, thread_index_in_simdgroup);
"""

_INT8_SOURCE = """
    mlx_air::quantize_int8_g128_row<T>(
        kv, out, threadgroup_position_in_grid.x, thread_index_in_simdgroup);
"""

_RHT_TRANSFORM_SOURCE = """
    mlx_air::rht128_transform_row<INVERSE>(
        x, y, threadgroup_position_in_grid.x, thread_index_in_simdgroup);
"""


@lru_cache(maxsize=4)
def _kernel(mode: str) -> Any:
    sources = {
        "g32": _GROUP32_SOURCE,
        "rht4": _RHT4_SOURCE,
        "rht3": _RHT3_SOURCE,
        "int8": _INT8_SOURCE,
    }
    return mx.fast.metal_kernel(
        name=f"native_quantize_kv_{mode}",
        input_names=["kv"],
        output_names=["out"],
        source=sources[mode],
        header=metal_header("kv_codec.metal"),
    )


@lru_cache(maxsize=1)
def _rht_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_rht128_transform",
        input_names=["x"],
        output_names=["y"],
        source=_RHT_TRANSFORM_SOURCE,
        header=metal_header("kv_codec.metal"),
    )


def quantized_width(head_dim: int, bits: int = 4) -> int:
    """Return the 16-bit words that store one quantized row.

    Args:
        head_dim: Elements of the row.
        bits: Stored bits per element (3, 4, or 8).

    Returns:
        Code words plus scale words.

    Raises:
        ValueError: If the head dimension or bit width is unsupported.
    """

    if bits == 4:
        if head_dim == _RHT_DIM:
            return 33
        if head_dim <= 0 or head_dim % _GROUP:
            raise ValueError(f"four-bit KV needs a head size divisible by {_GROUP}")
        return head_dim // _WORD + head_dim // _GROUP
    if bits == 3:
        if head_dim != _RHT_DIM:
            raise ValueError(f"three-bit KV requires head_dim == {_RHT_DIM}")
        return 25
    if bits == WINDOW_QUANTIZED_BITS:
        if head_dim != _RHT_DIM:
            raise ValueError(f"eight-bit KV requires head_dim == {_RHT_DIM}")
        return 65
    raise ValueError(f"unsupported quantized KV bit width {bits}")


def quantize_kv(kv: mx.array, bits: int = 4) -> mx.array:
    """Encode the last axis of float keys and values.

    Args:
        kv: ``(..., head_dim)`` floats.
        bits: Stored bits per element (3, 4, or 8).

    Returns:
        ``(..., quantized_width(head_dim, bits))`` uint16 words.
    """

    head_dim = int(kv.shape[-1])
    width = quantized_width(head_dim, bits)
    rows = kv.size // head_dim
    if bits == 4 and head_dim != _RHT_DIM:
        return _kernel("g32")(
            inputs=[kv],
            template=[("T", kv.dtype), ("HEAD_DIM", head_dim)],
            grid=(kv.size // _GROUP, 1, 1),
            threadgroup=(64, 1, 1),
            output_shapes=[(*kv.shape[:-1], width)],
            output_dtypes=[QUANTIZED_DTYPE],
        )[0]
    mode = {4: "rht4", 3: "rht3", WINDOW_QUANTIZED_BITS: "int8"}[bits]
    return _kernel(mode)(
        inputs=[kv],
        template=[("T", kv.dtype)],
        grid=(rows * _SIMD_WIDTH, 1, 1),
        threadgroup=(_SIMD_WIDTH, 1, 1),
        output_shapes=[(*kv.shape[:-1], width)],
        output_dtypes=[QUANTIZED_DTYPE],
    )[0]


def rht128_transform(x: mx.array, *, inverse: bool = False) -> mx.array:
    """Apply the deterministic RHT-128 rotation along the last 128-element axis.

    Args:
        x: Float32 array whose size is divisible by 128.
        inverse: Apply the inverse transform when True.

    Returns:
        Rotated float32 array with the same shape as ``x``.
    """

    rows = x.size // _RHT_DIM
    return _rht_kernel()(
        inputs=[x],
        template=[("INVERSE", inverse)],
        grid=(rows * _SIMD_WIDTH, 1, 1),
        threadgroup=(_SIMD_WIDTH, 1, 1),
        output_shapes=[tuple(int(size) for size in x.shape)],
        output_dtypes=[mx.float32],
    )[0]
