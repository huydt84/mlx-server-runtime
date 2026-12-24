"""GGML quantized linear, embedding, and fused Hadamard Metal kernels.

Implements roofline Metal kernels for GGML ``TQ1_0`` (unpacked losslessly on
GPU to bit-interleaved ``TQ2_0`` at load time), ``Q3_K`` (with pre-decoded
half scales), ``Q2_K`` embeddings, and single-barrier 1024-point Walsh-Hadamard
transforms fused with RMSNorm and SwiGLU.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

from .metal_source import metal_header

GGML_QK_K = 256
TQ1_0_BLOCK_BYTES = 54
Q2_K_BLOCK_BYTES = 84
Q3_K_BLOCK_BYTES = 110

_TQ1_0_SIMDGROUPS = 4
_TQ1_0_ROWS_PER_SIMD = 2
_TQ2_0_SIMDGROUPS = 8
_TQ2_0_LANES = 8
_TQ2_0_ROWS_PER_SIMD = 2
_TQ2_0_MAX_MV_TOKENS = 8
_Q3_K_SIMDGROUPS = 4
_Q3_K_LANES = 16
_Q3_K_ROWS_PER_SIMD = 2
_Q3_K_MAX_MV_TOKENS = 8

_TQ1_TO_TQ2_SOURCE = """
    mlx_air::ggml_tq1_0_raw_to_tq2_0(
        raw_in, qs_out, scales_out,
        uint(raw_in_shape[0]) * uint(raw_in_shape[1]),
        thread_position_in_grid.x);
"""

_TQ1_0_MATVEC_SOURCE = """
    mlx_air::ggml_tq1_0_matvec<SIMDGROUPS, ROWS_PER_SIMD>(
        qs, qh, scales, x, y,
        uint(scales_shape[0]), uint(scales_shape[1]), uint(x_shape[0]),
        threadgroup_position_in_grid.xy,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""

_TQ2_0_MATVEC_SOURCE = """
    mlx_air::ggml_tq2_0_matvec<SIMDGROUPS, LANES, RPS, TOKENS>(
        qs, scales, x, y,
        uint(scales_shape[0]), uint(scales_shape[1]), uint(x_shape[0]),
        threadgroup_position_in_grid.x,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""

_TQ2_0_MATVEC_MULTI_SOURCE = """
    mlx_air::ggml_tq2_0_matvec_multi<SIMDGROUPS, LANES, RPS, TOKENS>(
        qs, scales, x, y,
        uint(scales_shape[0]), uint(scales_shape[1]), uint(x_shape[0]),
        threadgroup_position_in_grid.x,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""

_TQ2_0_MMA_M8_SOURCE = """
    threadgroup half sX[8 * 40];
    threadgroup half sW[64 * 40];
    threadgroup float sOut[8 * 64];
    mlx_air::ggml_tq2_0_mma_m8(
        qs, scales, x, y, sX, sW, sOut,
        uint(scales_shape[0]), uint(scales_shape[1]), uint(x_shape[0]),
        threadgroup_position_in_grid.x,
        thread_position_in_threadgroup.x,
        simdgroup_index_in_threadgroup);
"""

_TQ2_0_MMA_SOURCE = """
    threadgroup half sX[32 * 40];
    threadgroup half sW[32 * 40];
    threadgroup float sOut[32 * 32];
    mlx_air::ggml_tq2_0_mma(
        qs, scales, x, y, sX, sW, sOut,
        uint(scales_shape[0]), uint(scales_shape[1]), uint(x_shape[0]),
        threadgroup_position_in_grid.xy,
        thread_position_in_threadgroup.x,
        simdgroup_index_in_threadgroup);
"""

_Q3_K_FAST_SOURCE = """
    mlx_air::ggml_q3_k_matvec_fast<SIMDGROUPS, LANES, RPS, TOKENS>(
        hmask, qs, sc, x, y,
        uint(sc_shape[0]), uint(sc_shape[1]), uint(x_shape[0]),
        threadgroup_position_in_grid.x,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""

_Q2_K_EMBED_SOURCE = """
    mlx_air::ggml_q2_k_embed_lookup(
        scales, qs, dm, indices, out,
        uint(scales_shape[1]),
        thread_position_in_grid.xy);
"""

_FWHT1024_POST_SOURCE = """
    threadgroup float buf[1024];
    mlx_air::ggml_fwht1024_post_signs(
        x, signs, y, buf,
        uint(x_shape[1]),
        threadgroup_position_in_grid.xy,
        thread_position_in_threadgroup.x,
        thread_index_in_simdgroup);
"""

_SWIGLU_FWHT1024_SOURCE = """
    threadgroup float buf[1024];
    mlx_air::ggml_swiglu_fwht1024_post_signs(
        gate_up, signs, y, buf,
        uint(gate_up_shape[1]) >> 1,
        threadgroup_position_in_grid.xy,
        thread_position_in_threadgroup.x,
        thread_index_in_simdgroup);
"""

_SIGMOID_GATE_FWHT1024_SOURCE = """
    threadgroup float buf[1024];
    mlx_air::ggml_sigmoid_gate_fwht1024_post_signs(
        x, gate, signs, y, buf,
        uint(x_shape[1]),
        threadgroup_position_in_grid.xy,
        thread_position_in_threadgroup.x,
        thread_index_in_simdgroup);
"""

_RMSNORM128_SILU_FWHT1024_SOURCE = """
    threadgroup float buf[1024];
    mlx_air::ggml_rmsnorm128_silu_fwht1024_post_signs(
        x, gate, weight, signs, y, buf,
        uint(x_shape[1]), eps[0],
        threadgroup_position_in_grid.xy,
        thread_position_in_threadgroup.x,
        thread_index_in_simdgroup);
"""

_RMSNORM_FWHT1024_SOURCE = """
    threadgroup float sg_sums[4];
    threadgroup float buf[1024];
    mlx_air::ggml_rmsnorm_fwht1024_post_signs<false>(
        x, weight, signs, y, y, sg_sums, buf,
        uint(x_shape[1]), eps[0],
        threadgroup_position_in_grid.y,
        thread_position_in_threadgroup.x,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""

_RMSNORM_DUAL_FWHT1024_SOURCE = """
    threadgroup float sg_sums[4];
    threadgroup float buf[1024];
    mlx_air::ggml_rmsnorm_fwht1024_post_signs<true>(
        x, weight, signs, rot_out, norm_out, sg_sums, buf,
        uint(x_shape[1]), eps[0],
        threadgroup_position_in_grid.y,
        thread_position_in_threadgroup.x,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""


@lru_cache(maxsize=1)
def _tq1_to_tq2_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_tq1_raw_to_tq2",
        input_names=["raw_in"],
        output_names=["qs_out", "scales_out"],
        source=_TQ1_TO_TQ2_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _tq1_0_matvec_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_tq1_0_matvec",
        input_names=["qs", "qh", "scales", "x"],
        output_names=["y"],
        source=_TQ1_0_MATVEC_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _tq2_0_matvec_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_tq2_0_matvec",
        input_names=["qs", "scales", "x"],
        output_names=["y"],
        source=_TQ2_0_MATVEC_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _tq2_0_matvec_multi_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_tq2_0_matvec_multi",
        input_names=["qs", "scales", "x"],
        output_names=["y"],
        source=_TQ2_0_MATVEC_MULTI_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _tq2_0_mma_m8_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_tq2_0_mma_m8",
        input_names=["qs", "scales", "x"],
        output_names=["y"],
        source=_TQ2_0_MMA_M8_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _tq2_0_mma_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_tq2_0_mma",
        input_names=["qs", "scales", "x"],
        output_names=["y"],
        source=_TQ2_0_MMA_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _q3_k_fast_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_q3_k_fast",
        input_names=["hmask", "qs", "sc", "x"],
        output_names=["y"],
        source=_Q3_K_FAST_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _q2_k_embed_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_q2_k_embed",
        input_names=["scales", "qs", "dm", "indices"],
        output_names=["out"],
        source=_Q2_K_EMBED_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _fwht1024_post_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_fwht1024_post",
        input_names=["x", "signs"],
        output_names=["y"],
        source=_FWHT1024_POST_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _swiglu_fwht1024_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_swiglu_fwht1024",
        input_names=["gate_up", "signs"],
        output_names=["y"],
        source=_SWIGLU_FWHT1024_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _sigmoid_gate_fwht1024_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_sigmoid_gate_fwht1024",
        input_names=["x", "gate", "signs"],
        output_names=["y"],
        source=_SIGMOID_GATE_FWHT1024_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _rmsnorm128_silu_fwht1024_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_rmsnorm128_silu_fwht1024",
        input_names=["x", "gate", "weight", "signs", "eps"],
        output_names=["y"],
        source=_RMSNORM128_SILU_FWHT1024_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _rmsnorm_fwht1024_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_rmsnorm_fwht1024",
        input_names=["x", "weight", "signs", "eps"],
        output_names=["y"],
        source=_RMSNORM_FWHT1024_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=1)
def _rmsnorm_dual_fwht1024_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_ggml_rmsnorm_dual_fwht1024",
        input_names=["x", "weight", "signs", "eps"],
        output_names=["rot_out", "norm_out"],
        source=_RMSNORM_DUAL_FWHT1024_SOURCE,
        header=metal_header("ggml_quants.metal"),
    )


@lru_cache(maxsize=8)
def _eps_array(eps: float) -> mx.array:
    return mx.array([eps], dtype=mx.float32)


def split_tq1_0_bytes(
    raw: np.ndarray, rows: int, cols: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Split raw ``block_tq1_0`` bytes into aligned SoA MLX arrays."""

    if cols % GGML_QK_K != 0:
        raise ValueError(f"TQ1_0 width {cols} must be divisible by {GGML_QK_K}")
    nblocks = cols // GGML_QK_K
    blocks = raw.reshape(rows, nblocks, TQ1_0_BLOCK_BYTES)
    qs = np.ascontiguousarray(blocks[:, :, :48])
    qh = np.ascontiguousarray(blocks[:, :, 48:52])
    scales = (
        np.ascontiguousarray(blocks[:, :, 52:54])
        .view(np.float16)
        .reshape(rows, nblocks)
    )
    return mx.array(qs), mx.array(qh), mx.array(scales)


def unpack_tq1_0_to_tq2_0(
    raw: np.ndarray, rows: int, cols: int, *, evaluate: bool = True
) -> tuple[mx.array, mx.array]:
    """Losslessly unpack raw ``TQ1_0`` bytes into bit-interleaved ``TQ2_0`` on GPU.

    Reads the raw 54-byte GGML blocks directly on GPU with zero strided CPU
    copies, producing 16 ``uint32`` words plus one ``float16`` scale per
    256-weight block.
    """

    if cols % GGML_QK_K != 0:
        raise ValueError(f"TQ1_0 width {cols} must be divisible by {GGML_QK_K}")
    nblocks = cols // GGML_QK_K
    raw_mx = mx.array(raw.reshape(rows, nblocks, TQ1_0_BLOCK_BYTES))
    total_words = rows * nblocks * 16
    qs_out, scales = _tq1_to_tq2_kernel()(
        inputs=[raw_mx],
        grid=(total_words, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(rows, nblocks, 16), (rows, nblocks)],
        output_dtypes=[mx.uint32, mx.float16],
    )
    if evaluate:
        mx.eval(qs_out, scales)
    return qs_out, scales


def split_q3_k_bytes(
    raw: np.ndarray, rows: int, cols: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Split raw ``block_q3_K`` bytes into aligned uint32 arrays and half scales.

    Pre-decodes the 16 6-bit sub-block scales multiplied by ``d_all`` into
    ``float16`` so runtime matvec runs at full memory bandwidth without scale
    unpacking overhead.
    """

    if cols % GGML_QK_K != 0:
        raise ValueError(f"Q3_K width {cols} must be divisible by {GGML_QK_K}")
    nblocks = cols // GGML_QK_K
    blocks = raw.reshape(rows, nblocks, Q3_K_BLOCK_BYTES)
    hmask = (
        np.ascontiguousarray(blocks[:, :, :32])
        .view(np.uint32)
        .reshape(rows, nblocks, 8)
    )
    qs = (
        np.ascontiguousarray(blocks[:, :, 32:96])
        .view(np.uint32)
        .reshape(rows, nblocks, 16)
    )
    sc_u32 = (
        np.ascontiguousarray(blocks[:, :, 96:108])
        .view(np.uint32)
        .reshape(rows, nblocks, 3)
    )
    d_all = (
        np.ascontiguousarray(blocks[:, :, 108:110])
        .view(np.float16)
        .reshape(rows, nblocks, 1)
        .astype(np.float32)
    )
    km1 = np.uint32(0x03030303)
    km2 = np.uint32(0x0F0F0F0F)
    a0, a1, tmp = sc_u32[:, :, 0], sc_u32[:, :, 1], sc_u32[:, :, 2]
    u0 = (a0 & km2) | (((tmp >> 0) & km1) << 4)
    u1 = (a1 & km2) | (((tmp >> 2) & km1) << 4)
    u2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
    u3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
    sc_bytes = (
        np.stack([u0, u1, u2, u3], axis=-1).view(np.uint8).reshape(rows, nblocks, 16)
    )
    decoded_scales = (d_all * (sc_bytes.astype(np.int32) - 32)).astype(np.float16)
    return mx.array(hmask), mx.array(qs), mx.array(decoded_scales)


def split_q2_k_bytes(
    raw: np.ndarray, rows: int, cols: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Split raw ``block_q2_K`` bytes into aligned SoA MLX arrays."""

    if cols % GGML_QK_K != 0:
        raise ValueError(f"Q2_K width {cols} must be divisible by {GGML_QK_K}")
    nblocks = cols // GGML_QK_K
    blocks = raw.reshape(rows, nblocks, Q2_K_BLOCK_BYTES)
    scales = np.ascontiguousarray(blocks[:, :, :16])
    qs = np.ascontiguousarray(blocks[:, :, 16:80])
    dm = (
        np.ascontiguousarray(blocks[:, :, 80:84])
        .view(np.float16)
        .reshape(rows, nblocks, 2)
    )
    return mx.array(scales), mx.array(qs), mx.array(dm)


def hadamard_explicit_post(x: mx.array, block: int, signs: mx.array | None) -> mx.array:
    """Apply normalized block Walsh-Hadamard transform followed by post-signs."""

    shape = x.shape
    dtype = x.dtype
    width = int(shape[-1])
    if width % block != 0:
        raise ValueError(f"Hadamard block {block} does not divide width {width}")
    if block == 1024 and signs is not None:
        flat = x.reshape(-1, width)
        n_tokens = int(flat.shape[0])
        n_blocks = width // 1024
        (out,) = _fwht1024_post_kernel()(
            inputs=[flat, signs],
            template=[("X", flat.dtype), ("S", signs.dtype), ("Y", dtype)],
            grid=(n_blocks * 128, n_tokens, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tokens, width)],
            output_dtypes=[dtype],
        )
        return out.reshape(shape)
    rotated = mx.hadamard_transform(
        x.astype(mx.float32).reshape(-1, block),
        scale=1.0 / math.sqrt(block),
    ).reshape(shape)
    if signs is not None:
        rotated = rotated * signs
    return rotated.astype(dtype)


def swiglu_hadamard_explicit_post(gate_up: mx.array, signs: mx.array) -> mx.array:
    """Fused SwiGLU + 1024-point FWHT + explicit-post signs from fused gate+up."""

    orig_shape = gate_up.shape
    inner = int(orig_shape[-1]) // 2
    flat = gate_up.reshape(-1, inner * 2)
    n_tokens = int(flat.shape[0])
    n_blocks = inner // 1024
    (out,) = _swiglu_fwht1024_kernel()(
        inputs=[flat, signs],
        template=[("X", flat.dtype), ("S", signs.dtype), ("Y", flat.dtype)],
        grid=(n_blocks * 128, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, inner)],
        output_dtypes=[flat.dtype],
    )
    return out.reshape(*orig_shape[:-1], inner)


def sigmoid_gate_hadamard_explicit_post(
    x: mx.array, gate: mx.array, signs: mx.array
) -> mx.array:
    """Fused ``x * sigmoid(gate)`` + 1024-point FWHT + explicit-post signs."""

    orig_shape = x.shape
    width = int(orig_shape[-1])
    flat_x = x.reshape(-1, width)
    flat_g = gate.reshape(-1, width)
    n_tokens = int(flat_x.shape[0])
    n_blocks = width // 1024
    (out,) = _sigmoid_gate_fwht1024_kernel()(
        inputs=[flat_x, flat_g, signs],
        template=[("X", flat_x.dtype), ("S", signs.dtype), ("Y", flat_x.dtype)],
        grid=(n_blocks * 128, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, width)],
        output_dtypes=[flat_x.dtype],
    )
    return out.reshape(orig_shape)


def rmsnorm128_silu_hadamard_explicit_post(
    x: mx.array,
    gate: mx.array,
    weight: mx.array,
    signs: mx.array,
    eps: float,
) -> mx.array:
    """Fused 128-dim head RMSNorm * SiLU(gate) + FWHT1024 + explicit-post signs."""

    batch_size, seq_len = int(x.shape[0]), int(x.shape[1])
    width = int(x.shape[2]) * int(x.shape[3])
    flat_x = x.reshape(-1, width)
    flat_g = gate.reshape(-1, width)
    n_tokens = int(flat_x.shape[0])
    n_blocks = width // 1024
    (out,) = _rmsnorm128_silu_fwht1024_kernel()(
        inputs=[flat_x, flat_g, weight, signs, _eps_array(eps)],
        template=[
            ("X", flat_x.dtype),
            ("W", weight.dtype),
            ("S", signs.dtype),
            ("Y", flat_x.dtype),
        ],
        grid=(n_blocks * 128, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, width)],
        output_dtypes=[flat_x.dtype],
    )
    return out.reshape(batch_size, seq_len, width)


def rmsnorm_hadamard_explicit_post(
    x: mx.array,
    weight: mx.array,
    signs: mx.array,
    eps: float,
    *,
    return_normed: bool = False,
) -> mx.array | tuple[mx.array, mx.array]:
    """Fused RMSNorm + 1024-point FWHT + explicit-post signs."""

    orig_shape = x.shape
    width = int(orig_shape[-1])
    flat = x.reshape(-1, width)
    n_tokens = int(flat.shape[0])
    eps_arr = _eps_array(eps)
    if return_normed:
        rot_out, norm_out = _rmsnorm_dual_fwht1024_kernel()(
            inputs=[flat, weight, signs, eps_arr],
            template=[
                ("X", flat.dtype),
                ("W", weight.dtype),
                ("S", signs.dtype),
                ("Y", flat.dtype),
            ],
            grid=(128, n_tokens, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tokens, width), (n_tokens, width)],
            output_dtypes=[flat.dtype, flat.dtype],
        )
        return rot_out.reshape(orig_shape), norm_out.reshape(orig_shape)
    (rot_out,) = _rmsnorm_fwht1024_kernel()(
        inputs=[flat, weight, signs, eps_arr],
        template=[
            ("X", flat.dtype),
            ("W", weight.dtype),
            ("S", signs.dtype),
            ("Y", flat.dtype),
        ],
        grid=(128, n_tokens, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(n_tokens, width)],
        output_dtypes=[flat.dtype],
    )
    return rot_out.reshape(orig_shape)


def tq1_0_matmul(
    x: mx.array,
    qs: mx.array,
    qh: mx.array,
    scales: mx.array,
) -> mx.array:
    """Multiply activations ``x`` by a ``TQ1_0`` matrix ``(out_rows, in_cols)``."""

    orig_shape = x.shape
    n_rows = int(scales.shape[0])
    n_blocks = int(scales.shape[1])
    width = n_blocks * GGML_QK_K
    flat = x.reshape(-1, width)
    n_tokens = int(flat.shape[0])
    rows_per_tg = _TQ1_0_SIMDGROUPS * _TQ1_0_ROWS_PER_SIMD
    num_tg_x = (n_rows + rows_per_tg - 1) // rows_per_tg
    (out,) = _tq1_0_matvec_kernel()(
        inputs=[qs, qh, scales, flat],
        template=[
            ("SIMDGROUPS", _TQ1_0_SIMDGROUPS),
            ("ROWS_PER_SIMD", _TQ1_0_ROWS_PER_SIMD),
            ("X", flat.dtype),
            ("Y", flat.dtype),
        ],
        grid=(num_tg_x * (_TQ1_0_SIMDGROUPS * 32), n_tokens, 1),
        threadgroup=(_TQ1_0_SIMDGROUPS * 32, 1, 1),
        output_shapes=[(n_tokens, n_rows)],
        output_dtypes=[flat.dtype],
    )
    return out.reshape(*orig_shape[:-1], n_rows)


def tq2_0_matmul(
    x: mx.array,
    qs: mx.array,
    scales: mx.array,
) -> mx.array:
    """Multiply activations ``x`` by an interleaved ``TQ2_0`` matrix.

    Dispatches across four regimes:
    - ``M == 1``: register-cached half2 bit-trick matvec (~195-201 GB/s);
    - ``2 <= M <= 4``: streaming low-register multi-token matvec;
    - ``5 <= M <= 8``: ``8x64`` SIMD-group MMA GEMM (~3.65 TFLOPS);
    - ``M > 8``: ``32x32`` SIMD-group MMA prefill GEMM (~4.88 TFLOPS).
    """

    orig_shape = x.shape
    n_rows = int(scales.shape[0])
    n_blocks = int(scales.shape[1])
    width = n_blocks * GGML_QK_K
    flat = x.reshape(-1, width)
    n_tokens = int(flat.shape[0])
    if n_tokens == 1:
        if n_rows <= 8192 and n_blocks % 4 == 0:
            sg, lanes, rps = 4, 16, 2
        else:
            sg, lanes, rps = _TQ2_0_SIMDGROUPS, _TQ2_0_LANES, _TQ2_0_ROWS_PER_SIMD
        subs = 32 // lanes
        rows_per_tg = sg * subs * rps
        num_tg_x = (n_rows + rows_per_tg - 1) // rows_per_tg
        (out,) = _tq2_0_matvec_kernel()(
            inputs=[qs, scales, flat],
            template=[
                ("SIMDGROUPS", sg),
                ("LANES", lanes),
                ("RPS", rps),
                ("TOKENS", 1),
                ("X", flat.dtype),
                ("Y", flat.dtype),
            ],
            grid=(num_tg_x * (sg * 32), 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(1, n_rows)],
            output_dtypes=[flat.dtype],
        )
    elif n_tokens <= 4:
        sg, lanes, rps = 4, 8, 2
        subs = 32 // lanes
        rows_per_tg = sg * subs * rps
        num_tg_x = (n_rows + rows_per_tg - 1) // rows_per_tg
        (out,) = _tq2_0_matvec_multi_kernel()(
            inputs=[qs, scales, flat],
            template=[
                ("SIMDGROUPS", sg),
                ("LANES", lanes),
                ("RPS", rps),
                ("TOKENS", n_tokens),
                ("X", flat.dtype),
                ("Y", flat.dtype),
            ],
            grid=(num_tg_x * (sg * 32), 1, 1),
            threadgroup=(sg * 32, 1, 1),
            output_shapes=[(n_tokens, n_rows)],
            output_dtypes=[flat.dtype],
        )
    elif n_tokens <= _TQ2_0_MAX_MV_TOKENS:
        grid_x = ((n_rows + 63) // 64) * 128
        (out,) = _tq2_0_mma_m8_kernel()(
            inputs=[qs, scales, flat],
            template=[("X", flat.dtype), ("Y", flat.dtype)],
            grid=(grid_x, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tokens, n_rows)],
            output_dtypes=[flat.dtype],
        )
    else:
        grid_x = ((n_rows + 31) // 32) * 128
        grid_y = (n_tokens + 31) // 32
        (out,) = _tq2_0_mma_kernel()(
            inputs=[qs, scales, flat],
            template=[("X", flat.dtype), ("Y", flat.dtype)],
            grid=(grid_x, grid_y, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n_tokens, n_rows)],
            output_dtypes=[flat.dtype],
        )
    return out.reshape(*orig_shape[:-1], n_rows)


def q3_k_matmul(
    x: mx.array,
    hmask: mx.array,
    qs: mx.array,
    sc: mx.array,
) -> mx.array:
    """Multiply activations ``x`` by a ``Q3_K`` matrix with pre-decoded scales."""

    orig_shape = x.shape
    n_rows = int(sc.shape[0])
    n_blocks = int(sc.shape[1])
    width = n_blocks * GGML_QK_K
    flat = x.reshape(-1, width)
    n_tokens = int(flat.shape[0])
    subs = 32 // _Q3_K_LANES
    rows_per_tg = _Q3_K_SIMDGROUPS * subs * _Q3_K_ROWS_PER_SIMD
    num_tg_x = (n_rows + rows_per_tg - 1) // rows_per_tg
    if n_tokens <= _Q3_K_MAX_MV_TOKENS:
        (out,) = _q3_k_fast_kernel()(
            inputs=[hmask, qs, sc, flat],
            template=[
                ("SIMDGROUPS", _Q3_K_SIMDGROUPS),
                ("LANES", _Q3_K_LANES),
                ("RPS", _Q3_K_ROWS_PER_SIMD),
                ("TOKENS", n_tokens),
                ("X", flat.dtype),
                ("Y", flat.dtype),
            ],
            grid=(num_tg_x * (_Q3_K_SIMDGROUPS * 32), 1, 1),
            threadgroup=(_Q3_K_SIMDGROUPS * 32, 1, 1),
            output_shapes=[(n_tokens, n_rows)],
            output_dtypes=[flat.dtype],
        )
    else:
        chunks = []
        for start in range(0, n_tokens, _Q3_K_MAX_MV_TOKENS):
            sub = flat[start : start + _Q3_K_MAX_MV_TOKENS]
            sub_n = int(sub.shape[0])
            (part,) = _q3_k_fast_kernel()(
                inputs=[hmask, qs, sc, sub],
                template=[
                    ("SIMDGROUPS", _Q3_K_SIMDGROUPS),
                    ("LANES", _Q3_K_LANES),
                    ("RPS", _Q3_K_ROWS_PER_SIMD),
                    ("TOKENS", sub_n),
                    ("X", flat.dtype),
                    ("Y", flat.dtype),
                ],
                grid=(num_tg_x * (_Q3_K_SIMDGROUPS * 32), 1, 1),
                threadgroup=(_Q3_K_SIMDGROUPS * 32, 1, 1),
                output_shapes=[(sub_n, n_rows)],
                output_dtypes=[flat.dtype],
            )
            chunks.append(part)
        out = mx.concatenate(chunks, axis=0)
    return out.reshape(*orig_shape[:-1], n_rows)


def q2_k_embed(
    indices: mx.array,
    scales: mx.array,
    qs: mx.array,
    dm: mx.array,
    *,
    dtype: Any = mx.float16,
) -> mx.array:
    """Look up rows from a ``Q2_K`` embedding table."""

    orig_shape = indices.shape
    flat_ids = indices.reshape(-1).astype(mx.int32)
    n_tokens = int(flat_ids.shape[0])
    n_blocks = int(scales.shape[1])
    width = n_blocks * GGML_QK_K
    (out,) = _q2_k_embed_kernel()(
        inputs=[scales, qs, dm, flat_ids],
        template=[("Y", dtype)],
        grid=(width, n_tokens, 1),
        threadgroup=(min(256, width), 1, 1),
        output_shapes=[(n_tokens, width)],
        output_dtypes=[dtype],
    )
    return out.reshape(*orig_shape, width)


class GgmlTq2Linear(nn.Module):
    """Bit-interleaved ``TQ2_0`` ternary linear layer with optional Hadamard input."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        *,
        hadamard_block: int = 0,
        sign_mode: str = "identity",
    ) -> None:
        super().__init__()
        if input_dims % GGML_QK_K != 0:
            raise ValueError(f"TQ2_0 input_dims {input_dims} must divide by 256")
        nblocks = input_dims // GGML_QK_K
        self.input_dims = input_dims
        self.output_dims = output_dims
        self.hadamard_block = hadamard_block
        self.sign_mode = sign_mode
        self.qs = mx.zeros((output_dims, nblocks, 16), dtype=mx.uint32)
        self.scales = mx.zeros((output_dims, nblocks), dtype=mx.float16)
        self._shared_signs: mx.array | None = None
        self.freeze()

    def attach_signs(self, signs: mx.array | None) -> None:
        """Bind a shared per-width Hadamard sign vector without duplicating it."""

        self._shared_signs = signs

    def __call__(self, x: mx.array, *, pre_rotated: bool = False) -> mx.array:
        if not pre_rotated and self.hadamard_block:
            if self.sign_mode == "explicit-post":
                x = hadamard_explicit_post(x, self.hadamard_block, self._shared_signs)
            elif self.sign_mode == "explicit":
                x = self._apply_explicit_pre(x)
            else:
                x = hadamard_explicit_post(x, self.hadamard_block, None)
        return tq2_0_matmul(x, self.qs, self.scales)

    def _apply_explicit_pre(self, x: mx.array) -> mx.array:
        shape = x.shape
        dtype = x.dtype
        work = x.astype(mx.float32)
        if self._shared_signs is not None:
            work = work * self._shared_signs
        work = mx.hadamard_transform(
            work.reshape(-1, self.hadamard_block),
            scale=1.0 / math.sqrt(self.hadamard_block),
        ).reshape(shape)
        return work.astype(dtype)


class GgmlQ3KLinear(nn.Module):
    """GGML ``Q3_K`` quantized linear layer with pre-decoded half scales."""

    def __init__(self, input_dims: int, output_dims: int) -> None:
        super().__init__()
        if input_dims % GGML_QK_K != 0:
            raise ValueError(f"Q3_K input_dims {input_dims} must divide by 256")
        nblocks = input_dims // GGML_QK_K
        self.hmask = mx.zeros((output_dims, nblocks, 8), dtype=mx.uint32)
        self.qs = mx.zeros((output_dims, nblocks, 16), dtype=mx.uint32)
        self.sc = mx.zeros((output_dims, nblocks, 16), dtype=mx.float16)
        self.freeze()

    def __call__(self, x: mx.array) -> mx.array:
        return q3_k_matmul(x, self.hmask, self.qs, self.sc)


class GgmlQ2KEmbedding(nn.Module):
    """GGML ``Q2_K`` quantized token embedding table."""

    def __init__(
        self,
        num_embeddings: int,
        dims: int,
        *,
        output_dtype: Any = mx.float16,
    ) -> None:
        super().__init__()
        if dims % GGML_QK_K != 0:
            raise ValueError(f"Q2_K dims {dims} must divide by 256")
        nblocks = dims // GGML_QK_K
        self.output_dtype = output_dtype
        self.scales = mx.zeros((num_embeddings, nblocks, 16), dtype=mx.uint8)
        self.qs = mx.zeros((num_embeddings, nblocks, 64), dtype=mx.uint8)
        self.dm = mx.zeros((num_embeddings, nblocks, 2), dtype=mx.float16)
        self.freeze()

    def __call__(self, indices: mx.array) -> mx.array:
        return q2_k_embed(
            indices, self.scales, self.qs, self.dm, dtype=self.output_dtype
        )
