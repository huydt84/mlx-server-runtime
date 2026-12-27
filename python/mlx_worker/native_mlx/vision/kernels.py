"""Metal kernels for packed variable-length attention and fused vision RoPE."""

from __future__ import annotations

from functools import cache
from typing import Any

import mlx.core as mx
import numpy as np

from ..metal_source import metal_header

_Q_GROUPS = 4


@cache
def _vision_qkv_rope_2d_hsd_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="mlx_air_vision_qkv_rope_2d_hsd",
        input_names=["qkv", "cos_buf", "sin_buf", "meta"],
        output_names=["q_out", "k_out", "v_out"],
        header=metal_header("vision_rope.metal"),
        source="""
        mlx_air::vision_qkv_rope_2d_hsd_step<T>(
            qkv, cos_buf, sin_buf, q_out, k_out, v_out,
            uint(meta[0]), uint(meta[1]), uint(meta[2]),
            thread_position_in_grid);
        """,
    )


@cache
def _vision_rope_2d_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="mlx_air_vision_rope_2d",
        input_names=["q", "k", "freqs", "meta"],
        output_names=["q_out", "k_out"],
        header=metal_header("vision_rope.metal"),
        source="""
        mlx_air::vision_rope_2d_step<T>(
            q, k, freqs, q_out, k_out,
            uint(meta[0]), uint(meta[1]), uint(meta[2]),
            thread_position_in_grid);
        """,
    )


@cache
def _mrope_3d_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="mlx_air_mrope_3d_interleaved",
        input_names=["q", "k", "position_ids", "inv_freq", "selector", "meta"],
        output_names=["q_out", "k_out"],
        header=metal_header("vision_rope.metal"),
        source="""
        mlx_air::mrope_3d_interleaved_step<T>(
            q, k, position_ids, inv_freq, selector, q_out, k_out,
            uint(meta[0]), uint(meta[1]), uint(meta[2]), uint(meta[3]), uint(meta[4]),
            thread_position_in_grid);
        """,
    )


@cache
def _varlen_attention_hsd_kernel(
    query_heads: int,
    kv_heads: int,
    head_dim: int,
    q_groups: int,
    bk: int,
    causal: bool,
    mma_type: str,
) -> Any:
    causal_lit = "true" if causal else "false"
    k_stride = bk + 8
    v_stride = head_dim + 8
    return mx.fast.metal_kernel(
        name=(
            f"mlx_air_varlen_fa_hsd_h{query_heads}_kv{kv_heads}_d{head_dim}"
            f"_qg{q_groups}_bk{bk}_{'c' if causal else 'b'}_{mma_type}"
        ),
        input_names=["queries", "keys", "values", "q_blocks", "scale_buf", "meta"],
        output_names=["out"],
        header=metal_header("varlen_attention.metal"),
        source=f"""
        threadgroup {mma_type} k_tile[{head_dim} * {k_stride}];
        threadgroup {mma_type} v_tile[{bk} * {v_stride}];
        mlx_air::varlen_flash_attention_hsd<
            T, {mma_type}, {query_heads}, {kv_heads}, {head_dim}, {q_groups}, {bk}, {causal_lit}>(
            queries, keys, values, q_blocks, scale_buf[0], uint(meta[0]), out,
            k_tile, v_tile,
            threadgroup_position_in_grid.xy,
            simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup,
            thread_index_in_threadgroup);
        """,
    )


def apply_vision_qkv_rope_2d_hsd_metal(
    qkv: mx.array,
    cos_sin: tuple[mx.array, mx.array] | mx.array,
    num_heads: int,
    head_dim: int,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fuse QKV split, 2D ViT RoPE, and ``(H, S, D)`` layout transpose."""

    seq_len = qkv.shape[0]
    half_dim = head_dim // 2
    meta = mx.array([seq_len, num_heads, half_dim], dtype=mx.int32)
    if isinstance(cos_sin, tuple):
        cos_buf, sin_buf = cos_sin
    else:
        freqs_f32 = cos_sin.astype(mx.float32)
        cos_buf = mx.cos(freqs_f32)
        sin_buf = mx.sin(freqs_f32)
    kernel = _vision_qkv_rope_2d_hsd_kernel()
    out_shape = (num_heads, seq_len, head_dim)
    tg_x = min(32, half_dim)
    tg_y = min(8, num_heads)
    q_out, k_out, v_out = kernel(
        inputs=[qkv, cos_buf.astype(mx.float32), sin_buf.astype(mx.float32), meta],
        template=[("T", qkv.dtype)],
        output_shapes=[out_shape, out_shape, out_shape],
        output_dtypes=[qkv.dtype, qkv.dtype, qkv.dtype],
        grid=(half_dim, num_heads, seq_len),
        threadgroup=(tg_x, tg_y, 1),
    )
    return q_out, k_out, v_out


def apply_vision_rope_2d_metal(
    q: mx.array,
    k: mx.array,
    freqs: mx.array,
) -> tuple[mx.array, mx.array]:
    """Apply fused 2D ViT rotary embeddings to packed ``(S, H, D)`` Q and K."""

    seq_len, num_heads, head_dim = q.shape
    half_dim = head_dim // 2
    meta = mx.array([seq_len, num_heads, half_dim], dtype=mx.int32)
    freqs_f32 = freqs.astype(mx.float32)
    kernel = _vision_rope_2d_kernel()
    tg_x = min(32, half_dim)
    tg_y = min(8, num_heads)
    q_out, k_out = kernel(
        inputs=[q, k, freqs_f32, meta],
        template=[("T", q.dtype)],
        output_shapes=[q.shape, k.shape],
        output_dtypes=[q.dtype, k.dtype],
        grid=(half_dim, num_heads, seq_len),
        threadgroup=(tg_x, tg_y, 1),
    )
    return q_out, k_out


def apply_mrope_3d_interleaved_metal(
    q: mx.array,
    k: mx.array,
    position_ids: mx.array,
    inv_freq: mx.array,
    selector: mx.array,
) -> tuple[mx.array, mx.array]:
    """Apply fused interleaved 3D M-RoPE to ``(B, H, L, D)`` Q and K."""

    batch_size, q_heads, seq_len, head_dim = q.shape
    kv_heads = k.shape[1]
    half_dim = head_dim // 2
    meta = mx.array([batch_size, q_heads, kv_heads, seq_len, half_dim], dtype=mx.int32)
    kernel = _mrope_3d_kernel()
    tg_x = min(64, half_dim)
    tg_y = min(4, seq_len)
    q_out, k_out = kernel(
        inputs=[
            q,
            k,
            position_ids.astype(mx.int32),
            inv_freq.astype(mx.float32),
            selector.astype(mx.int32),
            meta,
        ],
        template=[("T", q.dtype)],
        output_shapes=[q.shape, k.shape],
        output_dtypes=[q.dtype, k.dtype],
        grid=(half_dim, seq_len, batch_size),
        threadgroup=(tg_x, tg_y, 1),
    )
    return q_out, k_out


def build_varlen_q_blocks(
    cu_seqlens: mx.array | list[int] | tuple[int, ...],
    *,
    q_groups: int = _Q_GROUPS,
) -> mx.array:
    """Partition packed sequence spans from ``cu_seqlens`` into Q tiles."""

    bq = q_groups * 8
    if isinstance(cu_seqlens, mx.array):
        bounds = [int(v) for v in cu_seqlens.tolist()]
    else:
        bounds = [int(v) for v in cu_seqlens]
    blocks: list[tuple[int, int, int, int]] = []
    for idx in range(len(bounds) - 1):
        seq_start = bounds[idx]
        seq_end = bounds[idx + 1]
        for start in range(seq_start, seq_end, bq):
            count = min(bq, seq_end - start)
            blocks.append((start, count, seq_start, seq_end))
    return mx.array(np.array(blocks, dtype=np.int32))


def varlen_attention_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    cu_seqlens: mx.array,
    *,
    scale: float,
    causal: bool = False,
    q_blocks: mx.array | None = None,
    q_groups: int = _Q_GROUPS,
    bk: int = 32,
    mma_type: str | None = None,
    layout: str = "hsd",
) -> mx.array:
    """Compute unpadded variable-length FlashAttention.

    Args:
        q: Packed queries shaped ``(H_q, S, D)`` when ``layout == "hsd"`` or
            ``(S, H_q, D)`` when ``layout == "shd"``.
        k: Packed keys matching ``layout``.
        v: Packed values matching ``layout``.
        cu_seqlens: Monotonic int32 cumulative sequence lengths.
        scale: Attention logit scale ``1 / sqrt(D)``.
        causal: Whether to apply causal masking inside each packed sequence.
        q_blocks: Optional prebuilt Q-tile descriptor from
            :func:`build_varlen_q_blocks`.
        q_groups: Simdgroups per threadgroup (8 query rows per simdgroup).
        bk: Key/value tile length (16 or 32).
        mma_type: Optional Metal MMA element type (``"bfloat"`` or ``"half"``).
        layout: ``"hsd"`` (contiguous per head) or ``"shd"``.

    Returns:
        Attention output shaped ``(S, H_q, D)``.
    """

    if layout == "shd":
        q = q.transpose(1, 0, 2)
        k = k.transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
    query_heads, total_tokens, head_dim = q.shape
    kv_heads = k.shape[0]
    if head_dim not in {64, 128} or query_heads % kv_heads != 0:
        raise ValueError(
            f"varlen_attention_metal requires head_dim in {{64, 128}} and GQA divisibility, "
            f"got query_heads={query_heads}, kv_heads={kv_heads}, head_dim={head_dim}"
        )
    blocks = (
        q_blocks
        if q_blocks is not None
        else build_varlen_q_blocks(cu_seqlens, q_groups=q_groups)
    )
    num_blocks = int(blocks.shape[0])
    scale_buf = mx.array([scale], dtype=mx.float32)
    meta = mx.array([total_tokens], dtype=mx.int32)
    resolved_mma = mma_type or ("bfloat" if q.dtype == mx.bfloat16 else "half")
    kernel = _varlen_attention_hsd_kernel(
        query_heads, kv_heads, head_dim, q_groups, bk, causal, resolved_mma
    )
    (out,) = kernel(
        inputs=[q, k, v, blocks, scale_buf, meta],
        template=[("T", q.dtype)],
        output_shapes=[(total_tokens, query_heads, head_dim)],
        output_dtypes=[q.dtype],
        grid=(num_blocks * q_groups * 32, query_heads, 1),
        threadgroup=(q_groups * 32, 1, 1),
    )
    return out


@cache
def _sam_relpos_attention_kernel(
    head_dim: int,
    q_groups: int,
    bk: int,
    mma_type: str,
) -> Any:
    k_stride = bk + 8
    v_stride = head_dim + 8
    return mx.fast.metal_kernel(
        name=f"mlx_air_sam_relpos_fa_d{head_dim}_qg{q_groups}_bk{bk}_{mma_type}",
        input_names=[
            "queries",
            "keys",
            "values",
            "rel_h",
            "rel_w",
            "scale_buf",
            "meta",
        ],
        output_names=["out"],
        header=metal_header("varlen_attention.metal"),
        source=f"""
        threadgroup {mma_type} k_tile[{head_dim} * {k_stride}];
        threadgroup {mma_type} v_tile[{bk} * {v_stride}];
        mlx_air::sam_relpos_flash_attention<
            T, {mma_type}, {head_dim}, {q_groups}, {bk}>(
            queries, keys, values, rel_h, rel_w,
            scale_buf[0], uint(meta[0]), uint(meta[1]), uint(meta[2]),
            out, k_tile, v_tile,
            threadgroup_position_in_grid.xy,
            simdgroup_index_in_threadgroup,
            thread_index_in_simdgroup,
            thread_index_in_threadgroup);
        """,
    )


def sam_relpos_attention_metal(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    rel_h: mx.array,
    rel_w: mx.array,
    *,
    height: int,
    width: int,
    scale: float,
    q_groups: int = _Q_GROUPS,
    bk: int = 32,
) -> mx.array:
    """Fused SAM attention adding decomposed 2D ``rel_h + rel_w`` on the fly."""

    bh, seq_len, head_dim = q.shape
    bq = q_groups * 8
    num_q_blocks = (seq_len + bq - 1) // bq
    scale_buf = mx.array([scale], dtype=mx.float32)
    meta = mx.array([seq_len, height, width], dtype=mx.int32)
    mma_type = "bfloat" if q.dtype == mx.bfloat16 else "half"
    kernel = _sam_relpos_attention_kernel(head_dim, q_groups, bk, mma_type)
    (out,) = kernel(
        inputs=[q, k, v, rel_h, rel_w, scale_buf, meta],
        template=[("T", q.dtype)],
        output_shapes=[(bh, seq_len, head_dim)],
        output_dtypes=[q.dtype],
        grid=(num_q_blocks * q_groups * 32, bh, 1),
        threadgroup=(q_groups * 32, 1, 1),
    )
    return out
