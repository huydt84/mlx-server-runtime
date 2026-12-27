"""Metal kernel for MLA decode attention read directly from the latent pool.

The kernel source is ``kernels/paged_mla_decode.metal``.

With ``W_UK`` absorbed into the query, all heads of a Multi-Head Latent
Attention layer attend to one shared ``[c_KV || k_R]`` vector per token, and
the value is the ``c_KV`` prefix of that same vector. The kernel follows each
row's block table through the pool, so a decode step copies no cache and rows
of different lengths need no padding.

A threadgroup serves up to 16 heads. It scores 64 keys at a time, one 8-key
tile per simdgroup, then accumulates the weighted values with each simdgroup
owning a slice of the value columns. Holding a full 512-wide output for every
head in every simdgroup, as ``paged_decode`` does, would need 256 KiB of the
32 KiB threadgroup memory. Key ranges are split across threadgroups and merged
by the same kernel ``paged_decode`` uses.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from .metal_source import metal_header
from .paged_decode import merge_split_partials, splits_for

_SIMD_WIDTH = 32
_TILE = 8
_SIMDGROUPS = 8
_MAX_HEADS_PER_GROUP = 16
_THREADGROUP_MEMORY_BYTES = 32 * 1024

_SOURCE = """
    threadgroup mlx_air::PagedMlaScratch<MMA, HEADS, LATENT_DIM, SIMDGROUPS> scratch;
    mlx_air::paged_mla_decode_attention<
        MMA, Q, KV, QUERY_HEADS, HEADS, LATENT_DIM, VALUE_DIM, PAGE_SIZE,
        SIMDGROUPS, SPLITS>(
        queries, latent_pages, block_tables, block_tables_shape[1], lengths,
        scale[0], out, partial_out, partial_max, partial_sum, scratch,
        threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup, thread_position_in_threadgroup.x);
"""


@lru_cache(maxsize=1)
def _kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_paged_mla_decode_attention",
        input_names=["queries", "latent_pages", "block_tables", "lengths", "scale"],
        output_names=["out", "partial_out", "partial_max", "partial_sum"],
        source=_SOURCE,
        header=metal_header("paged_mla_decode.metal"),
    )


@lru_cache(maxsize=16)
def _scale_array(value: float) -> mx.array:
    return mx.array([value], dtype=mx.float32)


def heads_per_group(query_heads: int, latent_dim: int, value_dim: int) -> int:
    """Return how many query heads one threadgroup serves.

    Args:
        query_heads: Query heads per layer.
        latent_dim: Width of the pooled ``[c_KV || k_R]`` vector.
        value_dim: Width of its ``c_KV`` prefix.

    Returns:
        The head count, or 0 when the kernel does not support the geometry and
        callers must fall back to dense attention.
    """

    if latent_dim % _TILE or value_dim % (_TILE * _SIMDGROUPS):
        return 0
    if not 0 < value_dim <= latent_dim:
        return 0
    for heads in (_MAX_HEADS_PER_GROUP, _TILE):
        scratch = heads * (2 * latent_dim + 4 * _SIMDGROUPS * _TILE + 12)
        if query_heads % heads == 0 and scratch <= _THREADGROUP_MEMORY_BYTES:
            return heads
    return 0


def paged_mla_decode_attention(
    queries: mx.array,
    latent_pages: mx.array,
    block_tables: mx.array,
    lengths: mx.array,
    *,
    value_dim: int,
    max_length: int,
    scale: float,
) -> mx.array:
    """Attend one absorbed query token per row to its paged latents.

    Args:
        queries: ``(rows, query_heads, 1, latent_dim)`` absorbed queries,
            ``[q_nope @ W_UK || q_pe]``.
        latent_pages: ``(pages, page_size, latent_dim)`` half-precision pool,
            already holding this step's latents.
        block_tables: ``(rows, width)`` int32 page ids; entries past a row's
            pages are ignored.
        lengths: ``(rows,)`` int32 key count per row, including this step.
        value_dim: Width of the ``c_KV`` prefix used as the value.
        max_length: Largest entry of ``lengths``, used to size the launch.
        scale: Softmax scale applied to the scores.

    Returns:
        ``(rows, query_heads, 1, value_dim)`` latent attention output in the
        query dtype, before ``W_UV``.

    Raises:
        ValueError: If the geometry or pool dtype is unsupported.
    """

    rows, query_heads, query_tokens, latent_dim = (int(size) for size in queries.shape)
    _, page_size, pool_dim = (int(size) for size in latent_pages.shape)
    heads = heads_per_group(query_heads, latent_dim, value_dim)
    if query_tokens != 1 or pool_dim != latent_dim or page_size % _TILE or not heads:
        raise ValueError("paged MLA decode attention geometry is unsupported")
    if latent_pages.dtype not in (mx.float16, mx.bfloat16):
        raise ValueError("paged MLA decode attention needs a half-precision pool")
    head_groups = query_heads // heads
    splits = splits_for(rows, head_groups, max_length)
    partial_rows = rows * query_heads * splits if splits > 1 else 1
    out_shape = (rows, query_heads, 1, value_dim)
    mma_dtype = (
        mx.bfloat16
        if mx.bfloat16 in (queries.dtype, latent_pages.dtype)
        else mx.float16
    )
    out, partial_out, partial_max, partial_sum = _kernel()(
        inputs=[
            queries,
            latent_pages,
            block_tables,
            lengths,
            _scale_array(float(scale)),
        ],
        template=[
            ("MMA", mma_dtype),
            ("Q", queries.dtype),
            ("KV", latent_pages.dtype),
            ("QUERY_HEADS", query_heads),
            ("HEADS", heads),
            ("LATENT_DIM", latent_dim),
            ("VALUE_DIM", value_dim),
            ("PAGE_SIZE", page_size),
            ("SIMDGROUPS", _SIMDGROUPS),
            ("SPLITS", splits),
        ],
        grid=(rows * head_groups * _SIMDGROUPS * _SIMD_WIDTH, splits, 1),
        threadgroup=(_SIMDGROUPS * _SIMD_WIDTH, 1, 1),
        output_shapes=[
            out_shape,
            (partial_rows * (value_dim if splits > 1 else 1),),
            (partial_rows,),
            (partial_rows,),
        ],
        output_dtypes=[queries.dtype, mx.float32, mx.float32, mx.float32],
    )
    if splits == 1:
        return out
    return merge_split_partials(
        partial_out,
        partial_max,
        partial_sum,
        output_shape=out_shape,
        dtype=queries.dtype,
        splits=splits,
    )
