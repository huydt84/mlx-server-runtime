"""Metal kernel for block-diffusion attention over the paged KV pool.

The kernel source is ``kernels/block_diffusion_attention.metal``.

Every denoising pass attends all tokens of the active block to the finalized
prefix and to the block itself. Both live in the row's pages, so the kernel
follows the block table once and needs neither a mask nor a dense copy of the
prefix. A threadgroup serves eight block tokens for all query heads that share
a KV head and reuses each loaded key and value for the 32 query vectors that
makes with four query heads per KV head.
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
_TOKENS_PER_GROUP = 8
_THREADGROUP_MEMORY_BYTES = 32 * 1024

_SOURCE = """
    threadgroup mlx_air::BlockAttentionScratch<
        MMA, TOKENS * (QUERY_HEADS / KV_HEADS), HEAD_DIM, SIMDGROUPS> scratch;
    mlx_air::block_diffusion_attention<
        MMA, Q, KV, BLOCK, TOKENS, QUERY_HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE,
        SIMDGROUPS, SPLITS>(
        queries, key_pages, value_pages, block_tables, block_tables_shape[1],
        lengths, scale[0], out, partial_out, partial_max, partial_sum, scratch,
        threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup, thread_position_in_threadgroup.x);
"""


@lru_cache(maxsize=1)
def _kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_block_diffusion_attention",
        input_names=[
            "queries",
            "key_pages",
            "value_pages",
            "block_tables",
            "lengths",
            "scale",
        ],
        output_names=["out", "partial_out", "partial_max", "partial_sum"],
        source=_SOURCE,
        header=metal_header("block_diffusion_attention.metal"),
    )


@lru_cache(maxsize=16)
def _scale_array(value: float) -> mx.array:
    return mx.array([value], dtype=mx.float32)


def supports_block_attention(
    query_heads: int, kv_heads: int, head_dim: int, block_size: int
) -> bool:
    """Return whether the kernel handles this attention geometry."""

    if kv_heads <= 0 or query_heads % kv_heads or block_size % _TOKENS_PER_GROUP:
        return False
    if head_dim % (_TILE * _SIMDGROUPS):
        return False
    vectors = _TOKENS_PER_GROUP * (query_heads // kv_heads)
    scratch = vectors * (2 * head_dim + 4 * _SIMDGROUPS * _TILE + 12)
    return scratch <= _THREADGROUP_MEMORY_BYTES


def block_diffusion_attention(
    queries: mx.array,
    key_pages: mx.array,
    value_pages: mx.array,
    block_tables: mx.array,
    lengths: mx.array,
    *,
    max_length: int,
    scale: float,
) -> mx.array:
    """Attend every token of each row's block to all of the row's paged keys.

    Args:
        queries: ``(rows, query_heads, block, head_dim)`` block queries.
        key_pages: ``(pages, page_size, kv_heads, head_dim)`` half-precision
            key pool, already holding the block's keys.
        value_pages: Value pool with the shape and dtype of ``key_pages``.
        block_tables: ``(rows, width)`` int32 page ids; entries past a row's
            pages are ignored.
        lengths: ``(rows,)`` int32 key count per row, including the block.
        max_length: Largest entry of ``lengths``, used to size the launch.
        scale: Softmax scale applied to the scores.

    Returns:
        Attention output with the shape and dtype of ``queries``.

    Raises:
        ValueError: If the geometry or pool dtype is unsupported.
    """

    rows, query_heads, block, head_dim = (int(size) for size in queries.shape)
    _, page_size, kv_heads, pool_dim = (int(size) for size in key_pages.shape)
    if (
        pool_dim != head_dim
        or page_size % _TILE
        or not supports_block_attention(query_heads, kv_heads, head_dim, block)
    ):
        raise ValueError("block-diffusion attention geometry is unsupported")
    if key_pages.dtype != value_pages.dtype or key_pages.dtype not in (
        mx.float16,
        mx.bfloat16,
    ):
        raise ValueError("block-diffusion attention needs one half-precision pool")
    groups = kv_heads * block // _TOKENS_PER_GROUP
    splits = splits_for(rows, groups, max_length)
    vectors = rows * query_heads * block
    partial_rows = vectors * splits if splits > 1 else 1
    mma_dtype = (
        mx.bfloat16 if mx.bfloat16 in (queries.dtype, key_pages.dtype) else mx.float16
    )
    out, partial_out, partial_max, partial_sum = _kernel()(
        inputs=[
            queries,
            key_pages,
            value_pages,
            block_tables,
            lengths,
            _scale_array(float(scale)),
        ],
        template=[
            ("MMA", mma_dtype),
            ("Q", queries.dtype),
            ("KV", key_pages.dtype),
            ("BLOCK", block),
            ("TOKENS", _TOKENS_PER_GROUP),
            ("QUERY_HEADS", query_heads),
            ("KV_HEADS", kv_heads),
            ("HEAD_DIM", head_dim),
            ("PAGE_SIZE", page_size),
            ("SIMDGROUPS", _SIMDGROUPS),
            ("SPLITS", splits),
        ],
        grid=(rows * groups * _SIMDGROUPS * _SIMD_WIDTH, splits, 1),
        threadgroup=(_SIMDGROUPS * _SIMD_WIDTH, 1, 1),
        output_shapes=[
            queries.shape,
            (partial_rows * (head_dim if splits > 1 else 1),),
            (partial_rows,),
            (partial_rows,),
        ],
        output_dtypes=[queries.dtype, mx.float32, mx.float32, mx.float32],
    )
    if splits == 1:
        return out
    merged = merge_split_partials(
        partial_out,
        partial_max,
        partial_sum,
        output_shape=(rows, query_heads * block, 1, head_dim),
        dtype=queries.dtype,
        splits=splits,
    )
    return merged.reshape(queries.shape)
