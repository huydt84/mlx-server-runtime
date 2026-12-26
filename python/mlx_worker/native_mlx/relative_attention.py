"""Metal kernel for relative-bias attention with sinks over paged KV.

The kernel source is ``kernels/relative_attention.metal``. It extends the paged
decode kernel with a learned bias per key distance, one sink logit per query
head, any number of query tokens, and rows whose oldest pages were released.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from .kv_codec import (
    QUANTIZED_DTYPE,
    WINDOW_QUANTIZED_BITS,
    quantized_width,
    rht128_transform,
)
from .metal_source import metal_header
from .paged_decode import (
    _MIN_KEYS_PER_SPLIT,
    _TARGET_THREADGROUPS,
    _merge_kernel,
    _scalar,
    simdgroups_for,
    splits_for,
)

_SIMD_WIDTH = 32
_EXACT_TOKENS = 8
_FLASH_BK = 32
_BLOCKED_MIN_KEYS_PER_SPLIT = 256
_BLOCKED_TARGET_THREADGROUPS = 128
_TILED_DTYPES = (mx.float16, QUANTIZED_DTYPE)
_RHT_WIDTHS = (25, 33)

_SOURCE = """
    threadgroup mlx_air::PagedDecodeScratch<
        SIMDGROUPS, QUERY_HEADS / KV_HEADS, HEAD_DIM> scratch;
    mlx_air::relative_paged_attention<
        P, QUERY_HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE, REL_DIM, EXTENT,
        SIMDGROUPS, SPLITS, MIN_KEYS>(
        queries, pages, block_tables, block_tables_shape[1], bases, token_rows,
        positions, rel, rel_proj, sinks, scale[0], window[0], out, partial_out, partial_max, partial_sum, scratch,
        threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup, thread_position_in_threadgroup.x);
"""

_BLOCKED_SOURCE = """
    threadgroup mlx_air::PagedDecodeScratch<
        SIMDGROUPS, QUERY_HEADS / KV_HEADS, HEAD_DIM> scratch;
    threadgroup float4 query_words[QUERY_HEADS / KV_HEADS * HEAD_DIM / 4];
    threadgroup float query_sums[QUERY_HEADS / KV_HEADS * HEAD_DIM / 32];
    threadgroup float w_tg[SIMDGROUPS * 32 * (QUERY_HEADS / KV_HEADS)];
    threadgroup half2 lut_tg[POOL_WIDTH == 25 ? 64 : 1];
    mlx_air::blocked_relative_paged_attention<
        P, QUERY_HEADS, KV_HEADS, HEAD_DIM, POOL_WIDTH, PAGE_SIZE, REL_DIM,
        EXTENT, SIMDGROUPS, SPLITS, MIN_KEYS>(
        queries, pages, block_tables, block_tables_shape[1], bases, token_rows,
        positions, rel, rel_proj, sinks, scale[0], window[0], out, partial_out,
        partial_max, partial_sum, scratch, query_words, query_sums, w_tg, lut_tg,
        threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup, thread_position_in_threadgroup.x);
"""

_FLASH_SOURCE = """
    threadgroup half k_tile[HEAD_DIM * 40];
    threadgroup half v_tile[32 * (HEAD_DIM + 8)];
    threadgroup half rp_tile[(Q_GROUPS * 8 + 32) * REL_DIM];
    mlx_air::flash_relative_paged_attention<
        P, QUERY_HEADS, KV_HEADS, HEAD_DIM, POOL_WIDTH, PAGE_SIZE, REL_DIM,
        EXTENT, Q_GROUPS>(
        queries, pages, block_tables, block_tables_shape[1], bases, q_blocks,
        rel, rel_proj, sinks, scale[0], window[0], out, k_tile, v_tile, rp_tile,
        threadgroup_position_in_grid.xy, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup, thread_position_in_threadgroup.x);
"""


@lru_cache(maxsize=2)
def _kernel(blocked: bool) -> Any:
    """Return the short-step kernel, or its variant that scores 32 keys at once."""

    return mx.fast.metal_kernel(
        name="native_blocked_relative_paged_attention"
        if blocked
        else "native_relative_paged_attention",
        input_names=[
            "queries",
            "pages",
            "block_tables",
            "bases",
            "token_rows",
            "positions",
            "rel",
            "rel_proj",
            "sinks",
            "scale",
            "window",
        ],
        output_names=["out", "partial_out", "partial_max", "partial_sum"],
        source=_BLOCKED_SOURCE if blocked else _SOURCE,
        header=metal_header("relative_attention.metal"),
    )


@lru_cache(maxsize=1)
def _flash_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_flash_relative_paged_attention",
        input_names=[
            "queries",
            "pages",
            "block_tables",
            "bases",
            "q_blocks",
            "rel",
            "rel_proj",
            "sinks",
            "scale",
            "window",
        ],
        output_names=["out"],
        source=_FLASH_SOURCE,
        header=metal_header("relative_attention.metal"),
    )


def flash_query_block_size(query_heads: int, kv_heads: int) -> int:
    """Return the query tile height used by the tiled prefill attention kernel."""

    gqa = query_heads // kv_heads
    if gqa <= 2:
        return 32
    if gqa <= 4:
        return 16
    return 8


def attends_in_tiles(tokens: int, pages: mx.array) -> bool:
    """Return whether a step of ``tokens`` tokens uses the tiled prefill kernel."""

    return tokens > _EXACT_TOKENS and pages.dtype in _TILED_DTYPES


def _supported_quantized_widths(head_dim: int) -> tuple[int, ...]:
    if head_dim == 128:
        return (
            quantized_width(head_dim, 3),
            quantized_width(head_dim, 4),
            quantized_width(head_dim, WINDOW_QUANTIZED_BITS),
        )
    if head_dim > 0 and head_dim % 32 == 0:
        return (quantized_width(head_dim, 4),)
    return ()


def _build_query_blocks(
    token_rows: mx.array, positions: mx.array, block_size: int
) -> mx.array:
    rows = [int(value) for value in token_rows.tolist()]
    pos = [int(value) for value in positions.tolist()]
    entries: list[int] = []
    start = 0
    total = len(rows)
    while start < total:
        row = rows[start]
        pos0 = pos[start]
        end = start + 1
        while (
            end < total
            and end - start < block_size
            and rows[end] == row
            and pos[end] == pos0 + (end - start)
        ):
            end += 1
        entries.extend((start, end - start, row, pos0))
        start = end
    return mx.array(entries, dtype=mx.int32).reshape(-1, 4)


def relative_paged_attention(
    queries: mx.array,
    pages: mx.array,
    block_tables: mx.array,
    bases: mx.array,
    token_rows: mx.array,
    positions: mx.array,
    rel: mx.array,
    rel_proj: mx.array,
    sinks: mx.array,
    *,
    max_length: int,
    scale: float,
    window_size: int | None = None,
    q_blocks: mx.array | None = None,
) -> mx.array:
    """Attend query tokens to paged keys with a distance bias and a sink.

    Args:
        queries: ``(tokens, query_heads, head_dim)`` float32 queries of all rows.
        pages: Page pool holding keys then values, including this step's append.
            Plain pools have shape ``(pages, page_size, 2, kv_heads, head_dim)``
            and quantized pools have ``(pages, 2, kv_heads, page_size, width)``.
        block_tables: ``(rows, width)`` int32 page ids.
        bases: ``(rows,)`` int32 position of each table's first entry.
        token_rows: ``(tokens,)`` int32 row of each query token.
        positions: ``(tokens,)`` int32 position of each query token.
        rel: ``(tokens, query_heads, rel_dim)`` float32 distance states.
        rel_proj: ``(extent, rel_dim)`` float32 distance embeddings.
        sinks: ``(tokens, query_heads)`` float32 sink logits.
        max_length: Largest key count one query can attend to.
        scale: Factor applied to the query-key product.
        window_size: Optional sliding window.
        q_blocks: Optional precomputed ``(blocks, 4)`` int32 query block
            descriptors for tiled prefill attention.

    Returns:
        ``(tokens, query_heads * head_dim)`` float32 attention output.

    Raises:
        ValueError: If the geometry is unsupported.
    """

    tokens, query_heads, head_dim = (int(size) for size in queries.shape)
    quantized = pages.dtype == QUANTIZED_DTYPE
    if quantized:
        _, kinds, kv_heads, page_size, pool_width = (int(size) for size in pages.shape)
    else:
        _, page_size, kinds, kv_heads, pool_width = (int(size) for size in pages.shape)
    extent, rel_dim = (int(size) for size in rel_proj.shape)
    simdgroups = simdgroups_for(query_heads, kv_heads, head_dim)
    valid_widths = _supported_quantized_widths(head_dim) if quantized else (head_dim,)
    if kinds != 2 or pool_width not in valid_widths or not simdgroups:
        raise ValueError("relative paged attention geometry is unsupported")
    if not 0 < rel_dim <= _SIMD_WIDTH:
        raise ValueError("relative paged attention distance width is unsupported")
    gqa = query_heads // kv_heads
    is_int8 = (
        quantized
        and head_dim == 128
        and pool_width == quantized_width(128, WINDOW_QUANTIZED_BITS)
    )
    blocked = quantized and not is_int8
    if blocked:
        while simdgroups > 1:
            lut_bytes = 256 if pool_width == 25 else 4
            blocked_bytes = (
                4
                * (
                    simdgroups * gqa * (head_dim + 34)
                    + gqa * head_dim
                    + gqa * head_dim // 32
                )
                + lut_bytes
            )
            if blocked_bytes <= 32 * 1024 and simdgroups <= 4:
                break
            simdgroups //= 2
    if (
        attends_in_tiles(tokens, pages)
        and head_dim % 8 == 0
        and head_dim <= 128
        and rel_dim % 4 == 0
        and 1 <= gqa <= 8
    ):
        block_size = flash_query_block_size(query_heads, kv_heads)
        q_groups = block_size // 8
        blocks = (
            _build_query_blocks(token_rows, positions, block_size)
            if q_blocks is None
            else q_blocks
        )
        num_blocks = int(blocks.shape[0])
        threads = q_groups * gqa * _SIMD_WIDTH
        use_rht = quantized and head_dim == 128 and pool_width in _RHT_WIDTHS
        flash_queries = rht128_transform(queries) if use_rht else queries
        out = _flash_kernel()(
            inputs=[
                flash_queries,
                pages,
                block_tables,
                bases,
                blocks.reshape(-1),
                rel,
                rel_proj,
                sinks,
                _scalar(float(scale), mx.float32),
                _scalar(int(window_size or 0), mx.int32),
            ],
            template=[
                ("P", pages.dtype),
                ("QUERY_HEADS", query_heads),
                ("KV_HEADS", kv_heads),
                ("HEAD_DIM", head_dim),
                ("POOL_WIDTH", pool_width),
                ("PAGE_SIZE", page_size),
                ("REL_DIM", rel_dim),
                ("EXTENT", extent),
                ("Q_GROUPS", q_groups),
            ],
            grid=(num_blocks * threads, kv_heads, 1),
            threadgroup=(threads, 1, 1),
            output_shapes=[(tokens, query_heads * head_dim)],
            output_dtypes=[mx.float32],
        )[0]
        return rht128_transform(out, inverse=True) if use_rht else out
    max_keys = min(max_length, window_size) if window_size else max_length
    split_rows = 1 if tokens <= _EXACT_TOKENS else tokens
    min_keys = _BLOCKED_MIN_KEYS_PER_SPLIT if blocked else _MIN_KEYS_PER_SPLIT
    splits = splits_for(
        split_rows,
        kv_heads,
        max_keys,
        min_keys=min_keys,
        threadgroups=(
            _BLOCKED_TARGET_THREADGROUPS if blocked else _TARGET_THREADGROUPS
        ),
    )
    partial_rows = tokens * query_heads * splits if splits > 1 else 1
    out_shape = (tokens, query_heads * head_dim)
    template: list[tuple[str, Any]] = [
        ("P", pages.dtype),
        ("QUERY_HEADS", query_heads),
        ("KV_HEADS", kv_heads),
        ("HEAD_DIM", head_dim),
        ("PAGE_SIZE", page_size),
        ("REL_DIM", rel_dim),
        ("EXTENT", extent),
        ("SIMDGROUPS", simdgroups),
        ("SPLITS", splits),
        ("MIN_KEYS", min_keys),
    ]
    if blocked:
        template.insert(4, ("POOL_WIDTH", pool_width))
    out, partial_out, partial_max, partial_sum = _kernel(blocked)(
        inputs=[
            queries,
            pages,
            block_tables,
            bases,
            token_rows,
            positions,
            rel,
            rel_proj,
            sinks,
            _scalar(float(scale), mx.float32),
            _scalar(int(window_size or 0), mx.int32),
        ],
        template=template,
        grid=(tokens * kv_heads * simdgroups * _SIMD_WIDTH, splits, 1),
        threadgroup=(simdgroups * _SIMD_WIDTH, 1, 1),
        output_shapes=[
            out_shape,
            (partial_rows * (head_dim if splits > 1 else 1),),
            (partial_rows,),
            (partial_rows,),
        ],
        output_dtypes=[mx.float32] * 4,
    )
    if splits == 1:
        return out
    return _merge_kernel()(
        inputs=[partial_out, partial_max, partial_sum],
        template=[("Q", mx.float32), ("HEAD_DIM", head_dim), ("SPLITS", splits)],
        grid=(tokens * query_heads * head_dim, 1, 1),
        threadgroup=(head_dim, 1, 1),
        output_shapes=[out_shape],
        output_dtypes=[mx.float32],
    )[0]
