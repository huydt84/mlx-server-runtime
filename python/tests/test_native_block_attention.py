from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_worker.native_mlx.block_attention import (
    block_diffusion_attention,
    supports_block_attention,
)

QUERY_HEADS, KV_HEADS, HEAD_DIM, PAGE = 16, 4, 128, 32

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the kernel needs Metal"
)


def _pool(pages: int, seed: int) -> mx.array:
    shape = (pages, PAGE, KV_HEADS, HEAD_DIM)
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(mx.bfloat16)


def _reference(queries, keys, values, table, length, scale):
    pages = mx.array(table[: -(-length // PAGE)])
    shape = (1, -1, KV_HEADS, HEAD_DIM)
    dense = [
        pool[pages].reshape(shape)[:, :length].swapaxes(1, 2).astype(mx.float32)
        for pool in (keys, values)
    ]
    return mx.fast.scaled_dot_product_attention(
        queries.astype(mx.float32), *dense, scale=scale
    )


@pytest.mark.parametrize(
    "lengths", [(32,), (64,), (96, 32), (1056,), (8192,), (2080, 32, 640, 4096)]
)
def test_block_attention_matches_dense_attention(lengths: tuple[int, ...]) -> None:
    pages = sum(-(-length // PAGE) for length in lengths) + 3
    keys, values = _pool(pages, 1), _pool(pages, 2)
    order = mx.random.permutation(pages, key=mx.random.key(3)).tolist()
    width = max(-(-length // PAGE) for length in lengths)
    tables = []
    for length in lengths:
        used = [order.pop() for _ in range(-(-length // PAGE))]
        tables.append(used + [0] * (width - len(used)))
    queries = mx.random.normal(
        (len(lengths), QUERY_HEADS, PAGE, HEAD_DIM), key=mx.random.key(4)
    ).astype(mx.bfloat16)
    scale = HEAD_DIM**-0.5
    output = block_diffusion_attention(
        queries,
        keys,
        values,
        mx.array(tables, dtype=mx.int32),
        mx.array(lengths, dtype=mx.int32),
        max_length=max(lengths),
        scale=scale,
    )
    assert output.shape == queries.shape
    assert output.dtype == queries.dtype
    for row, length in enumerate(lengths):
        expected = _reference(
            queries[row : row + 1], keys, values, tables[row], length, scale
        )
        error = mx.abs(output[row : row + 1].astype(mx.float32) - expected).max()
        assert error.item() < 0.02


def test_unsupported_geometry_is_rejected() -> None:
    assert supports_block_attention(16, 4, 128, 32)
    assert not supports_block_attention(16, 0, 128, 32)
    assert not supports_block_attention(16, 4, 100, 32)
    assert not supports_block_attention(16, 4, 128, 12)
    pool = _pool(1, 1).astype(mx.float32)
    with pytest.raises(ValueError, match="half-precision"):
        block_diffusion_attention(
            mx.zeros((1, QUERY_HEADS, PAGE, HEAD_DIM)),
            pool,
            pool,
            mx.zeros((1, 1), dtype=mx.int32),
            mx.array([PAGE], dtype=mx.int32),
            max_length=PAGE,
            scale=1.0,
        )


def test_block_attention_preserves_bfloat16_range_above_float16_max() -> None:
    queries = mx.full((1, QUERY_HEADS, PAGE, HEAD_DIM), 0.1, dtype=mx.bfloat16)
    keys = mx.full((1, PAGE, KV_HEADS, HEAD_DIM), 0.1, dtype=mx.bfloat16)
    values = mx.full((1, PAGE, KV_HEADS, HEAD_DIM), 1e5, dtype=mx.bfloat16)
    output = block_diffusion_attention(
        queries,
        keys,
        values,
        mx.zeros((1, 1), dtype=mx.int32),
        mx.array([PAGE], dtype=mx.int32),
        max_length=PAGE,
        scale=HEAD_DIM**-0.5,
    )
    mx.eval(output)
    assert mx.all(mx.isfinite(output)).item()
    assert mx.allclose(
        output.astype(mx.float32), mx.full(output.shape, 1e5), rtol=2e-2
    ).item()
