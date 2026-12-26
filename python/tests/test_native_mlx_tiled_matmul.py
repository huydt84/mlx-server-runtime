"""Tiled products, block rotations, and tiered embeddings against NumPy."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker.native_mlx.inkling2_kernels import row_products
from mlx_worker.native_mlx.packed_matmul import plan_experts, single_token_plan
from mlx_worker.native_mlx.tiled_matmul import (
    LEVELS3,
    LEVELS4,
    LEVELS5,
    BlockRotation,
    TiledBank,
    TiledExperts,
    TiledMatrix,
    decode_embedding,
    expand_book,
    gated_products,
)

from .tiled_weights import (
    decode_stream,
    level_matrix,
    level_table,
    pack_rows,
    pack_streams,
    random_book,
    random_rotation,
    rotate,
    trellis_matrix,
)

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="tiled kernels require Metal"
)

_WIDTH = 1152
_TOKENS = (1, 3, 8, 9, 12, 20, 45, 70)


def _inputs(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.normal(size=shape).astype(np.float16)


def _bank(rng: np.random.Generator) -> tuple[TiledBank, list[tuple[int, np.ndarray]]]:
    book = random_book(rng)
    matrices = []
    dense = []
    for fmt, bits, rows, source in (
        (LEVELS4, 4, 64, 0),
        (LEVELS5, 5, 32, 1),
        (LEVELS3, 3, 96, 0),
    ):
        codes, scales, weights = level_matrix(rng, rows, _WIDTH, bits)
        matrices.append(
            TiledMatrix(fmt, rows, mx.array(codes), mx.array(scales), source)
        )
        dense.append((source, weights))
    for bits in (4, 5, 6, 7, 8):
        codes, weights = trellis_matrix(rng, 32, _WIDTH, bits, book)
        scales = rng.uniform(0.01, 0.03, size=32).astype(np.float16)
        matrices.append(TiledMatrix(bits, 32, mx.array(codes), mx.array(scales), 1))
        dense.append((1, weights * scales[:, None]))
    return TiledBank(_WIDTH, matrices, expand_book(mx.array(book))), dense


@pytest.mark.parametrize("tokens", _TOKENS)
def test_dense_bank_multiplies_every_format(tokens: int) -> None:
    rng = np.random.default_rng(0)
    bank, dense = _bank(rng)
    x = _inputs(rng, 2, tokens, _WIDTH)

    y = np.array(bank(mx.array(x)))

    expected = np.concatenate(
        [x[source].astype(np.float64) @ weights.T for source, weights in dense], axis=1
    )
    np.testing.assert_allclose(y, expected, atol=4e-3 * np.abs(expected).max())


def test_short_steps_do_not_depend_on_their_token_count() -> None:
    rng = np.random.default_rng(1)
    bank, _ = _bank(rng)
    x = mx.array(_inputs(rng, 2, 8, _WIDTH))

    whole = bank(x)

    for size in (1, 2, 3, 5):
        parts = [bank(x[:, first : first + size]) for first in range(0, 8, size)]
        assert mx.array_equal(whole, mx.concatenate(parts)).item()


@pytest.mark.parametrize("tokens", (1, 4, 8, 40, 120))
@pytest.mark.parametrize("side", (0, 1))
def test_experts_multiply_their_own_slots(tokens: int, side: int) -> None:
    rng = np.random.default_rng(2)
    count, rows, top = 6, 64, 3
    book = random_book(rng)
    payload, dense = [], []
    layout = np.zeros((count, 4), dtype=np.uint32)
    scales = rng.uniform(0.01, 0.03, size=(count, rows)).astype(np.float16)
    offset = 0
    for expert in range(count):
        bits = 4 + expert % 5
        codes, weights = trellis_matrix(rng, rows, _WIDTH, bits, book)
        layout[expert, side], layout[expert, 2 + side] = bits, offset
        payload.append(codes)
        dense.append(weights * scales[expert][:, None])
        offset += codes.size
    experts = TiledExperts(
        _WIDTH,
        rows,
        mx.array(np.concatenate(payload)),
        mx.array(scales),
        mx.array(layout),
        side,
        expand_book(mx.array(book)),
    )
    chosen = np.stack([rng.permutation(count)[:top] for _ in range(tokens)])
    slots = mx.array(chosen.reshape(-1).astype(np.uint32))
    plan = (
        single_token_plan(top)
        if tokens == 1
        else plan_experts(slots, count, tokens, block_tokens=experts.block_tokens)
    )
    x = _inputs(rng, tokens, _WIDTH)

    y = np.array(experts(mx.array(x), slots, plan, x_div=top))

    expected = np.stack(
        [
            dense[expert] @ x[slot // top].astype(np.float64)
            for slot, expert in enumerate(chosen.reshape(-1))
        ]
    )
    np.testing.assert_allclose(y, expected, atol=4e-3 * np.abs(expected).max())


@pytest.mark.parametrize("tokens", (1, 3, 8, 20, 70))
def test_bank_adds_a_low_rank_correction_of_the_gated_input(tokens: int) -> None:
    rng = np.random.default_rng(7)
    rank, rows = 32, 96
    bank, dense = _bank(rng)
    x = _inputs(rng, 2, tokens, _WIDTH)
    raw = rng.normal(size=(tokens, _WIDTH)).astype(np.float32)
    columns = rng.normal(size=(tokens, _WIDTH + 5)).astype(np.float32)
    up = (rng.normal(size=(rows, rank)) * 0.1).astype(np.float16)
    down = (rng.normal(size=(rank, _WIDTH)) * 0.1).astype(np.float16)

    low = gated_products(mx.array(raw), mx.array(down), (mx.array(columns), 5))
    y = np.array(bank(mx.array(x), (mx.array(up), low)))

    gated = raw / (1.0 + np.exp(-columns[:, 5:]))
    expected = np.concatenate(
        [x[source].astype(np.float64) @ weights.T for source, weights in dense], axis=1
    )
    expected[:, :rows] += gated @ down.T.astype(np.float64) @ up.T
    np.testing.assert_allclose(y, expected, atol=4e-3 * np.abs(expected).max())


def test_fused_correction_equals_separate_row_products_bit_for_bit() -> None:
    rng = np.random.default_rng(9)
    bank, _ = _bank(rng)
    x = mx.array(_inputs(rng, 2, 5, _WIDTH))
    raw = mx.array(rng.normal(size=(5, _WIDTH)).astype(np.float32))
    up = mx.array(rng.normal(size=(96, 32)).astype(np.float16))
    down = mx.array(rng.normal(size=(32, _WIDTH)).astype(np.float16))

    low = gated_products(raw, down)
    fused = bank(x, (up, low))

    assert mx.array_equal(low, row_products(raw, down)).item()
    separate = bank(x).at[:, :96].add(row_products(low, up))
    assert mx.array_equal(fused, separate).item()
    with pytest.raises(ValueError, match="rank"):
        bank(x, (up[:, :16], low[:, :16]))


def test_malformed_tiles_are_rejected() -> None:
    rng = np.random.default_rng(3)
    codes, scales, _ = level_matrix(rng, 32, _WIDTH, 4)
    book = expand_book(mx.array(random_book(rng)))
    with pytest.raises(ValueError, match="whole tiles"):
        TiledBank(
            _WIDTH, [TiledMatrix(LEVELS4, 64, mx.array(codes), mx.array(scales))], book
        )
    with pytest.raises(ValueError, match="multiple of 576"):
        TiledBank(640, [TiledMatrix(8, 32, mx.array(codes), mx.array(scales))], book)
    alphas = mx.zeros((1, 32), dtype=mx.float16)
    for record, message in (
        ([9, 9, 0, 0], "bit count"),
        ([4, 4, 1 << 20, 0], "outside the payload"),
    ):
        with pytest.raises(ValueError, match=message):
            layout = mx.array([record], dtype=mx.uint32)
            TiledExperts(_WIDTH, 32, mx.array(codes), alphas, layout, 0, book)


@pytest.mark.parametrize(("width", "blocks"), [(2304, 9), (3072, 3), (576, 9)])
def test_rotation_matches_its_matrix(width: int, blocks: int) -> None:
    rng = np.random.default_rng(4)
    signs, factor = random_rotation(rng, width, blocks)
    rotation = BlockRotation(mx.array(signs), mx.array(factor))
    x = rng.normal(size=(2, 5, width)).astype(np.float32)

    plain = rotation(mx.array(x))

    np.testing.assert_allclose(np.array(plain), rotate(x, signs, factor), atol=5e-3)
    np.testing.assert_allclose(
        np.array(rotation.inverse(mx.array(rotate(x[0], signs, factor)))),
        x[0],
        atol=1e-4,
    )


def test_rotation_gates_its_input() -> None:
    rng = np.random.default_rng(5)
    width = 1152
    signs, factor = random_rotation(rng, width, 9)
    rotation = BlockRotation(mx.array(signs), mx.array(factor))
    x = rng.normal(size=(1, 3, width)).astype(np.float32)
    columns = rng.normal(size=(3, width + 7)).astype(np.float32)

    rotated = rotation(mx.array(x), gate=(mx.array(columns), 7))

    gated = x / (1.0 + np.exp(-columns[:, 7:]))
    np.testing.assert_allclose(
        np.array(rotated), rotate(gated, signs, factor), atol=5e-3
    )

    pair = rng.normal(size=(1, 3, 2 * width)).astype(np.float32)
    soft = rotation(mx.array(pair), soft_caps=mx.array([4.0, 25.0]))

    gate, up = pair[..., :width], pair[..., width:]
    product = 4.0 * np.tanh(gate / 4.0) / (1.0 + np.exp(-gate))
    product = product * 25.0 * np.tanh(up / 25.0)
    np.testing.assert_allclose(
        np.array(soft), rotate(product, signs, factor), atol=5e-3
    )


def test_embedding_decodes_every_tier() -> None:
    rng = np.random.default_rng(6)
    book = random_book(rng)
    rows = 8
    codes4 = rng.integers(0, 16, size=(rows, _WIDTH))
    codes3 = rng.integers(0, 8, size=(rows, _WIDTH))
    bits = rng.integers(0, 2, size=(rows, _WIDTH // 576, 144 * 7), dtype=np.int64)
    scales = rng.uniform(0.01, 0.03, size=(2, rows, _WIDTH // 128)).astype(np.float16)
    stream_scales = rng.uniform(0.01, 0.03, size=rows).astype(np.float16)
    plain = rng.normal(size=(rows, _WIDTH)).astype(np.float32)
    tables = {
        "tiers": np.repeat(np.arange(4), rows).astype(np.uint8),
        "rows": np.tile(np.arange(rows), 4).astype(np.uint32),
        "codes4": pack_rows(codes4, 4),
        "scales4": scales[0],
        "codes3": pack_rows(codes3, 3),
        "scales3": scales[1],
        "streams": pack_streams(bits),
        "stream_scales": stream_scales,
        "plain": plain,
        "book": expand_book(mx.array(book)),
    }
    order = rng.permutation(4 * rows)

    decoded = decode_embedding(
        mx.array(order), {name: mx.array(value) for name, value in tables.items()}, 1152
    )

    streams = decode_stream(bits, book, 7).reshape(rows, _WIDTH)
    expected = np.concatenate(
        [
            level_table(4)[codes4] * np.repeat(scales[0], 128, axis=1),
            level_table(3)[codes3] * np.repeat(scales[1], 128, axis=1),
            streams * stream_scales[:, None],
            plain,
        ]
    )[order]
    np.testing.assert_allclose(np.array(decoded), expected, atol=2e-4)
