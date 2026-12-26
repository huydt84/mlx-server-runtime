"""Four-bit keys and values: codec, attention over them, and pool sizing."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker.native_mlx import relative_attention
from mlx_worker.native_mlx.kv_codec import quantize_kv, quantized_width
from mlx_worker.native_mlx.relative_attention import relative_paged_attention
from mlx_worker.native_mlx.windowed_cache import WindowedPagedKVCacheBackend

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="four-bit KV requires Metal"
)

_HEADS, _KV_HEADS, _PAGE, _REL = 6, 2, 8, 16


def _decode(words: np.ndarray, head_dim: int) -> np.ndarray:
    codes = words[..., : head_dim // 4, None] >> np.array([0, 4, 8, 12]) & 15
    steps = words[..., head_dim // 4 :].copy().view(np.float16).astype(np.float32)
    levels = codes.reshape(*words.shape[:-1], head_dim) - 7.5
    return (levels * np.repeat(steps, 32, axis=-1)).astype(np.float32)


def _pack_hybrid(words: mx.array) -> mx.array:
    pages, page_size, _, kv_heads, width = (int(size) for size in words.shape)
    keys = mx.transpose(words[:, :, 0], (0, 2, 1, 3)).reshape(
        pages, 1, kv_heads, page_size, width
    )
    values = mx.transpose(words[:, :, 1], (0, 2, 3, 1)).reshape(
        pages, 1, kv_heads, page_size, width
    )
    return mx.contiguous(mx.concatenate([keys, values], axis=1))


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
def test_codec_error_stays_within_half_a_step(dtype, head_dim) -> None:
    rng = np.random.default_rng(3)
    kv = rng.normal(size=(5, 2, 3, head_dim)) * 10.0 ** rng.integers(
        -2, 2, size=(5, 2, 3, 1)
    )
    kv[1, 0, 2] = 0.0

    words = np.array(quantize_kv(mx.array(kv, dtype=dtype)))

    assert words.shape == (5, 2, 3, quantized_width(head_dim))
    groups = kv.reshape(5, 2, 3, -1, 32)
    half_step = np.abs(groups).max(-1, keepdims=True) / 15
    error = np.abs(_decode(words, head_dim).reshape(groups.shape) - groups)
    assert np.all(error <= half_step * 1.01)
    assert not _decode(words, head_dim)[1, 0, 2].any()


def test_rows_encode_independently_of_their_step() -> None:
    kv = mx.random.normal((12, 2, 4, 128))

    together = quantize_kv(kv)
    apart = mx.concatenate([quantize_kv(kv[i : i + 1]) for i in range(12)])

    assert mx.array_equal(together, apart)


@pytest.mark.parametrize("head_dim", [0, 16, 48])
def test_width_rejects_partial_groups(head_dim) -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        quantized_width(head_dim)


@pytest.mark.parametrize("page_size", [8, 16, 32])
@pytest.mark.parametrize("head_dim", [32, 64, 128])
@pytest.mark.parametrize("tokens", [1, 5, 20])
@pytest.mark.parametrize("splits", [1, 4])
def test_attention_reads_quantized_pages_as_their_decoded_values(
    monkeypatch, splits, tokens, head_dim, page_size
) -> None:
    monkeypatch.setattr(relative_attention, "splits_for", lambda *_, **__: splits)
    monkeypatch.setattr(relative_attention, "_BLOCKED_MIN_KEYS_PER_SPLIT", 32)
    rng = np.random.default_rng(11)
    keys = 300
    num_pages = (keys + page_size - 1) // page_size + 4
    kv = mx.array(
        rng.normal(size=(num_pages, page_size, 2, _KV_HEADS, head_dim)),
        dtype=mx.float32,
    )
    words = quantize_kv(kv)
    hybrid = _pack_hybrid(words)
    decoded = mx.array(_decode(np.array(words), head_dim)).astype(mx.float32)
    table = mx.array(rng.permutation(num_pages)[None], dtype=mx.int32)

    def attend(pages: mx.array) -> np.ndarray:
        return np.array(
            relative_paged_attention(
                mx.array(queries),
                pages,
                table,
                mx.array([0], dtype=mx.int32),
                mx.zeros((tokens,), dtype=mx.int32),
                mx.arange(keys - tokens, keys, dtype=mx.int32),
                mx.array(rel),
                mx.array(rel_proj),
                mx.array(sinks),
                max_length=keys,
                scale=0.1,
            )
        )

    queries = rng.normal(size=(tokens, _HEADS, head_dim)).astype(np.float32)
    rel = rng.normal(size=(tokens, _HEADS, _REL)).astype(np.float32)
    rel_proj = rng.normal(size=(12, _REL)).astype(np.float32)
    sinks = rng.normal(size=(tokens, _HEADS)).astype(np.float32)

    tolerance = 5e-3 if tokens > 8 else 2e-5
    np.testing.assert_allclose(
        attend(hybrid), attend(decoded), rtol=tolerance, atol=tolerance
    )


def _backend(
    bits: int, budget_bytes: int = 16 << 20, page_size: int = _PAGE, head_dim: int = 64
) -> WindowedPagedKVCacheBackend:
    return WindowedPagedKVCacheBackend(
        num_layers=3,
        num_kv_heads=2,
        head_dim=head_dim,
        page_size=page_size,
        budget_bytes=budget_bytes,
        window_layers=frozenset((0, 2)),
        window_size=16,
        max_append_tokens=8,
        global_bits=bits,
    )


def test_only_the_global_pool_is_quantized() -> None:
    plain, quantized = _backend(16), _backend(4)

    assert quantized.bytes_per_page * 64 == plain.bytes_per_page * 18
    assert quantized.window_bytes_per_page == plain.window_bytes_per_page
    assert quantized.num_pages == plain.num_pages * 64 // 18
    for backend in (plain, quantized):
        assert backend.kv_pages[1].nbytes == backend.num_pages * backend.bytes_per_page
    assert quantized.kv_pages[0].dtype == quantized.kv_pages[2].dtype == mx.float16


def test_staged_rows_are_stored_encoded_across_write_paths() -> None:
    backend = _backend(4, page_size=8, head_dim=128)
    cache = backend.get(backend.create("r"), "r")
    width = quantized_width(128)

    aligned_kv = mx.random.normal((16, 2, 2, 128))
    reservation = backend.reserve_batch((cache,), (16,))
    for layer in range(3):
        reservation.stage_layer(layer, aligned_kv)
    reservation.commit()

    decode_kv = mx.random.normal((1, 2, 2, 128))
    reservation = backend.reserve_batch((cache,), (1,))
    for layer in range(3):
        reservation.stage_layer(layer, decode_kv)
    reservation.commit()

    scatter_kv = mx.random.normal((5, 2, 2, 128))
    reservation = backend.reserve_batch((cache,), (5,))
    for layer in range(3):
        reservation.stage_layer(layer, scatter_kv)
    reservation.commit()

    expected = quantize_kv(mx.concatenate([aligned_kv, decode_kv, scatter_kv], axis=0))
    pool = backend.kv_pages[1]
    for pos in range(22):
        page = cache.block_table[pos // 8]
        offset = pos % 8
        assert mx.array_equal(pool[page, 0, :, offset, :], expected[pos, 0])
        v_slice = pool[page, 1].reshape(2, width, 8)[:, :, offset]
        assert mx.array_equal(v_slice, expected[pos, 1])


def test_backend_rejects_unknown_bits() -> None:
    with pytest.raises(ValueError, match="KV bits"):
        _backend(8)
