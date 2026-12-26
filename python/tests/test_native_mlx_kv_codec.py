"""Quantized keys and values: 3/4/8-bit codecs, attention, and pool sizing."""

from __future__ import annotations

import math

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker.native_mlx import relative_attention
from mlx_worker.native_mlx.kv_codec import (
    WINDOW_QUANTIZED_BITS,
    quantize_kv,
    quantized_width,
    rht128_transform,
)
from mlx_worker.native_mlx.relative_attention import relative_paged_attention
from mlx_worker.native_mlx.windowed_cache import WindowedPagedKVCacheBackend

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="quantized KV requires Metal"
)

_HEADS, _KV_HEADS, _PAGE, _REL = 6, 2, 8, 16
_LLOYD3 = np.array(
    [-2.1519, -1.3439, -0.7560, -0.2451, 0.2451, 0.7560, 1.3439, 2.1519],
    dtype=np.float32,
)


def _rht_signs() -> np.ndarray:
    signs = np.empty(128, dtype=np.float32)
    for lane in range(32):
        h = ((lane * 0x85EBCA6B) ^ 0xC2B2AE35) & 0xFFFFFFFF
        h ^= h >> 16
        h = (h * 0x7FEB352D) & 0xFFFFFFFF
        h ^= h >> 15
        for bit in range(4):
            signs[lane * 4 + bit] = -1.0 if (h & (1 << bit)) else 1.0
    return signs


def _hadamard128() -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(128.0)


_RHT_SIGNS = _rht_signs()
_H128 = _hadamard128()


def _rht_forward_np(x: np.ndarray) -> np.ndarray:
    return (x * _RHT_SIGNS) @ _H128


def _rht_inverse_np(x: np.ndarray) -> np.ndarray:
    return (x @ _H128) * _RHT_SIGNS


def _decode_g32(words: np.ndarray, head_dim: int) -> np.ndarray:
    codes = words[..., : head_dim // 4, None] >> np.array([0, 4, 8, 12]) & 15
    steps = words[..., head_dim // 4 :].copy().view(np.float16).astype(np.float32)
    levels = codes.reshape(*words.shape[:-1], head_dim) - 7.5
    return (levels * np.repeat(steps, 32, axis=-1)).astype(np.float32)


def _decode_rht4(words: np.ndarray) -> np.ndarray:
    codes = words[..., :32, None] >> np.array([0, 4, 8, 12]) & 15
    steps = words[..., 32:33].copy().view(np.float16).astype(np.float32)
    rotated = (codes.reshape(*words.shape[:-1], 128) - 7.5) * steps
    return _rht_inverse_np(rotated).astype(np.float32)


def _decode_rht3(words: np.ndarray) -> np.ndarray:
    shape = words.shape[:-1]
    flat = words.reshape(-1, 25)
    out = np.empty((flat.shape[0], 128), dtype=np.float32)
    steps = flat[:, 24:25].copy().view(np.float16).astype(np.float32)
    for quad in range(32):
        word = (quad * 3) >> 2
        shift = (quad * 12) & 15
        w0 = flat[:, word].astype(np.uint32)
        if shift <= 4:
            q12 = (w0 >> shift) & 0xFFF
        else:
            w1 = flat[:, word + 1].astype(np.uint32)
            q12 = ((w0 >> shift) | (w1 << (16 - shift))) & 0xFFF
        for i in range(4):
            out[:, quad * 4 + i] = _LLOYD3[(q12 >> (3 * i)) & 7]
    return _rht_inverse_np(out * steps).reshape(*shape, 128).astype(np.float32)


def _decode_int8(words: np.ndarray) -> np.ndarray:
    shape = words.shape[:-1]
    flat = words.reshape(-1, 65)
    codes = flat[:, :64].copy().view(np.int8).astype(np.float32)
    steps = flat[:, 64:65].copy().view(np.float16).astype(np.float32)
    return (codes * steps).reshape(*shape, 128).astype(np.float32)


def _decode(words: np.ndarray, head_dim: int, bits: int) -> np.ndarray:
    if bits == 4 and head_dim != 128:
        return _decode_g32(words, head_dim)
    if bits == 4:
        return _decode_rht4(words)
    if bits == 3:
        return _decode_rht3(words)
    return _decode_int8(words)


def _pack_hybrid(words: mx.array, *, transpose_v: bool = True) -> mx.array:
    pages, page_size, _, kv_heads, width = (int(size) for size in words.shape)
    keys = mx.transpose(words[:, :, 0], (0, 2, 1, 3)).reshape(
        pages, 1, kv_heads, page_size, width
    )
    if transpose_v:
        values = mx.transpose(words[:, :, 1], (0, 2, 3, 1)).reshape(
            pages, 1, kv_heads, page_size, width
        )
    else:
        values = mx.transpose(words[:, :, 1], (0, 2, 1, 3)).reshape(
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
    if head_dim == 128:
        rotated = _rht_forward_np(kv)
        half_step = np.abs(rotated).max(-1, keepdims=True) / 15.0
        decoded_rot = _rht_forward_np(_decode_rht4(words))
        assert np.all(np.abs(decoded_rot - rotated) <= half_step * 1.02 + 1e-4)
        assert not _decode_rht4(words)[1, 0, 2].any()
    else:
        groups = kv.reshape(5, 2, 3, -1, 32)
        half_step = np.abs(groups).max(-1, keepdims=True) / 15
        error = np.abs(_decode_g32(words, head_dim).reshape(groups.shape) - groups)
        assert np.all(error <= half_step * 1.01)
        assert not _decode_g32(words, head_dim)[1, 0, 2].any()


@pytest.mark.parametrize("dtype", [mx.float16, mx.float32])
def test_three_bit_and_eight_bit_codecs_round_trip(dtype) -> None:
    rng = np.random.default_rng(5)
    kv = rng.normal(size=(5, 2, 3, 128)).astype(np.float32)
    kv[1, 0, 2] = 0.0

    words3 = np.array(quantize_kv(mx.array(kv, dtype=dtype), bits=3))
    decoded3 = _decode_rht3(words3)
    assert words3.shape == (5, 2, 3, 25)
    assert not decoded3[1, 0, 2].any()
    cos3 = np.sum(kv * decoded3, axis=-1) / (
        np.linalg.norm(kv, axis=-1) * np.linalg.norm(decoded3, axis=-1) + 1e-12
    )
    assert np.all(cos3[np.linalg.norm(kv, axis=-1) > 0] > 0.96)

    words8 = np.array(
        quantize_kv(mx.array(kv, dtype=dtype), bits=WINDOW_QUANTIZED_BITS)
    )
    decoded8 = _decode_int8(words8)
    assert words8.shape == (5, 2, 3, 65)
    assert not decoded8[1, 0, 2].any()
    half_step = np.abs(kv).max(-1, keepdims=True) / 254.0
    assert np.all(np.abs(decoded8 - kv) <= half_step * 1.02 + 1e-3)


def test_rht128_transform_is_orthogonal() -> None:
    x = mx.random.normal((7, 4, 128)).astype(mx.float32)
    recovered = rht128_transform(rht128_transform(x), inverse=True)
    np.testing.assert_allclose(np.array(recovered), np.array(x), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("bits", [3, 4, WINDOW_QUANTIZED_BITS])
def test_rows_encode_independently_of_their_step(bits) -> None:
    kv = mx.random.normal((12, 2, 4, 128))

    together = quantize_kv(kv, bits=bits)
    apart = mx.concatenate([quantize_kv(kv[i : i + 1], bits=bits) for i in range(12)])

    assert mx.array_equal(together, apart)


@pytest.mark.parametrize("head_dim", [0, 16, 48])
def test_width_rejects_partial_groups(head_dim) -> None:
    with pytest.raises(ValueError, match="divisible by 32"):
        quantized_width(head_dim)


@pytest.mark.parametrize(
    ("head_dim", "bits"),
    [(32, 4), (64, 4), (128, 4), (128, 3), (128, WINDOW_QUANTIZED_BITS)],
)
@pytest.mark.parametrize("page_size", [8, 16, 32])
@pytest.mark.parametrize("tokens", [1, 5, 20])
@pytest.mark.parametrize("splits", [1, 4])
def test_attention_reads_quantized_pages_as_their_decoded_values(
    monkeypatch, splits, tokens, page_size, head_dim, bits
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
    words = quantize_kv(kv, bits=bits)
    packed = _pack_hybrid(words, transpose_v=(bits != WINDOW_QUANTIZED_BITS))
    decoded = mx.array(_decode(np.array(words), head_dim, bits)).astype(mx.float32)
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

    tolerance = 5e-3 if tokens > 8 else (2e-3 if head_dim == 128 else 2e-5)
    np.testing.assert_allclose(
        attend(packed), attend(decoded), rtol=tolerance, atol=tolerance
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


def test_only_the_global_pool_is_quantized_for_small_head_dim() -> None:
    plain, quantized = _backend(16), _backend(4)

    assert quantized.bytes_per_page * 64 == plain.bytes_per_page * 18
    assert quantized.window_bytes_per_page == plain.window_bytes_per_page
    assert quantized.num_pages == plain.num_pages * 64 // 18
    for backend in (plain, quantized):
        assert backend.kv_pages[1].nbytes == backend.num_pages * backend.bytes_per_page
    assert quantized.kv_pages[0].dtype == quantized.kv_pages[2].dtype == mx.float16


@pytest.mark.parametrize(("bits", "expected_width"), [(4, 33), (3, 25)])
def test_128_dim_quantized_backend_uses_compact_global_and_int8_window(
    bits, expected_width
) -> None:
    plain = _backend(16, head_dim=128)
    quantized = _backend(bits, head_dim=128)

    assert quantized.bytes_per_page * 128 == plain.bytes_per_page * expected_width
    assert quantized.window_bytes_per_page * 128 == plain.window_bytes_per_page * 65
    assert quantized.kv_pages[1].dtype == mx.uint16
    assert quantized.kv_pages[0].dtype == quantized.kv_pages[2].dtype == mx.uint16


@pytest.mark.parametrize("bits", [3, 4])
def test_staged_rows_are_stored_encoded_across_write_paths(bits) -> None:
    backend = _backend(bits, page_size=8, head_dim=128)
    cache = backend.get(backend.create("r"), "r")
    width = quantized_width(128, bits)
    win_width = quantized_width(128, WINDOW_QUANTIZED_BITS)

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

    all_kv = mx.concatenate([aligned_kv, decode_kv, scatter_kv], axis=0)
    expected = quantize_kv(all_kv, bits=bits)
    expected_win = quantize_kv(all_kv, bits=WINDOW_QUANTIZED_BITS)
    pool = backend.kv_pages[1]
    win_pool = backend.kv_pages[0]
    for pos in range(22):
        page = cache.block_table[pos // 8]
        offset = pos % 8
        assert mx.array_equal(pool[page, 0, :, offset, :], expected[pos, 0])
        v_slice = pool[page, 1].reshape(2, width, 8)[:, :, offset]
        assert mx.array_equal(v_slice, expected[pos, 1])
    for pos in range(cache.window_base, 22):
        rel_pos = pos - cache.window_base
        wpage = cache.window_table[rel_pos // 8]
        woff = rel_pos % 8
        assert win_pool.shape[-1] == win_width
        assert mx.array_equal(win_pool[wpage, :, :, woff, :], expected_win[pos])


def test_backend_rejects_unknown_bits() -> None:
    with pytest.raises(ValueError, match="KV bits"):
        _backend(8)


def test_max_window_requests_bounds_windowed_pool_reservation() -> None:
    budget = 2 << 30
    shared = WindowedPagedKVCacheBackend(
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        page_size=16,
        budget_bytes=budget,
        window_layers=frozenset(i for i in range(48) if i % 6 != 5),
        window_size=1024,
        max_append_tokens=1024,
        global_bits=3,
        max_window_requests=16,
    )
    single = WindowedPagedKVCacheBackend(
        num_layers=48,
        num_kv_heads=8,
        head_dim=128,
        page_size=16,
        budget_bytes=budget,
        window_layers=frozenset(i for i in range(48) if i % 6 != 5),
        window_size=1024,
        max_append_tokens=1024,
        global_bits=3,
        max_window_requests=1,
    )

    assert single.num_window_pages == single.window_pages_for(2048)
    assert single.num_window_pages < shared.num_window_pages
    assert single.num_pages * single.page_size > 131_072
