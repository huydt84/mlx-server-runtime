"""NumPy encoder layout and decoder of tiled weights, written from the format."""

from __future__ import annotations

import numpy as np

LEVELS = {
    3: (0.2451, 0.7560, 1.3439, 2.1519),
    4: (0.1284, 0.3880, 0.6568, 0.9423, 1.2562, 1.6180, 2.0690, 2.7326),
    5: (
        *(0.0659, 0.1981, 0.3314, 0.4667, 0.6049, 0.7471, 0.8946, 1.0488),
        *(1.2118, 1.3863, 1.5762, 1.7872, 2.0287, 2.3177, 2.6911, 3.2607),
    ),
}
"""Positive half of each symmetric level table by bits per weight."""

BOOK_DIVISOR = 36.0
STREAM_SYMBOLS = 144
_PLANES = {4: (8,), 5: (8, 2), 6: (8, 4), 7: (8, 4, 2), 8: (16,)}


def level_table(bits: int) -> np.ndarray:
    """Return the ascending levels of one level format."""

    half = np.array(LEVELS[bits], dtype=np.float64)
    return np.concatenate([-half[::-1], half])


def random_book(rng: np.random.Generator) -> np.ndarray:
    """Return a random trellis codebook."""

    return rng.integers(1, 90, size=(1024, 4), dtype=np.int8)


def codewords(windows: np.ndarray, book: np.ndarray) -> np.ndarray:
    """Return the four weights named by each 16-bit trellis window."""

    x = windows.astype(np.uint32)
    x ^= x >> 8
    x = x * 0x88B5 & 0xFFFF
    x ^= x >> 7
    x = x * 0xDB2D & 0xFFFF
    x ^= x >> 9
    base = book[x & 1023].astype(np.float64)
    turn = (np.arange(4) + (x >> 14)[..., None]) % 4
    signs = 1.0 - 2.0 * ((x[..., None] >> (10 + np.arange(4))) & 1)
    return np.take_along_axis(base, turn, axis=-1) * signs / BOOK_DIVISOR


def decode_stream(bits: np.ndarray, book: np.ndarray, width: int) -> np.ndarray:
    """Decode tail-biting streams.

    Args:
        bits: ``(..., 144 * width)`` bits, first bit first.
        book: Trellis codebook.
        width: Bits per symbol.

    Returns:
        ``(..., 576)`` weights.
    """

    size = bits.shape[-1]
    ends = (np.arange(STREAM_SYMBOLS) + 1) * width
    positions = (ends[:, None] - 16 + np.arange(16)) % size
    windows = (bits[..., positions] << np.arange(15, -1, -1)).sum(axis=-1)
    return codewords(windows, book).reshape(*bits.shape[:-1], -1)


def trellis_matrix(
    rng: np.random.Generator, rows: int, columns: int, width: int, book: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return tiled codes of random streams and the unscaled weights."""

    streams = columns // 576
    bits = rng.integers(0, 2, size=(rows, streams, 144 * width), dtype=np.int64)
    halves = bits.reshape(rows, -1, 16) << np.arange(15, -1, -1)
    halfwords = halves.sum(axis=-1).astype(np.uint16).reshape(rows, -1, width)
    tiles = halfwords.reshape(rows // 32, 32, -1, width).transpose(0, 2, 1, 3)
    planes = []
    start = 0
    for size in _PLANES[width]:
        plane = tiles[..., start : start + size // 2]
        if size >= 4:
            plane = plane.reshape(*plane.shape[:-1], -1, 2)[..., ::-1]
        planes.append(plane.reshape(*tiles.shape[:2], -1))
        start += size // 2
    codes = np.ascontiguousarray(np.concatenate(planes, axis=-1)).reshape(-1)
    weights = decode_stream(bits, book, width).reshape(rows, columns)
    return codes.view(np.uint8), weights


def level_matrix(
    rng: np.random.Generator, rows: int, columns: int, bits: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return tiled codes, tiled scales, and the scaled weights."""

    codes = rng.integers(0, 1 << bits, size=(rows, columns))
    group = 64 if bits == 5 else 128
    scales = rng.uniform(0.01, 0.03, size=(rows, columns // group)).astype(np.float16)
    weights = level_table(bits)[codes] * np.repeat(scales, group, axis=1)
    cell = {3: 128, 4: 32, 5: 64}[bits]
    tiles = codes.reshape(rows // 32, 32, columns // cell, cell).transpose(0, 2, 1, 3)
    if bits == 4:
        planes = [_pack(tiles, 4)]
    elif bits == 5:
        low, high = tiles & 15, tiles >> 4
        planes = [_pack(low[..., :32], 4), _pack(low[..., 32:], 4), _pack(high, 1)]
    else:
        low, high = tiles & 3, tiles >> 2
        planes = [_pack(low[..., :64], 2), _pack(low[..., 64:], 2), _pack(high, 1)]
    packed = np.concatenate(
        [plane.reshape(*tiles.shape[:2], -1) for plane in planes], axis=-1
    )
    tiled_scales = scales.reshape(rows // 32, 32, -1).transpose(0, 2, 1)
    return packed.reshape(-1), np.ascontiguousarray(tiled_scales).reshape(-1), weights


def pack_rows(codes: np.ndarray, bits: int) -> np.ndarray:
    """Pack codes of plain rows, least significant bit first."""

    return _pack(codes, bits)


def pack_streams(bits: np.ndarray) -> np.ndarray:
    """Pack stream bits into bytes, most significant bit first."""

    return np.packbits(bits.astype(np.uint8), axis=-1)


def rotate(x: np.ndarray, signs: np.ndarray, factor: np.ndarray) -> np.ndarray:
    """Rotate ``(..., blocks * length)`` vectors into the stored basis."""

    blocks = len(factor)
    length = x.shape[-1] // blocks
    parity = np.arange(length)[:, None] & np.arange(length)
    hadamard = 1.0 - 2.0 * (np.bitwise_count(parity) & 1)
    split = (x * signs).reshape(*x.shape[:-1], blocks, length)
    return (factor @ split @ hadamard / np.sqrt(length)).reshape(x.shape)


def random_rotation(
    rng: np.random.Generator, width: int, blocks: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return random signs and a random orthogonal block matrix."""

    signs = rng.choice([-1.0, 1.0], size=width).astype(np.float32)
    factor, _ = np.linalg.qr(rng.normal(size=(blocks, blocks)))
    return signs, factor.astype(np.float32)


def _pack(codes: np.ndarray, bits: int) -> np.ndarray:
    expanded = (codes[..., None] >> np.arange(bits)) & 1
    flat = expanded.reshape(*codes.shape[:-1], -1).astype(np.uint8)
    return np.packbits(flat, axis=-1, bitorder="little")
