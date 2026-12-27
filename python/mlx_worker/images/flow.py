"""Rectified-flow noise schedules and rotary tables shared by both models."""

from __future__ import annotations

import math
from collections.abc import Sequence

import mlx.core as mx

TIMESTEP_FEATURES = 256


def resolution_shifted_sigmas(steps: int, image_tokens: int) -> list[float]:
    """Return FLUX.2 noise levels, which stay high for longer in large images."""

    slope_10, base_10 = 8.73809524e-05, 1.89833333
    slope_200, base_200 = 0.00016927, 0.45666666
    shift_200 = slope_200 * image_tokens + base_200
    if image_tokens > 4300:
        shift = shift_200
    else:
        shift_10 = slope_10 * image_tokens + base_10
        slope = (shift_200 - shift_10) / 190.0
        shift = slope * steps + shift_200 - 200.0 * slope
    return _shifted_sigmas(steps, math.exp(shift))


def static_shifted_sigmas(steps: int, shift: float) -> list[float]:
    """Return noise levels moved toward pure noise by a fixed factor."""

    return _shifted_sigmas(steps, shift)


def _shifted_sigmas(steps: int, factor: float) -> list[float]:
    levels = [1.0 - index / steps for index in range(steps)]
    return [factor * s / (1.0 + (factor - 1.0) * s) for s in levels] + [0.0]


def timestep_features(timestep: float) -> mx.array:
    """Return ``(1, 256)`` cosine and sine features of a timestep in ``[0, 1000]``."""

    half = TIMESTEP_FEATURES // 2
    angles = timestep * mx.exp(-math.log(10_000.0) * mx.arange(half) / half)
    return mx.concatenate([mx.cos(angles), mx.sin(angles)])[None]


def rotary_table(positions: mx.array, axes: Sequence[int], base: float) -> mx.array:
    """Return the rotation of every channel pair at every position.

    Args:
        positions: ``(tokens, len(axes))`` coordinates.
        axes: Channels rotated by each coordinate.
        base: Frequency base.

    Returns:
        ``(tokens, sum(axes) // 2, 2)`` cosines and sines.
    """

    angles = mx.concatenate(
        [
            positions[:, index, None].astype(mx.float32)
            * base ** -(mx.arange(0, size, 2) / size)
            for index, size in enumerate(axes)
        ],
        axis=-1,
    )
    return mx.stack([mx.cos(angles), mx.sin(angles)], axis=-1)


def rotate(x: mx.array, table: mx.array) -> mx.array:
    """Rotate neighbouring channel pairs of ``(batch, heads, tokens, channels)``."""

    return _rotate(x, table[..., 0], table[..., 1])


@mx.compile
def _rotate(x: mx.array, cosines: mx.array, sines: mx.array) -> mx.array:
    pairs = x.reshape(*x.shape[:-1], -1, 2).astype(mx.float32)
    real, imaginary = pairs[..., 0], pairs[..., 1]
    rotated = mx.stack(
        [
            real * cosines - imaginary * sines,
            imaginary * cosines + real * sines,
        ],
        axis=-1,
    )
    return rotated.reshape(x.shape).astype(x.dtype)


def grid_positions(height: int, width: int, frame: int) -> mx.array:
    """Return ``(height * width, 3)`` frame, row, and column coordinates."""

    rows = mx.repeat(mx.arange(height), width)
    columns = mx.tile(mx.arange(width), height)
    return mx.stack([mx.full(rows.shape, frame), rows, columns], axis=-1)
