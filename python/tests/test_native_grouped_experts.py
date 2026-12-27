from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_worker.native_mlx.grouped_experts import (
    grouped_expert_glu,
    supports_grouped_experts,
)
from mlx_worker.native_mlx.models.lfm2 import SwitchGLU

INPUTS, HIDDEN, EXPERTS, TOP_K = 256, 128, 32, 4

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the kernel needs Metal"
)


@pytest.fixture(scope="module")
def switch() -> SwitchGLU:
    mx.random.seed(0)
    layer = SwitchGLU(INPUTS, HIDDEN, EXPERTS)
    for name in ("gate_proj", "up_proj", "down_proj"):
        quantized = getattr(layer, name).to_quantized()
        quantized.scales = quantized.scales.astype(mx.bfloat16)
        quantized.biases = quantized.biases.astype(mx.bfloat16)
        setattr(layer, name, quantized)
    return layer


def _routes(run_lengths: list[int]) -> mx.array:
    """Return shuffled routes in which expert ``i`` serves ``run_lengths[i]``."""

    pairs = [index for index, length in enumerate(run_lengths) for _ in range(length)]
    order = mx.random.permutation(len(pairs), key=mx.random.key(5))
    return mx.array(pairs, dtype=mx.uint32)[order].reshape(-1, TOP_K)


@pytest.mark.parametrize(
    "run_lengths",
    [
        [1] * 32,
        [2] * 16,
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [64],
        [0, 17, 0, 0, 3],
    ],
)
def test_grouped_experts_match_one_lookup_per_pair(
    switch: SwitchGLU, run_lengths: list[int]
) -> None:
    experts = _routes(run_lengths)
    shape = (experts.shape[0], INPUTS)
    x = mx.random.normal(shape, key=mx.random.key(6)).astype(mx.bfloat16)
    expected = switch(x, experts).astype(mx.float32)
    actual = grouped_expert_glu(switch, x, experts)
    assert actual.dtype == mx.bfloat16
    assert actual.shape == expected.shape
    difference = mx.abs(actual.astype(mx.float32) - expected).max().item()
    assert difference <= 0.02 * mx.abs(expected).max().item()


def test_batch_dimensions_are_kept(switch: SwitchGLU) -> None:
    experts = _routes([3, 5, 8, 16]).reshape(2, 4, TOP_K)
    x = mx.ones((2, 4, INPUTS), dtype=mx.bfloat16)
    assert grouped_expert_glu(switch, x, experts).shape == (2, 4, TOP_K, INPUTS)


def test_unsupported_layers_keep_the_generic_path(switch: SwitchGLU) -> None:
    assert supports_grouped_experts(switch, mx.bfloat16, 64)
    assert not supports_grouped_experts(switch, mx.float32, 64)
    assert not supports_grouped_experts(switch, mx.bfloat16, 8 * EXPERTS)
    assert not supports_grouped_experts(
        SwitchGLU(INPUTS, HIDDEN, EXPERTS), mx.bfloat16, 64
    )


def test_grouped_experts_preserve_bfloat16_range_above_float16_max() -> None:
    layer = SwitchGLU(INPUTS, HIDDEN, EXPERTS)
    for name in ("gate_proj", "up_proj", "down_proj"):
        quantized = getattr(layer, name).to_quantized()
        quantized.weight = mx.full(quantized.weight.shape, 0x11111111, dtype=mx.uint32)
        scale = 1e-4 if name != "down_proj" else 1e-3
        quantized.scales = mx.full(quantized.scales.shape, scale, dtype=mx.bfloat16)
        quantized.biases = mx.zeros(quantized.biases.shape, dtype=mx.bfloat16)
        setattr(layer, name, quantized)
    experts = mx.zeros((8, TOP_K), dtype=mx.uint32)
    x = mx.full((8, INPUTS), 1e5, dtype=mx.bfloat16)

    actual = grouped_expert_glu(layer, x, experts)
    expected = layer(x, experts)
    mx.eval(actual, expected)

    assert mx.all(mx.isfinite(actual)).item()
    rel = (
        mx.abs(actual.astype(mx.float32) - expected.astype(mx.float32)).max().item()
        / mx.abs(expected.astype(mx.float32)).max().item()
    )
    assert rel < 0.05
