from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from mlx import nn

from mlx_worker.images import autoencoder, flow, kernels
from mlx_worker.images.weights import DENSE_TOKENS, Projection

pytestmark = pytest.mark.skipif(
    not mx.metal.is_available(), reason="the kernels need Metal"
)


def _difference(actual, expected) -> float:
    return mx.abs(actual.astype(mx.float32) - expected).max().item()


def test_rotated_heads_match_complex_multiplication() -> None:
    x = mx.random.normal((2, 12, 3, 16), key=mx.random.key(1))
    table = flow.rotary_table(flow.grid_positions(3, 4, frame=2), (4, 4, 8), 100.0)
    pairs = x.transpose(0, 2, 1, 3).reshape(2, 3, 12, 8, 2)
    values = pairs[..., 0] + 1j * pairs[..., 1]
    turned = values * (table[..., 0] + 1j * table[..., 1])
    expected = mx.stack([mx.real(turned), mx.imag(turned)], axis=-1)
    actual = kernels.rotate_heads(x, table)
    assert actual.shape == (2, 3, 12, 16)
    assert _difference(actual, expected.reshape(2, 3, 12, 16)) < 1e-5
    assert kernels.rotate_heads(x.astype(mx.bfloat16), table).dtype == mx.bfloat16


@pytest.mark.parametrize("size", [(16, 16), (17, 31), (40, 24)])
def test_group_normalization_matches_mlx(size: tuple[int, int]) -> None:
    x = 3 + 2 * mx.random.normal((1, *size, 64), key=mx.random.key(2))
    norm = autoencoder._norm(64)
    norm.weight = mx.random.normal((64,), key=mx.random.key(3))
    norm.bias = mx.random.normal((64,), key=mx.random.key(4))
    actual = autoencoder._normalize_silu(norm, x)
    assert _difference(actual, nn.silu(norm(x))) < 1e-4


def test_group_statistics_rejects_batch_other_than_one() -> None:
    with pytest.raises(ValueError, match="batch size 1"):
        kernels.group_statistics(mx.zeros((2, 8, 8, 64)))


@pytest.mark.parametrize("rows", [5, 8, 9, 24])
def test_convolution_in_bands_matches_a_whole_convolution(
    monkeypatch: pytest.MonkeyPatch, rows: int
) -> None:
    convolution = autoencoder._Convolution(4, 6)
    x = mx.random.normal((1, rows, 7, 4), key=mx.random.key(5))
    whole = convolution(x)
    monkeypatch.setattr(autoencoder, "BAND_ROWS", 4)
    assert _difference(convolution(x), whole) < 1e-5


@pytest.mark.parametrize("tokens", [DENSE_TOKENS - 1, DENSE_TOKENS])
def test_packed_projection_matches_its_unpacked_weights(tokens: int) -> None:
    layer = Projection(128, 64).to_quantized(group_size=64, bits=4)
    weight = mx.dequantize(layer.weight, layer.scales, layer.biases, 64, 4)
    x = mx.random.normal((1, tokens, 128), key=mx.random.key(6))
    assert _difference(layer(x), x @ weight.T + layer.bias) < 1e-4
