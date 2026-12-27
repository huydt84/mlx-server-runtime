"""Loads the components of an image-generation checkpoint."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from pathlib import Path

import mlx.core as mx
from mlx import nn

DENSE_TOKENS = 512
"""Tokens from which a dense product repays unpacking the weights first."""


class Projection(nn.Linear):
    """Linear layer whose quantized form suits thousands of tokens."""

    def to_quantized(
        self,
        group_size: int | None = None,
        bits: int | None = None,
        mode: str = "affine",
        quantize_input: bool = False,
    ) -> nn.Module:
        """Return the layer with packed weights."""

        return QuantizedProjection.from_linear(self, group_size, bits, mode)


class QuantizedProjection(nn.QuantizedLinear):
    """Packed linear layer that unpacks its weights for long inputs.

    MLX's packed product unpacks the weights again for every block of 32 tokens.
    """

    def __call__(self, x: mx.array) -> mx.array:
        """Apply the layer to ``(batch, tokens, inputs)`` values."""

        if x.ndim < 3 or x.shape[-2] < DENSE_TOKENS:
            return super().__call__(x)
        weight = mx.dequantize(
            self.weight, self.scales, self.biases, self.group_size, self.bits, self.mode
        )
        output = x @ weight.T
        return output + self.bias if "bias" in self else output


def read_component(
    folder: Path,
    rename: Callable[[str], str | None],
    dtype: mx.Dtype = mx.bfloat16,
) -> dict[str, mx.array]:
    """Read the tensors of one component folder without evaluating them.

    Args:
        folder: Folder that holds the component's safetensors files.
        rename: Maps a checkpoint name to a parameter name, or to ``None`` for
            tensors that are not needed.
        dtype: Type of the floating tensors.

    Returns:
        Lazily loaded tensors by parameter name.

    Raises:
        FileNotFoundError: If the folder holds no safetensors file.
    """

    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files in {folder}")
    weights = {}
    for file in files:
        for source, value in mx.load(str(file)).items():
            name = rename(source)
            if name is None:
                continue
            if mx.issubdtype(value.dtype, mx.floating):
                value = value.astype(dtype)
            weights[name] = value
    return weights


def load_component(model: nn.Module, weights: dict[str, mx.array]) -> None:
    """Load weights into a module, quantizing the layers that are packed.

    Bits and group size come from the tensor shapes, because the checkpoints do
    not agree on where they record them.

    Raises:
        ValueError: If the tensors do not match the module.
    """

    packed = {
        name.removesuffix(".scales"): name
        for name in weights
        if name.endswith(".scales")
    }
    layers = dict(model.named_modules())

    def parameters(path: str, _module: nn.Module) -> dict[str, int] | bool:
        if path not in packed:
            return False
        width = layers[path].weight.shape[-1]
        return {
            "bits": weights[f"{path}.weight"].shape[-1] * 32 // width,
            "group_size": width // weights[packed[path]].shape[-1],
        }

    unknown = sorted(packed.keys() - layers.keys())
    if unknown:
        raise ValueError(f"no layer for quantized tensor {unknown[0]}")
    if packed:
        nn.quantize(model, class_predicate=parameters)
    model.load_weights(list(weights.items()), strict=True)


def renamer(rules: Sequence[tuple[str, str]], drop: str) -> Callable[[str], str | None]:
    """Return a function that applies regex rules in order.

    Args:
        rules: Pattern and replacement pairs.
        drop: Pattern of checkpoint names to leave out.
    """

    compiled = [(re.compile(pattern), target) for pattern, target in rules]
    dropped = re.compile(drop)

    def rename(name: str) -> str | None:
        if dropped.search(name):
            return None
        for pattern, target in compiled:
            name = pattern.sub(target, name)
        return name

    return rename
