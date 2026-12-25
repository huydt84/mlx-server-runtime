"""Neutrino-2 checkpoints: one ``.weights`` container per model.

A container starts with an eight-byte magic and the length of a JSON header.
The header holds the full Inkling-2 configuration, because the repository's
``config.json`` names only the model type, and one ``{name, offset, nbytes,
dtype, shape}`` record per tensor with offsets from the start of the file.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..mapping import (
    WeightArtifactValidationError,
    WeightIndex,
    WeightMappingBug,
    WeightMappingEntry,
    WeightMappingPlan,
)

ARCHITECTURE = "Neutrino2"
CONTAINER_MAGIC = b"FV51MAC1"
CONTAINER_FORMAT = "fermion_v51_mac_v1"

_MAX_HEADER_BYTES = 64 * 1024 * 1024
_DTYPES = frozenset({"|u1", "|i1", "<u4", "<f2", "<f4"})
_STEERING = "side."
_UNUSED = frozenset({"exp_cb128k", "vocab_cb128k"})
"""Expanded copies of the trellis codebooks, which the kernels derive."""


def _container_path(model_path: Path) -> Path:
    for path in sorted(model_path.glob("*.weights")):
        with path.open("rb") as handle:
            if handle.read(len(CONTAINER_MAGIC)) == CONTAINER_MAGIC:
                return path
    raise WeightArtifactValidationError(
        "native-mlx serves Neutrino-2 only from its Apple silicon container "
        "(neutrino-2-mac.weights)"
    )


def _read_header(path: Path) -> dict[str, Any]:
    start = len(CONTAINER_MAGIC) + 8
    try:
        with path.open("rb") as handle:
            handle.seek(len(CONTAINER_MAGIC))
            size = int.from_bytes(handle.read(8), "little")
            if not 0 < size <= min(_MAX_HEADER_BYTES, path.stat().st_size - start):
                raise ValueError("invalid header size")
            header = json.loads(handle.read(size))
    except (OSError, ValueError) as exc:
        raise WeightArtifactValidationError(
            f"could not read {path.name} header: {exc}"
        ) from exc
    if not isinstance(header, dict) or header.get("format") != CONTAINER_FORMAT:
        raise WeightArtifactValidationError(
            f"{path.name} is not a {CONTAINER_FORMAT!r} container"
        )
    if not isinstance(header.get("entries"), list):
        raise WeightArtifactValidationError(f"{path.name} lists no tensors")
    return header


def load_neutrino2_config(model_path: Path) -> dict[str, Any]:
    """Return the model configuration stored in the container header.

    Args:
        model_path: Local checkpoint directory.

    Raises:
        ValueError: If the container is missing or malformed.
    """

    config = _read_header(_container_path(model_path)).get("config")
    if not isinstance(config, dict):
        raise WeightArtifactValidationError("Neutrino-2 container has no config")
    return config


def load_neutrino2_weight_index(model_path: Path) -> WeightIndex:
    """Index the container's tensors without reading any of them.

    Args:
        model_path: Local checkpoint directory.

    Returns:
        The weight index.

    Raises:
        WeightArtifactValidationError: If the container is missing or malformed.
    """

    path = _container_path(model_path)
    names = [str(entry.get("name")) for entry in _read_header(path)["entries"]]
    return WeightIndex(
        model_path=model_path,
        weight_map=dict.fromkeys(names, path.name),
        source_files=(path.name,),
    )


class Neutrino2WeightAdapter:
    """Map container tensors to canonical names.

    Tensors shared with Inkling-2 replace their ``side.`` prefix with ``model.``;
    packed tensors keep their container names.
    """

    def build_plan(self, index: WeightIndex) -> WeightMappingPlan:
        """Build the mapping plan.

        Args:
            index: Result of :func:`load_neutrino2_weight_index`.

        Raises:
            WeightMappingBug: If two tensors share a canonical name.
        """

        entries = [
            WeightMappingEntry(_canonical_name(name), name, source)
            for name, source in index.weight_map.items()
            if name not in _UNUSED
        ]
        if len({entry.canonical_name for entry in entries}) != len(entries):
            raise WeightMappingBug("Neutrino-2 container repeats a tensor name")
        return WeightMappingPlan(
            architecture_class=ARCHITECTURE,
            source_files=index.source_files,
            entries=tuple(entries),
        )


def _canonical_name(name: str) -> str:
    if name.startswith(_STEERING):
        return f"model.{name.removeprefix(_STEERING)}"
    return name


def load_neutrino2_weights(
    index: WeightIndex, plan: WeightMappingPlan
) -> list[tuple[str, mx.array]]:
    """Copy the planned tensors out of the container.

    Args:
        index: Result of :func:`load_neutrino2_weight_index`.
        plan: Result of :meth:`Neutrino2WeightAdapter.build_plan`.

    Returns:
        Canonical names and tensors.

    Raises:
        WeightArtifactValidationError: If a record lies outside the file, has
            an unknown type, or does not match its shape.
    """

    path = index.model_path / index.source_files[0]
    records = {entry["name"]: entry for entry in _read_header(path)["entries"]}
    data = np.memmap(path, dtype=np.uint8, mode="r")
    loaded = []
    for entry in plan.entries:
        record = records[entry.source_name]
        try:
            offset, size = int(record["offset"]), int(record["nbytes"])
            shape = tuple(int(length) for length in record["shape"])
            dtype = str(record["dtype"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WeightArtifactValidationError(
                f"malformed record of {entry.source_name!r}"
            ) from exc
        if (
            dtype not in _DTYPES
            or offset < 0
            or offset + size > data.size
            or math.prod(shape) * np.dtype(dtype).itemsize != size
        ):
            raise WeightArtifactValidationError(
                f"record of {entry.source_name!r} does not match the container"
            )
        tensor = np.frombuffer(data[offset : offset + size], dtype=dtype)
        loaded.append((entry.canonical_name, mx.array(tensor.reshape(shape))))
    return loaded
