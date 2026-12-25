"""Neutrino-2 checkpoints: one ``.weights`` container per model.

The file layout is described in :mod:`.fermion_container`. The header also holds
the full Inkling-2 configuration, because the repository's ``config.json`` names
only the model type.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx

from ..mapping import (
    WeightArtifactValidationError,
    WeightIndex,
    WeightMappingBug,
    WeightMappingEntry,
    WeightMappingPlan,
)
from .fermion_container import container_paths, read_header, read_tensors

ARCHITECTURE = "Neutrino2"
CONTAINER_MAGIC = b"FV51MAC1"
CONTAINER_FORMAT = "fermion_v51_mac_v1"

_STEERING = "side."
_UNUSED = frozenset({"exp_cb128k", "vocab_cb128k"})
"""Expanded copies of the trellis codebooks, which the kernels derive."""


def _container_path(model_path: Path) -> Path:
    paths = container_paths(model_path, CONTAINER_MAGIC)
    if not paths:
        raise WeightArtifactValidationError(
            "native-mlx serves Neutrino-2 only from its Apple silicon container "
            "(neutrino-2-mac.weights)"
        )
    return paths[0]


def load_neutrino2_config(model_path: Path) -> dict[str, Any]:
    """Return the model configuration stored in the container header.

    Args:
        model_path: Local checkpoint directory.

    Raises:
        ValueError: If the container is missing or malformed.
    """

    config = read_header(_container_path(model_path), CONTAINER_FORMAT).get("config")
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
    entries = read_header(path, CONTAINER_FORMAT)["entries"]
    names = [str(entry.get("name")) for entry in entries]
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
    entries = read_header(path, CONTAINER_FORMAT)["entries"]
    canonical = {entry.source_name: entry.canonical_name for entry in plan.entries}
    return [
        (canonical[name], tensor)
        for name, tensor in read_tensors(path, entries, canonical)
    ]
