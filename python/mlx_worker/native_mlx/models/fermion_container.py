"""Fermion Research's ``.weights`` container: a JSON header before raw tensors.

A container starts with an eight-byte magic and the length of a JSON header.
The header names its format and holds one ``{name, offset, nbytes, dtype,
shape}`` record per tensor with offsets from the start of the file.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

from ..mapping import WeightArtifactValidationError

MAGIC_BYTES = 8

_MAX_HEADER_BYTES = 64 * 1024 * 1024
_DTYPES = frozenset({"|u1", "|i1", "<i4", "<u4", "<f2", "<f4"})


def container_paths(directory: Path, magic: bytes) -> list[Path]:
    """Return the ``.weights`` files of a directory that start with ``magic``."""

    found = []
    for path in sorted(directory.glob("*.weights")):
        with path.open("rb") as handle:
            if handle.read(MAGIC_BYTES) == magic:
                found.append(path)
    return found


def read_header(path: Path, container_format: str) -> dict[str, Any]:
    """Return the JSON header of a container.

    Args:
        path: Container file.
        container_format: Format the header must name.

    Raises:
        WeightArtifactValidationError: If the header is unreadable or names
            another format.
    """

    start = MAGIC_BYTES + 8
    try:
        with path.open("rb") as handle:
            handle.seek(MAGIC_BYTES)
            size = int.from_bytes(handle.read(8), "little")
            if not 0 < size <= min(_MAX_HEADER_BYTES, path.stat().st_size - start):
                raise ValueError("invalid header size")
            header = json.loads(handle.read(size))
    except (OSError, ValueError) as exc:
        raise WeightArtifactValidationError(
            f"could not read {path.name} header: {exc}"
        ) from exc
    if not isinstance(header, dict) or header.get("format") != container_format:
        raise WeightArtifactValidationError(
            f"{path.name} is not a {container_format!r} container"
        )
    entries = header.get("entries")
    if not isinstance(entries, list) or not all(isinstance(e, dict) for e in entries):
        raise WeightArtifactValidationError(f"{path.name} lists no tensors")
    return header


def read_tensors(
    path: Path, entries: list[dict[str, Any]], names: Iterable[str]
) -> Iterator[tuple[str, mx.array]]:
    """Copy tensors out of a container.

    Args:
        path: Container file.
        entries: ``entries`` of its header.
        names: Tensors to read.

    Yields:
        Each name with its tensor.

    Raises:
        WeightArtifactValidationError: If a record lies outside the file, has
            an unknown type, or does not match its shape.
    """

    records = {entry.get("name"): entry for entry in entries}
    data = np.memmap(path, dtype=np.uint8, mode="r")
    for name in names:
        try:
            record = records[name]
            offset, size = int(record["offset"]), int(record["nbytes"])
            shape = tuple(int(length) for length in record["shape"])
            dtype = str(record["dtype"])
        except (KeyError, TypeError, ValueError) as exc:
            raise WeightArtifactValidationError(
                f"malformed record of {name!r}"
            ) from exc
        if (
            dtype not in _DTYPES
            or offset < 0
            or offset + size > data.size
            or math.prod(shape) * np.dtype(dtype).itemsize != size
        ):
            raise WeightArtifactValidationError(
                f"record of {name!r} does not match the container"
            )
        tensor = np.frombuffer(data[offset : offset + size], dtype=dtype)
        yield name, mx.array(tensor.reshape(shape))
