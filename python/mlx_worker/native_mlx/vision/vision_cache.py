"""Content-addressed LRU cache for projected vision features."""

from __future__ import annotations

import os
from collections import OrderedDict
from typing import Any

import mlx.core as mx

DEFAULT_VISION_CACHE_BYTES = 256 * 1024 * 1024

VisionCacheKey = tuple[str, tuple[int, ...]]
VisionCacheValue = tuple[mx.array, tuple[mx.array, ...]]


def vision_cache_bytes_from_env() -> int:
    """Return the configured vision-feature cache byte limit."""

    raw = os.environ.get("MLX_RUNTIME_VLM_VISION_CACHE_BYTES")
    if raw is None or not raw.strip():
        return DEFAULT_VISION_CACHE_BYTES
    value = int(raw.strip())
    if value < 0:
        raise ValueError("MLX_RUNTIME_VLM_VISION_CACHE_BYTES must be non-negative")
    return value


def _entry_nbytes(value: VisionCacheValue) -> int:
    features, deepstack = value
    total = int(features.nbytes)
    for tensor in deepstack:
        total += int(tensor.nbytes)
    return total


class VisionFeatureCache:
    """Bounded LRU cache mapping ``(image_sha256, grid_tuple)`` to features."""

    def __init__(self, max_bytes: int = DEFAULT_VISION_CACHE_BYTES) -> None:
        self._max_bytes = max(0, int(max_bytes))
        self._entries: OrderedDict[VisionCacheKey, tuple[VisionCacheValue, int]] = (
            OrderedDict()
        )
        self._bytes_used = 0
        self.hits = 0
        self.misses = 0

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def bytes_used(self) -> int:
        return self._bytes_used

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: VisionCacheKey) -> VisionCacheValue | None:
        """Fetch a cached visual embedding tuple and refresh its LRU recency."""

        if self._max_bytes <= 0:
            self.misses += 1
            return None
        record = self._entries.get(key)
        if record is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return record[0]

    def put(self, key: VisionCacheKey, value: VisionCacheValue) -> None:
        """Insert a visual embedding tuple, evicting oldest entries to fit."""

        if self._max_bytes <= 0:
            return
        size = _entry_nbytes(value)
        if size > self._max_bytes:
            return
        existing = self._entries.pop(key, None)
        if existing is not None:
            self._bytes_used -= existing[1]
        while self._entries and self._bytes_used + size > self._max_bytes:
            _, (_, evicted_size) = self._entries.popitem(last=False)
            self._bytes_used -= evicted_size
        self._entries[key] = (value, size)
        self._bytes_used += size

    def clear(self) -> None:
        """Remove all cached visual embeddings and reset byte usage."""

        self._entries.clear()
        self._bytes_used = 0

    def stats(self) -> dict[str, Any]:
        """Return diagnostic cache counters."""

        return {
            "entries": len(self._entries),
            "bytes_used": self._bytes_used,
            "max_bytes": self._max_bytes,
            "hits": self.hits,
            "misses": self.misses,
        }
