"""Paged latent KV pool for Multi-Head Latent Attention (MLA) models."""

from __future__ import annotations

import bisect
import math
import uuid
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from .cache import RequestCache


@dataclass
class MlaRequestCache:
    """Per-request logical block table over shared MLA latent pages."""

    handle: str
    request_id: str
    block_table: list[int] = field(default_factory=list)
    length: int = 0

    def size(self) -> int:
        return self.length


def _require_mla_cache(cache: RequestCache) -> MlaRequestCache:
    if not isinstance(cache, MlaRequestCache):
        raise TypeError("MLA paged backend requires MlaRequestCache handles")
    return cache


def _contiguous_slot_start(slots: list[int]) -> int | None:
    if not slots:
        return None
    start = slots[0]
    for offset, slot in enumerate(slots):
        if slot != start + offset:
            return None
    return start


@dataclass
class MlaBatchReservation:
    """Transactional single-buffer latent KV reservation for one model step."""

    backend: MlaPagedKVCacheBackend
    request_caches: tuple[MlaRequestCache, ...]
    append_lengths: tuple[int, ...]
    candidate_tables: tuple[tuple[int, ...], ...]
    reserved_pages: tuple[int, ...]
    copy_pages: tuple[tuple[int, int], ...]
    pinned_pages: tuple[int, ...]
    staged_latents: list[mx.array | None]
    _finished: bool = field(default=False, init=False)
    cache_lengths: tuple[int, ...] = field(init=False)
    token_lengths: tuple[int, ...] = field(init=False)
    _total_lengths: tuple[int, ...] = field(init=False)
    _max_total_length: int = field(init=False)
    _slot_start: int | None = field(init=False)
    _slot_array: mx.array | None = field(init=False)
    _page_id_arrays: tuple[mx.array, ...] = field(init=False)
    _block_tables_array: mx.array | None = field(default=None, init=False)
    _total_lengths_array: mx.array | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.cache_lengths = tuple(cache.size() for cache in self.request_caches)
        self.token_lengths = self.append_lengths
        self._total_lengths = tuple(
            cached + append
            for cached, append in zip(
                self.cache_lengths, self.append_lengths, strict=True
            )
        )
        self._max_total_length = max(self._total_lengths)
        page_size = self.backend.page_size
        slots: list[int] = []
        for cache, table, append_length in zip(
            self.request_caches,
            self.candidate_tables,
            self.append_lengths,
            strict=True,
        ):
            start = cache.size()
            for position in range(start, start + append_length):
                slots.append(
                    table[position // page_size] * page_size + position % page_size
                )
        self._slot_start = _contiguous_slot_start(slots)
        self._slot_array = (
            None if self._slot_start is not None else mx.array(slots, dtype=mx.int32)
        )
        self._page_id_arrays = tuple(
            mx.array(table, dtype=mx.int32) for table in self.candidate_tables
        )

    @property
    def max_total_length(self) -> int:
        """Return the longest row, counting this step's tokens."""

        return self._max_total_length

    @property
    def total_lengths(self) -> tuple[int, ...]:
        """Return each row's total token length including this step."""

        return self._total_lengths

    def page_table_inputs(self) -> tuple[mx.array, mx.array]:
        """Return ``(block_tables, total_lengths)`` arrays cached for this step."""

        if self._block_tables_array is None or self._total_lengths_array is None:
            width = max(len(table) for table in self.candidate_tables)
            padded = [
                list(table) + [0] * (width - len(table))
                for table in self.candidate_tables
            ]
            self._block_tables_array = mx.array(padded, dtype=mx.int32)
            self._total_lengths_array = mx.array(self._total_lengths, dtype=mx.int32)
        return self._block_tables_array, self._total_lengths_array

    def stage_layer_latent(self, layer_index: int, latent: mx.array) -> mx.array:
        """Write one layer's ``(batch, seq_len, latent_dim)`` vectors into the pool."""

        if self._finished:
            raise ValueError("MLA cache reservation already finished")
        if self.staged_latents[layer_index] is not None:
            raise ValueError(f"MLA layer {layer_index} already staged")
        self.backend.validate_latent_shape(latent, self.append_lengths)
        latent_cache = self.backend.latent_pages[layer_index]
        for source_page, target_page in self.copy_pages:
            latent_cache[target_page] = latent_cache[source_page]
        sequence = int(latent.shape[1])
        if all(length == sequence for length in self.append_lengths):
            packed_rows = latent.reshape(-1, self.backend.head_dim)
        else:
            packed_rows = mx.concatenate(
                [
                    latent[index, :length, :]
                    for index, length in enumerate(self.append_lengths)
                ],
                axis=0,
            )
        flat_shape = (
            self.backend.num_pages * self.backend.page_size,
            self.backend.head_dim,
        )
        flat_latent = latent_cache.reshape(flat_shape)
        if self._slot_start is not None:
            end = self._slot_start + int(packed_rows.shape[0])
            flat_latent[self._slot_start : end] = packed_rows
        else:
            assert self._slot_array is not None
            flat_latent[self._slot_array] = packed_rows
        latent_cache = flat_latent.reshape(latent_cache.shape)
        self.backend.latent_pages[layer_index] = latent_cache
        self.staged_latents[layer_index] = latent_cache
        return latent_cache

    def gather_dense_latent(self, latent_cache: mx.array) -> mx.array:
        """Gather each row's committed plus staged latent vectors into ``(B, S, D)``."""

        max_total = self._max_total_length
        rows: list[mx.array] = []
        for total_length, page_ids in zip(
            self._total_lengths, self._page_id_arrays, strict=True
        ):
            row = latent_cache[page_ids].reshape(-1, self.backend.head_dim)[
                :total_length
            ]
            pad = max_total - total_length
            if pad > 0:
                row = mx.pad(row, ((0, pad), (0, 0)))
            rows.append(row)
        if len(rows) == 1:
            return rows[0][None, :, :]
        return mx.stack(rows, axis=0)

    def commit(self, *, synchronize: bool = True) -> tuple[int, ...]:
        if self._finished:
            raise ValueError("MLA cache reservation already finished")
        if any(value is None for value in self.staged_latents):
            raise ValueError("MLA paged cache commit missing one or more layers")
        staged = tuple(value for value in self.staged_latents if value is not None)
        if synchronize:
            mx.eval(*staged)
        lengths = self.backend._commit_reservation(self, staged)
        self._finished = True
        return lengths

    def release_staged(self) -> None:
        """Drop references that would make the next pool write copy the pool."""

        self.staged_latents[:] = [None] * len(self.staged_latents)

    def abort(self) -> None:
        if not self._finished:
            self.backend._abort_reservation(self)
            self._finished = True


@dataclass
class MlaPagedKVCacheBackend:
    """Fixed-size paged latent pool storing ``[c_KV || k_R]`` once per token."""

    num_layers: int
    head_dim: int
    page_size: int
    budget_bytes: int
    dtype: Any = mx.float16
    num_kv_heads: int = 1
    _caches: dict[str, MlaRequestCache] = field(default_factory=dict, init=False)
    _reserved_pages: set[int] = field(default_factory=set, init=False)
    _allocation_failures: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        if self.page_size not in (8, 16, 32):
            raise ValueError("MLA KV page size must be one of 8, 16, or 32")
        if self.num_kv_heads != 1:
            raise ValueError("MLA paged latent pool requires num_kv_heads == 1")
        if min(self.num_layers, self.head_dim) <= 0:
            raise ValueError("MLA KV geometry must be positive")
        if self.dtype not in (mx.float16, mx.bfloat16, mx.float32):
            raise ValueError("MLA paged KV supports float16, bfloat16, or float32")
        dtype_bytes = int(mx.array(0, dtype=self.dtype).itemsize)
        self.bytes_per_page = (
            self.num_layers * self.page_size * self.head_dim * dtype_bytes
        )
        self.num_pages = self.budget_bytes // self.bytes_per_page
        if self.num_pages <= 0:
            raise ValueError(
                "MLA cache budget cannot allocate one complete latent KV page"
            )
        shape = (self.num_pages, self.page_size, self.head_dim)
        self.latent_pages = [
            mx.zeros(shape, dtype=self.dtype) for _ in range(self.num_layers)
        ]
        self._free_pages = list(range(self.num_pages))
        self._ref_counts = [0] * self.num_pages
        self._pin_counts = [0] * self.num_pages

    def create(self, request_id: str) -> str:
        handle = f"paged-mla-kv-{request_id}-{uuid.uuid4().hex}"
        self._caches[handle] = MlaRequestCache(handle=handle, request_id=request_id)
        return handle

    def get(self, handle: str | None, request_id: str) -> MlaRequestCache:
        if handle is None or handle not in self._caches:
            raise ValueError("invalid MLA cache handle")
        cache = self._caches[handle]
        if cache.request_id != request_id:
            raise ValueError("MLA cache handle belongs to different request")
        return cache

    def length(self, handle: str | None) -> int:
        if handle is None or handle not in self._caches:
            return 0
        return self._caches[handle].size()

    def free_page_count(self) -> int:
        """Return latent pages neither owned by a request nor reserved by a step."""

        return len(self._free_pages) - sum(
            1 for page in self._reserved_pages if self._is_free(page)
        )

    def preflight(
        self,
        caches: tuple[RequestCache, ...],
        append_lengths: tuple[int, ...],
    ) -> tuple[str | None, ...]:
        paged = tuple(_require_mla_cache(cache) for cache in caches)
        if len(paged) != len(append_lengths):
            raise ValueError("MLA preflight requires matching requests")
        available = self.free_page_count()
        results: list[str | None] = []
        for cache, append_length in zip(paged, append_lengths, strict=True):
            required_pages = math.ceil((cache.size() + append_length) / self.page_size)
            cost = max(0, required_pages - len(cache.block_table))
            if (
                cache.size() % self.page_size
                and cache.block_table
                and self._ref_counts[cache.block_table[-1]] > 1
            ):
                cost += 1
            if cost > available:
                results.append(
                    "native MLA paged KV capacity exhausted before model execution"
                )
                self._allocation_failures += 1
            else:
                results.append(None)
                available -= cost
        return tuple(results)

    def reserve_batch(
        self,
        caches: tuple[RequestCache, ...],
        append_lengths: tuple[int, ...],
    ) -> MlaBatchReservation:
        paged = tuple(_require_mla_cache(cache) for cache in caches)
        if len(paged) != len(append_lengths) or not paged:
            raise ValueError("MLA cache reservation requires matching requests")
        if len({cache.handle for cache in paged}) != len(paged):
            raise ValueError("MLA cache reservation contains duplicate handles")
        if any(length <= 0 for length in append_lengths):
            raise ValueError("MLA cache append lengths must be positive")

        available = (
            page for page in self._free_pages if page not in self._reserved_pages
        )
        candidate_tables: list[tuple[int, ...]] = []
        reserved: list[int] = []
        copy_pages: list[tuple[int, int]] = []
        try:
            for cache, append_length in zip(paged, append_lengths, strict=True):
                table = list(cache.block_table)
                new_length = cache.size() + append_length
                if (
                    cache.size() % self.page_size
                    and table
                    and self._ref_counts[table[-1]] > 1
                ):
                    replacement = next(available)
                    reserved.append(replacement)
                    copy_pages.append((table[-1], replacement))
                    table[-1] = replacement
                required_pages = math.ceil(new_length / self.page_size)
                while len(table) < required_pages:
                    page = next(available)
                    reserved.append(page)
                    table.append(page)
                candidate_tables.append(tuple(table))
        except StopIteration as exc:
            self._allocation_failures += 1
            raise ValueError(
                "native MLA paged KV capacity exhausted before model execution"
            ) from exc

        pinned = tuple(sorted({page for cache in paged for page in cache.block_table}))
        for page in pinned:
            self._pin_counts[page] += 1
        self._reserved_pages.update(reserved)
        return MlaBatchReservation(
            backend=self,
            request_caches=paged,
            append_lengths=append_lengths,
            candidate_tables=tuple(candidate_tables),
            reserved_pages=tuple(reserved),
            copy_pages=tuple(copy_pages),
            pinned_pages=pinned,
            staged_latents=[None] * self.num_layers,
        )

    def validate_latent_shape(
        self,
        latent: mx.array,
        append_lengths: tuple[int, ...],
    ) -> None:
        if len(latent.shape) != 3:
            raise ValueError("MLA latent tensor must have rank 3 (batch, seq, dim)")
        batch, sequence, dim = (int(size) for size in latent.shape)
        if batch != len(append_lengths):
            raise ValueError("MLA latent batch does not match reservation")
        if dim != self.head_dim:
            raise ValueError("MLA latent dimension does not match configured pool")
        if sequence < max(append_lengths):
            raise ValueError("MLA latent sequence is shorter than scheduled append")
        if latent.dtype != self.dtype:
            raise ValueError("MLA latent dtype does not match configured cache dtype")

    def fork(
        self,
        handle: str,
        request_id: str,
        *,
        length: int | None = None,
    ) -> str:
        if handle not in self._caches:
            raise ValueError("invalid MLA cache handle")
        source = self._caches[handle]
        fork_length = source.size() if length is None else int(length)
        if fork_length < 0 or fork_length > source.size():
            raise ValueError("fork length is outside source MLA cache")
        pages = list(source.block_table[: math.ceil(fork_length / self.page_size)])
        new_handle = self.create(request_id)
        target = self._caches[new_handle]
        target.block_table = pages
        target.length = fork_length
        for page in pages:
            self._ref_counts[page] += 1
        return new_handle

    def release(self, handle: str | None) -> None:
        if handle is None:
            return
        cache = self._caches.pop(handle, None)
        if cache is None:
            return
        for page in cache.block_table:
            self._ref_counts[page] -= 1
            if self._ref_counts[page] < 0:
                raise ValueError("MLA KV page reference count became negative")
            self._free_if_unused(page)

    def metrics(self) -> dict[str, Any]:
        used_pages = sum(count > 0 for count in self._ref_counts)
        pinned_pages = sum(count > 0 for count in self._pin_counts)
        fragmentation = sum(
            math.ceil(cache.size() / self.page_size) * self.page_size - cache.size()
            for cache in self._caches.values()
            if cache.size()
        )
        return {
            "cache_backend": "paged-mlx-mla",
            "total_pages": self.num_pages,
            "used_pages": used_pages,
            "free_pages": self.num_pages - used_pages,
            "pinned_pages": pinned_pages,
            "internal_fragmentation_tokens": fragmentation,
            "active_kv_bytes": used_pages * self.bytes_per_page,
            "allocation_failures": self._allocation_failures,
            "page_size": self.page_size,
        }

    def reset(self, *, reset_counters: bool) -> None:
        if self._caches or self._reserved_pages:
            raise ValueError("cannot reset MLA KV pool with active handles")
        if reset_counters:
            self._allocation_failures = 0

    def _is_free(self, page: int) -> bool:
        return self._ref_counts[page] == 0 and self._pin_counts[page] == 0

    def _free_if_unused(self, page: int) -> None:
        if self._is_free(page) and page not in self._reserved_pages:
            idx = bisect.bisect_left(self._free_pages, page)
            if idx == len(self._free_pages) or self._free_pages[idx] != page:
                self._free_pages.insert(idx, page)

    def _remove_from_free(self, page: int) -> None:
        idx = bisect.bisect_left(self._free_pages, page)
        if idx < len(self._free_pages) and self._free_pages[idx] == page:
            self._free_pages.pop(idx)

    def _commit_reservation(
        self,
        reservation: MlaBatchReservation,
        staged_latents: tuple[mx.array, ...],
    ) -> tuple[int, ...]:
        self.latent_pages = list(staged_latents)
        old_counts: Counter[int] = Counter()
        new_counts: Counter[int] = Counter()
        for cache, table in zip(
            reservation.request_caches, reservation.candidate_tables, strict=True
        ):
            old_counts.update(cache.block_table)
            new_counts.update(table)
        for page in reservation.reserved_pages:
            self._reserved_pages.discard(page)
            self._remove_from_free(page)
        for page, count in new_counts.items():
            self._ref_counts[page] += count - old_counts[page]
        for page, count in old_counts.items():
            if page not in new_counts:
                self._ref_counts[page] -= count
        for page in reservation.pinned_pages:
            self._pin_counts[page] -= 1
        for page in old_counts:
            self._free_if_unused(page)
        lengths: list[int] = []
        for cache, table, append_length in zip(
            reservation.request_caches,
            reservation.candidate_tables,
            reservation.append_lengths,
            strict=True,
        ):
            cache.block_table = list(table)
            cache.length += append_length
            lengths.append(cache.length)
        reservation.release_staged()
        return tuple(lengths)

    def _abort_reservation(self, reservation: MlaBatchReservation) -> None:
        reservation.release_staged()
        for page in reservation.reserved_pages:
            self._reserved_pages.discard(page)
        for page in reservation.pinned_pages:
            self._pin_counts[page] -= 1
            self._free_if_unused(page)


__all__ = [
    "MlaBatchReservation",
    "MlaPagedKVCacheBackend",
    "MlaRequestCache",
]
