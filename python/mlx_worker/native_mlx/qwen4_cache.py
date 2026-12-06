"""Paged KV and hybrid state cache backend for Qwen4-MoE models."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

import mlx.core as mx

from .cache import (
    HybridBatchReservation,
    HybridPagedKVCacheBackend,
    HybridRequestCache,
    PagedKVCacheBackend,
    PagedRequestCache,
    RecurrentStateRow,
)


@dataclass
class Qwen4RequestCache(HybridRequestCache):
    """Per-request cache holding paged KV, DeltaNet, PLE, and QSA indexer state."""

    ple_conv_states: dict[int, mx.array] = field(default_factory=dict)
    ple_ngram_histories: dict[int, mx.array] = field(default_factory=dict)
    indexer_block_keys: dict[int, mx.array] = field(default_factory=dict)
    indexer_raw_tails: dict[int, mx.array] = field(default_factory=dict)


@dataclass
class Qwen4BatchReservation(HybridBatchReservation):
    """Transactional reservation covering paged KV, DeltaNet, PLE, and QSA state."""

    staged_ple_conv: dict[int, tuple[mx.array, ...]] = field(default_factory=dict)
    staged_ple_ngram: dict[int, tuple[mx.array, ...]] = field(default_factory=dict)
    staged_indexer_blocks: dict[int, tuple[mx.array | None, ...]] = field(
        default_factory=dict
    )
    staged_indexer_tails: dict[int, tuple[mx.array | None, ...]] = field(
        default_factory=dict
    )

    def prepare_ple_conv_state(
        self,
        layer_index: int,
        values: mx.array,
        state_len: int,
    ) -> mx.array:
        """Prefix PLE values with each request's dilated convolution state."""

        states = []
        for cache in self.request_caches:
            qwen4 = _require_qwen4_cache(cache)
            state = qwen4.ple_conv_states.get(layer_index)
            if state is None:
                state = mx.zeros(
                    (state_len, int(values.shape[-1])),
                    dtype=values.dtype,
                )
            states.append(state)
        state_batch = mx.stack(states, axis=0)
        return mx.concatenate([state_batch, values], axis=1)

    def stage_ple_conv_state(
        self,
        layer_index: int,
        combined: mx.array,
        state_len: int,
    ) -> None:
        """Stage each request's trailing PLE convolution state for commit."""

        if self._finished:
            raise ValueError("cache reservation already finished")
        self.staged_ple_conv[layer_index] = tuple(
            mx.contiguous(combined[index, append_length : append_length + state_len])
            for index, append_length in enumerate(self.append_lengths)
        )

    def prepare_ngram_history(
        self,
        layer_index: int,
        ids: mx.array,
        history_len: int,
        eos_token_id: int,
    ) -> mx.array:
        """Prefix token IDs with each request's previous n-gram context tokens."""

        histories = []
        for cache in self.request_caches:
            qwen4 = _require_qwen4_cache(cache)
            prev = qwen4.ple_ngram_histories.get(layer_index)
            if prev is None:
                prev = mx.full((history_len,), eos_token_id, dtype=mx.int64)
            histories.append(prev)
        prev_batch = mx.stack(histories, axis=0)
        return mx.concatenate([prev_batch, ids.astype(mx.int64)], axis=1)

    def stage_ngram_history(
        self,
        layer_index: int,
        history: mx.array,
        history_len: int,
    ) -> None:
        """Stage each request's trailing n-gram token history for commit."""

        if self._finished:
            raise ValueError("cache reservation already finished")
        self.staged_ple_ngram[layer_index] = tuple(
            mx.contiguous(history[index, append_length : append_length + history_len])
            for index, append_length in enumerate(self.append_lengths)
        )

    def indexer_state(
        self, layer_index: int
    ) -> tuple[tuple[mx.array | None, ...], tuple[mx.array | None, ...]]:
        """Return committed compressed block keys and raw key tails per request."""

        blocks: list[mx.array | None] = []
        tails: list[mx.array | None] = []
        for cache in self.request_caches:
            qwen4 = _require_qwen4_cache(cache)
            blocks.append(qwen4.indexer_block_keys.get(layer_index))
            tails.append(qwen4.indexer_raw_tails.get(layer_index))
        return tuple(blocks), tuple(tails)

    def stage_indexer_state(
        self,
        layer_index: int,
        block_keys: tuple[mx.array | None, ...],
        raw_tails: tuple[mx.array | None, ...],
    ) -> None:
        """Stage updated compressed block keys and raw tails for commit."""

        if self._finished:
            raise ValueError("cache reservation already finished")
        if len(block_keys) != len(self.request_caches) or len(raw_tails) != len(
            self.request_caches
        ):
            raise ValueError("indexer state batch does not match reservation")
        self.staged_indexer_blocks[layer_index] = block_keys
        self.staged_indexer_tails[layer_index] = raw_tails

    def commit(self, *, synchronize: bool = True) -> tuple[int, ...]:
        if self._finished:
            raise ValueError("cache reservation already finished")
        for keys, values, state, recurrent in zip(
            self.staged_keys,
            self.staged_values,
            self.staged_states,
            self.staged_recurrent_states,
            strict=True,
        ):
            kv_complete = keys is not None and values is not None
            state_complete = state is not None
            if kv_complete == state_complete:
                raise ValueError("qwen4 cache commit requires one operation per layer")
            if recurrent is not None and not state_complete:
                raise ValueError("recurrent state requires a convolution state")
        staged_keys = tuple(self.staged_keys)
        staged_values = tuple(self.staged_values)
        staged_states = tuple(self.staged_states)
        staged_recurrent = tuple(self.staged_recurrent_states)
        if synchronize:
            arrays: list[mx.array] = [
                *(value for value in staged_keys if value is not None),
                *(value for value in staged_values if value is not None),
                *(value for value in staged_states if value is not None),
                *(value for value in staged_recurrent if value is not None),
            ]
            for entries in self.staged_ple_conv.values():
                arrays.extend(entries)
            for entries in self.staged_ple_ngram.values():
                arrays.extend(entries)
            for entries in self.staged_indexer_blocks.values():
                arrays.extend(entry for entry in entries if entry is not None)
            for entries in self.staged_indexer_tails.values():
                arrays.extend(entry for entry in entries if entry is not None)
            if arrays:
                mx.eval(*arrays)
        backend = self.backend
        assert isinstance(backend, Qwen4PagedKVCacheBackend)
        lengths = backend._commit_qwen4_reservation(
            self,
            staged_keys,
            staged_values,
            staged_states,
            staged_recurrent,
        )
        self._finished = True
        return lengths


@dataclass
class Qwen4PagedKVCacheBackend(HybridPagedKVCacheBackend):
    """Paged KV backend extended with PLE and QSA indexer request state."""

    _caches: dict[str, Qwen4RequestCache] = field(default_factory=dict, init=False)

    def create(self, request_id: str) -> str:
        handle = f"paged-qwen4-kv-{request_id}-{uuid.uuid4().hex}"
        self._caches[handle] = Qwen4RequestCache(
            handle=handle,
            request_id=request_id,
        )
        return handle

    def _build_reservation(
        self,
        *,
        backend: PagedKVCacheBackend,
        request_caches: tuple[PagedRequestCache, ...],
        append_lengths: tuple[int, ...],
        candidate_tables: tuple[tuple[int, ...], ...],
        reserved_pages: tuple[int, ...],
        copy_pages: tuple[tuple[int, int], ...],
        pinned_pages: tuple[int, ...],
        staged_keys: list[mx.array | None],
        staged_values: list[mx.array | None],
    ) -> Qwen4BatchReservation:
        qwen4 = tuple(_require_qwen4_cache(cache) for cache in request_caches)
        return Qwen4BatchReservation(
            backend=backend,
            request_caches=qwen4,
            append_lengths=append_lengths,
            candidate_tables=candidate_tables,
            reserved_pages=reserved_pages,
            copy_pages=copy_pages,
            pinned_pages=pinned_pages,
            staged_keys=staged_keys,
            staged_values=staged_values,
            staged_states=[None] * self.num_layers,
            staged_recurrent_states=[None] * self.num_layers,
        )

    def fork(
        self,
        handle: str,
        request_id: str,
        *,
        length: int | None = None,
    ) -> str:
        source = _require_qwen4_cache(self._caches[handle])
        new_handle = super().fork(handle, request_id, length=length)
        target = _require_qwen4_cache(self.get(new_handle, request_id))
        target.ple_conv_states = dict(source.ple_conv_states)
        target.ple_ngram_histories = dict(source.ple_ngram_histories)
        target.indexer_block_keys = dict(source.indexer_block_keys)
        target.indexer_raw_tails = dict(source.indexer_raw_tails)
        return new_handle

    def _commit_qwen4_reservation(
        self,
        reservation: Qwen4BatchReservation,
        staged_keys: tuple[mx.array | None, ...],
        staged_values: tuple[mx.array | None, ...],
        staged_states: tuple[mx.array | None, ...],
        staged_recurrent: tuple[mx.array | None, ...],
    ) -> tuple[int, ...]:
        lengths = self._commit_reservation(reservation, staged_keys, staged_values)
        for index, state in enumerate(staged_states):
            if state is not None:
                for cache, row in zip(reservation.request_caches, state, strict=True):
                    _require_qwen4_cache(cache).conv_states[index] = row
        for index, state in enumerate(staged_recurrent):
            if state is not None:
                for row, cache in enumerate(reservation.request_caches):
                    _require_qwen4_cache(cache).recurrent_states[index] = (
                        RecurrentStateRow(state, row)
                    )
        for layer_index, entries in reservation.staged_ple_conv.items():
            for cache, state in zip(reservation.request_caches, entries, strict=True):
                _require_qwen4_cache(cache).ple_conv_states[layer_index] = state
        for layer_index, entries in reservation.staged_ple_ngram.items():
            for cache, hist in zip(reservation.request_caches, entries, strict=True):
                _require_qwen4_cache(cache).ple_ngram_histories[layer_index] = hist
        for layer_index, entries in reservation.staged_indexer_blocks.items():
            for cache, block_keys in zip(
                reservation.request_caches, entries, strict=True
            ):
                qwen4 = _require_qwen4_cache(cache)
                if block_keys is None:
                    qwen4.indexer_block_keys.pop(layer_index, None)
                else:
                    qwen4.indexer_block_keys[layer_index] = block_keys
        for layer_index, entries in reservation.staged_indexer_tails.items():
            for cache, tail in zip(reservation.request_caches, entries, strict=True):
                qwen4 = _require_qwen4_cache(cache)
                if tail is None:
                    qwen4.indexer_raw_tails.pop(layer_index, None)
                else:
                    qwen4.indexer_raw_tails[layer_index] = tail
        return lengths

    def metrics(self) -> dict[str, Any]:
        metrics = super().metrics()
        metrics["cache_backend"] = "paged-mlx-qwen4"
        return metrics


def _require_qwen4_cache(cache: Any) -> Qwen4RequestCache:
    if not isinstance(cache, Qwen4RequestCache):
        raise TypeError("qwen4 backend received incompatible request cache")
    return cache


__all__ = [
    "Qwen4BatchReservation",
    "Qwen4PagedKVCacheBackend",
    "Qwen4RequestCache",
]
