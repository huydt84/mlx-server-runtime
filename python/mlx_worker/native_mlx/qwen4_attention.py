"""Paged attention backend with Qwen4 sparse selection, PLE, and indexer state."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import ClassVar

import mlx.core as mx

from .attention import (
    AttentionBackendCapabilities,
    HybridPagedLayerAttentionContext,
    HybridPagedMetalAttentionBackend,
)
from .cache import BatchCacheReservation
from .interfaces import ForwardMode
from .qwen4_cache import Qwen4BatchReservation, Qwen4PagedKVCacheBackend

_SPARSE_PREFILL_DENSE_LIMIT = 4096
_SPARSE_PREFILL_QUERY_BLOCK = 64


@dataclass
class Qwen4LayerAttentionContext(HybridPagedLayerAttentionContext):
    """Layer attention context supporting Qwen4 QSA sparse attention and PLE state."""

    reservation: Qwen4BatchReservation

    @property
    def cache_lengths(self) -> tuple[int, ...]:
        return self.reservation.cache_lengths

    @property
    def token_lengths(self) -> tuple[int, ...]:
        return self.reservation.append_lengths

    @property
    def max_total_length(self) -> int:
        return self.reservation._max_total_length

    def prepare_ple_conv_state(self, values: mx.array, state_len: int) -> mx.array:
        return self.reservation.prepare_ple_conv_state(
            self.layer_index, values, state_len
        )

    def stage_ple_conv_state(self, combined: mx.array, state_len: int) -> None:
        self.reservation.stage_ple_conv_state(self.layer_index, combined, state_len)

    def prepare_ngram_history(
        self, ids: mx.array, history_len: int, eos_token_id: int
    ) -> mx.array:
        return self.reservation.prepare_ngram_history(
            self.layer_index, ids, history_len, eos_token_id
        )

    def stage_ngram_history(self, history: mx.array, history_len: int) -> None:
        self.reservation.stage_ngram_history(self.layer_index, history, history_len)

    def indexer_state(
        self,
    ) -> tuple[tuple[mx.array | None, ...], tuple[mx.array | None, ...]]:
        return self.reservation.indexer_state(self.layer_index)

    def stage_indexer_state(
        self,
        block_keys: tuple[mx.array | None, ...],
        raw_tails: tuple[mx.array | None, ...],
    ) -> None:
        self.reservation.stage_indexer_state(self.layer_index, block_keys, raw_tails)

    def append_and_attend_sparse(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        scale: float,
        selection: tuple[mx.array, mx.array] | None,
    ) -> mx.array:
        """Append K/V to the paged pool and attend densely or over selected indices."""

        if selection is None:
            return self.append_and_attend(
                queries,
                keys,
                values,
                scale=scale,
                mask="causal",
            )
        if keys.dtype != self.reservation.backend.dtype:
            keys = keys.astype(self.reservation.backend.dtype)
        if values.dtype != self.reservation.backend.dtype:
            values = values.astype(self.reservation.backend.dtype)
        key_cache, value_cache = self.reservation.stage_layer(
            self.layer_index,
            keys,
            values,
        )
        started = time.perf_counter()
        tok_indices, valid_mask = selection
        batch_size, n_heads, seq_len, _ = (int(size) for size in queries.shape)
        kv_heads = self.reservation.backend.num_kv_heads
        head_dim = self.reservation.backend.head_dim
        page_size = self.reservation.backend.page_size
        block_tables, _ = self.reservation.page_table_inputs()

        if seq_len == 1:
            output = _sparse_paged_decode(
                queries,
                key_cache,
                value_cache,
                block_tables,
                tok_indices,
                valid_mask,
                page_size=page_size,
                kv_heads=kv_heads,
                head_dim=head_dim,
                scale=scale,
            )
        elif self.reservation._max_total_length <= _SPARSE_PREFILL_DENSE_LIMIT:
            dense_keys, dense_values = self._dense_kv_rows(key_cache, value_cache)
            kv_len = int(dense_keys.shape[2])
            mask = _selection_to_dense_mask(tok_indices, valid_mask, kv_len)
            output = mx.fast.scaled_dot_product_attention(
                queries,
                dense_keys,
                dense_values,
                scale=scale,
                mask=mask,
            )
        else:
            output = _sparse_paged_prefill(
                queries,
                key_cache,
                value_cache,
                block_tables,
                tok_indices,
                valid_mask,
                page_size=page_size,
                n_heads=n_heads,
                kv_heads=kv_heads,
                head_dim=head_dim,
                scale=scale,
                batch_size=batch_size,
                seq_len=seq_len,
            )
        self.attention_backend.record_attention(
            self.forward_mode.value,
            max(0, int((time.perf_counter() - started) * 1000)),
        )
        return output


def _sparse_paged_decode(
    queries: mx.array,
    key_cache: mx.array,
    value_cache: mx.array,
    block_tables: mx.array,
    tok_indices: mx.array,
    valid_mask: mx.array,
    *,
    page_size: int,
    kv_heads: int,
    head_dim: int,
    scale: float,
) -> mx.array:
    """Gather selected keys and values directly from the page pool for decode."""

    tokens = tok_indices[:, 0, :]
    page_offsets = mx.floor_divide(tokens, page_size)
    in_page = mx.remainder(tokens, page_size)
    physical_pages = mx.take_along_axis(block_tables, page_offsets, axis=1)
    slots = physical_pages * page_size + in_page
    flat_k = key_cache.reshape(-1, kv_heads, head_dim)
    flat_v = value_cache.reshape(-1, kv_heads, head_dim)
    sel_k = mx.take(flat_k, slots, axis=0).transpose(0, 2, 1, 3)
    sel_v = mx.take(flat_v, slots, axis=0).transpose(0, 2, 1, 3)
    return mx.fast.scaled_dot_product_attention(
        queries,
        sel_k,
        sel_v,
        scale=scale,
        mask=valid_mask[:, None, :, :],
    )


def _sparse_paged_prefill(
    queries: mx.array,
    key_cache: mx.array,
    value_cache: mx.array,
    block_tables: mx.array,
    tok_indices: mx.array,
    valid_mask: mx.array,
    *,
    page_size: int,
    n_heads: int,
    kv_heads: int,
    head_dim: int,
    scale: float,
    batch_size: int,
    seq_len: int,
) -> mx.array:
    """Attend chunked query blocks over selected physical page slots for long prefill."""

    flat_k = key_cache.reshape(-1, kv_heads, head_dim)
    flat_v = value_cache.reshape(-1, kv_heads, head_dim)
    group = n_heads // kv_heads
    row_outputs: list[mx.array] = []
    for row in range(batch_size):
        row_table = block_tables[row]
        chunk_outputs: list[mx.array] = []
        for s0 in range(0, seq_len, _SPARSE_PREFILL_QUERY_BLOCK):
            s1 = min(seq_len, s0 + _SPARSE_PREFILL_QUERY_BLOCK)
            tok_chunk = tok_indices[row, s0:s1]
            if chunk_outputs:
                tok_chunk = mx.depends(tok_chunk, chunk_outputs[-1])
            phys_pages = mx.take(
                row_table, mx.floor_divide(tok_chunk, page_size), axis=0
            )
            slots = phys_pages * page_size + mx.remainder(tok_chunk, page_size)
            sel_k = mx.take(flat_k, slots, axis=0)
            sel_v = mx.take(flat_v, slots, axis=0)
            mask_chunk = valid_mask[row, s0:s1, None, None, :]
            head_outs: list[mx.array] = []
            for kv_head in range(kv_heads):
                kg = sel_k[:, :, kv_head : kv_head + 1, :].transpose(0, 2, 1, 3)
                vg = sel_v[:, :, kv_head : kv_head + 1, :].transpose(0, 2, 1, 3)
                qg = queries[
                    row, kv_head * group : (kv_head + 1) * group, s0:s1, :
                ].transpose(1, 0, 2)[:, None, :, :]
                head_outs.append(
                    mx.fast.scaled_dot_product_attention(
                        qg,
                        kg,
                        vg,
                        scale=scale,
                        mask=mask_chunk,
                    )
                )
            chunk_outputs.append(mx.concatenate(head_outs, axis=2)[:, 0, :, :])
        row_outputs.append(mx.concatenate(chunk_outputs, axis=0).transpose(1, 0, 2))
    return mx.stack(row_outputs, axis=0)


def _selection_to_dense_mask(
    tok_indices: mx.array, valid_mask: mx.array, kv_len: int
) -> mx.array:
    batch_size, seq_len, _ = (int(size) for size in tok_indices.shape)
    safe_tok = mx.where(valid_mask, tok_indices, kv_len)
    keep = mx.zeros((batch_size, seq_len, kv_len + 1), dtype=mx.bool_)
    return mx.put_along_axis(keep, safe_tok, mx.array(True), axis=-1)[
        :, None, :, :kv_len
    ]


@dataclass
class Qwen4PagedMetalAttentionBackend(HybridPagedMetalAttentionBackend):
    """Paged SDPA backend paired with Qwen4PagedKVCacheBackend."""

    capabilities: ClassVar[AttentionBackendCapabilities] = AttentionBackendCapabilities(
        backend_id="native-metal-paged-sdpa",
        cache_backend_types=(Qwen4PagedKVCacheBackend,),
        reservation_types=(Qwen4BatchReservation,),
        supported_masks=frozenset(("causal", None)),
        supported_forward_modes=frozenset(ForwardMode),
        requires_metal=True,
        consumes_page_tables_directly=True,
    )

    def contexts(
        self,
        reservation: BatchCacheReservation,
        forward_mode: ForwardMode,
    ) -> tuple[Qwen4LayerAttentionContext, ...]:
        self.capabilities.validate_context(reservation, forward_mode)
        assert isinstance(reservation, Qwen4BatchReservation)
        step_masks: dict[int | None, mx.array | str | None] = {}
        return tuple(
            Qwen4LayerAttentionContext(
                reservation=reservation,
                layer_index=index,
                forward_mode=forward_mode,
                attention_backend=self,
                step_masks=step_masks,
            )
            for index in range(reservation.backend.num_layers)
        )


__all__ = [
    "Qwen4LayerAttentionContext",
    "Qwen4PagedMetalAttentionBackend",
]
