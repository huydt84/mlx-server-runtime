"""Paged KV cache and attention for block-diffusion models.

A request owns pages for its finalized tokens and for the block being
denoised. Denoising passes overwrite the block's pages, so a pass costs one
block of work whatever the prompt length. The pass that changes nothing has
already written the keys and values of the final tokens, which turns those
pages into prefix pages without copying them.

Tokens attend to their whole block, so a page is only reusable by another
request when it holds whole blocks. The page size therefore equals the block
size.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, ClassVar

import mlx.core as mx

from .attention import AttentionBackendCapabilities
from .block_attention import block_diffusion_attention, supports_block_attention
from .cache import (
    BatchCacheReservation,
    PagedKVCacheBackend,
    PagedRequestCache,
    RequestCache,
)
from .interfaces import ForwardMode, LayerAttentionContext


@dataclass(frozen=True)
class BlockSpan:
    """The last ``tokens`` positions of every row, written by one forward pass.

    Attributes:
        backend: Pool that owns the pages.
        caches: Request caches of the rows; their lengths include the span.
        tokens: Positions each row writes, a whole number of pages.
    """

    backend: BlockDiffusionCacheBackend
    caches: tuple[PagedRequestCache, ...]
    tokens: int

    @property
    def token_lengths(self) -> tuple[int, ...]:
        """Tokens each row runs through the model."""

        return (self.tokens,) * len(self.caches)

    @property
    def cache_lengths(self) -> tuple[int, ...]:
        """Tokens before the span per row."""

        return tuple(cache.length - self.tokens for cache in self.caches)

    @cached_property
    def total_lengths(self) -> tuple[int, ...]:
        """Tokens each row attends to."""

        return tuple(cache.length for cache in self.caches)

    @cached_property
    def lengths(self) -> mx.array:
        """``total_lengths`` as an int32 array."""

        return mx.array(self.total_lengths, dtype=mx.int32)

    @cached_property
    def block_tables(self) -> mx.array:
        """Page ids per row, padded with page 0."""

        width = max(len(cache.block_table) for cache in self.caches)
        return mx.array(
            [
                cache.block_table + [0] * (width - len(cache.block_table))
                for cache in self.caches
            ],
            dtype=mx.int32,
        )

    @cached_property
    def _written_pages(self) -> mx.array:
        pages = self.tokens // self.backend.page_size
        return mx.array(
            [page for cache in self.caches for page in cache.block_table[-pages:]],
            dtype=mx.int32,
        )

    def fits_kernel(self, query_heads: int) -> bool:
        """Report whether every query attends to its row's whole cache."""

        backend = self.backend
        return (
            self.tokens == backend.page_size
            and backend.dtype in (mx.float16, mx.bfloat16)
            and supports_block_attention(
                query_heads, backend.num_kv_heads, backend.head_dim, self.tokens
            )
        )

    def write(self, layer_index: int, keys: mx.array, values: mx.array) -> None:
        """Overwrite the span's pages of one layer in place."""

        backend = self.backend
        shape = (-1, backend.page_size, backend.num_kv_heads, backend.head_dim)
        for pool, rows in (
            (backend.key_pages[layer_index], keys),
            (backend.value_pages[layer_index], values),
        ):
            pool[self._written_pages] = (
                rows.astype(backend.dtype).swapaxes(1, 2).reshape(shape)
            )

    def gather(self, layer_index: int) -> tuple[mx.array, mx.array]:
        """Return dense ``(rows, heads, tokens, dim)`` keys and values."""

        backend = self.backend
        rows, width = self.block_tables.shape
        shape = (rows, width * backend.page_size, backend.num_kv_heads, -1)
        return (
            backend.key_pages[layer_index][self.block_tables]
            .reshape(shape)
            .swapaxes(1, 2),
            backend.value_pages[layer_index][self.block_tables]
            .reshape(shape)
            .swapaxes(1, 2),
        )

    @cached_property
    def visible_keys(self) -> mx.array | None:
        """Mask of the keys each query may attend to, ``None`` for all.

        A query sees its own block and every earlier one.
        """

        block = self.backend.page_size
        total = max(self.total_lengths)
        if self.tokens == block and min(self.total_lengths) == total:
            return None
        starts = mx.array(self.cache_lengths)[:, None]
        queries = (starts + mx.arange(self.tokens)) // block
        keys = mx.arange(total) // block
        return (keys <= queries[..., None])[:, None]


@dataclass
class BlockDiffusionCacheBackend(PagedKVCacheBackend):
    """Page pool whose requests grow by whole blocks before a pass fills them."""

    def extend(self, cache: RequestCache, tokens: int) -> None:
        """Give a request pages for ``tokens`` more positions.

        Raises:
            ValueError: If ``tokens`` is not a whole number of pages or the pool
                has too few free pages.
        """

        if tokens % self.page_size:
            raise ValueError("block-diffusion caches grow by whole blocks")
        if tokens == 0:
            return
        reservation = self.reserve_batch((cache,), (tokens,))
        unwritten = (None,) * self.num_layers
        self._commit_reservation(reservation, unwritten, unwritten)

    def span(self, caches: tuple[PagedRequestCache, ...], tokens: int) -> BlockSpan:
        """Return the rows' last ``tokens`` positions for one forward pass."""

        return BlockSpan(self, caches, tokens)


@dataclass(frozen=True)
class BlockAttentionContext:
    """One layer's attention from a span to every earlier token and its block."""

    span: BlockSpan
    layer_index: int

    def append_and_attend(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        scale: float,
        mask: str | None = None,
        window_size: int | None = None,
    ) -> mx.array:
        """Write the span's keys and values, then attend."""

        if mask is not None or window_size is not None:
            raise ValueError("block-diffusion attention defines its own mask")
        span, layer = self.span, self.layer_index
        span.write(layer, keys, values)
        if span.fits_kernel(queries.shape[1]):
            return block_diffusion_attention(
                queries,
                span.backend.key_pages[layer],
                span.backend.value_pages[layer],
                span.block_tables,
                span.lengths,
                max_length=max(span.total_lengths),
                scale=scale,
            )
        dense_keys, dense_values = span.gather(layer)
        return mx.fast.scaled_dot_product_attention(
            queries,
            dense_keys,
            dense_values,
            scale=scale,
            mask=span.visible_keys,
        )


@dataclass
class BlockDiffusionAttentionBackend:
    """Attention of block-diffusion passes over the paged pool."""

    capabilities: ClassVar[AttentionBackendCapabilities] = AttentionBackendCapabilities(
        backend_id="native-metal-paged-sdpa",
        cache_backend_types=(BlockDiffusionCacheBackend,),
        reservation_types=(BlockSpan,),
        supported_masks=frozenset((None,)),
        supported_forward_modes=frozenset((ForwardMode.PREFILL, ForwardMode.DECODE)),
        requires_metal=True,
        consumes_page_tables_directly=True,
    )
    _attention_mode: str = field(default="uninitialized", init=False)

    def contexts(
        self,
        reservation: BatchCacheReservation | BlockSpan,
        forward_mode: ForwardMode,
    ) -> tuple[LayerAttentionContext, ...]:
        """Return one context per layer for a span."""

        self.capabilities.validate_context(reservation, forward_mode)
        assert isinstance(reservation, BlockSpan)
        self._attention_mode = forward_mode.value
        return tuple(
            BlockAttentionContext(reservation, index)
            for index in range(reservation.backend.num_layers)
        )

    def add_metrics(self, metrics: dict[str, Any]) -> None:
        """Add the backend identity and the latest pass kind."""

        metrics["attention_backend"] = self.capabilities.backend_id
        metrics["attention_mode"] = self._attention_mode
