"""Model passes for block-diffusion generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from .diffusion import DiffusionSettings, denoise_block
from .diffusion_cache import BlockDiffusionAttentionBackend, BlockDiffusionCacheBackend
from .interfaces import (
    BatchExecutionError,
    ForwardBatch,
    ForwardMode,
    NativeBackendOptions,
    SamplingParams,
)


@dataclass(frozen=True)
class BlockWork:
    """One request's active block for the next denoising pass.

    Attributes:
        request_id: Request the block belongs to.
        cache_handle: Cache whose last block of positions is this block.
        position: Tokens before the block.
        tokens: Current tokens of the block, undecided ones masked.
        prompt_length: Leading tokens of the block that belong to the prompt.
        passes: Passes the block has already had.
        sampling: Sampling parameters of the request.
    """

    request_id: str
    cache_handle: str
    position: int
    tokens: tuple[int, ...]
    prompt_length: int
    passes: int
    sampling: SamplingParams


@dataclass(frozen=True)
class BlockResult:
    """Tokens of one block after a pass, and whether the pass changed any."""

    request_id: str
    tokens: tuple[int, ...]
    changed: bool


@dataclass
class DiffusionExecutor:
    """Run prefill and denoising passes for one loaded block-diffusion model."""

    architecture_class: str
    model: Any
    cache_backend: BlockDiffusionCacheBackend
    attention_backend: BlockDiffusionAttentionBackend
    settings: DiffusionSettings
    mask_token_id: int

    def load(self, options: NativeBackendOptions) -> None:
        """Check that startup options name the loaded architecture."""

        if options.architecture_class != self.architecture_class:
            raise ValueError("executor architecture does not match backend options")

    def open_block(self, request_id: str, cache_handle: str) -> None:
        """Reserve cache pages for a request's next block."""

        self._extend(request_id, cache_handle, self.settings.block_size)

    def prefill(
        self, request_id: str, cache_handle: str, position: int, tokens: Sequence[int]
    ) -> None:
        """Cache finalized whole blocks that start at ``position``.

        Pages the request already holds past ``position`` are overwritten. A
        block that ended while its tokens were still changing leaves such pages.
        """

        held = self.cache_backend.length(cache_handle) - position
        self._extend(request_id, cache_handle, len(tokens) - held)
        try:
            self._forward(
                [(request_id, cache_handle)],
                mx.array([tokens], dtype=mx.int32),
                ForwardMode.PREFILL,
            )
            mx.eval(self.cache_backend.key_pages, self.cache_backend.value_pages)
        except Exception as exc:
            raise BatchExecutionError("MODEL_EXECUTION_FAILED", str(exc)) from exc

    def denoise(self, work: Sequence[BlockWork]) -> tuple[BlockResult, ...]:
        """Run one pass over every block and return the updated tokens."""

        try:
            tokens = mx.array([item.tokens for item in work], dtype=mx.int32)
            hidden = self._forward(
                [(item.request_id, item.cache_handle) for item in work],
                tokens,
                ForwardMode.DECODE,
            )
            accepted, changed = denoise_block(
                self.model.project(hidden),
                tokens,
                mx.array([item.prompt_length for item in work]),
                mask_token_id=self.mask_token_id,
                settings=self.settings,
                samplings=[item.sampling for item in work],
                positions=[item.position for item in work],
                passes=[item.passes for item in work],
            )
            mx.eval(accepted, changed)
        except Exception as exc:
            raise BatchExecutionError("MODEL_EXECUTION_FAILED", str(exc)) from exc
        return tuple(
            BlockResult(item.request_id, tuple(row), row_changed)
            for item, row, row_changed in zip(
                work, accepted.tolist(), changed.tolist(), strict=True
            )
        )

    def _extend(self, request_id: str, cache_handle: str, tokens: int) -> None:
        try:
            self.cache_backend.extend(
                self.cache_backend.get(cache_handle, request_id), tokens
            )
        except ValueError as exc:
            raise BatchExecutionError("KV_RESERVATION_FAILED", str(exc)) from exc

    def _forward(
        self,
        rows: Sequence[tuple[str, str]],
        tokens: mx.array,
        mode: ForwardMode,
    ) -> mx.array:
        span = self.cache_backend.span(
            tuple(
                self.cache_backend.get(handle, request_id)
                for request_id, handle in rows
            ),
            int(tokens.shape[1]),
        )
        starts = mx.array(span.cache_lengths, dtype=mx.int32)
        return self.model.hidden_states(
            tokens,
            starts[:, None] + mx.arange(tokens.shape[1]),
            ForwardBatch(
                forward_mode=mode,
                token_lengths=span.token_lengths,
                cache_lengths=span.cache_lengths,
                attention_mask=None,
                layer_attention=self.attention_backend.contexts(span, mode),
            ),
        )
