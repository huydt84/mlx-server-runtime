"""Model passes for block-diffusion generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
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


@dataclass(frozen=True)
class _QueuedPass:
    """A pass started before the tokens it reads reached the host.

    ``steps`` names the request, block position, and pass number of each row.
    """

    steps: tuple[tuple[str, int, int], ...]
    accepted: mx.array
    changed: mx.array


@dataclass
class DiffusionExecutor:
    """Run prefill and denoising passes for one loaded block-diffusion model."""

    architecture_class: str
    model: Any
    cache_backend: BlockDiffusionCacheBackend
    attention_backend: BlockDiffusionAttentionBackend
    settings: DiffusionSettings
    mask_token_id: int
    _queued: _QueuedPass | None = field(default=None, init=False)

    def load(self, options: NativeBackendOptions) -> None:
        """Check that startup options name the loaded architecture."""

        if options.architecture_class != self.architecture_class:
            raise ValueError("executor architecture does not match backend options")

    def open_block(self, request_id: str, cache_handle: str) -> None:
        """Reserve cache pages for a request's next block."""

        self._extend(request_id, cache_handle, self.settings.block_size)

    def clear_queued(self) -> None:
        """Drop any pass queued ahead of the host readout."""

        self._queued = None

    def prefill(
        self, request_id: str, cache_handle: str, position: int, tokens: Sequence[int]
    ) -> None:
        """Cache finalized whole blocks that start at ``position``.

        Pages the request already holds past ``position`` are overwritten. A
        block that ended while its tokens were still changing leaves such pages.
        """

        self._queued = None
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
        """Run one pass over every block and return the updated tokens.

        A pass over a block with undecided tokens always decides one, so with
        refinement enabled the block needs another pass. When that holds for
        every block, the next pass is queued before this one's tokens are read,
        which keeps the GPU busy meanwhile. A caller that asks for other work
        next drops the queued pass; it only wrote pages that any later pass
        over the block rewrites.
        """

        steps = tuple((item.request_id, item.position, item.passes) for item in work)
        queued, self._queued = self._queued, None
        try:
            if queued is not None and queued.steps == steps:
                accepted, changed = queued.accepted, queued.changed
            else:
                tokens = mx.array([item.tokens for item in work], dtype=mx.int32)
                accepted, changed = self._denoise_pass(work, tokens)
            mx.async_eval(accepted, changed)
            if self.settings.refinement_steps > 0 and all(
                self.mask_token_id in item.tokens for item in work
            ):
                self._queue_pass(work, accepted)
            rows, row_changes = accepted.tolist(), changed.tolist()
        except Exception as exc:
            raise BatchExecutionError("MODEL_EXECUTION_FAILED", str(exc)) from exc
        return tuple(
            BlockResult(item.request_id, tuple(row), row_changed)
            for item, row, row_changed in zip(work, rows, row_changes, strict=True)
        )

    def _queue_pass(self, work: Sequence[BlockWork], tokens: mx.array) -> None:
        following = [replace(item, passes=item.passes + 1) for item in work]
        accepted, changed = self._denoise_pass(following, tokens)
        mx.async_eval(accepted, changed)
        self._queued = _QueuedPass(
            tuple((item.request_id, item.position, item.passes) for item in following),
            accepted,
            changed,
        )

    def _denoise_pass(
        self, work: Sequence[BlockWork], tokens: mx.array
    ) -> tuple[mx.array, mx.array]:
        hidden = self._forward(
            [(item.request_id, item.cache_handle) for item in work],
            tokens,
            ForwardMode.DECODE,
        )
        return denoise_block(
            self.model.project(hidden),
            tokens,
            mx.array([item.prompt_length for item in work]),
            mask_token_id=self.mask_token_id,
            settings=self.settings,
            samplings=[item.sampling for item in work],
            positions=[item.position for item in work],
            passes=[item.passes for item in work],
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
