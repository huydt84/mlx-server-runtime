"""Model passes for block-diffusion generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from .diffusion import DiffusionSettings, denoise_block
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
        history: Prompt and generated tokens before the block.
        tokens: Current tokens of the block, undecided ones masked.
        prompt_length: Leading tokens of the block that belong to the prompt.
        passes: Passes the block has already had.
        sampling: Sampling parameters of the request.
    """

    request_id: str
    history: tuple[int, ...]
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
class _BlockCausalAttention:
    """Attention over a whole sequence where a token sees its block and earlier."""

    mask: mx.array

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
        """Attend without keeping any key or value."""

        del mask, window_size
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=self.mask
        )


@dataclass
class DiffusionExecutor:
    """Run denoising passes for one loaded block-diffusion model."""

    architecture_class: str
    model: Any
    cache_backend: Any
    settings: DiffusionSettings
    mask_token_id: int

    def load(self, options: NativeBackendOptions) -> None:
        """Check that startup options name the loaded architecture."""

        if options.architecture_class != self.architecture_class:
            raise ValueError("executor architecture does not match backend options")

    def denoise(self, work: Sequence[BlockWork]) -> tuple[BlockResult, ...]:
        """Run one pass over every block and return the updated tokens."""

        try:
            steps = [self._recompute(item) for item in work]
            mx.eval(steps)
        except Exception as exc:
            raise BatchExecutionError("MODEL_EXECUTION_FAILED", str(exc)) from exc
        return tuple(
            BlockResult(item.request_id, tuple(tokens[0].tolist()), changed.item())
            for item, (tokens, changed) in zip(work, steps, strict=True)
        )

    def _recompute(self, item: BlockWork) -> tuple[mx.array, mx.array]:
        block = self.settings.block_size
        length = len(item.history) + block
        blocks = mx.arange(length) // block
        attention = _BlockCausalAttention(blocks[:, None] >= blocks[None])
        hidden = self.model.hidden_states(
            mx.array([item.history + item.tokens], dtype=mx.int32),
            mx.arange(length)[None],
            ForwardBatch(
                forward_mode=ForwardMode.DECODE,
                token_lengths=(length,),
                cache_lengths=(0,),
                attention_mask=None,
                layer_attention=(attention,) * self.model.num_layers,
            ),
        )
        return denoise_block(
            self.model.project(hidden[:, -block:]),
            mx.array([item.tokens], dtype=mx.int32),
            mx.array([item.prompt_length]),
            mask_token_id=self.mask_token_id,
            settings=self.settings,
            samplings=(item.sampling,),
            positions=(len(item.history),),
            passes=(item.passes,),
        )
