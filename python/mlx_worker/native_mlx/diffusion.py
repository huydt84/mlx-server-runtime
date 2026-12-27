"""Block-diffusion decoding rules shared by the executor and the scheduler.

A block starts as mask tokens. Every pass predicts all of its tokens at once.
Masked positions take their prediction when the model is confident enough, or
the single most confident one when none is, and tokens generated earlier in the
block are rewritten when a different token clears the editing threshold. The
block is final once a pass over an unmasked block changes nothing.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx

from .interfaces import SamplingParams
from .sampling import is_greedy, sample_with_probability

DIFFUSION_MODES = ("speed", "quality")
DIFFUSION_BLOCK_SIZES = (8, 16, 32)
DEFAULT_REFINEMENT_STEPS = 16
_MODE_THRESHOLDS = {"speed": (0.5, 0.0), "quality": (0.7, 0.5)}


@dataclass(frozen=True)
class DiffusionSettings:
    """Startup settings of a block-diffusion model.

    Attributes:
        block_size: Tokens denoised together.
        threshold: Confidence above which a masked position takes its token.
        editing_threshold: Confidence above which a generated token is replaced.
        refinement_steps: Most passes over a block without masks.
    """

    block_size: int = 32
    threshold: float = _MODE_THRESHOLDS["speed"][0]
    editing_threshold: float = _MODE_THRESHOLDS["speed"][1]
    refinement_steps: int = DEFAULT_REFINEMENT_STEPS

    def __post_init__(self) -> None:
        if self.block_size not in DIFFUSION_BLOCK_SIZES:
            raise ValueError("diffusion block size must be one of 8, 16, or 32")
        if not 0.0 <= self.threshold < 1.0:
            raise ValueError("diffusion threshold must be at least 0 and below 1")
        if self.refinement_steps < 0:
            raise ValueError("diffusion refinement steps must be non-negative")

    @classmethod
    def for_mode(
        cls,
        mode: str = "speed",
        *,
        block_size: int = 32,
        threshold: float | None = None,
        refinement_steps: int = DEFAULT_REFINEMENT_STEPS,
    ) -> DiffusionSettings:
        """Return the settings of ``mode`` with optional overrides."""

        if mode not in _MODE_THRESHOLDS:
            raise ValueError("diffusion mode must be speed or quality")
        mode_threshold, editing_threshold = _MODE_THRESHOLDS[mode]
        return cls(
            block_size=block_size,
            threshold=mode_threshold if threshold is None else threshold,
            editing_threshold=editing_threshold,
            refinement_steps=refinement_steps,
        )


def denoise_block(
    logits: mx.array,
    tokens: mx.array,
    prompt_lengths: mx.array,
    *,
    mask_token_id: int,
    settings: DiffusionSettings,
    samplings: Sequence[SamplingParams],
    positions: Sequence[int],
    passes: Sequence[int],
) -> tuple[mx.array, mx.array]:
    """Apply one pass of predictions to a batch of blocks.

    The mask token is never predicted, so a pass over a masked block always
    decides at least one position.

    Args:
        logits: ``(rows, block, vocab)`` predictions for every position.
        tokens: ``(rows, block)`` tokens the predictions were made from.
        prompt_lengths: ``(rows,)`` leading positions that hold prompt tokens
            and never change.
        mask_token_id: Token that marks an undecided position.
        settings: Confidence thresholds.
        samplings: Sampling parameters per row.
        positions: Absolute position of each row's first token.
        passes: How many passes each row's block has already had.

    Returns:
        The new tokens and, per row, whether the pass changed any token.
    """

    vocabulary = mx.arange(logits.shape[-1])
    predicted, confidence = _predict(
        mx.where(vocabulary == mask_token_id, -mx.inf, logits),
        samplings,
        positions,
        passes,
    )
    masked = tokens == mask_token_id
    slots = mx.arange(tokens.shape[1])[None]
    mask_confidence = mx.where(masked, confidence, -mx.inf)
    confident = mask_confidence > settings.threshold
    best = slots == mx.argmax(mask_confidence, axis=-1, keepdims=True)
    revealed = mx.where(confident.any(axis=-1, keepdims=True), confident, best & masked)
    editable = ~masked & (slots >= prompt_lengths[:, None])
    edited = editable & (confidence > settings.editing_threshold)
    accepted = mx.where(revealed | edited, predicted.astype(tokens.dtype), tokens)
    return accepted, (accepted != tokens).any(axis=-1)


def _predict(
    logits: mx.array,
    samplings: Sequence[SamplingParams],
    positions: Sequence[int],
    passes: Sequence[int],
) -> tuple[mx.array, mx.array]:
    if all(is_greedy(sampling) for sampling in samplings):
        return _most_likely(logits)
    rows = [
        _most_likely(logits[row])
        if is_greedy(sampling)
        else sample_with_probability(
            logits[row], sampling, positions[row], draw=passes[row]
        )
        for row, sampling in enumerate(samplings)
    ]
    return (
        mx.stack([tokens for tokens, _ in rows]),
        mx.stack([confidence for _, confidence in rows]),
    )


def _most_likely(logits: mx.array) -> tuple[mx.array, mx.array]:
    probabilities = mx.softmax(logits.astype(mx.float32), axis=-1)
    return (
        mx.argmax(logits, axis=-1).astype(mx.uint32),
        probabilities.max(axis=-1),
    )
