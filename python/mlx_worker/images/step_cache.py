"""Optional reuse of earlier transformer results between denoising steps.

Both methods replace some transformer passes with an estimate of the flow, so
they change the image. They are off by default.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import mlx.core as mx

STEP_CACHES = ("none", "teacache", "taylorseer")

TEACACHE_THRESHOLD = 0.2
"""Relative change of the transformer's input that forces a new pass."""


class StepCache(Protocol):
    """Decides at every step of one image whether to run the transformer."""

    def flow(
        self,
        sigma: float,
        *,
        last: bool,
        signal: Callable[[], mx.array],
        compute: Callable[[], mx.array],
    ) -> mx.array:
        """Return the flow at one noise level.

        Args:
            sigma: Noise level.
            last: Whether this is the final step.
            signal: Returns the modulated input of the first block.
            compute: Runs the transformer.
        """


class NoCache:
    """Runs the transformer at every step."""

    def flow(
        self,
        sigma: float,
        *,
        last: bool,
        signal: Callable[[], mx.array],
        compute: Callable[[], mx.array],
    ) -> mx.array:
        """Return the transformer's flow."""

        return compute()


class TeaCache:
    """Reuses the last flow while the transformer's input has barely changed.

    The changes of skipped steps add up, so a slow drift also forces a pass.
    """

    def __init__(self, threshold: float = TEACACHE_THRESHOLD) -> None:
        self._threshold = threshold
        self._signal: mx.array | None = None
        self._flow: mx.array | None = None
        self._drift = 0.0

    def flow(
        self,
        sigma: float,
        *,
        last: bool,
        signal: Callable[[], mx.array],
        compute: Callable[[], mx.array],
    ) -> mx.array:
        """Return the previous flow or run the transformer."""

        current = signal().astype(mx.float32)
        if self._signal is not None:
            change = mx.abs(current - self._signal).mean().item()
            baseline = mx.abs(self._signal).mean().item()
            if baseline == 0.0:
                if change > 0.0:
                    self._drift = float("inf")
            else:
                self._drift += change / baseline
        self._signal = current
        if self._flow is None or last or self._drift >= self._threshold:
            self._flow = compute()
            self._drift = 0.0
        return self._flow


class TaylorSeer:
    """Extrapolates every other flow from the two that were computed before it.

    The first two steps and the last one always run the transformer.
    """

    def __init__(self) -> None:
        self._known: list[tuple[float, mx.array]] = []
        self._extrapolated = False

    def flow(
        self,
        sigma: float,
        *,
        last: bool,
        signal: Callable[[], mx.array],
        compute: Callable[[], mx.array],
    ) -> mx.array:
        """Return an extrapolated flow or run the transformer."""

        if len(self._known) == 2 and not self._extrapolated and not last:
            self._extrapolated = True
            (older, older_flow), (newer, newer_flow) = self._known
            distance = (sigma - newer) / (newer - older)
            return newer_flow + distance * (newer_flow - older_flow)
        self._extrapolated = False
        self._known = [*self._known, (sigma, compute())][-2:]
        return self._known[-1][1]


def create_step_cache(name: str) -> StepCache:
    """Return a fresh cache for one image.

    Args:
        name: One of :data:`STEP_CACHES`.
    """

    return {"none": NoCache, "teacache": TeaCache, "taylorseer": TaylorSeer}[name]()
