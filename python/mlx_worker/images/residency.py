"""Decides which parts of an image model stay in memory between requests.

The three networks of an image model run one after another. When they fit in the
memory budget together with the working memory of a step, all of them stay
loaded. Otherwise each one is loaded for its stage and dropped afterwards.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import mlx.core as mx

Result = TypeVar("Result")

WORKING_BYTES = 2 * 1024**3
"""Memory beyond the weights that a 1024x1024 image needs at its peak."""

COMPONENTS = ("text_encoder", "transformer", "vae")


class Component[Model]:
    """One network that is loaded on first use.

    Args:
        load: Builds the network.
        resident: Whether to keep it loaded between uses.
    """

    def __init__(self, load: Callable[[], Model], *, resident: bool) -> None:
        self._load = load
        self._resident = resident
        self._model: Model | None = None

    def run(self, stage: Callable[[Model], Result]) -> Result:
        """Call ``stage`` with the network, then drop it unless it is resident.

        ``stage`` must evaluate what it returns and must not keep the network.
        """

        model = self._load() if self._model is None else self._model
        self._model = model if self._resident else None
        try:
            return stage(model)
        finally:
            del model
            if not self._resident:
                mx.clear_cache()


def fits_resident(checkpoint: Path, budget_bytes: int | None) -> bool:
    """Return whether all components of a checkpoint may stay loaded.

    Args:
        checkpoint: Folder with one subfolder per component.
        budget_bytes: Memory the model may use, or ``None`` for no limit.
    """

    if budget_bytes is None:
        return True
    weights = sum(
        file.stat().st_size
        for component in COMPONENTS
        for file in (checkpoint / component).glob("*.safetensors")
    )
    return weights + WORKING_BYTES <= budget_bytes


class CaptionCache:
    """Keeps the text features of the most recently used prompts.

    Args:
        capacity: Prompts to keep. One takes at most 7.5 MiB.
    """

    def __init__(self, capacity: int = 16) -> None:
        self._capacity = capacity
        self._captions: OrderedDict[tuple[int, ...], mx.array] = OrderedDict()

    def get(self, tokens: tuple[int, ...]) -> mx.array | None:
        """Return the features of a prompt that was seen recently."""

        if tokens not in self._captions:
            return None
        self._captions.move_to_end(tokens)
        return self._captions[tokens]

    def put(self, tokens: tuple[int, ...], caption: mx.array) -> None:
        """Store evaluated features and drop the least recently used ones."""

        self._captions[tokens] = caption
        self._captions.move_to_end(tokens)
        while len(self._captions) > self._capacity:
            self._captions.popitem(last=False)
