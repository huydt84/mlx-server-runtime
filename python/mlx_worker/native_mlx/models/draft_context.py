"""Target states that a transformer drafter has read for one request."""

from __future__ import annotations

from dataclasses import dataclass, field

import mlx.core as mx

_GROW_TOKENS = 256


@dataclass
class LayerContext:
    """Keys and values of one drafter layer for one request.

    ``(1, heads, tokens, width)`` buffers hold the committed tokens, then room
    for the tokens of one proposal.
    """

    keys: mx.array | None = None
    values: mx.array | None = None
    used: int = 0

    def append(
        self,
        keys: mx.array,
        values: mx.array,
        length: int,
        *,
        window: int | None,
        spare: int,
    ) -> None:
        """Append committed tokens, overwriting the oldest of a windowed layer.

        Positions are already encoded in the keys, so a windowed layer keeps its
        window as a ring.

        Args:
            keys: Keys of the new tokens.
            values: Values of the new tokens.
            length: Tokens committed before them.
            window: Tokens the layer attends to; ``None`` for all.
            spare: Tokens of one proposal to leave room for.
        """

        tokens = int(keys.shape[2])
        if window is not None and tokens > window:
            keys, values = keys[:, :, -window:], values[:, :, -window:]
            length += tokens - window
            tokens = window
        limit = length + tokens if window is None else window
        self._reserve(keys, min(limit, length + tokens) + spare)
        start = length if window is None else length % limit
        first = min(tokens, limit - start)
        for name, value in (("keys", keys), ("values", values)):
            buffer = getattr(self, name)
            buffer[:, :, start : start + first] = value[:, :, :first]
            if first < tokens:
                buffer[:, :, : tokens - first] = value[:, :, first:]
        self.used = min(limit, length + tokens)

    def staged(self) -> StagedTokens:
        """Return a view that adds proposed tokens behind the committed ones."""

        assert self.keys is not None and self.values is not None
        return StagedTokens(self.keys, self.values, self.used)

    def _reserve(self, like: mx.array, tokens: int) -> None:
        held = 0 if self.keys is None else int(self.keys.shape[2])
        if tokens <= held:
            return
        capacity = -(-tokens // _GROW_TOKENS) * _GROW_TOKENS
        shape = (1, int(like.shape[1]), capacity - held, int(like.shape[3]))
        for name in ("keys", "values"):
            buffer = getattr(self, name)
            grown = mx.zeros(shape, dtype=like.dtype)
            if buffer is not None:
                grown = mx.concatenate([buffer, grown], axis=2)
            setattr(self, name, grown)


@dataclass
class StagedTokens:
    """Committed keys and values of one layer with those of one proposal.

    The committed buffers stay as they are, so proposed tokens that are never
    evaluated leave nothing behind.
    """

    keys: mx.array
    values: mx.array
    used: int

    def add(self, keys: mx.array, values: mx.array) -> tuple[mx.array, mx.array]:
        """Add proposed tokens and return the keys and values of every token."""

        start, end = self.used, self.used + int(keys.shape[2])
        region = (mx.array([start]), (2,))
        self.keys = mx.slice_update(self.keys, keys, *region)
        self.values = mx.slice_update(self.values, values, *region)
        self.used = end
        return self.keys[:, :, :end], self.values[:, :, :end]


@dataclass
class DraftContext:
    """Target states one request's drafter has read.

    Attributes:
        length: Committed target tokens read so far.
        summary: State of the last token that a proposal starts from.
        layers: Per-layer keys and values.
    """

    length: int = 0
    summary: mx.array | None = None
    layers: list[LayerContext] = field(default_factory=list)

    def arrays(self) -> list[mx.array]:
        """Return the arrays holding this context."""

        values = [self.summary]
        for layer in self.layers:
            values += [layer.keys, layer.values]
        return [value for value in values if value is not None]
