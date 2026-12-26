"""Neutrino-2 text model served from its Apple silicon container.

Neutrino-2 is Fermion Research's recompression of Inkling-2-Mini: the looped
graph of :mod:`.inkling2` is unchanged and only the matrices are stored
differently. Attention, embedding, and output matrices hold 3 to 5-bit
Lloyd-Max levels, experts and rare tokens hold trellis codes of 1 to 2 bits
per weight, and the query and output projections of looped layers add a
low-rank correction in the unrotated basis.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import mlx.core as mx

from ..packed_matmul import ExpertPlan
from ..tiled_matmul import (
    LEVELS3,
    LEVELS4,
    LEVELS5,
    BlockRotation,
    TiledBank,
    TiledExperts,
    TiledMatrix,
    decode_embedding,
    expand_book,
    gate_inputs,
    gated_products,
)
from .inkling2 import (
    Inkling2Config,
    Inkling2LoopForConditionalGeneration,
    TokenShortlist,
    Weights,
    parse_inkling2_config,
    rms_norm,
    small_product,
)
from .neutrino2_checkpoint import (
    Neutrino2WeightAdapter,
    load_neutrino2_config,
    load_neutrino2_weight_index,
    load_neutrino2_weights,
)

_PROJECTIONS = ("q", "k", "v", "rel", "og")
_SIDES = ("gu", "dn")
_HEAD_TRELLIS_BITS = 8
_SHORTLIST_CHUNK = 4096
_PLAIN_TIER = 3
_FUSED_TOKENS = 16


class LowRankCorrection:
    """Correction ``A (B x)`` added to a packed product."""

    def __init__(self, up: mx.array, down: mx.array):
        self.up = up
        self.down = down

    def arrays(self) -> list[mx.array]:
        """Return the arrays the correction keeps alive."""

        return [self.up, self.down]

    def __call__(
        self, x: mx.array, gate: tuple[mx.array, int] | None = None
    ) -> tuple[mx.array, mx.array]:
        """Return ``A`` and ``B x`` for :class:`TiledBank` to multiply and add."""

        if int(x.shape[0]) <= _FUSED_TOKENS:
            return self.up, gated_products(x, self.down, gate)
        if gate is not None:
            x = gate_inputs(x, gate)
        return self.up, x @ self.down.T


class Neutrino2Projections:
    """Attention projections of one layer, which share one input rotation."""

    def __init__(self, config: Inkling2Config, weights: Neutrino2Weights, layer: int):
        prefix = f"L{layer:02d}"
        kv_width = config.num_key_value_heads * config.head_dim
        query_width = config.num_attention_heads * config.head_dim
        rel_width = config.num_attention_heads * config.rel_dim
        widths = (query_width, kv_width, kv_width, rel_width, query_width)
        self.sources = 1 if layer in config.window_layers else 3
        inputs = (0, 0, 0, 0, 0) if self.sources == 1 else (0, 1, 2, 0, 0)
        self.rotation = weights.rotation(f"{prefix}.sg.attn_in", f"{prefix}.Q.attn_in")
        self.bank = TiledBank(
            config.hidden_size,
            [
                weights.level_matrix(
                    f"{prefix}.attn.{name}", rows, config.hidden_size, source
                )
                for name, rows, source in zip(_PROJECTIONS, widths, inputs, strict=True)
            ],
            weights.expert_book,
        )
        self.ranges: list[tuple[int, int]] = []
        start = 0
        for width in widths:
            self.ranges.append((start, start + width))
            start += width
        self.correction = weights.correction(f"{prefix}.attn.q")

    def arrays(self) -> list[mx.array]:
        """Return the arrays the projections keep alive."""

        correction = self.correction.arrays() if self.correction else []
        return [*self.rotation.arrays(), *self.bank.arrays(), *correction]

    def __call__(self, x: mx.array) -> mx.array:
        """Return the products of ``(3, tokens, hidden)`` normalized inputs."""

        correction = self.correction(x[0]) if self.correction else None
        return self.bank(self.rotation(x[: self.sources]), correction)


class Neutrino2Output:
    """Gated output projection of one layer."""

    def __init__(self, config: Inkling2Config, weights: Neutrino2Weights, layer: int):
        prefix = f"L{layer:02d}"
        width = config.num_attention_heads * config.head_dim
        self.rotation = weights.rotation(f"{prefix}.sg.o_in", f"{prefix}.Q.o_in")
        self.bank = TiledBank(
            width,
            [weights.level_matrix(f"{prefix}.attn.o", config.hidden_size, width)],
            weights.expert_book,
        )
        self.correction = weights.correction(f"{prefix}.attn.o")

    def arrays(self) -> list[mx.array]:
        """Return the arrays the projection keeps alive."""

        correction = self.correction.arrays() if self.correction else []
        return [*self.rotation.arrays(), *self.bank.arrays(), *correction]

    def __call__(self, x: mx.array, gate: tuple[mx.array, int]) -> mx.array:
        """Return the product of the sigmoid-gated ``(1, tokens, width)`` input."""

        correction = self.correction(x[0], gate) if self.correction else None
        return self.bank(self.rotation(x, gate=gate), correction)


class Neutrino2ExpertSide:
    """The expert matrices of one side (gate-up or down) of a layer."""

    def __init__(
        self,
        config: Inkling2Config,
        weights: Neutrino2Weights,
        layer: int,
        side: str,
        layout: mx.array,
    ):
        prefix = f"L{layer:02d}"
        gate_up = side == "gu"
        self.rotation = weights.rotation(f"{prefix}.sg.{side}", f"{prefix}.Q.{side}")
        self.experts = TiledExperts(
            config.hidden_size if gate_up else config.intermediate_size,
            2 * config.intermediate_size if gate_up else config.hidden_size,
            weights.take(f"{prefix}.moe.{side}_pay"),
            weights.take(f"{prefix}.moe.{side}_al"),
            layout,
            _SIDES.index(side),
            weights.expert_book,
        )
        self.block_tokens = self.experts.block_tokens

    def arrays(self) -> list[mx.array]:
        """Return the arrays the experts keep alive."""

        return [*self.rotation.arrays(), *self.experts.arrays()]

    def __call__(
        self,
        x: mx.array,
        experts: mx.array,
        plan: ExpertPlan,
        *,
        x_div: int,
        soft_caps: mx.array | None = None,
    ) -> mx.array:
        """Multiply each slot's input with its expert.

        See ``inkling2.PackedExperts.__call__`` for the arguments.
        """

        rotated = self.rotation(x[None], soft_caps=soft_caps)[0]
        return self.experts(rotated, experts, plan, x_div=x_div)


class Neutrino2Embedding:
    """Token embedding stored in four frequency tiers."""

    def __init__(self, config: Inkling2Config, weights: Neutrino2Weights):
        self.width = config.hidden_size
        self.rotation = weights.rotation("embed.sg", "embed.Q")
        self.tables = {
            "tiers": weights.take("embed.tier_of_tok"),
            "rows": weights.take("embed.row_of_tok"),
            "codes4": weights.take("embed.q4_q"),
            "scales4": weights.take("embed.q4_sc"),
            "codes3": weights.take("embed.q3_q"),
            "scales3": weights.take("embed.q3_sc"),
            "streams": weights.take("embed.tail_p"),
            "stream_scales": weights.take("embed.tail_al"),
            "plain": weights.take("embed.t0_w"),
            "book": weights.vocab_book,
        }
        self.norm = weights.take("model.embed_tokens.embed_norm.weight", mx.float32)
        mx.eval(self.arrays())

    def arrays(self) -> list[mx.array]:
        """Return the arrays the embedding keeps alive."""

        return [*self.rotation.arrays(), *self.tables.values(), self.norm]

    def __call__(self, tokens: mx.array) -> mx.array:
        stored = decode_embedding(tokens, self.tables, self.width)
        plain = self.tables["tiers"][tokens] == _PLAIN_TIER
        rows = mx.where(plain[:, None], stored, self.rotation.inverse(stored))
        return rms_norm(rows, self.norm)


class Neutrino2Head:
    """Output projection stored in four frequency tiers."""

    def __init__(self, config: Inkling2Config, weights: Neutrino2Weights):
        width = config.hidden_size
        self.rotation = weights.rotation("head.sg", "head.Q")
        tail_scales = weights.take("head.t3_al")
        self.frequent = weights.level_matrix("head.t1", None, width)
        self.bank = TiledBank(
            width,
            [
                self.frequent,
                weights.level_matrix("head.t2", None, width, bits=3),
                TiledMatrix(
                    _HEAD_TRELLIS_BITS,
                    int(tail_scales.size),
                    weights.take("head.t3_pay"),
                    tail_scales,
                ),
            ],
            weights.vocab_book,
        )
        self.plain = weights.take_float("head.t0_w")
        self.position = weights.take("head.inv_perm").astype(mx.int32)
        self.softcap = config.final_softcap
        mx.eval(self.rotation.arrays(), self.bank.arrays(), self.plain, self.position)

    def __call__(self, hidden: mx.array) -> mx.array:
        rotated = self.rotation(hidden[None])
        ordered = mx.concatenate(
            [self.bank(rotated), small_product(hidden, self.plain)], axis=-1
        )
        logits = ordered[:, self.position]
        return mx.tanh(logits / self.softcap) * self.softcap

    def frequent_tokens(self) -> FrequentTokens:
        """Return the output rows of the 4-bit and unpacked tiers."""

        order = mx.argsort(self.position)
        tokens = mx.concatenate(
            [order[: self.frequent.rows], order[-int(self.plain.shape[0]) :]]
        )
        return FrequentTokens(
            self.rotation,
            self.bank.first_matrix(self.frequent),
            self.plain,
            tokens.astype(mx.int32),
            self.softcap,
        )

    def shortlist(self, buckets: int, bits: int) -> TokenShortlist:
        """Return a compact head over the rows of the 4-bit tier.

        Args:
            buckets: Ignored: only the first tier is stored densely enough to
                requantize.
            bits: Bits of the requantized rows.
        """

        del buckets
        order = mx.argsort(self.position)
        return TokenShortlist(self._frequent_rows(), order, bits)

    def _frequent_rows(self) -> Iterator[mx.array]:
        width = self.bank.input_width
        identity = mx.eye(width, dtype=mx.float16)
        bank = TiledBank(width, [self.frequent], self.bank.book)
        rows = mx.concatenate(
            [
                bank(identity[None, first : first + 256])
                for first in range(0, width, 256)
            ]
        ).T
        for first in range(0, self.frequent.rows, _SHORTLIST_CHUNK):
            yield self.rotation.inverse(rows[first : first + _SHORTLIST_CHUNK])


@dataclass(frozen=True)
class FrequentTokens:
    """The target's own output rows of its most frequent tokens.

    Attributes:
        rotation: Input rotation of the packed rows.
        bank: Packed rows, shared with the full head.
        plain: Unpacked rows, which follow the packed ones.
        tokens: Token of each row.
        softcap: Bound of the logits.
    """

    rotation: BlockRotation
    bank: TiledBank
    plain: mx.array
    tokens: mx.array
    softcap: float

    def __call__(self, hidden: mx.array) -> mx.array:
        """Return ``(rows, tokens)`` logits of ``(rows, hidden)`` states."""

        packed = self.bank(self.rotation(hidden[None]))
        logits = mx.concatenate([packed, small_product(hidden, self.plain)], axis=-1)
        return mx.tanh(logits / self.softcap) * self.softcap


class Neutrino2Weights(Weights):
    """Container tensors and the modules that read them."""

    def __init__(self, weights: list[tuple[str, mx.array]]):
        super().__init__(weights)
        self.expert_book = expand_book(self.take("exp_lut_i8"))
        self.vocab_book = expand_book(self.take("vocab_lut_i8"))
        self._router_bias = self.take("router_bias", mx.float32)

    def rotation(self, signs: str, factor: str) -> BlockRotation:
        return BlockRotation(self.take(signs), self.take(factor))

    def correction(self, prefix: str) -> LowRankCorrection | None:
        if not self.has(f"{prefix}.eora_A"):
            return None
        return LowRankCorrection(
            self.take_float(f"{prefix}.eora_A"), self.take_float(f"{prefix}.eora_B")
        )

    def level_matrix(
        self,
        prefix: str,
        rows: int | None,
        columns: int,
        source: int = 0,
        bits: int | None = None,
    ) -> TiledMatrix:
        joint = "_" if prefix.startswith("head.") else "."
        codes = self.take(f"{prefix}{joint}pay")
        scales = self.take(f"{prefix}{joint}sc")
        if rows is None:
            rows = codes.size * 8 // (columns * (bits or 4))
        stored_bits = codes.size * 8 // (rows * columns)
        formats = {3: LEVELS3, 4: LEVELS4, 5: LEVELS5}
        if stored_bits not in formats:
            raise ValueError(f"{prefix} stores {stored_bits} bits per weight")
        return TiledMatrix(formats[stored_bits], rows, codes, scales, source)

    def router_bias(self, layer: int) -> mx.array:
        return self._router_bias[layer]

    def projections(self, config: Inkling2Config, layer: int) -> Any:
        return Neutrino2Projections(config, self, layer)

    def output(self, config: Inkling2Config, layer: int) -> Any:
        return Neutrino2Output(config, self, layer)

    def expert_sides(self, config: Inkling2Config, layer: int) -> tuple[Any, Any]:
        layout = self.take(f"L{layer:02d}.moe.meta")
        gate_up, down = (
            Neutrino2ExpertSide(config, self, layer, side, layout) for side in _SIDES
        )
        return gate_up, down

    def embedding(self, config: Inkling2Config) -> Any:
        return Neutrino2Embedding(config, self)

    def head(self, config: Inkling2Config) -> Any:
        return Neutrino2Head(config, self)


def build_neutrino2_model(
    config: Inkling2Config, weights: list[tuple[str, mx.array]]
) -> Inkling2LoopForConditionalGeneration:
    """Construct the looped graph over tiled weights, consuming ``weights``."""

    return Inkling2LoopForConditionalGeneration(config, Neutrino2Weights(weights))


__all__ = [
    "Neutrino2WeightAdapter",
    "build_neutrino2_model",
    "load_neutrino2_config",
    "load_neutrino2_weight_index",
    "load_neutrino2_weights",
    "parse_inkling2_config",
]
