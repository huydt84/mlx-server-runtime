"""Fermion Research's draft head for Neutrino-2.

The head is a three-layer transformer that proposes one token at a time. Each
layer attends to the target's states, read at the end of every loop pass and
after the final norm, and to the tokens proposed so far. The first proposal
also starts from the target's last state, and later ones from the head's own
previous state. Tokens are scored with the target's own output rows.

The repository stores the head in a container of the layout described in
:mod:`.fermion_container`. ``docs/adr/0021-neutrino-2-draft-head.md`` records how
the graph was recovered from it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx

from ..activations import swiglu
from ..speculative import DrafterCheckpoint
from ..tiled_matmul import LEVELS4, MAX_ROW_TOKENS, TiledBank, TiledMatrix
from . import inkling2_drafter
from .draft_context import DraftContext, LayerContext, StagedTokens
from .fermion_container import container_paths, read_header, read_tensors
from .inkling2 import Inkling2Config, parse_inkling2_config, visit_output
from .neutrino2_checkpoint import load_neutrino2_config

CONTAINER_MAGIC = b"FEAG3M01"
CONTAINER_FORMAT = "fermion_v51_eagle3_v2_nf4_mac_v2"

_GRAPH = {
    "arch": "eagle3_v2_nf4_g128_v2",
    "tap_capture_mode": "core_exit_post_l17_plus_final_norm",
    "tap_fusion_mode": "per_channel",
    "weight_scheme": "nf4_g128",
    "rot_mode": "none",
    "nf4_layout": "v51_nf4_g128_u4_tg",
}
"""Header fields that name the only graph and matrix layout this module runs."""

_MAX_DRAFT_TOKENS = MAX_ROW_TOKENS - 1
"""Verifying more would leave the steps that match one-token steps exactly."""

_LAUNCH_TOKENS = 3
"""Proposed tokens to compute before checking whether more are worthwhile."""

_REVISION = re.compile(r"-v(\d+)$")


@dataclass(frozen=True)
class HeadConfig:
    """Shape of a draft head."""

    hidden_size: int
    intermediate_size: int
    heads: int
    kv_heads: int
    head_dim: int
    eps: float
    rope_theta: float
    windows: tuple[int, ...]
    taps: tuple[int, ...]

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> HeadConfig:
        """Read the ``config`` section of a container header.

        Raises:
            ValueError: If the head uses another graph or matrix layout.
        """

        for name, expected in _GRAPH.items():
            if raw.get(name) != expected:
                raise ValueError(
                    f"draft head has {name} {raw.get(name)!r}; only {expected!r} "
                    "is supported"
                )
        try:
            config = cls(
                hidden_size=int(raw["hidden_size"]),
                intermediate_size=int(raw["intermediate_size"]),
                heads=int(raw["num_attention_heads"]),
                kv_heads=int(raw["num_key_value_heads"]),
                head_dim=int(raw["head_dim"]),
                eps=float(raw["rms_norm_eps"]),
                rope_theta=float(raw["rope_theta"]),
                windows=tuple(int(window) for window in raw["layer_windows"]),
                taps=tuple(int(visit) for visit in raw["target_layer_ids"]),
            )
            layers = int(raw["num_hidden_layers"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"draft head config is malformed: {exc}") from exc
        if layers != len(config.windows) or min(config.windows, default=0) <= 0:
            raise ValueError("draft head needs one attention window per layer")
        return config

    def matrices(self) -> dict[str, tuple[int, int]]:
        """Return rows and columns of one layer's matrices by stored name."""

        hidden, inner = self.hidden_size, self.intermediate_size
        query, kv = self.heads * self.head_dim, self.kv_heads * self.head_dim
        return {
            "attn.q_proj": (query, hidden),
            "attn.k_proj": (kv, hidden),
            "attn.v_proj": (kv, hidden),
            "attn.k_proj_ctx": (kv, hidden),
            "attn.v_proj_ctx": (kv, hidden),
            "attn.o_proj": (hidden, query),
            "mlp.gate_proj": (inner, hidden),
            "mlp.up_proj": (inner, hidden),
            "mlp.down_proj": (hidden, inner),
        }

    def vectors(self) -> dict[str, tuple[int, ...]]:
        """Return the shape of every unpacked tensor by stored name."""

        hidden, layers, taps = self.hidden_size, len(self.windows), len(self.taps)
        shapes: dict[str, tuple[int, ...]] = {
            "fuse_ch_weight": (layers + 1, taps, hidden),
            **{f"tap_norm.{tap}": (hidden,) for tap in range(taps)},
        }
        for name in (
            "step_bias",
            "gate_tgt",
            "gate_rec",
            "input_dflare_norm",
            "rec_norm",
            "norm.weight",
        ):
            shapes[name] = (hidden,)
        for layer in range(layers):
            for name in ("dflare_norm", "in_norm", "post_norm"):
                shapes[f"E{layer}.{name}"] = (hidden,)
            for name in ("q_norm", "k_norm", "k_norm_ctx"):
                shapes[f"E{layer}.{name}"] = (self.head_dim,)
        return shapes


@dataclass(frozen=True)
class Neutrino2DrafterCheckpoint:
    """Resolved draft head.

    Attributes:
        weights: Container file.
        entries: Tensor records of its header.
        config: Shape of the head.
        target_config: Configuration of the served model.
    """

    weights: Path
    entries: list[dict[str, Any]]
    config: HeadConfig
    target_config: Inkling2Config

    @property
    def nbytes(self) -> int:
        """Return the bytes of the head, which shares the target's output rows."""

        return self.weights.stat().st_size

    @property
    def kv_share(self) -> float:
        """Return the part of the KV budget that head contexts need.

        Layers with the target's own window are a smaller part of the head than
        of the target, so the wider layers bound the share.
        """

        target = self.target_config.num_visits - len(self.target_config.window_visits)
        own = sum(
            window > self.target_config.window_size for window in self.config.windows
        )
        return own / (own + target)

    def build(self, target: Any) -> Neutrino2Drafter:
        """Load the head for a loaded target model."""

        return Neutrino2Drafter(self, target)


def load_drafter(drafter_path: Path, model_path: Path) -> DrafterCheckpoint:
    """Open a drafter for Neutrino-2, choosing its kind by its files.

    A directory that holds the draft head's Apple silicon container is opened
    as a draft head, and any other one as an Inkling-2-Mini drafter.

    Args:
        drafter_path: Local drafter checkpoint directory.
        model_path: Local directory of the served checkpoint.

    Returns:
        The drafter checkpoint.

    Raises:
        ValueError: If the directory is not a supported drafter of the model.
    """

    heads = container_paths(drafter_path, CONTAINER_MAGIC)
    if not heads:
        if any(drafter_path.glob("*.weights")):
            raise ValueError(
                "native-mlx loads the Neutrino-2 draft head only from its Apple "
                "silicon container (neutrino-2-draft-mac-v4.weights)"
            )
        return inkling2_drafter.load_drafter(drafter_path, model_path)
    path = max(heads, key=_revision)
    header = read_header(path, CONTAINER_FORMAT)
    raw = header.get("config")
    config = HeadConfig.parse(raw if isinstance(raw, dict) else {})
    target = parse_inkling2_config(load_neutrino2_config(model_path))
    if config.hidden_size != target.hidden_size:
        raise ValueError("draft head and target hidden sizes differ")
    if max(config.taps) > target.num_visits:
        raise ValueError("draft head reads a visit the target does not have")
    _check_shapes(path, header["entries"], config)
    return Neutrino2DrafterCheckpoint(path, header["entries"], config, target)


def _revision(path: Path) -> int:
    match = _REVISION.search(path.stem)
    return int(match.group(1)) if match else 0


def _check_shapes(
    path: Path, entries: list[dict[str, Any]], config: HeadConfig
) -> None:
    """Reject a head whose records do not fit its configuration."""

    expected = {name: list(shape) for name, shape in config.vectors().items()}
    for layer in range(len(config.windows)):
        for name, (rows, columns) in config.matrices().items():
            expected[f"E{layer}.{name}.pay"] = [rows * columns // 2]
            expected[f"E{layer}.{name}.sc"] = [rows * columns // 128]
    shapes = {entry.get("name"): entry.get("shape") for entry in entries}
    if "vocab_ids" not in shapes:
        raise ValueError(f"{path.name} has no 'vocab_ids'")
    for name, shape in expected.items():
        if shapes.get(name) != shape:
            raise ValueError(
                f"{path.name} stores {name!r} as {shapes.get(name)}, not {shape}"
            )


class _HeadLayer:
    def __init__(
        self,
        weights: dict[str, mx.array],
        index: int,
        config: HeadConfig,
        book: mx.array,
    ):
        prefix = f"E{index}"
        shapes = config.matrices()

        def bank(*names: str) -> TiledBank:
            return TiledBank(
                shapes[names[0]][1],
                [
                    TiledMatrix(
                        LEVELS4,
                        shapes[name][0],
                        weights.pop(f"{prefix}.{name}.pay"),
                        weights.pop(f"{prefix}.{name}.sc"),
                    )
                    for name in names
                ],
                book,
            )

        def norm(name: str) -> mx.array:
            return weights.pop(f"{prefix}.{name}")

        self.window = config.windows[index]
        self.tap_norm = norm("dflare_norm")
        self.input_norm = norm("in_norm")
        self.mlp_norm = norm("post_norm")
        self.query_norm = norm("q_norm")
        self.key_norm = norm("k_norm")
        self.context_key_norm = norm("k_norm_ctx")
        self.qkv = bank("attn.q_proj", "attn.k_proj", "attn.v_proj")
        self.context_kv = bank("attn.k_proj_ctx", "attn.v_proj_ctx")
        self.output = bank("attn.o_proj")
        self.gate_up = bank("mlp.gate_proj", "mlp.up_proj")
        self.down = bank("mlp.down_proj")

    def banks(self) -> list[TiledBank]:
        return [self.qkv, self.context_kv, self.output, self.gate_up, self.down]


class Neutrino2Drafter:
    """Draft head bound to one target model."""

    max_draft_tokens = _MAX_DRAFT_TOKENS
    launch_tokens = _LAUNCH_TOKENS

    def __init__(self, files: Neutrino2DrafterCheckpoint, target: Any):
        config = files.config
        self.config = config
        self.embedding = target.embedding
        self.head = target.head.frequent_tokens()
        self.taps = tuple(
            visit if visit == target.num_layers else visit_output(visit)
            for visit in config.taps
        )
        names = [*config.vectors(), "vocab_ids"]
        for layer in range(len(config.windows)):
            for matrix in config.matrices():
                names += [f"E{layer}.{matrix}.pay", f"E{layer}.{matrix}.sc"]
        weights = dict(read_tensors(files.weights, files.entries, names))
        if not mx.array_equal(weights.pop("vocab_ids"), self.head.tokens).item():
            raise ValueError("draft head was made for another output head")
        self.tap_norms = mx.stack(
            [weights.pop(f"tap_norm.{tap}") for tap in range(len(config.taps))]
        )
        self.fuse = weights.pop("fuse_ch_weight")
        self.step_bias = weights.pop("step_bias")
        self.target_gate = weights.pop("gate_tgt")
        self.target_norm = weights.pop("input_dflare_norm")
        self.state_gate = weights.pop("gate_rec")
        self.state_norm = weights.pop("rec_norm")
        self.final_norm = weights.pop("norm.weight")
        self.layers = [
            _HeadLayer(weights, layer, config, self.head.bank.book)
            for layer in range(len(config.windows))
        ]
        mx.eval(
            self.head.tokens,
            self.tap_norms,
            [bank.arrays() for layer in self.layers for bank in layer.banks()],
        )

    def new_context(self) -> DraftContext:
        """Return the context of a request with no committed tokens."""

        return DraftContext(layers=[LayerContext() for _ in self.layers])

    def read(self, context: DraftContext, taps: mx.array) -> None:
        """Append committed target states to a request's context.

        Args:
            context: The request's context.
            taps: ``(tokens, taps, hidden)`` target states.
        """

        config = self.config
        tokens = int(taps.shape[0])
        taps = self._norm(taps, None) * self.tap_norms
        for index, (layer, state) in enumerate(
            zip(self.layers, context.layers, strict=True)
        ):
            mixed = self._norm((taps * self.fuse[index]).sum(axis=1), layer.tap_norm)
            kv = layer.context_kv(mixed[None].astype(mx.float16)).reshape(
                1, tokens, 2 * config.kv_heads, config.head_dim
            )
            keys = self._norm(kv[:, :, : config.kv_heads], layer.context_key_norm)
            state.append(
                self._rope(keys, context.length),
                kv[:, :, config.kv_heads :].transpose(0, 2, 1, 3).astype(mx.float16),
                context.length,
                window=layer.window,
                spare=self.max_draft_tokens,
            )
        context.length += tokens
        last = (taps[-1] * self.fuse[len(self.layers)]).sum(axis=0)
        context.summary = self.target_gate * self._norm(last, self.target_norm)

    def propose(
        self, context: DraftContext, token: mx.array, count: int
    ) -> tuple[list[mx.array], list[mx.array]]:
        """Propose the tokens that follow ``token``.

        Args:
            context: Context of every committed token before ``token``.
            token: ``(1,)`` last sampled token.
            count: Tokens to propose, at most ``max_draft_tokens``.

        Returns:
            ``count`` ``(1,)`` int32 proposed tokens and the float32 probability
            of each among the frequent tokens. Evaluating a token computes only
            the tokens through it.
        """

        carried = context.summary
        assert carried is not None
        staged = [state.staged() for state in context.layers]
        proposed = []
        confidences = []
        for step in range(count):
            hidden = self.embedding(token) + self.step_bias + carried
            for layer, state in zip(self.layers, staged, strict=True):
                hidden = self._layer(layer, state, hidden, context.length + step)
            logits = self.head(self._norm(hidden, self.final_norm))
            token = self.head.tokens[mx.argmax(logits, axis=-1)]
            carried = self.state_gate * self._norm(hidden, self.state_norm)
            proposed.append(token)
            confidences.append(
                mx.exp(mx.max(logits, axis=-1) - mx.logsumexp(logits, axis=-1))
            )
        return proposed, confidences

    def _layer(
        self,
        layer: _HeadLayer,
        state: StagedTokens,
        hidden: mx.array,
        position: int,
    ) -> mx.array:
        """Run one layer on the ``(1, hidden)`` state of one proposed token."""

        config = self.config
        query_dim = config.heads * config.head_dim
        normed = self._norm(hidden, layer.input_norm)
        qkv = layer.qkv(normed[None].astype(mx.float16))
        queries = qkv[:, :query_dim].reshape(1, 1, config.heads, config.head_dim)
        kv = qkv[:, query_dim:].reshape(1, 1, 2 * config.kv_heads, config.head_dim)
        keys = self._norm(kv[:, :, : config.kv_heads], layer.key_norm)
        keys, values = state.add(
            self._rope(keys, position),
            kv[:, :, config.kv_heads :].transpose(0, 2, 1, 3).astype(mx.float16),
        )
        attention = mx.fast.scaled_dot_product_attention(
            self._rope(self._norm(queries, layer.query_norm), position),
            keys,
            values,
            scale=config.head_dim**-0.5,
        )
        attention = attention.transpose(0, 2, 1, 3).reshape(1, 1, query_dim)
        hidden = hidden + layer.output(attention)
        normed = self._norm(hidden, layer.mlp_norm)
        gate, up = mx.split(layer.gate_up(normed[None].astype(mx.float16)), 2, axis=-1)
        return hidden + layer.down(swiglu(gate, up)[None].astype(mx.float16))

    def _norm(self, x: mx.array, weight: mx.array | None) -> mx.array:
        return mx.fast.rms_norm(x.astype(mx.float32), weight, self.config.eps)

    def _rope(self, x: mx.array, offset: int) -> mx.array:
        """Rotate ``(1, tokens, heads, width)`` and move the heads forward."""

        return mx.fast.rope(
            x.transpose(0, 2, 1, 3),
            self.config.head_dim,
            traditional=False,
            base=self.config.rope_theta,
            scale=1.0,
            offset=offset,
        ).astype(mx.float16)
