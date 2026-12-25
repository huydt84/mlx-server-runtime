"""Tiny random Neutrino-2 draft head with the published file layout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from . import neutrino2_container
from .inkling2_pack import LAYERS, LOOP, PASSES, WINDOW
from .neutrino2_container import HIDDEN
from .tiled_weights import level_matrix

MAGIC = b"FEAG3M01"
FORMAT = "fermion_v51_eagle3_v2_nf4_mac_v2"
HEADS, KV_HEADS, HEAD_DIM, INTERMEDIATE = 4, 2, 64, 256
WINDOWS = (WINDOW, 2 * WINDOW)
VISITS = LAYERS + (PASSES - 1) * len(LOOP)
PASS_ENDS = tuple(LOOP.stop - 1 + step * len(LOOP) for step in range(PASSES))
TAPS = (*PASS_ENDS, VISITS)

_MATRICES = {
    "attn.q_proj": (HEADS * HEAD_DIM, HIDDEN),
    "attn.k_proj": (KV_HEADS * HEAD_DIM, HIDDEN),
    "attn.v_proj": (KV_HEADS * HEAD_DIM, HIDDEN),
    "attn.k_proj_ctx": (KV_HEADS * HEAD_DIM, HIDDEN),
    "attn.v_proj_ctx": (KV_HEADS * HEAD_DIM, HIDDEN),
    "attn.o_proj": (HIDDEN, HEADS * HEAD_DIM),
    "mlp.gate_proj": (INTERMEDIATE, HIDDEN),
    "mlp.up_proj": (INTERMEDIATE, HIDDEN),
    "mlp.down_proj": (HIDDEN, INTERMEDIATE),
}


def head_config() -> dict[str, Any]:
    """Return the ``config`` section of the container header."""

    return {
        "arch": "eagle3_v2_nf4_g128_v2",
        "hidden_size": HIDDEN,
        "num_hidden_layers": len(WINDOWS),
        "intermediate_size": INTERMEDIATE,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-06,
        "rope_theta": 1000000.0,
        "layer_windows": list(WINDOWS),
        "target_layer_ids": list(TAPS),
        "tap_capture_mode": "core_exit_post_l17_plus_final_norm",
        "tap_fusion_mode": "per_channel",
        "weight_scheme": "nf4_g128",
        "rot_mode": "none",
        "nf4_layout": "v51_nf4_g128_u4_tg",
    }


def write_head(
    directory: Path,
    vocab_ids: np.ndarray,
    *,
    name: str = "neutrino-2-draft-mac-v4.weights",
    seed: int = 3,
    config: dict[str, Any] | None = None,
    drop: str | None = None,
) -> dict[str, np.ndarray]:
    """Write a head and return its tensors with matrices decoded.

    Args:
        directory: Drafter directory.
        vocab_ids: Token of each row of the target's frequent tiers.
        name: Container file name.
        seed: Seed of the random weights.
        config: Header fields that replace those of :func:`head_config`.
        drop: Tensor to leave out.
    """

    rng = np.random.default_rng(seed)
    stored: dict[str, np.ndarray] = {"vocab_ids": vocab_ids.astype(np.int32)}
    dense: dict[str, np.ndarray] = {}

    def vector(key: str, *shape: int, mean: float = 1.0) -> None:
        stored[key] = rng.normal(mean, 0.2, size=shape).astype(np.float32)
        dense[key] = stored[key]

    vector("fuse_ch_weight", len(WINDOWS) + 1, len(TAPS), HIDDEN, mean=0.25)
    for tap in range(len(TAPS)):
        vector(f"tap_norm.{tap}", HIDDEN)
    for key in ("step_bias", "gate_tgt", "gate_rec"):
        vector(key, HIDDEN, mean=0.2)
    for key in ("input_dflare_norm", "rec_norm", "norm.weight"):
        vector(key, HIDDEN)
    for layer in range(len(WINDOWS)):
        for key in ("dflare_norm", "in_norm", "post_norm"):
            vector(f"E{layer}.{key}", HIDDEN)
        for key in ("q_norm", "k_norm", "k_norm_ctx"):
            vector(f"E{layer}.{key}", HEAD_DIM)
        for key, (rows, columns) in _MATRICES.items():
            codes, scales, weights = level_matrix(rng, rows, columns, 4)
            stored[f"E{layer}.{key}.pay"] = codes
            stored[f"E{layer}.{key}.sc"] = scales
            dense[f"E{layer}.{key}"] = weights
    if drop is not None:
        del stored[drop]
    directory.mkdir(parents=True, exist_ok=True)
    neutrino2_container.write_container(
        directory / name,
        stored,
        magic=MAGIC,
        format=FORMAT,
        config={**head_config(), **(config or {})},
    )
    return dense
