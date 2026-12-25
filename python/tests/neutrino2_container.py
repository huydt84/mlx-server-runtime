"""Tiny random Neutrino-2 container with the published file layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from . import inkling2_pack
from .inkling2_pack import EXPERTS, HEADS, KV_HEADS, LAYERS, LOOP, OUTPUT, REL_DIM
from .tiled_weights import (
    level_matrix,
    pack_rows,
    random_book,
    random_rotation,
    trellis_matrix,
)

HIDDEN, INTERMEDIATE, HEAD_DIM = 1152, 576, 96
CORRECTION_RANK = 32
MAGIC = b"FV51MAC1"
_GATE_SCALE = 0.2
"""Keeps random gate activations of wide states inside the range of ``tanh``."""

_HEAD_TIERS = (64, 64, 96, 4)
_EMBED_TIERS = (64, 64, 96, 4)


def container_config() -> dict[str, Any]:
    """Return the configuration stored in the container header."""

    config = inkling2_pack.pack_config()
    config["text_config"].update(
        hidden_size=HIDDEN, intermediate_size=INTERMEDIATE, head_dim=HEAD_DIM
    )
    return config


def write_checkpoint(path: Path, seed: int = 0) -> None:
    """Write ``config.json`` and the weight container."""

    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(
        json.dumps({"model_type": "neutrino2", "architectures": ["Neutrino2"]})
    )
    write_container(path / "neutrino-2-mac.weights", tensors(seed))


def write_container(
    path: Path, arrays: dict[str, np.ndarray], magic: bytes = MAGIC, **overrides: Any
) -> None:
    """Write arrays with a header, whose fields ``overrides`` may replace."""

    entries: list[dict[str, Any]] = []
    header: dict[str, Any] = {
        "format": "fermion_v51_mac_v1",
        "config": container_config(),
        "entries": entries,
        **overrides,
    }
    offset = 0
    for name, array in arrays.items():
        entries.append(
            {
                "name": name,
                "offset": offset,
                "nbytes": array.nbytes,
                "dtype": array.dtype.str,
                "shape": list(array.shape),
            }
        )
        offset += -(-array.nbytes // 64) * 64
    base = 64 * (len(json.dumps(header)) // 64 + len(entries) + 2)
    for entry in entries:
        entry["offset"] += base
    encoded = json.dumps(header).encode()
    with path.open("wb") as handle:
        handle.write(magic + len(encoded).to_bytes(8, "little") + encoded)
        for entry, array in zip(entries, arrays.values(), strict=True):
            handle.seek(entry["offset"])
            handle.write(array.tobytes())


def tensors(seed: int = 0) -> dict[str, np.ndarray]:
    """Return every tensor of the tiny container."""

    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {
        "exp_lut_i8": random_book(rng),
        "vocab_lut_i8": random_book(rng),
        "exp_cb128k": np.zeros((2, 4), dtype=np.float16),
        "vocab_cb128k": np.zeros((2, 4), dtype=np.float16),
    }
    steering = inkling2_pack.steering_tensors(rng, HIDDEN, HEAD_DIM)
    biases = []
    for name, value in steering.items():
        array = np.array(value)
        if name.endswith("message_gate.down_proj.weight"):
            array *= _GATE_SCALE
        if name.endswith("e_score_correction_bias"):
            biases.append(array)
        elif not name.startswith("model.visual."):
            arrays[f"side.{name.removeprefix('model.')}"] = array
    arrays["router_bias"] = np.stack(biases)
    for layer in range(LAYERS):
        _add_layer(arrays, rng, layer)
    _add_embedding(arrays, rng)
    _add_head(arrays, rng)
    return arrays


def _add_rotation(
    arrays: dict[str, np.ndarray],
    rng: np.random.Generator,
    names: tuple[str, str],
    width: int,
    blocks: int,
) -> None:
    arrays[names[0]], arrays[names[1]] = random_rotation(rng, width, blocks)


def _add_layer(
    arrays: dict[str, np.ndarray], rng: np.random.Generator, layer: int
) -> None:
    prefix = f"L{layer:02d}"
    query, kv = HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM
    for name, width, blocks in (
        ("attn_in", HIDDEN, 9),
        ("o_in", query, 3),
        ("gu", HIDDEN, 9),
        ("dn", INTERMEDIATE, 9),
    ):
        names = (f"{prefix}.sg.{name}", f"{prefix}.Q.{name}")
        _add_rotation(arrays, rng, names, width, blocks)
    looped = layer in LOOP
    for name, rows, columns, bits in (
        ("q", query, HIDDEN, 4),
        ("k", kv, HIDDEN, 5 if looped else 4),
        ("v", kv, HIDDEN, 5 if looped else 4),
        ("o", HIDDEN, query, 4),
        ("og", query, HIDDEN, 4),
        ("rel", HEADS * REL_DIM, HIDDEN, 4),
    ):
        codes, scales, _ = level_matrix(rng, rows, columns, bits)
        arrays[f"{prefix}.attn.{name}.pay"] = codes
        arrays[f"{prefix}.attn.{name}.sc"] = scales
        if looped and name in ("q", "o"):
            for part, shape in (
                ("A", (rows, CORRECTION_RANK)),
                ("B", (CORRECTION_RANK, columns)),
            ):
                arrays[f"{prefix}.attn.{name}.eora_{part}"] = (
                    rng.normal(size=shape) * 0.05
                ).astype(np.float16)
    meta = np.zeros((EXPERTS, 4), dtype=np.uint32)
    book = arrays["exp_lut_i8"]
    for side, (name, rows, columns) in enumerate(
        (("gu", 2 * INTERMEDIATE, HIDDEN), ("dn", HIDDEN, INTERMEDIATE))
    ):
        payload = []
        offset = 0
        for expert in range(EXPERTS):
            bits = 4 + (expert + layer + side) % 5
            codes, _ = trellis_matrix(rng, rows, columns, bits, book)
            meta[expert, side], meta[expert, 2 + side] = bits, offset
            payload.append(codes)
            offset += codes.size
        arrays[f"{prefix}.moe.{name}_pay"] = np.concatenate(payload)
        arrays[f"{prefix}.moe.{name}_al"] = rng.uniform(
            0.01, 0.03, size=(EXPERTS, rows)
        ).astype(np.float16)
    arrays[f"{prefix}.moe.meta"] = meta


def _add_embedding(arrays: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    _add_rotation(arrays, rng, ("embed.sg", "embed.Q"), HIDDEN, 9)
    tiers = np.repeat(np.arange(4), _EMBED_TIERS)
    rows = np.concatenate([np.arange(count) for count in _EMBED_TIERS])
    order = rng.permutation(OUTPUT)
    arrays["embed.tier_of_tok"] = tiers[order].astype(np.uint8)
    arrays["embed.row_of_tok"] = rows[order].astype(np.uint32)
    for bits, count in zip((4, 3), _EMBED_TIERS, strict=False):
        codes = rng.integers(0, 1 << bits, size=(count, HIDDEN))
        arrays[f"embed.q{bits}_q"] = pack_rows(codes, bits)
        arrays[f"embed.q{bits}_sc"] = _scales(rng, count, HIDDEN // 128)
    count = _EMBED_TIERS[2]
    arrays["embed.tail_p"] = rng.integers(
        0, 256, size=(count, HIDDEN // 576, 126), dtype=np.uint8
    )
    arrays["embed.tail_al"] = _scales(rng, count)
    arrays["embed.t0_w"] = rng.normal(size=(_EMBED_TIERS[3], HIDDEN)).astype(np.float32)


def _add_head(arrays: dict[str, np.ndarray], rng: np.random.Generator) -> None:
    _add_rotation(arrays, rng, ("head.sg", "head.Q"), HIDDEN, 9)
    first, second, third, plain = _HEAD_TIERS
    for name, rows, bits in (("t1", first, 4), ("t2", second, 3)):
        codes, scales, _ = level_matrix(rng, rows, HIDDEN, bits)
        arrays[f"head.{name}_pay"], arrays[f"head.{name}_sc"] = codes, scales
    codes, _ = trellis_matrix(rng, third, HIDDEN, 8, arrays["vocab_lut_i8"])
    arrays["head.t3_pay"] = codes
    arrays["head.t3_al"] = _scales(rng, third)
    arrays["head.t0_w"] = (rng.normal(size=(plain, HIDDEN)) * 0.02).astype(np.float16)
    arrays["head.inv_perm"] = rng.permutation(OUTPUT).astype(np.uint32)


def _scales(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return rng.uniform(0.01, 0.03, size=shape).astype(np.float16)
