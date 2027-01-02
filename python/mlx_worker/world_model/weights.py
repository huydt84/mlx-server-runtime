"""Safetensors weight loading and key mapping for V-JEPA 2, 2-AC, and 2.1."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from .checkpoint import (
    CONFIG_FILE,
    WorldModelConfig,
    parse_world_config,
    select_weight_files,
)
from .vjepa import VjepaACPredictor, VjepaEncoder, VjepaMaskedPredictor


@dataclass(frozen=True)
class LoadedWorldModel:
    """Loaded encoder, optional predictor, and normalized configuration."""

    config: WorldModelConfig
    encoder: VjepaEncoder
    ac_predictor: VjepaACPredictor | None
    masked_predictor: VjepaMaskedPredictor | None


def load_world_model(folder: Path) -> LoadedWorldModel:
    """Load a V-JEPA 2, V-JEPA 2-AC, or V-JEPA 2.1 checkpoint from ``folder``."""

    raw_config = json.loads((folder / CONFIG_FILE).read_text(encoding="utf-8"))
    encoder_file, predictor_file = select_weight_files(folder, raw_config)
    raw_weights: dict[str, mx.array] = dict(mx.load(str(encoder_file)))
    predictor_weights: dict[str, mx.array] = {}
    if predictor_file is not None:
        predictor_weights = dict(mx.load(str(predictor_file)))

    combined_shapes = {
        key: tuple(int(dim) for dim in tensor.shape)
        for key, tensor in {**raw_weights, **predictor_weights}.items()
    }
    config = parse_world_config(folder, raw_config, combined_shapes)

    encoder = VjepaEncoder(config)
    _load_encoder_weights(encoder, raw_weights, config)

    ac_predictor: VjepaACPredictor | None = None
    masked_predictor: VjepaMaskedPredictor | None = None
    if config.ac_predictor is not None:
        ac_predictor = VjepaACPredictor(config.ac_predictor)
        _load_ac_predictor_weights(ac_predictor, {**raw_weights, **predictor_weights})
    elif config.masked_predictor is not None:
        masked_predictor = VjepaMaskedPredictor(config.masked_predictor)
        _load_masked_predictor_weights(
            masked_predictor,
            predictor_weights if predictor_weights else raw_weights,
            config.masked_predictor.depth,
        )

    mx.eval(encoder.parameters())
    if ac_predictor is not None:
        mx.eval(ac_predictor.parameters())
    if masked_predictor is not None:
        mx.eval(masked_predictor.parameters())
    return LoadedWorldModel(
        config=config,
        encoder=encoder,
        ac_predictor=ac_predictor,
        masked_predictor=masked_predictor,
    )


def _to_mlx_conv3d(weight: mx.array, in_chans: int) -> mx.array:
    """Convert a PyTorch ``(O, C, T, H, W)`` conv3d kernel to MLX ``(O, T, H, W, C)``."""

    if weight.ndim != 5:
        raise ValueError(f"expected 5D conv3d kernel, got shape {weight.shape}")
    if weight.shape[-1] == in_chans and weight.shape[1] != in_chans:
        return weight
    if weight.shape[1] == in_chans:
        return weight.transpose(0, 2, 3, 4, 1)
    return weight


def _fuse_qkv(
    weights: dict[str, mx.array],
    prefix: str,
    *,
    has_bias: bool,
) -> tuple[mx.array, mx.array | None]:
    if f"{prefix}.qkv.weight" in weights:
        w = weights[f"{prefix}.qkv.weight"]
        b = weights.get(f"{prefix}.qkv.bias") if has_bias else None
        return w, b
    w = mx.concatenate(
        [
            weights[f"{prefix}.query.weight"],
            weights[f"{prefix}.key.weight"],
            weights[f"{prefix}.value.weight"],
        ],
        axis=0,
    )
    b = None
    if has_bias and f"{prefix}.query.bias" in weights:
        b = mx.concatenate(
            [
                weights[f"{prefix}.query.bias"],
                weights[f"{prefix}.key.bias"],
                weights[f"{prefix}.value.bias"],
            ],
            axis=0,
        )
    return w, b


def _load_encoder_weights(
    encoder: VjepaEncoder,
    raw: dict[str, mx.array],
    config: WorldModelConfig,
) -> None:
    is_hf = "encoder.embeddings.patch_embeddings.proj.weight" in raw
    mapped: list[tuple[str, mx.array]] = []

    patch_prefix = (
        "encoder.embeddings.patch_embeddings.proj" if is_hf else "patch_embed.proj"
    )
    mapped.append(
        (
            "patch_embed.proj.weight",
            _to_mlx_conv3d(raw[f"{patch_prefix}.weight"], config.in_chans),
        )
    )
    mapped.append(("patch_embed.proj.bias", raw[f"{patch_prefix}.bias"]))

    if encoder.patch_embed_img is not None:
        img_prefix = (
            "encoder.embeddings.patch_embeddings_img.proj"
            if is_hf
            else "patch_embed_img.proj"
        )
        mapped.append(
            (
                "patch_embed_img.proj.weight",
                _to_mlx_conv3d(raw[f"{img_prefix}.weight"], config.in_chans),
            )
        )
        mapped.append(("patch_embed_img.proj.bias", raw[f"{img_prefix}.bias"]))

    if encoder.img_mod_embed is not None and encoder.video_mod_embed is not None:
        img_mod = "encoder.embeddings.img_mod_embed" if is_hf else "img_mod_embed"
        vid_mod = "encoder.embeddings.video_mod_embed" if is_hf else "video_mod_embed"
        mapped.append(("img_mod_embed", raw[img_mod]))
        mapped.append(("video_mod_embed", raw[vid_mod]))

    layer_prefix = "encoder.layer" if is_hf else "blocks"
    attn_name = "attention" if is_hf else "attn"
    for index in range(config.num_hidden_layers):
        src = f"{layer_prefix}.{index}"
        dst = f"blocks.{index}"
        mapped.append((f"{dst}.norm1.weight", raw[f"{src}.norm1.weight"]))
        mapped.append((f"{dst}.norm1.bias", raw[f"{src}.norm1.bias"]))
        mapped.append((f"{dst}.norm2.weight", raw[f"{src}.norm2.weight"]))
        mapped.append((f"{dst}.norm2.bias", raw[f"{src}.norm2.bias"]))

        qkv_w, qkv_b = _fuse_qkv(raw, f"{src}.{attn_name}", has_bias=config.qkv_bias)
        mapped.append((f"{dst}.attn.qkv.weight", qkv_w))
        if qkv_b is not None:
            mapped.append((f"{dst}.attn.qkv.bias", qkv_b))
        mapped.append(
            (f"{dst}.attn.proj.weight", raw[f"{src}.{attn_name}.proj.weight"])
        )
        mapped.append((f"{dst}.attn.proj.bias", raw[f"{src}.{attn_name}.proj.bias"]))

        mapped.append((f"{dst}.mlp.fc1.weight", raw[f"{src}.mlp.fc1.weight"]))
        mapped.append((f"{dst}.mlp.fc1.bias", raw[f"{src}.mlp.fc1.bias"]))
        mapped.append((f"{dst}.mlp.fc2.weight", raw[f"{src}.mlp.fc2.weight"]))
        mapped.append((f"{dst}.mlp.fc2.bias", raw[f"{src}.mlp.fc2.bias"]))
        if f"{src}.mlp.fc3.weight" in raw:
            mapped.append((f"{dst}.mlp.fc3.weight", raw[f"{src}.mlp.fc3.weight"]))
            mapped.append((f"{dst}.mlp.fc3.bias", raw[f"{src}.mlp.fc3.bias"]))

    if encoder.norms_block:
        norm_prefix = "encoder.norms_block" if is_hf else "norms_block"
        for idx in range(len(encoder.norms_block)):
            mapped.append(
                (f"norms_block.{idx}.weight", raw[f"{norm_prefix}.{idx}.weight"])
            )
            mapped.append((f"norms_block.{idx}.bias", raw[f"{norm_prefix}.{idx}.bias"]))
    else:
        ln_prefix = "encoder.layernorm" if is_hf else "norm"
        mapped.append(("layernorm.weight", raw[f"{ln_prefix}.weight"]))
        mapped.append(("layernorm.bias", raw[f"{ln_prefix}.bias"]))

    encoder.load_weights(mapped, strict=False)


def _load_ac_predictor_weights(
    predictor: VjepaACPredictor, raw: dict[str, mx.array]
) -> None:
    mapped: list[tuple[str, mx.array]] = []
    for key in (
        "predictor_embed.weight",
        "predictor_embed.bias",
        "action_encoder.weight",
        "action_encoder.bias",
        "state_encoder.weight",
        "state_encoder.bias",
        "extrinsics_encoder.weight",
        "extrinsics_encoder.bias",
        "predictor_norm.weight",
        "predictor_norm.bias",
        "predictor_proj.weight",
        "predictor_proj.bias",
    ):
        if key in raw:
            mapped.append((key, raw[key]))

    for index in range(predictor.config.depth):
        prefix = f"predictor_blocks.{index}"
        for suffix in (
            "norm1.weight",
            "norm1.bias",
            "norm2.weight",
            "norm2.bias",
            "attn.qkv.weight",
            "attn.qkv.bias",
            "attn.proj.weight",
            "attn.proj.bias",
            "mlp.fc1.weight",
            "mlp.fc1.bias",
            "mlp.fc2.weight",
            "mlp.fc2.bias",
            "mlp.fc3.weight",
            "mlp.fc3.bias",
        ):
            key = f"{prefix}.{suffix}"
            if key in raw:
                mapped.append((key, raw[key]))

    predictor.load_weights(mapped, strict=False)


def _load_masked_predictor_weights(
    predictor: VjepaMaskedPredictor,
    raw: dict[str, mx.array],
    depth: int,
) -> None:
    is_hf = "predictor.proj.weight" in raw
    mapped: list[tuple[str, mx.array]] = []

    if predictor.predictor_embed_1 is None:
        embed_prefix = (
            "predictor.embeddings.predictor_embeddings"
            if "predictor.embeddings.predictor_embeddings.weight" in raw
            else "predictor.embeddings.predictor_embed"
            if "predictor.embeddings.predictor_embed.weight" in raw
            else "predictor_embed"
        )
        mapped.append(("predictor_embed_0.weight", raw[f"{embed_prefix}.weight"]))
        mapped.append(("predictor_embed_0.bias", raw[f"{embed_prefix}.bias"]))
    else:
        embed_prefix = (
            "predictor.embeddings.predictor_embed"
            if "predictor.embeddings.predictor_embed.0.weight" in raw
            else "predictor_embed"
        )
        mapped.append(("predictor_embed_0.weight", raw[f"{embed_prefix}.0.weight"]))
        mapped.append(("predictor_embed_0.bias", raw[f"{embed_prefix}.0.bias"]))
        mapped.append(("predictor_embed_1.weight", raw[f"{embed_prefix}.2.weight"]))
        mapped.append(("predictor_embed_1.bias", raw[f"{embed_prefix}.2.bias"]))

    mask_prefix = (
        "predictor.embeddings.mask_tokens"
        if "predictor.embeddings.mask_tokens.0" in raw
        else "mask_tokens"
    )
    for idx in range(len(predictor.mask_tokens)):
        key = f"{mask_prefix}.{idx}"
        if key in raw:
            predictor.mask_tokens[idx] = raw[key]

    if predictor.img_mod_embed is not None and predictor.video_mod_embed is not None:
        img_key = (
            "predictor.embeddings.img_mod_embed"
            if "predictor.embeddings.img_mod_embed" in raw
            else "img_mod_embed"
        )
        vid_key = (
            "predictor.embeddings.video_mod_embed"
            if "predictor.embeddings.video_mod_embed" in raw
            else "video_mod_embed"
        )
        if img_key in raw:
            mapped.append(("img_mod_embed", raw[img_key]))
        if vid_key in raw:
            mapped.append(("video_mod_embed", raw[vid_key]))

    layer_prefix = "predictor.layer" if is_hf else "predictor_blocks"
    attn_name = "attention" if is_hf else "attn"
    for index in range(depth):
        src = f"{layer_prefix}.{index}"
        dst = f"blocks.{index}"
        mapped.append((f"{dst}.norm1.weight", raw[f"{src}.norm1.weight"]))
        mapped.append((f"{dst}.norm1.bias", raw[f"{src}.norm1.bias"]))
        mapped.append((f"{dst}.norm2.weight", raw[f"{src}.norm2.weight"]))
        mapped.append((f"{dst}.norm2.bias", raw[f"{src}.norm2.bias"]))

        qkv_w, qkv_b = _fuse_qkv(raw, f"{src}.{attn_name}", has_bias=True)
        mapped.append((f"{dst}.attn.qkv.weight", qkv_w))
        if qkv_b is not None:
            mapped.append((f"{dst}.attn.qkv.bias", qkv_b))
        mapped.append(
            (f"{dst}.attn.proj.weight", raw[f"{src}.{attn_name}.proj.weight"])
        )
        mapped.append((f"{dst}.attn.proj.bias", raw[f"{src}.{attn_name}.proj.bias"]))

        mapped.append((f"{dst}.mlp.fc1.weight", raw[f"{src}.mlp.fc1.weight"]))
        mapped.append((f"{dst}.mlp.fc1.bias", raw[f"{src}.mlp.fc1.bias"]))
        mapped.append((f"{dst}.mlp.fc2.weight", raw[f"{src}.mlp.fc2.weight"]))
        mapped.append((f"{dst}.mlp.fc2.bias", raw[f"{src}.mlp.fc2.bias"]))
        if f"{src}.mlp.fc3.weight" in raw:
            mapped.append((f"{dst}.mlp.fc3.weight", raw[f"{src}.mlp.fc3.weight"]))
            mapped.append((f"{dst}.mlp.fc3.bias", raw[f"{src}.mlp.fc3.bias"]))

    ln_prefix = "predictor.layernorm" if is_hf else "predictor_norm"
    proj_prefix = "predictor.proj" if is_hf else "predictor_proj"
    mapped.append(("layernorm.weight", raw[f"{ln_prefix}.weight"]))
    mapped.append(("layernorm.bias", raw[f"{ln_prefix}.bias"]))
    mapped.append(("proj.weight", raw[f"{proj_prefix}.weight"]))
    mapped.append(("proj.bias", raw[f"{proj_prefix}.bias"]))

    predictor.load_weights(mapped, strict=False)
