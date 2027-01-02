"""Checkpoint discovery, architecture metadata, and hub download for JEPA world models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

WorldArchitecture = Literal["vjepa2-ac", "vjepa2", "vjepa2.1"]

CONFIG_FILE = "config.json"
VIDEO_PREPROCESSOR_FILE = "video_preprocessor_config.json"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ENCODER_HIERARCHICAL_LAYERS: dict[int, tuple[int, ...]] = {
    4: (0, 1, 2, 3),
    8: (1, 3, 5, 7),
    12: (2, 5, 8, 11),
    20: (4, 9, 14, 19),
    24: (5, 11, 17, 23),
    40: (9, 19, 29, 39),
    48: (11, 23, 37, 47),
}


@dataclass(frozen=True)
class ACPredictorConfig:
    """Configuration for the frame-causal 7-DoF action-conditioned predictor."""

    embed_dim: int
    predictor_embed_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float
    action_dim: int
    state_dim: int
    use_extrinsics: bool
    layer_norm_eps: float
    grid_size: int
    use_silu: bool
    wide_silu: bool


@dataclass(frozen=True)
class MaskedPredictorConfig:
    """Configuration for a masked-token JEPA latent predictor."""

    input_dim: int
    predictor_embed_dim: int
    output_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float
    num_mask_tokens: int
    layer_norm_eps: float
    grid_size: int
    modality_embedding: bool
    interleaved_rope: bool
    interpolate_rope: bool
    pretrained_grid_size: int
    use_silu: bool
    wide_silu: bool
    hierarchical_input_levels: int


@dataclass(frozen=True)
class WorldModelConfig:
    """Normalized configuration shared across V-JEPA 2, 2-AC, and 2.1 checkpoints."""

    architecture: WorldArchitecture
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    mlp_hidden_dim: int
    patch_size: int
    tubelet_size: int
    crop_size: int
    resize_short_side: int
    in_chans: int
    layer_norm_eps: float
    qkv_bias: bool
    use_silu: bool
    wide_silu: bool
    interleaved_rope: bool
    interpolate_rope: bool
    pretrained_grid_size: int
    img_temporal_dim_size: int | None
    modality_embedding: bool
    hierarchical_layers: tuple[int, ...]
    distillation_layers: tuple[int, ...]
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    ac_predictor: ACPredictorConfig | None
    masked_predictor: MaskedPredictorConfig | None

    @property
    def grid_size(self) -> int:
        """Spatial patch grid width and height for the default crop size."""

        return self.crop_size // self.patch_size


def is_world_model_config(config: dict[str, Any]) -> bool:
    """Return whether a parsed ``config.json`` describes a supported JEPA world model."""

    model_type = str(config.get("model_type", "")).lower()
    if model_type in {"vjepa2", "vjepa21", "vjepa2_1"}:
        return True
    hf_repo = str(config.get("hf_repo", "")).lower()
    if "vjepa2" in hf_repo:
        return True
    architectures = config.get("architectures")
    if isinstance(architectures, list):
        names = {str(item) for item in architectures}
        if names & {"VJEPA2Model", "VJEPA21Model"}:
            return True
    return False


def detect_architecture(
    config: dict[str, Any], weight_keys: set[str] | None = None
) -> WorldArchitecture:
    """Classify a world-model checkpoint into ``vjepa2-ac``, ``vjepa2``, or ``vjepa2.1``."""

    if weight_keys is not None and "action_encoder.weight" in weight_keys:
        return "vjepa2-ac"
    hf_repo = str(config.get("hf_repo", "")).lower()
    if "vjepa2-ac" in hf_repo or "vjepa2_ac" in hf_repo:
        return "vjepa2-ac"
    model_type = str(config.get("model_type", "")).lower()
    if model_type in {"vjepa21", "vjepa2_1"}:
        return "vjepa2.1"
    architectures = config.get("architectures")
    if isinstance(architectures, list) and "VJEPA21Model" in architectures:
        return "vjepa2.1"
    if model_type == "vjepa2" or "vjepa2" in hf_repo:
        return "vjepa2"
    raise ValueError(
        f"unsupported world model configuration (model_type={model_type!r})"
    )


def resolve_checkpoint(model_ref: str) -> Path:
    """Return a local folder containing the checkpoint config and safetensors."""

    local = Path(model_ref).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import hf_hub_download, snapshot_download

    config_path = Path(hf_hub_download(model_ref, CONFIG_FILE))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    allow_patterns = _hub_allow_patterns(config)
    return Path(
        snapshot_download(
            model_ref,
            allow_patterns=allow_patterns,
            ignore_patterns=["original/*", "*.pth", "*.pt", "*.ipynb"],
        )
    )


def _hub_allow_patterns(config: dict[str, Any]) -> list[str]:
    files = config.get("files")
    if isinstance(files, dict):
        patterns = [CONFIG_FILE, VIDEO_PREPROCESSOR_FILE]
        if "float16" in files:
            patterns.append(str(files["float16"]))
        elif "float32" in files:
            patterns.append(str(files["float32"]))
        if "predictor_float16" in files:
            patterns.append(str(files["predictor_float16"]))
        elif "predictor_float32" in files:
            patterns.append(str(files["predictor_float32"]))
        return patterns
    return [CONFIG_FILE, VIDEO_PREPROCESSOR_FILE, "*.safetensors", "*.index.json"]


def select_weight_files(
    folder: Path, config: dict[str, Any]
) -> tuple[Path, Path | None]:
    """Choose the encoder weight file and optional separate predictor file."""

    files = config.get("files")
    if isinstance(files, dict):
        encoder_file = _first_existing(
            folder,
            [
                files.get("float16"),
                files.get("float32"),
                "model-fp16.safetensors",
                "model.safetensors",
            ],
        )
        predictor_file = _first_existing(
            folder,
            [
                files.get("predictor_float16"),
                files.get("predictor_float32"),
                "predictor-fp16.safetensors",
                "predictor.safetensors",
            ],
        )
        if encoder_file is not None:
            return encoder_file, predictor_file
    encoder_file = _first_existing(
        folder, ["model-fp16.safetensors", "model.safetensors"]
    )
    if encoder_file is None:
        candidates = sorted(folder.glob("*.safetensors"))
        if not candidates:
            raise FileNotFoundError(f"no safetensors weights found in {folder}")
        encoder_file = candidates[0]
    predictor_file = _first_existing(
        folder, ["predictor-fp16.safetensors", "predictor.safetensors"]
    )
    if predictor_file == encoder_file:
        predictor_file = None
    return encoder_file, predictor_file


def _first_existing(folder: Path, names: list[Any]) -> Path | None:
    for name in names:
        if not name:
            continue
        candidate = folder / str(name)
        if candidate.is_file():
            return candidate
    return None


def parse_world_config(
    folder: Path,
    raw_config: dict[str, Any],
    weight_shapes: dict[str, tuple[int, ...]],
) -> WorldModelConfig:
    """Build a normalized ``WorldModelConfig`` from config metadata and tensor shapes."""

    architecture = detect_architecture(raw_config, set(weight_shapes))
    hidden_size = int(raw_config.get("hidden_size") or raw_config["embed_dim"])
    num_layers = int(raw_config.get("num_hidden_layers") or raw_config["depth"])
    num_heads = int(raw_config.get("num_attention_heads") or raw_config["num_heads"])
    mlp_hidden_dim = _resolve_mlp_hidden_dim(raw_config, hidden_size, weight_shapes)
    patch_size = int(raw_config.get("patch_size", 16))
    tubelet_size = int(raw_config.get("tubelet_size", 2))
    crop_size = int(raw_config.get("crop_size") or raw_config.get("image_size", 256))
    in_chans = int(raw_config.get("in_chans", 3))
    layer_norm_eps = float(raw_config.get("layer_norm_eps", 1e-6))
    qkv_bias = bool(raw_config.get("qkv_bias", True))
    hidden_act = str(raw_config.get("hidden_act", "gelu")).lower()
    use_silu = bool(raw_config.get("use_SiLU", False)) or hidden_act == "silu"
    wide_silu = bool(raw_config.get("wide_SiLU", raw_config.get("wide_silu", True)))

    is_v21 = architecture == "vjepa2.1"
    interleaved_rope = is_v21
    interpolate_rope = bool(raw_config.get("interpolate_rope", is_v21))
    pretrained_grid_size = int(raw_config.get("pretrained_grid_size", 16))
    img_temporal_dim_size = raw_config.get(
        "img_temporal_dim_size", 1 if is_v21 else None
    )
    if img_temporal_dim_size is not None:
        img_temporal_dim_size = int(img_temporal_dim_size)
    modality_embedding = bool(raw_config.get("modality_embedding", is_v21))

    hierarchical_layers, distillation_layers = _resolve_hierarchical_layers(
        raw_config, num_layers, is_v21
    )
    resize_short_side, mean, std = _resolve_preprocessing(folder, raw_config, crop_size)

    ac_predictor = _parse_ac_predictor(
        raw_config,
        weight_shapes,
        hidden_size,
        crop_size // patch_size,
        layer_norm_eps,
        use_silu,
        wide_silu,
    )
    masked_predictor = (
        None
        if ac_predictor is not None
        else _parse_masked_predictor(
            raw_config,
            weight_shapes,
            hidden_size,
            crop_size // patch_size,
            layer_norm_eps,
            modality_embedding,
            interleaved_rope,
            interpolate_rope,
            pretrained_grid_size,
            use_silu,
            wide_silu,
        )
    )

    return WorldModelConfig(
        architecture=architecture,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        mlp_hidden_dim=mlp_hidden_dim,
        patch_size=patch_size,
        tubelet_size=tubelet_size,
        crop_size=crop_size,
        resize_short_side=resize_short_side,
        in_chans=in_chans,
        layer_norm_eps=layer_norm_eps,
        qkv_bias=qkv_bias,
        use_silu=use_silu,
        wide_silu=wide_silu,
        interleaved_rope=interleaved_rope,
        interpolate_rope=interpolate_rope,
        pretrained_grid_size=pretrained_grid_size,
        img_temporal_dim_size=img_temporal_dim_size,
        modality_embedding=modality_embedding,
        hierarchical_layers=hierarchical_layers,
        distillation_layers=distillation_layers,
        mean=mean,
        std=std,
        ac_predictor=ac_predictor,
        masked_predictor=masked_predictor,
    )


def _resolve_mlp_hidden_dim(
    raw_config: dict[str, Any],
    hidden_size: int,
    weight_shapes: dict[str, tuple[int, ...]],
) -> int:
    for key in (
        "encoder.layer.0.mlp.fc1.weight",
        "blocks.0.mlp.fc1.weight",
    ):
        shape = weight_shapes.get(key)
        if shape is not None:
            return int(shape[0])
    if "mlp_hidden_dim" in raw_config:
        return int(raw_config["mlp_hidden_dim"])
    mlp_ratio = float(raw_config.get("mlp_ratio", 4.0))
    return int(hidden_size * mlp_ratio)


def _resolve_hierarchical_layers(
    raw_config: dict[str, Any], num_layers: int, is_v21: bool
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if not is_v21:
        return (), ()
    raw_layers = raw_config.get("hierarchical_layers")
    if isinstance(raw_layers, list) and raw_layers:
        hier = tuple(int(i) for i in raw_layers)
    else:
        hier = ENCODER_HIERARCHICAL_LAYERS.get(num_layers, (num_layers - 1,))
    n_distill = int(raw_config.get("n_output_distillation", len(hier)))
    distill = hier[-n_distill:] if n_distill < len(hier) else hier
    return hier, distill


def _resolve_preprocessing(
    folder: Path, raw_config: dict[str, Any], crop_size: int
) -> tuple[int, tuple[float, float, float], tuple[float, float, float]]:
    pre = raw_config.get("preprocessing")
    if isinstance(pre, dict):
        short_side = int(pre.get("resize_short_side", crop_size))
        mean = tuple(float(v) for v in pre.get("mean", IMAGENET_MEAN))
        std = tuple(float(v) for v in pre.get("std", IMAGENET_STD))
        return short_side, (mean[0], mean[1], mean[2]), (std[0], std[1], std[2])
    vp_path = folder / VIDEO_PREPROCESSOR_FILE
    if vp_path.is_file():
        vp = json.loads(vp_path.read_text(encoding="utf-8"))
        size = vp.get("size", {})
        short_side = int(
            size.get("shortest_edge", round(crop_size * 256 / 224))
            if isinstance(size, dict)
            else crop_size
        )
        mean = tuple(float(v) for v in vp.get("image_mean", IMAGENET_MEAN))
        std = tuple(float(v) for v in vp.get("image_std", IMAGENET_STD))
        return short_side, (mean[0], mean[1], mean[2]), (std[0], std[1], std[2])
    return round(crop_size * 256 / 224), IMAGENET_MEAN, IMAGENET_STD


def _parse_ac_predictor(
    raw_config: dict[str, Any],
    weight_shapes: dict[str, tuple[int, ...]],
    embed_dim: int,
    grid_size: int,
    layer_norm_eps: float,
    use_silu: bool,
    wide_silu: bool,
) -> ACPredictorConfig | None:
    if "action_encoder.weight" not in weight_shapes:
        return None
    pred_dim, action_dim = weight_shapes["action_encoder.weight"]
    state_dim = weight_shapes["state_encoder.weight"][1]
    depth = 0
    while f"predictor_blocks.{depth}.norm1.weight" in weight_shapes:
        depth += 1
    mlp_fc1 = weight_shapes["predictor_blocks.0.mlp.fc1.weight"][0]
    mlp_ratio = mlp_fc1 / pred_dim
    num_heads = int(raw_config.get("ac_pred_num_heads", pred_dim // 64))
    use_extrinsics = bool(raw_config.get("use_extrinsics", False))
    return ACPredictorConfig(
        embed_dim=embed_dim,
        predictor_embed_dim=int(pred_dim),
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=float(mlp_ratio),
        action_dim=int(action_dim),
        state_dim=int(state_dim),
        use_extrinsics=use_extrinsics,
        layer_norm_eps=layer_norm_eps,
        grid_size=grid_size,
        use_silu=use_silu,
        wide_silu=wide_silu,
    )


def _parse_masked_predictor(
    raw_config: dict[str, Any],
    weight_shapes: dict[str, tuple[int, ...]],
    hidden_size: int,
    grid_size: int,
    layer_norm_eps: float,
    modality_embedding: bool,
    interleaved_rope: bool,
    interpolate_rope: bool,
    pretrained_grid_size: int,
    use_silu: bool,
    wide_silu: bool,
) -> MaskedPredictorConfig | None:
    has_hf = "predictor.proj.weight" in weight_shapes
    has_native = "predictor_proj.weight" in weight_shapes
    if not has_hf and not has_native:
        return None
    pred_meta = (
        raw_config.get("predictor")
        if isinstance(raw_config.get("predictor"), dict)
        else {}
    )
    proj_shape = weight_shapes[
        "predictor.proj.weight" if has_hf else "predictor_proj.weight"
    ]
    output_dim, pred_dim = int(proj_shape[0]), int(proj_shape[1])

    embed_key = (
        "predictor.embeddings.predictor_embeddings.weight"
        if "predictor.embeddings.predictor_embeddings.weight" in weight_shapes
        else "predictor.embeddings.predictor_embed.weight"
        if "predictor.embeddings.predictor_embed.weight" in weight_shapes
        else "predictor.embeddings.predictor_embed.0.weight"
        if "predictor.embeddings.predictor_embed.0.weight" in weight_shapes
        else "predictor_embed.weight"
        if "predictor_embed.weight" in weight_shapes
        else "predictor_embed.0.weight"
    )
    input_dim = int(weight_shapes[embed_key][1])
    hierarchical_input_levels = max(1, input_dim // hidden_size)

    depth = 0
    prefix = "predictor.layer." if has_hf else "predictor_blocks."
    while f"{prefix}{depth}.norm1.weight" in weight_shapes:
        depth += 1
    mlp_fc1 = weight_shapes[f"{prefix}0.mlp.fc1.weight"][0]
    mlp_ratio = float(mlp_fc1) / float(pred_dim)
    num_heads = int(
        pred_meta.get("num_heads")
        or raw_config.get("pred_num_attention_heads")
        or max(1, pred_dim // 32)
    )
    num_mask_tokens = _count_mask_tokens(weight_shapes, raw_config, pred_meta)
    return MaskedPredictorConfig(
        input_dim=input_dim,
        predictor_embed_dim=pred_dim,
        output_dim=output_dim,
        depth=depth,
        num_heads=num_heads,
        mlp_ratio=mlp_ratio,
        num_mask_tokens=num_mask_tokens,
        layer_norm_eps=layer_norm_eps,
        grid_size=grid_size,
        modality_embedding=modality_embedding
        and (
            "predictor.embeddings.video_mod_embed" in weight_shapes
            or "video_mod_embed" in weight_shapes
        ),
        interleaved_rope=interleaved_rope,
        interpolate_rope=interpolate_rope,
        pretrained_grid_size=pretrained_grid_size,
        use_silu=use_silu,
        wide_silu=wide_silu,
        hierarchical_input_levels=hierarchical_input_levels,
    )


def _count_mask_tokens(
    weight_shapes: dict[str, tuple[int, ...]],
    raw_config: dict[str, Any],
    pred_meta: dict[str, Any],
) -> int:
    count = 0
    for key in weight_shapes:
        if key.startswith(("predictor.embeddings.mask_tokens.", "mask_tokens.")):
            count += 1
    if count > 0:
        return count
    return int(
        pred_meta.get("num_mask_tokens") or raw_config.get("pred_num_mask_tokens") or 1
    )
