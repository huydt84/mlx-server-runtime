"""Finds image-generation checkpoints and tells their architectures apart."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

ImageArchitecture = Literal["flux2", "z-image"]

TRANSFORMER_INDEX = "transformer/model.safetensors.index.json"
"""Weight index of the denoising transformer. The checkpoints have no config."""

COMPONENT_FILES = ("text_encoder/*", "tokenizer/*", "transformer/*", "vae/*")

ARCHITECTURE_TENSORS: dict[str, ImageArchitecture] = {
    "double_stream_modulation_img.linear.weight": "flux2",
    "cap_embedder.0.weight": "z-image",
}
"""A transformer tensor that only one architecture has."""


def read_architecture(index: Path) -> ImageArchitecture | None:
    """Return the architecture a transformer index describes, if supported."""

    names = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {})
    for tensor, architecture in ARCHITECTURE_TENSORS.items():
        if tensor in names:
            return architecture
    return None


def find_index(model_ref: str) -> Path | None:
    """Return the transformer index of a checkpoint, or ``None`` without one.

    Args:
        model_ref: Hugging Face repository id or local checkpoint path.
    """

    local = Path(model_ref).expanduser()
    if local.exists():
        path = local / TRANSFORMER_INDEX
        return path if path.is_file() else None
    from huggingface_hub import hf_hub_download, try_to_load_from_cache
    from huggingface_hub.errors import EntryNotFoundError

    cached = try_to_load_from_cache(model_ref, TRANSFORMER_INDEX)
    if isinstance(cached, str):
        return Path(cached)
    try:
        return Path(hf_hub_download(model_ref, TRANSFORMER_INDEX))
    except EntryNotFoundError:
        return None


def resolve_checkpoint(model_ref: str) -> Path:
    """Return the local folder of a checkpoint, downloading what is missing."""

    local = Path(model_ref).expanduser()
    if local.is_dir():
        return local
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_ref, allow_patterns=list(COMPONENT_FILES)))
