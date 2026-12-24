"""Detects what a checkpoint does from its ``config.json``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .ipc import ModelKind

CONFIG_FILE = "config.json"

SUPERTONIC_MODEL_TYPE = "supertonic-3"
"""``model_type`` of the supported text-to-speech checkpoints."""


def detect_model_kind(model_ref: str) -> ModelKind:
    """Return the kind of a model without loading its weights.

    A checkpoint that cannot be inspected counts as a chat model, so the chat
    loaders report what is wrong with it.

    Args:
        model_ref: Hugging Face repository id or local checkpoint path.

    Returns:
        The model kind that decides which endpoints the instance serves.
    """

    try:
        config = _read_config(model_ref)
    except Exception:
        return "chat"
    return _kind_from_config(config)


def _read_config(model_ref: str) -> dict[str, Any]:
    local = Path(model_ref).expanduser()
    if local.is_dir():
        path = local / CONFIG_FILE
    elif local.exists():
        return {}
    else:
        path = Path(_hub_config_path(model_ref))
    config = json.loads(path.read_text(encoding="utf-8"))
    return config if isinstance(config, dict) else {}


def _hub_config_path(repo_id: str) -> str:
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    cached = try_to_load_from_cache(repo_id, CONFIG_FILE)
    if isinstance(cached, str):
        return cached
    return hf_hub_download(repo_id, CONFIG_FILE)


def _kind_from_config(config: dict[str, Any]) -> ModelKind:
    model_type = config.get("model_type")
    if model_type == SUPERTONIC_MODEL_TYPE:
        return "text-to-speech"
    if model_type == "whisper" or {"n_mels", "n_audio_state"} <= config.keys():
        return "speech-to-text"
    return "chat"
