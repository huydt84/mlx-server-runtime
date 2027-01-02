"""Detects what a checkpoint does from its metadata files."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .images.checkpoint import find_index, read_architecture
from .ipc import ModelKind
from .world_model.checkpoint import is_world_model_config

CONFIG_FILE = "config.json"
MODULES_FILE = "modules.json"
CHAT_TEMPLATE_FILE = "chat_template.jinja"

RETRIEVAL_MODEL_TYPES = frozenset({"qwen3"})
"""``model_type`` values shared by chat models, embedders, and rerankers."""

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
        if config.get("model_type") in RETRIEVAL_MODEL_TYPES:
            return _retrieval_kind(model_ref) or "chat"
    except Exception:
        return "image-generation" if _is_image_model(model_ref) else "chat"
    return _kind_from_config(config)


def _is_image_model(model_ref: str) -> bool:
    """Report whether a checkpoint without a config generates images."""

    try:
        index = find_index(model_ref)
        return index is not None and read_architecture(index) is not None
    except Exception:
        return False


def _retrieval_kind(model_ref: str) -> ModelKind | None:
    """Tell an embedder or reranker from the chat model it was trained from.

    Their ``config.json`` files are the same. Sentence Transformers lists a
    pooling or scoring stage in ``modules.json``, and a reranker's chat
    template reads messages whose roles are ``query`` and ``document``.
    """

    modules = _read_sibling(model_ref, MODULES_FILE)
    stages = json.loads(modules) if modules else []
    types = [str(stage.get("type", "")).rsplit(".", 1)[-1] for stage in stages]
    if "LogitScore" in types:
        return "rerank"
    if "Pooling" in types:
        return "embedding"
    template = _read_sibling(model_ref, CHAT_TEMPLATE_FILE) or ""
    if all(f'"{role}"' in template for role in ("query", "document")):
        return "rerank"
    return None


def _read_sibling(model_ref: str, name: str) -> str | None:
    """Return a file stored next to ``config.json``, or ``None``.

    The hub is asked only while the checkpoint is not downloaded yet, so a
    cached chat model still starts without a network request.
    """

    local = Path(model_ref).expanduser()
    folder = local if local.is_dir() else Path(_hub_config_path(model_ref)).parent
    path = folder / name
    if (
        not path.exists()
        and not local.is_dir()
        and not any(folder.glob("*.safetensors"))
    ):
        downloaded = _download_optional(model_ref, name)
        if downloaded is None:
            return None
        path = Path(downloaded)
    return path.read_text(encoding="utf-8") if path.exists() else None


def _download_optional(repo_id: str, name: str) -> str | None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    try:
        return hf_hub_download(repo_id, name)
    except EntryNotFoundError:
        return None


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
    if is_world_model_config(config):
        return "world-model"
    model_type = config.get("model_type")
    if model_type == SUPERTONIC_MODEL_TYPE:
        return "text-to-speech"
    if model_type == "whisper" or {"n_mels", "n_audio_state"} <= config.keys():
        return "speech-to-text"
    return "chat"
