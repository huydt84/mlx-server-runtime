from __future__ import annotations

import json
from pathlib import Path

import pytest

from mlx_worker import model_kind
from mlx_worker.model_kind import detect_model_kind


def _checkpoint(root: Path, config: object) -> str:
    (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return str(root)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        ({"model_type": "whisper"}, "speech-to-text"),
        ({"n_mels": 128, "n_audio_state": 1280}, "speech-to-text"),
        ({"model_type": "supertonic-3"}, "text-to-speech"),
        ({"model_type": "vjepa2"}, "world-model"),
        ({"model_type": "vjepa21"}, "world-model"),
        ({"model_type": "vjepa2_1"}, "world-model"),
        ({"hf_repo": "facebook/vjepa2-ac-vitg"}, "world-model"),
        ({"architectures": ["VJEPA2Model"]}, "world-model"),
        ({"model_type": "qwen3"}, "chat"),
        ({}, "chat"),
        (["not", "an", "object"], "chat"),
    ],
)
def test_kind_follows_the_config(tmp_path: Path, config: object, expected: str) -> None:
    assert detect_model_kind(_checkpoint(tmp_path, config)) == expected


def test_uninspectable_checkpoints_count_as_chat(tmp_path: Path, monkeypatch) -> None:
    gguf = tmp_path / "model.gguf"
    gguf.write_bytes(b"GGUF")
    assert detect_model_kind(str(gguf)) == "chat"
    empty = tmp_path / "empty"
    empty.mkdir()
    assert detect_model_kind(str(empty)) == "chat"

    def offline(_repo_id: str) -> str:
        raise OSError("offline")

    monkeypatch.setattr(model_kind, "_hub_config_path", offline)
    assert detect_model_kind("org/unknown") == "chat"


def test_cached_hub_config_is_read_without_a_download(
    tmp_path: Path, monkeypatch
) -> None:
    import huggingface_hub

    _checkpoint(tmp_path, {"model_type": "whisper"})

    def refuse(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("a cached config must not be downloaded again")

    monkeypatch.setattr(
        huggingface_hub,
        "try_to_load_from_cache",
        lambda _repo, name: str(tmp_path / name),
    )
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refuse)
    assert detect_model_kind("org/whisper") == "speech-to-text"


@pytest.mark.parametrize(
    ("tensor", "expected"),
    [
        ("double_stream_modulation_img.linear.weight", "image-generation"),
        ("cap_embedder.0.weight", "image-generation"),
        ("some_other_transformer.weight", "chat"),
    ],
)
def test_image_models_are_known_by_their_transformer(
    tmp_path: Path, tensor: str, expected: str
) -> None:
    folder = tmp_path / "transformer"
    folder.mkdir()
    index = {"weight_map": {tensor: "0.safetensors"}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))
    assert detect_model_kind(str(tmp_path)) == expected
