"""Neutrino-2 containers: startup metadata, loading, and step consistency."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker.native_mlx.bootstrap import (
    NativeBootstrapFailure,
    _load_tokenizer,
    detect_native_architecture,
)
from mlx_worker.native_mlx.execution_backends import (
    DEFAULT_NATIVE_EXECUTION_BACKEND,
    build_native_execution_backend,
)
from mlx_worker.native_mlx.interfaces import ForwardBatch, ForwardMode
from mlx_worker.native_mlx.mapping import WeightArtifactValidationError
from mlx_worker.native_mlx.registry import get_architecture_spec

from . import neutrino2_container
from .inkling2_pack import OUTPUT

_TOKENS = tuple(range(5, 5 + 24))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("neutrino2")
    neutrino2_container.write_checkpoint(path)
    return path


@pytest.fixture(scope="module")
def model(checkpoint: Path) -> Any:
    if not mx.metal.is_available():
        pytest.skip("tiled kernels require Metal")
    architecture = detect_native_architecture(str(checkpoint))
    plan = architecture.execution_plan
    index = plan.load_weight_index(checkpoint)
    weights = plan.load_weights(index, plan.create_weight_adapter().build_plan(index))
    return plan.create_model(plan.parse_config(architecture.raw_config), weights)


def _forward(model: Any, chunks: list[tuple[int, ...]]) -> mx.array:
    geometry = get_architecture_spec("Neutrino2").cache_geometry(model.config)
    bundle = build_native_execution_backend(
        DEFAULT_NATIVE_EXECUTION_BACKEND,
        geometry,
        page_size=8,
        cache_budget_bytes=64 << 20,
        cache_family="windowed",
    )
    backend = bundle.cache_backend
    cache = backend.get(backend.create("row"), "row")
    outputs = []
    for chunk in chunks:
        reservation = backend.reserve_batch((cache,), (len(chunk),))
        batch = ForwardBatch(
            ForwardMode.PREFILL,
            (len(chunk),),
            (cache.size(),),
            "causal",
            bundle.attention_backend.contexts(reservation, ForwardMode.PREFILL),
        )
        outputs.append(model(mx.array([chunk]), None, batch)[0])
        mx.eval(outputs[-1])
        reservation.commit()
    return mx.concatenate(outputs)


def test_short_steps_compute_exactly_what_one_token_steps_do(model: Any) -> None:
    single = _forward(model, [(token,) for token in _TOKENS])
    short = _forward(model, [_TOKENS[:5], _TOKENS[5:8], _TOKENS[8:16], _TOKENS[16:]])

    assert single.shape == (len(_TOKENS), OUTPUT)
    assert mx.all(mx.isfinite(single)).item()
    assert mx.array_equal(single, short).item()


def test_shortlist_scores_the_frequent_tier(model: Any) -> None:
    head = model.head
    shortlist = head.shortlist(5, 8)
    hidden = mx.random.normal((16, neutrino2_container.HIDDEN), key=mx.random.key(0))
    logits = head(hidden)
    frequent = np.flatnonzero(np.array(head.position) < 64)

    for row in range(16):
        token, confidence = shortlist(hidden[row])
        best = logits[row][mx.array(frequent)].max().item()
        assert token.item() in frequent
        assert logits[row, token.item()].item() == pytest.approx(best, abs=0.05)
        assert 0.0 < confidence.item() <= 1.0


def test_configuration_comes_from_the_container(checkpoint: Path) -> None:
    architecture = detect_native_architecture(str(checkpoint))

    assert architecture.architecture_class == "Neutrino2"
    assert architecture.raw_config == neutrino2_container.container_config()
    config = architecture.execution_plan.parse_config(architecture.raw_config)
    assert config.hidden_size == neutrino2_container.HIDDEN


def test_startup_names_a_missing_container(tmp_path: Path) -> None:
    neutrino2_container.write_checkpoint(tmp_path)
    (tmp_path / "neutrino-2-mac.weights").write_bytes(b"FV51CUDA")

    with pytest.raises(NativeBootstrapFailure) as failure:
        detect_native_architecture(str(tmp_path))

    assert failure.value.error.code == "INVALID_MODEL_CONFIG"
    assert "neutrino-2-mac.weights" in failure.value.error.message


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"offset": 1 << 40}, "does not match"),
        ({"offset": -8}, "does not match"),
        ({"dtype": "|O"}, "does not match"),
        ({"shape": [3]}, "does not match"),
        ({"shape": None}, "malformed record"),
    ],
)
def test_loader_rejects_records_outside_the_file(
    tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    plan = _resolve()
    path = tmp_path / "neutrino-2-mac.weights"
    entry = {
        "name": "side.norm.weight",
        "offset": 0,
        "nbytes": 8,
        "dtype": "<f4",
        "shape": [2],
        **change,
    }
    neutrino2_container.write_container(path, {}, entries=[entry])
    index = plan.load_weight_index(tmp_path)
    mapping = plan.create_weight_adapter().build_plan(index)

    assert mapping.entries[0].canonical_name == "model.norm.weight"
    with pytest.raises(WeightArtifactValidationError, match=message):
        plan.load_weights(index, mapping)


def _resolve() -> Any:
    return get_architecture_spec("Neutrino2").resolve


@pytest.mark.parametrize("size", [0, 1 << 50])
def test_index_rejects_a_damaged_header(tmp_path: Path, size: int) -> None:
    path = tmp_path / "neutrino-2-mac.weights"
    path.write_bytes(neutrino2_container.MAGIC + size.to_bytes(8, "little") + b"{}")

    with pytest.raises(WeightArtifactValidationError, match="header"):
        _resolve().load_weight_index(tmp_path)


def test_tokenizer_loads_without_tokenizer_config(tmp_path: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocabulary = {symbol: index for index, symbol in enumerate([*alphabet, "<end>"])}
    tokenizer = Tokenizer(models.BPE(vocab=vocabulary, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(["<end>"])
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    (tmp_path / "chat_template.jinja").write_text(
        "{% for message in messages %}{{ message.content }}<end>{% endfor %}"
    )
    end = vocabulary["<end>"]
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": end}))

    wrapper, decode_target, eos = _load_tokenizer(tmp_path)

    prompt = wrapper.apply_chat_template([{"role": "user", "content": "hi"}])
    assert eos == (end,)
    assert decode_target.decode(prompt) == "hi<end>"

    (tmp_path / "config.json").write_text("{}")
    with pytest.raises(NativeBootstrapFailure) as failure:
        _load_tokenizer(tmp_path)
    assert failure.value.error.code == "MISSING_TOKENIZER_ASSET"
