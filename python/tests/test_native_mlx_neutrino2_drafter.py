"""Neutrino-2 draft head: selection, validation, graph, and generation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker.native_mlx.bootstrap import (
    NativeArchitecture,
    NativeBootstrapFailure,
    _open_drafter,
    detect_native_architecture,
)
from mlx_worker.native_mlx.interfaces import ForwardBatch, ForwardMode, SamplingParams
from mlx_worker.native_mlx.models.inkling2 import visit_output
from mlx_worker.native_mlx.models.inkling2_drafter import Inkling2DrafterCheckpoint
from mlx_worker.native_mlx.models.neutrino2_drafter import load_drafter
from mlx_worker.native_mlx.speculative import Speculator

from . import inkling2_pack, neutrino2_container, neutrino2_draft_head
from .neutrino2_container import HIDDEN
from .neutrino2_draft_head import HEAD_DIM, HEADS, KV_HEADS, TAPS, WINDOWS
from .test_native_mlx_inkling2 import _executor, _FixedLength, _generate

_PROMPT = tuple(range(3, 3 + 45))
_IDS = np.arange(68)

needs_metal = pytest.mark.skipif(
    not mx.metal.is_available(), reason="tiled kernels require Metal"
)


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("neutrino2")
    neutrino2_container.write_checkpoint(path)
    return path


@pytest.fixture(scope="module")
def model(checkpoint: Path) -> Any:
    architecture = detect_native_architecture(str(checkpoint))
    plan = architecture.execution_plan
    index = plan.load_weight_index(checkpoint)
    weights = plan.load_weights(index, plan.create_weight_adapter().build_plan(index))
    return plan.create_model(plan.parse_config(architecture.raw_config), weights)


@pytest.fixture(scope="module")
def frequent(model: Any) -> np.ndarray:
    return np.array(model.head.frequent_tokens().tokens)


def _propose(drafter: Any, context: Any, token: int, count: int) -> list[int]:
    proposed, confidences = drafter.propose(context, mx.array([token]), count)
    assert all(0.0 < value.item() <= 1.0 for value in confidences)
    return [value.item() for value in proposed]


def _states(tokens: int) -> mx.array:
    rng = np.random.default_rng(0)
    return mx.array(rng.normal(size=(tokens, len(TAPS), HIDDEN)).astype(np.float32))


def _norm(x: mx.array, weight: Any = None) -> mx.array:
    scaled = x / mx.sqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-6)
    return scaled if weight is None else scaled * mx.array(weight)


def _rope(x: mx.array, position: int) -> mx.array:
    half = HEAD_DIM // 2
    angle = position * 1e6 ** (-mx.arange(half) / half)
    left, right = x[..., :half], x[..., half:]
    cos, sin = mx.cos(angle), mx.sin(angle)
    return mx.concatenate([left * cos - right * sin, left * sin + right * cos], axis=-1)


def _reference(
    model: Any, dense: dict[str, np.ndarray], states: mx.array, token: int, count: int
) -> list[int]:
    """Run the head's graph on decoded matrices without a cache."""

    length = int(states.shape[0])
    taps = mx.stack(
        [_norm(states[:, tap], dense[f"tap_norm.{tap}"]) for tap in range(len(TAPS))],
        axis=1,
    )
    fused = [(taps * mx.array(row)).sum(axis=1) for row in dense["fuse_ch_weight"]]

    def product(name: str, x: mx.array) -> mx.array:
        return x @ mx.array(dense[name].astype(np.float32)).T

    memory: list[tuple[list[mx.array], list[mx.array]]] = []
    for layer, window in enumerate(WINDOWS):
        prefix = f"E{layer}"
        mixed = _norm(fused[layer], dense[f"{prefix}.dflare_norm"])
        keys, values = [], []
        for position in range(max(0, length - window), length):
            key = product(f"{prefix}.attn.k_proj_ctx", mixed[position])
            key = _norm(key.reshape(KV_HEADS, -1), dense[f"{prefix}.k_norm_ctx"])
            keys.append(_rope(key, position))
            value = product(f"{prefix}.attn.v_proj_ctx", mixed[position])
            values.append(value.reshape(KV_HEADS, -1))
        memory.append((keys, values))
    carried = mx.array(dense["gate_tgt"]) * _norm(
        fused[-1][-1], dense["input_dflare_norm"]
    )
    head = model.head.frequent_tokens()
    proposed: list[int] = []
    for step in range(count):
        hidden = model.embedding(mx.array([token]))[0]
        hidden = hidden + mx.array(dense["step_bias"]) + carried
        for layer in range(len(WINDOWS)):
            prefix = f"E{layer}"
            normed = _norm(hidden, dense[f"{prefix}.in_norm"])
            query = product(f"{prefix}.attn.q_proj", normed).reshape(HEADS, -1)
            key = product(f"{prefix}.attn.k_proj", normed).reshape(KV_HEADS, -1)
            value = product(f"{prefix}.attn.v_proj", normed).reshape(KV_HEADS, -1)
            keys, values = memory[layer]
            query = _rope(_norm(query, dense[f"{prefix}.q_norm"]), length + step)
            key = _norm(key, dense[f"{prefix}.k_norm"])
            keys.append(_rope(key, length + step))
            values.append(value)
            shared = HEADS // KV_HEADS
            outputs = []
            for index in range(HEADS):
                own_keys = mx.stack([entry[index // shared] for entry in keys])
                own_values = mx.stack([entry[index // shared] for entry in values])
                scores = own_keys @ query[index] / HEAD_DIM**0.5
                outputs.append(mx.softmax(scores) @ own_values)
            hidden = hidden + product(f"{prefix}.attn.o_proj", mx.concatenate(outputs))
            normed = _norm(hidden, dense[f"{prefix}.post_norm"])
            gate = product(f"{prefix}.mlp.gate_proj", normed)
            inner = gate * mx.sigmoid(gate) * product(f"{prefix}.mlp.up_proj", normed)
            hidden = hidden + product(f"{prefix}.mlp.down_proj", inner)
        logits = head(_norm(hidden, dense["norm.weight"])[None])[0]
        token = int(head.tokens[mx.argmax(logits)].item())
        proposed.append(token)
        carried = mx.array(dense["gate_rec"]) * _norm(hidden, dense["rec_norm"])
    return proposed


@needs_metal
@pytest.mark.parametrize("tokens", [9, 40])
def test_head_proposes_what_the_decoded_graph_does(
    model: Any, checkpoint: Path, frequent: np.ndarray, tmp_path: Path, tokens: int
) -> None:
    dense = neutrino2_draft_head.write_head(tmp_path, frequent)
    drafter = load_drafter(tmp_path, checkpoint).build(model)
    states = _states(tokens)

    for token in range(5, 11):
        context = drafter.new_context()
        drafter.read(context, states)
        expected = _reference(model, dense, states, token, 5)
        assert _propose(drafter, context, token, 5) == expected


@needs_metal
def test_proposals_do_not_depend_on_how_states_arrive(
    model: Any, checkpoint: Path, frequent: np.ndarray, tmp_path: Path
) -> None:
    neutrino2_draft_head.write_head(tmp_path, frequent)
    files = load_drafter(tmp_path, checkpoint)
    drafter = files.build(model)
    states, token = _states(50), 5
    whole, chunked = drafter.new_context(), drafter.new_context()

    drafter.read(whole, states)
    for start, end in ((0, 11), (11, 12), (12, 41), (41, 50)):
        drafter.read(chunked, states[start:end])
        _propose(drafter, chunked, token, 7)

    assert whole.length == chunked.length == 50
    proposed = _propose(drafter, whole, token, 7)
    assert _propose(drafter, chunked, token, 7) == proposed
    assert _propose(drafter, whole, token, 2) == proposed[:2]
    assert set(proposed) <= set(frequent.tolist())
    assert 0.0 < files.kv_share < 1.0
    assert files.nbytes > 0


@needs_metal
def test_frequent_rows_score_what_the_full_head_does(model: Any) -> None:
    hidden = mx.random.normal((4, HIDDEN), key=mx.random.key(1))
    rows = model.head.frequent_tokens()

    np.testing.assert_allclose(
        np.array(rows(hidden)), np.array(model.head(hidden)[:, rows.tokens]), atol=1e-4
    )


@needs_metal
def test_head_generates_the_same_tokens(
    model: Any, checkpoint: Path, frequent: np.ndarray, tmp_path: Path
) -> None:
    plain = _generate(_executor(model), {"a": _PROMPT}, sampling=SamplingParams())
    neutrino2_draft_head.write_head(tmp_path, frequent)
    drafter = load_drafter(tmp_path, checkpoint).build(model)
    speculator = Speculator(drafter, _FixedLength())

    tokens = _generate(
        _executor(model, overlap=True, speculator=speculator),
        {"a": _PROMPT},
        sampling=SamplingParams(),
    )

    assert tokens == plain
    assert speculator.controller.steps


@needs_metal
def test_taps_name_the_state_leaving_a_loop_pass(model: Any) -> None:
    visits = model.config.visits
    ends = neutrino2_draft_head.PASS_ENDS
    assert [visits[visit] for visit in ends] == [
        (inkling2_pack.LOOP.stop - 1, step) for step in range(inkling2_pack.PASSES)
    ]
    executor = _executor(model)
    backend = executor.cache_backend
    cache = backend.get(backend.create("a"), "a")
    reservation = backend.reserve_batch((cache,), (6,))
    contexts = executor.attention_backend.contexts(reservation, ForwardMode.PREFILL)
    batch = ForwardBatch(ForwardMode.PREFILL, (6,), (0,), "causal", contexts)
    taps = (visit_output(0), 1, *(visit_output(end) for end in ends), ends[0] + 1)

    _, states = model.forward_with_taps(mx.array([_PROMPT[:6]]), batch, taps)

    first_output, second_input, *exits, next_entry = states.transpose(1, 0, 2)
    assert mx.array_equal(first_output, second_input).item()
    assert not mx.array_equal(exits[0], next_entry).item()
    assert not mx.array_equal(exits[0], exits[1]).item()


def test_the_newest_head_revision_is_loaded(checkpoint: Path, tmp_path: Path) -> None:
    for name in ("mac", "mac-v4", "mac-v10"):
        neutrino2_draft_head.write_head(
            tmp_path, _IDS, name=f"neutrino-2-draft-{name}.weights"
        )
    (tmp_path / "neutrino-2-draft-server-v11.weights").write_bytes(b"FERMSPC1")

    chosen = load_drafter(tmp_path, checkpoint).weights.name

    assert chosen == "neutrino-2-draft-mac-v10.weights"


def test_other_drafters_keep_their_loader(checkpoint: Path, tmp_path: Path) -> None:
    inkling2_pack.write_drafter(tmp_path)

    assert isinstance(load_drafter(tmp_path, checkpoint), Inkling2DrafterCheckpoint)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"config": {"arch": "eagle4"}}, "arch 'eagle4'"),
        ({"config": {"nf4_layout": "rows"}}, "nf4_layout 'rows'"),
        ({"config": {"hidden_size": 2304}}, "hidden sizes differ"),
        ({"config": {"target_layer_ids": [1, 2, 3, 99]}}, "does not have"),
        ({"config": {"layer_windows": [16]}}, "one attention window per layer"),
        ({"config": {"head_dim": None}}, "malformed"),
        ({"config": {"intermediate_size": 512}}, "E0.mlp.gate_proj.pay"),
        ({"drop": "gate_rec"}, "'gate_rec'"),
        ({"drop": "vocab_ids"}, "'vocab_ids'"),
    ],
)
def test_startup_names_what_a_head_lacks(
    checkpoint: Path, tmp_path: Path, change: dict[str, Any], message: str
) -> None:
    neutrino2_draft_head.write_head(tmp_path, _IDS, **change)

    failure = _startup_failure(checkpoint, tmp_path)

    assert failure.error.code == "DRAFTER_UNSUPPORTED"
    assert message in failure.error.message


def test_startup_names_the_missing_apple_container(
    checkpoint: Path, tmp_path: Path
) -> None:
    (tmp_path / "neutrino-2-draft-server.weights").write_bytes(b"FERMSPC1")

    failure = _startup_failure(checkpoint, tmp_path)

    assert failure.error.code == "DRAFTER_UNSUPPORTED"
    assert "neutrino-2-draft-mac-v4.weights" in failure.error.message


@needs_metal
def test_a_head_for_another_vocabulary_is_rejected(
    model: Any, checkpoint: Path, frequent: np.ndarray, tmp_path: Path
) -> None:
    neutrino2_draft_head.write_head(tmp_path, frequent[::-1])

    with pytest.raises(ValueError, match="another output head"):
        load_drafter(tmp_path, checkpoint).build(model)


def _startup_failure(checkpoint: Path, drafter: Path) -> NativeBootstrapFailure:
    architecture: NativeArchitecture = detect_native_architecture(str(checkpoint))
    with pytest.raises(NativeBootstrapFailure) as failure:
        _open_drafter(str(drafter), architecture)
    return failure.value
