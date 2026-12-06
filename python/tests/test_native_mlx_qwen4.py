"""Deterministic unit and parity tests for Qwen4-MoE native MLX execution."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
import pytest
from mlx import nn
from mlx.utils import tree_flatten

from mlx_worker.native_mlx.execution_backends import build_native_execution_backend
from mlx_worker.native_mlx.executor import (
    MlxGenerationExecutor,
    MlxOverlapGenerationExecutor,
)
from mlx_worker.native_mlx.interfaces import (
    ExecutionBatch,
    ExecutionRequest,
    ForwardBatch,
    ForwardMode,
    SamplingParams,
)
from mlx_worker.native_mlx.mapping import WeightMappingBug
from mlx_worker.native_mlx.models.qwen4 import (
    ARCHITECTURE_CLASS,
    Qwen4MoeForCausalLM,
    Qwen4WeightAdapter,
    build_qwen4_model,
    load_qwen4_weight_index,
    load_qwen4_weights,
    parse_qwen4_config,
)
from mlx_worker.native_mlx.models.qwen4_store import (
    OffloadedEmbedding,
    OffloadedSwitchGLU,
    plan_qwen4_residency,
)
from mlx_worker.native_mlx.qwen4_attention import Qwen4PagedMetalAttentionBackend
from mlx_worker.native_mlx.qwen4_cache import Qwen4PagedKVCacheBackend
from mlx_worker.native_mlx.registry import get_architecture_spec

_TINY_TEXT_CONFIG: dict[str, object] = {
    "model_type": "qwen4_moe_text",
    "vocab_size": 128,
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 32,
    "rms_norm_eps": 1e-6,
    "max_position_embeddings": 256,
    "eos_token_id": 127,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 64,
    "shared_expert_intermediate_size": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 32,
    "linear_value_head_dim": 32,
    "linear_conv_kernel_dim": 4,
    "output_gate_type": "sigmoid",
    "hc_count": 4,
    "hc_lowrank": 32,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 32,
    "indexer_budget": 8,
    "indexer_compress_ratio": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 64,
    "ple_embed_dim": 128,
    "ple_layer_ids": [2],
    "ple_conv_kernel_size": 4,
    "seed": 1234,
    "layer_types": [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ],
    "tie_word_embeddings": False,
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10_000_000,
        "partial_rotary_factor": 0.25,
    },
}


def _payload(**text_overrides: object) -> dict[str, object]:
    return {
        "architectures": [ARCHITECTURE_CLASS],
        "model_type": "qwen4_moe",
        "eos_token_id": [126, 127],
        "text_config": {**_TINY_TEXT_CONFIG, **text_overrides},
    }


def _tiny_model(
    *, quantize: bool = False
) -> tuple[Qwen4MoeForCausalLM, dict[str, object]]:
    mx.random.seed(11)
    payload = _payload()
    config = parse_qwen4_config(payload)
    model = Qwen4MoeForCausalLM(config)
    weights: list[tuple[str, mx.array]] = []
    for name, value in tree_flatten(model.parameters()):
        if name.endswith(
            (
                "norm.weight",
                "layernorm.weight",
                "norm_key.weight",
                "norm_query.weight",
                "norm_conv.weight",
            )
        ):
            weights.append(
                (name, (1.0 + 0.05 * mx.random.normal(value.shape)).astype(mx.bfloat16))
            )
        else:
            weights.append(
                (name, (0.04 * mx.random.normal(value.shape)).astype(mx.bfloat16))
            )
    model.load_weights(weights, strict=True)
    if quantize:

        def predicate(path: str, module: nn.Module) -> bool | dict[str, object]:
            if not hasattr(module, "to_quantized") or path.endswith("mlp.gate"):
                return False
            if path.endswith("switch_mlp.down_proj"):
                return {"group_size": 32, "bits": 5, "mode": "affine"}
            if ".ngram_embedding." in path or path.endswith(
                ("switch_mlp.gate_proj", "switch_mlp.up_proj")
            ):
                return {"group_size": 32, "bits": 4, "mode": "affine"}
            return {"group_size": 32, "bits": 8, "mode": "affine"}

        quant_cfg: dict[str, object] = {"group_size": 32, "bits": 4, "mode": "affine"}
        for path, module in model.named_modules():
            decision = predicate(path, module)
            if isinstance(decision, dict):
                quant_cfg[path] = decision
        nn.quantize(model, class_predicate=predicate)
        payload["quantization"] = quant_cfg
    model.eval()
    mx.eval(model.parameters())
    model.resolved_config = parse_qwen4_config(payload)
    return model, payload


def _paged_step(
    model: Qwen4MoeForCausalLM,
    backend: Qwen4PagedKVCacheBackend,
    handles: list[str],
    rows: list[list[int]],
    *,
    commit: bool = True,
) -> mx.array:
    caches = tuple(backend.get(handle, handle.split("-")[3]) for handle in handles)
    lengths = tuple(len(row) for row in rows)
    width = max(lengths)
    starts = [backend.length(handle) for handle in handles]
    input_ids = mx.array(
        [row + [0] * (width - len(row)) for row in rows], dtype=mx.int32
    )
    positions = mx.array(
        [
            list(range(start, start + len(row)))
            + [start + len(row) - 1] * (width - len(row))
            for start, row in zip(starts, rows, strict=True)
        ],
        dtype=mx.int32,
    )
    mode = ForwardMode.DECODE if width == 1 else ForwardMode.PREFILL
    reservation = backend.reserve_batch(caches, lengths)
    logits = model(
        input_ids,
        positions,
        ForwardBatch(
            forward_mode=mode,
            token_lengths=lengths,
            cache_lengths=tuple(starts),
            attention_mask="causal",
            layer_attention=Qwen4PagedMetalAttentionBackend().contexts(
                reservation, mode
            ),
            logits_positions=tuple(length - 1 for length in lengths),
        ),
    )
    mx.eval(logits)
    if commit:
        reservation.commit()
    else:
        reservation.abort()
    return logits[:, 0, :]


def _make_backend(model: Qwen4MoeForCausalLM) -> Qwen4PagedKVCacheBackend:
    return Qwen4PagedKVCacheBackend(
        num_layers=model.num_layers,
        num_kv_heads=model.config.num_key_value_heads,
        head_dim=model.config.head_dim,
        page_size=8,
        budget_bytes=2 * 1024 * 1024,
        dtype=mx.bfloat16,
        kv_layer_indices=model.config.full_attention_layers,
    )


def test_qwen4_registry_and_config_validation() -> None:
    spec = get_architecture_spec(ARCHITECTURE_CLASS)
    assert spec is not None
    assert spec.known_good_checkpoint == "unsloth/Qwen4-35B-A3B-MLX-4bit"
    assert spec.cache_family == "qwen4"
    assert not spec.supports_prefix_cache

    cfg = parse_qwen4_config(
        _payload(
            layer_types=[
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "indexed_attention",
            ]
        )
    )
    assert cfg.full_attention_layers == (3,)
    assert cfg.eos_token_id == 127

    with pytest.raises(ValueError, match="norm_topk_prob"):
        parse_qwen4_config(_payload(norm_topk_prob=False))
    with pytest.raises(ValueError, match="layer_type"):
        parse_qwen4_config(_payload(layer_types=["linear_attention"] * 3 + ["unknown"]))

    bundle = build_native_execution_backend(
        "native-metal-paged-sdpa",
        spec.cache_geometry(cfg),
        page_size=8,
        cache_budget_bytes=1024 * 1024,
        cache_family=spec.cache_family,
    )
    assert isinstance(bundle.cache_backend, Qwen4PagedKVCacheBackend)
    assert isinstance(bundle.attention_backend, Qwen4PagedMetalAttentionBackend)


def test_qwen4_weight_index_skips_missing_vision_shard_and_rejects_unknown_tensors(
    tmp_path: Path,
) -> None:
    shard_path = tmp_path / "model-00001-of-00001.safetensors"
    mx.save_safetensors(
        str(shard_path), {"model.embed_tokens.weight": mx.zeros((4, 4))}
    )
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "weight_map": {
                    "model.embed_tokens.weight": "model-00001-of-00001.safetensors",
                    "vision_tower.patch_embed.proj.weight": "model-vision.safetensors",
                    "mtp.layers.0.weight": "model-mtp.safetensors",
                }
            }
        )
    )
    index = load_qwen4_weight_index(tmp_path)
    assert index.source_files == ("model-00001-of-00001.safetensors",)
    plan = Qwen4WeightAdapter().build_plan(index)
    assert [entry.canonical_name for entry in plan.entries] == [
        "model.embed_tokens.weight"
    ]

    bad_index = type(index)(
        model_path=tmp_path,
        weight_map={"unexpected.tensor.weight": "model-00001-of-00001.safetensors"},
        source_files=index.source_files,
    )
    with pytest.raises(WeightMappingBug):
        Qwen4WeightAdapter().build_plan(bad_index)


def test_qwen4_chunked_prefill_decode_and_sparse_boundary_parity() -> None:
    model, _ = _tiny_model(quantize=False)
    tokens = [3, 17, 5, 42, 11, 29, 8, 63, 19, 2, 55, 7, 31, 4]

    full_backend = _make_backend(model)
    full_handle = full_backend.create("full")
    full_last = _paged_step(model, full_backend, [full_handle], [tokens])

    step_backend = _make_backend(model)
    step_handle = step_backend.create("step")
    _paged_step(model, step_backend, [step_handle], [tokens[:5]])
    _paged_step(model, step_backend, [step_handle], [tokens[5:10]])
    for token in tokens[10:]:
        step_last = _paged_step(model, step_backend, [step_handle], [[token]])

    assert mx.allclose(step_last, full_last, atol=2e-2, rtol=2e-2).item()


def test_qwen4_unequal_batch_matches_single_request_across_sparse_attention() -> None:
    model, _ = _tiny_model(quantize=False)
    prompt_a = [4, 19, 7, 23, 31, 8, 12, 44, 5, 61, 2, 18]
    prompt_b = [9, 13, 27, 6, 41]

    solo_backend = _make_backend(model)
    ha = solo_backend.create("ra")
    hb = solo_backend.create("rb")
    solo_a_pre = _paged_step(model, solo_backend, [ha], [prompt_a])
    solo_b_pre = _paged_step(model, solo_backend, [hb], [prompt_b])
    solo_a_dec = _paged_step(model, solo_backend, [ha], [[33]])
    solo_b_dec = _paged_step(model, solo_backend, [hb], [[15]])

    batch_backend = _make_backend(model)
    ba = batch_backend.create("ba")
    bb = batch_backend.create("bb")
    batch_pre = _paged_step(model, batch_backend, [ba, bb], [prompt_a, prompt_b])
    batch_dec = _paged_step(model, batch_backend, [ba, bb], [[33], [15]])

    assert mx.allclose(batch_pre[0], solo_a_pre[0], atol=2e-2, rtol=2e-2).item()
    assert mx.allclose(batch_pre[1], solo_b_pre[0], atol=2e-2, rtol=2e-2).item()
    assert mx.allclose(batch_dec[0], solo_a_dec[0], atol=2e-2, rtol=2e-2).item()
    assert mx.allclose(batch_dec[1], solo_b_dec[0], atol=2e-2, rtol=2e-2).item()


def test_qwen4_aborted_reservation_preserves_ple_and_indexer_state() -> None:
    model, _ = _tiny_model(quantize=False)
    backend = _make_backend(model)
    handle = backend.create("req")
    _paged_step(model, backend, [handle], [[1, 2, 3, 4, 5]])
    _paged_step(model, backend, [handle], [[99, 98, 97]], commit=False)
    after_abort = _paged_step(model, backend, [handle], [[6]])

    clean_backend = _make_backend(model)
    clean_handle = clean_backend.create("clean")
    _paged_step(model, clean_backend, [clean_handle], [[1, 2, 3, 4, 5]])
    clean_next = _paged_step(model, clean_backend, [clean_handle], [[6]])

    assert mx.allclose(after_abort, clean_next, atol=1e-4, rtol=1e-4).item()
    backend.release(handle)
    assert backend.metrics()["used_pages"] == 0


def test_qwen4_ssd_offloaded_engram_embed_and_moe_match_resident_logits(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resident, payload = _tiny_model(quantize=True)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    flat = dict(tree_flatten(resident.parameters()))
    mx.save_safetensors(str(shard), flat)
    (tmp_path / "config.json").write_text(json.dumps(payload))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(flat, shard.name)})
    )

    tokens = [5, 18, 9, 44, 21, 3, 60, 14, 27, 8, 35]
    res_backend = _make_backend(resident)
    res_handle = res_backend.create("res")
    res_pre = _paged_step(resident, res_backend, [res_handle], [tokens[:9]])
    res_dec1 = _paged_step(resident, res_backend, [res_handle], [[tokens[9]]])
    res_dec2 = _paged_step(resident, res_backend, [res_handle], [[tokens[10]]])

    for cache_experts in (0, 4):
        monkeypatch.setenv("MLX_RUNTIME_QWEN4_OFFLOAD_ENGRAM", "1")
        monkeypatch.setenv("MLX_RUNTIME_QWEN4_OFFLOAD_EMBED", "1")
        monkeypatch.setenv("MLX_RUNTIME_QWEN4_RESIDENT_MOE_LAYERS", "2")
        monkeypatch.setenv("MLX_RUNTIME_QWEN4_MOE_CACHE_EXPERTS", str(cache_experts))

        index = load_qwen4_weight_index(tmp_path)
        plan = Qwen4WeightAdapter().build_plan(index)
        loaded = load_qwen4_weights(index, plan)
        offloaded = build_qwen4_model(parse_qwen4_config(payload), loaded)
        try:
            assert isinstance(offloaded.model.embed_tokens, OffloadedEmbedding)
            assert isinstance(
                offloaded.model.layers[2].mlp.switch_mlp, OffloadedSwitchGLU
            )
            assert isinstance(
                offloaded.model.layers[3].mlp.switch_mlp, OffloadedSwitchGLU
            )
            assert not isinstance(
                offloaded.model.layers[0].mlp.switch_mlp, OffloadedSwitchGLU
            )

            off_backend = _make_backend(offloaded)
            off_handle = off_backend.create("off")
            off_pre = _paged_step(offloaded, off_backend, [off_handle], [tokens[:9]])
            off_dec1 = _paged_step(offloaded, off_backend, [off_handle], [[tokens[9]]])
            off_dec2 = _paged_step(offloaded, off_backend, [off_handle], [[tokens[10]]])

            assert mx.allclose(off_pre, res_pre, atol=1e-4, rtol=1e-4).item()
            assert mx.allclose(off_dec1, res_dec1, atol=1e-4, rtol=1e-4).item()
            assert mx.allclose(off_dec2, res_dec2, atol=1e-4, rtol=1e-4).item()
        finally:
            if offloaded._store is not None:
                offloaded._store.close()


def test_qwen4_residency_planner_adapts_to_working_set(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLX_RUNTIME_QWEN4_OFFLOAD_ENGRAM", raising=False)
    monkeypatch.delenv("MLX_RUNTIME_QWEN4_OFFLOAD_EMBED", raising=False)
    monkeypatch.delenv("MLX_RUNTIME_QWEN4_RESIDENT_MOE_LAYERS", raising=False)
    monkeypatch.delenv("MLX_RUNTIME_QWEN4_MOE_CACHE_EXPERTS", raising=False)

    shard = tmp_path / "model.safetensors"
    tensors = {
        "model.embed_tokens.weight": mx.zeros((1024, 256), dtype=mx.uint8),
        "model.layers.0.mlp.switch_mlp.gate_proj.weight": mx.zeros(
            (8, 256, 256), dtype=mx.uint8
        ),
        "model.layers.1.mlp.switch_mlp.gate_proj.weight": mx.zeros(
            (8, 256, 256), dtype=mx.uint8
        ),
        "model.layers.2.mlp.switch_mlp.gate_proj.weight": mx.zeros(
            (8, 256, 256), dtype=mx.uint8
        ),
        "model.layers.3.mlp.switch_mlp.gate_proj.weight": mx.zeros(
            (8, 256, 256), dtype=mx.uint8
        ),
        "lm_head.weight": mx.zeros((512, 256), dtype=mx.uint8),
    }
    mx.save_safetensors(str(shard), tensors)

    large_plan = plan_qwen4_residency(
        tmp_path,
        ("model.safetensors",),
        working_set_bytes=64 * 1024 * 1024,
    )
    assert not large_plan.offload_embed
    assert large_plan.offloaded_moe_layers == frozenset()

    tight_plan = plan_qwen4_residency(
        tmp_path,
        ("model.safetensors",),
        working_set_bytes=2 * 1024 * 1024,
    )
    assert tight_plan.offload_embed
    assert len(tight_plan.offloaded_moe_layers) >= 2


def test_qwen4_serial_and_overlap_executors_produce_identical_tokens() -> None:
    model, _ = _tiny_model(quantize=False)

    def run(executor_cls: type[MlxGenerationExecutor]) -> list[int]:
        backend = _make_backend(model)
        executor = executor_cls(
            architecture_class=ARCHITECTURE_CLASS,
            model=model,
            cache_backend=backend,
            attention_backend=Qwen4PagedMetalAttentionBackend(),
        )
        handle = backend.create("req1")
        prompt = (2, 11, 5, 19, 7, 29, 3, 41, 13)
        step = executor.execute_batch(
            ExecutionBatch(
                requests=(
                    ExecutionRequest(
                        request_id="req1",
                        phase="prefill",
                        token_ids=prompt,
                        positions=tuple(range(len(prompt))),
                        cache_handle=handle,
                        sampling=SamplingParams(temperature=0.0),
                    ),
                )
            )
        )
        emitted = [int(step.results[0].next_token_id or 0)]
        for offset in range(4):
            pos = len(prompt) + offset
            step = executor.execute_batch(
                ExecutionBatch(
                    requests=(
                        ExecutionRequest(
                            request_id="req1",
                            phase="decode",
                            token_ids=(emitted[-1],),
                            positions=(pos,),
                            cache_handle=handle,
                            sampling=SamplingParams(temperature=0.0),
                        ),
                    )
                )
            )
            emitted.append(int(step.results[0].next_token_id or 0))
        backend.release(handle)
        return emitted

    assert run(MlxGenerationExecutor) == run(MlxOverlapGenerationExecutor)
