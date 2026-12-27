"""Unit tests for native DeepSeek-V2 and DeepSeek-V3 MLA serving."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

from mlx_worker.native_mlx.attention import (
    DenseReferenceAttentionBackend,
    PagedMetalAttentionBackend,
)
from mlx_worker.native_mlx.cache import DenseKVCacheBackend, PagedKVCacheBackend
from mlx_worker.native_mlx.interfaces import ForwardBatch, ForwardMode
from mlx_worker.native_mlx.mapping import WeightIndex
from mlx_worker.native_mlx.models.deepseek_v2_mla import (
    DeepseekV2ForCausalLM,
    DeepseekV2ModelConfig,
    DeepseekV2WeightAdapter,
    build_deepseek_v2_model,
    parse_deepseek_v2_config,
)
from mlx_worker.native_mlx.registry import get_architecture_spec


def _tiny_mla_payload(
    *,
    model_type: str = "deepseek_v2",
    q_lora_rank: int | None = None,
) -> dict[str, object]:
    is_v3 = model_type == "deepseek_v3"
    return {
        "architectures": [
            "DeepseekV3ForCausalLM" if is_v3 else "DeepseekV2ForCausalLM"
        ],
        "model_type": model_type,
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "moe_intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "kv_lora_rank": 16,
        "q_lora_rank": q_lora_rank,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 16,
        "v_head_dim": 16,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "num_experts_per_tok": 2,
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "routed_scaling_factor": 1.0,
        "scoring_func": "sigmoid" if is_v3 else "softmax",
        "topk_method": "noaux_tc" if is_v3 else "greedy",
        "norm_topk_prob": is_v3,
        "n_group": 1,
        "topk_group": 1,
        "max_position_embeddings": 1024,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40,
            "mscale": 0.707,
            "mscale_all_dim": 0.707,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 256,
        },
        "attention_bias": False,
        "tie_word_embeddings": False,
        "torch_dtype": "float16",
    }


def _cast_weights_fp16(model: DeepseekV2ForCausalLM) -> list[tuple[str, mx.array]]:
    return [
        (name, arr.astype(mx.float16)) for name, arr in tree_flatten(model.parameters())
    ]


def _run_step(
    model: DeepseekV2ForCausalLM,
    backend: DenseKVCacheBackend | PagedKVCacheBackend,
    attention: DenseReferenceAttentionBackend | PagedMetalAttentionBackend,
    handle: str,
    request_id: str,
    tokens: list[int],
    start_pos: int,
    mode: ForwardMode,
) -> mx.array:
    cache = backend.get(handle, request_id)
    reservation = backend.reserve_batch((cache,), (len(tokens),))
    contexts = attention.contexts(reservation, mode)
    batch = ForwardBatch(
        forward_mode=mode,
        token_lengths=(len(tokens),),
        cache_lengths=(start_pos,),
        attention_mask="causal",
        layer_attention=contexts,
    )
    token_arr = mx.array([tokens], dtype=mx.int32)
    pos_arr = mx.arange(start_pos, start_pos + len(tokens), dtype=mx.int32)[None, :]
    logits = model(token_arr, pos_arr, batch)
    reservation.commit()
    mx.eval(logits)
    return logits


def test_deepseek_v2_registry_and_weight_adapter_roundtrip() -> None:
    spec = get_architecture_spec("DeepseekV2ForCausalLM")
    assert spec is not None
    assert get_architecture_spec("DeepseekV3ForCausalLM") is not None

    config = parse_deepseek_v2_config(_tiny_mla_payload())
    assert isinstance(config, DeepseekV2ModelConfig)
    assert config.q_head_dim == 32
    assert config.latent_dim == 32

    source = DeepseekV2ForCausalLM(config)
    weights = _cast_weights_fp16(source)
    index = WeightIndex(
        model_path=Path("."),
        weight_map={name: "model.safetensors" for name, _ in weights},
        source_files=("model.safetensors",),
    )
    plan = DeepseekV2WeightAdapter().build_plan(index)
    assert len(plan.entries) == len(weights)

    loaded = build_deepseek_v2_model(config, weights)
    dense_backend = DenseKVCacheBackend(num_layers=config.num_hidden_layers)
    paged_backend = PagedKVCacheBackend(
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_attention_heads,
        head_dim=config.q_head_dim,
        page_size=8,
        budget_bytes=4 * 1024 * 1024,
        dtype=mx.float16,
    )
    dense_attn = DenseReferenceAttentionBackend()
    paged_attn = PagedMetalAttentionBackend()

    h_dense = dense_backend.create("req-dense")
    h_paged = paged_backend.create("req-paged")
    prefill_tokens = [1, 5, 9, 13, 21, 34]
    logits_dense = _run_step(
        loaded,
        dense_backend,
        dense_attn,
        h_dense,
        "req-dense",
        prefill_tokens,
        0,
        ForwardMode.PREFILL,
    )
    logits_paged = _run_step(
        loaded,
        paged_backend,
        paged_attn,
        h_paged,
        "req-paged",
        prefill_tokens,
        0,
        ForwardMode.PREFILL,
    )
    assert float(mx.max(mx.abs(logits_dense - logits_paged)).item()) < 2e-2

    next_tok = int(mx.argmax(logits_dense[0, -1]).item())
    dec_dense = _run_step(
        loaded,
        dense_backend,
        dense_attn,
        h_dense,
        "req-dense",
        [next_tok],
        len(prefill_tokens),
        ForwardMode.DECODE,
    )
    dec_paged = _run_step(
        loaded,
        paged_backend,
        paged_attn,
        h_paged,
        "req-paged",
        [next_tok],
        len(prefill_tokens),
        ForwardMode.DECODE,
    )
    assert float(mx.max(mx.abs(dec_dense - dec_paged)).item()) < 2e-2


def test_deepseek_v3_qlora_and_unstacked_experts_build() -> None:
    config = parse_deepseek_v2_config(
        _tiny_mla_payload(model_type="deepseek_v3", q_lora_rank=16)
    )
    source = DeepseekV2ForCausalLM(config)
    raw_weights = _cast_weights_fp16(source)

    unstacked: list[tuple[str, mx.array]] = []
    for name, arr in raw_weights:
        if ".mlp.switch_mlp." in name:
            prefix, rest = name.split(".mlp.switch_mlp.")
            proj, suffix = rest.split(".")
            for idx in range(int(arr.shape[0])):
                unstacked.append(
                    (f"{prefix}.mlp.experts.{idx}.{proj}.{suffix}", arr[idx])
                )
        else:
            unstacked.append((name, arr))

    index = WeightIndex(
        model_path=Path("."),
        weight_map={name: "model.safetensors" for name, _ in unstacked},
        source_files=("model.safetensors",),
    )
    plan = DeepseekV2WeightAdapter().build_plan(index)
    assert len(plan.entries) == len(unstacked)
    rebuilt = build_deepseek_v2_model(config, unstacked)

    dense_backend = DenseKVCacheBackend(num_layers=config.num_hidden_layers)
    dense_attn = DenseReferenceAttentionBackend()
    h1 = dense_backend.create("r1")
    h2 = dense_backend.create("r2")
    out1 = _run_step(
        rebuilt, dense_backend, dense_attn, h1, "r1", [2, 4, 6], 0, ForwardMode.PREFILL
    )
    out2 = _run_step(
        rebuilt, dense_backend, dense_attn, h2, "r2", [2, 4, 6], 0, ForwardMode.PREFILL
    )
    assert mx.array_equal(out1, out2)
