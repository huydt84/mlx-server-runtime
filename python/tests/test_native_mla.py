"""Unit tests for native DeepSeek-V2 and DeepSeek-V3 MLA serving and latent KV."""

from __future__ import annotations

from pathlib import Path

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_worker.native_mlx.attention import (
    DenseReferenceAttentionBackend,
    PagedMetalAttentionBackend,
)
from mlx_worker.native_mlx.cache import (
    DenseKVCacheBackend,
    KVCacheGeometry,
    PagedKVCacheBackend,
)
from mlx_worker.native_mlx.execution_backends import (
    DEFAULT_NATIVE_EXECUTION_BACKEND,
    build_native_execution_backend,
)
from mlx_worker.native_mlx.flash_mla_prefill import (
    flash_mla_prefill_attention,
    flash_mla_sliced_prefill_attention,
    supports_flash_mla_prefill,
)
from mlx_worker.native_mlx.interfaces import ForwardBatch, ForwardMode
from mlx_worker.native_mlx.mapping import WeightIndex
from mlx_worker.native_mlx.memory import KVMemorySettings
from mlx_worker.native_mlx.mla_attention import MlaPagedMetalAttentionBackend
from mlx_worker.native_mlx.mla_cache import MlaPagedKVCacheBackend
from mlx_worker.native_mlx.models.deepseek_v2_mla import (
    DeepseekV2ForCausalLM,
    DeepseekV2ModelConfig,
    DeepseekV2WeightAdapter,
    build_deepseek_v2_model,
    parse_deepseek_v2_config,
)
from mlx_worker.native_mlx.paged_mla_decode import (
    heads_per_group,
    paged_mla_decode_attention,
)
from mlx_worker.native_mlx.prefix_cache import (
    PrefixCompatibilityFingerprint,
    RadixPrefixCache,
)
from mlx_worker.native_mlx.registry import get_architecture_spec
from mlx_worker.native_mlx.worker import _prefill_schedule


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
    backend: DenseKVCacheBackend | PagedKVCacheBackend | MlaPagedKVCacheBackend,
    attention: (
        DenseReferenceAttentionBackend
        | PagedMetalAttentionBackend
        | MlaPagedMetalAttentionBackend
    ),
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


_NEEDS_METAL = pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires MLX Metal"
)


@_NEEDS_METAL
def test_deepseek_v2_registry_and_mla_latent_bundle_parity() -> None:
    spec = get_architecture_spec("DeepseekV2ForCausalLM")
    assert spec is not None
    assert spec.cache_family == "mla"
    assert spec.supports_prefix_cache is True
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
    dense_attn = DenseReferenceAttentionBackend()

    bundle = build_native_execution_backend(
        DEFAULT_NATIVE_EXECUTION_BACKEND,
        KVCacheGeometry(
            num_layers=config.num_hidden_layers,
            num_kv_heads=1,
            head_dim=config.latent_dim,
            dtype=mx.float16,
        ),
        page_size=8,
        cache_budget_bytes=1024 * 1024,
        cache_family="mla",
    )
    mla_backend = bundle.cache_backend
    mla_attn = bundle.attention_backend
    assert isinstance(mla_backend, MlaPagedKVCacheBackend)
    assert isinstance(mla_attn, MlaPagedMetalAttentionBackend)

    h_dense = dense_backend.create("req-dense")
    h_mla = mla_backend.create("req-mla")
    prefill_tokens = [1, 5, 9, 13, 21, 34, 7, 11, 15]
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
    logits_mla = _run_step(
        loaded,
        mla_backend,
        mla_attn,
        h_mla,
        "req-mla",
        prefill_tokens,
        0,
        ForwardMode.PREFILL,
    )
    assert float(mx.max(mx.abs(logits_dense - logits_mla)).item()) < 2e-2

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
    dec_mla = _run_step(
        loaded,
        mla_backend,
        mla_attn,
        h_mla,
        "req-mla",
        [next_tok],
        len(prefill_tokens),
        ForwardMode.DECODE,
    )
    assert float(mx.max(mx.abs(dec_dense - dec_mla)).item()) < 2e-2

    mla_unabsorbed = MlaPagedMetalAttentionBackend(absorb_crossover=0)
    h_unabs = mla_backend.create("req-unabs")
    logits_unabs = _run_step(
        loaded,
        mla_backend,
        mla_unabsorbed,
        h_unabs,
        "req-unabs",
        prefill_tokens,
        0,
        ForwardMode.PREFILL,
    )
    assert float(mx.max(mx.abs(logits_mla - logits_unabs)).item()) < 2e-2
    dec_unabs = _run_step(
        loaded,
        mla_backend,
        mla_unabsorbed,
        h_unabs,
        "req-unabs",
        [next_tok],
        len(prefill_tokens),
        ForwardMode.DECODE,
    )
    assert float(mx.max(mx.abs(dec_mla - dec_unabs)).item()) < 2e-2


def test_mla_latent_pool_memory_footprint_and_radix_prefix_reuse() -> None:
    backend = MlaPagedKVCacheBackend(
        num_layers=27,
        head_dim=576,
        page_size=16,
        budget_bytes=1536 * 1024 * 1024,
        dtype=mx.float16,
    )
    bytes_per_token = backend.bytes_per_page // backend.page_size
    assert bytes_per_token == 27 * 576 * 2
    assert bytes_per_token * 32_768 < int(1.0 * 1024**3)
    assert backend.num_pages * backend.page_size >= 50_000

    small = MlaPagedKVCacheBackend(
        num_layers=2,
        head_dim=16,
        page_size=8,
        budget_bytes=16 * 2 * 8 * 16 * 2,
        dtype=mx.float16,
    )
    fingerprint = PrefixCompatibilityFingerprint(
        checkpoint="deepseek-v2-test",
        architecture_class="DeepseekV2ForCausalLM",
        tokenizer_assets_hash="tok-hash",
        model_dtype="float16",
        kv_dtype="float16",
        quantization="4bit",
        page_size=8,
    )
    radix = RadixPrefixCache(
        backend=small,
        compatibility=fingerprint,
        page_size=8,
        max_entries=16,
        max_bytes=small.budget_bytes,
    )

    h1 = small.create("r1")
    res = small.reserve_batch((small.get(h1, "r1"),), (16,))
    for layer in range(2):
        res.stage_layer_latent(layer, mx.ones((1, 16, 16), dtype=mx.float16))
    res.commit()

    prompt = tuple(range(1, 21))
    pub = radix.publish(h1, prompt, 16)
    assert pub.published_pages == 2

    probe = radix.probe(prompt)
    assert probe.matched_tokens == 16
    admission = radix.acquire("r2", prompt, probe)
    assert admission is not None
    assert admission.reused_tokens == 16
    assert small.length(admission.cache_handle) == 16

    res_abort = small.reserve_batch((small.get(admission.cache_handle, "r2"),), (8,))
    res_abort.abort()
    assert small.length(admission.cache_handle) == 16

    radix.release(admission.cache_handle)
    small.release(admission.cache_handle)
    small.release(h1)
    reclaimed = radix.reclaim(2)
    assert reclaimed == 2
    assert small.metrics()["used_pages"] == 0


@_NEEDS_METAL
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


@_NEEDS_METAL
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize(
    ("heads", "latent_dim", "value_dim", "page_size"),
    [(16, 576, 512, 16), (8, 128, 64, 8), (32, 576, 512, 32)],
)
@pytest.mark.parametrize("lengths", [[1], [77], [1500], [3, 64, 130, 701]])
def test_paged_mla_decode_matches_dense_attention_over_scattered_pages(
    dtype,
    heads: int,
    latent_dim: int,
    value_dim: int,
    page_size: int,
    lengths: list[int],
) -> None:
    mx.random.seed(5)
    counts = [-(-length // page_size) for length in lengths]
    pages = sum(counts) + 2
    pool = mx.random.normal((pages, page_size, latent_dim)).astype(dtype)
    order = [int(page) for page in mx.random.permutation(pages).tolist()]
    tables = [
        order[sum(counts[:row]) : sum(counts[: row + 1])] for row in range(len(counts))
    ]
    queries = mx.random.normal((len(lengths), heads, 1, latent_dim)).astype(dtype)
    scale = latent_dim**-0.5

    output = paged_mla_decode_attention(
        queries,
        pool,
        mx.array(
            [table + [0] * (max(counts) - len(table)) for table in tables], mx.int32
        ),
        mx.array(lengths, dtype=mx.int32),
        value_dim=value_dim,
        max_length=max(lengths),
        scale=scale,
    )

    assert output.dtype == dtype
    assert output.shape == (len(lengths), heads, 1, value_dim)
    for row, (length, table) in enumerate(zip(lengths, tables, strict=True)):
        latents = pool[mx.array(table)].reshape(-1, latent_dim)[:length]
        latents = latents[None, None].astype(mx.float32)
        expected = mx.fast.scaled_dot_product_attention(
            queries[row : row + 1].astype(mx.float32),
            latents,
            latents[..., :value_dim],
            scale=scale,
        )
        assert mx.allclose(
            output[row : row + 1].astype(mx.float32), expected, atol=2e-2
        ).item(), (row, length)


def test_paged_mla_decode_reports_unsupported_geometry() -> None:
    assert heads_per_group(16, 576, 512) == 16
    assert heads_per_group(128, 576, 512) == 16
    assert heads_per_group(8, 576, 512) == 8
    assert heads_per_group(4, 576, 512) == 0
    assert heads_per_group(16, 576, 500) == 0
    assert heads_per_group(16, 4096, 512) == 0


@_NEEDS_METAL
def test_paged_mla_decode_preserves_bfloat16_range_above_float16_max() -> None:
    queries = mx.full((1, 8, 1, 128), 1e-5, dtype=mx.bfloat16)
    pool = mx.full((1, 8, 128), 1e5, dtype=mx.bfloat16)
    output = paged_mla_decode_attention(
        queries,
        pool,
        mx.zeros((1, 1), dtype=mx.int32),
        mx.array([8], dtype=mx.int32),
        value_dim=64,
        max_length=8,
        scale=128**-0.5,
    )
    mx.eval(output)
    assert mx.all(mx.isfinite(output)).item()
    assert mx.allclose(
        output.astype(mx.float32), mx.full(output.shape, 1e5), rtol=2e-2
    ).item()


@_NEEDS_METAL
def test_ragged_mla_decode_reads_the_pool_without_gathering(monkeypatch) -> None:
    payload = _tiny_mla_payload() | {
        "num_attention_heads": 8,
        "num_key_value_heads": 8,
        "hidden_size": 64,
        "kv_lora_rank": 64,
    }
    config = parse_deepseek_v2_config(payload)
    source = DeepseekV2ForCausalLM(config)
    model = build_deepseek_v2_model(config, _cast_weights_fp16(source))
    backend = MlaPagedKVCacheBackend(
        num_layers=config.num_hidden_layers,
        head_dim=config.latent_dim,
        page_size=8,
        budget_bytes=1 << 20,
        dtype=mx.float16,
    )
    attention = MlaPagedMetalAttentionBackend()
    prompts = {"short": [3, 1, 4], "long": list(range(1, 30))}
    single: dict[str, mx.array] = {}
    for suffix in ("solo", "batch"):
        for name, prompt in prompts.items():
            request = f"{name}-{suffix}"
            handle = backend.create(request)
            _run_step(
                model,
                backend,
                attention,
                handle,
                request,
                prompt,
                0,
                ForwardMode.PREFILL,
            )
            if suffix == "batch":
                prompts[name] = [*prompt, handle]
            else:
                monkeypatch.setattr(
                    "mlx_worker.native_mlx.mla_attention.heads_per_group",
                    lambda *_: 0,
                )
                single[name] = _run_step(
                    model,
                    backend,
                    attention,
                    handle,
                    request,
                    [7],
                    len(prompt),
                    ForwardMode.DECODE,
                )
                monkeypatch.undo()

    def fail_gather(*_):
        raise AssertionError("decode gathered the latent pool")

    monkeypatch.setattr(
        "mlx_worker.native_mlx.mla_cache.MlaBatchReservation.gather_dense_latent",
        fail_gather,
    )
    caches = tuple(
        backend.get(prompt[-1], f"{name}-batch") for name, prompt in prompts.items()
    )
    cached = tuple(cache.size() for cache in caches)
    reservation = backend.reserve_batch(caches, (1, 1))
    batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        token_lengths=(1, 1),
        cache_lengths=cached,
        attention_mask="causal",
        layer_attention=attention.contexts(reservation, ForwardMode.DECODE),
    )
    logits = model(
        mx.array([[7], [7]], dtype=mx.int32),
        mx.array(cached, dtype=mx.int32)[:, None],
        batch,
    )
    reservation.commit()

    for row, name in enumerate(prompts):
        assert mx.allclose(logits[row], single[name][0], atol=3e-2).item(), name


@_NEEDS_METAL
def test_append_after_an_unresolved_step_does_not_copy_the_latent_pool() -> None:
    budget = 64 * 1024 * 1024
    backend = MlaPagedKVCacheBackend(
        num_layers=1,
        head_dim=64,
        page_size=8,
        budget_bytes=budget,
        dtype=mx.float16,
    )
    mx.eval(backend.latent_pages)
    handle = backend.create("overlap")
    in_flight = []

    def append_one_token() -> None:
        reservation = backend.reserve_batch((backend.get(handle, "overlap"),), (1,))
        reservation.stage_layer_latent(0, mx.ones((1, 1, 64), dtype=mx.float16))
        reservation.commit(synchronize=False)
        in_flight.append(reservation)

    append_one_token()
    mx.eval(backend.latent_pages)
    mx.reset_peak_memory()
    before = mx.get_active_memory()
    append_one_token()
    mx.eval(backend.latent_pages)

    assert mx.get_peak_memory() - before < budget // 2
    assert backend.length(handle) == 2


def test_mla_prefills_one_prompt_at_a_time_in_longer_steps() -> None:
    memory = KVMemorySettings(prefill_tokens=1024, prefill_rows=4)
    mla = get_architecture_spec("DeepseekV2ForCausalLM")
    dense = get_architecture_spec("Qwen2ForCausalLM")
    assert mla is not None and dense is not None

    assert _prefill_schedule(mla, memory) == {
        "prefill_batch_size": 1,
        "prefill_step_size": 512,
        "idle_prefill_tokens": 2048,
    }
    assert _prefill_schedule(dense, memory) == {
        "prefill_batch_size": 4,
        "prefill_step_size": 256,
        "idle_prefill_tokens": None,
    }


@_NEEDS_METAL
@pytest.mark.parametrize("dtype", [mx.float16, mx.bfloat16])
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize(
    ("q_len", "cache_lengths", "total_lengths", "k_slice"),
    [
        (37, (0,), (37,), 64),
        (128, (256,), (384,), 128),
        (96, (17, 140), (113, 236), 64),
    ],
)
def test_flash_mla_sliced_prefill_matches_dense_attention(
    dtype,
    causal: bool,
    q_len: int,
    cache_lengths: tuple[int, ...],
    total_lengths: tuple[int, ...],
    k_slice: int,
) -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    mx.random.seed(23)
    batch = len(cache_lengths)
    heads, nope_dim, rope_dim, val_dim, lora_rank = 4, 128, 64, 128, 32
    max_k = max(total_lengths)
    q_nope = (mx.random.normal((batch, heads, q_len, nope_dim)) * 0.3).astype(dtype)
    q_pe = (mx.random.normal((batch, heads, q_len, rope_dim)) * 0.3).astype(dtype)
    dense_latent = (
        mx.random.normal((batch, max_k, lora_rank + rope_dim)) * 0.3
    ).astype(dtype)
    w_uk = (mx.random.normal((heads, nope_dim, lora_rank)) * 0.2).astype(dtype)
    w_uv = (mx.random.normal((heads, lora_rank, val_dim)) * 0.2).astype(dtype)
    scale = (nope_dim + rope_dim) ** -0.5

    actual = flash_mla_sliced_prefill_attention(
        q_nope,
        q_pe,
        dense_latent,
        kv_lora_rank=lora_rank,
        expand_kv=lambda x: (_ for _ in ()).throw(AssertionError("unused")),
        w_uk=w_uk,
        w_uv=w_uv,
        cache_lengths=cache_lengths,
        total_lengths=total_lengths,
        scale=scale,
        causal=causal,
        k_slice=k_slice,
    )
    mx.eval(actual)
    assert actual.dtype == dtype
    assert actual.shape == (batch, heads, q_len, val_dim)

    for row, (cached, total) in enumerate(
        zip(cache_lengths, total_lengths, strict=True)
    ):
        kv_r = dense_latent[row : row + 1, :total, :lora_rank].astype(mx.float32)
        k_nope_r = (
            (kv_r @ w_uk.astype(mx.float32).reshape(heads * nope_dim, lora_rank).T)
            .reshape(1, total, heads, nope_dim)
            .transpose(0, 2, 1, 3)
        )
        v_r = mx.matmul(kv_r[:, None], w_uv.astype(mx.float32)[None])
        k_pe_r = mx.broadcast_to(
            dense_latent[row : row + 1, :total, lora_rank:][:, None].astype(mx.float32),
            (1, heads, total, rope_dim),
        )
        q_r = mx.concatenate(
            [
                q_nope[row : row + 1].astype(mx.float32),
                q_pe[row : row + 1].astype(mx.float32),
            ],
            axis=-1,
        )
        k_r = mx.concatenate([k_nope_r, k_pe_r], axis=-1)
        if causal:
            mask = (mx.arange(total)[None, :] <= (cached + mx.arange(q_len)[:, None]))[
                None, None
            ]
        else:
            mask = None
        expected = mx.fast.scaled_dot_product_attention(
            q_r, k_r, v_r, scale=scale, mask=mask
        )
        diff = float(
            mx.max(mx.abs(actual[row : row + 1].astype(mx.float32) - expected)).item()
        )
        tol = 2e-2 if dtype == mx.bfloat16 else 5e-3
        assert diff < tol, (row, diff)


def test_flash_mla_prefill_preserves_bfloat16_range_above_float16_max() -> None:
    if not mx.metal.is_available():
        pytest.skip("Metal required")
    q_nope = mx.full((1, 4, 32, 128), 0.1, dtype=mx.bfloat16)
    q_pe = mx.full((1, 4, 32, 64), 0.1, dtype=mx.bfloat16)
    k_nope = mx.full((1, 4, 32, 128), 0.1, dtype=mx.bfloat16)
    k_pe = mx.full((1, 1, 32, 64), 0.1, dtype=mx.bfloat16)
    values = mx.full((1, 4, 32, 128), 1e5, dtype=mx.bfloat16)

    out, lse = flash_mla_prefill_attention(
        q_nope,
        q_pe,
        k_nope,
        k_pe,
        values,
        mx.array([0], dtype=mx.int32),
        mx.array([32], dtype=mx.int32),
        scale=192**-0.5,
        causal=True,
    )
    mx.eval(out, lse)
    assert mx.all(mx.isfinite(out)).item()
    assert mx.all(mx.isfinite(lse)).item()
    assert mx.allclose(
        out.astype(mx.float32), mx.full(out.shape, 1e5), rtol=2e-2
    ).item()
    assert supports_flash_mla_prefill(128, 64, 128, mx.bfloat16)
    assert not supports_flash_mla_prefill(128, 64, 128, mx.float32)
    assert not supports_flash_mla_prefill(124, 64, 128, mx.float16)
