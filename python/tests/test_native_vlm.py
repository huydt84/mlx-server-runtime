"""Unit tests for native VLM preprocessing, security, Qwen3-VL graph, and prefix isolation."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import mlx.core as mx
import pytest
from PIL import Image

from mlx_worker.ipc import ChatCompletionRequest, ChatMessage, ImageContent, TextContent
from mlx_worker.native_mlx.cache import KVCacheGeometry
from mlx_worker.native_mlx.cache_coordinator import NativeCacheCoordinator
from mlx_worker.native_mlx.execution_backends import (
    DEFAULT_NATIVE_EXECUTION_BACKEND,
    build_native_execution_backend,
)
from mlx_worker.native_mlx.executor import (
    MlxGenerationExecutor,
    MlxOverlapGenerationExecutor,
)
from mlx_worker.native_mlx.models.qwen3_vl import (
    Qwen3VLForConditionalGeneration,
    Qwen3VLModelConfig,
    Qwen3VLMultimodalProcessor,
    Qwen3VLVisionConfig,
    compute_qwen3_vl_mrope_positions,
    parse_qwen3_vl_config,
)
from mlx_worker.native_mlx.prefix_cache import (
    PrefixCompatibilityFingerprint,
    RadixPrefixCache,
)
from mlx_worker.native_mlx.runtime import NativeRuntime
from mlx_worker.native_mlx.scheduler import NativeContinuousScheduler
from mlx_worker.native_mlx.vision.preprocess import (
    Qwen3VLImageConfig,
    build_multimodal_prefix_keys,
    decode_image_source,
    decode_image_sources,
    preprocess_qwen3_vl_images,
    smart_resize_image,
)


def _png_data_uri(width: int, height: int, color: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _tiny_qwen3_vl_config() -> Qwen3VLModelConfig:
    return Qwen3VLModelConfig(
        architecture_class="Qwen3VLForConditionalGeneration",
        model_type="qwen3_vl",
        hidden_size=256,
        intermediate_size=256,
        num_attention_heads=8,
        num_hidden_layers=3,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=256,
        max_position_embeddings=512,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        mrope_section=(6, 5, 5),
        mrope_interleaved=True,
        tie_word_embeddings=True,
        image_token_id=200,
        video_token_id=201,
        vision_start_token_id=202,
        vision_end_token_id=203,
        vision_config=Qwen3VLVisionConfig(
            depth=2,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            in_channels=3,
            patch_size=8,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=256,
            num_position_embeddings=16,
            deepstack_visual_indexes=(0, 1),
        ),
        quantization=None,
        kv_cache_dtype="float16",
    )


class _TinyVlmTokenizer:
    """Minimal deterministic tokenizer emitting image placeholders for tests."""

    def apply_chat_template(
        self,
        messages: list[dict[str, object]],
        *,
        tokenize: bool = True,
        add_generation_prompt: bool = True,
        **_: object,
    ) -> str | list[int]:
        parts: list[str] = []
        for msg in messages:
            content = msg["content"]
            if isinstance(content, str):
                parts.append(f"<{msg['role']}>{content}")
            elif isinstance(content, list):
                seg = []
                for item in content:
                    if isinstance(item, dict) and item.get("type") == "image":
                        seg.append("<IMG>")
                    elif isinstance(item, dict) and "text" in item:
                        seg.append(str(item["text"]))
                parts.append(f"<{msg['role']}>" + "".join(seg))
        if add_generation_prompt:
            parts.append("<assistant>")
        rendered = "|".join(parts)
        if not tokenize:
            return rendered
        return self.encode(rendered, add_special_tokens=False)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        tokens: list[int] = []
        idx = 0
        while idx < len(text):
            if text.startswith("<IMG>", idx):
                tokens.extend([202, 200, 203])
                idx += 5
            else:
                tokens.append(1 + (ord(text[idx]) % 180))
                idx += 1
        return tokens

    def decode(self, token_ids: list[int], **_: object) -> str:
        return "".join(chr(65 + (tok % 26)) for tok in token_ids)


def _build_tiny_vlm_runtime(
    tmp_path: Path, *, execution_mode: str = "serial"
) -> tuple[NativeRuntime, Qwen3VLForConditionalGeneration]:
    config = _tiny_qwen3_vl_config()
    (tmp_path / "preprocessor_config.json").write_text(
        '{"patch_size": 8, "temporal_patch_size": 2, "merge_size": 2, '
        '"min_pixels": 256, "max_pixels": 4096}',
        encoding="utf-8",
    )
    mx.random.seed(7)
    model = Qwen3VLForConditionalGeneration(config)
    model.set_dtype(mx.float16)
    model.eval()
    mx.eval(model.parameters())
    geometry = KVCacheGeometry(
        num_layers=config.num_hidden_layers,
        num_kv_heads=config.num_key_value_heads,
        head_dim=config.head_dim,
        dtype=mx.float16,
    )
    bundle = build_native_execution_backend(
        DEFAULT_NATIVE_EXECUTION_BACKEND,
        geometry,
        page_size=8,
        cache_budget_bytes=4 * 1024 * 1024,
        cache_family="kv",
    )
    cache = bundle.cache_backend
    attention = bundle.attention_backend
    prefix = RadixPrefixCache(
        backend=cache,
        compatibility=PrefixCompatibilityFingerprint(
            checkpoint="tiny-qwen3-vl",
            architecture_class=config.architecture_class,
            tokenizer_assets_hash="tiny",
            model_dtype="float16",
            kv_dtype="float16",
            quantization="None",
            page_size=8,
        ),
        page_size=8,
        max_entries=128,
        max_bytes=4 * 1024 * 1024,
    )
    coordinator = NativeCacheCoordinator(backend=cache, prefix_cache=prefix)
    executor_cls = (
        MlxOverlapGenerationExecutor
        if execution_mode == "overlap"
        else MlxGenerationExecutor
    )
    executor = executor_cls(
        architecture_class=config.architecture_class,
        model=model,
        cache_backend=cache,
        attention_backend=attention,
    )
    scheduler = NativeContinuousScheduler(
        executor,
        coordinator,
        prefill_batch_size=2,
        prefill_step_size=12,
        execution_mode=execution_mode,
        terminal_token_ids=(255,),
    )
    tokenizer = _TinyVlmTokenizer()
    processor = Qwen3VLMultimodalProcessor(tmp_path, config, max_images=4)
    runtime = NativeRuntime(
        scheduler,
        model_ref="tiny-qwen3-vl",
        prompt_tokenizer=tokenizer,
        decode_target=tokenizer,
        eos_token_ids=(255,),
        multimodal_processor=processor,
        supports_images=True,
    )
    return runtime, model


def _run_request(
    runtime: NativeRuntime,
    request_id: str,
    messages: list[ChatMessage],
    *,
    max_tokens: int = 5,
    model: str = "tiny-qwen3-vl",
):
    request = ChatCompletionRequest(
        request_id=request_id,
        model=model,
        messages=messages,
        max_tokens=max_tokens,
        temperature=0.0,
        top_p=1.0,
        max_prompt_tokens=512,
        max_completion_tokens=64,
        max_total_tokens_per_request=512,
    )
    runtime.submit(request)
    response = None
    while not runtime.idle():
        for event in runtime.tick():
            if event.kind == "response":
                response = event.payload
            elif event.kind == "error":
                raise AssertionError(f"unexpected worker error: {event.payload}")
    assert response is not None
    return response


def test_decode_image_security_boundary(tmp_path: Path) -> None:
    uri = _png_data_uri(32, 24, (10, 20, 30))
    decoded = decode_image_source(uri, allow_local_paths=False)
    assert (decoded.width, decoded.height) == (32, 24)
    assert len(decoded.sha256) == 64

    with pytest.raises(ValueError, match="disables remote image URLs"):
        decode_image_source("https://example.com/screen.png", allow_local_paths=False)
    with pytest.raises(ValueError, match="disables remote image URLs"):
        decode_image_source("http://127.0.0.1:8000/a.png", allow_local_paths=False)

    img_path = tmp_path / "shot.png"
    Image.new("RGB", (32, 32), (200, 10, 10)).save(img_path)
    with pytest.raises(ValueError, match="local image paths are disabled"):
        decode_image_source(str(img_path), allow_local_paths=False)
    allowed = decode_image_source(str(img_path), allow_local_paths=True)
    assert (allowed.width, allowed.height) == (32, 32)

    with pytest.raises(ValueError, match="exceeds limit|exceeding limit"):
        decode_image_source(uri, allow_local_paths=False, max_pixels=100)
    with pytest.raises(ValueError, match="maximum allowed"):
        decode_image_sources([uri, uri, uri], max_images=2, allow_local_paths=False)


def test_smart_resize_and_prefix_key_anticollision() -> None:
    h, w = smart_resize_image(
        900, 1440, factor=32, min_pixels=65_536, max_pixels=16_777_216
    )
    assert h % 32 == 0 and w % 32 == 0
    assert (h, w) == (896, 1440)

    prompt = (10, 11, 202, 200, 200, 200, 200, 203, 12)
    keys_a = build_multimodal_prefix_keys(
        prompt,
        image_token_id=200,
        image_digests=("aaa",),
        image_grids=((1, 4, 4),),
        image_token_counts=(4,),
    )
    keys_a_repeat = build_multimodal_prefix_keys(
        prompt,
        image_token_id=200,
        image_digests=("aaa",),
        image_grids=((1, 4, 4),),
        image_token_counts=(4,),
    )
    keys_b = build_multimodal_prefix_keys(
        prompt,
        image_token_id=200,
        image_digests=("bbb",),
        image_grids=((1, 4, 4),),
        image_token_counts=(4,),
    )
    assert keys_a == keys_a_repeat
    assert keys_a[:3] == keys_b[:3] == (10, 11, 202)
    assert all(k < 0 for k in keys_a[3:7])
    assert keys_a[3] != keys_b[3]
    assert keys_a[7:] == keys_b[7:] == (203, 12)


def test_qwen3_vl_mrope_positions_and_config_parser() -> None:
    tokens = [1, 2, 202, 200, 200, 200, 200, 203, 3, 4]
    pos, delta = compute_qwen3_vl_mrope_positions(
        tokens,
        [(1, 4, 4)],
        spatial_merge_size=2,
        image_token_id=200,
        vision_start_token_id=202,
    )
    assert pos.shape == (3, len(tokens))
    assert pos[:, 0].tolist() == [0, 0, 0]
    assert pos[:, 3].tolist() == [3, 3, 3]
    assert pos[:, 4].tolist() == [3, 3, 4]
    assert pos[:, 5].tolist() == [3, 4, 3]
    assert pos[:, 6].tolist() == [3, 4, 4]
    assert pos[:, 7].tolist() == [5, 5, 5]
    assert delta == 8 - len(tokens)

    cfg = parse_qwen3_vl_config(
        {
            "architectures": ["Qwen3VLForConditionalGeneration"],
            "model_type": "qwen3_vl",
            "image_token_id": 151655,
            "vision_start_token_id": 151652,
            "vision_end_token_id": 151653,
            "text_config": {
                "hidden_size": 2560,
                "intermediate_size": 9728,
                "num_attention_heads": 32,
                "num_hidden_layers": 36,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "vocab_size": 151936,
                "dtype": "bfloat16",
                "rope_scaling": {
                    "mrope_interleaved": True,
                    "mrope_section": [24, 20, 20],
                },
            },
            "vision_config": {
                "depth": 24,
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "num_heads": 16,
                "patch_size": 16,
                "spatial_merge_size": 2,
                "out_hidden_size": 2560,
                "deepstack_visual_indexes": [5, 11, 17],
            },
        }
    )
    assert cfg.head_dim == 128
    assert cfg.mrope_section == (24, 20, 20)
    assert cfg.kv_cache_dtype == "bfloat16"


_NEEDS_METAL = pytest.mark.skipif(
    not mx.metal.is_available(), reason="requires MLX Metal"
)


@_NEEDS_METAL
@pytest.mark.parametrize("execution_mode", ["serial", "overlap"])
def test_tiny_qwen3_vl_multimodal_prefix_reuse_and_anticollision(
    tmp_path: Path, execution_mode: str
) -> None:
    runtime, model = _build_tiny_vlm_runtime(tmp_path, execution_mode=execution_mode)
    uri_red = _png_data_uri(32, 32, (220, 20, 20))
    uri_blue = _png_data_uri(32, 32, (20, 20, 220))

    vit_calls = 0
    orig_encode = model.encode_vision

    def counted_encode(*args, **kwargs):
        nonlocal vit_calls
        vit_calls += 1
        return orig_encode(*args, **kwargs)

    model.encode_vision = counted_encode  # type: ignore[method-assign]

    r_text = _run_request(
        runtime, "text-1", [ChatMessage(role="user", content="hello")]
    )
    assert r_text.modality == "text"
    assert vit_calls == 0

    r_red_1 = _run_request(
        runtime,
        "red-1",
        [
            ChatMessage(
                role="user",
                content=(ImageContent(url=uri_red), TextContent(text="describe red")),
            )
        ],
    )
    assert r_red_1.modality == "vlm"
    assert r_red_1.image_count == 1
    assert vit_calls == 1

    r_red_followup = _run_request(
        runtime,
        "red-2",
        [
            ChatMessage(
                role="user",
                content=(ImageContent(url=uri_red), TextContent(text="describe red")),
            ),
            ChatMessage(role="assistant", content=r_red_1.text),
            ChatMessage(role="user", content="follow up question"),
        ],
    )
    assert (r_red_followup.cached_tokens or 0) >= 16
    assert vit_calls == 1

    r_blue = _run_request(
        runtime,
        "blue-1",
        [
            ChatMessage(
                role="user",
                content=(ImageContent(url=uri_blue), TextContent(text="describe red")),
            )
        ],
    )
    assert vit_calls == 2
    assert (r_blue.cached_tokens or 0) < 16

    decoded_red = decode_image_source(uri_red, allow_local_paths=False)
    batch = preprocess_qwen3_vl_images(
        [decoded_red],
        Qwen3VLImageConfig(
            patch_size=8,
            temporal_patch_size=2,
            merge_size=2,
            min_pixels=256,
            max_pixels=4096,
        ),
    )
    assert batch.grids == ((1, 4, 4),)
    assert batch.token_counts == (4,)
    runtime.close()


@_NEEDS_METAL
def test_deepseek_ocr2_config_weight_adapter_and_tiny_runtime(tmp_path: Path) -> None:
    from mlx_worker.native_mlx.mapping import WeightIndex
    from mlx_worker.native_mlx.models.deepseek_ocr2 import (
        DeepseekOCR2ForCausalLM,
        DeepseekOCR2ImageConfig,
        DeepseekOCR2ModelConfig,
        DeepseekOCR2MultimodalProcessor,
        DeepseekOCR2Qwen2EncoderConfig,
        DeepseekOCR2SamConfig,
        DeepseekOCR2WeightAdapter,
        parse_deepseek_ocr2_config,
    )

    parsed = parse_deepseek_ocr2_config(
        {
            "architectures": ["DeepseekOCR2ForCausalLM"],
            "model_type": "deepseekocr_2",
            "language_config": {
                "hidden_size": 1280,
                "intermediate_size": 6848,
                "moe_intermediate_size": 896,
                "num_attention_heads": 10,
                "num_key_value_heads": 10,
                "num_hidden_layers": 12,
                "n_routed_experts": 64,
                "n_shared_experts": 2,
                "num_experts_per_tok": 6,
                "first_k_dense_replace": 1,
                "vocab_size": 129280,
                "use_mla": False,
                "torch_dtype": "bfloat16",
            },
            "vision_config": {
                "image_size": 1024,
                "width": {
                    "qwen2-0-5b": {"dim": 896},
                    "sam_vit_b": {
                        "heads": 12,
                        "layers": 12,
                        "width": 768,
                        "global_attn_indexes": [2, 5, 8, 11],
                    },
                },
            },
            "projector_config": {"input_dim": 896, "n_embed": 1280},
        }
    )
    assert parsed.head_dim == 128
    assert parsed.n_routed_experts == 64
    assert parsed.kv_cache_dtype == "bfloat16"

    adapter = DeepseekOCR2WeightAdapter()
    plan = adapter.build_plan(
        WeightIndex(
            model_path=tmp_path,
            source_files=("model.safetensors",),
            weight_map={
                "model.qwen2_model.model.model.layers.0.mlp.gate_proj.weight": "model.safetensors",
                "model.qwen2_model.query_1024.weight": "model.safetensors",
                "model.view_seperator": "model.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "model.safetensors",
                "lm_head.weight": "model.safetensors",
            },
        )
    )
    mapped = {entry.source_name: entry.canonical_name for entry in plan.entries}
    assert (
        mapped["model.qwen2_model.model.model.layers.0.mlp.gate_proj.weight"]
        == "vision_model.qwen2_encoder.layers.0.mlp.gate_proj.weight"
    )
    assert mapped["model.qwen2_model.query_1024.weight"] == (
        "vision_model.qwen2_encoder.query_1024"
    )
    assert mapped["model.view_seperator"] == "view_separator"
    assert mapped["lm_head.weight"] == "language_model.lm_head.weight"

    tiny_cfg = DeepseekOCR2ModelConfig(
        architecture_class="DeepseekOCR2ForCausalLM",
        model_type="deepseekocr_2",
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=2,
        head_dim=32,
        vocab_size=64,
        max_position_embeddings=256,
        rms_norm_eps=1e-6,
        rope_theta=10_000.0,
        rope_traditional=False,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        first_k_dense_replace=1,
        moe_layer_freq=1,
        routed_scaling_factor=1.0,
        scoring_func="softmax",
        topk_method="greedy",
        n_group=1,
        topk_group=1,
        attention_bias=False,
        tie_word_embeddings=False,
        bos_token_id=1,
        eos_token_id=2,
        image_token_id=50,
        tile_tag="2D",
        global_view_pos="head",
        projector_input_dim=64,
        projector_n_embed=256,
        sam_config=DeepseekOCR2SamConfig(
            image_size=64,
            patch_size=8,
            embed_dim=64,
            depth=2,
            num_heads=4,
            mlp_ratio=2.0,
            out_chans=32,
            window_size=4,
            global_attn_indexes=(1,),
            final_out_chans=64,
        ),
        qwen2_encoder_config=DeepseekOCR2Qwen2EncoderConfig(
            dim=64,
            layers=1,
            heads=4,
            kv_heads=2,
            intermediate_size=128,
            query_1024_tokens=4,
            query_768_tokens=1,
        ),
        quantization=None,
        kv_cache_dtype="float16",
    )
    model = DeepseekOCR2ForCausalLM(tiny_cfg)
    model.set_dtype(mx.float16)
    mx.eval(model.parameters())
    geometry = KVCacheGeometry(
        num_layers=tiny_cfg.num_hidden_layers,
        num_kv_heads=tiny_cfg.num_key_value_heads,
        head_dim=tiny_cfg.head_dim,
        dtype=mx.float16,
    )
    backend = build_native_execution_backend(
        DEFAULT_NATIVE_EXECUTION_BACKEND,
        geometry,
        page_size=16,
        cache_budget_bytes=4 * 1024 * 1024,
        cache_family="kv",
    )
    compat = PrefixCompatibilityFingerprint(
        checkpoint="tiny-deepseek-ocr2",
        architecture_class="DeepseekOCR2ForCausalLM",
        tokenizer_assets_hash="ocr-hash",
        model_dtype="float16",
        kv_dtype="float16",
        quantization="None",
        page_size=16,
    )
    coordinator = NativeCacheCoordinator(
        backend=backend.cache_backend,
        prefix_cache=RadixPrefixCache(
            backend=backend.cache_backend,
            compatibility=compat,
            page_size=16,
            max_entries=32,
            max_bytes=4 * 1024 * 1024,
        ),
    )
    executor = MlxOverlapGenerationExecutor(
        architecture_class="DeepseekOCR2ForCausalLM",
        model=model,
        cache_backend=backend.cache_backend,
        attention_backend=backend.attention_backend,
    )
    scheduler = NativeContinuousScheduler(
        executor,
        coordinator,
        prefill_batch_size=2,
        prefill_step_size=64,
        execution_mode="overlap",
        terminal_token_ids=(2,),
    )
    processor = DeepseekOCR2MultimodalProcessor(
        tmp_path,
        tiny_cfg,
        image_config=DeepseekOCR2ImageConfig(
            base_size=64,
            image_size=32,
            cropping=True,
            min_patches=1,
            max_patches=2,
        ),
    )

    class _OcrFakeTokenizer:
        def __init__(self) -> None:
            self._tokenizer = self

        def apply_chat_template(
            self, messages: list[dict[str, Any]], **_kwargs: Any
        ) -> list[int]:
            return [1, 10, 11, 12]

        def encode(self, text: str, **_kwargs: Any) -> list[int]:
            return [10 + (ord(ch) % 20) for ch in text[:16]]

        def decode(self, tokens: list[int], **_kwargs: Any) -> str:
            return "".join(chr(97 + (t % 26)) for t in tokens)

    tok = _OcrFakeTokenizer()
    runtime = NativeRuntime(
        scheduler,
        model_ref="tiny-deepseek-ocr2",
        prompt_tokenizer=tok,
        decode_target=tok,
        eos_token_ids=(2,),
        multimodal_processor=processor,
        supports_images=True,
    )
    uri_a = _png_data_uri(48, 32, (240, 240, 240))
    uri_b = _png_data_uri(48, 32, (40, 40, 40))
    r1 = _run_request(
        runtime,
        "ocr-1",
        [
            ChatMessage(
                role="user",
                content=(
                    ImageContent(url=uri_a),
                    TextContent(text="<image>\n<|grounding|>Convert to markdown."),
                ),
            )
        ],
        model="tiny-deepseek-ocr2",
    )
    assert r1.modality == "vlm"
    assert r1.image_count == 1
    r2 = _run_request(
        runtime,
        "ocr-2",
        [
            ChatMessage(
                role="user",
                content=(
                    ImageContent(url=uri_b),
                    TextContent(text="<image>\n<|grounding|>Convert to markdown."),
                ),
            )
        ],
        model="tiny-deepseek-ocr2",
    )
    assert (r2.cached_tokens or 0) == 0
    runtime.close()


@_NEEDS_METAL
def test_vision_metal_kernels_match_reference() -> None:
    from mlx_worker.native_mlx.models.qwen3_vl import (
        _apply_vision_rope_ref,
        _rotate_half,
    )
    from mlx_worker.native_mlx.vision.kernels import (
        apply_mrope_3d_interleaved_metal,
        apply_vision_qkv_rope_2d_hsd_metal,
        apply_vision_rope_2d_metal,
        build_varlen_q_blocks,
        sam_relpos_attention_metal,
        varlen_attention_metal,
    )

    mx.random.seed(7)
    seq_len, heads, head_dim = 96, 8, 64
    qkv = mx.random.normal((seq_len, 3 * heads * head_dim)).astype(mx.bfloat16)
    freqs = mx.random.uniform(-2.0, 2.0, (seq_len, head_dim // 2)).astype(mx.float32)
    q_ref = _apply_vision_rope_ref(
        qkv.reshape(seq_len, 3, heads, head_dim)[:, 0], freqs
    )
    k_ref = _apply_vision_rope_ref(
        qkv.reshape(seq_len, 3, heads, head_dim)[:, 1], freqs
    )
    v_ref = qkv.reshape(seq_len, 3, heads, head_dim)[:, 2]

    q_2d, k_2d = apply_vision_rope_2d_metal(
        qkv.reshape(seq_len, 3, heads, head_dim)[:, 0],
        qkv.reshape(seq_len, 3, heads, head_dim)[:, 1],
        freqs,
    )
    q_hsd, k_hsd, v_hsd = apply_vision_qkv_rope_2d_hsd_metal(
        qkv, freqs, heads, head_dim
    )
    mx.eval(q_ref, k_ref, v_ref, q_2d, k_2d, q_hsd, k_hsd, v_hsd)
    assert (
        float(mx.max(mx.abs(q_ref.astype(mx.float32) - q_2d.astype(mx.float32))).item())
        < 0.05
    )
    assert (
        float(mx.max(mx.abs(k_ref.astype(mx.float32) - k_2d.astype(mx.float32))).item())
        < 0.05
    )
    assert (
        float(
            mx.max(
                mx.abs(
                    q_ref.transpose(1, 0, 2).astype(mx.float32)
                    - q_hsd.astype(mx.float32)
                )
            ).item()
        )
        < 0.05
    )
    assert (
        float(
            mx.max(
                mx.abs(
                    v_ref.transpose(1, 0, 2).astype(mx.float32)
                    - v_hsd.astype(mx.float32)
                )
            ).item()
        )
        == 0.0
    )

    cu = mx.array([0, 40, 96], dtype=mx.int32)
    blocks = build_varlen_q_blocks(cu)
    scale = head_dim**-0.5
    for causal in (False, True):
        out_metal = varlen_attention_metal(
            q_hsd,
            k_hsd,
            v_hsd,
            cu,
            scale=scale,
            causal=causal,
            q_blocks=blocks,
            layout="hsd",
        )
        mask_arg = "causal" if causal else None
        p0 = mx.fast.scaled_dot_product_attention(
            q_hsd[None, :, :40, :],
            k_hsd[None, :, :40, :],
            v_hsd[None, :, :40, :],
            scale=scale,
            mask=mask_arg,
        )
        p1 = mx.fast.scaled_dot_product_attention(
            q_hsd[None, :, 40:, :],
            k_hsd[None, :, 40:, :],
            v_hsd[None, :, 40:, :],
            scale=scale,
            mask=mask_arg,
        )
        ref_varlen = mx.concatenate([p0, p1], axis=2)[0].transpose(1, 0, 2)
        mx.eval(out_metal, ref_varlen)
        assert (
            float(
                mx.max(
                    mx.abs(out_metal.astype(mx.float32) - ref_varlen.astype(mx.float32))
                ).item()
            )
            < 0.05
        )

    qm = mx.random.normal((1, 8, 48, 64)).astype(mx.bfloat16)
    km = mx.random.normal((1, 2, 48, 64)).astype(mx.bfloat16)
    pos3 = mx.random.randint(0, 64, (3, 1, 48)).astype(mx.int32)
    inv_freq = (
        1.0 / (10_000.0 ** (mx.arange(0, 64, 2, dtype=mx.float32) / 64))
    ).astype(mx.float32)
    selector = mx.array([i % 3 for i in range(32)], dtype=mx.int32)
    chosen = (
        mx.take(pos3, selector, axis=0).transpose(1, 2, 0).astype(mx.float32) * inv_freq
    )
    emb = mx.concatenate([chosen, chosen], axis=-1)
    cos_b = mx.cos(emb).astype(qm.dtype)[:, None, :, :]
    sin_b = mx.sin(emb).astype(qm.dtype)[:, None, :, :]
    rq = ((qm * cos_b) + (_rotate_half(qm) * sin_b)).astype(qm.dtype)
    rk = ((km * cos_b) + (_rotate_half(km) * sin_b)).astype(km.dtype)
    mq, mk = apply_mrope_3d_interleaved_metal(qm, km, pos3, inv_freq, selector)
    mx.eval(rq, rk, mq, mk)
    assert (
        float(mx.max(mx.abs(rq.astype(mx.float32) - mq.astype(mx.float32))).item())
        < 0.05
    )
    assert (
        float(mx.max(mx.abs(rk.astype(mx.float32) - mk.astype(mx.float32))).item())
        < 0.05
    )

    for h, w in ((14, 14), (16, 16)):
        s = h * w
        bh = 6
        sq = mx.random.normal((bh, s, 64)).astype(mx.bfloat16)
        sk = mx.random.normal((bh, s, 64)).astype(mx.bfloat16)
        sv = mx.random.normal((bh, s, 64)).astype(mx.bfloat16)
        rh = mx.random.normal((bh, s, h)).astype(mx.bfloat16) * 0.1
        rw = mx.random.normal((bh, s, w)).astype(mx.bfloat16) * 0.1
        bias = (rh.reshape(1, bh, s, h, 1) + rw.reshape(1, bh, s, 1, w)).reshape(
            1, bh, s, s
        )
        ref_sam = mx.fast.scaled_dot_product_attention(
            sq[None], sk[None], sv[None], scale=scale, mask=bias
        )[0]
        met_sam = sam_relpos_attention_metal(
            sq, sk, sv, rh, rw, height=h, width=w, scale=scale, bk=16
        )
        mx.eval(ref_sam, met_sam)
        assert (
            float(
                mx.max(
                    mx.abs(ref_sam.astype(mx.float32) - met_sam.astype(mx.float32))
                ).item()
            )
            < 0.05
        )


@_NEEDS_METAL
def test_bicubic_pil_exact_metal_zero_pixel_error() -> None:
    import numpy as np

    from mlx_worker.native_mlx.models.deepseek_ocr2 import (
        DeepseekOCR2ImageConfig,
        preprocess_deepseek_ocr2_images,
    )
    from mlx_worker.native_mlx.vision.metal_preprocess import (
        pil_exact_bicubic_resize_metal,
        preprocess_qwen3_vl_metal,
    )
    from mlx_worker.native_mlx.vision.preprocess import (
        DecodedImage,
        _pil_preprocess_qwen3_vl_single,
    )

    rng = np.random.default_rng(123)
    for (src_w, src_h), (dst_w, dst_h) in (
        ((333, 211), (192, 128)),
        ((96, 64), (192, 128)),
        ((160, 160), (160, 160)),
    ):
        arr = rng.integers(0, 256, (src_h, src_w, 3), dtype=np.uint8)
        pil_img = Image.fromarray(arr, mode="RGB")
        pil_u8 = np.asarray(
            pil_img.resize((dst_w, dst_h), resample=Image.Resampling.BICUBIC),
            dtype=np.uint8,
        )
        met_u8 = np.array(pil_exact_bicubic_resize_metal(mx.array(arr), dst_h, dst_w))
        assert np.array_equal(pil_u8, met_u8)

        qcfg = Qwen3VLImageConfig(patch_size=16, temporal_patch_size=2, merge_size=2)
        p_pil = _pil_preprocess_qwen3_vl_single(pil_img, dst_h, dst_w, qcfg)
        p_met = preprocess_qwen3_vl_metal(pil_img, dst_h, dst_w, qcfg)
        mx.eval(p_pil, p_met)
        assert float(mx.max(mx.abs(p_pil - p_met)).item()) < 1e-6

    ocr_arr = rng.integers(0, 256, (180, 120, 3), dtype=np.uint8)
    ocr_img = Image.fromarray(ocr_arr, mode="RGB")
    decoded = [DecodedImage(image=ocr_img, sha256="abc", width=120, height=180)]
    ocfg = DeepseekOCR2ImageConfig(
        base_size=128, image_size=64, cropping=True, min_patches=1, max_patches=4
    )
    e_pil, *_ = preprocess_deepseek_ocr2_images(decoded, ocfg, use_metal_resize=False)
    e_met, *_ = preprocess_deepseek_ocr2_images(decoded, ocfg, use_metal_resize=True)
    mx.eval(e_pil[0].global_image, e_met[0].global_image)
    assert mx.array_equal(e_pil[0].global_image, e_met[0].global_image)
    assert e_pil[0].local_patches is not None and e_met[0].local_patches is not None
    mx.eval(e_pil[0].local_patches, e_met[0].local_patches)
    assert mx.array_equal(e_pil[0].local_patches, e_met[0].local_patches)


@_NEEDS_METAL
def test_vision_feature_cache_lru_and_cross_prompt_reuse(tmp_path: Path) -> None:
    from mlx_worker.native_mlx.vision.vision_cache import VisionFeatureCache

    vcache = VisionFeatureCache(max_bytes=128)
    a = mx.zeros((16,), dtype=mx.float32)
    b = mx.ones((16,), dtype=mx.float32)
    c = mx.full((16,), 2.0, dtype=mx.float32)
    mx.eval(a, b, c)
    vcache.put(("img-a", (1, 4, 4)), (a, ()))
    vcache.put(("img-b", (1, 4, 4)), (b, ()))
    assert len(vcache) == 2
    assert vcache.get(("img-a", (1, 4, 4))) is not None
    vcache.put(("img-c", (1, 4, 4)), (c, ()))
    assert vcache.get(("img-b", (1, 4, 4))) is None
    assert vcache.get(("img-a", (1, 4, 4))) is not None
    assert vcache.get(("img-c", (1, 4, 4))) is not None
    vcache.clear()
    assert len(vcache) == 0
    assert vcache.bytes_used == 0

    runtime, model = _build_tiny_vlm_runtime(tmp_path, execution_mode="overlap")
    model._vision_cache = VisionFeatureCache(max_bytes=16 * 1024 * 1024)
    uri = _png_data_uri(32, 32, (80, 140, 220))

    tower_calls = 0
    orig_tower = model.vision_tower.__call__

    def counted_tower(*args, **kwargs):
        nonlocal tower_calls
        tower_calls += 1
        return orig_tower(*args, **kwargs)

    model.vision_tower.__class__ = type(
        "CountedVisionTower",
        (model.vision_tower.__class__,),
        {"__call__": lambda self, *a, **kw: counted_tower(*a, **kw)},
    )

    _run_request(
        runtime,
        "sys-a",
        [
            ChatMessage(role="system", content="system prompt alpha"),
            ChatMessage(
                role="user",
                content=(ImageContent(url=uri), TextContent(text="inspect image")),
            ),
        ],
    )
    assert tower_calls == 1
    assert model._vision_cache.misses == 1

    _run_request(
        runtime,
        "sys-b",
        [
            ChatMessage(role="system", content="different system prompt beta"),
            ChatMessage(
                role="user",
                content=(ImageContent(url=uri), TextContent(text="inspect image")),
            ),
        ],
    )
    assert tower_calls == 1
    assert model._vision_cache.hits >= 1

    runtime.benchmark_reset(clear_cache=True, reset_counters=True)
    assert len(model._vision_cache) == 0
    runtime.close()


@_NEEDS_METAL
def test_mixed_roofline_scheduler_paces_multimodal_against_active_decode(
    tmp_path: Path,
) -> None:
    runtime, _ = _build_tiny_vlm_runtime(tmp_path, execution_mode="serial")
    uri = _png_data_uri(32, 32, (120, 60, 200))

    text_req = ChatCompletionRequest(
        request_id="decode-stream",
        model="tiny-qwen3-vl",
        messages=[ChatMessage(role="user", content="stream text tokens steadily")],
        max_tokens=8,
        temperature=0.0,
        top_p=1.0,
        max_prompt_tokens=512,
        max_completion_tokens=64,
        max_total_tokens_per_request=512,
        stream=True,
    )
    runtime.submit(text_req)
    first_decode_seen = False
    while not first_decode_seen:
        for ev in runtime.tick():
            if ev.kind == "delta" and ev.payload.request_id == "decode-stream":
                first_decode_seen = True

    mm_req = ChatCompletionRequest(
        request_id="vision-arrive",
        model="tiny-qwen3-vl",
        messages=[
            ChatMessage(
                role="user",
                content=(ImageContent(url=uri), TextContent(text="describe screen")),
            )
        ],
        max_tokens=3,
        temperature=0.0,
        top_p=1.0,
        max_prompt_tokens=512,
        max_completion_tokens=64,
        max_total_tokens_per_request=512,
        stream=True,
    )
    runtime.submit(mm_req)

    decode_tokens_before_mm_first_token = 0
    mm_started = False
    completed: set[str] = set()
    while not runtime.idle():
        for ev in runtime.tick():
            if ev.kind == "delta":
                if ev.payload.request_id == "vision-arrive":
                    mm_started = True
                elif ev.payload.request_id == "decode-stream" and not mm_started:
                    decode_tokens_before_mm_first_token += 1
            elif ev.kind == "response":
                completed.add(ev.payload.request_id)

    assert completed == {"decode-stream", "vision-arrive"}
    assert decode_tokens_before_mm_first_token >= 3
    runtime.close()
