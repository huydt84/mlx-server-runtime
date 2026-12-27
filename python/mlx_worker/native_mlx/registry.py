"""Architecture registry for native MLX startup."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, cached_property
from pathlib import Path
from typing import Any

import mlx.core as mx

from .cache import KVCacheGeometry
from .interfaces import NativeModel
from .mapping import (
    WeightIndex,
    WeightMappingAdapter,
    WeightMappingPlan,
    load_mapped_weights,
    load_weight_index,
)
from .speculative import DrafterCheckpoint


@dataclass(frozen=True)
class CompatibilityProbe:
    """Named compatibility probe for one architecture class."""

    name: str
    model_ref: str
    expected_category: str
    expected_stage: str


@dataclass(frozen=True)
class StepMemory:
    """Measured memory of a family's steps beside its weights and KV.

    Attributes:
        base_bytes: Activations of a step of few tokens.
        bytes_per_token: Further activations per prefill token.
        buffer_cache_bytes: Freed buffers worth keeping for reuse.
    """

    base_bytes: int
    bytes_per_token: int
    buffer_cache_bytes: int


@dataclass(frozen=True)
class ArchitectureSpec:
    """Lazy architecture metadata selected during native bootstrap.

    The registry is imported by every native worker, while a model module is
    needed by only the selected worker.  Keeping the import target in the
    manifest prevents adding another family from adding model imports to the
    request process or to an unrelated family's execution path.
    """

    architecture_class: str
    known_good_checkpoint: str
    compatibility_probes: tuple[CompatibilityProbe, ...]
    module_name: str
    parse_config_name: str
    weight_adapter_name: str
    model_factory_name: str
    cache_geometry_factory: Callable[[Any], KVCacheGeometry]
    supports_prefix_cache: bool = True
    cache_family: str = "kv"
    weight_index_loader_name: str | None = None
    """Loader in the model module for checkpoints without safetensors indexes."""
    weight_loader_name: str | None = None
    """Loader in the model module when weights require custom residency or SSD stores."""
    drafter_module_name: str | None = None
    """Module whose ``load_drafter`` opens the family's drafter checkpoints."""
    config_loader_name: str | None = None
    """Loader in the model module when ``config.json`` is not the full config."""
    step_memory: StepMemory | None = None
    """Replaces the estimate of activation memory where it does not fit."""
    shares_idle_prefill: bool = False
    """Whether prompts split a full prefill step while no request decodes."""
    rereads_prompt_when_prefilling: bool = False
    """Whether every prefill step pays again for all cached prompt tokens.

    Such a family prefills one prompt at a time in longer steps.
    """
    supports_images: bool = False
    """Whether this chat architecture natively accepts multimodal image inputs."""
    multimodal_processor_factory_name: str | None = None
    """Factory in the model module building the multimodal request processor."""

    def load_config(self, model_path: Path, payload: dict[str, Any]) -> dict[str, Any]:
        """Return the family's full raw configuration.

        Args:
            model_path: Local checkpoint directory.
            payload: Parsed ``config.json``.

        Raises:
            ValueError: If the checkpoint's own configuration is unreadable.
        """

        if self.config_loader_name is None:
            return payload
        loader = getattr(_load_module(self.module_name), self.config_loader_name)
        return loader(model_path)

    @cached_property
    def resolve(self) -> ArchitectureExecutionPlan:
        """Freeze selected family callables once during bootstrap."""

        module = _load_module(self.module_name)
        return ArchitectureExecutionPlan(
            architecture_class=self.architecture_class,
            parse_config=getattr(module, self.parse_config_name),
            create_weight_adapter=getattr(module, self.weight_adapter_name),
            create_model=getattr(module, self.model_factory_name),
            cache_geometry=self.cache_geometry_factory,
            supports_prefix_cache=self.supports_prefix_cache,
            cache_family=self.cache_family,
            load_weight_index=(
                load_weight_index
                if self.weight_index_loader_name is None
                else getattr(module, self.weight_index_loader_name)
            ),
            load_weights=(
                load_mapped_weights
                if self.weight_loader_name is None
                else getattr(module, self.weight_loader_name)
            ),
            supports_images=self.supports_images,
            create_multimodal_processor=(
                None
                if self.multimodal_processor_factory_name is None
                else getattr(module, self.multimodal_processor_factory_name)
            ),
        )

    def load_drafter(self, drafter_path: Path, model_path: Path) -> DrafterCheckpoint:
        """Open a drafter checkpoint for this family.

        Args:
            drafter_path: Local drafter checkpoint directory.
            model_path: Local directory of the served checkpoint.

        Raises:
            ValueError: If the family has no drafter or cannot use this one.
        """

        if self.drafter_module_name is None:
            raise ValueError(
                f"native-mlx has no speculative decoding for {self.architecture_class}"
            )
        module = _load_module(self.drafter_module_name)
        return module.load_drafter(drafter_path, model_path)

    @property
    def parse_config(self) -> Callable[[dict[str, Any]], Any]:
        """Load the selected family's config parser during startup only."""

        return self.resolve.parse_config

    def create_weight_adapter(self) -> WeightMappingAdapter:
        """Construct the selected family's weight adapter during startup."""

        return self.resolve.create_weight_adapter()

    def create_model(self, config: Any, weights: list[tuple[str, Any]]) -> NativeModel:
        """Construct the selected family's model during startup."""

        return self.resolve.create_model(config, weights)

    def cache_geometry(self, config: Any) -> KVCacheGeometry:
        """Return the startup-frozen cache geometry for this family."""

        return self.resolve.cache_geometry(config)


@dataclass(frozen=True)
class ArchitectureExecutionPlan:
    """Concrete startup plan used after registry selection."""

    architecture_class: str
    parse_config: Callable[[dict[str, Any]], Any]
    create_weight_adapter: Callable[[], WeightMappingAdapter]
    create_model: Callable[[Any, list[tuple[str, Any]]], NativeModel]
    cache_geometry: Callable[[Any], KVCacheGeometry]
    supports_prefix_cache: bool
    cache_family: str
    load_weight_index: Callable[[Path], WeightIndex] = load_weight_index
    load_weights: Callable[[WeightIndex, WeightMappingPlan], list[tuple[str, Any]]] = (
        load_mapped_weights
    )
    supports_images: bool = False
    create_multimodal_processor: Callable[..., Any] | None = None


_MIB = 1024 * 1024
_KV_DTYPES = {"float16": mx.float16, "bfloat16": mx.bfloat16, "float32": mx.float32}


@cache
def _load_module(module_name: str) -> Any:
    """Import one model module once, after architecture selection."""

    return importlib.import_module(module_name, __package__)


def _inkling2_cache_geometry(config: Any) -> KVCacheGeometry:
    return KVCacheGeometry(
        num_layers=int(config.num_visits),
        num_kv_heads=int(config.num_key_value_heads),
        head_dim=int(config.head_dim),
        dtype=_KV_DTYPES[config.kv_cache_dtype],
        window_layer_indices=tuple(config.window_visits),
        window_size=int(config.window_size),
    )


_INKLING2_STEP_MEMORY = StepMemory(
    base_bytes=1024 * _MIB,
    bytes_per_token=_MIB // 2,
    buffer_cache_bytes=256 * _MIB,
)

_REGISTRY: dict[str, ArchitectureSpec] = {
    "Qwen2ForCausalLM": ArchitectureSpec(
        architecture_class="Qwen2ForCausalLM",
        known_good_checkpoint="mlx-community/Qwen2.5-7B-Instruct-4bit",
        compatibility_probes=(
            CompatibilityProbe(
                name="unsupported-llama-class",
                model_ref="local-probe/LlamaForCausalLM",
                expected_category="unsupported_class",
                expected_stage="architecture_detection",
            ),
            CompatibilityProbe(
                name="missing-tokenizer-assets",
                model_ref="local-probe/Qwen2ForCausalLM-missing-tokenizer",
                expected_category="malformed_checkpoint",
                expected_stage="prompt_tokenizer_readiness",
            ),
        ),
        module_name=".models.qwen2",
        parse_config_name="parse_qwen2_config",
        weight_adapter_name="Qwen2WeightAdapter",
        model_factory_name="build_qwen2_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.hidden_size // config.num_attention_heads),
            dtype=(mx.bfloat16 if config.kv_cache_dtype == "bfloat16" else mx.float16),
        ),
    ),
    "Qwen3ForCausalLM": ArchitectureSpec(
        architecture_class="Qwen3ForCausalLM",
        known_good_checkpoint="mlx-community/Qwen3-4B-Instruct-2507-4bit",
        compatibility_probes=(),
        module_name=".models.qwen3",
        parse_config_name="parse_qwen3_config",
        weight_adapter_name="Qwen3WeightAdapter",
        model_factory_name="build_qwen3_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.head_dim),
            dtype=(mx.bfloat16 if config.kv_cache_dtype == "bfloat16" else mx.float16),
        ),
    ),
    "Qwen3VLForConditionalGeneration": ArchitectureSpec(
        architecture_class="Qwen3VLForConditionalGeneration",
        known_good_checkpoint="mlx-community/Qwen3-VL-4B-Instruct-4bit",
        compatibility_probes=(),
        module_name=".models.qwen3_vl",
        parse_config_name="parse_qwen3_vl_config",
        weight_adapter_name="Qwen3VLWeightAdapter",
        model_factory_name="build_qwen3_vl_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.head_dim),
            dtype=_KV_DTYPES[config.kv_cache_dtype],
        ),
        supports_prefix_cache=True,
        supports_images=True,
        multimodal_processor_factory_name="create_qwen3_vl_processor",
    ),
    "DeepseekOCR2ForCausalLM": ArchitectureSpec(
        architecture_class="DeepseekOCR2ForCausalLM",
        known_good_checkpoint="mlx-community/DeepSeek-OCR-2-4bit",
        compatibility_probes=(),
        module_name=".models.deepseek_ocr2",
        parse_config_name="parse_deepseek_ocr2_config",
        weight_adapter_name="DeepseekOCR2WeightAdapter",
        model_factory_name="build_deepseek_ocr2_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.head_dim),
            dtype=_KV_DTYPES[config.kv_cache_dtype],
        ),
        supports_prefix_cache=True,
        supports_images=True,
        multimodal_processor_factory_name="create_deepseek_ocr2_processor",
    ),
    "DeepseekV2ForCausalLM": ArchitectureSpec(
        architecture_class="DeepseekV2ForCausalLM",
        known_good_checkpoint="mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx",
        compatibility_probes=(),
        module_name=".models.deepseek_v2_mla",
        parse_config_name="parse_deepseek_v2_config",
        weight_adapter_name="DeepseekV2WeightAdapter",
        model_factory_name="build_deepseek_v2_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=1,
            head_dim=int(config.latent_dim),
            dtype=_KV_DTYPES[config.kv_cache_dtype],
        ),
        supports_prefix_cache=True,
        cache_family="mla",
        rereads_prompt_when_prefilling=True,
        config_loader_name="load_deepseek_v2_config",
    ),
    "DeepseekV3ForCausalLM": ArchitectureSpec(
        architecture_class="DeepseekV3ForCausalLM",
        known_good_checkpoint="mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx",
        compatibility_probes=(),
        module_name=".models.deepseek_v2_mla",
        parse_config_name="parse_deepseek_v2_config",
        weight_adapter_name="DeepseekV2WeightAdapter",
        model_factory_name="build_deepseek_v2_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=1,
            head_dim=int(config.latent_dim),
            dtype=_KV_DTYPES[config.kv_cache_dtype],
        ),
        supports_prefix_cache=True,
        cache_family="mla",
        rereads_prompt_when_prefilling=True,
        config_loader_name="load_deepseek_v2_config",
    ),
    "Gemma3ForCausalLM": ArchitectureSpec(
        architecture_class="Gemma3ForCausalLM",
        known_good_checkpoint="mlx-community/gemma-3-270m-it-qat-8bit",
        compatibility_probes=(),
        module_name=".models.gemma3",
        parse_config_name="parse_gemma3_config",
        weight_adapter_name="Gemma3WeightAdapter",
        model_factory_name="build_gemma3_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.head_dim),
            dtype=(mx.bfloat16 if config.kv_cache_dtype == "bfloat16" else mx.float16),
        ),
    ),
    "Lfm2MoeForCausalLM": ArchitectureSpec(
        architecture_class="Lfm2MoeForCausalLM",
        known_good_checkpoint="mlx-community/LFM2.5-8B-A1B-MLX-4bit",
        compatibility_probes=(),
        module_name=".models.lfm2",
        parse_config_name="parse_lfm2_config",
        weight_adapter_name="Lfm2WeightAdapter",
        model_factory_name="build_lfm2_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.hidden_size // config.num_attention_heads),
            dtype=(mx.bfloat16 if config.kv_cache_dtype == "bfloat16" else mx.float16),
        ),
        supports_prefix_cache=False,
        cache_family="hybrid",
        weight_index_loader_name="load_qwen3_5_weight_index",
        weight_loader_name="load_qwen3_5_weights",
    ),
    "Qwen3_5ForConditionalGeneration": ArchitectureSpec(
        architecture_class="Qwen3_5ForConditionalGeneration",
        known_good_checkpoint="prism-ml/Bonsai-27B-mlx-1bit",
        compatibility_probes=(),
        module_name=".models.qwen3_5",
        parse_config_name="parse_qwen3_5_config",
        weight_adapter_name="Qwen3_5WeightAdapter",
        model_factory_name="build_qwen3_5_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.head_dim),
            dtype=_KV_DTYPES[config.kv_cache_dtype],
            kv_layer_indices=tuple(config.full_attention_layers),
        ),
        supports_prefix_cache=False,
        cache_family="hybrid",
        weight_index_loader_name="load_qwen3_5_weight_index",
        weight_loader_name="load_qwen3_5_weights",
    ),
    "Inkling2LoopForConditionalGeneration": ArchitectureSpec(
        architecture_class="Inkling2LoopForConditionalGeneration",
        known_good_checkpoint=("shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB"),
        compatibility_probes=(),
        module_name=".models.inkling2",
        parse_config_name="parse_inkling2_config",
        weight_adapter_name="Inkling2PackAdapter",
        model_factory_name="build_inkling2_model",
        cache_geometry_factory=_inkling2_cache_geometry,
        supports_prefix_cache=False,
        cache_family="windowed",
        weight_index_loader_name="load_packed_weight_index",
        drafter_module_name=".models.inkling2_drafter",
        step_memory=_INKLING2_STEP_MEMORY,
        shares_idle_prefill=True,
    ),
    "Neutrino2": ArchitectureSpec(
        architecture_class="Neutrino2",
        known_good_checkpoint="FermionResearch/Neutrino-2",
        compatibility_probes=(),
        module_name=".models.neutrino2",
        parse_config_name="parse_inkling2_config",
        weight_adapter_name="Neutrino2WeightAdapter",
        model_factory_name="build_neutrino2_model",
        cache_geometry_factory=_inkling2_cache_geometry,
        supports_prefix_cache=False,
        cache_family="windowed",
        weight_index_loader_name="load_neutrino2_weight_index",
        weight_loader_name="load_neutrino2_weights",
        drafter_module_name=".models.neutrino2_drafter",
        config_loader_name="load_neutrino2_config",
        step_memory=_INKLING2_STEP_MEMORY,
        shares_idle_prefill=True,
    ),
    "Qwen4MoeForConditionalGeneration": ArchitectureSpec(
        architecture_class="Qwen4MoeForConditionalGeneration",
        known_good_checkpoint="unsloth/Qwen4-35B-A3B-MLX-4bit",
        compatibility_probes=(),
        module_name=".models.qwen4",
        parse_config_name="parse_qwen4_config",
        weight_adapter_name="Qwen4WeightAdapter",
        model_factory_name="build_qwen4_model",
        cache_geometry_factory=lambda config: KVCacheGeometry(
            num_layers=int(config.num_hidden_layers),
            num_kv_heads=int(config.num_key_value_heads),
            head_dim=int(config.head_dim),
            dtype=_KV_DTYPES[config.kv_cache_dtype],
            kv_layer_indices=tuple(config.full_attention_layers),
        ),
        supports_prefix_cache=False,
        cache_family="qwen4",
        weight_index_loader_name="load_qwen4_weight_index",
        weight_loader_name="load_qwen4_weights",
        step_memory=StepMemory(
            base_bytes=768 * _MIB,
            bytes_per_token=_MIB // 2,
            buffer_cache_bytes=256 * _MIB,
        ),
    ),
}

_MODEL_TYPE_ARCHITECTURES: dict[str, str] = {
    "prism_hadamard_qwen35": "Qwen3_5ForConditionalGeneration",
    "gguf_qwen35": "Qwen3_5ForConditionalGeneration",
    "deepseekocr_2": "DeepseekOCR2ForCausalLM",
    "deepseek_v2": "DeepseekV2ForCausalLM",
    "deepseek_v3": "DeepseekV3ForCausalLM",
}


def get_architecture_spec(architecture_class: str) -> ArchitectureSpec | None:
    """Return the registered architecture specification."""

    return _REGISTRY.get(architecture_class)


def architecture_for_model_type(model_type: object) -> str | None:
    """Return the architecture class implementing an architecture-less model type."""

    return (
        _MODEL_TYPE_ARCHITECTURES.get(model_type)
        if isinstance(model_type, str)
        else None
    )


def qwen2_spec() -> ArchitectureSpec:
    """Return the Qwen2 specification."""

    return _REGISTRY["Qwen2ForCausalLM"]


__all__ = [
    "ArchitectureSpec",
    "CompatibilityProbe",
    "architecture_for_model_type",
    "get_architecture_spec",
    "qwen2_spec",
]
