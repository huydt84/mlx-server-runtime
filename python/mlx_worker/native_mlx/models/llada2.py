"""LLaDA2 mixture-of-experts block-diffusion language model."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
from mlx import nn

from ..activations import swiglu
from ..grouped_experts import grouped_expert_glu, supports_grouped_experts
from ..interfaces import ForwardBatch, LayerAttentionContext, select_logits_positions
from ..mapping import (
    WeightIndex,
    WeightMappingBug,
    WeightMappingEntry,
    WeightMappingPlan,
)
from .lfm2 import SwitchGLU

DEFAULT_MASK_TOKEN_ID = 156895


@dataclass(frozen=True)
class LLaDA2ModelConfig:
    """LLaDA2 fields required by the native MLX graph."""

    architecture_class: str
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rotary_dim: int
    rope_theta: float
    rms_norm_eps: float
    num_experts: int
    num_shared_experts: int
    num_experts_per_tok: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    norm_topk_prob: bool
    first_k_dense_replace: int
    max_position_embeddings: int
    mask_token_id: int
    quantization: dict[str, Any] | None
    tie_word_embeddings: bool = False
    kv_cache_dtype: str = "bfloat16"

    def is_moe_layer(self, layer_index: int) -> bool:
        """Return whether ``layer_index`` routes tokens to experts."""

        return self.num_experts > 0 and layer_index >= self.first_k_dense_replace


def parse_llada2_config(payload: dict[str, Any]) -> LLaDA2ModelConfig:
    """Validate and parse a LLaDA2 ``config.json`` payload."""

    required = (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "moe_intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "num_experts",
        "num_experts_per_tok",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(
            f"LLaDA2 config.json missing required fields: {', '.join(missing)}"
        )
    unsupported = {
        "rope_scaling": payload.get("rope_scaling") is not None,
        "use_qkv_bias": bool(payload.get("use_qkv_bias", False)),
        "use_bias": bool(payload.get("use_bias", False)),
        "use_sliding_window": bool(payload.get("use_sliding_window", False)),
        "use_qk_norm": not payload.get("use_qk_norm", True),
        "score_function": payload.get("score_function", "sigmoid") != "sigmoid",
    }
    rejected = [name for name, present in unsupported.items() if present]
    if rejected:
        raise ValueError(f"unsupported LLaDA2 config values: {', '.join(rejected)}")
    hidden_size = int(payload["hidden_size"])
    heads = int(payload["num_attention_heads"])
    head_dim = int(payload.get("head_dim") or hidden_size // heads)
    rotary_dim = int(
        payload.get("rotary_dim")
        or head_dim * float(payload.get("partial_rotary_factor", 0.5))
    )
    dtype = str(payload.get("dtype") or payload.get("torch_dtype") or "bfloat16")
    quantization = payload.get("quantization")
    return LLaDA2ModelConfig(
        architecture_class="LLaDA2MoeModelLM",
        model_type=str(payload.get("model_type", "llada2_moe")),
        vocab_size=int(payload["vocab_size"]),
        hidden_size=hidden_size,
        intermediate_size=int(payload["intermediate_size"]),
        moe_intermediate_size=int(payload["moe_intermediate_size"]),
        num_hidden_layers=int(payload["num_hidden_layers"]),
        num_attention_heads=heads,
        num_key_value_heads=int(payload["num_key_value_heads"]),
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        rope_theta=float(payload.get("rope_theta", 600000)),
        rms_norm_eps=float(payload.get("rms_norm_eps", 1e-6)),
        num_experts=int(payload["num_experts"]),
        num_shared_experts=int(payload.get("num_shared_experts") or 0),
        num_experts_per_tok=int(payload["num_experts_per_tok"]),
        n_group=int(payload.get("n_group", 1)),
        topk_group=int(payload.get("topk_group", 1)),
        routed_scaling_factor=float(payload.get("routed_scaling_factor", 1.0)),
        norm_topk_prob=bool(payload.get("norm_topk_prob", True)),
        first_k_dense_replace=int(payload.get("first_k_dense_replace", 0)),
        max_position_embeddings=int(payload.get("max_position_embeddings", 32768)),
        mask_token_id=int(payload.get("mask_token_id", DEFAULT_MASK_TOKEN_ID)),
        quantization=dict(quantization) if isinstance(quantization, dict) else None,
        tie_word_embeddings=bool(payload.get("tie_word_embeddings", False)),
        kv_cache_dtype=dtype if dtype in {"float16", "bfloat16"} else "bfloat16",
    )


class LLaDA2Attention(nn.Module):
    """Grouped-query attention with a fused QKV projection and partial RoPE."""

    def __init__(self, config: LLaDA2ModelConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.scale = self.head_dim**-0.5
        self.query_key_value = nn.Linear(
            config.hidden_size,
            (self.num_heads + 2 * self.num_kv_heads) * self.head_dim,
            bias=False,
        )
        self.query_layernorm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.key_layernorm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.dense = nn.Linear(
            self.num_heads * self.head_dim, config.hidden_size, bias=False
        )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        attention_context: LayerAttentionContext,
        attention_mask: str | None = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape
        projected = self.query_key_value(x).reshape(
            batch_size, seq_len, self.num_heads + 2 * self.num_kv_heads, self.head_dim
        )
        queries, keys, values = mx.split(
            projected,
            [self.num_heads, self.num_heads + self.num_kv_heads],
            axis=2,
        )
        offsets = positions[:, 0]
        output = attention_context.append_and_attend(
            self._rotate(self.query_layernorm(queries).transpose(0, 2, 1, 3), offsets),
            self._rotate(self.key_layernorm(keys).transpose(0, 2, 1, 3), offsets),
            values.transpose(0, 2, 1, 3),
            scale=self.scale,
            mask=attention_mask,
        )
        return self.dense(output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1))

    def _rotate(self, x: mx.array, offsets: mx.array) -> mx.array:
        rotated = mx.fast.rope(
            x[..., : self.rotary_dim],
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offsets,
        )
        return mx.concatenate([rotated, x[..., self.rotary_dim :]], axis=-1)


class LLaDA2MLP(nn.Module):
    """SwiGLU block used by dense layers and by the shared expert."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class LLaDA2Gate(nn.Module):
    """Sigmoid router that keeps the best expert groups before the top experts."""

    def __init__(self, config: LLaDA2ModelConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.routed_scaling_factor = config.routed_scaling_factor
        self.norm_topk_prob = config.norm_topk_prob
        self.weight = mx.zeros((config.num_experts, config.hidden_size))
        self.expert_bias = mx.zeros((config.num_experts,))

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        scores = mx.sigmoid(x.astype(mx.float32) @ self.weight.T.astype(mx.float32))
        ranking = self._drop_weak_groups(scores + self.expert_bias)
        experts = mx.argpartition(-ranking, kth=self.top_k - 1, axis=-1)[
            ..., : self.top_k
        ]
        weights = mx.take_along_axis(scores, experts, axis=-1)
        if self.norm_topk_prob:
            weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
        return experts, (weights * self.routed_scaling_factor).astype(x.dtype)

    def _drop_weak_groups(self, ranking: mx.array) -> mx.array:
        dropped = self.n_group - self.topk_group
        if dropped <= 0:
            return ranking
        grouped = ranking.reshape(*ranking.shape[:-1], self.n_group, -1)
        group_scores = mx.topk(grouped, 2, axis=-1).sum(axis=-1, keepdims=True)
        weakest = mx.argpartition(group_scores, kth=dropped - 1, axis=-2)[
            ..., :dropped, :
        ]
        grouped = mx.put_along_axis(
            grouped, weakest, mx.array(-mx.inf, grouped.dtype), axis=-2
        )
        return grouped.reshape(ranking.shape)


class LLaDA2MoE(nn.Module):
    """Routed experts plus a shared expert."""

    def __init__(self, config: LLaDA2ModelConfig) -> None:
        super().__init__()
        self.gate = LLaDA2Gate(config)
        self.switch_mlp = SwitchGLU(
            config.hidden_size, config.moe_intermediate_size, config.num_experts
        )
        self.shared_experts: LLaDA2MLP | None = None
        if config.num_shared_experts > 0:
            self.shared_experts = LLaDA2MLP(
                config.hidden_size,
                config.moe_intermediate_size * config.num_shared_experts,
            )

    def __call__(self, x: mx.array) -> mx.array:
        experts, weights = self.gate(x)
        output = (self._run_experts(x, experts) * weights[..., None]).sum(axis=-2)
        if self.shared_experts is not None:
            output = output + self.shared_experts(x)
        return output

    def _run_experts(self, x: mx.array, experts: mx.array) -> mx.array:
        if supports_grouped_experts(self.switch_mlp, x.dtype, experts.size):
            return grouped_expert_glu(self.switch_mlp, x, experts)
        return self.switch_mlp(x, experts)


class LLaDA2DecoderLayer(nn.Module):
    """Single LLaDA2 transformer block."""

    def __init__(self, config: LLaDA2ModelConfig, layer_index: int) -> None:
        super().__init__()
        self.attention = LLaDA2Attention(config)
        self.mlp: LLaDA2MoE | LLaDA2MLP = (
            LLaDA2MoE(config)
            if config.is_moe_layer(layer_index)
            else LLaDA2MLP(config.hidden_size, config.intermediate_size)
        )
        self.input_layernorm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        attention_context: LayerAttentionContext,
        attention_mask: str | None = None,
    ) -> mx.array:
        x = x + self.attention(
            self.input_layernorm(x), positions, attention_context, attention_mask
        )
        return x + self.mlp(self.post_attention_layernorm(x))


class LLaDA2InnerModel(nn.Module):
    """LLaDA2 backbone matching the checkpoint parameter hierarchy."""

    def __init__(self, config: LLaDA2ModelConfig) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            LLaDA2DecoderLayer(config, index)
            for index in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class LLaDA2MoeModelLM(nn.Module):
    """Native MLX LLaDA2 model that scores every token of a block."""

    def __init__(self, config: LLaDA2ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model = LLaDA2InnerModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def num_layers(self) -> int:
        return self.config.num_hidden_layers

    @property
    def layers(self) -> list[LLaDA2DecoderLayer]:
        return self.model.layers

    def hidden_states(
        self,
        token_ids: mx.array,
        positions: mx.array,
        forward_batch: ForwardBatch,
    ) -> mx.array:
        """Run the backbone and return states before the output projection."""

        if len(forward_batch.layer_attention) != self.num_layers:
            raise ValueError("forward_batch layer_attention count does not match model")
        hidden = self.model.word_embeddings(token_ids)
        for layer, attention_context in zip(
            self.model.layers, forward_batch.layer_attention, strict=True
        ):
            hidden = layer(
                hidden, positions, attention_context, forward_batch.attention_mask
            )
        return hidden

    def project(self, hidden: mx.array) -> mx.array:
        """Normalize ``hidden`` and project it onto the vocabulary."""

        hidden = self.model.norm(hidden)
        if self.config.tie_word_embeddings:
            return self.model.word_embeddings.as_linear(hidden)
        return self.lm_head(hidden)

    def __call__(
        self,
        token_ids: mx.array,
        positions: mx.array,
        forward_batch: ForwardBatch,
    ) -> mx.array:
        hidden = self.hidden_states(token_ids, positions, forward_batch)
        return self.project(select_logits_positions(hidden, forward_batch))


_CHECKPOINT_PREFIX = "language_model."
_TOP_LEVEL_PREFIXES = ("model.word_embeddings.", "model.norm.", "lm_head.")
_LAYER_PATTERN = re.compile(
    r"^model\.layers\.\d+\."
    r"(?:attention\.(?:query_key_value|dense|query_layernorm|key_layernorm)"
    r"|mlp\.(?:gate_proj|up_proj|down_proj|gate"
    r"|(?:shared_experts|switch_mlp)\.(?:gate_proj|up_proj|down_proj))"
    r"|input_layernorm|post_attention_layernorm)"
    r"\.(?:weight|scales|biases|expert_bias)$"
)


def _canonicalize_llada2_name(source_name: str) -> str:
    name = source_name.removeprefix(_CHECKPOINT_PREFIX)
    if name.startswith(_TOP_LEVEL_PREFIXES) or _LAYER_PATTERN.match(name):
        return name
    raise WeightMappingBug(f"LLaDA2 has no mapping rule for tensor {source_name!r}")


class LLaDA2WeightAdapter:
    """Explicit checkpoint-to-native weight mapping for LLaDA2."""

    def build_plan(self, index: WeightIndex) -> WeightMappingPlan:
        """Build a validated canonical weight mapping plan."""

        return WeightMappingPlan(
            architecture_class="LLaDA2MoeModelLM",
            source_files=index.source_files,
            entries=tuple(
                WeightMappingEntry(
                    canonical_name=_canonicalize_llada2_name(name),
                    source_name=name,
                    source_file=source_file,
                )
                for name, source_file in index.weight_map.items()
            ),
        )


def build_llada2_model(
    config: LLaDA2ModelConfig, weights: list[tuple[str, Any]]
) -> LLaDA2MoeModelLM:
    """Instantiate LLaDA2, quantize modules with packed weights, and load them."""

    model = LLaDA2MoeModelLM(config)
    names = {name for name, _ in weights}
    if config.quantization is not None:
        nn.quantize(
            model,
            group_size=int(config.quantization.get("group_size", 64)),
            bits=int(config.quantization.get("bits", 4)),
            mode=str(config.quantization.get("mode", "affine")),
            class_predicate=lambda path, module: (
                hasattr(module, "to_quantized") and f"{path}.scales" in names
            ),
        )
    model.load_weights(weights, strict=True)
    mx.eval(model.parameters())
    return model
