"""DeepSeek-V2 and DeepSeek-V3 Multi-Head Latent Attention native MLX model."""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn

from ..activations import swiglu
from ..interfaces import ForwardBatch, LayerAttentionContext, select_logits_positions
from ..mapping import (
    WeightIndex,
    WeightMappingBug,
    WeightMappingEntry,
    WeightMappingPlan,
)
from .lfm2 import SwitchGLU

_SAFETENSORS_DTYPE_MAP: dict[str, str] = {
    "F16": "float16",
    "BF16": "bfloat16",
}


@dataclass(frozen=True)
class DeepseekV2ModelConfig:
    """Configuration for DeepSeek-V2 and DeepSeek-V3 MLA architectures."""

    architecture_class: str
    model_type: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    kv_lora_rank: int
    q_lora_rank: int | None
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    n_routed_experts: int | None
    n_shared_experts: int | None
    num_experts_per_tok: int
    first_k_dense_replace: int
    moe_layer_freq: int
    routed_scaling_factor: float
    scoring_func: str
    topk_method: str
    norm_topk_prob: bool
    n_group: int
    topk_group: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    rope_scaling: dict[str, Any] | None
    attention_bias: bool
    tie_word_embeddings: bool
    quantization: dict[str, Any] | None
    kv_cache_dtype: str = "float16"

    @property
    def q_head_dim(self) -> int:
        return self.qk_nope_head_dim + self.qk_rope_head_dim

    @property
    def latent_dim(self) -> int:
        return self.kv_lora_rank + self.qk_rope_head_dim

    def is_moe_layer(self, layer_index: int) -> bool:
        """Return whether ``layer_index`` uses MoE routing."""

        return (
            self.n_routed_experts is not None
            and self.n_routed_experts > 0
            and layer_index >= self.first_k_dense_replace
            and layer_index % self.moe_layer_freq == 0
        )


def _detect_safetensors_weight_dtype(model_path: Path) -> str | None:
    """Inspect a safetensors header to discover the actual float weight dtype."""

    candidates: list[Path] = []
    single = model_path / "model.safetensors"
    if single.exists():
        candidates.append(single)
    else:
        index_path = model_path / "model.safetensors.index.json"
        if index_path.exists():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                weight_map = index.get("weight_map", {})
                for key in (
                    "model.norm.weight",
                    "model.layers.0.input_layernorm.weight",
                ):
                    shard = weight_map.get(key)
                    if isinstance(shard, str):
                        path = model_path / shard
                        if path.exists():
                            candidates.append(path)
                            break
            except Exception:
                return None
    for shard_path in candidates:
        try:
            with shard_path.open("rb") as handle:
                header_len = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(header_len).decode("utf-8"))
        except (OSError, ValueError, struct.error):
            return None
        for key in (
            "model.norm.weight",
            "model.layers.0.input_layernorm.weight",
        ):
            entry = header.get(key)
            if isinstance(entry, dict):
                mapped = _SAFETENSORS_DTYPE_MAP.get(str(entry.get("dtype", "")))
                if mapped is not None:
                    return mapped
    return None


def load_deepseek_v2_config(model_path: Path) -> dict[str, Any]:
    """Load DeepSeek-V2/V3 config.json and detect actual safetensors float dtype."""

    config_path = model_path / "config.json"
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{config_path} must contain a JSON object")
    detected_dtype = _detect_safetensors_weight_dtype(model_path)
    if detected_dtype is not None:
        payload = dict(payload)
        payload["_detected_weight_dtype"] = detected_dtype
    return payload


def parse_deepseek_v2_config(payload: dict[str, Any]) -> DeepseekV2ModelConfig:
    """Validate and parse a DeepSeek-V2 or DeepSeek-V3 config payload."""

    architectures = payload.get("architectures")
    architecture_class = (
        str(architectures[0])
        if isinstance(architectures, list) and architectures
        else "DeepseekV2ForCausalLM"
    )
    if architecture_class not in {"DeepseekV2ForCausalLM", "DeepseekV3ForCausalLM"}:
        raise ValueError(
            f"unsupported DeepSeek MLA architecture class {architecture_class!r}"
        )
    model_type = str(payload.get("model_type", "deepseek_v2"))
    if model_type not in {"deepseek_v2", "deepseek_v3"}:
        raise ValueError(f"unsupported DeepSeek MLA model_type {model_type!r}")
    required = (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(
            f"DeepSeek MLA config.json missing required fields: {', '.join(missing)}"
        )
    detected_dtype = payload.get("_detected_weight_dtype")
    raw_dtype = str(
        detected_dtype
        or payload.get("torch_dtype")
        or payload.get("dtype")
        or "float16"
    ).lower()
    kv_cache_dtype = raw_dtype if raw_dtype in {"float16", "bfloat16"} else "float16"
    q_lora_raw = payload.get("q_lora_rank")
    q_lora_rank = int(q_lora_raw) if q_lora_raw is not None else None
    n_routed_raw = payload.get("n_routed_experts")
    n_routed_experts = int(n_routed_raw) if n_routed_raw is not None else None
    n_shared_raw = payload.get("n_shared_experts")
    n_shared_experts = int(n_shared_raw) if n_shared_raw is not None else None
    rope_scaling_raw = payload.get("rope_scaling")
    rope_scaling = (
        dict(rope_scaling_raw) if isinstance(rope_scaling_raw, dict) else None
    )
    quantization_raw = payload.get("quantization")
    quantization = (
        dict(quantization_raw) if isinstance(quantization_raw, dict) else None
    )
    default_scoring = "sigmoid" if model_type == "deepseek_v3" else "softmax"
    default_topk = "noaux_tc" if model_type == "deepseek_v3" else "greedy"
    return DeepseekV2ModelConfig(
        architecture_class=architecture_class,
        model_type=model_type,
        vocab_size=int(payload["vocab_size"]),
        hidden_size=int(payload["hidden_size"]),
        intermediate_size=int(payload["intermediate_size"]),
        moe_intermediate_size=int(
            payload.get("moe_intermediate_size", payload["intermediate_size"])
        ),
        num_hidden_layers=int(payload["num_hidden_layers"]),
        num_attention_heads=int(payload["num_attention_heads"]),
        num_key_value_heads=int(
            payload.get("num_key_value_heads", payload["num_attention_heads"])
        ),
        kv_lora_rank=int(payload.get("kv_lora_rank", 512)),
        q_lora_rank=q_lora_rank,
        qk_nope_head_dim=int(payload.get("qk_nope_head_dim", 128)),
        qk_rope_head_dim=int(payload.get("qk_rope_head_dim", 64)),
        v_head_dim=int(payload.get("v_head_dim", 128)),
        n_routed_experts=n_routed_experts,
        n_shared_experts=n_shared_experts,
        num_experts_per_tok=int(payload.get("num_experts_per_tok", 6)),
        first_k_dense_replace=int(payload.get("first_k_dense_replace", 0)),
        moe_layer_freq=int(payload.get("moe_layer_freq", 1)),
        routed_scaling_factor=float(payload.get("routed_scaling_factor", 1.0)),
        scoring_func=str(payload.get("scoring_func", default_scoring)),
        topk_method=str(payload.get("topk_method", default_topk)),
        norm_topk_prob=bool(payload.get("norm_topk_prob", model_type == "deepseek_v3")),
        n_group=int(payload.get("n_group") or 1),
        topk_group=int(payload.get("topk_group") or 1),
        max_position_embeddings=int(payload.get("max_position_embeddings", 163840)),
        rms_norm_eps=float(payload.get("rms_norm_eps", 1e-6)),
        rope_theta=float(payload.get("rope_theta", 10000.0)),
        rope_scaling=rope_scaling,
        attention_bias=bool(payload.get("attention_bias", False)),
        tie_word_embeddings=bool(payload.get("tie_word_embeddings", False)),
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
    )


def yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float = 10000.0,
    max_position_embeddings: int = 2048,
) -> float:
    """Compute the YaRN wavelength correction dimension."""

    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (
        2 * math.log(base)
    )


def yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float = 10000.0,
    max_position_embeddings: int = 2048,
) -> tuple[int, int]:
    """Return clamped low and high frequency indices for YaRN ramp blending."""

    low = math.floor(
        yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings)
    )
    high = math.ceil(
        yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings)
    )
    return max(low, 0), min(high, dim - 1)


def yarn_get_mscale(scale: float = 1.0, mscale: float = 1.0) -> float:
    """Return the YaRN attention magnitude scale factor."""

    if scale <= 1.0:
        return 1.0
    return 0.1 * mscale * math.log(scale) + 1.0


def yarn_linear_ramp_mask(min_val: float, max_val: float, dim: int) -> mx.array:
    """Build the linear interpolation ramp between extrapolated and interpolated freqs."""

    if min_val == max_val:
        max_val += 0.001
    linear_func = (mx.arange(dim, dtype=mx.float32) - min_val) / (max_val - min_val)
    return mx.clip(linear_func, 0.0, 1.0)


class DeepseekV2YarnRotaryEmbedding(nn.Module):
    """YaRN rotary embedding supporting batched per-row position offsets."""

    def __init__(
        self,
        dim: int,
        *,
        base: float = 10000.0,
        rope_scaling: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.base = base
        if rope_scaling is not None and str(rope_scaling.get("type", "")).lower() in {
            "yarn",
            "deepseek_yarn",
        }:
            scaling_factor = float(rope_scaling.get("factor", 1.0))
            original_max_pos = int(
                rope_scaling.get("original_max_position_embeddings", 4096)
            )
            beta_fast = float(rope_scaling.get("beta_fast", 32.0))
            beta_slow = float(rope_scaling.get("beta_slow", 1.0))
            mscale = float(rope_scaling.get("mscale", 1.0))
            mscale_all_dim = float(rope_scaling.get("mscale_all_dim", 0.0))
            self.mscale = yarn_get_mscale(scaling_factor, mscale) / yarn_get_mscale(
                scaling_factor, mscale_all_dim
            )
            freq_extra = base ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim)
            freq_inter = scaling_factor * freq_extra
            low, high = yarn_find_correction_range(
                beta_fast,
                beta_slow,
                dim,
                base,
                original_max_pos,
            )
            freq_mask = 1.0 - yarn_linear_ramp_mask(low, high, dim // 2)
            self._freqs: mx.array | None = (freq_inter * freq_extra) / (
                freq_inter * freq_mask + freq_extra * (1.0 - freq_mask)
            )
        else:
            self.mscale = 1.0
            self._freqs = None

    def __call__(self, x: mx.array, offsets: mx.array) -> mx.array:
        """Apply traditional YaRN RoPE with per-row offsets."""

        if self.mscale != 1.0:
            x = self.mscale * x
        if self._freqs is not None:
            return mx.fast.rope(
                x,
                self.dim,
                traditional=True,
                base=None,
                scale=1.0,
                offset=offsets,
                freqs=self._freqs,
            )
        return mx.fast.rope(
            x,
            self.dim,
            traditional=True,
            base=self.base,
            scale=1.0,
            offset=offsets,
        )


class DeepseekV2Attention(nn.Module):
    """Multi-Head Latent Attention layer (unabsorbed baseline path)."""

    def __init__(self, config: DeepseekV2ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.q_head_dim = config.q_head_dim

        self.scale = self.q_head_dim**-0.5
        if config.rope_scaling is not None:
            mscale_all_dim = float(config.rope_scaling.get("mscale_all_dim", 0.0))
            scaling_factor = float(config.rope_scaling.get("factor", 1.0))
            if mscale_all_dim:
                mscale = yarn_get_mscale(scaling_factor, mscale_all_dim)
                self.scale = self.scale * mscale * mscale

        if self.q_lora_rank is None:
            self.q_proj = nn.Linear(
                self.hidden_size, self.num_heads * self.q_head_dim, bias=False
            )
        else:
            self.q_a_proj = nn.Linear(
                self.hidden_size, self.q_lora_rank, bias=config.attention_bias
            )
            self.q_a_layernorm = nn.RMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, self.num_heads * self.q_head_dim, bias=False
            )

        self.kv_a_proj_with_mqa = nn.Linear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            bias=config.attention_bias,
        )
        self.kv_a_layernorm = nn.RMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            bias=config.attention_bias,
        )
        self.rope = DeepseekV2YarnRotaryEmbedding(
            self.qk_rope_head_dim,
            base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )
        self._w_uk: mx.array | None = None
        self._w_uv: mx.array | None = None

    def prepare_absorbed_weights(self) -> None:
        """Dequantize ``kv_b_proj`` once into FP16/BF16 ``W_UK`` and ``W_UV``."""

        proj = self.kv_b_proj
        if isinstance(proj, nn.QuantizedLinear):
            full = mx.dequantize(
                proj.weight,
                proj.scales,
                proj.biases,
                group_size=proj.group_size,
                bits=proj.bits,
                mode=proj.mode,
            )
        else:
            full = proj.weight
        reshaped = full.reshape(
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
            self.kv_lora_rank,
        )
        self._w_uk = mx.contiguous(reshaped[:, : self.qk_nope_head_dim, :])
        self._w_uv = mx.contiguous(
            reshaped[:, self.qk_nope_head_dim :, :].swapaxes(-1, -2)
        )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        attention_context: LayerAttentionContext,
        attention_mask: str | None = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape
        if self.q_lora_rank is None:
            q = self.q_proj(x)
        else:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(x)))
        q = q.reshape(batch_size, seq_len, self.num_heads, self.q_head_dim).transpose(
            0, 2, 1, 3
        )
        q_nope, q_pe = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        compressed = self.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed, [self.kv_lora_rank], axis=-1)
        k_pe = k_pe.reshape(batch_size, seq_len, 1, self.qk_rope_head_dim).transpose(
            0, 2, 1, 3
        )
        kv_latent = self.kv_a_layernorm(compressed_kv)

        offsets = positions[:, 0]
        q_pe = self.rope(q_pe, offsets)
        k_pe = self.rope(k_pe, offsets)

        append_mla = getattr(attention_context, "append_and_attend_mla", None)
        if callable(append_mla):
            output = append_mla(
                q_nope,
                q_pe,
                kv_latent,
                k_pe,
                expand_kv=self._expand_kv_latent,
                w_uk=self._w_uk,
                w_uv=self._w_uv,
                scale=self.scale,
                mask=attention_mask,
            )
            output = output.transpose(0, 2, 1, 3).reshape(
                batch_size, seq_len, self.num_heads * self.v_head_dim
            )
            return self.o_proj(output)

        k_nope, values = self._expand_kv_latent(kv_latent)
        k_pe_expanded = mx.broadcast_to(
            k_pe, (batch_size, self.num_heads, seq_len, self.qk_rope_head_dim)
        )
        queries = mx.concatenate([q_nope, q_pe], axis=-1)
        keys = mx.concatenate([k_nope, k_pe_expanded], axis=-1)
        if self.v_head_dim < self.q_head_dim:
            pad_width = self.q_head_dim - self.v_head_dim
            values_padded = mx.pad(values, ((0, 0), (0, 0), (0, 0), (0, pad_width)))
        else:
            values_padded = values
        output = attention_context.append_and_attend(
            queries,
            keys,
            values_padded,
            scale=self.scale,
            mask=attention_mask,
        )
        if self.v_head_dim < self.q_head_dim:
            output = output[..., : self.v_head_dim]
        output = output.transpose(0, 2, 1, 3).reshape(
            batch_size, seq_len, self.num_heads * self.v_head_dim
        )
        return self.o_proj(output)

    def _expand_kv_latent(self, kv_latent: mx.array) -> tuple[mx.array, mx.array]:
        batch_size, seq_len, _ = kv_latent.shape
        kv = self.kv_b_proj(kv_latent)
        kv = kv.reshape(
            batch_size,
            seq_len,
            self.num_heads,
            self.qk_nope_head_dim + self.v_head_dim,
        ).transpose(0, 2, 1, 3)
        k_nope, values = mx.split(kv, [self.qk_nope_head_dim], axis=-1)
        return k_nope, values


class DeepseekV2MLP(nn.Module):
    """Dense SwiGLU MLP block used for dense layers and shared MoE experts."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
    ) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class DeepseekV2MoEGate(nn.Module):
    """Top-k router supporting DeepSeek-V2 softmax and DeepSeek-V3 sigmoid routing."""

    def __init__(self, config: DeepseekV2ModelConfig) -> None:
        super().__init__()
        assert config.n_routed_experts is not None
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.scoring_func = config.scoring_func
        self.topk_method = config.topk_method
        self.norm_topk_prob = config.norm_topk_prob
        self.n_group = config.n_group
        self.topk_group = config.topk_group
        self.weight = mx.zeros((self.n_routed_experts, config.hidden_size))
        if self.topk_method == "noaux_tc":
            self.e_score_correction_bias = mx.zeros((self.n_routed_experts,))

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        gates = x @ self.weight.T
        if self.scoring_func == "sigmoid":
            scores = mx.sigmoid(gates.astype(mx.float32))
            orig_scores = scores
            if hasattr(self, "e_score_correction_bias"):
                scores = scores + self.e_score_correction_bias
            if self.n_group > 1:
                bsz, seq_len = x.shape[:2]
                scores = scores.reshape(bsz, seq_len, self.n_group, -1)
                group_scores = mx.topk(scores, 2, axis=-1).sum(axis=-1, keepdims=True)
                drop = self.n_group - self.topk_group
                group_idx = mx.argpartition(group_scores, kth=drop - 1, axis=-2)[
                    ..., :drop, :
                ]
                scores = mx.put_along_axis(
                    scores, mx.stop_gradient(group_idx), mx.array(0.0), axis=-2
                )
                scores = scores.reshape(bsz, seq_len, -1)
            inds = mx.argpartition(-scores, kth=self.top_k - 1, axis=-1)[
                ..., : self.top_k
            ]
            inds = mx.stop_gradient(inds)
            weights = mx.take_along_axis(orig_scores, inds, axis=-1)
            if self.top_k > 1 and self.norm_topk_prob:
                weights = weights / weights.sum(axis=-1, keepdims=True)
            weights = (weights * self.routed_scaling_factor).astype(x.dtype)
            return inds, weights

        scores = mx.softmax(gates, axis=-1, precise=True)
        if self.topk_method == "group_limited_greedy" and self.n_group > 1:
            bsz, seq_len = x.shape[:2]
            scores = scores.reshape(bsz, seq_len, self.n_group, -1)
            group_scores = scores.max(axis=-1, keepdims=True)
            drop = self.n_group - self.topk_group
            group_idx = mx.argpartition(group_scores, kth=drop - 1, axis=-2)[
                ..., :drop, :
            ]
            group_idx = mx.stop_gradient(group_idx)
            scores = mx.put_along_axis(
                scores, group_idx, mx.array(0.0, scores.dtype), axis=-2
            )
            scores = scores.reshape(bsz, seq_len, -1)
        inds = mx.argpartition(-scores, kth=self.top_k - 1, axis=-1)[..., : self.top_k]
        inds = mx.stop_gradient(inds)
        weights = mx.take_along_axis(scores, inds, axis=-1)
        if self.top_k > 1 and self.norm_topk_prob:
            weights = weights / (weights.sum(axis=-1, keepdims=True) + 1e-20)
        weights = weights * self.routed_scaling_factor
        return inds, weights


class DeepseekV2MoE(nn.Module):
    """DeepSeek-V2/V3 MoE layer combining routed experts and shared experts."""

    def __init__(self, config: DeepseekV2ModelConfig) -> None:
        super().__init__()
        assert config.n_routed_experts is not None
        self.switch_mlp = SwitchGLU(
            config.hidden_size,
            config.moe_intermediate_size,
            config.n_routed_experts,
        )
        self.gate = DeepseekV2MoEGate(config)
        self.shared_experts: DeepseekV2MLP | None = None
        if config.n_shared_experts is not None and config.n_shared_experts > 0:
            self.shared_experts = DeepseekV2MLP(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
            )

    def __call__(self, x: mx.array) -> mx.array:
        inds, weights = self.gate(x)
        y = self.switch_mlp(x, inds)
        y = (y * weights[..., None]).sum(axis=-2)
        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y


class DeepseekV2DecoderLayer(nn.Module):
    """Single DeepSeek-V2/V3 transformer block."""

    def __init__(self, config: DeepseekV2ModelConfig, layer_index: int) -> None:
        super().__init__()
        self.self_attn = DeepseekV2Attention(config)
        self.mlp: DeepseekV2MoE | DeepseekV2MLP = (
            DeepseekV2MoE(config)
            if config.is_moe_layer(layer_index)
            else DeepseekV2MLP(config.hidden_size, config.intermediate_size)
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
        residual = x
        x = residual + self.self_attn(
            self.input_layernorm(x),
            positions,
            attention_context,
            attention_mask=attention_mask,
        )
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class DeepseekV2InnerModel(nn.Module):
    """DeepSeek-V2/V3 backbone matching checkpoint parameter hierarchy."""

    def __init__(self, config: DeepseekV2ModelConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            DeepseekV2DecoderLayer(config, idx)
            for idx in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class DeepseekV2ForCausalLM(nn.Module):
    """Native MLX DeepSeek-V2 / DeepSeek-V3 causal language model."""

    def __init__(self, config: DeepseekV2ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.model = DeepseekV2InnerModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    @property
    def num_layers(self) -> int:
        return self.config.num_hidden_layers

    @property
    def layers(self) -> list[DeepseekV2DecoderLayer]:
        return self.model.layers

    def __call__(
        self,
        token_ids: mx.array,
        positions: mx.array,
        forward_batch: ForwardBatch,
    ) -> mx.array:
        if len(forward_batch.layer_attention) != self.num_layers:
            raise ValueError("forward_batch layer_attention count does not match model")
        hidden = self.model.embed_tokens(token_ids)
        for layer, attention_context in zip(
            self.model.layers, forward_batch.layer_attention, strict=True
        ):
            hidden = layer(
                hidden,
                positions,
                attention_context,
                attention_mask=forward_batch.attention_mask,
            )
        hidden = self.model.norm(select_logits_positions(hidden, forward_batch))
        if self.config.tie_word_embeddings:
            return self.model.embed_tokens.as_linear(hidden)
        return self.lm_head(hidden)


_LAYER_PATTERN = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_UNSTACKED_EXPERT_PATTERN = re.compile(
    r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)


_ALLOWED_TOP_PREFIXES = (
    "model.embed_tokens.",
    "model.norm.",
    "lm_head.",
)
_ALLOWED_LAYER_SUFFIXES = (
    "input_layernorm.",
    "post_attention_layernorm.",
    "self_attn.q_proj.",
    "self_attn.q_a_proj.",
    "self_attn.q_a_layernorm.",
    "self_attn.q_b_proj.",
    "self_attn.kv_a_proj_with_mqa.",
    "self_attn.kv_a_layernorm.",
    "self_attn.kv_b_proj.",
    "self_attn.o_proj.",
    "mlp.gate_proj.",
    "mlp.up_proj.",
    "mlp.down_proj.",
    "mlp.gate.",
    "mlp.shared_experts.",
    "mlp.switch_mlp.",
    "mlp.experts.",
)


def _canonicalize_deepseek_v2_name(source_name: str) -> str:
    if source_name.startswith(_ALLOWED_TOP_PREFIXES):
        return source_name
    match = _LAYER_PATTERN.match(source_name)
    if match is None or not match.group(2).startswith(_ALLOWED_LAYER_SUFFIXES):
        raise WeightMappingBug(
            f"DeepSeek MLA has no mapping rule for tensor {source_name!r}"
        )
    return f"model.layers.{int(match.group(1))}.{match.group(2)}"


class DeepseekV2WeightAdapter:
    """Explicit checkpoint-to-native weight mapping for DeepSeek-V2 and V3."""

    def build_plan(self, index: WeightIndex) -> WeightMappingPlan:
        """Build a validated canonical weight mapping plan."""

        entries = tuple(
            WeightMappingEntry(
                canonical_name=_canonicalize_deepseek_v2_name(name),
                source_name=name,
                source_file=source_file,
            )
            for name, source_file in index.weight_map.items()
            if not name.startswith("model.layers.")
            or _LAYER_PATTERN.match(name) is not None
        )
        if not entries:
            raise WeightMappingBug(
                "DeepSeek MLA checkpoint produced empty mapping plan"
            )
        return WeightMappingPlan(
            architecture_class="DeepseekV2ForCausalLM",
            source_files=index.source_files,
            entries=entries,
        )


def _stack_unstacked_experts(
    config: DeepseekV2ModelConfig,
    weights: list[tuple[str, Any]],
) -> list[tuple[str, Any]]:
    """Stack ``mlp.experts.{e}.*`` weights into ``mlp.switch_mlp.*`` when needed."""

    grouped: dict[tuple[int, str, str], dict[int, Any]] = {}
    passthrough: list[tuple[str, Any]] = []
    for name, tensor in weights:
        match = _UNSTACKED_EXPERT_PATTERN.match(name)
        if match is None:
            passthrough.append((name, tensor))
            continue
        layer_idx = int(match.group(1))
        expert_idx = int(match.group(2))
        proj = match.group(3)
        suffix = match.group(4)
        grouped.setdefault((layer_idx, proj, suffix), {})[expert_idx] = tensor
    if not grouped:
        return passthrough
    assert config.n_routed_experts is not None
    for (layer_idx, proj, suffix), by_expert in sorted(grouped.items()):
        stacked = mx.stack(
            [by_expert[idx] for idx in range(config.n_routed_experts)], axis=0
        )
        passthrough.append(
            (f"model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{suffix}", stacked)
        )
    return passthrough


def build_deepseek_v2_model(
    config: DeepseekV2ModelConfig,
    weights: list[tuple[str, Any]],
) -> DeepseekV2ForCausalLM:
    """Instantiate a DeepSeek-V2/V3 model, quantize matching modules, and load weights."""

    model = DeepseekV2ForCausalLM(config)
    normalized = _stack_unstacked_experts(config, weights)
    weight_dict = dict(normalized)
    if config.quantization is not None:
        group_size = int(config.quantization.get("group_size", 64))
        bits = int(config.quantization.get("bits", 4))
        mode = str(config.quantization.get("mode", "affine"))

        def predicate(path: str, module: Any) -> bool:
            return hasattr(module, "to_quantized") and f"{path}.scales" in weight_dict

        nn.quantize(
            model,
            group_size=group_size,
            bits=bits,
            mode=mode,
            class_predicate=predicate,
        )
    model.load_weights(normalized, strict=True)
    for layer in model.model.layers:
        layer.self_attn.prepare_absorbed_weights()
    absorbed = [
        tensor
        for layer in model.model.layers
        for tensor in (layer.self_attn._w_uk, layer.self_attn._w_uv)
        if tensor is not None
    ]
    mx.eval(model.parameters(), *absorbed)
    return model
