"""Qwen4-MoE native MLX architecture implementation.

Qwen4-MoE interleaves Gated DeltaNet linear-attention layers with Qwen Sparse
Attention (QSA) layers, wraps each sublayer in four-branch gated hyper-connection
residuals, routes tokens through a 256-expert SwiGLU MoE plus shared expert, and
injects an n-gram Per-Layer Embedding (PLE / Engram) at configured layers.

Only the language model is built; vision tower and multi-token-prediction weights
are ignored. Large Engram tables, token embeddings, and excess MoE layers may be
served directly from safetensors shards via :mod:`qwen4_store` so 4-bit
checkpoints fit inside a 24 GiB Apple Silicon Metal working set without swap.
"""

from __future__ import annotations

import math
import re
from concurrent.futures import Future
from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

from ..activations import swiglu
from ..interfaces import ForwardBatch, select_logits_positions
from ..mapping import (
    WeightIndex,
    WeightMappingBug,
    WeightMappingEntry,
    WeightMappingPlan,
)
from .qwen4_store import (
    STORE_WEIGHT_KEY,
    OffloadedEmbedding,
    OffloadedSwitchGLU,
    QuantSpec,
    SafetensorsTensorStore,
    _deduplicate_indices,
    load_qwen4_weight_index,
    load_qwen4_weights,
)

ARCHITECTURE_CLASS = "Qwen4MoeForConditionalGeneration"
_ACCEPTED_MODEL_TYPES = frozenset(("qwen4_moe", "qwen4_moe_text"))
_KV_DTYPES = {mx.float16: "float16", mx.bfloat16: "bfloat16", mx.float32: "float32"}

_MASK64 = (1 << 64) - 1
_GAMMA = 0x9E3779B97F4A7C15
_M1 = 0xBF58476D1CE4E5B9
_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007
_TOPK_KEY_BLOCK = 4096

_LANGUAGE_PREFIXES = ("language_model.", "model.language_model.")
_IGNORED_PREFIXES = ("vision_tower.", "model.visual.", "visual.", "mtp.", "model.mtp.")
_NGRAM_CONSTANTS = (
    "ple_embedding.layer_multipliers",
    "ple_embedding.ngram_heads_vocab_sizes",
    "ple_embedding.ngram_heads_offsets",
)
_FOLD_ONE_SUFFIXES = (
    "q_layernorm.weight",
    "k_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
    "hc_norm.weight",
    "norm_key.weight",
    "norm_query.weight",
    "norm_conv.weight",
)
_CANONICAL_RE = re.compile(
    r"^(model\.(embed_tokens|hyper_connection_mixer|layers\.\d+)\.|lm_head\.)"
)


@dataclass(frozen=True)
class Qwen4ModelConfig:
    """Qwen4-MoE text fields required by the native MLX graph."""

    architecture_class: str
    model_type: str
    vocab_size: int
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    max_position_embeddings: int
    rope_theta: float
    partial_rotary_factor: float
    eos_token_id: int
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str
    hc_count: int
    hc_lowrank: int
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    ple_embed_dim: int
    ple_layer_ids: tuple[int, ...]
    ple_conv_kernel_size: int
    seed: int
    layer_types: tuple[str, ...]
    tie_word_embeddings: bool
    quantization: dict[str, Any] | None
    kv_cache_dtype: str = "bfloat16"

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def full_attention_layers(self) -> tuple[int, ...]:
        return tuple(
            index
            for index, layer_type in enumerate(self.layer_types)
            if layer_type == "full_attention"
        )


class Qwen4RMSNorm(nn.Module):
    """RMSNorm with optional channel grouping; weight stores folded ``1 + w``."""

    def __init__(
        self,
        dim: int,
        *,
        group_size: int | None = None,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps
        self.group_size = group_size

    def __call__(self, x: mx.array) -> mx.array:
        if self.group_size is None:
            return mx.fast.rms_norm(x, self.weight, eps=self.eps)
        shape = x.shape
        grouped = x.reshape(*shape[:-1], -1, self.group_size)
        normed = mx.fast.rms_norm(grouped, None, eps=self.eps).reshape(shape)
        return normed * self.weight


class Qwen4RMSNormGated(nn.Module):
    """RMSNorm multiplied by a float32 sigmoid or SiLU gate."""

    def __init__(self, dim: int, *, activation: str, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps
        self.activation = activation

    def __call__(self, x: mx.array, gate: mx.array) -> mx.array:
        return _rms_norm_gated(
            x,
            self.weight,
            gate,
            self.eps,
            self.activation == "sigmoid",
        )


class SwitchLinear(nn.Module):
    """Expert-indexed linear projection with MLX quantized dispatch."""

    def __init__(self, input_dims: int, output_dims: int, num_experts: int) -> None:
        super().__init__()
        scale = math.sqrt(1.0 / input_dims)
        self.weight = mx.random.uniform(
            low=-scale,
            high=scale,
            shape=(num_experts, output_dims, input_dims),
        )

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        *,
        sorted_indices: bool = False,
    ) -> mx.array:
        return mx.gather_mm(
            x,
            self.weight.swapaxes(-1, -2),
            rhs_indices=indices,
            sorted_indices=sorted_indices,
        )

    def to_quantized(
        self,
        group_size: int = 64,
        bits: int = 4,
        mode: str = "affine",
    ) -> QuantizedSwitchLinear:
        quantized = QuantizedSwitchLinear(
            int(self.weight.shape[-1]),
            int(self.weight.shape[-2]),
            int(self.weight.shape[0]),
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        quantized.weight, quantized.scales, *biases = mx.quantize(
            self.weight,
            group_size,
            bits,
            mode=mode,
        )
        quantized.biases = biases[0] if biases else None
        return quantized


class QuantizedSwitchLinear(nn.Module):
    """Quantized expert-indexed linear projection."""

    def __init__(
        self,
        input_dims: int,
        output_dims: int,
        num_experts: int,
        *,
        group_size: int,
        bits: int,
        mode: str,
    ) -> None:
        super().__init__()
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.weight, self.scales, *biases = mx.quantize(
            mx.zeros((num_experts, output_dims, input_dims), dtype=mx.float16),
            group_size,
            bits,
            mode=mode,
        )
        self.biases = biases[0] if biases else None
        self.freeze()

    def __call__(
        self,
        x: mx.array,
        indices: mx.array,
        *,
        sorted_indices: bool = False,
    ) -> mx.array:
        return mx.gather_qmm(
            x,
            self.weight,
            self.scales,
            self.biases,
            rhs_indices=indices,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
            sorted_indices=sorted_indices,
        )


class Qwen4SwitchGLU(nn.Module):
    """SwiGLU MoE expert bank."""

    def __init__(self, input_dims: int, hidden_dims: int, num_experts: int) -> None:
        super().__init__()
        self.gate_proj = SwitchLinear(input_dims, hidden_dims, num_experts)
        self.up_proj = SwitchLinear(input_dims, hidden_dims, num_experts)
        self.down_proj = SwitchLinear(hidden_dims, input_dims, num_experts)

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        x_exp = mx.expand_dims(x, (-2, -3))
        do_sort = indices.size >= 64
        selected = indices
        inverse = None
        if do_sort:
            x_exp, selected, inverse = _gather_sort(x_exp, indices)
        up = self.up_proj(x_exp, selected, sorted_indices=do_sort)
        gate = self.gate_proj(x_exp, selected, sorted_indices=do_sort)
        output = self.down_proj(
            swiglu(gate, up),
            selected,
            sorted_indices=do_sort,
        )
        if do_sort:
            assert inverse is not None
            output = _scatter_unsort(output, inverse, indices.shape)
        return output.squeeze(-2)


class Qwen4MLP(nn.Module):
    """Dense SwiGLU feed-forward block used for the shared expert."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Qwen4SparseMoeBlock(nn.Module):
    """Top-k routed MoE paired with a gated shared expert."""

    def __init__(self, config: Qwen4ModelConfig) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.switch_mlp: nn.Module = Qwen4SwitchGLU(
            input_dims=config.hidden_size,
            hidden_dims=config.moe_intermediate_size,
            num_experts=config.num_experts,
        )
        self.shared_expert = Qwen4MLP(
            config.hidden_size,
            config.shared_expert_intermediate_size,
        )
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        logits = self.gate(x.astype(mx.float32))
        indices = mx.argpartition(-logits, self.top_k - 1, axis=-1)[..., : self.top_k]
        indices = mx.stop_gradient(indices)
        weights = mx.softmax(mx.take_along_axis(logits, indices, axis=-1), axis=-1)
        shared = mx.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)
        if isinstance(self.switch_mlp, OffloadedSwitchGLU):
            mx.async_eval(indices, weights, shared)
        routed = (
            (self.switch_mlp(x, indices) * weights[..., None])
            .sum(axis=-2)
            .astype(x.dtype)
        )
        return routed + shared


class Qwen4GatedResidual(nn.Module):
    """Multi-branch hyper-connection mixer and residual injection gate."""

    def __init__(self, config: Qwen4ModelConfig, *, use_combine: bool = True) -> None:
        super().__init__()
        self.hc = config.hc_count
        self.d = config.hidden_size
        self.lowrank = config.hc_lowrank
        self.use_combine = use_combine
        hc_dim = self.hc * self.d
        self.hc_norm = Qwen4RMSNorm(hc_dim, group_size=self.d, eps=config.rms_norm_eps)
        down_dim = self.lowrank + (self.hc if use_combine else 0)
        self.input_mix_weight_down = nn.Linear(hc_dim, down_dim, bias=False)
        self.input_mix_weight_up = nn.Linear(self.lowrank, hc_dim, bias=False)

    def __call__(self, hyper: mx.array) -> mx.array | tuple[mx.array, mx.array]:
        normed = _grouped_rms_norm(hyper, self.hc_norm.weight, self.d, self.hc_norm.eps)
        down = self.input_mix_weight_down(normed)
        w_in = _gated_residual_down_act(down[..., : self.lowrank], self.hc)
        w_up = self.input_mix_weight_up(w_in)
        mixed = _gated_residual_mix(w_up, normed, self.hc, self.d)
        if not self.use_combine:
            return mixed
        inject = _gated_residual_inject_gate(down[..., self.lowrank :], self.hc)
        return mixed, inject


class Qwen4QSAIndexer(nn.Module):
    """Select per-query compressed key blocks for Qwen Sparse Attention."""

    def __init__(self, config: Qwen4ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.indexer_n_heads
        self.kv_heads = config.indexer_kv_heads
        self.head_dim = config.indexer_head_dim
        self.token_budget = config.indexer_budget
        self.compress_ratio = config.indexer_compress_ratio
        self.block_topk = self.token_budget // self.compress_ratio
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.index_qk_proj = nn.Linear(
            config.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            bias=False,
        )
        self.q_layernorm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.block_rope = nn.RoPE(
            self.rotary_dim,
            base=self.rope_theta,
            scale=self.compress_ratio,
        )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        attention_context: Any,
    ) -> tuple[mx.array, mx.array] | None:
        batch_size, seq_len, _ = (int(size) for size in x.shape)
        r = self.compress_ratio
        qk = self.index_qk_proj(x)
        split = self.n_heads * self.head_dim
        q = qk[..., :split].reshape(batch_size, seq_len, self.n_heads, self.head_dim)
        raw_k = qk[..., split:].reshape(batch_size, seq_len, self.head_dim)

        prev_blocks, prev_tails = attention_context.indexer_state()
        token_lengths = attention_context.token_lengths
        cache_lengths = attention_context.cache_lengths
        total_lengths = tuple(
            c + t for c, t in zip(cache_lengths, token_lengths, strict=True)
        )

        new_blocks_list: list[mx.array | None] = []
        new_tails_list: list[mx.array | None] = []
        row_n_blocks: list[int] = []
        for row in range(batch_size):
            append_len = token_lengths[row]
            row_k = raw_k[row, :append_len]
            tail = prev_tails[row]
            combined = row_k if tail is None else mx.concatenate([tail, row_k], axis=0)
            total_uncompressed = int(combined.shape[0])
            new_complete = total_uncompressed // r
            rem = total_uncompressed % r
            existing = prev_blocks[row]
            old_count = 0 if existing is None else int(existing.shape[0])
            if new_complete > 0:
                pooled = (
                    combined[: new_complete * r]
                    .reshape(new_complete, r, self.head_dim)
                    .astype(mx.float32)
                    .mean(axis=1)
                    .astype(raw_k.dtype)
                )
                normed = self.k_layernorm(pooled)[None, None, :, :]
                encoded = self.block_rope(normed, offset=old_count)[0, 0]
                updated_blocks = (
                    encoded
                    if existing is None
                    else mx.concatenate([existing, encoded], axis=0)
                )
            else:
                updated_blocks = existing
            updated_tail = (
                mx.contiguous(combined[new_complete * r :]) if rem > 0 else None
            )
            new_blocks_list.append(updated_blocks)
            new_tails_list.append(updated_tail)
            row_n_blocks.append(
                0 if updated_blocks is None else int(updated_blocks.shape[0])
            )

        attention_context.stage_indexer_state(
            tuple(new_blocks_list),
            tuple(new_tails_list),
        )

        max_total = max(total_lengths)
        if max_total <= self.token_budget:
            return None

        max_n_blocks = max(row_n_blocks)
        padded_blocks: list[mx.array] = []
        for blocks in new_blocks_list:
            if blocks is None:
                padded_blocks.append(
                    mx.zeros((max_n_blocks, self.head_dim), dtype=raw_k.dtype)
                )
            else:
                pad = max_n_blocks - int(blocks.shape[0])
                if pad > 0:
                    padded_blocks.append(mx.pad(blocks, [(0, pad), (0, 0)]))
                else:
                    padded_blocks.append(blocks)
        block_keys = mx.stack(padded_blocks, axis=0)

        q = self.q_layernorm(q).transpose(0, 2, 1, 3)
        q = mx.fast.rope(
            q,
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=positions[:, 0],
        ).astype(mx.float32)

        q_pos = positions.astype(mx.int32)
        n_complete = mx.floor_divide(mx.maximum(q_pos + 1, 0), r)
        row_limits = mx.array(row_n_blocks, dtype=mx.int32)[:, None]
        visible_limit = mx.minimum(n_complete, row_limits)

        k = min(self.block_topk, max_n_blocks)
        step = max_n_blocks if seq_len <= 16 else max(_TOPK_KEY_BLOCK, k)
        best: mx.array | None = None
        ids: mx.array | None = None
        inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
        for s0 in range(0, max_n_blocks, step):
            kb = block_keys[:, s0 : s0 + step]
            if best is not None:
                kb = mx.depends(kb, best)
            scores = q @ kb[:, None].astype(mx.float32).swapaxes(-1, -2)
            scores = mx.maximum(scores, 0).sum(axis=1) * inv_sqrt_d
            cols = mx.arange(s0, s0 + int(kb.shape[1]), dtype=mx.int32)
            scores = mx.where(cols < visible_limit[..., None], scores, -mx.inf)
            cols = mx.broadcast_to(cols, scores.shape)
            if best is not None:
                assert ids is not None
                scores = mx.concatenate([best, scores], axis=-1)
                cols = mx.concatenate([ids, cols], axis=-1)
            top = mx.stop_gradient(mx.argpartition(-scores, k - 1, axis=-1)[..., :k])
            best = mx.take_along_axis(scores, top, axis=-1)
            ids = mx.take_along_axis(cols, top, axis=-1)

        assert best is not None and ids is not None
        ids = mx.concatenate([ids, n_complete[..., None]], axis=-1)
        tok = (ids[..., None] * r + mx.arange(r, dtype=mx.int32)).reshape(
            batch_size, seq_len, -1
        )
        picked = mx.concatenate(
            [best > -mx.inf, mx.ones((batch_size, seq_len, 1), dtype=mx.bool_)],
            axis=-1,
        )
        row_max_idx = mx.array(total_lengths, dtype=mx.int32)[:, None, None] - 1
        valid = (
            mx.repeat(picked, r, axis=-1)
            & (tok <= q_pos[..., None])
            & (tok <= row_max_idx)
        )
        return mx.minimum(tok, row_max_idx), mx.stop_gradient(valid)


class Qwen4Attention(nn.Module):
    """Qwen Sparse Attention with partial RoPE, q/k RMSNorm, and output gating."""

    def __init__(self, config: Qwen4ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        d = config.hidden_size
        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)
        self.q_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen4RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = Qwen4QSAIndexer(config)

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        attention_context: Any,
    ) -> mx.array:
        batch_size, seq_len, _ = (int(size) for size in x.shape)
        q, gate = mx.split(
            self.q_proj(x).reshape(batch_size, seq_len, self.n_heads, -1),
            2,
            axis=-1,
        )
        gate = gate.reshape(batch_size, seq_len, -1)
        q = self.q_norm(q).transpose(0, 2, 1, 3)
        k = self.k_norm(
            self.k_proj(x).reshape(batch_size, seq_len, self.n_kv_heads, -1)
        ).transpose(0, 2, 1, 3)
        v = (
            self.v_proj(x)
            .reshape(batch_size, seq_len, self.n_kv_heads, -1)
            .transpose(0, 2, 1, 3)
        )
        offsets = positions[:, 0]
        q = mx.fast.rope(
            q,
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offsets,
        )
        k = mx.fast.rope(
            k,
            self.rotary_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=offsets,
        )
        selection = self.indexer(x, positions, attention_context)
        output = attention_context.append_and_attend_sparse(
            q,
            k,
            v,
            scale=self.scale,
            selection=selection,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.o_proj(output * mx.sigmoid(gate))


class Qwen4GatedDeltaNet(nn.Module):
    """Gated DeltaNet linear attention with configurable output gate activation."""

    def __init__(self, config: Qwen4ModelConfig) -> None:
        super().__init__()
        self.num_v_heads = config.linear_num_value_heads
        self.num_k_heads = config.linear_num_key_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.head_k_dim * self.num_k_heads
        self.value_dim = self.head_v_dim * self.num_v_heads
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        d = config.hidden_size

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            padding=0,
            bias=False,
        )
        self.in_proj_qkv = nn.Linear(d, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(d, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(d, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(d, self.num_v_heads, bias=False)
        self.dt_bias = mx.ones((self.num_v_heads,))
        self.A_log = mx.zeros((self.num_v_heads,))
        self.norm = Qwen4RMSNormGated(
            self.head_v_dim,
            activation=config.output_gate_type,
            eps=config.rms_norm_eps,
        )
        self.out_proj = nn.Linear(self.value_dim, d, bias=False)

    def __call__(self, x: mx.array, attention_context: Any) -> mx.array:
        batch_size, seq_len, _ = (int(size) for size in x.shape)
        qkv = self.in_proj_qkv(x)
        z = self.in_proj_z(x).reshape(
            batch_size, seq_len, self.num_v_heads, self.head_v_dim
        )
        b = self.in_proj_b(x)
        a = self.in_proj_a(x)

        conv_input = attention_context.prepare_conv_state(qkv, self.conv_kernel_size)
        attention_context.stage_conv_state(conv_input, self.conv_kernel_size)
        conv_out = nn.silu(self.conv1d(conv_input))

        q, k, v = (
            part.reshape(batch_size, seq_len, heads, dims)
            for part, heads, dims in zip(
                mx.split(conv_out, [self.key_dim, 2 * self.key_dim], axis=-1),
                (self.num_k_heads, self.num_k_heads, self.num_v_heads),
                (self.head_k_dim, self.head_k_dim, self.head_v_dim),
                strict=True,
            )
        )
        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
        state = attention_context.recurrent_state(
            (self.num_v_heads, self.head_v_dim, self.head_k_dim),
            mx.float32,
        )
        output, state = gated_delta_update(
            q,
            k,
            v,
            a,
            b,
            self.A_log,
            self.dt_bias,
            state,
            attention_context.token_mask(seq_len),
            use_kernel=True,
        )
        attention_context.stage_recurrent_state(state)
        output = self.norm(output, z)
        return self.out_proj(output.reshape(batch_size, seq_len, -1))


@dataclass(frozen=True)
class _NGramPrefetchHandle:
    """In-flight SSD read future for one PLE layer's n-gram heads."""

    future: Future[list[tuple[bytes, bytes | None, bytes | None]]]
    unique_counts: tuple[int, ...]
    inverses: tuple[list[int] | None, ...]
    shape: tuple[int, int]


class Qwen4NGramEmbedding(nn.Module):
    """Per-head prime-sized n-gram hash embedding tables with optional SSD offload."""

    def __init__(self, config: Qwen4ModelConfig, *, ple_layer_index: int) -> None:
        super().__init__()
        self.ngram_size = config.ngram_size
        self.heads_per_ngram = config.heads_per_ngram
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.eos_token_id = config.eos_token_id
        head_dim = config.ple_embed_dim // self.ngram_heads

        sizes: list[int] = []
        offsets: list[int] = []
        total = 0
        for head in range(self.ngram_heads):
            global_head = ple_layer_index * self.ngram_heads + head
            size = _nth_prime_after(
                config.ngram_vocab_size_base - 1,
                count=global_head + 1,
            )
            sizes.append(size)
            offsets.append(total)
            total += size
        self.head_vocab_sizes = sizes
        self.ngram_embedding: list[nn.Module] = [
            nn.Embedding(size, head_dim) for size in sizes
        ]

        mults = _ngram_multipliers(
            vocab_size=config.vocab_size,
            ngram_size=self.ngram_size,
            seed=config.seed + _PRIME_1 * ple_layer_index,
        )
        self._mults = mx.array(mults, dtype=mx.int64)
        self._sizes = mx.array(sizes, dtype=mx.int64)
        self._offsets = mx.array(offsets, dtype=mx.int64)
        self._offloaded_store: SafetensorsTensorStore | None = None
        self._offloaded_prefixes: tuple[str, ...] = ()

    def install_offloaded_tables(
        self,
        store: SafetensorsTensorStore,
        layer_index: int,
        quant_for_path: Any,
    ) -> None:
        """Replace in-memory n-gram embedding tables with direct SSD readers."""

        prefixes: list[str] = []
        tables: list[nn.Module] = []
        for head in range(self.ngram_heads):
            prefix = (
                f"model.layers.{layer_index}.ple.ple_embedding.ngram_embedding.{head}"
            )
            prefixes.append(prefix)
            tables.append(
                OffloadedEmbedding(
                    store,
                    prefix,
                    quant_for_path(prefix),
                    bypass_cache=True,
                )
            )
        self.ngram_embedding = tables
        self._offloaded_store = store
        self._offloaded_prefixes = tuple(prefixes)

    def compute_rows(
        self,
        ids: mx.array,
        attention_context: Any,
        token_mask: mx.array | None,
    ) -> mx.array:
        """Compute per-head n-gram row indices and stage trailing token history."""

        if token_mask is not None:
            ids = mx.where(token_mask, ids, self.eos_token_id)
        history_len = self.ngram_size - 1
        history = attention_context.prepare_ngram_history(
            ids,
            history_len,
            self.eos_token_id,
        )
        attention_context.stage_ngram_history(history, history_len)
        tokens = _ngram_tokens(history, self.ngram_size, self.eos_token_id)
        mixed = tokens[0] * self._mults[0]
        rows: list[mx.array] = []
        for step in range(1, self.ngram_size):
            mixed = mx.bitwise_xor(mixed, tokens[step] * self._mults[step])
            lo = (step - 1) * self.heads_per_ngram
            rows.append(mixed[..., None] % self._sizes[lo : lo + self.heads_per_ngram])
        return mx.concatenate(rows, axis=-1)

    def start_prefetch(
        self,
        ids: mx.array,
        attention_context: Any,
        token_mask: mx.array | None,
    ) -> _NGramPrefetchHandle | None:
        """Launch background SSD reads for all heads before earlier layers finish."""

        if self._offloaded_store is None:
            return None
        rows = self.compute_rows(ids, attention_context, token_mask)
        mx.eval(rows)
        batch_size, seq_len, _ = (int(size) for size in rows.shape)
        rows_flat = rows.reshape(-1, self.ngram_heads).tolist()
        unique_per_head: list[list[int]] = []
        counts: list[int] = []
        inverses: list[list[int] | None] = []
        num_tokens = batch_size * seq_len
        for head in range(self.ngram_heads):
            head_ids = [int(entry[head]) for entry in rows_flat]
            if num_tokens == 1:
                unique_per_head.append(head_ids)
                counts.append(1)
                inverses.append(None)
            else:
                unique, inv = _deduplicate_indices(head_ids)
                unique_per_head.append(unique)
                counts.append(len(unique))
                inverses.append(
                    None
                    if len(unique) == num_tokens and inv == list(range(num_tokens))
                    else inv
                )
        future = self._offloaded_store.submit_ngram_reads(
            self._offloaded_prefixes,
            unique_per_head,
        )
        return _NGramPrefetchHandle(
            future=future,
            unique_counts=tuple(counts),
            inverses=tuple(inverses),
            shape=(batch_size, seq_len),
        )

    def consume_prefetch(self, handle: _NGramPrefetchHandle) -> mx.array:
        """Wait for prefetched SSD bytes and dequantize all n-gram heads on Metal."""

        raw_heads = handle.future.result()
        batch_size, seq_len = handle.shape
        parts: list[mx.array] = []
        for table, raw, count, inv in zip(
            self.ngram_embedding,
            raw_heads,
            handle.unique_counts,
            handle.inverses,
            strict=True,
        ):
            assert isinstance(table, OffloadedEmbedding)
            decoded = table.dequantize_raw(raw, count)
            if inv is not None:
                decoded = mx.take(decoded, mx.array(inv, dtype=mx.int32), axis=0)
            parts.append(decoded.reshape(batch_size, seq_len, -1))
        return mx.concatenate(parts, axis=-1)

    def __call__(
        self,
        ids: mx.array,
        attention_context: Any,
        token_mask: mx.array | None,
        prefetch: _NGramPrefetchHandle | None = None,
    ) -> mx.array:
        if prefetch is not None:
            return self.consume_prefetch(prefetch)
        rows = self.compute_rows(ids, attention_context, token_mask)
        return mx.concatenate(
            [table(rows[..., head]) for head, table in enumerate(self.ngram_embedding)],
            axis=-1,
        )


class Qwen4PLELayer(nn.Module):
    """Per-Layer n-gram Embedding injection with gated dilated short convolution."""

    def __init__(self, config: Qwen4ModelConfig, *, ple_layer_index: int) -> None:
        super().__init__()
        self.d = config.hidden_size
        self.hc = config.hc_count
        hc_dim = self.d * self.hc
        self.ple_embedding = Qwen4NGramEmbedding(
            config,
            ple_layer_index=ple_layer_index,
        )
        kernel = config.ple_conv_kernel_size
        dilation = config.ngram_size
        self.short_conv_state_len = (kernel - 1) * dilation
        self.key_proj = nn.Linear(config.ple_embed_dim, hc_dim, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.d, bias=False)
        self.norm_key = Qwen4RMSNorm(hc_dim, group_size=self.d, eps=config.rms_norm_eps)
        self.norm_query = Qwen4RMSNorm(
            hc_dim, group_size=self.d, eps=config.rms_norm_eps
        )
        self.norm_conv = Qwen4RMSNorm(
            hc_dim, group_size=self.d, eps=config.rms_norm_eps
        )
        self.conv1d = nn.Conv1d(
            hc_dim,
            hc_dim,
            kernel_size=kernel,
            groups=hc_dim,
            dilation=dilation,
            bias=False,
        )

    def __call__(
        self,
        hidden: mx.array,
        ids: mx.array,
        attention_context: Any,
        *,
        prefetch: _NGramPrefetchHandle | None = None,
    ) -> mx.array:
        seq_len = int(hidden.shape[1])
        token_mask = attention_context.token_mask(seq_len)
        emb = self.ple_embedding(ids, attention_context, token_mask, prefetch=prefetch)

        key = self.norm_key(self.key_proj(emb))
        key = key.reshape(*key.shape[:-1], self.hc, self.d)
        value = self.value_proj(emb)
        query = self.norm_query(hidden)
        query = query.reshape(*query.shape[:-1], self.hc, self.d)

        gate = (key * query).sum(axis=-1, keepdims=True) / math.sqrt(self.d)
        gate = mx.sqrt(mx.maximum(mx.abs(gate), 1e-6)) * mx.sign(gate)
        gated = (mx.sigmoid(gate) * value[..., None, :]).reshape(*hidden.shape)
        if token_mask is not None:
            gated = mx.where(token_mask[..., None], gated, 0)

        conv_input = attention_context.prepare_ple_conv_state(
            self.norm_conv(gated),
            self.short_conv_state_len,
        )
        attention_context.stage_ple_conv_state(conv_input, self.short_conv_state_len)
        return gated + nn.silu(self.conv1d(conv_input))


class Qwen4DecoderLayer(nn.Module):
    """Qwen4 decoder layer combining optional PLE, attention, MoE, and hyper-connections."""

    def __init__(self, config: Qwen4ModelConfig, layer_index: int) -> None:
        super().__init__()
        self.layer_type = config.layer_types[layer_index]
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen4GatedDeltaNet(config)
        else:
            self.self_attn = Qwen4Attention(config)
        self.mlp = Qwen4SparseMoeBlock(config)
        if layer_index + 1 in config.ple_layer_ids:
            ple_index = config.ple_layer_ids.index(layer_index + 1)
            self.ple: Qwen4PLELayer | None = Qwen4PLELayer(
                config,
                ple_layer_index=ple_index,
            )
        else:
            self.ple = None
        self.attn_hyper_connection = Qwen4GatedResidual(config)
        self.mlp_hyper_connection = Qwen4GatedResidual(config)

    def __call__(
        self,
        h: mx.array,
        positions: mx.array,
        attention_context: Any,
        ids: mx.array,
        *,
        ple_prefetch: _NGramPrefetchHandle | None = None,
    ) -> mx.array:
        if self.ple is not None:
            h = h + self.ple(h, ids, attention_context, prefetch=ple_prefetch)

        x, inject = self.attn_hyper_connection(h)
        if self.layer_type == "linear_attention":
            x = self.linear_attn(x, attention_context)
        else:
            x = self.self_attn(x, positions, attention_context)
        h = _inject(h, x, inject)

        x, inject = self.mlp_hyper_connection(h)
        return _inject(h, self.mlp(x), inject)


class Qwen4Backbone(nn.Module):
    """Qwen4-MoE hybrid decoder backbone with overlapped Engram prefetch."""

    def __init__(self, config: Qwen4ModelConfig) -> None:
        super().__init__()
        self.hc = config.hc_count
        self.embed_tokens: nn.Module = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
        )
        self.layers = [
            Qwen4DecoderLayer(config, index)
            for index in range(config.num_hidden_layers)
        ]
        self.hyper_connection_mixer = Qwen4GatedResidual(config, use_combine=False)
        self._ple_layer_indices = tuple(
            index for index, layer in enumerate(self.layers) if layer.ple is not None
        )

    def __call__(
        self,
        inputs: mx.array,
        positions: mx.array,
        layer_attention: tuple[Any, ...],
    ) -> mx.array:
        if len(layer_attention) != len(self.layers):
            raise ValueError("Qwen4 requires one attention context per layer")
        seq_len = int(inputs.shape[1])
        prefetches: dict[int, _NGramPrefetchHandle] = {}
        for ple_layer_idx in self._ple_layer_indices:
            ple_layer = self.layers[ple_layer_idx].ple
            if ple_layer is not None:
                ctx = layer_attention[ple_layer_idx]
                handle = ple_layer.ple_embedding.start_prefetch(
                    inputs,
                    ctx,
                    ctx.token_mask(seq_len),
                )
                if handle is not None:
                    prefetches[ple_layer_idx] = handle

        h = mx.tile(self.embed_tokens(inputs), (1, 1, self.hc))
        for index, (layer, attention_context) in enumerate(
            zip(self.layers, layer_attention, strict=True)
        ):
            h = layer(
                h,
                positions,
                attention_context,
                inputs,
                ple_prefetch=prefetches.get(index),
            )
        mixed = self.hyper_connection_mixer(h)
        assert isinstance(mixed, mx.array)
        return mixed


class Qwen4MoeForCausalLM(nn.Module):
    """Qwen4-MoE causal language model compatible with native MLX execution."""

    def __init__(self, config: Qwen4ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.model = Qwen4Backbone(config)
        self._store: SafetensorsTensorStore | None = None
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def __call__(
        self,
        input_ids: mx.array,
        positions: mx.array,
        forward_batch: ForwardBatch,
    ) -> mx.array:
        hidden = self.model(input_ids, positions, forward_batch.layer_attention)
        hidden = select_logits_positions(hidden, forward_batch)
        if self.config.tie_word_embeddings:
            embed = self.model.embed_tokens
            assert isinstance(embed, nn.Embedding)
            return embed.as_linear(hidden)
        return self.lm_head(hidden)


def parse_qwen4_config(payload: dict[str, Any]) -> Qwen4ModelConfig:
    """Parse and validate a Qwen4-MoE Hugging Face ``config.json``."""

    architectures = payload.get("architectures")
    architecture = (
        architectures[0] if isinstance(architectures, list) and architectures else None
    )
    if architecture != ARCHITECTURE_CLASS:
        raise ValueError(f"expected architectures[0]={ARCHITECTURE_CLASS!r}")
    model_type = str(payload.get("model_type"))
    if model_type not in _ACCEPTED_MODEL_TYPES:
        raise ValueError(f"unsupported Qwen4 model_type {model_type!r}")
    text = payload.get("text_config")
    if not isinstance(text, dict):
        text = payload
    quantization = payload.get("quantization") or payload.get("quantization_config")

    required = (
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "num_experts",
        "num_experts_per_tok",
        "moe_intermediate_size",
        "shared_expert_intermediate_size",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "ngram_vocab_size_base",
    )
    for name in required:
        if name not in text:
            raise ValueError(f"missing Qwen4 text_config.{name}")

    if text.get("norm_topk_prob", True) is False:
        raise ValueError("native-mlx requires Qwen4 norm_topk_prob=True")

    hidden = int(text["hidden_size"])
    num_layers = int(text["num_hidden_layers"])
    heads = int(text["num_attention_heads"])
    kv_heads = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    if (
        hidden <= 0
        or num_layers <= 0
        or heads <= 0
        or kv_heads <= 0
        or heads % kv_heads
        or head_dim <= 0
    ):
        raise ValueError("invalid Qwen4 attention dimensions")

    k_heads = int(text["linear_num_key_heads"])
    v_heads = int(text["linear_num_value_heads"])
    if k_heads <= 0 or v_heads <= 0 or v_heads % k_heads:
        raise ValueError("invalid Qwen4 Gated DeltaNet head dimensions")

    raw_layer_types = text.get("layer_types")
    if raw_layer_types:
        if not isinstance(raw_layer_types, list) or len(raw_layer_types) != num_layers:
            raise ValueError("Qwen4 layer_types length must match num_hidden_layers")
        normalized_types: list[str] = []
        for entry in raw_layer_types:
            if entry in ("full_attention", "indexed_attention"):
                normalized_types.append("full_attention")
            elif entry == "linear_attention":
                normalized_types.append("linear_attention")
            else:
                raise ValueError(f"unsupported Qwen4 layer_type {entry!r}")
        layer_types = tuple(normalized_types)
    else:
        interval = int(text.get("full_attention_interval", 4))
        if interval <= 0:
            raise ValueError("invalid Qwen4 full_attention_interval")
        layer_types = tuple(
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(num_layers)
        )
    if "full_attention" not in layer_types:
        raise ValueError("Qwen4 requires at least one full_attention layer")

    rope = text.get("rope_parameters") or {}
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type != "default":
        raise ValueError(f"native-mlx does not implement Qwen4 rope {rope_type!r}")
    partial = float(
        rope.get("partial_rotary_factor", text.get("partial_rotary_factor", 0.25))
    )
    if not 0 < partial <= 1 or int(head_dim * partial) % 2:
        raise ValueError("invalid Qwen4 partial_rotary_factor")

    raw_eos = text.get("eos_token_id", payload.get("eos_token_id"))
    if isinstance(raw_eos, list):
        if not raw_eos:
            raise ValueError("Qwen4 eos_token_id list is empty")
        eos_token_id = int(raw_eos[0])
    elif raw_eos is not None:
        eos_token_id = int(raw_eos)
    else:
        raise ValueError("missing Qwen4 eos_token_id")

    ngram_size = int(text.get("ngram_size", 3))
    heads_per_ngram = int(text.get("heads_per_ngram", 8))
    ple_embed_dim = int(text.get("ple_embed_dim", hidden))
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    if ngram_size < 2 or heads_per_ngram <= 0 or ple_embed_dim % ngram_heads:
        raise ValueError("invalid Qwen4 n-gram embedding geometry")

    indexer_budget = int(text.get("indexer_budget", 2048))
    indexer_compress_ratio = int(text.get("indexer_compress_ratio", 4))
    if (
        indexer_budget <= 0
        or indexer_compress_ratio <= 0
        or indexer_budget % indexer_compress_ratio
    ):
        raise ValueError("invalid Qwen4 indexer budget geometry")

    output_gate_type = str(
        text.get("output_gate_type") or text.get("hidden_act") or "silu"
    )
    if output_gate_type not in {"sigmoid", "silu"}:
        raise ValueError(f"unsupported Qwen4 output_gate_type {output_gate_type!r}")

    return Qwen4ModelConfig(
        architecture_class=ARCHITECTURE_CLASS,
        model_type=model_type,
        vocab_size=int(text["vocab_size"]),
        hidden_size=hidden,
        num_hidden_layers=num_layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
        max_position_embeddings=int(text.get("max_position_embeddings", 1_048_576)),
        rope_theta=float(rope.get("rope_theta", text.get("rope_theta", 10_000_000))),
        partial_rotary_factor=partial,
        eos_token_id=eos_token_id,
        num_experts=int(text["num_experts"]),
        num_experts_per_tok=int(text["num_experts_per_tok"]),
        moe_intermediate_size=int(text["moe_intermediate_size"]),
        shared_expert_intermediate_size=int(text["shared_expert_intermediate_size"]),
        linear_num_key_heads=k_heads,
        linear_num_value_heads=v_heads,
        linear_key_head_dim=int(text["linear_key_head_dim"]),
        linear_value_head_dim=int(text["linear_value_head_dim"]),
        linear_conv_kernel_dim=int(text["linear_conv_kernel_dim"]),
        output_gate_type=output_gate_type,
        hc_count=int(text.get("hc_count", 4)),
        hc_lowrank=int(text.get("hc_lowrank", 256)),
        indexer_n_heads=int(text.get("indexer_n_heads", 4)),
        indexer_kv_heads=int(text.get("indexer_kv_heads", 1)),
        indexer_head_dim=int(text.get("indexer_head_dim", 128)),
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=int(text["ngram_vocab_size_base"]),
        ple_embed_dim=ple_embed_dim,
        ple_layer_ids=tuple(int(i) for i in text.get("ple_layer_ids", ())),
        ple_conv_kernel_size=int(text.get("ple_conv_kernel_size", 4)),
        seed=int(text.get("seed", 1234)),
        layer_types=layer_types,
        tie_word_embeddings=bool(
            text.get("tie_word_embeddings", payload.get("tie_word_embeddings", False))
        ),
        quantization=quantization if isinstance(quantization, dict) else None,
    )


class Qwen4WeightAdapter:
    """Map Qwen4 language-model tensors into canonical native names."""

    def build_plan(self, index: WeightIndex) -> WeightMappingPlan:
        entries: list[WeightMappingEntry] = []
        for name, source_file in index.weight_map.items():
            canonical = _canonicalize_qwen4_name(name)
            if canonical is None:
                continue
            entries.append(
                WeightMappingEntry(
                    canonical_name=canonical,
                    source_name=name,
                    source_file=source_file,
                )
            )
        if not entries:
            raise WeightMappingBug("Qwen4 checkpoint produced empty mapping plan")
        return WeightMappingPlan(
            architecture_class=ARCHITECTURE_CLASS,
            source_files=index.source_files,
            entries=tuple(entries),
        )


def build_qwen4_model(
    config: Qwen4ModelConfig,
    weights: list[tuple[str, Any]],
) -> Qwen4MoeForCausalLM:
    """Construct, quantize, attach SSD stores, and load Qwen4-MoE weights."""

    store: SafetensorsTensorStore | None = None
    tensor_weights: list[tuple[str, mx.array]] = []
    for name, value in weights:
        if name == STORE_WEIGHT_KEY:
            assert isinstance(value, SafetensorsTensorStore)
            store = value
        else:
            tensor_weights.append((name, value))

    tensor_weights = _prepare_weights(tensor_weights)
    model = Qwen4MoeForCausalLM(config)
    model._store = store

    quant_for_path = _quant_spec_resolver(config, store, tensor_weights)
    if store is not None:
        residency = store.residency
        if residency.offload_embed and store.has_tensor("model.embed_tokens.weight"):
            model.model.embed_tokens = OffloadedEmbedding(
                store,
                "model.embed_tokens",
                quant_for_path("model.embed_tokens"),
            )
        if residency.offload_engram:
            for layer_index, layer in enumerate(model.model.layers):
                if layer.ple is not None:
                    layer.ple.ple_embedding.install_offloaded_tables(
                        store,
                        layer_index,
                        quant_for_path,
                    )
        for layer_index in residency.offloaded_moe_layers:
            if 0 <= layer_index < len(model.model.layers):
                prefix = f"model.layers.{layer_index}.mlp.switch_mlp"
                model.model.layers[layer_index].mlp.switch_mlp = OffloadedSwitchGLU(
                    store,
                    prefix,
                    gate_quant=quant_for_path(f"{prefix}.gate_proj"),
                    up_quant=quant_for_path(f"{prefix}.up_proj"),
                    down_quant=quant_for_path(f"{prefix}.down_proj"),
                    cache_capacity=residency.moe_cache_experts,
                )

    _quantize_resident_modules(model, config, tensor_weights)
    model.load_weights(tensor_weights, strict=True)
    model.eval()
    mx.eval(model.parameters())
    model.resolved_config = replace(config, kv_cache_dtype=_kv_dtype_name(model))
    return model


def _prepare_weights(
    weights: list[tuple[str, mx.array]],
) -> list[tuple[str, mx.array]]:
    prepared: list[tuple[str, mx.array]] = []
    for name, value in weights:
        if (
            name.endswith("conv1d.weight")
            and value.ndim == 3
            and int(value.shape[1]) == 1
        ):
            value = value.transpose(0, 2, 1)
        prepared.append((name, value))
    return prepared


def _quant_spec_resolver(
    config: Qwen4ModelConfig,
    store: SafetensorsTensorStore | None,
    tensor_weights: list[tuple[str, mx.array]],
) -> Any:
    base = config.quantization
    weight_names = {name for name, _ in tensor_weights}

    def resolve(path: str) -> QuantSpec | None:
        if base is None:
            return None
        has_scales = f"{path}.scales" in weight_names or (
            store is not None and store.has_tensor(f"{path}.scales")
        )
        if not has_scales:
            return None
        override = base.get(path) if isinstance(base.get(path), dict) else base
        return QuantSpec(
            group_size=int(override["group_size"]),
            bits=int(override["bits"]),
            mode=str(override.get("mode", "affine")),
        )

    return resolve


def _quantize_resident_modules(
    model: nn.Module,
    config: Qwen4ModelConfig,
    weights: list[tuple[str, mx.array]],
) -> None:
    if config.quantization is None:
        return
    weight_names = {name for name, _ in weights}
    base = config.quantization

    def class_predicate(path: str, module: nn.Module) -> bool | dict[str, Any]:
        if not hasattr(module, "to_quantized"):
            return False
        if f"{path}.scales" not in weight_names:
            return False
        override = base.get(path) if isinstance(base.get(path), dict) else base
        return {
            "group_size": int(override["group_size"]),
            "bits": int(override["bits"]),
            "mode": str(override.get("mode", "affine")),
        }

    nn.quantize(model, class_predicate=class_predicate)


def _kv_dtype_name(model: Qwen4MoeForCausalLM) -> str:
    hidden = model.model.embed_tokens(mx.array([[0]], dtype=mx.int32))
    hyper = mx.tile(hidden, (1, 1, model.config.hc_count))
    layer_idx = model.config.full_attention_layers[0]
    layer = model.model.layers[layer_idx]
    mixed, _ = layer.attn_hyper_connection(hyper)
    probe = layer.self_attn.k_proj(mixed)
    dtype = (mx.zeros((1,), hidden.dtype) + mx.zeros((1,), probe.dtype)).dtype
    if dtype not in _KV_DTYPES:
        raise ValueError(f"unsupported Qwen4 activation dtype {dtype}")
    return _KV_DTYPES[dtype]


def _canonicalize_qwen4_name(source_name: str) -> str | None:
    name = source_name
    for prefix in _LANGUAGE_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            if prefix == "model.language_model.":
                name = "model." + name
            break
    if name.startswith(_IGNORED_PREFIXES) or source_name.startswith(_IGNORED_PREFIXES):
        return None
    if name.endswith(_NGRAM_CONSTANTS):
        return None
    if _CANONICAL_RE.match(name) is None:
        raise WeightMappingBug(f"Qwen4 has no mapping rule for tensor {source_name!r}")
    return name


@mx.compile
def _rms_norm_gated(
    x: mx.array,
    weight: mx.array,
    gate: mx.array,
    eps: float,
    use_sigmoid: bool,
) -> mx.array:
    normed = mx.fast.rms_norm(x, weight, eps=eps)
    act = (
        mx.sigmoid(gate.astype(mx.float32))
        if use_sigmoid
        else nn.silu(gate.astype(mx.float32))
    )
    return (normed * act).astype(x.dtype)


@mx.compile
def _grouped_rms_norm(
    x: mx.array,
    weight: mx.array,
    group_size: int,
    eps: float,
) -> mx.array:
    shape = x.shape
    grouped = x.reshape(*shape[:-1], -1, group_size)
    return mx.fast.rms_norm(grouped, None, eps=eps).reshape(shape) * weight


@mx.compile
def _gated_residual_down_act(down_lowrank: mx.array, hc: int) -> mx.array:
    return nn.silu(down_lowrank / hc)


@mx.compile
def _gated_residual_mix(
    w_up: mx.array,
    normed: mx.array,
    hc: int,
    d: int,
) -> mx.array:
    w = mx.sigmoid(w_up).reshape(*w_up.shape[:-1], hc, d)
    return (w * normed.reshape(*normed.shape[:-1], hc, d)).mean(axis=-2)


@mx.compile
def _gated_residual_inject_gate(down_tail: mx.array, hc: int) -> mx.array:
    return 2.0 * mx.sigmoid(down_tail / hc)


@mx.compile
def _inject(hyper: mx.array, x: mx.array, inject: mx.array) -> mx.array:
    return hyper + (x[..., None, :] * inject[..., None]).reshape(*x.shape[:-1], -1)


def _ngram_tokens(
    history: mx.array,
    ngram_size: int,
    eos_token_id: int,
) -> list[mx.array]:
    new = int(history.shape[1]) - (ngram_size - 1)
    tokens = [
        history[:, ngram_size - 1 :],
        history[:, ngram_size - 2 : ngram_size - 2 + new],
    ]
    for step in range(2, ngram_size):
        older = history[:, ngram_size - 1 - step : ngram_size - 1 - step + new]
        tokens.append(mx.where(tokens[-1] == eos_token_id, eos_token_id, older))
    return tokens


def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    *_, m = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], indices[order], inv_order


def _scatter_unsort(
    x: mx.array, inv_order: mx.array, shape: tuple[int, ...]
) -> mx.array:
    x = x[inv_order]
    return mx.unflatten(x, 0, shape)


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % d for d in range(3, math.isqrt(value) + 1, 2))


def _nth_prime_after(start: int, *, count: int) -> int:
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


def _splitmix64(value: int) -> int:
    value = (value + _GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _M1) & _MASK64
    value = ((value ^ (value >> 27)) * _M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _ngram_multipliers(
    *,
    vocab_size: int,
    ngram_size: int,
    seed: int,
) -> list[int]:
    half = max(1, ((1 << 63) - 1) // max(vocab_size, 1) // 2)
    return [
        2 * (_splitmix64((seed + _GAMMA * (i + 1)) & _MASK64) % half) + 1
        for i in range(ngram_size)
    ]


EntryClass = Qwen4MoeForCausalLM

__all__ = [
    "ARCHITECTURE_CLASS",
    "EntryClass",
    "Qwen4ModelConfig",
    "Qwen4MoeForCausalLM",
    "Qwen4WeightAdapter",
    "build_qwen4_model",
    "load_qwen4_weight_index",
    "load_qwen4_weights",
    "parse_qwen4_config",
]
