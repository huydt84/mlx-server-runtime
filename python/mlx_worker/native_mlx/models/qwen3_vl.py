"""Qwen3-VL native MLX architecture implementation."""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

from ...ipc import ChatCompletionRequest, ChatMessage, ImageContent, TextContent
from ..activations import swiglu
from ..interfaces import (
    ForwardBatch,
    ForwardMode,
    LayerAttentionContext,
    MultimodalPrompt,
    MultimodalState,
    select_logits_positions,
)
from ..mapping import (
    WeightIndex,
    WeightMappingBug,
    WeightMappingEntry,
    WeightMappingPlan,
)
from ..vision.kernels import (
    apply_mrope_3d_interleaved_metal,
    apply_vision_qkv_rope_2d_hsd_metal,
    build_varlen_q_blocks,
    varlen_attention_metal,
)
from ..vision.metal_preprocess import preprocess_qwen3_vl_metal
from ..vision.preprocess import (
    DecodedImage,
    Qwen3VLImageConfig,
    _pil_preprocess_qwen3_vl_single,
    build_multimodal_prefix_keys,
    decode_image_sources,
    load_qwen3_vl_image_config,
    smart_resize_image,
)
from ..vision.vision_cache import VisionFeatureCache, vision_cache_bytes_from_env


@dataclass(frozen=True)
class Qwen3VLVisionConfig:
    """Vision tower fields for Qwen3-VL."""

    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    in_channels: int
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int
    out_hidden_size: int
    num_position_embeddings: int
    deepstack_visual_indexes: tuple[int, ...]


@dataclass(frozen=True)
class Qwen3VLModelConfig:
    """Combined text and vision config for Qwen3-VL."""

    architecture_class: str
    model_type: str
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_hidden_layers: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    mrope_section: tuple[int, int, int]
    mrope_interleaved: bool
    tie_word_embeddings: bool
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    vision_config: Qwen3VLVisionConfig
    quantization: dict[str, Any] | None
    kv_cache_dtype: str = "float16"


def _rotate_half(x: mx.array) -> mx.array:
    mid = x.shape[-1] // 2
    return mx.concatenate([-x[..., mid:], x[..., :mid]], axis=-1)


def _interleaved_position_selector(
    mrope_section: Sequence[int], freq_dim: int
) -> mx.array:
    selector = [0] * freq_dim
    for dim, offset in enumerate((1, 2), start=1):
        for idx in range(offset, min(int(mrope_section[dim]) * 3, freq_dim), 3):
            selector[idx] = dim
    return mx.array(selector, dtype=mx.int32)


def _chunked_position_selector(mrope_section: Sequence[int], freq_dim: int) -> mx.array:
    selector = [0] * freq_dim
    offset = int(mrope_section[0])
    for dim, length in enumerate(mrope_section[1:], start=1):
        for idx in range(offset, min(offset + int(length), freq_dim)):
            selector[idx] = dim
        offset += int(length)
    return mx.array(selector, dtype=mx.int32)


def _apply_vision_rope_ref(tensor: mx.array, freqs: mx.array) -> mx.array:
    orig_dtype = tensor.dtype
    cos = mx.tile(mx.cos(freqs)[:, None, :], (1, 1, 2))
    sin = mx.tile(mx.sin(freqs)[:, None, :], (1, 1, 2))
    out = (tensor * cos) + (_rotate_half(tensor) * sin)
    return out.astype(orig_dtype)


class Qwen3VLPatchEmbed(nn.Module):
    """3D convolutional patch embedder for Qwen3-VL."""

    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.patch_size = config.patch_size
        self.temporal_patch_size = config.temporal_patch_size
        self.in_channels = config.in_channels
        self.hidden_size = config.hidden_size
        kernel = [config.temporal_patch_size, config.patch_size, config.patch_size]
        self.proj = nn.Conv3d(
            config.in_channels,
            config.hidden_size,
            kernel_size=kernel,
            stride=kernel,
            bias=True,
        )
        self._linear_weight: mx.array | None = None

    def precompute_linear_weight(self) -> None:
        """Flatten stride-equal Conv3d weights into a dense GEMM matrix."""

        self._linear_weight = self.proj.weight.moveaxis(4, 1).reshape(
            self.hidden_size, -1
        )

    def __call__(self, hidden_states: mx.array) -> mx.array:
        if self._linear_weight is not None:
            return hidden_states @ self._linear_weight.T + self.proj.bias
        hidden_states = hidden_states.reshape(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ).moveaxis(1, 4)
        return self.proj(hidden_states).reshape(-1, self.hidden_size)


class Qwen3VLPatchMerger(nn.Module):
    """Spatial 2x2 patch merger projecting vision features to text hidden size."""

    def __init__(
        self, config: Qwen3VLVisionConfig, *, use_postshuffle_norm: bool = False
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(
            self.hidden_size if use_postshuffle_norm else config.hidden_size,
            eps=1e-6,
        )
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def __call__(self, x: mx.array) -> mx.array:
        normed = self.norm(
            x.reshape(-1, self.hidden_size) if self.use_postshuffle_norm else x
        ).reshape(-1, self.hidden_size)
        return self.linear_fc2(self.act_fn(self.linear_fc1(normed)))


class Qwen3VLVisionAttention(nn.Module):
    """Bidirectional packed self-attention for Qwen3-VL ViT blocks."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def __call__(
        self,
        x: mx.array,
        split_points: tuple[int, ...],
        rotary_pos_emb: mx.array,
        *,
        cu_seqlens: mx.array | None = None,
        q_blocks: mx.array | None = None,
        qkv_rope_hsd_fn: Any | None = None,
        rope_fn: Any | None = None,
        varlen_attn_fn: Any | None = None,
    ) -> mx.array:
        seq_len = x.shape[0]
        qkv_raw = self.qkv(x)
        if qkv_rope_hsd_fn is not None:
            q_hsd, k_hsd, v_hsd = qkv_rope_hsd_fn(
                qkv_raw, rotary_pos_emb, self.num_heads, self.head_dim
            )
            if varlen_attn_fn is not None and cu_seqlens is not None:
                out = varlen_attn_fn(
                    q_hsd,
                    k_hsd,
                    v_hsd,
                    cu_seqlens,
                    scale=self.scale,
                    q_blocks=q_blocks,
                    layout="hsd",
                )
                return self.proj(out.reshape(seq_len, -1))
            q = q_hsd[None]
            k = k_hsd[None]
            v = v_hsd[None]
        else:
            qkv = qkv_raw.reshape(seq_len, 3, self.num_heads, self.head_dim)
            q = qkv[:, 0, :, :]
            k = qkv[:, 1, :, :]
            v = qkv[:, 2, :, :]
            if rope_fn is not None:
                q, k = rope_fn(q, k, rotary_pos_emb)
            else:
                q = _apply_vision_rope_ref(q, rotary_pos_emb)
                k = _apply_vision_rope_ref(k, rotary_pos_emb)
            if varlen_attn_fn is not None and cu_seqlens is not None:
                out = varlen_attn_fn(
                    q,
                    k,
                    v,
                    cu_seqlens,
                    scale=self.scale,
                    q_blocks=q_blocks,
                    layout="shd",
                )
                return self.proj(out.reshape(seq_len, -1))
            q = q.transpose(1, 0, 2)[None]
            k = k.transpose(1, 0, 2)[None]
            v = v.transpose(1, 0, 2)[None]
        if not split_points:
            out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        else:
            q_parts = mx.split(q, list(split_points), axis=2)
            k_parts = mx.split(k, list(split_points), axis=2)
            v_parts = mx.split(v, list(split_points), axis=2)
            parts = [
                mx.fast.scaled_dot_product_attention(qi, ki, vi, scale=self.scale)
                for qi, ki, vi in zip(q_parts, k_parts, v_parts, strict=True)
            ]
            out = mx.concatenate(parts, axis=2)
        out = out[0].transpose(1, 0, 2).reshape(seq_len, -1)
        return self.proj(out)


class Qwen3VLVisionMLP(nn.Module):
    """GELU feed-forward block for Qwen3-VL ViT."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.linear_fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.linear_fc2 = nn.Linear(hidden_dim, dim, bias=True)
        self.act_fn = nn.GELU(approx="tanh")

    def __call__(self, x: mx.array) -> mx.array:
        return self.linear_fc2(self.act_fn(self.linear_fc1(x)))


class Qwen3VLVisionBlock(nn.Module):
    """Transformer encoder block for Qwen3-VL ViT."""

    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.norm2 = nn.LayerNorm(config.hidden_size, eps=1e-6)
        self.attn = Qwen3VLVisionAttention(config.hidden_size, config.num_heads)
        self.mlp = Qwen3VLVisionMLP(config.hidden_size, config.intermediate_size)

    def __call__(
        self,
        hidden_states: mx.array,
        split_points: tuple[int, ...],
        rotary_pos_emb: mx.array,
        *,
        cu_seqlens: mx.array | None = None,
        q_blocks: mx.array | None = None,
        qkv_rope_hsd_fn: Any | None = None,
        rope_fn: Any | None = None,
        varlen_attn_fn: Any | None = None,
    ) -> mx.array:
        hidden_states = hidden_states + self.attn(
            self.norm1(hidden_states),
            split_points,
            rotary_pos_emb,
            cu_seqlens=cu_seqlens,
            q_blocks=q_blocks,
            qkv_rope_hsd_fn=qkv_rope_hsd_fn,
            rope_fn=rope_fn,
            varlen_attn_fn=varlen_attn_fn,
        )
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Qwen3VLVisionTower(nn.Module):
    """Dynamic-resolution Qwen3-VL vision encoder with DeepStack taps."""

    def __init__(self, config: Qwen3VLVisionConfig) -> None:
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = Qwen3VLPatchEmbed(config)
        head_dim = config.hidden_size // config.num_heads
        self._rot_dim = head_dim // 2
        self._inv_freq = 1.0 / (
            10000.0
            ** (mx.arange(0, self._rot_dim, 2, dtype=mx.float32) / self._rot_dim)
        )
        self.pos_embed = nn.Embedding(
            config.num_position_embeddings, config.hidden_size
        )
        self.num_grid_per_side = math.isqrt(config.num_position_embeddings)
        self.blocks = [Qwen3VLVisionBlock(config) for _ in range(config.depth)]
        self.merger = Qwen3VLPatchMerger(config, use_postshuffle_norm=False)
        self.deepstack_visual_indexes = config.deepstack_visual_indexes
        self.deepstack_merger_list = [
            Qwen3VLPatchMerger(config, use_postshuffle_norm=True)
            for _ in range(len(config.deepstack_visual_indexes))
        ]
        self._qkv_rope_hsd_fn: Any | None = None
        self._vision_rope_fn: Any | None = None
        self._varlen_attn_fn: Any | None = None
        self._force_varlen_attn: bool = False

    def rot_pos_emb(self, grids: Sequence[tuple[int, int, int]]) -> mx.array:
        """Compute 2D rotary frequency table for packed image patches."""

        merge = self.spatial_merge_size
        max_hw = max(max(h, w) for _, h, w in grids)
        seq = mx.arange(max_hw, dtype=mx.float32)
        freq_table = seq[:, None] * self._inv_freq[None, :]
        h_parts: list[mx.array] = []
        w_parts: list[mx.array] = []
        for t, h, w in grids:
            mh, mw = h // merge, w // merge
            row_idx = (
                mx.arange(mh, dtype=mx.int32)[:, None, None, None] * merge
                + mx.arange(merge, dtype=mx.int32)[None, None, :, None]
            )
            col_idx = (
                mx.arange(mw, dtype=mx.int32)[None, :, None, None] * merge
                + mx.arange(merge, dtype=mx.int32)[None, None, None, :]
            )
            row_flat = mx.broadcast_to(row_idx, (mh, mw, merge, merge)).reshape(-1)
            col_flat = mx.broadcast_to(col_idx, (mh, mw, merge, merge)).reshape(-1)
            if t > 1:
                row_flat = mx.tile(row_flat, (t,))
                col_flat = mx.tile(col_flat, (t,))
            h_parts.append(row_flat)
            w_parts.append(col_flat)
        h_pos = mx.concatenate(h_parts, axis=0) if len(h_parts) > 1 else h_parts[0]
        w_pos = mx.concatenate(w_parts, axis=0) if len(w_parts) > 1 else w_parts[0]
        return mx.concatenate([freq_table[h_pos], freq_table[w_pos]], axis=-1)

    def fast_pos_embed_interpolate(
        self, grids: Sequence[tuple[int, int, int]]
    ) -> mx.array:
        """Bilinearly interpolate learned 2D patch position embeddings."""

        side = self.num_grid_per_side
        merge = self.spatial_merge_size
        per_image: list[mx.array] = []
        for t, h, w in grids:
            h_idxs = mx.linspace(0, side - 1, h)
            w_idxs = mx.linspace(0, side - 1, w)
            h_floor = h_idxs.astype(mx.int32)
            w_floor = w_idxs.astype(mx.int32)
            h_ceil = mx.minimum(h_floor + 1, side - 1)
            w_ceil = mx.minimum(w_floor + 1, side - 1)
            dh = h_idxs - h_floor.astype(mx.float32)
            dw = w_idxs - w_floor.astype(mx.float32)
            base_h = h_floor * side
            base_h_ceil = h_ceil * side
            idx = mx.stack(
                [
                    (base_h[:, None] + w_floor[None, :]).reshape(-1),
                    (base_h[:, None] + w_ceil[None, :]).reshape(-1),
                    (base_h_ceil[:, None] + w_floor[None, :]).reshape(-1),
                    (base_h_ceil[:, None] + w_ceil[None, :]).reshape(-1),
                ],
                axis=0,
            )
            weights = mx.stack(
                [
                    ((1.0 - dh)[:, None] * (1.0 - dw)[None, :]).reshape(-1),
                    ((1.0 - dh)[:, None] * dw[None, :]).reshape(-1),
                    (dh[:, None] * (1.0 - dw)[None, :]).reshape(-1),
                    (dh[:, None] * dw[None, :]).reshape(-1),
                ],
                axis=0,
            )
            embeds = self.pos_embed(idx)
            w_cast = weights.astype(embeds.dtype)[:, :, None]
            interp = (
                embeds[0] * w_cast[0]
                + embeds[1] * w_cast[1]
                + embeds[2] * w_cast[2]
                + embeds[3] * w_cast[3]
            )
            if t > 1:
                interp = mx.tile(interp, (t, 1))
            dim = interp.shape[-1]
            interp = (
                interp.reshape(t, h // merge, merge, w // merge, merge, dim)
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, dim)
            )
            per_image.append(interp)
        return mx.concatenate(per_image, axis=0) if len(per_image) > 1 else per_image[0]

    def __call__(
        self,
        pixel_values: mx.array,
        grids: Sequence[tuple[int, int, int]],
    ) -> tuple[mx.array, tuple[mx.array, ...]]:
        dtype = self.patch_embed.proj.weight.dtype
        hidden_states = self.patch_embed(pixel_values.astype(dtype))
        hidden_states = hidden_states + self.fast_pos_embed_interpolate(grids)
        rotary_pos_emb = self.rot_pos_emb(grids)
        rotary_cos_sin = (
            (mx.cos(rotary_pos_emb), mx.sin(rotary_pos_emb))
            if self._qkv_rope_hsd_fn is not None
            else None
        )
        seqlens: list[int] = []
        for t, h, w in grids:
            seqlens.extend([h * w] * t)
        cu: list[int] = [0]
        running = 0
        for length in seqlens:
            running += length
            cu.append(running)
        split_points = tuple(cu[1:-1])
        use_varlen = self._varlen_attn_fn is not None and (
            self._force_varlen_attn or len(split_points) >= 16
        )
        cu_arr = mx.array(cu, dtype=mx.int32) if use_varlen else None
        q_blocks = build_varlen_q_blocks(cu) if use_varlen else None
        active_varlen = self._varlen_attn_fn if use_varlen else None
        deepstack_map = {
            layer_idx: slot
            for slot, layer_idx in enumerate(self.deepstack_visual_indexes)
        }
        deepstack_features: list[mx.array] = []
        for layer_idx, block in enumerate(self.blocks):
            hidden_states = block(
                hidden_states,
                split_points,
                rotary_cos_sin if rotary_cos_sin is not None else rotary_pos_emb,
                cu_seqlens=cu_arr,
                q_blocks=q_blocks,
                qkv_rope_hsd_fn=self._qkv_rope_hsd_fn,
                rope_fn=self._vision_rope_fn,
                varlen_attn_fn=active_varlen,
            )
            slot = deepstack_map.get(layer_idx)
            if slot is not None:
                deepstack_features.append(
                    self.deepstack_merger_list[slot](hidden_states)
                )
        merged = self.merger(hidden_states)
        return merged, tuple(deepstack_features)


class Qwen3VLAttention(nn.Module):
    """Qwen3-VL text attention with q/k RMSNorm and interleaved 3D M-RoPE."""

    def __init__(self, config: Qwen3VLModelConfig) -> None:
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.rope_theta = config.rope_theta
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self._mrope_fn: Any | None = None

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        attention_context: LayerAttentionContext,
        attention_mask: str | None = None,
        *,
        mrope_cos_sin: tuple[mx.array, mx.array] | None = None,
        mrope_positions: mx.array | None = None,
        inv_freq: mx.array | None = None,
        position_selector: mx.array | None = None,
        rope_offsets: mx.array | None = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape
        queries = self.q_proj(x).reshape(
            batch_size, seq_len, self.n_heads, self.head_dim
        )
        keys = self.k_proj(x).reshape(
            batch_size, seq_len, self.n_kv_heads, self.head_dim
        )
        values = self.v_proj(x).reshape(
            batch_size, seq_len, self.n_kv_heads, self.head_dim
        )
        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys).transpose(0, 2, 1, 3)
        values = values.transpose(0, 2, 1, 3)
        if (
            mrope_positions is not None
            and self._mrope_fn is not None
            and inv_freq is not None
            and position_selector is not None
        ):
            queries, keys = self._mrope_fn(
                queries, keys, mrope_positions, inv_freq, position_selector
            )
        elif mrope_cos_sin is not None:
            cos, sin = mrope_cos_sin
            cos_b = cos[:, None, :, :]
            sin_b = sin[:, None, :, :]
            queries = ((queries * cos_b) + (_rotate_half(queries) * sin_b)).astype(
                queries.dtype
            )
            keys = ((keys * cos_b) + (_rotate_half(keys) * sin_b)).astype(keys.dtype)
        else:
            offsets = rope_offsets if rope_offsets is not None else positions[:, 0]
            queries = mx.fast.rope(
                queries,
                self.head_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=offsets,
            )
            keys = mx.fast.rope(
                keys,
                self.head_dim,
                traditional=False,
                base=self.rope_theta,
                scale=1.0,
                offset=offsets,
            )
        output = attention_context.append_and_attend(
            queries,
            keys,
            values,
            scale=self.scale,
            mask=attention_mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.o_proj(output)


class Qwen3VLMlp(nn.Module):
    """SwiGLU feed-forward block for Qwen3-VL text decoder."""

    def __init__(self, config: Qwen3VLModelConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = nn.Linear(
            config.intermediate_size, config.hidden_size, bias=False
        )
        self.up_proj = nn.Linear(
            config.hidden_size, config.intermediate_size, bias=False
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Qwen3VLDecoderLayer(nn.Module):
    """Qwen3-VL text decoder block."""

    def __init__(self, config: Qwen3VLModelConfig) -> None:
        super().__init__()
        self.self_attn = Qwen3VLAttention(config)
        self.mlp = Qwen3VLMlp(config)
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
        *,
        mrope_cos_sin: tuple[mx.array, mx.array] | None = None,
        mrope_positions: mx.array | None = None,
        inv_freq: mx.array | None = None,
        position_selector: mx.array | None = None,
        rope_offsets: mx.array | None = None,
    ) -> mx.array:
        residual = self.self_attn(
            self.input_layernorm(x),
            positions,
            attention_context,
            attention_mask,
            mrope_cos_sin=mrope_cos_sin,
            mrope_positions=mrope_positions,
            inv_freq=inv_freq,
            position_selector=position_selector,
            rope_offsets=rope_offsets,
        )
        hidden = x + residual
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Qwen3VLTextModel(nn.Module):
    """Qwen3-VL language backbone."""

    def __init__(self, config: Qwen3VLModelConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            Qwen3VLDecoderLayer(config) for _ in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class Qwen3VLLanguageModel(nn.Module):
    """Qwen3-VL language model wrapper matching mlx-community weight prefixes."""

    def __init__(self, config: Qwen3VLModelConfig) -> None:
        super().__init__()
        self.model = Qwen3VLTextModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)


class Qwen3VLForConditionalGeneration(nn.Module):
    """Native MLX Qwen3-VL multimodal chat model."""

    def __init__(self, config: Qwen3VLModelConfig) -> None:
        super().__init__()
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.vision_tower = Qwen3VLVisionTower(config.vision_config)
        self.language_model = Qwen3VLLanguageModel(config)
        self._inv_freq = 1.0 / (
            config.rope_theta
            ** (mx.arange(0, config.head_dim, 2, dtype=mx.float32) / config.head_dim)
        )
        self._position_selector = (
            _interleaved_position_selector(config.mrope_section, config.head_dim // 2)
            if config.mrope_interleaved
            else _chunked_position_selector(config.mrope_section, config.head_dim // 2)
        )
        mx.eval(self._inv_freq, self._position_selector)
        self._vision_cache: VisionFeatureCache | None = None
        self._use_fused_mrope = False

    def clear_vision_cache(self) -> None:
        """Drop all cached vision embeddings (used by cold benchmark resets)."""

        if self._vision_cache is not None:
            self._vision_cache.clear()

    def encode_vision(
        self,
        mm: MultimodalPrompt,
    ) -> tuple[mx.array, tuple[mx.array, ...]]:
        """Encode or reuse visual embeddings and DeepStack taps for ``mm``."""

        state = mm.state
        if state.encoded_image_features is not None:
            return (
                state.encoded_image_features,
                state.encoded_deepstack or (),
            )
        started = time.perf_counter()
        if self._vision_cache is not None and len(mm.image_digests) > 0:
            merged, deepstack, hits, misses = self._encode_with_cache(mm)
            state.vision_cache_hits += hits
            state.vision_cache_misses += misses
        else:
            pixels = self._materialize_all_pixels(mm)
            merged, deepstack = self.vision_tower(pixels, mm.image_grids)
            mx.eval(merged, *deepstack)
            state.vision_cache_misses += len(mm.image_digests)
        mm.extra.pop("decoded_images", None)
        state.vision_encode_ms += max(0, int((time.perf_counter() - started) * 1000))
        state.encoded_image_features = merged
        state.encoded_deepstack = deepstack
        return merged, deepstack

    def _materialize_image_pixels(
        self,
        mm: MultimodalPrompt,
        idx: int,
        patch_offset: int,
        num_patches: int,
    ) -> mx.array:
        if mm.pixel_values is not None:
            return mm.pixel_values[patch_offset : patch_offset + num_patches]
        decoded_images: tuple[DecodedImage, ...] = mm.extra["decoded_images"]
        image_cfg: Qwen3VLImageConfig = mm.extra["image_config"]
        resize_fn = mm.extra.get("resize_fn")
        _, grid_h, grid_w = mm.image_grids[idx]
        target_h = int(grid_h) * image_cfg.patch_size
        target_w = int(grid_w) * image_cfg.patch_size
        if resize_fn is not None:
            return resize_fn(decoded_images[idx].image, target_h, target_w, image_cfg)
        return _pil_preprocess_qwen3_vl_single(
            decoded_images[idx].image, target_h, target_w, image_cfg
        )

    def _materialize_all_pixels(self, mm: MultimodalPrompt) -> mx.array:
        if mm.pixel_values is not None:
            return mm.pixel_values
        chunks: list[mx.array] = []
        offset = 0
        for idx, grid in enumerate(mm.image_grids):
            num_patches = int(grid[0]) * int(grid[1]) * int(grid[2])
            chunks.append(self._materialize_image_pixels(mm, idx, offset, num_patches))
            offset += num_patches
        return mx.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]

    def _encode_with_cache(
        self,
        mm: MultimodalPrompt,
    ) -> tuple[mx.array, tuple[mx.array, ...], int, int]:
        num_deepstack = len(self.vision_tower.deepstack_visual_indexes)
        cached_results: list[tuple[mx.array, tuple[mx.array, ...]] | None] = []
        miss_indices: list[int] = []
        miss_patch_slices: list[mx.array] = []
        miss_grids: list[tuple[int, int, int]] = []
        patch_offset = 0
        hits = 0
        assert self._vision_cache is not None
        for idx, (digest, grid) in enumerate(
            zip(mm.image_digests, mm.image_grids, strict=True)
        ):
            t, h, w = int(grid[0]), int(grid[1]), int(grid[2])
            num_patches = t * h * w
            key = (digest, (t, h, w))
            entry = self._vision_cache.get(key)
            if entry is not None:
                cached_results.append(entry)
                hits += 1
            else:
                cached_results.append(None)
                miss_indices.append(idx)
                miss_patch_slices.append(
                    self._materialize_image_pixels(mm, idx, patch_offset, num_patches)
                )
                miss_grids.append((t, h, w))
            patch_offset += num_patches
        misses = len(miss_indices)
        if miss_indices:
            miss_pixels = (
                mx.concatenate(miss_patch_slices, axis=0)
                if len(miss_patch_slices) > 1
                else miss_patch_slices[0]
            )
            encoded_miss, deepstack_miss = self.vision_tower(miss_pixels, miss_grids)
            mx.eval(encoded_miss, *deepstack_miss)
            merge_sq = self.vision_tower.spatial_merge_size**2
            tok_offset = 0
            for idx, (t, h, w) in zip(miss_indices, miss_grids, strict=True):
                tok_count = (t * h * w) // merge_sq
                feat_slice = encoded_miss[tok_offset : tok_offset + tok_count]
                ds_slices = tuple(
                    ds[tok_offset : tok_offset + tok_count] for ds in deepstack_miss
                )
                entry = (feat_slice, ds_slices)
                cached_results[idx] = entry
                self._vision_cache.put((mm.image_digests[idx], (t, h, w)), entry)
                tok_offset += tok_count
        feats = [item[0] for item in cached_results if item is not None]
        merged = mx.concatenate(feats, axis=0) if len(feats) > 1 else feats[0]
        deepstack: list[mx.array] = []
        for layer_slot in range(num_deepstack):
            parts = [item[1][layer_slot] for item in cached_results if item is not None]
            deepstack.append(
                mx.concatenate(parts, axis=0) if len(parts) > 1 else parts[0]
            )
        return merged, tuple(deepstack), hits, misses

    def __call__(
        self,
        input_ids: mx.array,
        positions: mx.array,
        forward_batch: ForwardBatch,
    ) -> mx.array:
        batch_size, seq_len = input_ids.shape
        hidden = self.language_model.model.embed_tokens(input_ids)
        mm_rows = forward_batch.multimodal
        rope_deltas = forward_batch.rope_deltas
        has_mm_rows = mm_rows is not None and any(row is not None for row in mm_rows)
        deepstack_injections: list[list[tuple[int, mx.array, mx.array]]] | None = None
        mrope_cos_sin: tuple[mx.array, mx.array] | None = None
        mrope_positions_3d: mx.array | None = None
        rope_offsets: mx.array | None = None

        if forward_batch.forward_mode is ForwardMode.DECODE or not has_mm_rows:
            if rope_deltas is not None and any(delta != 0 for delta in rope_deltas):
                rope_offsets = positions[:, 0] + mx.array(rope_deltas, dtype=mx.int32)
        else:
            assert mm_rows is not None
            chunk_starts = forward_batch.chunk_starts or tuple(
                int(positions[row, 0].item()) for row in range(batch_size)
            )
            num_ds = len(self.vision_tower.deepstack_visual_indexes)
            deepstack_injections = [[] for _ in range(num_ds)]
            mrope_rows: list[mx.array] = []
            updated_rows: list[mx.array] = []
            any_visual_in_step = False
            for row_idx in range(batch_size):
                row_hidden = hidden[row_idx]
                row_mm: MultimodalPrompt | None = mm_rows[row_idx]
                tok_len = forward_batch.token_lengths[row_idx]
                start = chunk_starts[row_idx]
                end = start + tok_len
                if row_mm is not None and row_mm.mrope_positions is not None:
                    row_mrope = row_mm.mrope_positions[:, start:end]
                    if tok_len < seq_len:
                        pad = mx.broadcast_to(row_mrope[:, -1:], (3, seq_len - tok_len))
                        row_mrope = mx.concatenate([row_mrope, pad], axis=1)
                    mrope_rows.append(row_mrope)
                    local_pos, feat_pos = _chunk_visual_indices(
                        row_mm.visual_token_indices, start, end
                    )
                    if local_pos:
                        any_visual_in_step = True
                        merge_started = time.perf_counter()
                        img_feats, ds_feats = self.encode_vision(row_mm)
                        local_idx = mx.array(local_pos, dtype=mx.int32)
                        feat_idx = mx.array(feat_pos, dtype=mx.int32)
                        selected_feats = img_feats[feat_idx].astype(row_hidden.dtype)
                        row_hidden = mx.array(row_hidden)
                        row_hidden[local_idx] = selected_feats
                        for ds_slot, ds_tensor in enumerate(ds_feats):
                            deepstack_injections[ds_slot].append(
                                (
                                    row_idx,
                                    local_idx,
                                    ds_tensor[feat_idx].astype(row_hidden.dtype),
                                )
                            )
                        row_mm.state.multimodal_merge_ms += max(
                            0, int((time.perf_counter() - merge_started) * 1000)
                        )
                    if end >= row_mm.prompt_length:
                        row_mm.state.encoded_image_features = None
                        row_mm.state.encoded_deepstack = None
                        row_mm.extra.pop("decoded_images", None)
                else:
                    delta = rope_deltas[row_idx] if rope_deltas is not None else 0
                    row_1d = positions[row_idx] + delta
                    mrope_rows.append(mx.broadcast_to(row_1d[None, :], (3, seq_len)))
                updated_rows.append(row_hidden)
            if any_visual_in_step:
                hidden = mx.stack(updated_rows, axis=0)
            else:
                deepstack_injections = None
            mrope_positions_3d = mx.stack(mrope_rows, axis=1)
            if not self._use_fused_mrope:
                mrope_cos_sin = self._compute_mrope_cos_sin(
                    mrope_positions_3d, hidden.dtype
                )
                mrope_positions_3d = None

        layer_attention = forward_batch.layer_attention
        if len(layer_attention) != len(self.language_model.model.layers):
            raise ValueError("Qwen3-VL requires one attention context per layer")
        for layer_idx, (layer, attention_context) in enumerate(
            zip(self.language_model.model.layers, layer_attention, strict=True)
        ):
            hidden = layer(
                hidden,
                positions,
                attention_context,
                forward_batch.attention_mask,
                mrope_cos_sin=mrope_cos_sin,
                mrope_positions=mrope_positions_3d,
                inv_freq=self._inv_freq,
                position_selector=self._position_selector,
                rope_offsets=rope_offsets,
            )
            if (
                deepstack_injections is not None
                and layer_idx < len(deepstack_injections)
                and deepstack_injections[layer_idx]
            ):
                hidden = _apply_deepstack(hidden, deepstack_injections[layer_idx])
        hidden = self.language_model.model.norm(hidden)
        hidden = select_logits_positions(hidden, forward_batch)
        if self.config.tie_word_embeddings:
            return self.language_model.model.embed_tokens.as_linear(hidden)
        return self.language_model.lm_head(hidden)

    def _compute_mrope_cos_sin(
        self,
        position_ids: mx.array,
        dtype: mx.Dtype,
    ) -> tuple[mx.array, mx.array]:
        selected = mx.take(position_ids, self._position_selector, axis=0).transpose(
            1, 2, 0
        )
        freqs = selected.astype(mx.float32) * self._inv_freq
        emb = mx.concatenate([freqs, freqs], axis=-1)
        return mx.cos(emb).astype(dtype), mx.sin(emb).astype(dtype)


def _chunk_visual_indices(
    visual_positions: tuple[int, ...],
    start: int,
    end: int,
) -> tuple[list[int], list[int]]:
    local_indices: list[int] = []
    feature_indices: list[int] = []
    for feat_idx, prompt_pos in enumerate(visual_positions):
        if start <= prompt_pos < end:
            local_indices.append(prompt_pos - start)
            feature_indices.append(feat_idx)
    return local_indices, feature_indices


def _apply_deepstack(
    hidden: mx.array,
    injections: list[tuple[int, mx.array, mx.array]],
) -> mx.array:
    batch_size = hidden.shape[0]
    by_row = {row_idx: (local_idx, feats) for row_idx, local_idx, feats in injections}
    if batch_size == 1 and 0 in by_row:
        local_idx, feats = by_row[0]
        return hidden[0].at[local_idx].add(feats)[None]
    rows: list[mx.array] = []
    for row_idx in range(batch_size):
        row = hidden[row_idx]
        entry = by_row.get(row_idx)
        if entry is not None:
            local_idx, feats = entry
            row = row.at[local_idx].add(feats)
        rows.append(row)
    return mx.stack(rows, axis=0)


def compute_qwen3_vl_mrope_positions(
    prompt_token_ids: Sequence[int],
    grids: Sequence[tuple[int, int, int]],
    *,
    spatial_merge_size: int,
    image_token_id: int,
    vision_start_token_id: int,
) -> tuple[mx.array, int]:
    """Compute exact 3D interleaved M-RoPE positions and scalar decode rope delta."""

    seq_len = len(prompt_token_ids)
    if not grids:
        pos = mx.broadcast_to(mx.arange(seq_len, dtype=mx.int32)[None, :], (3, seq_len))
        return pos, 0
    tokens = list(prompt_token_ids)
    pos_chunks: list[np.ndarray] = []
    cursor = 0
    image_index = 0
    max_pos = -1
    while image_index < len(grids):
        try:
            ed = tokens.index(image_token_id, cursor)
        except ValueError:
            break
        t, h, w = grids[image_index]
        image_index += 1
        llm_t = int(t)
        llm_h = int(h) // spatial_merge_size
        llm_w = int(w) // spatial_merge_size
        text_len = ed - cursor
        st_idx = max_pos + 1
        if text_len > 0:
            text_pos = np.arange(text_len, dtype=np.int32) + st_idx
            pos_chunks.append(np.broadcast_to(text_pos[None, :], (3, text_len)).copy())
            max_pos = int(text_pos[-1])
        img_base = st_idx + text_len
        t_idx = np.broadcast_to(
            np.arange(llm_t, dtype=np.int32).reshape(llm_t, 1),
            (llm_t, llm_h * llm_w),
        ).reshape(-1)
        h_idx = np.broadcast_to(
            np.arange(llm_h, dtype=np.int32).reshape(1, llm_h, 1),
            (llm_t, llm_h, llm_w),
        ).reshape(-1)
        w_idx = np.broadcast_to(
            np.arange(llm_w, dtype=np.int32).reshape(1, 1, llm_w),
            (llm_t, llm_h, llm_w),
        ).reshape(-1)
        img_pos = np.stack([t_idx, h_idx, w_idx], axis=0) + img_base
        pos_chunks.append(img_pos)
        max_pos = int(img_pos.max())
        cursor = ed + llm_t * llm_h * llm_w
    if cursor < seq_len:
        tail_len = seq_len - cursor
        st_idx = max_pos + 1
        tail_pos = np.arange(tail_len, dtype=np.int32) + st_idx
        pos_chunks.append(np.broadcast_to(tail_pos[None, :], (3, tail_len)).copy())
        max_pos = int(tail_pos[-1])
    del vision_start_token_id
    combined = (
        np.concatenate(pos_chunks, axis=1) if len(pos_chunks) > 1 else pos_chunks[0]
    )
    rope_delta = max_pos + 1 - seq_len
    return mx.array(combined, dtype=mx.int32), int(rope_delta)


class Qwen3VLMultimodalProcessor:
    """Build exact Qwen3-VL prompt tokens, M-RoPE grids, and prefix keys."""

    def __init__(
        self,
        model_path: Path,
        config: Qwen3VLModelConfig,
        *,
        max_images: int = 5,
    ) -> None:
        self.model_path = model_path
        self.config = config
        self.image_config: Qwen3VLImageConfig = load_qwen3_vl_image_config(model_path)
        self.max_images = max_images
        self.resize_fn: Any | None = None

    def prepare(
        self,
        request: ChatCompletionRequest,
        tokenizer: Any,
    ) -> tuple[tuple[int, ...], tuple[int, ...] | None, MultimodalPrompt | None]:
        """Prepare a chat request that may contain zero or more images."""

        image_urls = _extract_image_urls(request.messages)
        if not image_urls:
            return (), None, None
        decode_started = time.perf_counter()
        decoded = decode_image_sources(image_urls, max_images=self.max_images)
        decode_ms = max(0, int((time.perf_counter() - decode_started) * 1000))
        prep_started = time.perf_counter()
        factor = self.image_config.patch_size * self.image_config.merge_size
        merge_sq = self.image_config.merge_size * self.image_config.merge_size
        grids_list: list[tuple[int, int, int]] = []
        digests_list: list[str] = []
        token_counts_list: list[int] = []
        for item in decoded:
            target_h, target_w = smart_resize_image(
                item.height,
                item.width,
                factor=factor,
                min_pixels=self.image_config.min_pixels,
                max_pixels=self.image_config.max_pixels,
            )
            grid_h = target_h // self.image_config.patch_size
            grid_w = target_w // self.image_config.patch_size
            grids_list.append((1, grid_h, grid_w))
            digests_list.append(item.sha256)
            token_counts_list.append((grid_h * grid_w) // merge_sq)
        grids = tuple(grids_list)
        digests = tuple(digests_list)
        token_counts = tuple(token_counts_list)
        preprocess_ms = max(0, int((time.perf_counter() - prep_started) * 1000))
        template_messages = _render_multimodal_template_messages(request.messages)
        kwargs: dict[str, Any] = {}
        if request.tools:
            from ...chat_template import _template_tool

            kwargs["tools"] = [_template_tool(tool) for tool in request.tools]
        rendered = tokenizer.apply_chat_template(
            template_messages,
            tokenize=False,
            add_generation_prompt=True,
            **kwargs,
        )
        raw_tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
        base_tokens = [
            int(tok) for tok in raw_tokenizer.encode(rendered, add_special_tokens=False)
        ]
        image_tok = self.config.image_token_id
        expanded_tokens: list[int] = []
        visual_positions: list[int] = []
        img_idx = 0
        for tok in base_tokens:
            if tok == image_tok:
                if img_idx >= len(token_counts):
                    raise ValueError(
                        "chat template produced more image placeholders than provided images"
                    )
                count = token_counts[img_idx]
                start_pos = len(expanded_tokens)
                expanded_tokens.extend([image_tok] * count)
                visual_positions.extend(range(start_pos, start_pos + count))
                img_idx += 1
            else:
                expanded_tokens.append(tok)
        if img_idx != len(token_counts):
            raise ValueError(
                f"chat template consumed {img_idx} images, expected {len(token_counts)}"
            )
        prompt_tokens = tuple(expanded_tokens)
        prefix_keys = build_multimodal_prefix_keys(
            prompt_tokens,
            image_token_id=image_tok,
            image_digests=digests,
            image_grids=grids,
            image_token_counts=token_counts,
        )
        mrope_positions, rope_delta = compute_qwen3_vl_mrope_positions(
            prompt_tokens,
            grids,
            spatial_merge_size=self.config.vision_config.spatial_merge_size,
            image_token_id=image_tok,
            vision_start_token_id=self.config.vision_start_token_id,
        )
        mm = MultimodalPrompt(
            pixel_values=None,
            image_grid_thw=mx.array(grids, dtype=mx.int32),
            image_digests=digests,
            image_grids=grids,
            image_token_counts=token_counts,
            visual_token_indices=tuple(visual_positions),
            prompt_length=len(prompt_tokens),
            mrope_positions=mrope_positions,
            rope_delta=rope_delta,
            image_decode_ms=decode_ms,
            image_preprocess_ms=preprocess_ms,
            extra={
                "decoded_images": decoded,
                "image_config": self.image_config,
                "resize_fn": self.resize_fn,
            },
            state=MultimodalState(),
        )
        return prompt_tokens, prefix_keys, mm


def _extract_image_urls(messages: Sequence[ChatMessage]) -> list[str]:
    urls: list[str] = []
    for message in messages:
        if isinstance(message.content, str):
            continue
        for part in message.content:
            if isinstance(part, ImageContent):
                urls.append(part.url)
    return urls


def _render_multimodal_template_messages(
    messages: Sequence[ChatMessage],
) -> list[dict[str, Any]]:
    rendered: list[dict[str, Any]] = []
    for message in messages:
        if isinstance(message.content, str):
            content: Any = message.content
        else:
            parts: list[dict[str, Any]] = []
            for part in message.content:
                if isinstance(part, TextContent):
                    parts.append({"type": "text", "text": part.text})
                elif isinstance(part, ImageContent):
                    parts.append({"type": "image"})
            content = parts
        item: dict[str, Any] = {"role": message.role, "content": content}
        if message.reasoning_content:
            item["reasoning_content"] = message.reasoning_content
        if message.tool_call_id is not None:
            item["tool_call_id"] = message.tool_call_id
        if message.name is not None:
            item["name"] = message.name
        rendered.append(item)
    return rendered


def parse_qwen3_vl_config(payload: dict[str, Any]) -> Qwen3VLModelConfig:
    """Parse and validate a Qwen3-VL Hugging Face config."""

    architectures = payload.get("architectures")
    architecture = (
        architectures[0] if isinstance(architectures, list) and architectures else None
    )
    if architecture != "Qwen3VLForConditionalGeneration":
        raise ValueError("expected architectures[0]='Qwen3VLForConditionalGeneration'")
    text = payload.get("text_config")
    vision = payload.get("vision_config")
    if not isinstance(text, dict) or not isinstance(vision, dict):
        raise ValueError("Qwen3-VL config requires text_config and vision_config")
    heads = int(text["num_attention_heads"])
    kv_heads = int(text["num_key_value_heads"])
    head_dim = int(text.get("head_dim", int(text["hidden_size"]) // heads))
    if heads <= 0 or kv_heads <= 0 or heads % kv_heads or head_dim <= 0:
        raise ValueError("invalid Qwen3-VL head dimensions")
    rope_scaling = text.get("rope_scaling") or {}
    raw_section = rope_scaling.get("mrope_section") or [24, 20, 20]
    mrope_section = (int(raw_section[0]), int(raw_section[1]), int(raw_section[2]))
    mrope_interleaved = bool(rope_scaling.get("mrope_interleaved", True))
    raw_dtype = str(
        text.get("dtype")
        or text.get("torch_dtype")
        or payload.get("torch_dtype")
        or "bfloat16"
    ).lower()
    kv_cache_dtype = "bfloat16" if raw_dtype == "bfloat16" else "float16"
    quantization = payload.get("quantization") or payload.get("quantization_config")
    vision_cfg = Qwen3VLVisionConfig(
        depth=int(vision.get("depth", 24)),
        hidden_size=int(vision.get("hidden_size", 1024)),
        intermediate_size=int(vision.get("intermediate_size", 4096)),
        num_heads=int(vision.get("num_heads", 16)),
        in_channels=int(vision.get("in_channels", 3)),
        patch_size=int(vision.get("patch_size", 16)),
        spatial_merge_size=int(vision.get("spatial_merge_size", 2)),
        temporal_patch_size=int(vision.get("temporal_patch_size", 2)),
        out_hidden_size=int(vision.get("out_hidden_size", int(text["hidden_size"]))),
        num_position_embeddings=int(vision.get("num_position_embeddings", 2304)),
        deepstack_visual_indexes=tuple(
            int(v) for v in vision.get("deepstack_visual_indexes", (5, 11, 17))
        ),
    )
    return Qwen3VLModelConfig(
        architecture_class=architecture,
        model_type=str(payload.get("model_type", "qwen3_vl")),
        hidden_size=int(text["hidden_size"]),
        intermediate_size=int(text["intermediate_size"]),
        num_attention_heads=heads,
        num_hidden_layers=int(text["num_hidden_layers"]),
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        vocab_size=int(text["vocab_size"]),
        max_position_embeddings=int(text.get("max_position_embeddings", 262144)),
        rms_norm_eps=float(text.get("rms_norm_eps", 1e-6)),
        rope_theta=float(text.get("rope_theta", 5_000_000.0)),
        mrope_section=mrope_section,
        mrope_interleaved=mrope_interleaved,
        tie_word_embeddings=bool(
            text.get("tie_word_embeddings", payload.get("tie_word_embeddings", True))
        ),
        image_token_id=int(payload.get("image_token_id", 151655)),
        video_token_id=int(payload.get("video_token_id", 151656)),
        vision_start_token_id=int(payload.get("vision_start_token_id", 151652)),
        vision_end_token_id=int(payload.get("vision_end_token_id", 151653)),
        vision_config=vision_cfg,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
    )


_TEXT_LAYER_RE = re.compile(
    r"^(?:language_model\.model|model\.language_model)\.layers\.(\d+)\.(.+)$"
)
_VISUAL_PREFIX_RE = re.compile(r"^(?:vision_tower|model\.visual)\.(.+)$")


class Qwen3VLWeightAdapter:
    """Map Qwen3-VL MLX or Hugging Face tensor names into the native graph."""

    def build_plan(self, index: WeightIndex) -> WeightMappingPlan:
        entries: list[WeightMappingEntry] = []
        for name, source_file in index.weight_map.items():
            canonical = _canonicalize_qwen3_vl_name(name)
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
            raise WeightMappingBug("Qwen3-VL checkpoint produced empty mapping plan")
        return WeightMappingPlan(
            architecture_class="Qwen3VLForConditionalGeneration",
            source_files=index.source_files,
            entries=tuple(entries),
        )


def _canonicalize_qwen3_vl_name(source_name: str) -> str | None:
    if "position_ids" in source_name:
        return None
    if source_name.startswith("model.language_model."):
        source_name = source_name.replace(
            "model.language_model.", "language_model.model.", 1
        )
    if source_name.startswith("lm_head."):
        return f"language_model.{source_name}"
    if source_name.startswith(
        (
            "language_model.model.embed_tokens.",
            "language_model.model.norm.",
            "language_model.lm_head.",
        )
    ):
        return source_name
    layer_match = _TEXT_LAYER_RE.match(source_name)
    if layer_match is not None:
        return (
            f"language_model.model.layers.{int(layer_match.group(1))}."
            f"{layer_match.group(2)}"
        )
    visual_match = _VISUAL_PREFIX_RE.match(source_name)
    if visual_match is not None:
        return f"vision_tower.{visual_match.group(1)}"
    raise WeightMappingBug(f"Qwen3-VL has no mapping rule for tensor {source_name!r}")


def _sanitize_patch_embed_weight(arr: mx.array) -> mx.array:
    if arr.ndim != 5:
        return arr
    _, d1, d2, d3, d4 = arr.shape
    if d4 == 3 or (d1 >= d2 and d1 >= d3 and d2 == d3):
        return arr
    return arr.transpose(0, 2, 3, 4, 1)


def build_qwen3_vl_model(
    config: Qwen3VLModelConfig,
    weights: list[tuple[str, mx.array]],
) -> Qwen3VLForConditionalGeneration:
    """Construct, quantize, and load the native Qwen3-VL graph."""

    model = Qwen3VLForConditionalGeneration(config)
    sanitized = [
        (
            name,
            _sanitize_patch_embed_weight(tensor)
            if name == "vision_tower.patch_embed.proj.weight"
            else tensor,
        )
        for name, tensor in weights
    ]
    _quantize_qwen3_vl(model, config, sanitized)
    model.load_weights(sanitized, strict=True)
    if _env_flag("MLX_RUNTIME_VLM_FAST_PATCH_GEMM", default=False):
        model.vision_tower.patch_embed.precompute_linear_weight()
    cache_bytes = vision_cache_bytes_from_env()
    if cache_bytes > 0:
        model._vision_cache = VisionFeatureCache(cache_bytes)
    _configure_qwen3_vl_kernels(model)
    model.eval()
    mx.eval(model.parameters())
    return model


def _env_flag(name: str, *, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _configure_qwen3_vl_kernels(model: Qwen3VLForConditionalGeneration) -> None:
    if not mx.metal.is_available():
        return
    use_vision_rope = _env_flag("MLX_RUNTIME_VLM_METAL_VISION_ROPE", default=True)
    if use_vision_rope:
        model.vision_tower._qkv_rope_hsd_fn = apply_vision_qkv_rope_2d_hsd_metal
        model._use_fused_mrope = True
        for layer in model.language_model.model.layers:
            layer.self_attn._mrope_fn = apply_mrope_3d_interleaved_metal
    head_dim = (
        model.config.vision_config.hidden_size // model.config.vision_config.num_heads
    )
    if head_dim in {64, 128}:
        raw_varlen = (
            os.environ.get("MLX_RUNTIME_VLM_PACKED_VIT_ATTENTION", "").strip().lower()
        )
        if raw_varlen not in {"0", "false", "no", "off"}:
            model.vision_tower._varlen_attn_fn = varlen_attention_metal
            model.vision_tower._force_varlen_attn = raw_varlen in {
                "1",
                "true",
                "yes",
                "on",
            }


def _quantize_qwen3_vl(
    model: nn.Module,
    config: Qwen3VLModelConfig,
    weights: list[tuple[str, mx.array]],
) -> None:
    if config.quantization is None:
        return
    weight_names = {name for name, _ in weights}
    default_group = int(config.quantization["group_size"])
    default_bits = int(config.quantization["bits"])
    default_mode = str(config.quantization.get("mode", "affine"))

    def class_predicate(path: str, module: nn.Module) -> Any:
        if not hasattr(module, "to_quantized"):
            return False
        if f"{path}.scales" not in weight_names:
            return False
        override = config.quantization.get(path)
        if isinstance(override, dict):
            return {
                "group_size": int(override.get("group_size", default_group)),
                "bits": int(override.get("bits", default_bits)),
                "mode": str(override.get("mode", default_mode)),
            }
        return {
            "group_size": default_group,
            "bits": default_bits,
            "mode": default_mode,
        }

    nn.quantize(model, class_predicate=class_predicate)


def create_qwen3_vl_processor(
    model_path: Path,
    config: Qwen3VLModelConfig,
    *,
    max_images: int = 5,
) -> Qwen3VLMultimodalProcessor:
    """Factory registered on ArchitectureSpec for Qwen3-VL multimodal prep."""

    processor = Qwen3VLMultimodalProcessor(model_path, config, max_images=max_images)
    if mx.metal.is_available() and _env_flag(
        "MLX_RUNTIME_VLM_METAL_RESIZE", default=True
    ):
        processor.resize_fn = preprocess_qwen3_vl_metal
    return processor


EntryClass = Qwen3VLForConditionalGeneration
