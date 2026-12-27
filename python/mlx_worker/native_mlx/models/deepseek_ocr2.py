"""DeepSeek-OCR-2 native MLX architecture implementation."""

from __future__ import annotations

import json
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
from PIL import Image, ImageOps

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
from ..vision.kernels import sam_relpos_attention_metal
from ..vision.metal_preprocess import preprocess_deepseek_ocr2_views_metal
from ..vision.preprocess import (
    DecodedImage,
    build_multimodal_prefix_keys,
    decode_image_sources,
)
from ..vision.vision_cache import VisionFeatureCache, vision_cache_bytes_from_env
from .lfm2 import SwitchGLU

DEFAULT_IMAGE_TOKEN = "<image>"
DEFAULT_IMAGE_TOKEN_ID = 128815
TOKENS_PER_LOCAL_PATCH = 144
TOKENS_PER_GLOBAL_VIEW = 256
TOKENS_VIEW_SEPARATOR = 1


@dataclass(frozen=True)
class DeepseekOCR2SamConfig:
    """SAM ViT-B visual stem geometry for DeepEncoder V2."""

    image_size: int = 1024
    patch_size: int = 16
    embed_dim: int = 768
    depth: int = 12
    num_heads: int = 12
    mlp_ratio: float = 4.0
    out_chans: int = 256
    window_size: int = 14
    global_attn_indexes: tuple[int, ...] = (2, 5, 8, 11)
    final_out_chans: int = 896


@dataclass(frozen=True)
class DeepseekOCR2Qwen2EncoderConfig:
    """Qwen2-0.5B query encoder geometry for DeepEncoder V2."""

    dim: int = 896
    layers: int = 24
    heads: int = 14
    kv_heads: int = 2
    intermediate_size: int = 4864
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    query_1024_tokens: int = TOKENS_PER_GLOBAL_VIEW
    query_768_tokens: int = TOKENS_PER_LOCAL_PATCH


@dataclass(frozen=True)
class DeepseekOCR2ModelConfig:
    """Combined DeepEncoder V2 and DeepSeek-MoE 3B configuration."""

    architecture_class: str
    model_type: str
    hidden_size: int
    intermediate_size: int
    moe_intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    rope_traditional: bool
    n_routed_experts: int | None
    n_shared_experts: int | None
    num_experts_per_tok: int
    first_k_dense_replace: int
    moe_layer_freq: int
    routed_scaling_factor: float
    scoring_func: str
    topk_method: str
    n_group: int
    topk_group: int
    attention_bias: bool
    tie_word_embeddings: bool
    bos_token_id: int
    eos_token_id: int
    image_token_id: int
    tile_tag: str
    global_view_pos: str
    projector_input_dim: int
    projector_n_embed: int
    sam_config: DeepseekOCR2SamConfig
    qwen2_encoder_config: DeepseekOCR2Qwen2EncoderConfig
    quantization: dict[str, Any] | None
    kv_cache_dtype: str = "float16"


@dataclass(frozen=True)
class DeepseekOCR2ImageConfig:
    """Image crop and normalization configuration for DeepSeek-OCR-2."""

    base_size: int = 1024
    image_size: int = 768
    cropping: bool = True
    min_patches: int = 1
    max_patches: int = 6
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)
    normalize: bool = True
    image_token: str = DEFAULT_IMAGE_TOKEN


@dataclass(frozen=True)
class DeepseekOCR2ImageEntry:
    """Preprocessed global and local crop tensors for one input image."""

    local_patches: mx.array | None
    global_image: mx.array
    spatial_crop: tuple[int, int]
    num_tokens: int


def _rotate_half(x: mx.array) -> mx.array:
    mid = x.shape[-1] // 2
    return mx.concatenate([-x[..., mid:], x[..., :mid]], axis=-1)


def _cubic_keys_weight(dist: mx.array) -> mx.array:
    a = -0.5
    at = mx.abs(dist)
    at2 = at * at
    at3 = at2 * at
    w1 = (a + 2.0) * at3 - (a + 3.0) * at2 + 1.0
    w2 = a * at3 - 5.0 * a * at2 + 8.0 * a * at - 4.0 * a
    return mx.where(at <= 1.0, w1, mx.where(at < 2.0, w2, mx.zeros_like(dist)))


def _bicubic_antialias_interpolate(x: mx.array, out_h: int, out_w: int) -> mx.array:
    """Antialiased bicubic interpolation matching PyTorch/Pillow Keys cubic."""

    batch_size, channels, in_h, in_w = x.shape
    orig_dtype = x.dtype
    x_f32 = x.astype(mx.float32)
    scale_h = out_h / in_h
    scale_w = out_w / in_w
    y_coords = (mx.arange(out_h, dtype=mx.float32) + 0.5) / out_h * in_h - 0.5
    x_coords = (mx.arange(out_w, dtype=mx.float32) + 0.5) / out_w * in_w - 0.5
    fs_h = (1.0 / scale_h) if scale_h < 1.0 else 1.0
    fs_w = (1.0 / scale_w) if scale_w < 1.0 else 1.0

    def _axis_taps(
        coords: mx.array, in_size: int, filter_scale: float
    ) -> tuple[mx.array, mx.array]:
        support = 2.0 * filter_scale
        start = mx.floor(coords - support).astype(mx.int32) + 1
        end = mx.floor(coords + support).astype(mx.int32) + 1
        n_taps = int(2 * support + 2)
        offsets = mx.arange(n_taps, dtype=mx.int32)
        pix = start[:, None] + offsets[None, :]
        dist = pix.astype(mx.float32) - coords[:, None]
        weights = _cubic_keys_weight(dist / filter_scale)
        valid = (pix >= 0) & (pix < in_size) & (pix < end[:, None])
        weights = weights * valid
        pix = mx.clip(pix, 0, in_size - 1)
        return pix, weights

    pix_y, wy = _axis_taps(y_coords, in_h, fs_h)
    pix_x, wx = _axis_taps(x_coords, in_w, fs_w)
    th = pix_y.shape[1]
    tw = pix_x.shape[1]
    gathered = x_f32[:, :, pix_y.reshape(-1), :][:, :, :, pix_x.reshape(-1)].reshape(
        batch_size, channels, out_h, th, out_w, tw
    )
    weights_2d = wy[:, :, None, None] * wx[None, None, :, :]
    num = mx.sum(gathered * weights_2d[None, None, :, :, :, :], axis=(3, 5))
    w_sum = mx.sum(weights_2d, axis=(1, 3))
    out = mx.where(w_sum > 1e-8, num / w_sum, num)
    return out.astype(orig_dtype)


def _get_abs_pos_sam(abs_pos: mx.array, tgt_size: int) -> mx.array:
    src_size = abs_pos.shape[1]
    if src_size == tgt_size:
        return abs_pos
    nchw = abs_pos.transpose(0, 3, 1, 2)
    resized = _bicubic_antialias_interpolate(nchw, tgt_size, tgt_size)
    return resized.transpose(0, 2, 3, 1)


def _window_partition(
    x: mx.array, window_size: int
) -> tuple[mx.array, tuple[int, int]]:
    batch_size, h, w, c = x.shape
    pad_h = (window_size - h % window_size) % window_size
    pad_w = (window_size - w % window_size) % window_size
    if pad_h > 0 or pad_w > 0:
        x = mx.pad(x, [(0, 0), (0, pad_h), (0, pad_w), (0, 0)])
    hp, wp = h + pad_h, w + pad_w
    x = x.reshape(
        batch_size, hp // window_size, window_size, wp // window_size, window_size, c
    )
    windows = x.transpose(0, 1, 3, 2, 4, 5).reshape(-1, window_size, window_size, c)
    return windows, (hp, wp)


def _window_unpartition(
    windows: mx.array,
    window_size: int,
    pad_hw: tuple[int, int],
    hw: tuple[int, int],
) -> mx.array:
    hp, wp = pad_hw
    h, w = hw
    batch_size = windows.shape[0] // (hp * wp // window_size // window_size)
    x = windows.reshape(
        batch_size, hp // window_size, wp // window_size, window_size, window_size, -1
    )
    x = x.transpose(0, 1, 3, 2, 4, 5).reshape(batch_size, hp, wp, -1)
    if hp > h or wp > w:
        x = x[:, :h, :w, :]
    return x


def _get_rel_pos(q_size: int, k_size: int, rel_pos: mx.array) -> mx.array:
    max_rel_dist = 2 * max(q_size, k_size) - 1
    if rel_pos.shape[0] != max_rel_dist:
        dtype = rel_pos.dtype
        rel_f32 = rel_pos.astype(mx.float32)
        resized = rel_f32.reshape(1, rel_pos.shape[0], -1).transpose(0, 2, 1)
        scale = resized.shape[2] / max_rel_dist
        indices = mx.maximum(
            (mx.arange(max_rel_dist, dtype=mx.float32) + 0.5) * scale - 0.5, 0.0
        )
        idx_floor = mx.floor(indices).astype(mx.int32)
        idx_ceil = mx.minimum(idx_floor + 1, resized.shape[2] - 1)
        weight = indices - idx_floor.astype(mx.float32)
        resized = (
            mx.take(resized, idx_floor, axis=2) * (1.0 - weight)
            + mx.take(resized, idx_ceil, axis=2) * weight
        ).astype(dtype)
        rel_pos_resized = resized.reshape(-1, max_rel_dist).transpose(1, 0)
    else:
        rel_pos_resized = rel_pos
    q_coords = mx.arange(q_size, dtype=mx.float32)[:, None] * max(k_size / q_size, 1.0)
    k_coords = mx.arange(k_size, dtype=mx.float32)[None, :] * max(q_size / k_size, 1.0)
    relative_coords = (q_coords - k_coords) + (k_size - 1) * max(q_size / k_size, 1.0)
    return rel_pos_resized[relative_coords.astype(mx.int32)]


def _decomposed_rel_pos_bias(
    q: mx.array,
    rel_pos_h: mx.array,
    rel_pos_w: mx.array,
    q_size: tuple[int, int],
    k_size: tuple[int, int],
) -> tuple[mx.array, mx.array]:
    qh, qw = q_size
    kh, kw = k_size
    rh = _get_rel_pos(qh, kh, rel_pos_h)
    rw = _get_rel_pos(qw, kw, rel_pos_w)
    b, _, dim = q.shape
    rq = q.reshape(b, qh, qw, dim)
    rel_h = mx.einsum("bhwc,hkc->bhwk", rq, rh)[..., None].reshape(b, qh * qw, kh, 1)
    rel_w = mx.einsum("bhwc,wkc->bhwk", rq, rw)[..., None, :].reshape(b, qh * qw, 1, kw)
    return rel_h, rel_w


class SamMLPBlock(nn.Module):
    """GELU feed-forward block for SAM ViT."""

    def __init__(self, embedding_dim: int, mlp_dim: int) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = nn.GELU()

    def __call__(self, x: mx.array) -> mx.array:
        return self.lin2(self.act(self.lin1(x)))


class SamAttention(nn.Module):
    """Multi-head attention with decomposed 2D relative position bias."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        input_size: tuple[int, int],
    ) -> None:
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.rel_pos_h = mx.zeros((2 * input_size[0] - 1, head_dim))
        self.rel_pos_w = mx.zeros((2 * input_size[1] - 1, head_dim))
        self._rel_pos_cache: dict[tuple[int, int], tuple[mx.array, mx.array]] = {}
        self._use_fused_relpos_attn: bool = False

    def _cached_rel_pos(self, h: int, w: int) -> tuple[mx.array, mx.array]:
        key = (h, w)
        cached = self._rel_pos_cache.get(key)
        if cached is not None:
            return cached
        rh = _get_rel_pos(h, h, self.rel_pos_h)
        rw = _get_rel_pos(w, w, self.rel_pos_w)
        self._rel_pos_cache[key] = (rh, rw)
        return rh, rw

    def __call__(self, x: mx.array) -> mx.array:
        batch_size, h, w, _ = x.shape
        qkv = (
            self.qkv(x)
            .reshape(batch_size, h * w, 3, self.num_heads, -1)
            .transpose(2, 0, 3, 1, 4)
        )
        qkv_flat = qkv.reshape(3, batch_size * self.num_heads, h * w, -1)
        q_flat, k_flat, v_flat = qkv_flat[0], qkv_flat[1], qkv_flat[2]
        rh, rw = self._cached_rel_pos(h, w)
        rq = q_flat.reshape(batch_size * self.num_heads, h, w, -1)
        rel_h = mx.einsum("bhwc,hkc->bhwk", rq, rh).reshape(
            batch_size * self.num_heads, h * w, h
        )
        rel_w = mx.einsum("bhwc,wkc->bhwk", rq, rw).reshape(
            batch_size * self.num_heads, h * w, w
        )
        if self._use_fused_relpos_attn and q_flat.shape[-1] in {64, 128}:
            out = sam_relpos_attention_metal(
                q_flat,
                k_flat,
                v_flat,
                rel_h,
                rel_w,
                height=h,
                width=w,
                scale=self.scale,
                bk=16,
            )
            out = (
                out.reshape(batch_size, self.num_heads, h, w, -1)
                .transpose(0, 2, 3, 1, 4)
                .reshape(batch_size, h, w, -1)
            )
            return self.proj(out)
        q = q_flat.reshape(batch_size, self.num_heads, h * w, -1)
        k = k_flat.reshape(batch_size, self.num_heads, h * w, -1)
        v = v_flat.reshape(batch_size, self.num_heads, h * w, -1)
        rel_h_5d = rel_h.reshape(batch_size, self.num_heads, h * w, h, 1)
        rel_w_5d = rel_w.reshape(batch_size, self.num_heads, h * w, 1, w)
        attn_bias = (rel_h_5d + rel_w_5d).reshape(
            batch_size, self.num_heads, h * w, h * w
        )
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=attn_bias
        )
        out = (
            out.reshape(batch_size, self.num_heads, h, w, -1)
            .transpose(0, 2, 3, 1, 4)
            .reshape(batch_size, h, w, -1)
        )
        return self.proj(out)


class SamBlock(nn.Module):
    """Windowed or global SAM ViT transformer block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        window_size: int,
        input_size: tuple[int, int],
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = SamAttention(
            dim=dim,
            num_heads=num_heads,
            input_size=input_size if window_size == 0 else (window_size, window_size),
        )
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = SamMLPBlock(dim, int(dim * mlp_ratio))
        self.window_size = window_size

    def __call__(self, x: mx.array) -> mx.array:
        shortcut = x
        x = self.norm1(x)
        if self.window_size > 0:
            h, w = x.shape[1], x.shape[2]
            x, pad_hw = _window_partition(x, self.window_size)
            x = self.attn(x)
            x = _window_unpartition(x, self.window_size, pad_hw, (h, w))
        else:
            x = self.attn(x)
        x = shortcut + x
        return x + self.mlp(self.norm2(x))


class SamPatchEmbed(nn.Module):
    """Patch embedding convolution for SAM ViT."""

    def __init__(self, patch_size: int, embed_dim: int) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            3,
            embed_dim,
            kernel_size=(patch_size, patch_size),
            stride=(patch_size, patch_size),
        )

    def __call__(self, x: mx.array) -> mx.array:
        return self.proj(x)


class DeepseekOCR2SamEncoder(nn.Module):
    """SAM ViT-B stem with neck and stride-2 downsampling convs."""

    def __init__(self, config: DeepseekOCR2SamConfig) -> None:
        super().__init__()
        self.config = config
        grid = config.image_size // config.patch_size
        self.patch_embed = SamPatchEmbed(config.patch_size, config.embed_dim)
        self.pos_embed = mx.zeros((1, grid, grid, config.embed_dim))
        global_set = set(config.global_attn_indexes)
        self.blocks = [
            SamBlock(
                dim=config.embed_dim,
                num_heads=config.num_heads,
                mlp_ratio=config.mlp_ratio,
                window_size=0 if idx in global_set else config.window_size,
                input_size=(grid, grid),
            )
            for idx in range(config.depth)
        ]
        self.neck = [
            nn.Conv2d(config.embed_dim, config.out_chans, kernel_size=1, bias=False),
            nn.LayerNorm(config.out_chans, eps=1e-6),
            nn.Conv2d(
                config.out_chans,
                config.out_chans,
                kernel_size=3,
                padding=1,
                bias=False,
            ),
            nn.LayerNorm(config.out_chans, eps=1e-6),
        ]
        self.net_2 = nn.Conv2d(
            config.out_chans, 512, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.net_3 = nn.Conv2d(
            512, config.final_out_chans, kernel_size=3, stride=2, padding=1, bias=False
        )
        self._pos_embed_cache: dict[int, mx.array] = {}

    def _cached_abs_pos(self, tgt_size: int) -> mx.array:
        if tgt_size == self.pos_embed.shape[1]:
            return self.pos_embed
        cached = self._pos_embed_cache.get(tgt_size)
        if cached is not None:
            return cached
        resized = _get_abs_pos_sam(self.pos_embed, tgt_size)
        self._pos_embed_cache[tgt_size] = resized
        return resized

    def __call__(self, x: mx.array) -> mx.array:
        x = self.patch_embed(x)
        x = x + self._cached_abs_pos(x.shape[1])
        for block in self.blocks:
            x = block(x)
        for layer in self.neck:
            x = layer(x)
        x = self.net_2(x)
        return self.net_3(x)


class Qwen2EncoderAttention(nn.Module):
    """GQA self-attention inside the DeepEncoder V2 Qwen2-0.5B encoder."""

    def __init__(self, config: DeepseekOCR2Qwen2EncoderConfig) -> None:
        super().__init__()
        self.num_heads = config.heads
        self.num_kv_heads = config.kv_heads
        self.num_kv_groups = config.heads // config.kv_heads
        self.head_dim = config.dim // config.heads
        self.scale = self.head_dim**-0.5
        self.rope_theta = config.rope_theta
        self.q_proj = nn.Linear(config.dim, config.heads * self.head_dim, bias=True)
        self.k_proj = nn.Linear(config.dim, config.kv_heads * self.head_dim, bias=True)
        self.v_proj = nn.Linear(config.dim, config.kv_heads * self.head_dim, bias=True)
        self.o_proj = nn.Linear(config.heads * self.head_dim, config.dim, bias=False)

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: mx.array,
    ) -> mx.array:
        bsz, seq_len, _ = hidden_states.shape
        q = (
            self.q_proj(hidden_states)
            .reshape(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        k = (
            self.k_proj(hidden_states)
            .reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        v = (
            self.v_proj(hidden_states)
            .reshape(bsz, seq_len, self.num_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        q = mx.fast.rope(
            q,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=0,
        )
        k = mx.fast.rope(
            k,
            self.head_dim,
            traditional=False,
            base=self.rope_theta,
            scale=1.0,
            offset=0,
        )
        out = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.scale, mask=attention_mask
        )
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        return self.o_proj(out)


class Qwen2EncoderMLP(nn.Module):
    """SwiGLU MLP inside the DeepEncoder V2 Qwen2-0.5B encoder."""

    def __init__(self, config: DeepseekOCR2Qwen2EncoderConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.dim, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class Qwen2EncoderLayer(nn.Module):
    """One Qwen2-0.5B visual flow encoder layer."""

    def __init__(self, config: DeepseekOCR2Qwen2EncoderConfig) -> None:
        super().__init__()
        self.self_attn = Qwen2EncoderAttention(config)
        self.mlp = Qwen2EncoderMLP(config)
        self.input_layernorm = nn.RMSNorm(config.dim, eps=config.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(config.dim, eps=config.rms_norm_eps)

    def __call__(
        self,
        hidden_states: mx.array,
        attention_mask: mx.array,
    ) -> mx.array:
        hidden_states = hidden_states + self.self_attn(
            self.input_layernorm(hidden_states), attention_mask
        )
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DeepseekOCR2Qwen2Encoder(nn.Module):
    """Bidirectional-visual / causal-flow query encoder for DeepEncoder V2."""

    def __init__(self, config: DeepseekOCR2Qwen2EncoderConfig) -> None:
        super().__init__()
        self.config = config
        self.query_1024 = mx.zeros((config.query_1024_tokens, config.dim))
        self.query_768 = mx.zeros((config.query_768_tokens, config.dim))
        self.layers = [Qwen2EncoderLayer(config) for _ in range(config.layers)]
        self.norm = nn.RMSNorm(config.dim, eps=config.rms_norm_eps)
        self._hybrid_mask_cache: dict[tuple[int, int, mx.Dtype], mx.array] = {}

    def _build_hybrid_mask(
        self, num_image_tokens: int, num_queries: int, dtype: mx.Dtype
    ) -> mx.array:
        key = (num_image_tokens, num_queries, dtype)
        cached = self._hybrid_mask_cache.get(key)
        if cached is not None:
            return cached
        top_left = mx.zeros((num_image_tokens, num_image_tokens), dtype=mx.float32)
        top_right = mx.full((num_image_tokens, num_queries), -1e9, dtype=mx.float32)
        bottom_left = mx.zeros((num_queries, num_image_tokens), dtype=mx.float32)
        bottom_right = mx.triu(
            mx.full((num_queries, num_queries), -1e9, dtype=mx.float32), k=1
        )
        top = mx.concatenate([top_left, top_right], axis=1)
        bottom = mx.concatenate([bottom_left, bottom_right], axis=1)
        mask = mx.concatenate([top, bottom], axis=0).astype(dtype)[None, None, :, :]
        self._hybrid_mask_cache[key] = mask
        return mask

    def __call__(self, sam_features: mx.array) -> mx.array:
        batch_size = sam_features.shape[0]
        flat = sam_features.reshape(batch_size, -1, self.config.dim)
        num_image_tokens = flat.shape[1]
        if num_image_tokens == self.query_768.shape[0]:
            query_embed = self.query_768
        else:
            query_embed = self.query_1024
        num_queries = query_embed.shape[0]
        queries = mx.broadcast_to(
            query_embed[None, :, :], (batch_size, num_queries, self.config.dim)
        )
        hidden = mx.concatenate([flat, queries], axis=1)
        attention_mask = self._build_hybrid_mask(
            num_image_tokens, num_queries, hidden.dtype
        )
        for layer in self.layers:
            hidden = layer(hidden, attention_mask)
        hidden = self.norm(hidden)
        return hidden[:, -num_queries:, :]


class DeepseekOCR2VisionModel(nn.Module):
    """Wrapper matching ``vision_model.qwen2_encoder`` checkpoint prefix."""

    def __init__(self, config: DeepseekOCR2Qwen2EncoderConfig) -> None:
        super().__init__()
        self.qwen2_encoder = DeepseekOCR2Qwen2Encoder(config)

    def __call__(self, sam_features: mx.array) -> mx.array:
        return self.qwen2_encoder(sam_features)


class DeepseekOCR2Projector(nn.Module):
    """Linear visual-to-language projector."""

    def __init__(self, input_dim: int, n_embed: int) -> None:
        super().__init__()
        self.layers = nn.Linear(input_dim, n_embed, bias=True)

    def __call__(self, x: mx.array) -> mx.array:
        return self.layers(x)


class DeepseekOCR2Attention(nn.Module):
    """Llama-style multi-head attention on ``LayerAttentionContext``."""

    def __init__(self, config: DeepseekOCR2ModelConfig) -> None:
        super().__init__()
        dim = config.hidden_size
        self.n_heads = config.num_attention_heads
        self.n_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.scale = self.head_dim**-0.5
        self.rope_theta = config.rope_theta
        self.rope_traditional = config.rope_traditional
        self.q_proj = nn.Linear(
            dim, self.n_heads * self.head_dim, bias=config.attention_bias
        )
        self.k_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.v_proj = nn.Linear(
            dim, self.n_kv_heads * self.head_dim, bias=config.attention_bias
        )
        self.o_proj = nn.Linear(
            self.n_heads * self.head_dim, dim, bias=config.attention_bias
        )

    def __call__(
        self,
        x: mx.array,
        positions: mx.array,
        attention_context: LayerAttentionContext,
        attention_mask: str | None = None,
    ) -> mx.array:
        batch_size, seq_len, _ = x.shape
        queries = (
            self.q_proj(x)
            .reshape(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        keys = (
            self.k_proj(x)
            .reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        values = (
            self.v_proj(x)
            .reshape(batch_size, seq_len, self.n_kv_heads, self.head_dim)
            .transpose(0, 2, 1, 3)
        )
        offsets = positions[:, 0]
        queries = mx.fast.rope(
            queries,
            self.head_dim,
            traditional=self.rope_traditional,
            base=self.rope_theta,
            scale=1.0,
            offset=offsets,
        )
        keys = mx.fast.rope(
            keys,
            self.head_dim,
            traditional=self.rope_traditional,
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


class DeepseekOCR2Mlp(nn.Module):
    """Dense SwiGLU feed-forward block."""

    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class DeepseekOCR2MoEGate(nn.Module):
    """Top-k router for DeepSeek-MoE layers."""

    def __init__(self, config: DeepseekOCR2ModelConfig) -> None:
        super().__init__()
        assert config.n_routed_experts is not None
        self.scoring_func = config.scoring_func
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.routed_scaling_factor = config.routed_scaling_factor
        self.topk_method = config.topk_method
        self.weight = mx.zeros((self.n_routed_experts, config.hidden_size))

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        gates = x @ self.weight.T
        if self.scoring_func == "softmax":
            scores = mx.softmax(gates, axis=-1, precise=True)
        elif self.scoring_func == "sigmoid":
            scores = mx.sigmoid(gates)
        else:
            raise ValueError(f"unsupported MoE scoring function {self.scoring_func!r}")
        k = self.top_k
        indices = mx.argpartition(scores, kth=-k, axis=-1)[..., -k:]
        selected = mx.take_along_axis(scores, indices, axis=-1)
        return indices, selected * self.routed_scaling_factor


class DeepseekOCR2MoE(nn.Module):
    """Sparse routed MoE with optional shared experts."""

    def __init__(self, config: DeepseekOCR2ModelConfig) -> None:
        super().__init__()
        assert config.n_routed_experts is not None
        self.gate = DeepseekOCR2MoEGate(config)
        self.switch_mlp = SwitchGLU(
            config.hidden_size, config.moe_intermediate_size, config.n_routed_experts
        )
        self.has_shared = (
            config.n_shared_experts is not None and config.n_shared_experts > 0
        )
        if self.has_shared:
            assert config.n_shared_experts is not None
            self.shared_experts = DeepseekOCR2Mlp(
                config.hidden_size,
                config.moe_intermediate_size * config.n_shared_experts,
            )

    def __call__(self, x: mx.array) -> mx.array:
        indices, scores = self.gate(x)
        y = self.switch_mlp(x, indices)
        y = (y * scores[..., None]).sum(axis=-2)
        if self.has_shared:
            y = y + self.shared_experts(x)
        return y


class DeepseekOCR2DecoderLayer(nn.Module):
    """One DeepSeek-MoE 3B decoder layer."""

    def __init__(self, config: DeepseekOCR2ModelConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = DeepseekOCR2Attention(config)
        use_moe = (
            config.n_routed_experts is not None
            and layer_idx >= config.first_k_dense_replace
            and layer_idx % config.moe_layer_freq == 0
        )
        self.mlp: nn.Module = (
            DeepseekOCR2MoE(config)
            if use_moe
            else DeepseekOCR2Mlp(config.hidden_size, config.intermediate_size)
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
        residual = self.self_attn(
            self.input_layernorm(x),
            positions,
            attention_context,
            attention_mask,
        )
        hidden = x + residual
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class DeepseekOCR2TextModel(nn.Module):
    """DeepSeek-MoE 3B text backbone."""

    def __init__(self, config: DeepseekOCR2ModelConfig) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = [
            DeepseekOCR2DecoderLayer(config, idx)
            for idx in range(config.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)


class DeepseekOCR2LanguageModel(nn.Module):
    """Language wrapper matching ``language_model.*`` checkpoint prefixes."""

    def __init__(self, config: DeepseekOCR2ModelConfig) -> None:
        super().__init__()
        self.model = DeepseekOCR2TextModel(config)
        if not config.tie_word_embeddings:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)


class DeepseekOCR2ForCausalLM(nn.Module):
    """Native MLX DeepSeek-OCR-2 model with DeepEncoder V2 and MoE decoder."""

    def __init__(self, config: DeepseekOCR2ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.num_layers = config.num_hidden_layers
        self.sam_model = DeepseekOCR2SamEncoder(config.sam_config)
        self.vision_model = DeepseekOCR2VisionModel(config.qwen2_encoder_config)
        self.projector = DeepseekOCR2Projector(
            config.projector_input_dim, config.projector_n_embed
        )
        self.view_separator = mx.zeros((config.projector_n_embed,))
        self.language_model = DeepseekOCR2LanguageModel(config)
        self._vision_cache: VisionFeatureCache | None = None

    def clear_vision_cache(self) -> None:
        """Drop all cached DeepEncoder V2 visual embeddings."""

        if self._vision_cache is not None:
            self._vision_cache.clear()

    def _encode_single_entry(self, entry: DeepseekOCR2ImageEntry) -> mx.array:
        parts: list[mx.array] = []
        if entry.local_patches is not None and entry.local_patches.shape[0] > 0:
            patches_hwc = entry.local_patches.transpose(0, 2, 3, 1)
            sam_local = self.sam_model(patches_hwc)
            vis_local = self.vision_model(sam_local)
            proj_local = self.projector(vis_local)
            parts.append(proj_local.reshape(-1, proj_local.shape[-1]))
        global_hwc = entry.global_image.transpose(0, 2, 3, 1)
        sam_global = self.sam_model(global_hwc)
        vis_global = self.vision_model(sam_global)
        parts.append(self.projector(vis_global)[0])
        parts.append(self.view_separator[None, :])
        return mx.concatenate(parts, axis=0)

    def encode_vision(self, mm: MultimodalPrompt) -> mx.array:
        """Encode or reuse projected DeepEncoder V2 visual tokens."""

        state = mm.state
        if state.encoded_image_features is not None:
            return state.encoded_image_features
        entries: tuple[DeepseekOCR2ImageEntry, ...] | None = mm.extra.get("ocr_entries")
        decoded_images: tuple[DecodedImage, ...] | None = mm.extra.get("decoded_images")
        image_cfg: DeepseekOCR2ImageConfig | None = mm.extra.get("image_config")
        use_metal_resize = bool(mm.extra.get("use_metal_resize", False))
        started = time.perf_counter()
        encoded_parts: list[mx.array] = []
        for idx, (digest, grid) in enumerate(
            zip(mm.image_digests, mm.image_grids, strict=True)
        ):
            cache_key = (digest, grid)
            cached = (
                self._vision_cache.get(cache_key)
                if self._vision_cache is not None
                else None
            )
            if cached is not None:
                encoded_parts.append(cached[0])
                state.vision_cache_hits += 1
            else:
                if entries is not None:
                    entry = entries[idx]
                else:
                    assert decoded_images is not None and image_cfg is not None
                    built, *_ = preprocess_deepseek_ocr2_images(
                        [decoded_images[idx]],
                        image_cfg,
                        tokens_per_patch=self.config.qwen2_encoder_config.query_768_tokens,
                        tokens_per_global=self.config.qwen2_encoder_config.query_1024_tokens,
                        use_metal_resize=use_metal_resize,
                    )
                    entry = built[0]
                feats = self._encode_single_entry(entry)
                mx.eval(feats)
                encoded_parts.append(feats)
                state.vision_cache_misses += 1
                if self._vision_cache is not None:
                    self._vision_cache.put(cache_key, (feats, ()))
        mm.extra.pop("decoded_images", None)
        mm.extra.pop("ocr_entries", None)
        combined = (
            mx.concatenate(encoded_parts, axis=0)
            if len(encoded_parts) > 1
            else encoded_parts[0]
        )
        state.vision_encode_ms += max(0, int((time.perf_counter() - started) * 1000))
        state.encoded_image_features = combined
        return combined

    def __call__(
        self,
        input_ids: mx.array,
        positions: mx.array,
        forward_batch: ForwardBatch,
    ) -> mx.array:
        batch_size = input_ids.shape[0]
        hidden = self.language_model.model.embed_tokens(input_ids)
        mm_rows = forward_batch.multimodal
        has_mm_rows = mm_rows is not None and any(row is not None for row in mm_rows)
        if forward_batch.forward_mode is not ForwardMode.DECODE and has_mm_rows:
            assert mm_rows is not None
            chunk_starts = forward_batch.chunk_starts or tuple(
                int(positions[row, 0].item()) for row in range(batch_size)
            )
            updated_rows: list[mx.array] = []
            any_visual = False
            for row_idx in range(batch_size):
                row_hidden = hidden[row_idx]
                row_mm = mm_rows[row_idx]
                tok_len = forward_batch.token_lengths[row_idx]
                start = chunk_starts[row_idx]
                end = start + tok_len
                if row_mm is not None:
                    local_pos, feat_pos = _chunk_visual_indices(
                        row_mm.visual_token_indices, start, end
                    )
                    if local_pos:
                        any_visual = True
                        merge_started = time.perf_counter()
                        img_feats = self.encode_vision(row_mm)
                        local_idx = mx.array(local_pos, dtype=mx.int32)
                        feat_idx = mx.array(feat_pos, dtype=mx.int32)
                        selected = img_feats[feat_idx].astype(row_hidden.dtype)
                        row_hidden = mx.array(row_hidden)
                        row_hidden[local_idx] = selected
                        row_mm.state.multimodal_merge_ms += max(
                            0, int((time.perf_counter() - merge_started) * 1000)
                        )
                    if end >= row_mm.prompt_length:
                        row_mm.state.encoded_image_features = None
                        row_mm.extra.pop("decoded_images", None)
                        row_mm.extra.pop("ocr_entries", None)
                updated_rows.append(row_hidden)
            if any_visual:
                hidden = mx.stack(updated_rows, axis=0)
        layer_attention = forward_batch.layer_attention
        if len(layer_attention) != len(self.language_model.model.layers):
            raise ValueError("DeepSeek-OCR-2 requires one attention context per layer")
        for layer, attention_context in zip(
            self.language_model.model.layers, layer_attention, strict=True
        ):
            hidden = layer(
                hidden,
                positions,
                attention_context,
                forward_batch.attention_mask,
            )
        hidden = self.language_model.model.norm(hidden)
        hidden = select_logits_positions(hidden, forward_batch)
        if self.config.tie_word_embeddings:
            return self.language_model.model.embed_tokens.as_linear(hidden)
        return self.language_model.lm_head(hidden)


def _chunk_visual_indices(
    visual_positions: tuple[int, ...], start: int, end: int
) -> tuple[list[int], list[int]]:
    local_indices: list[int] = []
    feature_indices: list[int] = []
    for feat_idx, prompt_pos in enumerate(visual_positions):
        if start <= prompt_pos < end:
            local_indices.append(prompt_pos - start)
            feature_indices.append(feat_idx)
    return local_indices, feature_indices


def find_closest_aspect_ratio(
    aspect_ratio: float,
    target_ratios: Sequence[tuple[int, int]],
    width: int,
    height: int,
    image_size: int,
) -> tuple[int, int]:
    """Select the DeepSeek-VL2 dynamic crop grid matching ``aspect_ratio``."""

    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif (
            ratio_diff == best_ratio_diff
            and area > 0.5 * image_size * image_size * ratio[0] * ratio[1]
        ):
            best_ratio = ratio
    return best_ratio


def select_ocr_crop_grid(
    width: int,
    height: int,
    *,
    min_num: int = 1,
    max_num: int = 6,
    image_size: int = 768,
) -> tuple[int, int]:
    """Choose the ``(cols, rows)`` dynamic tile grid for an image."""

    aspect_ratio = width / height
    ratios = sorted(
        {
            (i, j)
            for n in range(min_num, max_num + 1)
            for i in range(1, n + 1)
            for j in range(1, n + 1)
            if min_num <= i * j <= max_num
        },
        key=lambda item: item[0] * item[1],
    )
    return find_closest_aspect_ratio(aspect_ratio, ratios, width, height, image_size)


def dynamic_preprocess_ocr(
    image: Image.Image,
    *,
    min_num: int = 1,
    max_num: int = 6,
    image_size: int = 768,
) -> tuple[list[Image.Image], tuple[int, int]]:
    """Tile an input image into dynamic ``image_size x image_size`` local crops."""

    orig_width, orig_height = image.size
    cols, rows = select_ocr_crop_grid(
        orig_width,
        orig_height,
        min_num=min_num,
        max_num=max_num,
        image_size=image_size,
    )
    target_width = image_size * cols
    target_height = image_size * rows
    blocks = cols * rows
    resized = image.resize((target_width, target_height))
    crops: list[Image.Image] = []
    for idx in range(blocks):
        x0 = (idx % cols) * image_size
        y0 = (idx // cols) * image_size
        crops.append(resized.crop((x0, y0, x0 + image_size, y0 + image_size)))
    return crops, (cols, rows)


def _pil_to_normalized_chw_bf16(
    image: Image.Image,
    mean: tuple[float, float, float],
    std: tuple[float, float, float],
    normalize: bool,
) -> mx.array:
    arr = mx.array(np.array(image)) / 255.0
    arr = mx.transpose(arr, [2, 0, 1])
    if normalize:
        mean_arr = mx.array(mean, dtype=mx.float32).reshape(-1, 1, 1)
        std_arr = mx.array(std, dtype=mx.float32).reshape(-1, 1, 1)
        arr = (arr - mean_arr) / std_arr
    return arr.astype(mx.bfloat16)


def preprocess_deepseek_ocr2_images(
    images: Sequence[DecodedImage],
    config: DeepseekOCR2ImageConfig,
    *,
    tokens_per_patch: int = TOKENS_PER_LOCAL_PATCH,
    tokens_per_global: int = TOKENS_PER_GLOBAL_VIEW,
    use_metal_resize: bool = False,
) -> tuple[
    tuple[DeepseekOCR2ImageEntry, ...],
    tuple[str, ...],
    tuple[tuple[int, int, int], ...],
    tuple[int, ...],
]:
    """Build padded global views and dynamic local crops for DeepSeek-OCR-2."""

    pad_color = tuple(int(c * 255) for c in config.image_mean)
    entries: list[DeepseekOCR2ImageEntry] = []
    digests: list[str] = []
    grids: list[tuple[int, int, int]] = []
    token_counts: list[int] = []
    for item in images:
        if use_metal_resize:
            if config.cropping and config.min_patches > 0:
                cols, rows = select_ocr_crop_grid(
                    item.width,
                    item.height,
                    min_num=config.min_patches,
                    max_num=config.max_patches,
                    image_size=config.image_size,
                )
                num_patches = cols * rows
                spatial_crop = (cols, rows)
            else:
                cols, rows = 0, 0
                num_patches = 0
                spatial_crop = (0, 0)
            local_patches, global_tensor = preprocess_deepseek_ocr2_views_metal(
                item.image,
                base_size=config.base_size,
                image_size=config.image_size,
                cols=cols,
                rows=rows,
                image_mean=config.image_mean,
                image_std=config.image_std,
                normalize=config.normalize,
            )
        else:
            global_view = ImageOps.pad(
                item.image,
                (config.base_size, config.base_size),
                color=pad_color,
            )
            global_tensor = _pil_to_normalized_chw_bf16(
                global_view, config.image_mean, config.image_std, config.normalize
            )[None]
            if config.cropping and config.min_patches > 0:
                crops, (cols, rows) = dynamic_preprocess_ocr(
                    item.image,
                    min_num=config.min_patches,
                    max_num=config.max_patches,
                    image_size=config.image_size,
                )
                patch_tensors = [
                    _pil_to_normalized_chw_bf16(
                        crop, config.image_mean, config.image_std, config.normalize
                    )
                    for crop in crops
                ]
                local_patches = (
                    mx.stack(patch_tensors, axis=0) if patch_tensors else None
                )
                num_patches = len(patch_tensors)
                spatial_crop = (cols, rows)
            else:
                local_patches = None
                num_patches = 0
                spatial_crop = (0, 0)
        num_tokens = (
            num_patches * tokens_per_patch + tokens_per_global + TOKENS_VIEW_SEPARATOR
        )
        entries.append(
            DeepseekOCR2ImageEntry(
                local_patches=local_patches,
                global_image=global_tensor,
                spatial_crop=spatial_crop,
                num_tokens=num_tokens,
            )
        )
        digests.append(item.sha256)
        grids.append((1, spatial_crop[0], spatial_crop[1]))
        token_counts.append(num_tokens)
    return tuple(entries), tuple(digests), tuple(grids), tuple(token_counts)


def load_deepseek_ocr2_image_config(model_path: Path) -> DeepseekOCR2ImageConfig:
    """Read DeepSeek-OCR-2 image normalization settings from checkpoint JSON."""

    raw: dict[str, Any] = {}
    proc_path = model_path / "processor_config.json"
    if proc_path.exists():
        raw.update(json.loads(proc_path.read_text(encoding="utf-8")))
    mean = raw.get("image_mean") or [0.5, 0.5, 0.5]
    std = raw.get("image_std") or [0.5, 0.5, 0.5]
    resolutions = raw.get("candidate_resolutions")
    base_size = (
        int(resolutions[0][0])
        if isinstance(resolutions, list)
        and resolutions
        and isinstance(resolutions[0], list)
        and resolutions[0]
        else 1024
    )
    return DeepseekOCR2ImageConfig(
        base_size=base_size,
        image_size=768,
        cropping=True,
        min_patches=1,
        max_patches=6,
        image_mean=(float(mean[0]), float(mean[1]), float(mean[2])),
        image_std=(float(std[0]), float(std[1]), float(std[2])),
        normalize=bool(raw.get("normalize", True)),
        image_token=str(raw.get("image_token", DEFAULT_IMAGE_TOKEN)),
    )


class DeepseekOCR2MultimodalProcessor:
    """Build exact DeepSeek-OCR-2 prompt tokens, dynamic crops, and prefix keys."""

    def __init__(
        self,
        model_path: Path,
        config: DeepseekOCR2ModelConfig,
        *,
        max_images: int = 5,
        image_config: DeepseekOCR2ImageConfig | None = None,
    ) -> None:
        self.model_path = model_path
        self.config = config
        self.image_config = image_config or load_deepseek_ocr2_image_config(model_path)
        self.max_images = max_images
        self.use_metal_resize: bool = False

    def prepare(
        self,
        request: ChatCompletionRequest,
        tokenizer: Any,
    ) -> tuple[tuple[int, ...], tuple[int, ...] | None, MultimodalPrompt | None]:
        """Prepare a DeepSeek-OCR-2 chat request containing zero or more images."""

        image_urls = _extract_image_urls(request.messages)
        if not image_urls:
            return (), None, None
        decode_started = time.perf_counter()
        decoded = decode_image_sources(image_urls, max_images=self.max_images)
        decode_ms = max(0, int((time.perf_counter() - decode_started) * 1000))
        prep_started = time.perf_counter()
        tokens_per_patch = self.config.qwen2_encoder_config.query_768_tokens
        tokens_per_global = self.config.qwen2_encoder_config.query_1024_tokens
        digests_list: list[str] = []
        grids_list: list[tuple[int, int, int]] = []
        token_counts_list: list[int] = []
        for item in decoded:
            if self.image_config.cropping and self.image_config.min_patches > 0:
                cols, rows = select_ocr_crop_grid(
                    item.width,
                    item.height,
                    min_num=self.image_config.min_patches,
                    max_num=self.image_config.max_patches,
                    image_size=self.image_config.image_size,
                )
                num_patches = cols * rows
                spatial_crop = (cols, rows)
            else:
                num_patches = 0
                spatial_crop = (0, 0)
            digests_list.append(item.sha256)
            grids_list.append((1, spatial_crop[0], spatial_crop[1]))
            token_counts_list.append(
                num_patches * tokens_per_patch
                + tokens_per_global
                + TOKENS_VIEW_SEPARATOR
            )
        digests = tuple(digests_list)
        grids = tuple(grids_list)
        token_counts = tuple(token_counts_list)
        preprocess_ms = max(0, int((time.perf_counter() - prep_started) * 1000))
        conversation = _render_ocr_conversation(
            request.messages, self.image_config.image_token
        )
        image_token = self.image_config.image_token
        placeholder_count = conversation.count(image_token)
        if placeholder_count != len(token_counts):
            raise ValueError(
                f"DeepSeek-OCR-2 prompt has {placeholder_count} image tags for "
                f"{len(token_counts)} images"
            )
        raw_tokenizer = getattr(tokenizer, "_tokenizer", tokenizer)
        image_tok_id = self.config.image_token_id
        splits = conversation.split(image_token)
        prompt_tokens_list: list[int] = [self.config.bos_token_id]
        visual_positions: list[int] = []
        for seg_idx, num_img_tokens in enumerate(token_counts):
            seg_text = splits[seg_idx]
            if seg_text:
                prompt_tokens_list.extend(
                    int(tok)
                    for tok in raw_tokenizer.encode(seg_text, add_special_tokens=False)
                )
            start_pos = len(prompt_tokens_list)
            prompt_tokens_list.extend([image_tok_id] * num_img_tokens)
            visual_positions.extend(range(start_pos, start_pos + num_img_tokens))
        tail = splits[-1]
        if tail:
            prompt_tokens_list.extend(
                int(tok) for tok in raw_tokenizer.encode(tail, add_special_tokens=False)
            )
        prompt_tokens = tuple(prompt_tokens_list)
        prefix_keys = build_multimodal_prefix_keys(
            prompt_tokens,
            image_token_id=image_tok_id,
            image_digests=digests,
            image_grids=grids,
            image_token_counts=token_counts,
        )
        mm = MultimodalPrompt(
            pixel_values=None,
            image_grid_thw=None,
            image_digests=digests,
            image_grids=grids,
            image_token_counts=token_counts,
            visual_token_indices=tuple(visual_positions),
            prompt_length=len(prompt_tokens),
            mrope_positions=None,
            rope_delta=0,
            image_decode_ms=decode_ms,
            image_preprocess_ms=preprocess_ms,
            extra={
                "decoded_images": decoded,
                "image_config": self.image_config,
                "use_metal_resize": self.use_metal_resize,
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


def _render_ocr_conversation(messages: Sequence[ChatMessage], image_token: str) -> str:
    rendered_parts: list[str] = []
    for message in messages:
        if isinstance(message.content, str):
            rendered_parts.append(message.content)
            continue
        img_count = sum(1 for part in message.content if isinstance(part, ImageContent))
        text_chunks = [
            part.text for part in message.content if isinstance(part, TextContent)
        ]
        joined_text = "".join(text_chunks)
        if img_count > 0 and joined_text.count(image_token) == img_count:
            rendered_parts.append(joined_text)
        else:
            pieces: list[str] = []
            for part in message.content:
                if isinstance(part, ImageContent):
                    pieces.append(f"{image_token}\n")
                elif isinstance(part, TextContent):
                    pieces.append(part.text)
            rendered_parts.append("".join(pieces))
    return "\n".join(part for part in rendered_parts if part)


def parse_deepseek_ocr2_config(payload: dict[str, Any]) -> DeepseekOCR2ModelConfig:
    """Parse and validate a DeepSeek-OCR-2 Hugging Face or MLX config."""

    architectures = payload.get("architectures")
    architecture = (
        architectures[0] if isinstance(architectures, list) and architectures else None
    )
    if architecture is None and payload.get("model_type") == "deepseekocr_2":
        architecture = "DeepseekOCR2ForCausalLM"
    if architecture != "DeepseekOCR2ForCausalLM":
        raise ValueError("expected architectures[0]='DeepseekOCR2ForCausalLM'")
    lang = payload.get("language_config") or payload.get("text_config") or payload
    vision = payload.get("vision_config") or {}
    projector = payload.get("projector_config") or {}
    if bool(lang.get("use_mla", payload.get("use_mla", False))):
        raise ValueError("DeepSeek-OCR-2 native decoder expects use_mla=false")
    hidden_size = int(lang["hidden_size"])
    num_heads = int(lang["num_attention_heads"])
    num_kv_heads = int(lang.get("num_key_value_heads") or num_heads)
    head_dim = hidden_size // num_heads
    if num_heads <= 0 or num_kv_heads <= 0 or hidden_size % num_heads != 0:
        raise ValueError("invalid DeepSeek-OCR-2 attention head geometry")
    width_cfg = vision.get("width") if isinstance(vision.get("width"), dict) else {}
    sam_raw = (
        width_cfg.get("sam_vit_b")
        if isinstance(width_cfg.get("sam_vit_b"), dict)
        else {}
    )
    qwen2_raw = (
        width_cfg.get("qwen2-0-5b")
        if isinstance(width_cfg.get("qwen2-0-5b"), dict)
        else {}
    )
    qwen2_dim = int(qwen2_raw.get("dim", 896))
    sam_cfg = DeepseekOCR2SamConfig(
        image_size=int(vision.get("image_size", 1024)),
        patch_size=int(sam_raw.get("patch_size", 16)),
        embed_dim=int(sam_raw.get("width", 768)),
        depth=int(sam_raw.get("layers", 12)),
        num_heads=int(sam_raw.get("heads", 12)),
        mlp_ratio=4.0,
        out_chans=int(sam_raw.get("out_chans", 256)),
        window_size=int(sam_raw.get("window_size", 14)),
        global_attn_indexes=tuple(
            int(v) for v in sam_raw.get("global_attn_indexes", (2, 5, 8, 11))
        ),
        final_out_chans=qwen2_dim,
    )
    qwen2_cfg = DeepseekOCR2Qwen2EncoderConfig(
        dim=qwen2_dim,
        layers=int(qwen2_raw.get("layers", 24)),
        heads=int(qwen2_raw.get("heads", 14)),
        kv_heads=int(qwen2_raw.get("kv_heads", 2)),
        intermediate_size=int(qwen2_raw.get("intermediate_size", 4864)),
        rms_norm_eps=float(qwen2_raw.get("rms_norm_eps", 1e-6)),
        rope_theta=float(qwen2_raw.get("rope_theta", 1_000_000.0)),
        query_1024_tokens=int(
            qwen2_raw.get("query_1024_tokens", TOKENS_PER_GLOBAL_VIEW)
        ),
        query_768_tokens=int(qwen2_raw.get("query_768_tokens", TOKENS_PER_LOCAL_PATCH)),
    )
    raw_dtype = str(
        lang.get("torch_dtype") or payload.get("torch_dtype") or "bfloat16"
    ).lower()
    kv_cache_dtype = "bfloat16" if raw_dtype == "bfloat16" else "float16"
    quantization = payload.get("quantization") or payload.get("quantization_config")
    raw_routed = lang.get("n_routed_experts", payload.get("n_routed_experts"))
    raw_shared = lang.get("n_shared_experts", payload.get("n_shared_experts"))
    return DeepseekOCR2ModelConfig(
        architecture_class=architecture,
        model_type=str(payload.get("model_type", "deepseekocr_2")),
        hidden_size=hidden_size,
        intermediate_size=int(lang["intermediate_size"]),
        moe_intermediate_size=int(
            lang.get("moe_intermediate_size", lang["intermediate_size"])
        ),
        num_hidden_layers=int(lang["num_hidden_layers"]),
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=int(lang["vocab_size"]),
        max_position_embeddings=int(lang.get("max_position_embeddings", 8192)),
        rms_norm_eps=float(lang.get("rms_norm_eps", 1e-6)),
        rope_theta=float(lang.get("rope_theta", 10_000.0)),
        rope_traditional=bool(lang.get("rope_traditional", False)),
        n_routed_experts=None if raw_routed is None else int(raw_routed),
        n_shared_experts=None if raw_shared is None else int(raw_shared),
        num_experts_per_tok=int(lang.get("num_experts_per_tok", 6)),
        first_k_dense_replace=int(lang.get("first_k_dense_replace", 1)),
        moe_layer_freq=int(lang.get("moe_layer_freq", 1)),
        routed_scaling_factor=float(lang.get("routed_scaling_factor", 1.0)),
        scoring_func=str(lang.get("scoring_func", "softmax")),
        topk_method=str(lang.get("topk_method", "greedy")),
        n_group=int(lang.get("n_group", 1)),
        topk_group=int(lang.get("topk_group", 1)),
        attention_bias=bool(lang.get("attention_bias", False)),
        tie_word_embeddings=bool(lang.get("tie_word_embeddings", False)),
        bos_token_id=int(lang.get("bos_token_id", payload.get("bos_token_id", 0))),
        eos_token_id=int(lang.get("eos_token_id", payload.get("eos_token_id", 1))),
        image_token_id=int(payload.get("image_token_index", DEFAULT_IMAGE_TOKEN_ID)),
        tile_tag=str(payload.get("tile_tag", "2D")),
        global_view_pos=str(payload.get("global_view_pos", "head")),
        projector_input_dim=int(projector.get("input_dim", qwen2_dim)),
        projector_n_embed=int(projector.get("n_embed", hidden_size)),
        sam_config=sam_cfg,
        qwen2_encoder_config=qwen2_cfg,
        quantization=quantization,
        kv_cache_dtype=kv_cache_dtype,
    )


_EXPERT_KEY_RE = re.compile(
    r"^language_model\.model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)
_CONV2D_WEIGHT_SUFFIXES = (
    "neck.0.weight",
    "neck.2.weight",
    "sam_model.net_2.weight",
    "sam_model.net_3.weight",
    "patch_embed.proj.weight",
)


class DeepseekOCR2WeightAdapter:
    """Map DeepSeek-OCR-2 MLX or Hugging Face tensor names into the native graph."""

    def build_plan(self, index: WeightIndex) -> WeightMappingPlan:
        entries: list[WeightMappingEntry] = []
        for name, source_file in index.weight_map.items():
            canonical = _canonicalize_deepseek_ocr2_name(name)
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
            raise WeightMappingBug(
                "DeepSeek-OCR-2 checkpoint produced empty mapping plan"
            )
        return WeightMappingPlan(
            architecture_class="DeepseekOCR2ForCausalLM",
            source_files=index.source_files,
            entries=tuple(entries),
        )


def _canonicalize_deepseek_ocr2_name(source_name: str) -> str | None:
    if "position_ids" in source_name:
        return None
    key = source_name
    if "model.qwen2_model.model.model.layers" in key:
        key = key.replace(
            "model.qwen2_model.model.model.layers",
            "vision_model.qwen2_encoder.layers",
        )
    elif "model.qwen2_model.model.model.norm" in key:
        key = key.replace(
            "model.qwen2_model.model.model.norm",
            "vision_model.qwen2_encoder.norm",
        )
    elif (
        key == "model.qwen2_model.query_1024.weight"
        or key == "model.qwen2_model.query_1024"
    ):
        key = "vision_model.qwen2_encoder.query_1024"
    elif (
        key == "model.qwen2_model.query_768.weight"
        or key == "model.qwen2_model.query_768"
    ):
        key = "vision_model.qwen2_encoder.query_768"
    elif key.startswith("model.sam_model."):
        key = key.replace("model.sam_model.", "sam_model.", 1)
    elif key.startswith("model.vision_model."):
        key = key.replace("model.vision_model.", "vision_model.", 1)
    elif key.startswith("model.projector."):
        key = key.replace("model.projector.", "projector.", 1)
    elif key in {"model.view_seperator", "model.view_separator", "view_seperator"}:
        key = "view_separator"
    elif key.startswith("model.layers."):
        key = key.replace("model.layers.", "language_model.model.layers.", 1)
    elif key.startswith("model.embed_tokens."):
        key = key.replace(
            "model.embed_tokens.", "language_model.model.embed_tokens.", 1
        )
    elif key.startswith("model.norm."):
        key = key.replace("model.norm.", "language_model.model.norm.", 1)
    elif key.startswith("lm_head."):
        key = f"language_model.{key}"
    if (
        key.startswith(
            (
                "sam_model.",
                "vision_model.",
                "projector.",
                "language_model.",
            )
        )
        or key == "view_separator"
    ):
        return key
    raise WeightMappingBug(
        f"DeepSeek-OCR-2 has no mapping rule for tensor {source_name!r}"
    )


def _sanitize_conv2d_weight(name: str, arr: mx.array) -> mx.array:
    if arr.ndim != 4 or not name.endswith(_CONV2D_WEIGHT_SUFFIXES):
        return arr
    _, d1, d2, d3 = arr.shape
    if d1 == d2 and d1 != d3:
        return arr
    if d2 == d3 and d1 != d2:
        return arr.transpose(0, 2, 3, 1)
    return arr


def _stack_unpacked_experts(
    weights: list[tuple[str, mx.array]],
    num_experts: int | None,
) -> list[tuple[str, mx.array]]:
    if not num_experts:
        return weights
    grouped: dict[tuple[int, str, str], dict[int, mx.array]] = {}
    passthrough: list[tuple[str, mx.array]] = []
    for name, tensor in weights:
        match = _EXPERT_KEY_RE.match(name)
        if match is None:
            passthrough.append((name, tensor))
            continue
        layer_idx = int(match.group(1))
        expert_idx = int(match.group(2))
        proj = match.group(3)
        kind = match.group(4)
        grouped.setdefault((layer_idx, proj, kind), {})[expert_idx] = tensor
    for (layer_idx, proj, kind), by_expert in grouped.items():
        stacked = mx.stack([by_expert[idx] for idx in range(num_experts)], axis=0)
        passthrough.append(
            (
                f"language_model.model.layers.{layer_idx}.mlp.switch_mlp.{proj}.{kind}",
                stacked,
            )
        )
    return passthrough


def build_deepseek_ocr2_model(
    config: DeepseekOCR2ModelConfig,
    weights: list[tuple[str, mx.array]],
) -> DeepseekOCR2ForCausalLM:
    """Construct, quantize, and load the native DeepSeek-OCR-2 graph."""

    model = DeepseekOCR2ForCausalLM(config)
    stacked = _stack_unpacked_experts(weights, config.n_routed_experts)
    sanitized = [(name, _sanitize_conv2d_weight(name, arr)) for name, arr in stacked]
    _quantize_deepseek_ocr2(model, config, sanitized)
    model.load_weights(sanitized, strict=True)
    cache_bytes = vision_cache_bytes_from_env()
    if cache_bytes > 0:
        model._vision_cache = VisionFeatureCache(cache_bytes)
    _configure_deepseek_ocr2_kernels(model)
    model.eval()
    mx.eval(model.parameters())
    return model


def _configure_deepseek_ocr2_kernels(model: DeepseekOCR2ForCausalLM) -> None:
    if not mx.metal.is_available():
        return
    raw = os.environ.get("MLX_RUNTIME_VLM_PACKED_VIT_ATTENTION", "").strip().lower()
    use_fused_sam = raw in {"1", "true", "yes", "on"}
    for block in model.sam_model.blocks:
        block.attn._use_fused_relpos_attn = use_fused_sam


def _quantize_deepseek_ocr2(
    model: nn.Module,
    config: DeepseekOCR2ModelConfig,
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


def create_deepseek_ocr2_processor(
    model_path: Path,
    config: DeepseekOCR2ModelConfig,
    *,
    max_images: int = 5,
) -> DeepseekOCR2MultimodalProcessor:
    """Factory registered on ArchitectureSpec for DeepSeek-OCR-2 prep."""

    processor = DeepseekOCR2MultimodalProcessor(
        model_path, config, max_images=max_images
    )
    raw = os.environ.get("MLX_RUNTIME_VLM_METAL_RESIZE", "1").strip().lower()
    processor.use_metal_resize = mx.metal.is_available() and raw not in {
        "0",
        "false",
        "no",
        "off",
    }
    return processor


EntryClass = DeepseekOCR2ForCausalLM
