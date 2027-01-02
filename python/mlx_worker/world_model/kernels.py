"""Fused Metal 3D-RoPE QKV kernel and cached rotary tables for V-JEPA models."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx

from ..native_mlx.metal_source import metal_header
from .rope import separate_positions

_VJEPA_ROPE_QKV = """
    mlx_air::vjepa_rope_qkv<HEADS, TOKENS, WIDTH>(
        qkv, table, q_out, k_out, v_out, thread_position_in_grid);
"""


@lru_cache(maxsize=1)
def _rope_qkv_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="vjepa_rope_qkv",
        input_names=["qkv", "table"],
        output_names=["q_out", "k_out", "v_out"],
        source=_VJEPA_ROPE_QKV,
        header=metal_header("vjepa_rope_qkv.metal"),
    )


def _axis_cos_sin(
    pos: mx.array, dim: int, *, interleaved: bool
) -> tuple[mx.array, mx.array]:
    half = dim // 2
    omega = mx.arange(half, dtype=mx.float32) / float(half)
    omega = 1.0 / mx.power(10000.0, omega)
    freq = mx.expand_dims(pos.astype(mx.float32), axis=-1) * omega
    sin = mx.sin(freq)
    cos = mx.cos(freq)
    if interleaved:
        return mx.repeat(cos, 2, axis=-1), mx.repeat(sin, 2, axis=-1)
    return mx.concatenate([cos, cos], axis=-1), mx.concatenate([sin, sin], axis=-1)


@lru_cache(maxsize=64)
def cached_encoder_rope_table(
    seq_len: int,
    h_patches: int,
    w_patches: int,
    head_dim: int,
    interleaved: bool,
    interpolate_rope: bool,
    pretrained_grid_size: int,
) -> mx.array:
    """Build and cache the ``(seq_len, head_dim, 2)`` float32 ``(cos, sin)`` table."""

    d_dim = 2 * ((head_dim // 3) // 2)
    ids = mx.arange(seq_len)
    d_pos, h_pos, w_pos = separate_positions(ids, h_patches, w_patches)
    if interpolate_rope:
        h_pos = h_pos * float(pretrained_grid_size - 1) / float(max(h_patches - 1, 1))
        w_pos = w_pos * float(pretrained_grid_size - 1) / float(max(w_patches - 1, 1))

    cd, sd = _axis_cos_sin(d_pos, d_dim, interleaved=interleaved)
    ch, sh = _axis_cos_sin(h_pos, d_dim, interleaved=interleaved)
    cw, sw = _axis_cos_sin(w_pos, d_dim, interleaved=interleaved)
    rem = head_dim - 3 * d_dim
    if rem > 0:
        ones = mx.ones((seq_len, rem), dtype=mx.float32)
        zeros = mx.zeros((seq_len, rem), dtype=mx.float32)
        cos = mx.concatenate([cd, ch, cw, ones], axis=-1)
        sin = mx.concatenate([sd, sh, sw, zeros], axis=-1)
    else:
        cos = mx.concatenate([cd, ch, cw], axis=-1)
        sin = mx.concatenate([sd, sh, sw], axis=-1)
    table = mx.stack([cos, sin], axis=-1)
    mx.eval(table)
    return table


def rope_table_for_positions(
    position_ids: mx.array,
    h_patches: int,
    w_patches: int,
    head_dim: int,
    *,
    interleaved: bool,
    interpolate_rope: bool,
    pretrained_grid_size: int,
) -> mx.array:
    """Build a ``(seq_len, head_dim, 2)`` table for arbitrary 1D ``position_ids``."""

    d_dim = 2 * ((head_dim // 3) // 2)
    seq_len = int(position_ids.shape[0])
    d_pos, h_pos, w_pos = separate_positions(position_ids, h_patches, w_patches)
    if interpolate_rope:
        h_pos = h_pos * float(pretrained_grid_size - 1) / float(max(h_patches - 1, 1))
        w_pos = w_pos * float(pretrained_grid_size - 1) / float(max(w_patches - 1, 1))
    cd, sd = _axis_cos_sin(d_pos, d_dim, interleaved=interleaved)
    ch, sh = _axis_cos_sin(h_pos, d_dim, interleaved=interleaved)
    cw, sw = _axis_cos_sin(w_pos, d_dim, interleaved=interleaved)
    rem = head_dim - 3 * d_dim
    if rem > 0:
        ones = mx.ones((seq_len, rem), dtype=mx.float32)
        zeros = mx.zeros((seq_len, rem), dtype=mx.float32)
        cos = mx.concatenate([cd, ch, cw, ones], axis=-1)
        sin = mx.concatenate([sd, sh, sw, zeros], axis=-1)
    else:
        cos = mx.concatenate([cd, ch, cw], axis=-1)
        sin = mx.concatenate([sd, sh, sw], axis=-1)
    return mx.stack([cos, sin], axis=-1)


@lru_cache(maxsize=64)
def cached_ac_rope_table(
    start_frame: int,
    num_frames: int,
    h_patches: int,
    w_patches: int,
    grid_size: int,
    cond_tokens: int,
    head_dim: int,
) -> mx.array:
    """Build and cache the ``(T*(cond+HW), head_dim, 2)`` float32 table for AC blocks."""

    d_dim = 2 * ((head_dim // 3) // 2)
    hw = h_patches * w_patches
    frame_ids = mx.arange(num_frames * hw) + start_frame * hw
    d_pos, h_pos, w_pos = separate_positions(frame_ids, h_patches, w_patches)
    h_pos = h_pos * float(grid_size) / float(h_patches)
    w_pos = w_pos * float(grid_size) / float(w_patches)

    cd, sd = _axis_cos_sin(d_pos, d_dim, interleaved=False)
    ch, sh = _axis_cos_sin(h_pos, d_dim, interleaved=False)
    cw, sw = _axis_cos_sin(w_pos, d_dim, interleaved=False)
    rem = head_dim - 3 * d_dim
    if rem > 0:
        ones = mx.ones((num_frames * hw, rem), dtype=mx.float32)
        zeros = mx.zeros((num_frames * hw, rem), dtype=mx.float32)
        f_cos = mx.concatenate([cd, ch, cw, ones], axis=-1)
        f_sin = mx.concatenate([sd, sh, sw, zeros], axis=-1)
    else:
        f_cos = mx.concatenate([cd, ch, cw], axis=-1)
        f_sin = mx.concatenate([sd, sh, sw], axis=-1)
    f_cos = f_cos.reshape(num_frames, hw, head_dim)
    f_sin = f_sin.reshape(num_frames, hw, head_dim)

    t_pos = mx.repeat(
        mx.arange(start_frame, start_frame + num_frames, dtype=mx.float32), cond_tokens
    )
    c_cd, c_sd = _axis_cos_sin(t_pos, d_dim, interleaved=False)
    tail = head_dim - d_dim
    c_ones = mx.ones((num_frames * cond_tokens, tail), dtype=mx.float32)
    c_zeros = mx.zeros((num_frames * cond_tokens, tail), dtype=mx.float32)
    c_cos = mx.concatenate([c_cd, c_ones], axis=-1).reshape(
        num_frames, cond_tokens, head_dim
    )
    c_sin = mx.concatenate([c_sd, c_zeros], axis=-1).reshape(
        num_frames, cond_tokens, head_dim
    )

    cos = mx.concatenate([c_cos, f_cos], axis=1).reshape(
        num_frames * (cond_tokens + hw), head_dim
    )
    sin = mx.concatenate([c_sin, f_sin], axis=1).reshape(
        num_frames * (cond_tokens + hw), head_dim
    )
    table = mx.stack([cos, sin], axis=-1)
    mx.eval(table)
    return table


def fused_rope_qkv(
    qkv: mx.array, table: mx.array, num_heads: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Split fused ``(B, N, 3*H*D)`` QKV and apply 3D-RoPE to Q and K in one pass.

    Args:
        qkv: Fused projection output of shape ``(B, N, 3 * num_heads * head_dim)``.
        table: Float32 rotary table of shape ``(N, head_dim, 2)``.
        num_heads: Number of attention heads.

    Returns:
        Tuple ``(q, k, v)`` each of shape ``(B, num_heads, N, head_dim)``.
    """

    batch, tokens, total = qkv.shape
    width = total // (3 * num_heads)
    tg_y = 4 if tokens >= 4 else 1
    q, k, v = _rope_qkv_kernel()(
        inputs=[qkv, table],
        template=[
            ("T", qkv.dtype),
            ("HEADS", num_heads),
            ("TOKENS", tokens),
            ("WIDTH", width),
        ],
        grid=(width // 2, tokens, batch * num_heads),
        threadgroup=(width // 2, tg_y, 1),
        output_shapes=[
            (batch, num_heads, tokens, width),
            (batch, num_heads, tokens, width),
            (batch, num_heads, tokens, width),
        ],
        output_dtypes=[qkv.dtype, qkv.dtype, qkv.dtype],
    )
    return q, k, v
