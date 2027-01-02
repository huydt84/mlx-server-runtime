"""3D axial Rotary Position Embeddings and frame-causal masks for V-JEPA models."""

from __future__ import annotations

import mlx.core as mx


def separate_positions(
    ids: mx.array, h_patches: int, w_patches: int
) -> tuple[mx.array, mx.array, mx.array]:
    """Decompose flat spatio-temporal patch ids into ``(depth, height, width)``."""

    tokens_per_frame = h_patches * w_patches
    frame_ids = ids // tokens_per_frame
    remainder = ids - tokens_per_frame * frame_ids
    height_ids = remainder // w_patches
    width_ids = remainder - w_patches * height_ids
    return (
        frame_ids.astype(mx.float32),
        height_ids.astype(mx.float32),
        width_ids.astype(mx.float32),
    )


def rotate_queries_or_keys(
    x: mx.array, pos: mx.array, *, interleaved: bool
) -> mx.array:
    """Apply rotary position embeddings to one axis slice of queries or keys.

    Args:
        x: Tensor of shape ``(B, H, N, D)`` with even ``D``.
        pos: Position tensor broadcastable to ``(..., N)``.
        interleaved: ``True`` for V-JEPA 2.1 (interleaved frequency pairs),
            ``False`` for V-JEPA 2 and V-JEPA 2-AC (duplicated half-spectra).
    """

    dim = x.shape[-1]
    half = dim // 2
    omega = mx.arange(half, dtype=mx.float32) / float(half)
    omega = 1.0 / mx.power(10000.0, omega)
    freq = mx.expand_dims(pos.astype(mx.float32), axis=-1) * omega
    sin = mx.sin(freq)
    cos = mx.cos(freq)
    if interleaved:
        emb_sin = mx.repeat(sin, 2, axis=-1).astype(x.dtype)
        emb_cos = mx.repeat(cos, 2, axis=-1).astype(x.dtype)
    else:
        emb_sin = mx.concatenate([sin, sin], axis=-1).astype(x.dtype)
        emb_cos = mx.concatenate([cos, cos], axis=-1).astype(x.dtype)

    pairs = x.reshape(*x.shape[:-1], half, 2)
    y = mx.stack([-pairs[..., 1], pairs[..., 0]], axis=-1).reshape(x.shape)
    return x * emb_cos + y * emb_sin


def apply_3d_rope(
    x: mx.array,
    d_pos: mx.array,
    h_pos: mx.array,
    w_pos: mx.array,
    d_dim: int,
    h_dim: int,
    w_dim: int,
    *,
    interleaved: bool,
) -> mx.array:
    """Rotate the depth, height, and width slices of a query or key tensor."""

    s0 = d_dim
    s1 = s0 + h_dim
    s2 = s1 + w_dim
    xd = rotate_queries_or_keys(x[..., :s0], d_pos, interleaved=interleaved)
    xh = rotate_queries_or_keys(x[..., s0:s1], h_pos, interleaved=interleaved)
    xw = rotate_queries_or_keys(x[..., s1:s2], w_pos, interleaved=interleaved)
    if s2 < x.shape[-1]:
        return mx.concatenate([xd, xh, xw, x[..., s2:]], axis=-1)
    return mx.concatenate([xd, xh, xw], axis=-1)


def build_action_block_causal_mask(
    num_frames: int,
    h_patches: int,
    w_patches: int,
    cond_tokens: int,
    dtype: mx.Dtype,
) -> mx.array:
    """Build an additive block-causal attention mask over frame groups."""

    tokens_per_frame = cond_tokens + h_patches * w_patches
    total = num_frames * tokens_per_frame
    positions = mx.arange(total) // tokens_per_frame
    allowed = mx.expand_dims(positions, axis=1) >= mx.expand_dims(positions, axis=0)
    zero = mx.array(0.0, dtype=dtype)
    neg_inf = mx.array(-mx.inf, dtype=dtype)
    return mx.where(allowed, zero, neg_inf)
