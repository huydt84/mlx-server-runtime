"""FlashAttention Metal kernel and sliced KV expansion for MLA prefill.

The kernel source is ``kernels/flash_mla_prefill.metal``.

Unabsorbed MLA prefill uses asymmetric query/key and value widths
(``192`` and ``128`` on DeepSeek-V2/V3), where MLX's fused attention falls back
to materializing the full score matrix in device memory. This kernel streams
keys and values in 32-token blocks, reads the shared ``k_pe`` vector without
broadcasting, and pairs with sliced latent expansion so long-context prefills
keep temporary memory bounded.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from functools import lru_cache
from typing import Any

import mlx.core as mx

from .metal_source import metal_header

ExpandKvFn = Callable[[mx.array], tuple[mx.array, mx.array]]

_SIMD_WIDTH = 32
_TILE = 8
_BK = 32
_THREADGROUP_MEMORY_BYTES = 32 * 1024

DEFAULT_MLA_PREFILL_K_SLICE = 4096

_SOURCE = """
    constexpr int QN_SMEM = BQ * (NOPE_DIM + PAD);
    constexpr int KN_SMEM = BK * (NOPE_DIM + PAD);
    constexpr int V_SMEM = BK * (VAL_DIM + PAD);
    constexpr int KV_SMEM = KN_SMEM > V_SMEM ? KN_SMEM : V_SMEM;
    threadgroup MMA qn_smem[QN_SMEM];
    threadgroup MMA kv_smem[KV_SMEM];
    mlx_air::flash_mla_prefill_attention<
        MMA, T, OUT, NOPE_DIM, ROPE_DIM, VAL_DIM, BQ, BK, SIMDGROUPS, CAUSAL, PAD>(
        q_nope, q_pe, k_nope, k_pe, values, cache_lengths, key_limits,
        q_nope_shape[1], q_nope_shape[2], k_nope_shape[2], scale[0],
        out, lse, qn_smem, kv_smem,
        threadgroup_position_in_grid, simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup, thread_position_in_threadgroup.x);
"""


def mla_prefill_k_slice_from_env() -> int:
    """Return the KV expansion slice width in tokens from environment or default."""

    raw = os.environ.get("MLX_RUNTIME_MLA_PREFILL_K_SLICE")
    if raw is None or not raw.strip():
        return DEFAULT_MLA_PREFILL_K_SLICE
    return max(256, int(raw.strip()))


@lru_cache(maxsize=1)
def _kernel() -> Any:
    return mx.fast.metal_kernel(
        name="native_flash_mla_prefill_attention",
        input_names=[
            "q_nope",
            "q_pe",
            "k_nope",
            "k_pe",
            "values",
            "cache_lengths",
            "key_limits",
            "scale",
        ],
        output_names=["out", "lse"],
        source=_SOURCE,
        header=metal_header("flash_mla_prefill.metal"),
    )


@lru_cache(maxsize=16)
def _scale_array(value: float) -> mx.array:
    return mx.array([value], dtype=mx.float32)


def _smem_bytes(nope_dim: int, val_dim: int, bq: int, pad: int) -> int:
    qn_elems = bq * (nope_dim + pad)
    kv_elems = _BK * (max(nope_dim, val_dim) + pad)
    return 2 * (qn_elems + kv_elems)


def _select_tiling(
    nope_dim: int, val_dim: int, q_len: int, k_len: int
) -> tuple[int, int]:
    if (
        k_len > 2048
        and q_len >= 64
        and _smem_bytes(nope_dim, val_dim, 64, 8) <= _THREADGROUP_MEMORY_BYTES
    ):
        return 64, 8
    return 32, 0


def supports_flash_mla_prefill(
    nope_dim: int, rope_dim: int, val_dim: int, dtype: mx.Dtype
) -> bool:
    """Return whether the Flash MLA prefill kernel handles this geometry."""

    if not mx.metal.is_available() or dtype not in (mx.float16, mx.bfloat16):
        return False
    if min(nope_dim, rope_dim, val_dim) <= 0:
        return False
    if nope_dim % _TILE or rope_dim % _TILE or val_dim % _TILE:
        return False
    return _smem_bytes(nope_dim, val_dim, 32, 0) <= _THREADGROUP_MEMORY_BYTES


def flash_mla_prefill_attention(
    q_nope: mx.array,
    q_pe: mx.array,
    k_nope: mx.array,
    k_pe: mx.array,
    values: mx.array,
    cache_lengths: mx.array,
    key_limits: mx.array,
    *,
    scale: float,
    causal: bool = True,
    output_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array]:
    """Compute unabsorbed MLA attention over one K/V slice.

    Args:
        q_nope: ``(batch, heads, q_len, nope_dim)`` content queries.
        q_pe: ``(batch, heads, q_len, rope_dim)`` rotary queries.
        k_nope: ``(batch, heads, k_len, nope_dim)`` content keys.
        k_pe: ``(batch, 1, k_len, rope_dim)`` shared rotary keys.
        values: ``(batch, heads, k_len, val_dim)`` attention values.
        cache_lengths: ``(batch,)`` int32 query-0 position relative to this slice.
        key_limits: ``(batch,)`` int32 valid key count per row in this slice.
        scale: Softmax scale applied to scores.
        causal: Whether query ``i`` only attends to keys ``<= cache_lengths[b] + i``.
        output_dtype: Output dtype, defaulting to ``q_nope.dtype``.

    Returns:
        ``(out, lse)`` with shapes ``(batch, heads, q_len, val_dim)`` and
        ``(batch, heads, q_len)`` (float32 log-sum-exp).
    """

    batch, heads, q_len, nope_dim = (int(size) for size in q_nope.shape)
    rope_dim = int(q_pe.shape[-1])
    k_len = int(k_nope.shape[2])
    val_dim = int(values.shape[-1])
    dtype = q_nope.dtype
    if not supports_flash_mla_prefill(nope_dim, rope_dim, val_dim, dtype):
        raise ValueError("flash MLA prefill geometry or dtype is unsupported")
    if (
        q_pe.dtype != dtype
        or k_nope.dtype != dtype
        or k_pe.dtype != dtype
        or values.dtype != dtype
    ):
        raise ValueError("flash MLA prefill inputs must share one half-precision dtype")
    if int(k_pe.shape[1]) != 1:
        raise ValueError("flash MLA prefill expects shared k_pe with head count 1")

    out_dtype = dtype if output_dtype is None else output_dtype
    bq, pad = _select_tiling(nope_dim, val_dim, q_len, k_len)
    simdgroups = bq // _TILE
    q_blocks = (q_len + bq - 1) // bq

    out, lse = _kernel()(
        inputs=[
            q_nope,
            q_pe,
            k_nope,
            k_pe,
            values,
            cache_lengths.astype(mx.int32),
            key_limits.astype(mx.int32),
            _scale_array(float(scale)),
        ],
        template=[
            ("MMA", dtype),
            ("T", dtype),
            ("OUT", out_dtype),
            ("NOPE_DIM", nope_dim),
            ("ROPE_DIM", rope_dim),
            ("VAL_DIM", val_dim),
            ("BQ", bq),
            ("BK", _BK),
            ("SIMDGROUPS", simdgroups),
            ("CAUSAL", 1 if causal else 0),
            ("PAD", pad),
        ],
        grid=(q_blocks * simdgroups * _SIMD_WIDTH, heads, batch),
        threadgroup=(simdgroups * _SIMD_WIDTH, 1, 1),
        output_shapes=[(batch, heads, q_len, val_dim), (batch, heads, q_len)],
        output_dtypes=[out_dtype, mx.float32],
    )
    return out, lse


def _expand_slice(
    latent_slice: mx.array,
    *,
    expand_kv: ExpandKvFn,
    w_uk: mx.array | None,
    w_uv: mx.array | None,
) -> tuple[mx.array, mx.array]:
    if w_uk is None or w_uv is None:
        return expand_kv(latent_slice)
    if latent_slice.dtype != w_uk.dtype:
        latent_slice = latent_slice.astype(w_uk.dtype)
    batch, seq_len, lora_rank = (int(size) for size in latent_slice.shape)
    heads, nope_dim, _ = (int(size) for size in w_uk.shape)
    k_nope = (
        (latent_slice @ w_uk.reshape(heads * nope_dim, lora_rank).T)
        .reshape(batch, seq_len, heads, nope_dim)
        .transpose(0, 2, 1, 3)
    )
    values = mx.matmul(latent_slice[:, None, :, :], w_uv[None, :, :, :])
    return k_nope, values


def flash_mla_sliced_prefill_attention(
    q_nope: mx.array,
    q_pe: mx.array,
    dense_latent: mx.array,
    *,
    kv_lora_rank: int,
    expand_kv: ExpandKvFn,
    w_uk: mx.array | None,
    w_uv: mx.array | None,
    cache_lengths: tuple[int, ...],
    total_lengths: tuple[int, ...],
    scale: float,
    causal: bool = True,
    k_slice: int = DEFAULT_MLA_PREFILL_K_SLICE,
) -> mx.array:
    """Expand ``dense_latent`` in bounded slices and merge Flash MLA attention.

    Args:
        q_nope: ``(batch, heads, q_len, nope_dim)`` content queries.
        q_pe: ``(batch, heads, q_len, rope_dim)`` rotary queries.
        dense_latent: ``(batch, k_len, kv_lora_rank + rope_dim)`` pooled latents.
        kv_lora_rank: Width of the ``c_KV`` latent prefix.
        expand_kv: Fallback projection used when ``w_uk``/``w_uv`` are absent.
        w_uk: Optional pre-dequantized ``(heads, nope_dim, kv_lora_rank)`` matrix.
        w_uv: Optional pre-dequantized ``(heads, kv_lora_rank, val_dim)`` matrix.
        cache_lengths: Number of cached prefix tokens before ``q_nope`` per row.
        total_lengths: Total valid key tokens per row in ``dense_latent``.
        scale: Softmax scale.
        causal: Whether causal masking applies.
        k_slice: Maximum key tokens expanded simultaneously.

    Returns:
        ``(batch, heads, q_len, val_dim)`` attention output in ``q_nope.dtype``.
    """

    total_k = int(dense_latent.shape[1])
    q_len = int(q_nope.shape[2])
    if causal:
        effective_k = min(total_k, max(cache_lengths) + q_len)
    else:
        effective_k = min(total_k, max(total_lengths))
    if effective_k <= k_slice:
        segment = dense_latent[:, :effective_k, :]
        k_nope, values = _expand_slice(
            segment[..., :kv_lora_rank],
            expand_kv=expand_kv,
            w_uk=w_uk,
            w_uv=w_uv,
        )
        k_pe = segment[..., kv_lora_rank:][:, None, :, :]
        out, _ = flash_mla_prefill_attention(
            q_nope,
            q_pe,
            k_nope,
            k_pe,
            values,
            mx.array(cache_lengths, dtype=mx.int32),
            mx.array(
                [min(effective_k, length) for length in total_lengths], dtype=mx.int32
            ),
            scale=scale,
            causal=causal,
        )
        return out

    acc_out: mx.array | None = None
    acc_lse: mx.array | None = None
    for k_start in range(0, effective_k, k_slice):
        k_end = min(effective_k, k_start + k_slice)
        segment = dense_latent[:, k_start:k_end, :]
        k_nope, values = _expand_slice(
            segment[..., :kv_lora_rank],
            expand_kv=expand_kv,
            w_uk=w_uk,
            w_uv=w_uv,
        )
        k_pe = segment[..., kv_lora_rank:][:, None, :, :]
        shifted_cache = mx.array(
            [cached - k_start for cached in cache_lengths], dtype=mx.int32
        )
        slice_limits = mx.array(
            [
                min(k_end - k_start, max(0, length - k_start))
                for length in total_lengths
            ],
            dtype=mx.int32,
        )
        out_i, lse_i = flash_mla_prefill_attention(
            q_nope,
            q_pe,
            k_nope,
            k_pe,
            values,
            shifted_cache,
            slice_limits,
            scale=scale,
            causal=causal,
            output_dtype=mx.float32,
        )
        if acc_out is None or acc_lse is None:
            acc_out = out_i
            acc_lse = lse_i
        else:
            new_lse = mx.logaddexp(acc_lse, lse_i)
            weight_old = mx.exp(acc_lse - new_lse)[..., None]
            weight_new = mx.exp(lse_i - new_lse)[..., None]
            weight_old = mx.where(mx.isfinite(weight_old), weight_old, 0.0)
            weight_new = mx.where(mx.isfinite(weight_new), weight_new, 0.0)
            acc_out = acc_out * weight_old + out_i * weight_new
            acc_lse = new_lse
    assert acc_out is not None
    return acc_out.astype(q_nope.dtype)


__all__ = [
    "DEFAULT_MLA_PREFILL_K_SLICE",
    "flash_mla_prefill_attention",
    "flash_mla_sliced_prefill_attention",
    "mla_prefill_k_slice_from_env",
    "supports_flash_mla_prefill",
]
