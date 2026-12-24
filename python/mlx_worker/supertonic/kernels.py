"""Fused Metal kernels and compiled elementwise ops for Supertonic 3."""

from __future__ import annotations

from functools import lru_cache

import mlx.core as mx
from mlx import nn

_DWCONV_LN_SOURCE = """
uint tid = thread_position_in_threadgroup.x;
uint t = threadgroup_position_in_grid.y;
uint b = threadgroup_position_in_grid.z;
uint simd_lane = thread_index_in_simdgroup;
uint simd_id = simdgroup_index_in_threadgroup;

int L_stride = params[0];
int C = params[1];
int dilation = params[2];
int left_pad = params[3];
int len_b = lengths[b];

int c0 = int(tid) * 4;
int b_base = int(b) * L_stride;
int t_eff = min(int(t), len_b - 1);

float4 acc = float4(
    float(conv_b[c0]),
    float(conv_b[c0 + 1]),
    float(conv_b[c0 + 2]),
    float(conv_b[c0 + 3])
);

#pragma unroll
for (int k = 0; k < K; ++k) {
    int pos = t_eff + (k * dilation - left_pad);
    pos = max(0, min(len_b - 1, pos));
    int x_base = (b_base + pos) * C + c0;
    float4 xv = float4(
        float(x[x_base]),
        float(x[x_base + 1]),
        float(x[x_base + 2]),
        float(x[x_base + 3])
    );
    int w_base = k * C + c0;
    float4 wv = float4(
        float(conv_w[w_base]),
        float(conv_w[w_base + 1]),
        float(conv_w[w_base + 2]),
        float(conv_w[w_base + 3])
    );
    acc += xv * wv;
}

float local_sum = acc.x + acc.y + acc.z + acc.w;
float local_sq = acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;

local_sum = simd_sum(local_sum);
local_sq = simd_sum(local_sq);

threadgroup float tg_sum[16];
threadgroup float tg_sq[16];
uint n_simds = threads_per_threadgroup.x / 32;
if (simd_lane == 0) {
    tg_sum[simd_id] = local_sum;
    tg_sq[simd_id] = local_sq;
}
threadgroup_barrier(mem_flags::mem_threadgroup);

if (simd_id == 0) {
    float s = (simd_lane < n_simds) ? tg_sum[simd_lane] : 0.0f;
    float q = (simd_lane < n_simds) ? tg_sq[simd_lane] : 0.0f;
    s = simd_sum(s);
    q = simd_sum(q);
    if (simd_lane == 0) {
        tg_sum[0] = s;
        tg_sq[0] = q;
    }
}
threadgroup_barrier(mem_flags::mem_threadgroup);

float mean = tg_sum[0] / float(C);
float var = max(0.0f, tg_sq[0] / float(C) - mean * mean);
float inv_std = rsqrt(var + 1e-6f);

float4 norm_v = (acc - mean) * inv_std;
int out_base = (b_base + int(t)) * C + c0;
out[out_base]     = T(norm_v.x * float(ln_w[c0])     + float(ln_b[c0]));
out[out_base + 1] = T(norm_v.y * float(ln_w[c0 + 1]) + float(ln_b[c0 + 1]));
out[out_base + 2] = T(norm_v.z * float(ln_w[c0 + 2]) + float(ln_b[c0 + 2]));
out[out_base + 3] = T(norm_v.w * float(ln_w[c0 + 3]) + float(ln_b[c0 + 3]));
"""

_SPLIT_ROPE_SOURCE = """
uint idx = thread_position_in_grid.x;
int H = params[0];
int L = params[1];
int half_d = params[2];
int total = params[3];
if (int(idx) >= total) return;

int d = int(idx) % half_d;
int tmp = int(idx) / half_d;
int t = tmp % L;
tmp /= L;
int h = tmp % H;
int b = tmp / H;

int D = half_d * 2;
int in_base = ((b * L + t) * H + h) * D;
float x0 = float(x[in_base + d]);
float x1 = float(x[in_base + d + half_d]);

int cs_idx = (b * L + t) * half_d + d;
float c = float(cos_t[cs_idx]);
float s = float(sin_t[cs_idx]);

int out_base = ((b * H + h) * L + t) * D;
out[out_base + d]          = T(x0 * c - x1 * s);
out[out_base + d + half_d] = T(x0 * s + x1 * c);
"""


@lru_cache(maxsize=1)
def _dwconv_ln_kernel() -> object:
    return mx.fast.metal_kernel(
        name="supertonic_edge_dwconv_ln",
        input_names=["x", "conv_w", "conv_b", "ln_w", "ln_b", "lengths", "params"],
        output_names=["out"],
        source=_DWCONV_LN_SOURCE,
    )


@lru_cache(maxsize=1)
def _split_rope_kernel() -> object:
    return mx.fast.metal_kernel(
        name="supertonic_split_rope",
        input_names=["x", "cos_t", "sin_t", "params"],
        output_names=["out"],
        source=_SPLIT_ROPE_SOURCE,
    )


def _prelu_impl(x: mx.array, weight: mx.array) -> mx.array:
    return mx.maximum(x, 0) + weight * mx.minimum(x, 0)


compiled_gelu = mx.compile(nn.gelu, shapeless=True)
compiled_prelu = mx.compile(_prelu_impl, shapeless=True)


def fused_edge_dwconv_layernorm(
    x: mx.array,
    conv_weight_kc: mx.array,
    conv_bias: mx.array,
    norm_weight: mx.array,
    norm_bias: mx.array,
    lengths: mx.array,
    *,
    dilation: int,
    left_pad: int,
) -> mx.array:
    """Apply edge-padded depthwise Conv1d followed by LayerNorm in one Metal pass.

    Accumulates convolution taps and LayerNorm statistics in float32 while
    reading and writing ``x.dtype``. Each batch row clamps taps to
    ``[0, lengths[b] - 1]`` so padded multi-chunk batches match single-chunk
    execution without cross-chunk leakage.

    Args:
        x: Contiguous input tensor of shape ``(B, L, C)`` where ``C`` is a
            multiple of 128 and at most 2048.
        conv_weight_kc: Depthwise kernel weights transposed to ``(K, C)``.
        conv_bias: Convolution bias of shape ``(C,)``.
        norm_weight: LayerNorm weight of shape ``(C,)``.
        norm_bias: LayerNorm bias of shape ``(C,)``.
        lengths: True unpadded length per batch element, int32 ``(B,)``.
        dilation: Convolution dilation factor.
        left_pad: Number of edge-replicated frames to the left of index 0.

    Returns:
        Normalized tensor of shape ``(B, L, C)`` and dtype ``x.dtype``.
    """

    batch, length, channels = x.shape
    kernel_size = conv_weight_kc.shape[0]
    threads = channels // 4
    params = mx.array([length, channels, dilation, left_pad], dtype=mx.int32)
    kernel = _dwconv_ln_kernel()
    return kernel(
        inputs=[
            x,
            conv_weight_kc,
            conv_bias,
            norm_weight,
            norm_bias,
            lengths,
            params,
        ],
        template=[("T", x.dtype), ("K", kernel_size)],
        grid=(threads, length, batch),
        threadgroup=(threads, 1, 1),
        output_shapes=[(batch, length, channels)],
        output_dtypes=[x.dtype],
    )[0]


def fused_split_rope(
    x_blc: mx.array,
    heads: int,
    cos_t: mx.array,
    sin_t: mx.array,
) -> mx.array:
    """Split attention heads and apply fractional RoPE in one Metal pass.

    Reads contiguous ``(B, L, H * D)`` and writes contiguous rotated
    ``(B, H, L, D)``, eliminating the intermediate transpose, split, and
    concatenation dispatches.

    Args:
        x_blc: Contiguous projected queries or keys of shape ``(B, L, H * D)``.
        heads: Number of attention heads ``H``.
        cos_t: Cosine table of shape ``(B, 1, L, D // 2)``.
        sin_t: Sine table of shape ``(B, 1, L, D // 2)``.

    Returns:
        Rotated tensor of shape ``(B, H, L, D)`` and dtype ``x_blc.dtype``.
    """

    batch, length, channels = x_blc.shape
    head_dim = channels // heads
    half_dim = head_dim // 2
    total = batch * heads * length * half_dim
    params = mx.array([heads, length, half_dim, total], dtype=mx.int32)
    grid_x = ((total + 255) // 256) * 256
    kernel = _split_rope_kernel()
    return kernel(
        inputs=[x_blc, cos_t, sin_t, params],
        template=[("T", x_blc.dtype)],
        grid=(grid_x, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(batch, heads, length, head_dim)],
        output_dtypes=[x_blc.dtype],
    )[0]
