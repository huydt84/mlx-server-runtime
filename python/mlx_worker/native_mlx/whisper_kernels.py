"""Custom Metal kernels for accelerated Whisper decoding and word alignment."""

from __future__ import annotations

from functools import cache

import mlx.core as mx
import numpy as np

from .metal_source import metal_header

_GEMV_ROWS_PER_TG = 4
_GEMV_THREADS_PER_TG = 128
_DTW_MAX_TOKENS = 511
_MEDIAN_MAX_WIDTH = 15


@cache
def _whisper_header() -> str:
    return metal_header("whisper.metal")


@cache
def _gemv_bias_kernel():
    return mx.fast.metal_kernel(
        name="whisper_gemv_bias",
        input_names=["x", "w", "bias"],
        output_names=["out"],
        header=_whisper_header(),
        source="""
        uint row = threadgroup_position_in_grid.x * 4
            + (thread_position_in_threadgroup.x >> 5);
        uint lane = thread_position_in_threadgroup.x & 31;
        uint N = w_shape[0];
        uint K = w_shape[1];
        if (row >= N) return;
        float acc = mlx_air::whisper_gemv_row_dot(x, w + ulong(row) * K, K, lane);
        if (lane == 0) {
            out[row] = half(acc + float(bias[row]));
        }
        """,
    )


@cache
def _gemv_bias_residual_kernel():
    return mx.fast.metal_kernel(
        name="whisper_gemv_bias_residual",
        input_names=["x", "w", "bias", "res"],
        output_names=["out"],
        header=_whisper_header(),
        source="""
        uint row = threadgroup_position_in_grid.x * 4
            + (thread_position_in_threadgroup.x >> 5);
        uint lane = thread_position_in_threadgroup.x & 31;
        uint N = w_shape[0];
        uint K = w_shape[1];
        if (row >= N) return;
        float acc = mlx_air::whisper_gemv_row_dot(x, w + ulong(row) * K, K, lane);
        if (lane == 0) {
            out[row] = half(acc + float(bias[row]) + float(res[row]));
        }
        """,
    )


@cache
def _gemv_bias_gelu_kernel():
    return mx.fast.metal_kernel(
        name="whisper_gemv_bias_gelu",
        input_names=["x", "w", "bias"],
        output_names=["out"],
        header=_whisper_header(),
        source="""
        uint row = threadgroup_position_in_grid.x * 4
            + (thread_position_in_threadgroup.x >> 5);
        uint lane = thread_position_in_threadgroup.x & 31;
        uint N = w_shape[0];
        uint K = w_shape[1];
        if (row >= N) return;
        float acc = mlx_air::whisper_gemv_row_dot(x, w + ulong(row) * K, K, lane);
        if (lane == 0) {
            out[row] = mlx_air::whisper_exact_gelu(acc + float(bias[row]));
        }
        """,
    )


@cache
def _median_filter_kernel():
    return mx.fast.metal_kernel(
        name="whisper_median_filter",
        input_names=["x"],
        output_names=["out"],
        header=_whisper_header(),
        source="""
        uint gid = thread_position_in_grid.x;
        uint cols = x_shape[x_ndim - 1];
        uint total = 1;
        for (int d = 0; d < x_ndim; ++d) {
            total *= uint(x_shape[d]);
        }
        if (gid >= total) return;
        uint row = gid / cols;
        int col = int(gid - row * cols);
        uint base = row * cols;
        int half_w = WIDTH / 2;
        float vals[15];
        for (int k = 0; k < WIDTH; ++k) {
            int src = mlx_air::whisper_reflect_index(col + k - half_w, int(cols));
            vals[k] = float(x[base + uint(src)]);
        }
        for (int i = 1; i < WIDTH; ++i) {
            float key = vals[i];
            int j = i - 1;
            while (j >= 0 && vals[j] > key) {
                vals[j + 1] = vals[j];
                --j;
            }
            vals[j + 1] = key;
        }
        out[gid] = vals[half_w];
        """,
    )


@cache
def _dtw_kernel():
    return mx.fast.metal_kernel(
        name="whisper_dtw",
        input_names=["x"],
        output_names=["trace"],
        source="""
        uint tid = thread_position_in_threadgroup.x;
        int N = x_shape[0];
        int M = x_shape[1];
        int stride = M + 1;

        threadgroup float buf[3][514];
        if (int(tid) <= N) {
            buf[0][tid] = tid == 0 ? 0.0f : INFINITY;
            buf[1][tid] = INFINITY;
            buf[2][tid] = INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int p2 = 0;
        int p1 = 1;
        int cur = 2;
        int i = int(tid);
        for (int d = 2; d <= N + M; ++d) {
            int j = d - i;
            if (i >= 1 && i <= N && j >= 1 && j <= M) {
                float c0 = buf[p2][i - 1];
                float c1 = buf[p1][i - 1];
                float c2 = buf[p1][i];
                float c;
                int8_t t;
                if (c0 < c1 && c0 < c2) {
                    c = c0;
                    t = 0;
                } else if (c1 < c0 && c1 < c2) {
                    c = c1;
                    t = 1;
                } else {
                    c = c2;
                    t = 2;
                }
                buf[cur][i] = x[(i - 1) * M + (j - 1)] + c;
                trace[i * stride + j] = t;
            } else if (i <= N) {
                buf[cur][i] = INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            int tmp = p2;
            p2 = p1;
            p1 = cur;
            cur = tmp;
        }
        """,
    )


def can_use_fp16_gemv(weight: mx.array) -> bool:
    """Return whether ``weight`` is eligible for the fp16 Metal GEMV kernels."""

    return (
        weight.dtype == mx.float16
        and weight.ndim == 2
        and int(weight.shape[1]) % 4 == 0
    )


def gemv_bias(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """Compute ``x @ weight.T + bias`` for a single-token fp16 vector."""

    out_features = int(weight.shape[0])
    num_groups = (out_features + _GEMV_ROWS_PER_TG - 1) // _GEMV_ROWS_PER_TG
    return _gemv_bias_kernel()(
        inputs=[x, weight, bias],
        grid=(num_groups * _GEMV_THREADS_PER_TG, 1, 1),
        threadgroup=(_GEMV_THREADS_PER_TG, 1, 1),
        output_shapes=[(1, 1, out_features)],
        output_dtypes=[mx.float16],
    )[0]


def gemv_bias_residual(
    x: mx.array, weight: mx.array, bias: mx.array, residual: mx.array
) -> mx.array:
    """Compute ``residual + x @ weight.T + bias`` for a single-token fp16 vector."""

    out_features = int(weight.shape[0])
    num_groups = (out_features + _GEMV_ROWS_PER_TG - 1) // _GEMV_ROWS_PER_TG
    return _gemv_bias_residual_kernel()(
        inputs=[x, weight, bias, residual],
        grid=(num_groups * _GEMV_THREADS_PER_TG, 1, 1),
        threadgroup=(_GEMV_THREADS_PER_TG, 1, 1),
        output_shapes=[(1, 1, out_features)],
        output_dtypes=[mx.float16],
    )[0]


def gemv_bias_gelu(x: mx.array, weight: mx.array, bias: mx.array) -> mx.array:
    """Compute ``gelu(x @ weight.T + bias)`` for a single-token fp16 vector."""

    out_features = int(weight.shape[0])
    num_groups = (out_features + _GEMV_ROWS_PER_TG - 1) // _GEMV_ROWS_PER_TG
    return _gemv_bias_gelu_kernel()(
        inputs=[x, weight, bias],
        grid=(num_groups * _GEMV_THREADS_PER_TG, 1, 1),
        threadgroup=(_GEMV_THREADS_PER_TG, 1, 1),
        output_shapes=[(1, 1, out_features)],
        output_dtypes=[mx.float16],
    )[0]


def gpu_median_filter(x: mx.array, filter_width: int) -> mx.array:
    """Apply an odd-width reflect-padded median filter along the last axis."""

    if filter_width <= 0 or filter_width % 2 == 0:
        raise ValueError("filter_width must be a positive odd integer")
    pad_width = filter_width // 2
    if int(x.shape[-1]) <= pad_width:
        return x.astype(mx.float32)
    if filter_width <= _MEDIAN_MAX_WIDTH:
        arr = mx.contiguous(x.astype(mx.float32))
        total = arr.size
        tg = 256
        grid_x = ((total + tg - 1) // tg) * tg
        return _median_filter_kernel()(
            inputs=[arr],
            template=[("WIDTH", filter_width)],
            grid=(grid_x, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[arr.shape],
            output_dtypes=[mx.float32],
        )[0]
    x_np = np.asarray(x.astype(mx.float32))
    padded = np.pad(
        x_np,
        [(0, 0)] * (x_np.ndim - 1) + [(pad_width, pad_width)],
        mode="reflect",
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, filter_width, axis=-1)
    result = np.partition(windows, pad_width, axis=-1)[..., pad_width]
    return mx.array(result.astype(np.float32, copy=False))


def gpu_dtw(cost_matrix: mx.array) -> np.ndarray:
    """Compute Dynamic Time Warping path on GPU with exact Whisper tie-breaking."""

    n_rows, n_cols = int(cost_matrix.shape[0]), int(cost_matrix.shape[1])
    if n_rows <= _DTW_MAX_TOKENS and n_rows > 0 and n_cols > 0:
        arr = mx.contiguous(cost_matrix.astype(mx.float32))
        tg = min(512, max(32, ((n_rows + 32) // 32) * 32))
        trace_mx = _dtw_kernel()(
            inputs=[arr],
            grid=(tg, 1, 1),
            threadgroup=(tg, 1, 1),
            output_shapes=[(n_rows + 1, n_cols + 1)],
            output_dtypes=[mx.int8],
        )[0]
        mx.eval(trace_mx)
        trace = np.array(trace_mx, copy=True)
        return _backtrace(trace)
    return _dtw_numpy(np.asarray(cost_matrix.astype(mx.float32)))


def _dtw_numpy(x: np.ndarray) -> np.ndarray:
    n_rows, n_cols = x.shape
    cost = np.full((n_rows + 1, n_cols + 1), np.inf, dtype=np.float32)
    trace = np.full((n_rows + 1, n_cols + 1), -1, dtype=np.int8)
    cost[0, 0] = 0.0
    x32 = np.asarray(x, dtype=np.float32)
    for diag in range(2, n_rows + n_cols + 1):
        i_min = max(1, diag - n_cols)
        i_max = min(n_rows, diag - 1)
        rows = np.arange(i_min, i_max + 1)
        cols = diag - rows
        c0 = cost[rows - 1, cols - 1]
        c1 = cost[rows - 1, cols]
        c2 = cost[rows, cols - 1]
        m0 = (c0 < c1) & (c0 < c2)
        m1 = (~m0) & (c1 < c0) & (c1 < c2)
        cost[rows, cols] = x32[rows - 1, cols - 1] + np.where(
            m0, c0, np.where(m1, c1, c2)
        )
        trace[rows, cols] = np.where(m0, 0, np.where(m1, 1, 2)).astype(np.int8)
    return _backtrace(trace)


def _backtrace(trace: np.ndarray) -> np.ndarray:
    i = trace.shape[0] - 1
    j = trace.shape[1] - 1
    trace[0, :] = 2
    trace[:, 0] = 1
    result: list[tuple[int, int]] = []
    while i > 0 or j > 0:
        result.append((i - 1, j - 1))
        step = int(trace[i, j])
        if step == 0:
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        elif step == 2:
            j -= 1
        else:
            raise ValueError(f"Unexpected DTW trace value: {step}")
    return np.array(result[::-1], dtype=np.int64).T
