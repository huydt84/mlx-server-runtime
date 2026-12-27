"""PIL-exact Metal bicubic resize and fused Qwen3-VL patchify preprocessing."""

from __future__ import annotations

import math
from functools import cache, lru_cache
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image

from ..metal_source import metal_header
from .preprocess import Qwen3VLImageConfig

_PIL_PRECISION_BITS = 22


def _pil_bicubic_filter(x: np.ndarray) -> np.ndarray:
    a = -0.5
    ax = np.abs(x)
    out = np.zeros_like(ax, dtype=np.float64)
    m1 = ax < 1.0
    m2 = (~m1) & (ax < 2.0)
    x1 = ax[m1]
    x2 = ax[m2]
    out[m1] = ((a + 2.0) * x1 - (a + 3.0)) * x1 * x1 + 1.0
    out[m2] = (((x2 - 5.0) * x2 + 8.0) * x2 - 4.0) * a
    return out


@lru_cache(maxsize=128)
def build_pil_bicubic_table(
    in_size: int, out_size: int
) -> tuple[mx.array, mx.array, int, int]:
    """Compute Pillow's exact fixed-point bicubic resampling coefficient table.

    Matches Pillow's ``precompute_coeffs`` and ``normalize_coeffs_8bpc`` in
    ``src/libImaging/Resample.c`` so 8-bit RGB resizing produces zero pixel
    error relative to ``PIL.Image.resize(..., Image.Resampling.BICUBIC)``.
    """

    scale = float(in_size) / float(out_size)
    filterscale = max(1.0, scale)
    support = 2.0 * filterscale
    ksize = math.ceil(support) * 2 + 1
    ss = 1.0 / filterscale

    bounds = np.zeros((out_size, 2), dtype=np.int32)
    coeffs_f64 = np.zeros((out_size, ksize), dtype=np.float64)

    for xx in range(out_size):
        center = (xx + 0.5) * scale
        xmin = max(0, int(center - support + 0.5))
        xmax = min(in_size, int(center + support + 0.5))
        count = xmax - xmin
        bounds[xx, 0] = xmin
        bounds[xx, 1] = count
        xs = np.arange(xmin, xmax, dtype=np.float64)
        weights = _pil_bicubic_filter((xs - center + 0.5) * ss)
        ww = float(np.sum(weights))
        if ww != 0.0:
            weights = weights / ww
        coeffs_f64[xx, :count] = weights

    precision_bits = _PIL_PRECISION_BITS
    max_coeff = float(np.max(np.abs(coeffs_f64))) if coeffs_f64.size else 0.0
    while precision_bits > 1 and max_coeff * (1 << precision_bits) >= (1 << 23):
        precision_bits -= 1

    scale_fp = float(1 << precision_bits)
    scaled = coeffs_f64 * scale_fp
    coeffs_i32 = np.where(
        coeffs_f64 < 0.0,
        np.trunc(-0.5 + scaled),
        np.trunc(0.5 + scaled),
    ).astype(np.int32)

    bounds_mx = mx.array(bounds.reshape(-1), dtype=mx.int32)
    coeffs_mx = mx.array(coeffs_i32.reshape(-1), dtype=mx.int32)
    mx.eval(bounds_mx, coeffs_mx)
    return bounds_mx, coeffs_mx, ksize, precision_bits


@cache
def _horiz_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="mlx_air_pil_bicubic_horiz_u8",
        input_names=["src", "bounds", "coeffs", "meta"],
        output_names=["dst"],
        header=metal_header("bicubic_pil_exact.metal"),
        source="""
        mlx_air::pil_bicubic_horiz_u8_step(
            src, bounds, coeffs, dst,
            uint(meta[0]), uint(meta[1]), uint(meta[2]), uint(meta[3]), uint(meta[4]),
            thread_position_in_grid);
        """,
    )


@cache
def _vert_u8_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="mlx_air_pil_bicubic_vert_u8",
        input_names=["src", "bounds", "coeffs", "meta"],
        output_names=["dst"],
        header=metal_header("bicubic_pil_exact.metal"),
        source="""
        mlx_air::pil_bicubic_vert_u8_step(
            src, bounds, coeffs, dst,
            uint(meta[0]), uint(meta[1]), uint(meta[2]), uint(meta[3]),
            thread_position_in_grid);
        """,
    )


@cache
def _vert_patchify_qwen3_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="mlx_air_pil_bicubic_vert_patchify_qwen3",
        input_names=["src", "bounds", "coeffs", "norm_params", "meta"],
        output_names=["dst"],
        header=metal_header("bicubic_pil_exact.metal"),
        source="""
        mlx_air::pil_bicubic_vert_patchify_qwen3_step(
            src, bounds, coeffs, norm_params, dst,
            uint(meta[0]), uint(meta[1]), uint(meta[2]), uint(meta[3]),
            uint(meta[4]), uint(meta[5]), uint(meta[6]),
            thread_position_in_grid);
        """,
    )


@cache
def _patchify_only_qwen3_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="mlx_air_pil_patchify_only_qwen3",
        input_names=["src", "norm_params", "meta"],
        output_names=["dst"],
        header=metal_header("bicubic_pil_exact.metal"),
        source="""
        mlx_air::pil_patchify_only_qwen3_step(
            src, norm_params, dst,
            uint(meta[0]), uint(meta[1]), uint(meta[2]), uint(meta[3]), uint(meta[4]),
            thread_position_in_grid);
        """,
    )


def pil_exact_bicubic_resize_metal(
    rgb_u8: mx.array,
    target_h: int,
    target_w: int,
) -> mx.array:
    """Resize ``(H, W, 3)`` uint8 RGB on Metal with zero error vs Pillow BICUBIC."""

    in_h, in_w, channels = rgb_u8.shape
    if channels != 3:
        raise ValueError(f"expected RGB uint8 image with 3 channels, got {channels}")
    cur = rgb_u8
    if in_w != target_w:
        h_bounds, h_coeffs, h_ksize, h_prec = build_pil_bicubic_table(in_w, target_w)
        meta_h = mx.array([in_w, target_w, in_h, h_ksize, h_prec], dtype=mx.int32)
        (cur,) = _horiz_kernel()(
            inputs=[cur, h_bounds, h_coeffs, meta_h],
            output_shapes=[(in_h, target_w, 3)],
            output_dtypes=[mx.uint8],
            grid=(target_w, in_h, 1),
            threadgroup=(min(16, target_w), min(16, in_h), 1),
        )
    if in_h != target_h:
        v_bounds, v_coeffs, v_ksize, v_prec = build_pil_bicubic_table(in_h, target_h)
        meta_v = mx.array([target_w, target_h, v_ksize, v_prec], dtype=mx.int32)
        (cur,) = _vert_u8_kernel()(
            inputs=[cur, v_bounds, v_coeffs, meta_v],
            output_shapes=[(target_h, target_w, 3)],
            output_dtypes=[mx.uint8],
            grid=(target_w, target_h, 1),
            threadgroup=(min(16, target_w), min(16, target_h), 1),
        )
    return cur


def preprocess_qwen3_vl_metal(
    image: Image.Image,
    target_h: int,
    target_w: int,
    config: Qwen3VLImageConfig,
) -> mx.array:
    """PIL-exact Metal bicubic resize fused with normalize and Qwen3-VL patchify."""

    rgb_u8 = mx.array(np.asarray(image, dtype=np.uint8))
    in_h, in_w, _ = rgb_u8.shape
    rescale = float(config.rescale_factor) if config.do_rescale else 1.0
    mean = config.image_mean if config.do_normalize else (0.0, 0.0, 0.0)
    inv_std = (
        tuple(1.0 / float(s) for s in config.image_std)
        if config.do_normalize
        else (1.0, 1.0, 1.0)
    )
    norm_params = mx.array(
        [rescale, mean[0], mean[1], mean[2], inv_std[0], inv_std[1], inv_std[2]],
        dtype=mx.float32,
    )
    cur = rgb_u8
    if in_w != target_w:
        h_bounds, h_coeffs, h_ksize, h_prec = build_pil_bicubic_table(in_w, target_w)
        meta_h = mx.array([in_w, target_w, in_h, h_ksize, h_prec], dtype=mx.int32)
        (cur,) = _horiz_kernel()(
            inputs=[cur, h_bounds, h_coeffs, meta_h],
            output_shapes=[(in_h, target_w, 3)],
            output_dtypes=[mx.uint8],
            grid=(target_w, in_h, 1),
            threadgroup=(min(16, target_w), min(16, in_h), 1),
        )
    ps = config.patch_size
    ms = config.merge_size
    tps = config.temporal_patch_size
    grid_h = target_h // ps
    grid_w = target_w // ps
    out_shape = (grid_h * grid_w, 3 * tps * ps * ps)
    if in_h != target_h:
        v_bounds, v_coeffs, v_ksize, v_prec = build_pil_bicubic_table(in_h, target_h)
        meta_v = mx.array(
            [target_w, target_h, v_ksize, v_prec, ps, ms, tps], dtype=mx.int32
        )
        (patches,) = _vert_patchify_qwen3_kernel()(
            inputs=[cur, v_bounds, v_coeffs, norm_params, meta_v],
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
            grid=(target_w, target_h, 1),
            threadgroup=(min(16, target_w), min(16, target_h), 1),
        )
    else:
        meta_p = mx.array([target_w, target_h, ps, ms, tps], dtype=mx.int32)
        (patches,) = _patchify_only_qwen3_kernel()(
            inputs=[cur, norm_params, meta_p],
            output_shapes=[out_shape],
            output_dtypes=[mx.float32],
            grid=(target_w, target_h, 1),
            threadgroup=(min(16, target_w), min(16, target_h), 1),
        )
    return patches


def preprocess_deepseek_ocr2_views_metal(
    image: Image.Image,
    *,
    base_size: int,
    image_size: int,
    cols: int,
    rows: int,
    image_mean: tuple[float, float, float],
    image_std: tuple[float, float, float],
    normalize: bool,
) -> tuple[mx.array | None, mx.array]:
    """Build PIL-exact local crops and padded global view for DeepSeek-OCR-2 on Metal."""

    rgb_u8 = mx.array(np.asarray(image, dtype=np.uint8))
    in_h, in_w, _ = rgb_u8.shape
    mean_arr = mx.array(image_mean, dtype=mx.float32).reshape(1, 1, 1, 3)
    std_arr = mx.array(image_std, dtype=mx.float32).reshape(1, 1, 1, 3)

    if in_w * base_size >= in_h * base_size:
        new_w = base_size
        new_h = max(1, round(in_h * (base_size / float(in_w))))
    else:
        new_h = base_size
        new_w = max(1, round(in_w * (base_size / float(in_h))))
    inner = pil_exact_bicubic_resize_metal(rgb_u8, new_h, new_w)
    pad_left = round((base_size - new_w) * 0.5)
    pad_right = base_size - new_w - pad_left
    pad_top = round((base_size - new_h) * 0.5)
    pad_bottom = base_size - new_h - pad_top
    pad_color = int(image_mean[0] * 255)
    if pad_left or pad_right or pad_top or pad_bottom:
        if all(int(c * 255) == pad_color for c in image_mean):
            padded = mx.pad(
                inner,
                [(pad_top, pad_bottom), (pad_left, pad_right), (0, 0)],
                constant_values=pad_color,
            )
        else:
            canvas = mx.broadcast_to(
                mx.array([int(c * 255) for c in image_mean], dtype=mx.uint8)[
                    None, None, :
                ],
                (base_size, base_size, 3),
            )
            padded = mx.array(canvas)
            padded[pad_top : pad_top + new_h, pad_left : pad_left + new_w, :] = inner
    else:
        padded = inner
    global_f = padded[None].astype(mx.float32) / 255.0
    if normalize:
        global_f = (global_f - mean_arr) / std_arr
    global_chw = global_f.transpose(0, 3, 1, 2).astype(mx.bfloat16)

    if cols <= 0 or rows <= 0:
        return None, global_chw
    target_w = cols * image_size
    target_h = rows * image_size
    resized = pil_exact_bicubic_resize_metal(rgb_u8, target_h, target_w)
    crops_nhwc = (
        resized.reshape(rows, image_size, cols, image_size, 3)
        .transpose(0, 2, 1, 3, 4)
        .reshape(rows * cols, image_size, image_size, 3)
    )
    crops_f = crops_nhwc.astype(mx.float32) / 255.0
    if normalize:
        crops_f = (crops_f - mean_arr) / std_arr
    local_chw = crops_f.transpose(0, 3, 1, 2).astype(mx.bfloat16)
    return local_chw, global_chw
