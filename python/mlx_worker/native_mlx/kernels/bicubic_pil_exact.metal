#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

inline uint8_t pil_clip_u8(int val) {
  return uint8_t(clamp(val, 0, 255));
}

inline void pil_bicubic_horiz_u8_step(
    const device uint8_t* src,
    const device int* bounds,
    const device int* coeffs,
    device uint8_t* dst,
    uint in_w,
    uint out_w,
    uint height,
    uint ksize,
    uint precision_bits,
    uint3 gid) {
  const uint x_out = gid.x;
  const uint y = gid.y;
  if (x_out >= out_w || y >= height) {
    return;
  }
  const int xmin = bounds[x_out * 2u + 0u];
  const int xmax = bounds[x_out * 2u + 1u];
  const device int* k = coeffs + ulong(x_out) * ksize;
  const ulong row_base = ulong(y) * in_w * 3u;
  int ss0 = 1 << (precision_bits - 1u);
  int ss1 = ss0;
  int ss2 = ss0;
  for (int x = 0; x < xmax; x++) {
    const int w = k[x];
    const ulong off = row_base + ulong(xmin + x) * 3u;
    ss0 += int(src[off + 0u]) * w;
    ss1 += int(src[off + 1u]) * w;
    ss2 += int(src[off + 2u]) * w;
  }
  const ulong out_off = (ulong(y) * out_w + x_out) * 3u;
  dst[out_off + 0u] = pil_clip_u8(ss0 >> precision_bits);
  dst[out_off + 1u] = pil_clip_u8(ss1 >> precision_bits);
  dst[out_off + 2u] = pil_clip_u8(ss2 >> precision_bits);
}

inline void pil_bicubic_vert_u8_step(
    const device uint8_t* src,
    const device int* bounds,
    const device int* coeffs,
    device uint8_t* dst,
    uint width,
    uint out_h,
    uint ksize,
    uint precision_bits,
    uint3 gid) {
  const uint x = gid.x;
  const uint y_out = gid.y;
  if (x >= width || y_out >= out_h) {
    return;
  }
  const int ymin = bounds[y_out * 2u + 0u];
  const int ymax = bounds[y_out * 2u + 1u];
  const device int* k = coeffs + ulong(y_out) * ksize;
  const ulong row_stride = ulong(width) * 3u;
  const ulong col_off = ulong(x) * 3u;
  int ss0 = 1 << (precision_bits - 1u);
  int ss1 = ss0;
  int ss2 = ss0;
  for (int y = 0; y < ymax; y++) {
    const int w = k[y];
    const ulong off = ulong(ymin + y) * row_stride + col_off;
    ss0 += int(src[off + 0u]) * w;
    ss1 += int(src[off + 1u]) * w;
    ss2 += int(src[off + 2u]) * w;
  }
  const ulong out_off = (ulong(y_out) * width + x) * 3u;
  dst[out_off + 0u] = pil_clip_u8(ss0 >> precision_bits);
  dst[out_off + 1u] = pil_clip_u8(ss1 >> precision_bits);
  dst[out_off + 2u] = pil_clip_u8(ss2 >> precision_bits);
}

template <typename NormPtr>
inline void pil_bicubic_vert_patchify_qwen3_step(
    const device uint8_t* src,
    const device int* bounds,
    const device int* coeffs,
    NormPtr norm_params,
    device float* dst,
    uint out_w,
    uint out_h,
    uint ksize,
    uint precision_bits,
    uint patch_size,
    uint merge_size,
    uint temporal_patch_size,
    uint3 gid) {
  const uint x = gid.x;
  const uint y_out = gid.y;
  if (x >= out_w || y_out >= out_h) {
    return;
  }
  const int ymin = bounds[y_out * 2u + 0u];
  const int ymax = bounds[y_out * 2u + 1u];
  const device int* k = coeffs + ulong(y_out) * ksize;
  const ulong row_stride = ulong(out_w) * 3u;
  const ulong col_off = ulong(x) * 3u;
  int ss0 = 1 << (precision_bits - 1u);
  int ss1 = ss0;
  int ss2 = ss0;
  for (int y = 0; y < ymax; y++) {
    const int w = k[y];
    const ulong off = ulong(ymin + y) * row_stride + col_off;
    ss0 += int(src[off + 0u]) * w;
    ss1 += int(src[off + 1u]) * w;
    ss2 += int(src[off + 2u]) * w;
  }
  const float u0 = float(pil_clip_u8(ss0 >> precision_bits));
  const float u1 = float(pil_clip_u8(ss1 >> precision_bits));
  const float u2 = float(pil_clip_u8(ss2 >> precision_bits));

  const float v0 = (u0 * norm_params[0] - norm_params[1]) * norm_params[4];
  const float v1 = (u1 * norm_params[0] - norm_params[2]) * norm_params[5];
  const float v2 = (u2 * norm_params[0] - norm_params[3]) * norm_params[6];

  const uint ph = y_out / patch_size;
  const uint dy = y_out - ph * patch_size;
  const uint pw = x / patch_size;
  const uint dx = x - pw * patch_size;
  const uint gw = out_w / patch_size;
  const uint mw = gw / merge_size;
  const uint mh_i = ph / merge_size;
  const uint m_r = ph - mh_i * merge_size;
  const uint mw_i = pw / merge_size;
  const uint m_c = pw - mw_i * merge_size;
  const uint patch_row = ((mh_i * mw + mw_i) * merge_size + m_r) * merge_size + m_c;
  const uint ps2 = patch_size * patch_size;
  const uint chan_stride = temporal_patch_size * ps2;
  const ulong row_base = ulong(patch_row) * (3u * chan_stride);
  const uint spatial_off = dy * patch_size + dx;

  for (uint t = 0u; t < temporal_patch_size; t++) {
    const ulong t_off = ulong(t) * ps2 + spatial_off;
    dst[row_base + 0u * chan_stride + t_off] = v0;
    dst[row_base + 1u * chan_stride + t_off] = v1;
    dst[row_base + 2u * chan_stride + t_off] = v2;
  }
}

template <typename NormPtr>
inline void pil_patchify_only_qwen3_step(
    const device uint8_t* src,
    NormPtr norm_params,
    device float* dst,
    uint out_w,
    uint out_h,
    uint patch_size,
    uint merge_size,
    uint temporal_patch_size,
    uint3 gid) {
  const uint x = gid.x;
  const uint y_out = gid.y;
  if (x >= out_w || y_out >= out_h) {
    return;
  }
  const ulong in_off = (ulong(y_out) * out_w + x) * 3u;
  const float v0 = (float(src[in_off + 0u]) * norm_params[0] - norm_params[1]) * norm_params[4];
  const float v1 = (float(src[in_off + 1u]) * norm_params[0] - norm_params[2]) * norm_params[5];
  const float v2 = (float(src[in_off + 2u]) * norm_params[0] - norm_params[3]) * norm_params[6];

  const uint ph = y_out / patch_size;
  const uint dy = y_out - ph * patch_size;
  const uint pw = x / patch_size;
  const uint dx = x - pw * patch_size;
  const uint gw = out_w / patch_size;
  const uint mw = gw / merge_size;
  const uint mh_i = ph / merge_size;
  const uint m_r = ph - mh_i * merge_size;
  const uint mw_i = pw / merge_size;
  const uint m_c = pw - mw_i * merge_size;
  const uint patch_row = ((mh_i * mw + mw_i) * merge_size + m_r) * merge_size + m_c;
  const uint ps2 = patch_size * patch_size;
  const uint chan_stride = temporal_patch_size * ps2;
  const ulong row_base = ulong(patch_row) * (3u * chan_stride);
  const uint spatial_off = dy * patch_size + dx;

  for (uint t = 0u; t < temporal_patch_size; t++) {
    const ulong t_off = ulong(t) * ps2 + spatial_off;
    dst[row_base + 0u * chan_stride + t_off] = v0;
    dst[row_base + 1u * chan_stride + t_off] = v1;
    dst[row_base + 2u * chan_stride + t_off] = v2;
  }
}

}
