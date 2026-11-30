#pragma once

#include <metal_stdlib>
using namespace metal;

namespace mlx_air {

inline half whisper_exact_gelu(float v) {
  float ax = abs(v) * 0.7071067811865475f;
  float t = 1.0f / (1.0f + 0.3275911f * ax);
  float poly =
      (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t -
        0.284496736f) *
           t +
       0.254829592f) *
      t;
  float erf_ax = 1.0f - poly * exp(-ax * ax);
  float erf_val = v >= 0.0f ? erf_ax : -erf_ax;
  return half(0.5f * v * (1.0f + erf_val));
}

inline float whisper_gemv_row_dot(
    const device half* x,
    const device half* w_row,
    uint K,
    uint lane) {
  const device half4* x4 = (const device half4*)x;
  const device half4* w4 = (const device half4*)w_row;
  uint K4 = K >> 2;
  float acc = 0.0f;
  uint idx = lane;
  for (; idx + 96 < K4; idx += 128) {
    half4 a0 = x4[idx];
    half4 b0 = w4[idx];
    half4 a1 = x4[idx + 32];
    half4 b1 = w4[idx + 32];
    half4 a2 = x4[idx + 64];
    half4 b2 = w4[idx + 64];
    half4 a3 = x4[idx + 96];
    half4 b3 = w4[idx + 96];
    acc += dot(float4(a0), float4(b0)) + dot(float4(a1), float4(b1)) +
        dot(float4(a2), float4(b2)) + dot(float4(a3), float4(b3));
  }
  for (; idx < K4; idx += 32) {
    acc += dot(float4(x4[idx]), float4(w4[idx]));
  }
  return simd_sum(acc);
}

inline int whisper_reflect_index(int idx, int len) {
  if (len <= 1) {
    return 0;
  }
  while (idx < 0 || idx >= len) {
    if (idx < 0) {
      idx = -idx;
    }
    if (idx >= len) {
      idx = 2 * len - 2 - idx;
    }
  }
  return idx;
}

}
