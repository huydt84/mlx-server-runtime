#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

template <int A, int B, int SIMDGROUPS, typename Load, typename Store>
inline void rotate_vector(
    const thread Load& load,
    const device float* factor,
    const thread Store& store,
    uint simd,
    uint lane) {
  constexpr int LOW = A < 32 ? A : 32;
  constexpr int HIGH = A / LOW;
  constexpr int SUBS = 32 / LOW;
  constexpr int SHARES = SIMDGROUPS * SUBS;
  constexpr int COLUMNS = (B + SHARES - 1) / SHARES;
  const uint row = lane % uint(LOW);
  const uint first = (simd * uint(SUBS) + lane / uint(LOW)) * uint(COLUMNS);
  float acc[HIGH][COLUMNS];
#pragma unroll
  for (int h = 0; h < HIGH; h++) {
#pragma unroll
    for (int c = 0; c < COLUMNS; c++) {
      acc[h][c] = 0.0f;
    }
  }
  for (int k = 0; k < B; k++) {
    float weights[COLUMNS];
#pragma unroll
    for (int c = 0; c < COLUMNS; c++) {
      weights[c] = factor[min(first + uint(c), uint(B - 1)) * uint(B) + uint(k)];
    }
#pragma unroll
    for (int h = 0; h < HIGH; h++) {
      const float value = load((uint(h * LOW) + row) * uint(B) + uint(k));
#pragma unroll
      for (int c = 0; c < COLUMNS; c++) {
        acc[h][c] = fma(value, weights[c], acc[h][c]);
      }
    }
  }
#pragma unroll
  for (int bit = 1; bit < HIGH; bit <<= 1) {
#pragma unroll
    for (int h = 0; h < HIGH; h++) {
      if (h & bit) {
        continue;
      }
#pragma unroll
      for (int c = 0; c < COLUMNS; c++) {
        const float a = acc[h][c];
        const float b = acc[h | bit][c];
        acc[h][c] = a + b;
        acc[h | bit][c] = a - b;
      }
    }
  }
#pragma unroll
  for (int h = 0; h < HIGH; h++) {
#pragma unroll
    for (int c = 0; c < COLUMNS; c++) {
      float value = acc[h][c];
#pragma unroll
      for (int bit = 1; bit < LOW; bit <<= 1) {
        const float other = simd_shuffle_xor(value, ushort(bit));
        value = (row & uint(bit)) ? other - value : value + other;
      }
      if (first + uint(c) < uint(B)) {
        store((uint(h * LOW) + row) * uint(B) + first + uint(c), value);
      }
    }
  }
}

enum RotationInput : int { ROTATE_PLAIN = 0, ROTATE_SIGMOID = 1, ROTATE_SOFT = 2 };

template <int INPUT, int WIDTH, typename X>
struct RotationSource {
  const device X* x;
  const device float* gate;
  const device float* signs;
  float2 caps;

  float raw(uint i) const {
    if (INPUT == ROTATE_SIGMOID) {
      return float(x[i]) / (1.0f + exp(-gate[i]));
    }
    if (INPUT == ROTATE_SOFT) {
      const float g = float(x[i]);
      const float up = float(x[uint(WIDTH) + i]);
      return tanh(g / caps.x) * caps.x / (1.0f + exp(-g)) * (tanh(up / caps.y) * caps.y);
    }
    return float(x[i]);
  }

  float operator()(uint i) const { return raw(i) * signs[i]; }
};

template <typename Y>
struct RotationTarget {
  device Y* y;

  void operator()(uint i, float value) const { y[i] = Y(value); }
};

struct RotationColumns {
  const device float* x;

  float operator()(uint i) const { return x[i]; }
};

struct SignedRotationTarget {
  device float* y;
  const device float* signs;

  void operator()(uint i, float value) const { y[i] = value * signs[i]; }
};

struct RotationStaged {
  threadgroup const float* x;

  float operator()(uint i) const { return x[i]; }
};

template <int INPUT, int A, int B, int SIMDGROUPS, bool RAW, typename X, typename Y>
inline void rotate_input(
    const thread RotationSource<INPUT, A * B, X>& source,
    const device float* factor,
    device Y* y,
    device Y* raw,
    threadgroup float* staged,
    uint matrix,
    uint simd,
    uint lane) {
  if constexpr (INPUT == ROTATE_SOFT) {
    for (uint i = simd * 32 + lane; i < uint(A * B); i += SIMDGROUPS * 32) {
      const float value = source.raw(i);
      staged[i] = value * source.signs[i];
      if (RAW && matrix == 0) {
        raw[i] = Y(value);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rotate_vector<A, B, SIMDGROUPS>(
        RotationStaged{staged}, factor, RotationTarget<Y>{y}, simd, lane);
  } else {
    rotate_vector<A, B, SIMDGROUPS>(source, factor, RotationTarget<Y>{y}, simd, lane);
    if (RAW && matrix == 0) {
      for (uint i = simd * 32 + lane; i < uint(A * B); i += SIMDGROUPS * 32) {
        raw[i] = Y(source.raw(i));
      }
    }
  }
}

inline uint rotate_mma_row(uint lane) {
  return ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
}

inline uint rotate_mma_col(uint lane) {
  return ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
}

template <typename T>
inline thread vec<T, 2>& rotate_mma_share(thread simdgroup_matrix<T, 8, 8>& m) {
  return reinterpret_cast<thread vec<T, 2>&>(m.thread_elements());
}

template <int INPUT, int A, int SIMDGROUPS, bool RAW, typename X, typename Y>
inline void rotate_input_b72_mma(
    const thread RotationSource<INPUT, A * 72, X>& source,
    const device half* factor_t_half,
    float inv_sqrt_n,
    device Y* y,
    device Y* raw,
    threadgroup half* staged,
    uint matrix,
    uint simd,
    uint lane) {
  constexpr uint B = 72u;
  constexpr uint SUBS = 32u / uint(A);
  const uint a = lane % uint(A);
  const uint sub = lane / uint(A);
  for (uint b = simd * SUBS + sub; b < B; b += uint(SIMDGROUPS) * SUBS) {
    const uint idx = a * B + b;
    const float value = source.raw(idx);
    if (RAW && matrix == 0u) {
      raw[idx] = Y(value);
    }
    float v = value * source.signs[idx];
#pragma unroll
    for (uint bit = 1u; bit < uint(A); bit <<= 1) {
      const float other = simd_shuffle_xor(v, ushort(bit));
      v = (a & bit) ? other - v : v + other;
    }
    staged[idx] = half(v * inv_sqrt_n);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint br = rotate_mma_row(lane);
  const uint bc = rotate_mma_col(lane);
  constexpr uint ROW_BLOCKS = uint(A) / 8u;
  constexpr uint SG_PER_RB = uint(SIMDGROUPS) / ROW_BLOCKS;
  const uint rb = simd / SG_PER_RB;
  const uint cb_part = simd % SG_PER_RB;
  const uint cb_start = cb_part == 0u ? 0u : 5u;
  const uint cb_count = cb_part == 0u ? 5u : 4u;

  simdgroup_matrix<float, 8, 8> acc[5];
#pragma unroll
  for (uint c = 0u; c < 5u; c++) {
    acc[c] = simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint r_off = rb * 8u + br;
#pragma unroll
  for (uint kb = 0u; kb < 9u; kb++) {
    simdgroup_matrix<half, 8, 8> a_frag;
    rotate_mma_share(a_frag) = *reinterpret_cast<threadgroup const half2*>(
        staged + r_off * B + kb * 8u + bc);
    const device half* f_row = factor_t_half + (kb * 8u + br) * B + bc;
    if (cb_part == 0u) {
#pragma unroll
      for (uint c = 0u; c < 5u; c++) {
        simdgroup_matrix<half, 8, 8> b_frag;
        rotate_mma_share(b_frag) =
            *reinterpret_cast<const device half2*>(f_row + c * 8u);
        simdgroup_multiply_accumulate(acc[c], a_frag, b_frag, acc[c]);
      }
    } else {
#pragma unroll
      for (uint c = 0u; c < 4u; c++) {
        simdgroup_matrix<half, 8, 8> b_frag;
        rotate_mma_share(b_frag) =
            *reinterpret_cast<const device half2*>(f_row + (5u + c) * 8u);
        simdgroup_multiply_accumulate(acc[c], a_frag, b_frag, acc[c]);
      }
    }
  }

  for (uint c = 0u; c < cb_count; c++) {
    float2 v = rotate_mma_share(acc[c]);
    uint col0 = (cb_start + c) * 8u + bc;
    y[r_off * B + col0] = Y(v.x);
    y[r_off * B + col0 + 1u] = Y(v.y);
  }
}

template <int INPUT, bool RAW, typename X, typename Y>
inline void rotate_input_a256_b12(
    const thread RotationSource<INPUT, 256 * 12, X>& source,
    const device float* factor,
    device Y* y,
    device Y* raw,
    threadgroup float* scratch,
    uint matrix,
    uint simd,
    uint lane) {
  constexpr uint B = 12u;
  const uint a = simd * 32u + lane;
  float xv[B];
#pragma unroll
  for (uint k = 0u; k < B; k++) {
    const uint idx = a * B + k;
    const float value = source.raw(idx);
    if (RAW && matrix == 0u) {
      raw[idx] = Y(value);
    }
    xv[k] = value * source.signs[idx];
  }
  float yv[B];
#pragma unroll
  for (uint c = 0u; c < B; c++) {
    float acc = 0.0f;
#pragma unroll
    for (uint k = 0u; k < B; k++) {
      acc = fma(xv[k], factor[c * B + k], acc);
    }
#pragma unroll
    for (uint bit = 1u; bit < 32u; bit <<= 1) {
      const float other = simd_shuffle_xor(acc, ushort(bit));
      acc = (lane & bit) ? other - acc : acc + other;
    }
    yv[c] = acc;
  }
#pragma unroll
  for (uint pass = 0u; pass < 3u; pass++) {
#pragma unroll
    for (uint c = 0u; c < 4u; c++) {
      scratch[(simd * 32u + lane) * 4u + c] = yv[pass * 4u + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint c = 0u; c < 4u; c++) {
      float v0 = scratch[(0u * 32u + lane) * 4u + c];
      float v1 = scratch[(1u * 32u + lane) * 4u + c];
      float v2 = scratch[(2u * 32u + lane) * 4u + c];
      float v3 = scratch[(3u * 32u + lane) * 4u + c];
      float v4 = scratch[(4u * 32u + lane) * 4u + c];
      float v5 = scratch[(5u * 32u + lane) * 4u + c];
      float v6 = scratch[(6u * 32u + lane) * 4u + c];
      float v7 = scratch[(7u * 32u + lane) * 4u + c];
      float s0 = v0 + ((simd & 1u) ? -v1 : v1);
      float s1 = v2 + ((simd & 1u) ? -v3 : v3);
      float s2 = v4 + ((simd & 1u) ? -v5 : v5);
      float s3 = v6 + ((simd & 1u) ? -v7 : v7);
      float t0 = s0 + ((simd & 2u) ? -s1 : s1);
      float t1 = s2 + ((simd & 2u) ? -s3 : s3);
      float res = t0 + ((simd & 4u) ? -t1 : t1);
      y[a * B + pass * 4u + c] = Y(res);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

template <int A, int B, int SIMDGROUPS>
inline void rotate_output(
    const device float* x,
    const device float* signs,
    const device float* factor,
    device float* y,
    uint simd,
    uint lane) {
  rotate_vector<A, B, SIMDGROUPS>(
      RotationColumns{x}, factor, SignedRotationTarget{y, signs}, simd, lane);
}

template <int WIDTH, int SIMDGROUPS>
inline void copy_output(const device float* x, device float* y, uint simd, uint lane) {
  for (uint i = simd * 32 + lane; i < uint(WIDTH); i += SIMDGROUPS * 32) {
    y[i] = x[i];
  }
}

}
