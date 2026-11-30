#pragma once

#include <metal_simdgroup_matrix>
#include <metal_stdlib>

namespace mlx_air {

using namespace metal;

inline uint dspark_block_row(uint lane) {
  return ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
}

inline uint dspark_block_col(uint lane) {
  return ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
}

template <int M_OUT, int K_IN>
inline void dspark_qmm8_4bit_g64(
    const device half* x,
    const device uint* w,
    const device half* scales,
    const device half* biases,
    device half* out,
    threadgroup half* tile_buf,
    uint tg_x,
    uint simd,
    uint lane) {
  constexpr uint ROWS = 32u;
  constexpr uint SIMDGROUPS = 4u;
  constexpr uint K_WORDS = uint(K_IN) / 8u;
  constexpr uint K_GROUPS = uint(K_IN) / 64u;
  const uint row_base = (tg_x * SIMDGROUPS + simd) * ROWS;
  if (row_base >= uint(M_OUT)) {
    return;
  }

  threadgroup half* tile = tile_buf + simd * (16u * ROWS);
  const uint my_row = min(row_base + lane, uint(M_OUT) - 1u);
  const device uint2* w_row =
      reinterpret_cast<const device uint2*>(w + ulong(my_row) * K_WORDS);
  const device half* s_row = scales + ulong(my_row) * K_GROUPS;
  const device half* b_row = biases + ulong(my_row) * K_GROUPS;

  const uint brow = dspark_block_row(lane);
  const uint bcol = dspark_block_col(lane);
  const device half2* x_ptr =
      reinterpret_cast<const device half2*>(x + ulong(brow) * uint(K_IN) + bcol);

  simdgroup_matrix<float, 8, 8> acc[4];
#pragma unroll
  for (uint r = 0u; r < 4u; r++) {
    acc[r] = simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (uint g = 0u; g < K_GROUPS; g++) {
    const half sc = s_row[g];
    const half bi = b_row[g];
    const device uint2* wg = w_row + g * 4u;
#pragma unroll
    for (uint sub = 0u; sub < 4u; sub++) {
      const uint2 w01 = wg[sub];
      const uint w0 = w01.x;
      const uint w1 = w01.y;
      threadgroup half* dst = tile + lane;
#pragma unroll
      for (uint j = 0u; j < 8u; j++) {
        dst[j * ROWS] = half((w0 >> (j * 4u)) & 15u) * sc + bi;
      }
#pragma unroll
      for (uint j = 0u; j < 8u; j++) {
        dst[(j + 8u) * ROWS] = half((w1 >> (j * 4u)) & 15u) * sc + bi;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint k_off = g * 64u + sub * 16u;
#pragma unroll
      for (uint c = 0u; c < 2u; c++) {
        simdgroup_matrix<half, 8, 8> a_frag;
        reinterpret_cast<thread half2&>(a_frag.thread_elements()) =
            x_ptr[(k_off + c * 8u) / 2u];
#pragma unroll
        for (uint r = 0u; r < 4u; r++) {
          simdgroup_matrix<half, 8, 8> b_frag;
          simdgroup_load(b_frag, tile + c * 8u * ROWS + r * 8u, ROWS);
          simdgroup_multiply_accumulate(acc[r], a_frag, b_frag, acc[r]);
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

#pragma unroll
  for (uint r = 0u; r < 4u; r++) {
    const float2 vals = reinterpret_cast<thread float2&>(acc[r].thread_elements());
    const uint out_col = row_base + r * 8u + bcol;
    if (out_col < uint(M_OUT)) {
      out[ulong(brow) * uint(M_OUT) + out_col] = half(vals.x);
      if (out_col + 1u < uint(M_OUT)) {
        out[ulong(brow) * uint(M_OUT) + out_col + 1u] = half(vals.y);
      }
    }
  }
}

}
