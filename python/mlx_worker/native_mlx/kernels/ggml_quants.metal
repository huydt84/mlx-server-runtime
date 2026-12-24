#pragma once

#include <metal_stdlib>
using namespace metal;

namespace mlx_air {

constexpr constant uint GGML_QK_K = 256u;
constant uint TQ1_POW3[5] = {1u, 3u, 9u, 27u, 81u};

inline int tq1_0_step_trit(thread uint& state) {
  uint prod = state * 3u;
  state = prod & 0xffu;
  return int(prod >> 8) - 1;
}

inline int tq1_0_trit_mul(uint byte_val, uint mul) {
  uint q = (byte_val * mul) & 0xffu;
  return int((q * 3u) >> 8) - 1;
}

inline uint tq1_0_trit_u(uint byte_val, uint mul) {
  uint q = (byte_val * mul) & 0xffu;
  return (q * 3u) >> 8;
}

inline uint tq1_0_elem_u(
    const device uchar* qsp,
    const device uchar* qhp,
    uint r) {
  if (r < 160u) {
    return tq1_0_trit_u(uint(qsp[r & 31u]), TQ1_POW3[r >> 5]);
  }
  if (r < 240u) {
    uint s = r - 160u;
    return tq1_0_trit_u(uint(qsp[32u + (s & 15u)]), TQ1_POW3[s >> 4]);
  }
  uint s = r - 240u;
  return tq1_0_trit_u(uint(qhp[s & 3u]), TQ1_POW3[s >> 2]);
}

inline void ggml_tq1_0_raw_to_tq2_0(
    const device uchar* raw_in,
    device uint* qs_out,
    device half* scales_out,
    uint n_blocks_total,
    uint gid) {
  const uint word_idx = gid & 15u;
  const uint blk = gid >> 4;
  if (blk >= n_blocks_total) {
    return;
  }
  const device uchar* blk_ptr = raw_in + ulong(blk) * 54ul;
  const device uchar* qsp = blk_ptr;
  const device uchar* qhp = blk_ptr + 48u;
  const uint r0 = word_idx * 16u;
  uint packed = 0u;
#pragma unroll
  for (uint k = 0u; k < 8u; ++k) {
    uint even_u = tq1_0_elem_u(qsp, qhp, r0 + k * 2u);
    uint odd_u = tq1_0_elem_u(qsp, qhp, r0 + k * 2u + 1u);
    packed |= (even_u << (k * 2u)) | (odd_u << (16u + k * 2u));
  }
  qs_out[ulong(blk) * 16ul + word_idx] = packed;
  if (word_idx == 0u) {
    ushort raw_h = ushort(blk_ptr[52u]) | (ushort(blk_ptr[53u]) << 8u);
    scales_out[blk] = as_type<half>(raw_h);
  }
}

template <int SIMDGROUPS, int ROWS_PER_SIMD, typename X, typename Y>
inline void ggml_tq1_0_matvec(
    const device uchar* qs,
    const device uchar* qh,
    const device half* scales,
    const device X* x,
    device Y* y,
    uint n_rows,
    uint n_blocks,
    uint n_tokens,
    uint2 tg_pos,
    uint simd,
    uint lane) {
  const uint row0 = (tg_pos.x * uint(SIMDGROUPS) + simd) * uint(ROWS_PER_SIMD);
  if (row0 >= n_rows) {
    return;
  }
  const uint token = tg_pos.y;
  const uint width = n_blocks * GGML_QK_K;
  const device X* x_row = x + ulong(token) * width;

  const uint b1 = 32u + (lane & 15u);
  const bool hi_lane = lane >= 16u;
  const uint m1 = hi_lane ? 3u : 1u;
  const uint m2 = hi_lane ? 27u : 9u;
  const uint qh_idx = (lane - 16u) & 3u;
  const uint qh_shift = (lane - 16u) >> 2;
  const uint m3 = qh_shift == 0u ? 1u
      : qh_shift == 1u           ? 3u
      : qh_shift == 2u           ? 9u
                                 : 27u;

  float acc[ROWS_PER_SIMD];
#pragma unroll
  for (int r = 0; r < ROWS_PER_SIMD; ++r) {
    acc[r] = 0.0f;
  }

  for (uint ib = 0u; ib < n_blocks; ++ib) {
    const device X* xb = x_row + ulong(ib) * GGML_QK_K;
    float xv0 = float(xb[lane]);
    float xv1 = float(xb[32u + lane]);
    float xv2 = float(xb[64u + lane]);
    float xv3 = float(xb[96u + lane]);
    float xv4 = float(xb[128u + lane]);
    float xv5 = float(xb[160u + lane]);
    float xv6 = float(xb[192u + lane]);
    float xv7 = float(xb[224u + lane]);

#pragma unroll
    for (int r = 0; r < ROWS_PER_SIMD; ++r) {
      const uint row = row0 + uint(r);
      if (row < n_rows) {
        const ulong blk = ulong(row) * n_blocks + ib;
        const device uchar* qsp = qs + blk * 48ul;
        uint st = uint(qsp[lane]);
        float s = float(tq1_0_step_trit(st)) * xv0;
        s += float(tq1_0_step_trit(st)) * xv1;
        s += float(tq1_0_step_trit(st)) * xv2;
        s += float(tq1_0_step_trit(st)) * xv3;
        s += float(tq1_0_step_trit(st)) * xv4;

        uint q1 = uint(qsp[b1]);
        s += float(tq1_0_trit_mul(q1, m1)) * xv5;
        s += float(tq1_0_trit_mul(q1, m2)) * xv6;

        int t7 = hi_lane
            ? tq1_0_trit_mul(uint(qh[blk * 4ul + qh_idx]), m3)
            : tq1_0_trit_mul(q1, 81u);
        s += float(t7) * xv7;
        acc[r] += float(scales[blk]) * s;
      }
    }
  }

#pragma unroll
  for (int r = 0; r < ROWS_PER_SIMD; ++r) {
    float total = simd_sum(acc[r]);
    if (lane == 0u && row0 + uint(r) < n_rows) {
      y[ulong(token) * n_rows + row0 + uint(r)] = Y(total);
    }
  }
}

template <int SIMDGROUPS, int LANES, int RPS, int TOKENS, typename X, typename Y>
inline void ggml_tq2_0_matvec(
    const device uint* qs,
    const device half* scales,
    const device X* x,
    device Y* y,
    uint n_rows,
    uint n_blocks,
    uint n_tokens,
    uint tg_x,
    uint simd,
    uint lane) {
  constexpr uint SUBS = 32u / uint(LANES);
  const uint sub_warp = lane / uint(LANES);
  const uint col = lane % uint(LANES);
  const uint row0 =
      ((tg_x * uint(SIMDGROUPS) + simd) * SUBS + sub_warp) * uint(RPS);
  if (row0 >= n_rows) {
    return;
  }

  const uint qsub = col & 3u;
  const uint blk_off = col >> 2;
  const uint blk_step = uint(LANES) >> 2;
  const uint width = n_blocks * GGML_QK_K;
  const half2 bias = half2(-1025.0h);

  float acc[RPS][TOKENS];
#pragma unroll
  for (int r = 0; r < RPS; ++r) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      acc[r][t] = 0.0f;
    }
  }

  for (uint ib = blk_off; ib < n_blocks; ib += blk_step) {
    half2 xv[TOKENS][32];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      const uint tok = min(uint(t), n_tokens - 1u);
      const device X* xp = x + ulong(tok) * width + ulong(ib) * GGML_QK_K + qsub * 64u;
#pragma unroll
      for (int k = 0; k < 32; ++k) {
        xv[t][k] = half2(half(xp[k * 2]), half(xp[k * 2 + 1]));
      }
    }

#pragma unroll
    for (int r = 0; r < RPS; ++r) {
      const uint row = min(row0 + uint(r), n_rows - 1u);
      const ulong blk = ulong(row) * n_blocks + ib;
      const uint4 w = reinterpret_cast<const device uint4*>(qs)[blk * 4ul + qsub];
      const uint ws[4] = {w.x, w.y, w.z, w.w};
      const float sc = float(scales[blk]);

      half2 s2[TOKENS];
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        s2[t] = half2(0.0h);
      }

#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint v = ws[g];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const uint bits = ((v >> (uint(k) * 2u)) & 0x00030003u) | 0x64006400u;
          const half2 wv = as_type<half2>(bits) + bias;
#pragma unroll
          for (int t = 0; t < TOKENS; ++t) {
            s2[t] = fma(wv, xv[t][g * 8 + k], s2[t]);
          }
        }
      }
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        acc[r][t] += sc * float(s2[t].x + s2[t].y);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RPS; ++r) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      float v = acc[r][t];
      if (LANES >= 16) {
        v += simd_shuffle_xor(v, 8u);
      }
      if (LANES >= 8) {
        v += simd_shuffle_xor(v, 4u);
      }
      if (LANES >= 4) {
        v += simd_shuffle_xor(v, 2u);
      }
      if (LANES >= 2) {
        v += simd_shuffle_xor(v, 1u);
      }
      if (col == 0u && row0 + uint(r) < n_rows && uint(t) < n_tokens) {
        y[ulong(t) * n_rows + row0 + uint(r)] = Y(v);
      }
    }
  }
}

template <int SIMDGROUPS, int LANES, int RPS, int TOKENS, typename X, typename Y>
inline void ggml_tq2_0_matvec_multi(
    const device uint* qs,
    const device half* scales,
    const device X* x,
    device Y* y,
    uint n_rows,
    uint n_blocks,
    uint n_tokens,
    uint tg_x,
    uint simd,
    uint lane) {
  constexpr uint SUBS = 32u / uint(LANES);
  const uint sub_warp = lane / uint(LANES);
  const uint col = lane % uint(LANES);
  const uint row0 =
      ((tg_x * uint(SIMDGROUPS) + simd) * SUBS + sub_warp) * uint(RPS);
  if (row0 >= n_rows) {
    return;
  }

  const uint qsub = col & 3u;
  const uint blk_off = col >> 2;
  const uint blk_step = uint(LANES) >> 2;
  const uint width = n_blocks * GGML_QK_K;
  const half2 bias = half2(-1025.0h);

  float acc[RPS][TOKENS];
#pragma unroll
  for (int r = 0; r < RPS; ++r) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      acc[r][t] = 0.0f;
    }
  }

  for (uint ib = blk_off; ib < n_blocks; ib += blk_step) {
    const ulong x_blk_off = ulong(ib) * GGML_QK_K + qsub * 64u;
    uint4 w_rows[RPS];
    float sc_rows[RPS];
#pragma unroll
    for (int r = 0; r < RPS; ++r) {
      const uint row = min(row0 + uint(r), n_rows - 1u);
      const ulong blk = ulong(row) * n_blocks + ib;
      w_rows[r] = reinterpret_cast<const device uint4*>(qs)[blk * 4ul + qsub];
      sc_rows[r] = float(scales[blk]);
    }

    half2 s2[RPS][TOKENS];
#pragma unroll
    for (int r = 0; r < RPS; ++r) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        s2[r][t] = half2(0.0h);
      }
    }

#pragma unroll
    for (int g = 0; g < 4; ++g) {
      const ulong x_g_off = x_blk_off + uint(g) * 16u;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        half2 xk[TOKENS];
#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          const uint tok = min(uint(t), n_tokens - 1u);
          const device X* xp = x + ulong(tok) * width + x_g_off + uint(k) * 2u;
          xk[t] = half2(half(xp[0]), half(xp[1]));
        }
#pragma unroll
        for (int r = 0; r < RPS; ++r) {
          const uint v = (g == 0) ? w_rows[r].x
              : (g == 1)          ? w_rows[r].y
              : (g == 2)          ? w_rows[r].z
                                  : w_rows[r].w;
          const uint bits = ((v >> (uint(k) * 2u)) & 0x00030003u) | 0x64006400u;
          const half2 wv = as_type<half2>(bits) + bias;
#pragma unroll
          for (int t = 0; t < TOKENS; ++t) {
            s2[r][t] = fma(wv, xk[t], s2[r][t]);
          }
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RPS; ++r) {
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        acc[r][t] += sc_rows[r] * float(s2[r][t].x + s2[r][t].y);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RPS; ++r) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      float v = acc[r][t];
      if (LANES >= 16) {
        v += simd_shuffle_xor(v, 8u);
      }
      if (LANES >= 8) {
        v += simd_shuffle_xor(v, 4u);
      }
      if (LANES >= 4) {
        v += simd_shuffle_xor(v, 2u);
      }
      if (LANES >= 2) {
        v += simd_shuffle_xor(v, 1u);
      }
      if (col == 0u && row0 + uint(r) < n_rows && uint(t) < n_tokens) {
        y[ulong(t) * n_rows + row0 + uint(r)] = Y(v);
      }
    }
  }
}

template <typename X, typename Y>
inline void ggml_tq2_0_mma_m8(
    const device uint* qs,
    const device half* scales,
    const device X* x,
    device Y* y,
    threadgroup half* sX,
    threadgroup half* sW,
    threadgroup float* sOut,
    uint n_rows,
    uint n_blocks,
    uint n_tokens,
    uint tg_x,
    uint tid,
    uint sg) {
  constexpr uint BM = 8u;
  constexpr uint BN = 64u;
  constexpr uint BK = 32u;
  constexpr uint STRIDE = 40u;

  const uint tg_n = tg_x * BN;
  const uint width = n_blocks * GGML_QK_K;
  const uint sg_n = sg * 16u;

  simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  const half2 bias = half2(-1025.0h);

  const uint xr = tid >> 4;
  const uint xc = (tid & 15u) * 2u;
  const uint wr0 = tid >> 1;
  const uint w_word = tid & 1u;

  for (uint k0 = 0u; k0 < width; k0 += BK) {
    if (xr < n_tokens) {
      const device X* xp = x + ulong(xr) * width + k0 + xc;
      *reinterpret_cast<threadgroup half2*>(sX + xr * STRIDE + xc) =
          half2(half(xp[0]), half(xp[1]));
    } else {
      *reinterpret_cast<threadgroup half2*>(sX + xr * STRIDE + xc) = half2(0.0h);
    }

    const uint gw = tg_n + wr0;
    const uint ib = k0 >> 8;
    const uint w_in_blk = ((k0 & 255u) >> 4) + w_word;
    const uint col_off = w_word * 16u;
    if (gw < n_rows) {
      const ulong blk = ulong(gw) * n_blocks + ib;
      const uint v = qs[blk * 16ul + w_in_blk];
      const half s = scales[blk];
#pragma unroll
      for (uint p = 0u; p < 4u; ++p) {
        half2 a =
            (as_type<half2>(((v >> (p * 4u)) & 0x00030003u) | 0x64006400u) + bias) * s;
        half2 b =
            (as_type<half2>(((v >> (p * 4u + 2u)) & 0x00030003u) | 0x64006400u) + bias) *
            s;
        *reinterpret_cast<threadgroup half4*>(sW + wr0 * STRIDE + col_off + p * 4u) =
            half4(a, b);
      }
    } else {
#pragma unroll
      for (uint p = 0u; p < 4u; ++p) {
        *reinterpret_cast<threadgroup half4*>(sW + wr0 * STRIDE + col_off + p * 4u) =
            half4(0.0h);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 a, b0, b1;
      simdgroup_load(a, sX + kk, STRIDE);
      simdgroup_load(b0, sW + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
      simdgroup_load(b1, sW + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc0, a, b0, acc0);
      simdgroup_multiply_accumulate(acc1, a, b1, acc1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc0, sOut + sg_n + 0u, BN);
  simdgroup_store(acc1, sOut + sg_n + 8u, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < BM * BN; i += 128u) {
    const uint lm = i / BN;
    const uint ln = i % BN;
    if (lm < n_tokens && tg_n + ln < n_rows) {
      y[ulong(lm) * n_rows + tg_n + ln] = Y(sOut[i]);
    }
  }
}

template <typename X, typename Y>
inline void ggml_tq2_0_mma(
    const device uint* qs,
    const device half* scales,
    const device X* x,
    device Y* y,
    threadgroup half* sX,
    threadgroup half* sW,
    threadgroup float* sOut,
    uint n_rows,
    uint n_blocks,
    uint n_tokens,
    uint2 tg_pos,
    uint tid,
    uint sg) {
  constexpr uint BM = 32u;
  constexpr uint BN = 32u;
  constexpr uint BK = 32u;
  constexpr uint STRIDE = 40u;

  const uint tg_m = tg_pos.y * BM;
  const uint tg_n = tg_pos.x * BN;
  const uint width = n_blocks * GGML_QK_K;
  const uint sg_m = (sg >> 1) * 16u;
  const uint sg_n = (sg & 1u) * 16u;

  simdgroup_float8x8 acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const half2 bias = half2(-1025.0h);
  const uint xr = tid >> 2;
  const uint xc = (tid & 3u) * 8u;
  const uint wr = tid >> 2;
  const uint w_word = (tid >> 1) & 1u;
  const uint w_half = tid & 1u;

  for (uint k0 = 0u; k0 < width; k0 += BK) {
    const uint gr = tg_m + xr;
    if (gr < n_tokens) {
      const device X* xp = x + ulong(gr) * width + k0 + xc;
      half4 x0 = half4(half(xp[0]), half(xp[1]), half(xp[2]), half(xp[3]));
      half4 x1 = half4(half(xp[4]), half(xp[5]), half(xp[6]), half(xp[7]));
      *reinterpret_cast<threadgroup half4*>(sX + xr * STRIDE + xc) = x0;
      *reinterpret_cast<threadgroup half4*>(sX + xr * STRIDE + xc + 4u) = x1;
    } else {
      *reinterpret_cast<threadgroup half4*>(sX + xr * STRIDE + xc) = half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(sX + xr * STRIDE + xc + 4u) = half4(0.0h);
    }

    const uint gw = tg_n + wr;
    const uint ib = k0 >> 8;
    const uint w_in_blk = ((k0 & 255u) >> 4) + w_word;
    const uint col_off = w_word * 16u + w_half * 8u;
    if (gw < n_rows) {
      const ulong blk = ulong(gw) * n_blocks + ib;
      const uint v = qs[blk * 16ul + w_in_blk];
      const half sc = scales[blk];
      const uint sh0 = w_half * 8u;
      const half2 p0 =
          (as_type<half2>(((v >> (sh0 + 0u)) & 0x00030003u) | 0x64006400u) + bias) * sc;
      const half2 p1 =
          (as_type<half2>(((v >> (sh0 + 2u)) & 0x00030003u) | 0x64006400u) + bias) * sc;
      const half2 p2 =
          (as_type<half2>(((v >> (sh0 + 4u)) & 0x00030003u) | 0x64006400u) + bias) * sc;
      const half2 p3 =
          (as_type<half2>(((v >> (sh0 + 6u)) & 0x00030003u) | 0x64006400u) + bias) * sc;
      *reinterpret_cast<threadgroup half4*>(sW + wr * STRIDE + col_off) = half4(p0, p1);
      *reinterpret_cast<threadgroup half4*>(sW + wr * STRIDE + col_off + 4u) =
          half4(p2, p3);
    } else {
      *reinterpret_cast<threadgroup half4*>(sW + wr * STRIDE + col_off) = half4(0.0h);
      *reinterpret_cast<threadgroup half4*>(sW + wr * STRIDE + col_off + 4u) =
          half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (uint kk = 0u; kk < BK; kk += 8u) {
      simdgroup_half8x8 a0, a1, b0, b1;
      simdgroup_load(a0, sX + (sg_m + 0u) * STRIDE + kk, STRIDE);
      simdgroup_load(a1, sX + (sg_m + 8u) * STRIDE + kk, STRIDE);
      simdgroup_load(b0, sW + (sg_n + 0u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
      simdgroup_load(b1, sW + (sg_n + 8u) * STRIDE + kk, STRIDE, ulong2(0, 0), true);
      simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  simdgroup_store(acc[0][0], sOut + (sg_m + 0u) * BN + (sg_n + 0u), BN);
  simdgroup_store(acc[0][1], sOut + (sg_m + 0u) * BN + (sg_n + 8u), BN);
  simdgroup_store(acc[1][0], sOut + (sg_m + 8u) * BN + (sg_n + 0u), BN);
  simdgroup_store(acc[1][1], sOut + (sg_m + 8u) * BN + (sg_n + 8u), BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint i = tid; i < BM * BN; i += 128u) {
    const uint lm = i / BN;
    const uint ln = i % BN;
    if (tg_m + lm < n_tokens && tg_n + ln < n_rows) {
      y[ulong(tg_m + lm) * n_rows + (tg_n + ln)] = Y(sOut[i]);
    }
  }
}

template <int SIMDGROUPS, int LANES, int RPS, int TOKENS, typename X, typename Y>
inline void ggml_q3_k_matvec_fast(
    const device uint* hmask,
    const device uint* qs,
    const device half* sc,
    const device X* x,
    device Y* y,
    uint n_rows,
    uint n_blocks,
    uint n_tokens,
    uint tg_x,
    uint simd,
    uint lane) {
  constexpr uint SUBS = 32u / uint(LANES);
  const uint sub_warp = lane / uint(LANES);
  const uint col = lane % uint(LANES);
  const uint row0 =
      ((tg_x * uint(SIMDGROUPS) + simd) * SUBS + sub_warp) * uint(RPS);
  if (row0 >= n_rows) {
    return;
  }

  const uint c = col & 7u;
  const uint blk_off = col >> 3;
  const uint blk_step = uint(LANES) >> 3;
  const uint sub_off = c >> 2;
  const uint width = n_blocks * GGML_QK_K;
  const half2 bias = half2(-1028.0h);

  float acc[RPS][TOKENS];
#pragma unroll
  for (int r = 0; r < RPS; ++r) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      acc[r][t] = 0.0f;
    }
  }

  for (uint ib = blk_off; ib < n_blocks; ib += blk_step) {
    half2 xe[TOKENS][8];
    half2 xo[TOKENS][8];
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      const uint tok = min(uint(t), n_tokens - 1u);
      const device X* xp = x + ulong(tok) * width + ulong(ib) * GGML_QK_K + c * 4u;
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        const device X* pk = xp + uint(k) * 32u;
        xe[t][k] = half2(half(pk[0]), half(pk[2]));
        xo[t][k] = half2(half(pk[1]), half(pk[3]));
      }
    }

#pragma unroll
    for (int r = 0; r < RPS; ++r) {
      const uint row = min(row0 + uint(r), n_rows - 1u);
      const ulong blk = ulong(row) * n_blocks + ib;
      const device half* scp = sc + blk * 16ul + sub_off;
      const uint hm = hmask[blk * 8ul + c];
      const uint q_lo = qs[blk * 16ul + c];
      const uint q_hi = qs[blk * 16ul + 8u + c];

      half2 s[TOKENS];
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        s[t] = half2(0.0h);
      }

#pragma unroll
      for (uint j = 0u; j < 4u; ++j) {
        const uint sh = j * 2u;
        const uint e_lo =
            ((q_lo >> sh) & 0x00030003u) |
            (((hm >> j) & 0x00010001u) << 2u) | 0x64006400u;
        const uint o_lo =
            ((q_lo >> (sh + 8u)) & 0x00030003u) |
            (((hm >> (j + 8u)) & 0x00010001u) << 2u) | 0x64006400u;
        const half2 d_lo = half2(scp[j * 2u]);
        const half2 we_lo = (as_type<half2>(e_lo) + bias) * d_lo;
        const half2 wo_lo = (as_type<half2>(o_lo) + bias) * d_lo;

        const uint e_hi =
            ((q_hi >> sh) & 0x00030003u) |
            (((hm >> (j + 4u)) & 0x00010001u) << 2u) | 0x64006400u;
        const uint o_hi =
            ((q_hi >> (sh + 8u)) & 0x00030003u) |
            (((hm >> (j + 12u)) & 0x00010001u) << 2u) | 0x64006400u;
        const half2 d_hi = half2(scp[(j + 4u) * 2u]);
        const half2 we_hi = (as_type<half2>(e_hi) + bias) * d_hi;
        const half2 wo_hi = (as_type<half2>(o_hi) + bias) * d_hi;

#pragma unroll
        for (int t = 0; t < TOKENS; ++t) {
          s[t] = fma(we_lo, xe[t][j], s[t]);
          s[t] = fma(wo_lo, xo[t][j], s[t]);
          s[t] = fma(we_hi, xe[t][j + 4u], s[t]);
          s[t] = fma(wo_hi, xo[t][j + 4u], s[t]);
        }
      }
#pragma unroll
      for (int t = 0; t < TOKENS; ++t) {
        acc[r][t] += float(s[t].x + s[t].y);
      }
    }
  }

#pragma unroll
  for (int r = 0; r < RPS; ++r) {
#pragma unroll
    for (int t = 0; t < TOKENS; ++t) {
      float v = acc[r][t];
      if (LANES >= 16) {
        v += simd_shuffle_xor(v, 8u);
      }
      if (LANES >= 8) {
        v += simd_shuffle_xor(v, 4u);
      }
      if (LANES >= 4) {
        v += simd_shuffle_xor(v, 2u);
      }
      if (LANES >= 2) {
        v += simd_shuffle_xor(v, 1u);
      }
      if (col == 0u && row0 + uint(r) < n_rows && uint(t) < n_tokens) {
        y[ulong(t) * n_rows + row0 + uint(r)] = Y(v);
      }
    }
  }
}

template <typename Y, typename Indices>
inline void ggml_q2_k_embed_lookup(
    const device uchar* scales,
    const device uchar* qs,
    const device half* dm,
    Indices indices,
    device Y* out,
    uint n_blocks,
    uint2 gid) {
  const uint elem = gid.x;
  const uint token = gid.y;
  const uint width = n_blocks * GGML_QK_K;
  if (elem >= width) {
    return;
  }
  const uint row = uint(indices[token]);
  const uint ib = elem >> 8;
  const uint r = elem & 255u;
  const ulong blk = ulong(row) * n_blocks + ib;

  const uint half_idx = r >> 7;
  const uint within = r & 127u;
  const uint j = within >> 5;
  const uint pos32 = within & 31u;
  const uint is = (half_idx << 3) + (j << 1) + (pos32 >> 4);
  const uchar sc = scales[blk * 16ul + is];
  const float d = float(dm[blk * 2ul]);
  const float dmin = float(dm[blk * 2ul + 1ul]);
  const float dl = d * float(sc & 0xfu);
  const float ml = dmin * float(sc >> 4);
  const uchar qbyte = qs[blk * 64ul + (half_idx << 5) + pos32];
  const uint q = uint((qbyte >> (j * 2u)) & 3u);
  out[ulong(token) * width + elem] = Y(dl * float(q) - ml);
}

inline void fwht1024_block_in_tg(
    thread float (&v)[8],
    threadgroup float* buf,
    uint tid,
    uint lane) {
#pragma unroll
  for (uint i = 0u; i < 8u; i += 2u) {
    float a = v[i];
    float b = v[i + 1u];
    v[i] = a + b;
    v[i + 1u] = a - b;
  }
#pragma unroll
  for (uint i = 0u; i < 8u; i += 4u) {
    float a0 = v[i];
    float b0 = v[i + 2u];
    v[i] = a0 + b0;
    v[i + 2u] = a0 - b0;
    float a1 = v[i + 1u];
    float b1 = v[i + 3u];
    v[i + 1u] = a1 + b1;
    v[i + 3u] = a1 - b1;
  }
#pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    float a = v[i];
    float b = v[i + 4u];
    v[i] = a + b;
    v[i + 4u] = a - b;
  }
#pragma unroll
  for (uint bit = 0u; bit < 5u; ++bit) {
    uint mask = 1u << bit;
    bool hi = (lane & mask) != 0u;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      float other = simd_shuffle_xor(v[i], ushort(mask));
      v[i] = hi ? (other - v[i]) : (v[i] + other);
    }
  }
  const uint base = tid * 8u;
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    buf[base + i] = v[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <typename X, typename S, typename Y>
inline void ggml_fwht1024_post_signs(
    const device X* x,
    const device S* signs,
    device Y* y,
    threadgroup float* buf,
    uint width,
    uint2 tg_pos,
    uint tid,
    uint lane) {
  const uint blk_id = tg_pos.x;
  const uint token = tg_pos.y;
  const device X* src = x + ulong(token) * width + blk_id * 1024u;
  float v[8];
  const uint base = tid * 8u;
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    v[i] = float(src[base + i]);
  }
  fwht1024_block_in_tg(v, buf, tid, lane);

  const device S* sgn = signs + blk_id * 1024u;
  device Y* dst = y + ulong(token) * width + blk_id * 1024u;
  constexpr float inv_sqrt = 0.03125f;
#pragma unroll
  for (uint p = 0u; p < 2u; ++p) {
    uint idx = tid + p * 128u;
    float a0 = buf[idx];
    float a1 = buf[idx + 256u];
    float a2 = buf[idx + 512u];
    float a3 = buf[idx + 768u];
    float b0 = a0 + a1;
    float b1 = a0 - a1;
    float b2 = a2 + a3;
    float b3 = a2 - a3;
    dst[idx] = Y((b0 + b2) * inv_sqrt * float(sgn[idx]));
    dst[idx + 256u] = Y((b1 + b3) * inv_sqrt * float(sgn[idx + 256u]));
    dst[idx + 512u] = Y((b0 - b2) * inv_sqrt * float(sgn[idx + 512u]));
    dst[idx + 768u] = Y((b1 - b3) * inv_sqrt * float(sgn[idx + 768u]));
  }
}

template <typename X, typename S, typename Y>
inline void ggml_swiglu_fwht1024_post_signs(
    const device X* gate_up,
    const device S* signs,
    device Y* y,
    threadgroup float* buf,
    uint inner_width,
    uint2 tg_pos,
    uint tid,
    uint lane) {
  const uint blk_id = tg_pos.x;
  const uint token = tg_pos.y;
  const ulong row_base = ulong(token) * (2ul * inner_width) + blk_id * 1024u;
  const device X* gp = gate_up + row_base;
  const device X* up = gate_up + row_base + inner_width;
  float v[8];
  const uint base = tid * 8u;
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    float g = float(gp[base + i]);
    float u = float(up[base + i]);
    v[i] = (g / (1.0f + exp(-g))) * u;
  }
  fwht1024_block_in_tg(v, buf, tid, lane);

  const device S* sgn = signs + blk_id * 1024u;
  device Y* dst = y + ulong(token) * inner_width + blk_id * 1024u;
  constexpr float inv_sqrt = 0.03125f;
#pragma unroll
  for (uint p = 0u; p < 2u; ++p) {
    uint idx = tid + p * 128u;
    float a0 = buf[idx];
    float a1 = buf[idx + 256u];
    float a2 = buf[idx + 512u];
    float a3 = buf[idx + 768u];
    float b0 = a0 + a1;
    float b1 = a0 - a1;
    float b2 = a2 + a3;
    float b3 = a2 - a3;
    dst[idx] = Y((b0 + b2) * inv_sqrt * float(sgn[idx]));
    dst[idx + 256u] = Y((b1 + b3) * inv_sqrt * float(sgn[idx + 256u]));
    dst[idx + 512u] = Y((b0 - b2) * inv_sqrt * float(sgn[idx + 512u]));
    dst[idx + 768u] = Y((b1 - b3) * inv_sqrt * float(sgn[idx + 768u]));
  }
}

template <typename X, typename S, typename Y>
inline void ggml_sigmoid_gate_fwht1024_post_signs(
    const device X* x,
    const device X* gate,
    const device S* signs,
    device Y* y,
    threadgroup float* buf,
    uint width,
    uint2 tg_pos,
    uint tid,
    uint lane) {
  const uint blk_id = tg_pos.x;
  const uint token = tg_pos.y;
  const ulong off = ulong(token) * width + blk_id * 1024u;
  const device X* xp = x + off;
  const device X* gp = gate + off;
  float v[8];
  const uint base = tid * 8u;
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    float g = float(gp[base + i]);
    v[i] = float(xp[base + i]) / (1.0f + exp(-g));
  }
  fwht1024_block_in_tg(v, buf, tid, lane);

  const device S* sgn = signs + blk_id * 1024u;
  device Y* dst = y + off;
  constexpr float inv_sqrt = 0.03125f;
#pragma unroll
  for (uint p = 0u; p < 2u; ++p) {
    uint idx = tid + p * 128u;
    float a0 = buf[idx];
    float a1 = buf[idx + 256u];
    float a2 = buf[idx + 512u];
    float a3 = buf[idx + 768u];
    float b0 = a0 + a1;
    float b1 = a0 - a1;
    float b2 = a2 + a3;
    float b3 = a2 - a3;
    dst[idx] = Y((b0 + b2) * inv_sqrt * float(sgn[idx]));
    dst[idx + 256u] = Y((b1 + b3) * inv_sqrt * float(sgn[idx + 256u]));
    dst[idx + 512u] = Y((b0 - b2) * inv_sqrt * float(sgn[idx + 512u]));
    dst[idx + 768u] = Y((b1 - b3) * inv_sqrt * float(sgn[idx + 768u]));
  }
}

template <typename X, typename W, typename S, typename Y>
inline void ggml_rmsnorm128_silu_fwht1024_post_signs(
    const device X* x,
    const device X* gate,
    const device W* weight,
    const device S* signs,
    device Y* y,
    threadgroup float* buf,
    uint width,
    float eps,
    uint2 tg_pos,
    uint tid,
    uint lane) {
  const uint blk_id = tg_pos.x;
  const uint token = tg_pos.y;
  const ulong off = ulong(token) * width + blk_id * 1024u;
  const device X* xp = x + off;
  const device X* gp = gate + off;
  const uint base = tid * 8u;
  const uint head_col = base & 127u;
  float v[8];
  float sum_sq = 0.0f;
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    float val = float(xp[base + i]);
    v[i] = val;
    sum_sq += val * val;
  }
  sum_sq += simd_shuffle_xor(sum_sq, 8u);
  sum_sq += simd_shuffle_xor(sum_sq, 4u);
  sum_sq += simd_shuffle_xor(sum_sq, 2u);
  sum_sq += simd_shuffle_xor(sum_sq, 1u);
  float inv_rms = rsqrt(sum_sq * 0.0078125f + eps);
#pragma unroll
  for (uint i = 0u; i < 8u; ++i) {
    float g = float(gp[base + i]);
    float silu_g = g / (1.0f + exp(-g));
    v[i] = v[i] * inv_rms * float(weight[head_col + i]) * silu_g;
  }
  fwht1024_block_in_tg(v, buf, tid, lane);

  const device S* sgn = signs + blk_id * 1024u;
  device Y* dst = y + off;
  constexpr float inv_sqrt = 0.03125f;
#pragma unroll
  for (uint p = 0u; p < 2u; ++p) {
    uint idx = tid + p * 128u;
    float a0 = buf[idx];
    float a1 = buf[idx + 256u];
    float a2 = buf[idx + 512u];
    float a3 = buf[idx + 768u];
    float b0 = a0 + a1;
    float b1 = a0 - a1;
    float b2 = a2 + a3;
    float b3 = a2 - a3;
    dst[idx] = Y((b0 + b2) * inv_sqrt * float(sgn[idx]));
    dst[idx + 256u] = Y((b1 + b3) * inv_sqrt * float(sgn[idx + 256u]));
    dst[idx + 512u] = Y((b0 - b2) * inv_sqrt * float(sgn[idx + 512u]));
    dst[idx + 768u] = Y((b1 - b3) * inv_sqrt * float(sgn[idx + 768u]));
  }
}

template <bool EMIT_NORMED, typename X, typename W, typename S, typename Y>
inline void ggml_rmsnorm_fwht1024_post_signs(
    const device X* x,
    const device W* weight,
    const device S* signs,
    device Y* rot_out,
    device Y* norm_out,
    threadgroup float* sg_sums,
    threadgroup float* buf,
    uint width,
    float eps,
    uint token,
    uint tid,
    uint sg,
    uint lane) {
  const device X* src = x + ulong(token) * width;
  float sum_sq = 0.0f;
  for (uint i = tid; i < width; i += 128u) {
    float val = float(src[i]);
    sum_sq += val * val;
  }
  sum_sq = simd_sum(sum_sq);
  if (lane == 0u) {
    sg_sums[sg] = sum_sq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total_sq = sg_sums[0] + sg_sums[1] + sg_sums[2] + sg_sums[3];
  float inv_rms = rsqrt(total_sq / float(width) + eps);

  constexpr float inv_sqrt = 0.03125f;
  const uint n_blocks = width >> 10;
  for (uint blk_id = 0u; blk_id < n_blocks; ++blk_id) {
    const uint blk_off = blk_id * 1024u;
    const uint base = tid * 8u;
    float v[8];
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
      uint col = blk_off + base + i;
      float normed = float(src[col]) * inv_rms * float(weight[col]);
      v[i] = normed;
      if constexpr (EMIT_NORMED) {
        norm_out[ulong(token) * width + col] = Y(normed);
      }
    }
    fwht1024_block_in_tg(v, buf, tid, lane);
    const device S* sgn = signs + blk_off;
    device Y* dst = rot_out + ulong(token) * width + blk_off;
#pragma unroll
    for (uint p = 0u; p < 2u; ++p) {
      uint idx = tid + p * 128u;
      float a0 = buf[idx];
      float a1 = buf[idx + 256u];
      float a2 = buf[idx + 512u];
      float a3 = buf[idx + 768u];
      float b0 = a0 + a1;
      float b1 = a0 - a1;
      float b2 = a2 + a3;
      float b3 = a2 - a3;
      dst[idx] = Y((b0 + b2) * inv_sqrt * float(sgn[idx]));
      dst[idx + 256u] = Y((b1 + b3) * inv_sqrt * float(sgn[idx + 256u]));
      dst[idx + 512u] = Y((b0 - b2) * inv_sqrt * float(sgn[idx + 512u]));
      dst[idx + 768u] = Y((b1 - b3) * inv_sqrt * float(sgn[idx + 768u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

}
