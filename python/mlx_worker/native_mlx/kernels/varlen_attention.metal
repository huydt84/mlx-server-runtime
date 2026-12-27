#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

namespace mlx_air {

inline uint varlen_fa_row(uint lane) {
  return ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
}

inline uint varlen_fa_col(uint lane) {
  return ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
}

template <typename T>
inline thread vec<T, 2>& varlen_fa_share(thread simdgroup_matrix<T, 8, 8>& m) {
  return reinterpret_cast<thread vec<T, 2>&>(m.thread_elements());
}

inline float varlen_fa_row_max(float v) {
  v = max(v, simd_shuffle_xor(v, 1u));
  v = max(v, simd_shuffle_xor(v, 8u));
  return v;
}

inline float varlen_fa_row_sum(float v) {
  v += simd_shuffle_xor(v, 1u);
  v += simd_shuffle_xor(v, 8u);
  return v;
}

template <
    typename T,
    typename MmaT,
    int QUERY_HEADS,
    int KV_HEADS,
    int HEAD_DIM,
    int Q_GROUPS,
    int BK,
    bool CAUSAL>
inline void varlen_flash_attention_hsd(
    const device T* queries,
    const device T* keys,
    const device T* values,
    const device int* q_blocks,
    float scale,
    uint total_tokens,
    device T* out,
    threadgroup MmaT* k_tile,
    threadgroup MmaT* v_tile,
    uint2 group,
    uint sg,
    uint lane,
    uint tid) {
  constexpr uint GQA = uint(QUERY_HEADS) / uint(KV_HEADS);
  constexpr uint THREADS = uint(Q_GROUPS) * 32u;
  constexpr uint D_BLOCKS = uint(HEAD_DIM) / 8u;
  constexpr uint D4_COUNT = uint(HEAD_DIM) / 4u;
  constexpr uint K_BLOCKS = uint(BK) / 8u;
  constexpr uint K_STRIDE = uint(BK) + 8u;
  constexpr uint V_STRIDE = uint(HEAD_DIM) + 8u;
  constexpr float LOG2E = 1.4426950408889634f;

  const uint blk = group.x;
  const uint q_head = group.y;
  const uint kv_head = q_head / GQA;

  const uint tok_start = uint(q_blocks[blk * 4u + 0u]);
  const uint q_count = uint(q_blocks[blk * 4u + 1u]);
  const uint seq_start = uint(q_blocks[blk * 4u + 2u]);
  const uint seq_end = uint(q_blocks[blk * 4u + 3u]);

  const uint br = varlen_fa_row(lane);
  const uint bc = varlen_fa_col(lane);
  const uint local_q = sg * 8u + br;
  const bool q_valid = local_q < q_count;
  const uint q_idx = tok_start + min(local_q, q_count - 1u);
  const float scale_log2 = scale * LOG2E;

  const ulong q_head_base = ulong(q_head) * total_tokens * uint(HEAD_DIM);
  const ulong kv_head_base = ulong(kv_head) * total_tokens * uint(HEAD_DIM);
  const device T* q_ptr = queries + q_head_base + ulong(q_idx) * uint(HEAD_DIM);

  simdgroup_matrix<MmaT, 8, 8> q_frag[D_BLOCKS];
  simdgroup_matrix<float, 8, 8> o_frag[D_BLOCKS];
#pragma unroll
  for (uint d = 0u; d < D_BLOCKS; d++) {
    const uint q_col = d * 8u + bc;
    const vec<T, 2> q2 = *reinterpret_cast<const device vec<T, 2>*>(q_ptr + q_col);
    varlen_fa_share(q_frag[d]) = vec<MmaT, 2>(q2);
    o_frag[d] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  float m_val = -INFINITY;
  float l_val = 0.0f;

  const uint k_end_limit = CAUSAL ? min(seq_end, tok_start + q_count) : seq_end;

  for (uint k0 = seq_start; k0 < k_end_limit; k0 += uint(BK)) {
    const uint k_tile_len = min(uint(BK), k_end_limit - k0);

    for (uint elem = tid; elem < uint(BK) * D4_COUNT; elem += THREADS) {
      const uint k_local = elem / D4_COUNT;
      const uint d4 = (elem % D4_COUNT) * 4u;
      vec<MmaT, 4> kv_k = vec<MmaT, 4>(MmaT(0.0f));
      vec<MmaT, 4> kv_v = vec<MmaT, 4>(MmaT(0.0f));
      if (k_local < k_tile_len) {
        const ulong base = kv_head_base + ulong(k0 + k_local) * uint(HEAD_DIM) + d4;
        kv_k = vec<MmaT, 4>(*reinterpret_cast<const device vec<T, 4>*>(keys + base));
        kv_v = vec<MmaT, 4>(*reinterpret_cast<const device vec<T, 4>*>(values + base));
      }
      k_tile[(d4 + 0u) * K_STRIDE + k_local] = kv_k.x;
      k_tile[(d4 + 1u) * K_STRIDE + k_local] = kv_k.y;
      k_tile[(d4 + 2u) * K_STRIDE + k_local] = kv_k.z;
      k_tile[(d4 + 3u) * K_STRIDE + k_local] = kv_k.w;
      *reinterpret_cast<threadgroup vec<MmaT, 4>*>(
          v_tile + k_local * V_STRIDE + d4) = kv_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> s_frag[K_BLOCKS];
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      s_frag[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      const uint d_row = d * 8u + br;
#pragma unroll
      for (uint kb = 0u; kb < K_BLOCKS; kb++) {
        simdgroup_matrix<MmaT, 8, 8> k_frag;
        varlen_fa_share(k_frag) = *reinterpret_cast<threadgroup const vec<MmaT, 2>*>(
            k_tile + d_row * K_STRIDE + kb * 8u + bc);
        simdgroup_multiply_accumulate(s_frag[kb], q_frag[d], k_frag, s_frag[kb]);
      }
    }

    const bool full_valid_tile = (!CAUSAL) && (k_tile_len == uint(BK));
    float m_tile = -INFINITY;
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      float2 sv = varlen_fa_share(s_frag[kb]) * scale_log2;
      if (!full_valid_tile) {
        const uint k_col0 = kb * 8u + bc;
        const uint k_col1 = k_col0 + 1u;
        bool v0 = k_col0 < k_tile_len;
        bool v1 = k_col1 < k_tile_len;
        if constexpr (CAUSAL) {
          v0 = v0 && ((k0 + k_col0) <= q_idx);
          v1 = v1 && ((k0 + k_col1) <= q_idx);
        }
        sv.x = v0 ? sv.x : -INFINITY;
        sv.y = v1 ? sv.y : -INFINITY;
      }
      varlen_fa_share(s_frag[kb]) = sv;
      m_tile = max(m_tile, max(sv.x, sv.y));
    }
    m_tile = varlen_fa_row_max(m_tile);

    const float m_new = max(m_val, m_tile);
    const float alpha =
        (m_val == -INFINITY || m_new == m_val) ? 1.0f : fast::exp2(m_val - m_new);
    l_val *= alpha;
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      varlen_fa_share(o_frag[d]) *= alpha;
    }

    simdgroup_matrix<MmaT, 8, 8> p_frag[K_BLOCKS];
    float l_tile = 0.0f;
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      float2 sv = varlen_fa_share(s_frag[kb]);
      float p0 = full_valid_tile ? fast::exp2(sv.x - m_new)
                                 : (sv.x > -INFINITY ? fast::exp2(sv.x - m_new) : 0.0f);
      float p1 = full_valid_tile ? fast::exp2(sv.y - m_new)
                                 : (sv.y > -INFINITY ? fast::exp2(sv.y - m_new) : 0.0f);
      l_tile += p0 + p1;
      varlen_fa_share(p_frag[kb]) = vec<MmaT, 2>(MmaT(p0), MmaT(p1));
    }
    l_val += varlen_fa_row_sum(l_tile);
    m_val = m_new;

#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      const uint k_row = kb * 8u + br;
#pragma unroll
      for (uint d = 0u; d < D_BLOCKS; d++) {
        simdgroup_matrix<MmaT, 8, 8> v_frag;
        varlen_fa_share(v_frag) = *reinterpret_cast<threadgroup const vec<MmaT, 2>*>(
            v_tile + k_row * V_STRIDE + d * 8u + bc);
        simdgroup_multiply_accumulate(o_frag[d], p_frag[kb], v_frag, o_frag[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (q_valid) {
    const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
    device T* o_ptr =
        out + (ulong(q_idx) * uint(QUERY_HEADS) + q_head) * uint(HEAD_DIM);
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      float2 ov = varlen_fa_share(o_frag[d]) * inv_l;
      uint col = d * 8u + bc;
      o_ptr[col] = T(ov.x);
      o_ptr[col + 1u] = T(ov.y);
    }
  }
}

template <typename T, typename MmaT, int HEAD_DIM, int Q_GROUPS, int BK>
inline void sam_relpos_flash_attention(
    const device T* queries,
    const device T* keys,
    const device T* values,
    const device T* rel_h,
    const device T* rel_w,
    float scale,
    uint seq_len,
    uint height,
    uint width,
    device T* out,
    threadgroup MmaT* k_tile,
    threadgroup MmaT* v_tile,
    uint2 group,
    uint sg,
    uint lane,
    uint tid) {
  constexpr uint THREADS = uint(Q_GROUPS) * 32u;
  constexpr uint D_BLOCKS = uint(HEAD_DIM) / 8u;
  constexpr uint D4_COUNT = uint(HEAD_DIM) / 4u;
  constexpr uint K_BLOCKS = uint(BK) / 8u;
  constexpr uint K_STRIDE = uint(BK) + 8u;
  constexpr uint V_STRIDE = uint(HEAD_DIM) + 8u;
  constexpr float LOG2E = 1.4426950408889634f;

  const uint q_blk = group.x;
  const uint bh = group.y;
  const uint q_start = q_blk * uint(Q_GROUPS) * 8u;
  const uint br = varlen_fa_row(lane);
  const uint bc = varlen_fa_col(lane);
  const uint q_idx_raw = q_start + sg * 8u + br;
  const bool q_valid = q_idx_raw < seq_len;
  const uint q_idx = min(q_idx_raw, seq_len - 1u);
  const float scale_log2 = scale * LOG2E;

  const ulong bh_kv_base = ulong(bh) * seq_len * uint(HEAD_DIM);
  const ulong rh_row_base = (ulong(bh) * seq_len + q_idx) * height;
  const ulong rw_row_base = (ulong(bh) * seq_len + q_idx) * width;
  const device T* q_ptr = queries + bh_kv_base + ulong(q_idx) * uint(HEAD_DIM);

  simdgroup_matrix<MmaT, 8, 8> q_frag[D_BLOCKS];
  simdgroup_matrix<float, 8, 8> o_frag[D_BLOCKS];
#pragma unroll
  for (uint d = 0u; d < D_BLOCKS; d++) {
    const uint q_col = d * 8u + bc;
    const vec<T, 2> q2 = *reinterpret_cast<const device vec<T, 2>*>(q_ptr + q_col);
    varlen_fa_share(q_frag[d]) = vec<MmaT, 2>(q2);
    o_frag[d] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  float m_val = -INFINITY;
  float l_val = 0.0f;

  for (uint k0 = 0u; k0 < seq_len; k0 += uint(BK)) {
    const uint k_tile_len = min(uint(BK), seq_len - k0);

    for (uint elem = tid; elem < uint(BK) * D4_COUNT; elem += THREADS) {
      const uint k_local = elem / D4_COUNT;
      const uint d4 = (elem % D4_COUNT) * 4u;
      vec<MmaT, 4> kv_k = vec<MmaT, 4>(MmaT(0.0f));
      vec<MmaT, 4> kv_v = vec<MmaT, 4>(MmaT(0.0f));
      if (k_local < k_tile_len) {
        const ulong base = bh_kv_base + ulong(k0 + k_local) * uint(HEAD_DIM) + d4;
        kv_k = vec<MmaT, 4>(*reinterpret_cast<const device vec<T, 4>*>(keys + base));
        kv_v = vec<MmaT, 4>(*reinterpret_cast<const device vec<T, 4>*>(values + base));
      }
      k_tile[(d4 + 0u) * K_STRIDE + k_local] = kv_k.x;
      k_tile[(d4 + 1u) * K_STRIDE + k_local] = kv_k.y;
      k_tile[(d4 + 2u) * K_STRIDE + k_local] = kv_k.z;
      k_tile[(d4 + 3u) * K_STRIDE + k_local] = kv_k.w;
      *reinterpret_cast<threadgroup vec<MmaT, 4>*>(
          v_tile + k_local * V_STRIDE + d4) = kv_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> s_frag[K_BLOCKS];
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      s_frag[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      const uint d_row = d * 8u + br;
#pragma unroll
      for (uint kb = 0u; kb < K_BLOCKS; kb++) {
        simdgroup_matrix<MmaT, 8, 8> k_frag;
        varlen_fa_share(k_frag) = *reinterpret_cast<threadgroup const vec<MmaT, 2>*>(
            k_tile + d_row * K_STRIDE + kb * 8u + bc);
        simdgroup_multiply_accumulate(s_frag[kb], q_frag[d], k_frag, s_frag[kb]);
      }
    }

    float m_tile = -INFINITY;
    const bool single_row_tile = (k0 / width) == ((k0 + k_tile_len - 1u) / width);
    if (single_row_tile) {
      const uint ky = k0 / width;
      const uint kx_base = k0 - ky * width;
      const float bias_h = float(rel_h[rh_row_base + ky]) * LOG2E;
#pragma unroll
      for (uint kb = 0u; kb < K_BLOCKS; kb++) {
        float2 sv = varlen_fa_share(s_frag[kb]) * scale_log2;
        const uint k_col0 = kb * 8u + bc;
        if (k_col0 + 1u < k_tile_len) {
          const vec<T, 2> rw2 =
              *reinterpret_cast<const device vec<T, 2>*>(rw_row_base + rel_w + kx_base + k_col0);
          sv.x += bias_h + float(rw2.x) * LOG2E;
          sv.y += bias_h + float(rw2.y) * LOG2E;
        } else {
          if (k_col0 < k_tile_len) {
            sv.x += bias_h + float(rel_w[rw_row_base + kx_base + k_col0]) * LOG2E;
          } else {
            sv.x = -INFINITY;
          }
          if (k_col0 + 1u < k_tile_len) {
            sv.y += bias_h + float(rel_w[rw_row_base + kx_base + k_col0 + 1u]) * LOG2E;
          } else {
            sv.y = -INFINITY;
          }
        }
        varlen_fa_share(s_frag[kb]) = sv;
        m_tile = max(m_tile, max(sv.x, sv.y));
      }
    } else {
#pragma unroll
      for (uint kb = 0u; kb < K_BLOCKS; kb++) {
        float2 sv = varlen_fa_share(s_frag[kb]) * scale_log2;
        const uint k_col0 = kb * 8u + bc;
        const uint k_col1 = k_col0 + 1u;
        if (k_col0 < k_tile_len) {
          const uint k_pos0 = k0 + k_col0;
          const uint ky0 = k_pos0 / width;
          const uint kx0 = k_pos0 - ky0 * width;
          const float bias0 = float(rel_h[rh_row_base + ky0]) + float(rel_w[rw_row_base + kx0]);
          sv.x += bias0 * LOG2E;
        } else {
          sv.x = -INFINITY;
        }
        if (k_col1 < k_tile_len) {
          const uint k_pos1 = k0 + k_col1;
          const uint ky1 = k_pos1 / width;
          const uint kx1 = k_pos1 - ky1 * width;
          const float bias1 = float(rel_h[rh_row_base + ky1]) + float(rel_w[rw_row_base + kx1]);
          sv.y += bias1 * LOG2E;
        } else {
          sv.y = -INFINITY;
        }
        varlen_fa_share(s_frag[kb]) = sv;
        m_tile = max(m_tile, max(sv.x, sv.y));
      }
    }
    m_tile = varlen_fa_row_max(m_tile);

    const float m_new = max(m_val, m_tile);
    const float alpha =
        (m_val == -INFINITY || m_new == m_val) ? 1.0f : precise::exp2(m_val - m_new);
    l_val *= alpha;
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      varlen_fa_share(o_frag[d]) *= alpha;
    }

    simdgroup_matrix<MmaT, 8, 8> p_frag[K_BLOCKS];
    float l_tile = 0.0f;
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      float2 sv = varlen_fa_share(s_frag[kb]);
      float p0 = sv.x > -INFINITY ? precise::exp2(sv.x - m_new) : 0.0f;
      float p1 = sv.y > -INFINITY ? precise::exp2(sv.y - m_new) : 0.0f;
      l_tile += p0 + p1;
      varlen_fa_share(p_frag[kb]) = vec<MmaT, 2>(MmaT(p0), MmaT(p1));
    }
    l_val += varlen_fa_row_sum(l_tile);
    m_val = m_new;

#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      const uint k_row = kb * 8u + br;
#pragma unroll
      for (uint d = 0u; d < D_BLOCKS; d++) {
        simdgroup_matrix<MmaT, 8, 8> v_frag;
        varlen_fa_share(v_frag) = *reinterpret_cast<threadgroup const vec<MmaT, 2>*>(
            v_tile + k_row * V_STRIDE + d * 8u + bc);
        simdgroup_multiply_accumulate(o_frag[d], p_frag[kb], v_frag, o_frag[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (q_valid) {
    const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
    device T* o_ptr = out + bh_kv_base + ulong(q_idx) * uint(HEAD_DIM);
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      float2 ov = varlen_fa_share(o_frag[d]) * inv_l;
      uint col = d * 8u + bc;
      o_ptr[col] = T(ov.x);
      o_ptr[col + 1u] = T(ov.y);
    }
  }
}

}
