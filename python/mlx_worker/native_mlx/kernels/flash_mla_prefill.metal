#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#include "online_softmax.metal"
#include "simdgroup_tiles.metal"

using namespace metal;

namespace mlx_air {

/// Computes unabsorbed MLA prefill attention without materializing scores.
///
/// ``q_nope`` and ``k_nope`` carry per-head content projections while ``k_pe``
/// is shared across all heads, avoiding a broadcast copy. Each threadgroup
/// serves ``BQ`` query rows across ``SIMDGROUPS`` simdgroups, keeps ``q_nope``
/// in threadgroup memory and ``q_pe`` in registers, stages ``k_nope`` and
/// ``values`` in threadgroup memory with 16-byte loads, and reduces online
/// softmax inside each simdgroup via lane shuffles.
template <
    typename Mma,
    typename T,
    typename Out,
    int NOPE_DIM,
    int ROPE_DIM,
    int VAL_DIM,
    int BQ,
    int BK,
    int SIMDGROUPS,
    int CAUSAL,
    int PAD,
    typename CacheLengths,
    typename KeyLimits>
inline void flash_mla_prefill_attention(
    const device T* q_nope,
    const device T* q_pe,
    const device T* k_nope,
    const device T* k_pe,
    const device T* values,
    CacheLengths cache_lengths,
    KeyLimits key_limits,
    int num_heads,
    int q_len,
    int k_len,
    float scale,
    device Out* out,
    device float* lse,
    threadgroup Mma* qn_smem,
    threadgroup Mma* kv_smem,
    uint3 group,
    uint simd,
    uint lane,
    uint tid) {
  constexpr int THREADS = SIMDGROUPS * 32;
  constexpr int Q_TILES_NOPE = NOPE_DIM / MMA_TILE;
  constexpr int Q_TILES_ROPE = ROPE_DIM / MMA_TILE;
  constexpr int V_TILES = VAL_DIM / MMA_TILE;
  constexpr int K_TILES = BK / MMA_TILE;
  constexpr int QN_STRIDE = NOPE_DIM + PAD;
  constexpr int KN_STRIDE = NOPE_DIM + PAD;
  constexpr int V_STRIDE = VAL_DIM + PAD;

  int q_block = int(group.x) * BQ;
  int head = int(group.y);
  int batch = int(group.z);

  int tile_row = mma_tile_row(lane);
  int tile_col = mma_tile_col(lane);
  int q_sg_base = q_block + int(simd) * MMA_TILE;
  int q_row = q_sg_base + tile_row;
  bool q_valid = q_row < q_len;
  int cache_len = cache_lengths[batch];
  int row_key_limit = min(k_len, max(0, key_limits[batch]));

  size_t qn_head_base = (size_t(batch) * num_heads + head) * q_len * NOPE_DIM;
  size_t qp_head_base = (size_t(batch) * num_heads + head) * q_len * ROPE_DIM;

  for (int idx = int(tid); idx < BQ * (NOPE_DIM / 8); idx += THREADS) {
    int ql = idx / (NOPE_DIM / 8);
    int d8 = (idx % (NOPE_DIM / 8)) * 8;
    int qi = q_block + ql;
    threadgroup uint4* dst =
        reinterpret_cast<threadgroup uint4*>(qn_smem + ql * QN_STRIDE + d8);
    *dst = (qi < q_len)
        ? *reinterpret_cast<const device uint4*>(
              q_nope + qn_head_base + size_t(qi) * NOPE_DIM + d8)
        : uint4(0u);
  }

  simdgroup_matrix<Mma, 8, 8> qp[Q_TILES_ROPE];
  size_t qp_row_off =
      qp_head_base + size_t(min(q_row, q_len - 1)) * ROPE_DIM + tile_col;
#pragma unroll
  for (int d = 0; d < Q_TILES_ROPE; d++) {
    if (q_valid) {
      vec<T, 2> pair =
          *reinterpret_cast<const device vec<T, 2>*>(q_pe + qp_row_off + d * 8);
      mma_tile_share(qp[d]) =
          vec<Mma, 2>(static_cast<Mma>(pair.x), static_cast<Mma>(pair.y));
    } else {
      mma_tile_share(qp[d]) = vec<Mma, 2>(static_cast<Mma>(0.0f));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup Mma* q_sg = qn_smem + int(simd) * MMA_TILE * QN_STRIDE;

  simdgroup_matrix<float, 8, 8> acc[V_TILES];
#pragma unroll
  for (int v = 0; v < V_TILES; v++) {
    acc[v] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  float row_max = -INFINITY;
  float row_sum = 0.0f;

  int max_q_in_block = min(q_block + BQ - 1, q_len - 1);
  int k_limit = CAUSAL
      ? min(row_key_limit, max(0, cache_len + max_q_in_block + 1))
      : row_key_limit;
  int causal_q_pos = cache_len + q_row;

  size_t kn_head_base = (size_t(batch) * num_heads + head) * k_len * NOPE_DIM;
  size_t kp_batch_base = size_t(batch) * k_len * ROPE_DIM;
  size_t v_head_base = (size_t(batch) * num_heads + head) * k_len * VAL_DIM;

  for (int k_start = 0; k_start < k_limit; k_start += BK) {
    for (int idx = int(tid); idx < BK * (NOPE_DIM / 8); idx += THREADS) {
      int kl = idx / (NOPE_DIM / 8);
      int d8 = (idx % (NOPE_DIM / 8)) * 8;
      int ki = k_start + kl;
      threadgroup uint4* dst =
          reinterpret_cast<threadgroup uint4*>(kv_smem + kl * KN_STRIDE + d8);
      *dst = (ki < k_limit)
          ? *reinterpret_cast<const device uint4*>(
                k_nope + kn_head_base + size_t(ki) * NOPE_DIM + d8)
          : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> score[K_TILES];
#pragma unroll
    for (int kt = 0; kt < K_TILES; kt++) {
      score[kt] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (int d = 0; d < Q_TILES_NOPE; d++) {
      simdgroup_matrix<Mma, 8, 8> q_tile;
      simdgroup_load(q_tile, q_sg + d * MMA_TILE, QN_STRIDE);
#pragma unroll
      for (int kt = 0; kt < K_TILES; kt++) {
        simdgroup_matrix<Mma, 8, 8> kt_tile;
        simdgroup_load(
            kt_tile,
            kv_smem + kt * MMA_TILE * KN_STRIDE + d * MMA_TILE,
            KN_STRIDE,
            ulong2(0),
            true);
        simdgroup_multiply_accumulate(score[kt], q_tile, kt_tile, score[kt]);
      }
    }

    if (k_start + BK <= k_limit) {
      const device T* kp_blk = k_pe + kp_batch_base + size_t(k_start) * ROPE_DIM;
#pragma unroll
      for (int d = 0; d < Q_TILES_ROPE; d++) {
#pragma unroll
        for (int kt = 0; kt < K_TILES; kt++) {
          simdgroup_matrix<Mma, 8, 8> kt_tile;
          simdgroup_load(
              kt_tile,
              kp_blk + kt * MMA_TILE * ROPE_DIM + d * MMA_TILE,
              ROPE_DIM,
              ulong2(0),
              true);
          simdgroup_multiply_accumulate(score[kt], qp[d], kt_tile, score[kt]);
        }
      }
    } else {
#pragma unroll
      for (int kt = 0; kt < K_TILES; kt++) {
        int k0 = k_start + kt * MMA_TILE + tile_col;
        int k1 = k0 + 1;
#pragma unroll
        for (int d = 0; d < Q_TILES_ROPE; d++) {
          int d_row = d * MMA_TILE + tile_row;
          simdgroup_matrix<Mma, 8, 8> kt_tile;
          Mma a0 = (k0 < k_limit)
              ? static_cast<Mma>(k_pe[kp_batch_base + size_t(k0) * ROPE_DIM + d_row])
              : static_cast<Mma>(0.0f);
          Mma a1 = (k1 < k_limit)
              ? static_cast<Mma>(k_pe[kp_batch_base + size_t(k1) * ROPE_DIM + d_row])
              : static_cast<Mma>(0.0f);
          mma_tile_share(kt_tile) = vec<Mma, 2>(a0, a1);
          simdgroup_multiply_accumulate(score[kt], qp[d], kt_tile, score[kt]);
        }
      }
    }

    bool need_mask = (k_start + BK > k_limit) ||
        (CAUSAL && (k_start + BK - 1 > cache_len + q_sg_base));
    float block_max = -INFINITY;
#pragma unroll
    for (int kt = 0; kt < K_TILES; kt++) {
      vec<float, 2> s = mma_tile_share(score[kt]) * scale;
      if (need_mask) {
        int k0 = k_start + kt * MMA_TILE + tile_col;
        int k1 = k0 + 1;
        bool v0 = k0 < k_limit && (!CAUSAL || k0 <= causal_q_pos);
        bool v1 = k1 < k_limit && (!CAUSAL || k1 <= causal_q_pos);
        s.x = v0 ? s.x : -INFINITY;
        s.y = v1 ? s.y : -INFINITY;
      }
      mma_tile_share(score[kt]) = s;
      block_max = max(block_max, max(s.x, s.y));
    }
    block_max = max(block_max, simd_shuffle_xor(block_max, 1));
    block_max = max(block_max, simd_shuffle_xor(block_max, 8));

    float new_max = max(row_max, block_max);
    float rescale = online_softmax_rescale(row_max, new_max);
    row_max = new_max;
    row_sum *= rescale;
#pragma unroll
    for (int v = 0; v < V_TILES; v++) {
      mma_tile_share(acc[v]) *= rescale;
    }

    simdgroup_matrix<Mma, 8, 8> p_tile[K_TILES];
    float local_sum = 0.0f;
#pragma unroll
    for (int kt = 0; kt < K_TILES; kt++) {
      vec<float, 2> s = mma_tile_share(score[kt]);
      float p0 = (s.x == -INFINITY) ? 0.0f : fast::exp(s.x - new_max);
      float p1 = (s.y == -INFINITY) ? 0.0f : fast::exp(s.y - new_max);
      local_sum += p0 + p1;
      mma_tile_share(p_tile[kt]) =
          vec<Mma, 2>(static_cast<Mma>(p0), static_cast<Mma>(p1));
    }
    local_sum += simd_shuffle_xor(local_sum, 1);
    local_sum += simd_shuffle_xor(local_sum, 8);
    row_sum += local_sum;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int idx = int(tid); idx < BK * (VAL_DIM / 8); idx += THREADS) {
      int kl = idx / (VAL_DIM / 8);
      int d8 = (idx % (VAL_DIM / 8)) * 8;
      int ki = k_start + kl;
      threadgroup uint4* dst =
          reinterpret_cast<threadgroup uint4*>(kv_smem + kl * V_STRIDE + d8);
      *dst = (ki < k_limit)
          ? *reinterpret_cast<const device uint4*>(
                values + v_head_base + size_t(ki) * VAL_DIM + d8)
          : uint4(0u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
    for (int kt = 0; kt < K_TILES; kt++) {
#pragma unroll
      for (int v = 0; v < V_TILES; v++) {
        simdgroup_matrix<Mma, 8, 8> v_tile;
        simdgroup_load(
            v_tile, kv_smem + kt * MMA_TILE * V_STRIDE + v * MMA_TILE, V_STRIDE);
        simdgroup_multiply_accumulate(acc[v], p_tile[kt], v_tile, acc[v]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (q_valid) {
    float inv_sum = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
    size_t out_off =
        ((size_t(batch) * num_heads + head) * q_len + q_row) * VAL_DIM + tile_col;
#pragma unroll
    for (int v = 0; v < V_TILES; v++) {
      vec<float, 2> val = mma_tile_share(acc[v]) * inv_sum;
      out[out_off + v * MMA_TILE] = static_cast<Out>(val.x);
      out[out_off + v * MMA_TILE + 1] = static_cast<Out>(val.y);
    }
    if (tile_col == 0) {
      size_t lse_off = (size_t(batch) * num_heads + head) * q_len + q_row;
      lse[lse_off] = row_sum > 0.0f ? (row_max + log(row_sum)) : -INFINITY;
    }
  }
}

}
