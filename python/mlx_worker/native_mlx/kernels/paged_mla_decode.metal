#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#include "online_softmax.metal"

using namespace metal;

namespace mlx_air {

constant constexpr int MLA_TILE = 8;

/// Threadgroup memory shared by every query head of one decode threadgroup.
template <typename Mma, int HEADS, int LATENT_DIM, int SIMDGROUPS>
struct PagedMlaScratch {
  Mma queries[LATENT_DIM * HEADS];
  float scores[SIMDGROUPS * MLA_TILE * HEADS];
  float maxes[HEADS];
  float sums[HEADS];
  float factors[HEADS];
};

/// Row of an 8x8 block whose elements this lane holds.
inline int mla_tile_row(uint lane) {
  return int(((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

/// First of the two adjacent block columns this lane holds.
inline int mla_tile_col(uint lane) {
  return int(((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u);
}

template <typename T>
inline thread vec<T, 2>& mla_tile_share(thread simdgroup_matrix<T, 8, 8>& tile) {
  return reinterpret_cast<thread vec<T, 2>&>(tile.thread_elements());
}

/// Attends one query token per row to paged ``[c_KV || k_R]`` latents.
///
/// Every simdgroup scores one eight-key tile for all heads of the threadgroup,
/// then owns a fixed slice of the value columns while the scored chunk is
/// accumulated, so no head loads its own copy of a latent.
template <
    typename Mma,
    typename Q,
    typename KV,
    int QUERY_HEADS,
    int HEADS,
    int LATENT_DIM,
    int VALUE_DIM,
    int PAGE_SIZE,
    int SIMDGROUPS,
    int SPLITS,
    typename Table,
    typename Lengths>
inline void paged_mla_decode_attention(
    const device Q* queries,
    const device KV* latent_pages,
    Table block_tables,
    int table_width,
    Lengths lengths,
    float scale,
    device Q* out,
    device float* partial_out,
    device float* partial_max,
    device float* partial_sum,
    threadgroup PagedMlaScratch<Mma, HEADS, LATENT_DIM, SIMDGROUPS>& scratch,
    uint2 group,
    uint simd,
    uint lane,
    uint tid) {
  constexpr int THREADS = SIMDGROUPS * 32;
  constexpr int CHUNK = SIMDGROUPS * MLA_TILE;
  constexpr int HEAD_TILES = HEADS / MLA_TILE;
  constexpr int LATENT_TILES = LATENT_DIM / MLA_TILE;
  constexpr int VALUE_TILES = VALUE_DIM / (SIMDGROUPS * MLA_TILE);
  constexpr int HEAD_GROUPS = QUERY_HEADS / HEADS;

  int row = int(group.x) / HEAD_GROUPS;
  int first_head = int(group.x) * HEADS;
  int split = int(group.y);
  int tile_row = mla_tile_row(lane);
  int tile_col = mla_tile_col(lane);
  int value_start = int(simd) * VALUE_TILES * MLA_TILE;

  for (int e = int(tid); e < LATENT_DIM * HEADS; e += THREADS) {
    scratch.queries[e] = static_cast<Mma>(
        queries[(first_head + e % HEADS) * LATENT_DIM + e / HEADS]);
  }
  if (int(tid) < HEADS) {
    scratch.maxes[tid] = -INFINITY;
    scratch.sums[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_matrix<float, 8, 8> acc[HEAD_TILES][VALUE_TILES];
  for (int h = 0; h < HEAD_TILES; h++) {
    for (int v = 0; v < VALUE_TILES; v++) {
      acc[h][v] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  int length = lengths[row];
  int span = (length + SPLITS * MLA_TILE - 1) / (SPLITS * MLA_TILE) * MLA_TILE;
  int split_start = split * span;
  int split_end = min(length, split_start + span);
  auto table = block_tables + row * table_width;

  for (int chunk = split_start; chunk < split_end; chunk += CHUNK) {
    int key = chunk + int(simd) * MLA_TILE;
    simdgroup_matrix<float, 8, 8> score[HEAD_TILES];
    for (int h = 0; h < HEAD_TILES; h++) {
      score[h] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    if (key < split_end) {
      const device KV* latent = latent_pages +
          (size_t(table[key / PAGE_SIZE]) * PAGE_SIZE + key % PAGE_SIZE + tile_row) *
              LATENT_DIM +
          tile_col;
      for (int d = 0; d < LATENT_TILES; d++) {
        simdgroup_matrix<Mma, 8, 8> k_tile;
        mla_tile_share(k_tile) =
            vec<Mma, 2>(Mma(latent[d * MLA_TILE]), Mma(latent[d * MLA_TILE + 1]));
        for (int h = 0; h < HEAD_TILES; h++) {
          simdgroup_matrix<Mma, 8, 8> q_tile;
          int q = (d * MLA_TILE + tile_row) * HEADS + h * MLA_TILE + tile_col;
          mla_tile_share(q_tile) =
              vec<Mma, 2>(scratch.queries[q], scratch.queries[q + 1]);
          simdgroup_multiply_accumulate(score[h], k_tile, q_tile, score[h]);
        }
      }
    }
    bool valid = key + tile_row < split_end;
    for (int h = 0; h < HEAD_TILES; h++) {
      vec<float, 2> pair = mla_tile_share(score[h]) * scale;
      int s = (int(simd) * MLA_TILE + tile_row) * HEADS + h * MLA_TILE + tile_col;
      scratch.scores[s] = valid ? pair.x : -INFINITY;
      scratch.scores[s + 1] = valid ? pair.y : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int h = int(simd); h < HEADS; h += SIMDGROUPS) {
      float peak = -INFINITY;
      for (int k = int(lane); k < CHUNK; k += 32) {
        peak = max(peak, scratch.scores[k * HEADS + h]);
      }
      float previous = scratch.maxes[h];
      float best = max(previous, simd_max(peak));
      float total = 0.0f;
      for (int k = int(lane); k < CHUNK; k += 32) {
        float weight = fast::exp(scratch.scores[k * HEADS + h] - best);
        scratch.scores[k * HEADS + h] = weight;
        total += weight;
      }
      total = simd_sum(total);
      if (lane == 0) {
        float factor = online_softmax_rescale(previous, best);
        scratch.factors[h] = factor;
        scratch.maxes[h] = best;
        scratch.sums[h] = scratch.sums[h] * factor + total;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int h = 0; h < HEAD_TILES; h++) {
      float factor = scratch.factors[h * MLA_TILE + tile_row];
      for (int v = 0; v < VALUE_TILES; v++) {
        mla_tile_share(acc[h][v]) *= factor;
      }
    }
    for (int s = 0; s < SIMDGROUPS && chunk + s * MLA_TILE < split_end; s++) {
      int value_key = chunk + s * MLA_TILE;
      simdgroup_matrix<Mma, 8, 8> weights[HEAD_TILES];
      for (int h = 0; h < HEAD_TILES; h++) {
        int head = h * MLA_TILE + tile_row;
        int w = (s * MLA_TILE + tile_col) * HEADS + head;
        mla_tile_share(weights[h]) =
            vec<Mma, 2>(scratch.scores[w], scratch.scores[w + HEADS]);
      }
      const device KV* latent = latent_pages +
          (size_t(table[value_key / PAGE_SIZE]) * PAGE_SIZE + value_key % PAGE_SIZE +
           tile_row) *
              LATENT_DIM +
          value_start + tile_col;
      for (int v = 0; v < VALUE_TILES; v++) {
        simdgroup_matrix<Mma, 8, 8> v_tile;
        mla_tile_share(v_tile) =
            vec<Mma, 2>(Mma(latent[v * MLA_TILE]), Mma(latent[v * MLA_TILE + 1]));
        for (int h = 0; h < HEAD_TILES; h++) {
          simdgroup_multiply_accumulate(acc[h][v], weights[h], v_tile, acc[h][v]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int h = 0; h < HEAD_TILES; h++) {
    int local = h * MLA_TILE + tile_row;
    int head = first_head + local;
    float total = scratch.sums[local];
    for (int v = 0; v < VALUE_TILES; v++) {
      vec<float, 2> pair = mla_tile_share(acc[h][v]);
      int column = value_start + v * MLA_TILE + tile_col;
      if (SPLITS == 1) {
        vec<float, 2> value = total > 0.0f ? pair / total : vec<float, 2>(0.0f);
        out[head * VALUE_DIM + column] = static_cast<Q>(value.x);
        out[head * VALUE_DIM + column + 1] = static_cast<Q>(value.y);
      } else {
        int base = (head * SPLITS + split) * VALUE_DIM + column;
        partial_out[base] = pair.x;
        partial_out[base + 1] = pair.y;
      }
    }
  }
  if (SPLITS > 1 && int(tid) < HEADS) {
    partial_max[(first_head + int(tid)) * SPLITS + split] = scratch.maxes[tid];
    partial_sum[(first_head + int(tid)) * SPLITS + split] = scratch.sums[tid];
  }
}

}
