#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#include "online_softmax.metal"
#include "simdgroup_tiles.metal"

using namespace metal;

namespace mlx_air {

/// Threadgroup memory shared by every query vector of one threadgroup.
template <typename Mma, int QUERIES, int HEAD_DIM, int SIMDGROUPS>
struct BlockAttentionScratch {
  Mma queries[HEAD_DIM * QUERIES];
  float scores[SIMDGROUPS * MMA_TILE * QUERIES];
  float maxes[QUERIES];
  float sums[QUERIES];
  float factors[QUERIES];
};

/// Attends a block of query tokens per row to that row's paged keys.
///
/// The row's pages hold the finalized prefix followed by the active block, so
/// one pass over the block table covers both: every query sees every key. A
/// threadgroup serves ``TOKENS`` block tokens for all query heads that share a
/// KV head. Each simdgroup scores one eight-key tile, then owns a fixed slice
/// of the value columns while the scored chunk is accumulated.
template <
    typename Mma,
    typename Q,
    typename KV,
    int BLOCK,
    int TOKENS,
    int QUERY_HEADS,
    int KV_HEADS,
    int HEAD_DIM,
    int PAGE_SIZE,
    int SIMDGROUPS,
    int SPLITS,
    typename Table,
    typename Lengths>
inline void block_diffusion_attention(
    const device Q* queries,
    const device KV* key_pages,
    const device KV* value_pages,
    Table block_tables,
    int table_width,
    Lengths lengths,
    float scale,
    device Q* out,
    device float* partial_out,
    device float* partial_max,
    device float* partial_sum,
    threadgroup BlockAttentionScratch<
        Mma, TOKENS * (QUERY_HEADS / KV_HEADS), HEAD_DIM, SIMDGROUPS>& scratch,
    uint2 group,
    uint simd,
    uint lane,
    uint tid) {
  constexpr int GQA = QUERY_HEADS / KV_HEADS;
  constexpr int QUERIES = TOKENS * GQA;
  constexpr int THREADS = SIMDGROUPS * 32;
  constexpr int CHUNK = SIMDGROUPS * MMA_TILE;
  constexpr int QUERY_TILES = QUERIES / MMA_TILE;
  constexpr int KEY_TILES = HEAD_DIM / MMA_TILE;
  constexpr int VALUE_TILES = HEAD_DIM / (SIMDGROUPS * MMA_TILE);
  constexpr int TOKEN_GROUPS = BLOCK / TOKENS;
  constexpr int KV_ROW = KV_HEADS * HEAD_DIM;

  int row = int(group.x) / (KV_HEADS * TOKEN_GROUPS);
  int kv_head = (int(group.x) / TOKEN_GROUPS) % KV_HEADS;
  int first_token = (int(group.x) % TOKEN_GROUPS) * TOKENS;
  int split = int(group.y);
  int first_vector = (row * QUERY_HEADS + kv_head * GQA) * BLOCK + first_token;
  int tile_row = mma_tile_row(lane);
  int tile_col = mma_tile_col(lane);
  int value_start = int(simd) * VALUE_TILES * MMA_TILE;

  for (int e = int(tid); e < HEAD_DIM * QUERIES; e += THREADS) {
    int local = e % QUERIES;
    int vector = first_vector + (local / TOKENS) * BLOCK + local % TOKENS;
    scratch.queries[e] =
        static_cast<Mma>(queries[vector * HEAD_DIM + e / QUERIES]);
  }
  if (int(tid) < QUERIES) {
    scratch.maxes[tid] = -INFINITY;
    scratch.sums[tid] = 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  simdgroup_matrix<float, 8, 8> acc[QUERY_TILES][VALUE_TILES];
  for (int h = 0; h < QUERY_TILES; h++) {
    for (int v = 0; v < VALUE_TILES; v++) {
      acc[h][v] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  int length = lengths[row];
  int span = (length + SPLITS * MMA_TILE - 1) / (SPLITS * MMA_TILE) * MMA_TILE;
  int split_start = split * span;
  int split_end = min(length, split_start + span);
  auto table = block_tables + row * table_width;

  for (int chunk = split_start; chunk < split_end; chunk += CHUNK) {
    int key = chunk + int(simd) * MMA_TILE;
    simdgroup_matrix<float, 8, 8> score[QUERY_TILES];
    for (int h = 0; h < QUERY_TILES; h++) {
      score[h] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
    if (key < split_end) {
      const device KV* keys = key_pages +
          (size_t(table[key / PAGE_SIZE]) * PAGE_SIZE + key % PAGE_SIZE + tile_row) *
              KV_ROW +
          kv_head * HEAD_DIM + tile_col;
      for (int d = 0; d < KEY_TILES; d++) {
        simdgroup_matrix<Mma, 8, 8> k_tile;
        mma_tile_share(k_tile) =
            vec<Mma, 2>(Mma(keys[d * MMA_TILE]), Mma(keys[d * MMA_TILE + 1]));
        for (int h = 0; h < QUERY_TILES; h++) {
          simdgroup_matrix<Mma, 8, 8> q_tile;
          int q = (d * MMA_TILE + tile_row) * QUERIES + h * MMA_TILE + tile_col;
          mma_tile_share(q_tile) =
              vec<Mma, 2>(scratch.queries[q], scratch.queries[q + 1]);
          simdgroup_multiply_accumulate(score[h], k_tile, q_tile, score[h]);
        }
      }
    }
    bool valid = key + tile_row < split_end;
    for (int h = 0; h < QUERY_TILES; h++) {
      vec<float, 2> pair = mma_tile_share(score[h]) * scale;
      int s = (int(simd) * MMA_TILE + tile_row) * QUERIES + h * MMA_TILE + tile_col;
      scratch.scores[s] = valid ? pair.x : -INFINITY;
      scratch.scores[s + 1] = valid ? pair.y : -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int q = int(simd); q < QUERIES; q += SIMDGROUPS) {
      float peak = -INFINITY;
      for (int k = int(lane); k < CHUNK; k += 32) {
        peak = max(peak, scratch.scores[k * QUERIES + q]);
      }
      float previous = scratch.maxes[q];
      float best = max(previous, simd_max(peak));
      float total = 0.0f;
      for (int k = int(lane); k < CHUNK; k += 32) {
        float weight = fast::exp(scratch.scores[k * QUERIES + q] - best);
        scratch.scores[k * QUERIES + q] = weight;
        total += weight;
      }
      total = simd_sum(total);
      if (lane == 0) {
        float factor = online_softmax_rescale(previous, best);
        scratch.factors[q] = factor;
        scratch.maxes[q] = best;
        scratch.sums[q] = scratch.sums[q] * factor + total;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int h = 0; h < QUERY_TILES; h++) {
      float factor = scratch.factors[h * MMA_TILE + tile_row];
      for (int v = 0; v < VALUE_TILES; v++) {
        mma_tile_share(acc[h][v]) *= factor;
      }
    }
    for (int s = 0; s < SIMDGROUPS && chunk + s * MMA_TILE < split_end; s++) {
      int value_key = chunk + s * MMA_TILE;
      simdgroup_matrix<Mma, 8, 8> weights[QUERY_TILES];
      for (int h = 0; h < QUERY_TILES; h++) {
        int w = (s * MMA_TILE + tile_col) * QUERIES + h * MMA_TILE + tile_row;
        mma_tile_share(weights[h]) =
            vec<Mma, 2>(Mma(scratch.scores[w]), Mma(scratch.scores[w + QUERIES]));
      }
      const device KV* values = value_pages +
          (size_t(table[value_key / PAGE_SIZE]) * PAGE_SIZE + value_key % PAGE_SIZE +
           tile_row) *
              KV_ROW +
          kv_head * HEAD_DIM + value_start + tile_col;
      for (int v = 0; v < VALUE_TILES; v++) {
        simdgroup_matrix<Mma, 8, 8> v_tile;
        mma_tile_share(v_tile) =
            vec<Mma, 2>(Mma(values[v * MMA_TILE]), Mma(values[v * MMA_TILE + 1]));
        for (int h = 0; h < QUERY_TILES; h++) {
          simdgroup_multiply_accumulate(acc[h][v], weights[h], v_tile, acc[h][v]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (int h = 0; h < QUERY_TILES; h++) {
    int local = h * MMA_TILE + tile_row;
    int vector = first_vector + (local / TOKENS) * BLOCK + local % TOKENS;
    float total = scratch.sums[local];
    for (int v = 0; v < VALUE_TILES; v++) {
      vec<float, 2> pair = mma_tile_share(acc[h][v]);
      int column = value_start + v * MMA_TILE + tile_col;
      if (SPLITS == 1) {
        vec<float, 2> value = total > 0.0f ? pair / total : vec<float, 2>(0.0f);
        out[vector * HEAD_DIM + column] = static_cast<Q>(value.x);
        out[vector * HEAD_DIM + column + 1] = static_cast<Q>(value.y);
      } else {
        int base = (vector * SPLITS + split) * HEAD_DIM + column;
        partial_out[base] = pair.x;
        partial_out[base + 1] = pair.y;
      }
    }
  }
  if (SPLITS > 1 && int(tid) < QUERIES) {
    int vector = first_vector + (int(tid) / TOKENS) * BLOCK + int(tid) % TOKENS;
    partial_max[vector * SPLITS + split] = scratch.maxes[tid];
    partial_sum[vector * SPLITS + split] = scratch.sums[tid];
  }
}

}
