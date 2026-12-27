#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

#include "simdgroup_tiles.metal"

using namespace metal;

namespace mlx_air {

/// Multiplies ``ROWS`` rows by ``COLUMNS`` output columns of one expert with
/// vector arithmetic: each lane owns eight inputs of every quantization group.
template <int INPUTS, int OUTPUTS, int GROUP, int ROWS, int COLUMNS, typename T>
inline void expert_vectors(
    const device T* const thread (&sources)[ROWS],
    const device uint32_t* packed,
    const device T* scales,
    const device T* biases,
    device T* out,
    uint lane) {
  constexpr int WORDS = INPUTS / 8;
  constexpr int GROUPS = INPUTS / GROUP;
  float sums[COLUMNS][ROWS] = {};
  for (int word = int(lane); word < WORDS; word += 32) {
    float4 low[ROWS];
    float4 high[ROWS];
    float total[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      const device T* source = sources[r] + word * 8;
      low[r] = float4(source[0], source[1], source[2], source[3]);
      high[r] = float4(source[4], source[5], source[6], source[7]);
      total[r] = dot(low[r] + high[r], float4(1.0f));
    }
#pragma unroll
    for (int c = 0; c < COLUMNS; c++) {
      uint bits = packed[c * WORDS + word];
      float4 w_low = float4((uint4(bits) >> uint4(0, 4, 8, 12)) & 15u);
      float4 w_high = float4((uint4(bits) >> uint4(16, 20, 24, 28)) & 15u);
      int g = c * GROUPS + word / (GROUP / 8);
      float scale = float(scales[g]);
      float bias = float(biases[g]);
#pragma unroll
      for (int r = 0; r < ROWS; r++) {
        sums[c][r] +=
            scale * (dot(w_low, low[r]) + dot(w_high, high[r])) + bias * total[r];
      }
    }
  }
#pragma unroll
  for (int c = 0; c < COLUMNS; c++) {
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
      float value = simd_sum(sums[c][r]);
      if (lane == 0) {
        out[r * OUTPUTS + c] = static_cast<T>(value);
      }
    }
  }
}

/// Multiplies rows by the 4-bit weights of the expert each row is routed to.
///
/// ``experts`` is sorted, so the rows of one expert are adjacent. The simdgroup
/// at the first of every eight rows of an expert serves all of them and reads
/// the expert's weights once; the others return immediately. Tiles of more than
/// ``VECTOR_ROWS`` rows use 8x8 matrix products, whose cost does not depend on
/// how many of the eight rows are present.
template <int INPUTS, int OUTPUTS, int GROUP, int VECTOR_ROWS, int COLUMNS, typename T,
          typename Rows, typename Experts>
inline void grouped_experts(
    const device T* x,
    Rows rows,
    Experts experts,
    int count,
    const device uint32_t* weight,
    const device T* scales,
    const device T* biases,
    device T* out,
    uint2 group,
    uint lane) {
  constexpr int TILES = COLUMNS / MMA_TILE;
  constexpr int WORDS = INPUTS / 8;
  int first = int(group.x);
  uint expert = experts[first];
  int position = 0;
  while (position < first && experts[first - position - 1] == expert) {
    position++;
  }
  if (position % MMA_TILE != 0) {
    return;
  }
  int column = int(group.y) * COLUMNS;
  size_t output_row = size_t(expert) * OUTPUTS + column;
  auto shares = [&](int offset) {
    return first + offset < count && experts[first + offset] == expert;
  };
  if (!shares(VECTOR_ROWS)) {
    const device uint32_t* packed = weight + output_row * WORDS;
    const device T* scale = scales + output_row * (INPUTS / GROUP);
    const device T* bias = biases + output_row * (INPUTS / GROUP);
    device T* target = out + size_t(first) * OUTPUTS + column;
    if (VECTOR_ROWS > 1 && shares(1)) {
      const device T* sources[2] = {
          x + size_t(rows[first]) * INPUTS, x + size_t(rows[first + 1]) * INPUTS};
      expert_vectors<INPUTS, OUTPUTS, GROUP, 2, COLUMNS>(
          sources, packed, scale, bias, target, lane);
    } else {
      const device T* sources[1] = {x + size_t(rows[first]) * INPUTS};
      expert_vectors<INPUTS, OUTPUTS, GROUP, 1, COLUMNS>(
          sources, packed, scale, bias, target, lane);
    }
    return;
  }

  int row = mma_tile_row(lane);
  int col = mma_tile_col(lane);
  int2 lines = first + int2(col, col + 1);
  bool2 active = lines < count;
  active = active && bool2(experts[min(lines.x, count - 1)] == expert,
                           experts[min(lines.y, count - 1)] == expert);
  const device T* source_x = x + size_t(rows[active.x ? lines.x : first]) * INPUTS + row;
  const device T* source_y = x + size_t(rows[active.y ? lines.y : first]) * INPUTS + row;

  constexpr int GROUPS = INPUTS / GROUP;
  constexpr int GROUP_WORDS = GROUP / 8;
  output_row += row;
  const device uint32_t* packed = weight + output_row * WORDS;
  const device T* scale = scales + output_row * GROUPS;
  const device T* bias = biases + output_row * GROUPS;
  uint2 shift = uint2(col, col + 1) * 4;

  simdgroup_matrix<float, 8, 8> sums[TILES];
  for (int t = 0; t < TILES; t++) {
    sums[t] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  for (int g = 0; g < GROUPS; g++) {
    float s[TILES];
    float b[TILES];
#pragma unroll
    for (int t = 0; t < TILES; t++) {
      s[t] = float(scale[t * MMA_TILE * GROUPS + g]);
      b[t] = float(bias[t * MMA_TILE * GROUPS + g]);
    }
    int word_base = g * GROUP_WORDS;
    if constexpr (GROUP_WORDS % 4 == 0 && WORDS % 4 == 0) {
      for (int offset = 0; offset < GROUP_WORDS; offset += 4) {
        int word0 = word_base + offset;
        simdgroup_matrix<T, 8, 8> x_tiles[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
          int index = (word0 + k) * 8;
          mma_tile_share(x_tiles[k]) = select(
              vec<T, 2>(static_cast<T>(0.0f)),
              vec<T, 2>(source_x[index], source_y[index]),
              active);
        }
#pragma unroll
        for (int t = 0; t < TILES; t++) {
          uint4 bits4 = *(const device uint4*)(
              packed + t * MMA_TILE * WORDS + word0);
          uint words[4] = {bits4.x, bits4.y, bits4.z, bits4.w};
          float st = s[t];
          float bt = b[t];
#pragma unroll
          for (int k = 0; k < 4; k++) {
            simdgroup_matrix<T, 8, 8> w_tile;
            float2 wf = float2((uint2(words[k]) >> shift) & 15u) * st + bt;
            mma_tile_share(w_tile) =
                vec<T, 2>(static_cast<T>(wf.x), static_cast<T>(wf.y));
            simdgroup_multiply_accumulate(sums[t], w_tile, x_tiles[k], sums[t]);
          }
        }
      }
    } else {
      for (int offset = 0; offset < GROUP_WORDS; offset++) {
        int word = word_base + offset;
        simdgroup_matrix<T, 8, 8> x_tile;
        mma_tile_share(x_tile) = select(
            vec<T, 2>(static_cast<T>(0.0f)),
            vec<T, 2>(source_x[word * 8], source_y[word * 8]),
            active);
#pragma unroll
        for (int t = 0; t < TILES; t++) {
          uint bits = packed[t * MMA_TILE * WORDS + word];
          simdgroup_matrix<T, 8, 8> w_tile;
          float2 wf = float2((uint2(bits) >> shift) & 15u) * s[t] + b[t];
          mma_tile_share(w_tile) =
              vec<T, 2>(static_cast<T>(wf.x), static_cast<T>(wf.y));
          simdgroup_multiply_accumulate(sums[t], w_tile, x_tile, sums[t]);
        }
      }
    }
  }
  for (int t = 0; t < TILES; t++) {
    vec<float, 2> value = mma_tile_share(sums[t]);
    int target = column + t * MMA_TILE + row;
    if (active.x) {
      out[size_t(lines.x) * OUTPUTS + target] = static_cast<T>(value.x);
    }
    if (active.y) {
      out[size_t(lines.y) * OUTPUTS + target] = static_cast<T>(value.y);
    }
  }
}

}
