#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>

using namespace metal;

namespace mlx_air {

constant constexpr int MMA_TILE = 8;

/// Row of an 8x8 block whose elements this lane holds.
inline int mma_tile_row(uint lane) {
  return int(((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u));
}

/// First of the two adjacent block columns this lane holds.
inline int mma_tile_col(uint lane) {
  return int(((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u);
}

template <typename T>
inline thread vec<T, 2>& mma_tile_share(thread simdgroup_matrix<T, 8, 8>& tile) {
  return reinterpret_cast<thread vec<T, 2>&>(tile.thread_elements());
}

}
