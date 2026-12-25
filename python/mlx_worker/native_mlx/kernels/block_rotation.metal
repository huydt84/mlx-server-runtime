#pragma once

#include "rotation.metal"

namespace mlx_air {

template <int A, int B>
inline uint block_rotation_index(uint interleaved) {
  return (interleaved % uint(B)) * uint(A) + interleaved / uint(B);
}

template <int INPUT, int A, int B, typename X>
struct BlockRotationSource {
  RotationSource<INPUT, A * B, X> source;

  float operator()(uint i) const { return source(block_rotation_index<A, B>(i)); }
};

template <int A, int B>
struct BlockRotationStaged {
  threadgroup const float* x;

  float operator()(uint i) const { return x[block_rotation_index<A, B>(i)]; }
};

template <int A, int B, typename Y>
struct BlockRotationTarget {
  device Y* y;

  void operator()(uint i, float value) const {
    y[block_rotation_index<A, B>(i)] = Y(value);
  }
};

template <int INPUT, int A, int B, int SIMDGROUPS, bool RAW, typename X, typename Y>
inline void rotate_blocks(
    const thread RotationSource<INPUT, A * B, X>& source,
    const device float* factor,
    device Y* y,
    device float* raw,
    threadgroup float* staged,
    uint simd,
    uint lane) {
  if constexpr (INPUT == ROTATE_PLAIN) {
    rotate_vector<A, B, SIMDGROUPS>(
        BlockRotationSource<INPUT, A, B, X>{source}, factor,
        BlockRotationTarget<A, B, Y>{y}, simd, lane);
  } else {
    for (uint i = simd * 32 + lane; i < uint(A * B); i += SIMDGROUPS * 32) {
      const float value = source.raw(i);
      staged[i] = value * source.signs[i];
      if (RAW) {
        raw[i] = value;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    rotate_vector<A, B, SIMDGROUPS>(
        BlockRotationStaged<A, B>{staged}, factor, BlockRotationTarget<A, B, Y>{y}, simd,
        lane);
  }
}

}
