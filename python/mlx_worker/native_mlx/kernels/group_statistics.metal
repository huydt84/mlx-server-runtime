#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

/// Reduces a run of pixels to one mean and one sum of squared offsets per
/// channel group. Lane ``g`` of the simdgroup owns group ``g`` of 32.
///
/// Offsets are taken from the mean of the run, so the sum stays accurate when
/// the mean is much larger than the spread.
template <int PIXELS, int TOTAL, int CHANNELS, int PER_GROUP, typename T>
inline void group_statistics(
    const device T* x, device float* means, device float* squares, uint run, uint lane) {
  int first = int(run) * PIXELS;
  int count = min(PIXELS, TOTAL - first);
  const device T* values = x + size_t(first) * CHANNELS + lane * PER_GROUP;
  float sum = 0.0f;
  for (int p = 0; p < count; p++) {
    for (int c = 0; c < PER_GROUP; c++) {
      sum += float(values[size_t(p) * CHANNELS + c]);
    }
  }
  float mean = sum / float(count * PER_GROUP);
  float total = 0.0f;
  for (int p = 0; p < count; p++) {
    for (int c = 0; c < PER_GROUP; c++) {
      float offset = float(values[size_t(p) * CHANNELS + c]) - mean;
      total += offset * offset;
    }
  }
  means[run * 32 + lane] = mean;
  squares[run * 32 + lane] = total;
}

}
