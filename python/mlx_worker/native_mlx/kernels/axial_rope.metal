#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

/// Rotates one channel pair of one head and writes it with the heads in front
/// of the tokens, which is the layout attention reads.
///
/// ``table`` holds a cosine and a sine for every channel pair of every token.
template <int HEADS, int TOKENS, int WIDTH, typename T>
inline void axial_rope(
    const device T* x, const device float* table, device T* out, uint3 position) {
  int channel = int(position.x) * 2;
  int token = int(position.y);
  int head = int(position.z) % HEADS;
  size_t row = position.z / HEADS;
  size_t from = ((row * TOKENS + token) * HEADS + head) * WIDTH + channel;
  size_t to = ((row * HEADS + head) * TOKENS + token) * WIDTH + channel;
  float cosine = table[token * WIDTH + channel];
  float sine = table[token * WIDTH + channel + 1];
  float real = float(x[from]);
  float imaginary = float(x[from + 1]);
  out[to] = static_cast<T>(real * cosine - imaginary * sine);
  out[to + 1] = static_cast<T>(imaginary * cosine + real * sine);
}

}
