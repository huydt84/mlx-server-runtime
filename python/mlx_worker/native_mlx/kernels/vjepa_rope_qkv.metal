#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

/// Splits fused QKV `(batch, tokens, 3, heads, width)` into `(batch, heads, tokens, width)`
/// for Q, K, and V while applying per-channel cosine/sine rotary embeddings to Q and K.
///
/// `table` has shape `(tokens, width, 2)` with `(cos, sin)` per channel, supporting both
/// V-JEPA 2 duplicated half-spectra and V-JEPA 2.1 interleaved pairs, unrotated tail dims,
/// and action/state conditioning tokens in one dispatch.
template <int HEADS, int TOKENS, int WIDTH, typename T>
inline void vjepa_rope_qkv(
    const device T* qkv,
    const device float* table,
    device T* q_out,
    device T* k_out,
    device T* v_out,
    uint3 position) {
  int c0 = int(position.x) * 2;
  int c1 = c0 + 1;
  int token = int(position.y);
  int head = int(position.z) % HEADS;
  size_t batch = position.z / HEADS;

  size_t base_row = (batch * TOKENS + token) * 3;
  size_t q_in = ((base_row + 0) * HEADS + head) * WIDTH + c0;
  size_t k_in = ((base_row + 1) * HEADS + head) * WIDTH + c0;
  size_t v_in = ((base_row + 2) * HEADS + head) * WIDTH + c0;
  size_t dst = ((batch * HEADS + head) * TOKENS + token) * WIDTH + c0;

  size_t t0 = (size_t(token) * WIDTH + c0) * 2;
  size_t t1 = t0 + 2;
  float cos0 = table[t0];
  float sin0 = table[t0 + 1];
  float cos1 = table[t1];
  float sin1 = table[t1 + 1];

  float q0 = float(qkv[q_in]);
  float q1 = float(qkv[q_in + 1]);
  q_out[dst] = static_cast<T>(q0 * cos0 - q1 * sin0);
  q_out[dst + 1] = static_cast<T>(q1 * cos1 + q0 * sin1);

  float k0 = float(qkv[k_in]);
  float k1 = float(qkv[k_in + 1]);
  k_out[dst] = static_cast<T>(k0 * cos0 - k1 * sin0);
  k_out[dst + 1] = static_cast<T>(k1 * cos1 + k0 * sin1);

  v_out[dst] = qkv[v_in];
  v_out[dst + 1] = qkv[v_in + 1];
}

}
