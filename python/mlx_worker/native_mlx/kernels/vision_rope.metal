#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

#pragma clang fp contract(off)
template <typename T>
inline void vision_qkv_rope_2d_hsd_step(
    const device T* qkv,
    const device float* cos_buf,
    const device float* sin_buf,
    device T* q_out,
    device T* k_out,
    device T* v_out,
    uint seq_len,
    uint num_heads,
    uint half_dim,
    uint3 gid) {
  const uint i = gid.x;
  const uint h = gid.y;
  const uint s = gid.z;
  if (i >= half_dim || h >= num_heads || s >= seq_len) {
    return;
  }
  const uint head_dim = half_dim * 2u;
  const ulong f_idx = ulong(s) * half_dim + i;
  const float c = cos_buf[f_idx];
  const float sn = sin_buf[f_idx];
  const ulong row_stride = ulong(num_heads) * head_dim;
  const ulong q_base = (ulong(s) * 3u + 0u) * row_stride + ulong(h) * head_dim;
  const ulong k_base = (ulong(s) * 3u + 1u) * row_stride + ulong(h) * head_dim;
  const ulong v_base = (ulong(s) * 3u + 2u) * row_stride + ulong(h) * head_dim;
  const ulong out_base = (ulong(h) * seq_len + s) * head_dim;
  const float q0 = float(qkv[q_base + i]);
  const float q1 = float(qkv[q_base + i + half_dim]);
  q_out[out_base + i] = T((q0 * c) + ((-q1) * sn));
  q_out[out_base + i + half_dim] = T((q1 * c) + (q0 * sn));
  const float k0 = float(qkv[k_base + i]);
  const float k1 = float(qkv[k_base + i + half_dim]);
  k_out[out_base + i] = T((k0 * c) + ((-k1) * sn));
  k_out[out_base + i + half_dim] = T((k1 * c) + (k0 * sn));
  v_out[out_base + i] = qkv[v_base + i];
  v_out[out_base + i + half_dim] = qkv[v_base + i + half_dim];
}

template <typename T>
inline void vision_rope_2d_step(
    const device T* q,
    const device T* k,
    const device float* freqs,
    device T* q_out,
    device T* k_out,
    uint seq_len,
    uint num_heads,
    uint half_dim,
    uint3 gid) {
  const uint i = gid.x;
  const uint h = gid.y;
  const uint s = gid.z;
  if (i >= half_dim || h >= num_heads || s >= seq_len) {
    return;
  }
  const uint head_dim = half_dim * 2u;
  const float angle = freqs[ulong(s) * half_dim + i];
  const float c = precise::cos(angle);
  const float sn = precise::sin(angle);
  const ulong base = (ulong(s) * num_heads + h) * head_dim;
  const float q0 = float(q[base + i]);
  const float q1 = float(q[base + i + half_dim]);
  q_out[base + i] = T(q0 * c - q1 * sn);
  q_out[base + i + half_dim] = T(q1 * c + q0 * sn);
  const float k0 = float(k[base + i]);
  const float k1 = float(k[base + i + half_dim]);
  k_out[base + i] = T(k0 * c - k1 * sn);
  k_out[base + i + half_dim] = T(k1 * c + k0 * sn);
}

template <typename T>
inline void mrope_3d_interleaved_step(
    const device T* q,
    const device T* k,
    const device int* position_ids,
    const device float* inv_freq,
    const device int* selector,
    device T* q_out,
    device T* k_out,
    uint batch_size,
    uint q_heads,
    uint kv_heads,
    uint seq_len,
    uint half_dim,
    uint3 gid) {
  const uint i = gid.x;
  const uint l = gid.y;
  const uint b = gid.z;
  if (i >= half_dim || l >= seq_len || b >= batch_size) {
    return;
  }
  const uint head_dim = half_dim * 2u;
  const uint axis = uint(selector[i]);
  const float pos = float(position_ids[(ulong(axis) * batch_size + b) * seq_len + l]);
  const float angle = pos * inv_freq[i];
  const float c = float(T(precise::cos(angle)));
  const float sn = float(T(precise::sin(angle)));
  for (uint h = 0u; h < q_heads; h++) {
    const ulong base = ((ulong(b) * q_heads + h) * seq_len + l) * head_dim;
    const T q0 = q[base + i];
    const T q1 = q[base + i + half_dim];
    q_out[base + i] = T(float(q0 * T(c)) + float(T(-float(q1)) * T(sn)));
    q_out[base + i + half_dim] = T(float(q1 * T(c)) + float(q0 * T(sn)));
  }
  for (uint h = 0u; h < kv_heads; h++) {
    const ulong base = ((ulong(b) * kv_heads + h) * seq_len + l) * head_dim;
    const T k0 = k[base + i];
    const T k1 = k[base + i + half_dim];
    k_out[base + i] = T(float(k0 * T(c)) + float(T(-float(k1)) * T(sn)));
    k_out[base + i + half_dim] = T(float(k1 * T(c)) + float(k0 * T(sn)));
  }
}

}
