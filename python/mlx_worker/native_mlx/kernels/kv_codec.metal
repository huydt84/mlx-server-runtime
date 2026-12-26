#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

constant constexpr uint KV_GROUP = 32u;
constant constexpr uint KV_WORD = 4u;

template <typename P, int HEAD_DIM>
struct KVRow {
  static constexpr constant uint width = uint(HEAD_DIM);

  template <int COUNT>
  static inline void load(const device P* row, uint first, thread float* out) {
    for (int i = 0; i < COUNT; i++) {
      out[i] = static_cast<float>(row[first + uint(i)]);
    }
  }

  static inline half4 load4(const device P* row, uint first) {
    return half4(*reinterpret_cast<const device vec<P, 4>*>(row + first));
  }

  template <int QUERIES>
  static inline void dot(
      const device P* row,
      threadgroup const float4* queries,
      threadgroup const float*,
      thread float* out) {
    for (int q = 0; q < QUERIES; q++) {
      out[q] = 0.0f;
    }
    const device vec<P, 4>* key = reinterpret_cast<const device vec<P, 4>*>(row);
    for (uint word = 0; word < uint(HEAD_DIM) / KV_WORD; word++) {
      const float4 k = float4(key[word]);
      for (int q = 0; q < QUERIES; q++) {
        out[q] += metal::dot(queries[word * uint(QUERIES) + uint(q)], k);
      }
    }
  }
};

template <int HEAD_DIM>
struct KVRow<ushort, HEAD_DIM> {
  static constexpr constant uint codes = uint(HEAD_DIM) / KV_WORD;
  static constexpr constant uint width = codes + uint(HEAD_DIM) / KV_GROUP;

  static inline half scale(const device ushort* row, uint first) {
    return as_type<half>(row[codes + first / KV_GROUP]);
  }

  template <int COUNT>
  static inline void load(const device ushort* row, uint first, thread float* out) {
    const uint word = uint(row[first / KV_WORD]) >> (4u * (first % KV_WORD));
    const float step = float(scale(row, first));
    for (int i = 0; i < COUNT; i++) {
      out[i] = (float((word >> (4u * uint(i))) & 15u) - 7.5f) * step;
    }
  }

  static inline half4 load4(const device ushort* row, uint first) {
    const ushort4 code = (ushort4(row[first / KV_WORD]) >> ushort4(0, 4, 8, 12)) & 15;
    return (half4(code) - 7.5h) * scale(row, first);
  }

  template <int QUERIES>
  static inline void dot(
      const device ushort* row,
      threadgroup const float4* queries,
      threadgroup const float* query_sums,
      thread float* out) {
    for (int q = 0; q < QUERIES; q++) {
      out[q] = 0.0f;
    }
    for (uint group = 0; group < uint(HEAD_DIM) / KV_GROUP; group++) {
      float partial[QUERIES];
      for (int q = 0; q < QUERIES; q++) {
        partial[q] = -7.5f * query_sums[group * uint(QUERIES) + uint(q)];
      }
      for (uint i = 0; i < KV_GROUP / KV_WORD; i++) {
        const uint word = group * (KV_GROUP / KV_WORD) + i;
        const float4 code =
            float4((ushort4(row[word]) >> ushort4(0, 4, 8, 12)) & 15);
        for (int q = 0; q < QUERIES; q++) {
          partial[q] += metal::dot(queries[word * uint(QUERIES) + uint(q)], code);
        }
      }
      const float step = float(as_type<half>(row[codes + group]));
      for (int q = 0; q < QUERIES; q++) {
        out[q] += partial[q] * step;
      }
    }
  }
};

template <typename T, int HEAD_DIM>
inline void quantize_kv_group(const device T* kv, device ushort* out, uint index) {
  constexpr uint GROUPS = uint(HEAD_DIM) / KV_GROUP;
  const uint group = index % GROUPS;
  const device T* values = kv + ulong(index) * KV_GROUP;
  device ushort* row = out + ulong(index / GROUPS) * KVRow<ushort, HEAD_DIM>::width;
  float peak = 0.0f;
  for (uint i = 0; i < KV_GROUP; i++) {
    peak = max(peak, abs(float(values[i])));
  }
  const half step = half(peak / 7.5f);
  const float inverse = step > 0.0h ? 1.0f / float(step) : 0.0f;
  for (uint word = 0; word < KV_GROUP / KV_WORD; word++) {
    uint packed = 0u;
    for (uint i = 0; i < KV_WORD; i++) {
      const float level = floor(float(values[word * KV_WORD + i]) * inverse) + 8.0f;
      packed |= uint(clamp(level, 0.0f, 15.0f)) << (4u * i);
    }
    row[group * (KV_GROUP / KV_WORD) + word] = ushort(packed);
  }
  row[KVRow<ushort, HEAD_DIM>::codes + group] = as_type<ushort>(step);
}

}
