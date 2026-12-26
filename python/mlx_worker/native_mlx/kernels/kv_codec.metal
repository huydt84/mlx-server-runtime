#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

constant constexpr uint KV_GROUP = 32u;
constant constexpr uint KV_WORD = 4u;

inline void unpack_uint4_to_ushort8(uint4 v, thread ushort* out) {
  const ushort2 a = as_type<ushort2>(v.x);
  const ushort2 b = as_type<ushort2>(v.y);
  const ushort2 c = as_type<ushort2>(v.z);
  const ushort2 d = as_type<ushort2>(v.w);
  out[0] = a.x;
  out[1] = a.y;
  out[2] = b.x;
  out[3] = b.y;
  out[4] = c.x;
  out[5] = c.y;
  out[6] = d.x;
  out[7] = d.y;
}

inline void unpack_uint4_to_half8(uint4 v, thread half* out) {
  const half2 a = as_type<half2>(v.x);
  const half2 b = as_type<half2>(v.y);
  const half2 c = as_type<half2>(v.z);
  const half2 d = as_type<half2>(v.w);
  out[0] = a.x;
  out[1] = a.y;
  out[2] = b.x;
  out[3] = b.y;
  out[4] = c.x;
  out[5] = c.y;
  out[6] = d.x;
  out[7] = d.y;
}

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

  template <int KV_HEADS, int PAGE_SIZE>
  static inline half4 load4_from_pool(
      const device P* pages,
      uint page,
      uint slot,
      uint kind,
      uint kv_head,
      uint first) {
    const ulong token = ulong(page) * uint(PAGE_SIZE) + slot;
    const device P* row = pages +
        (token * uint(2 * KV_HEADS) + kind * uint(KV_HEADS) + kv_head) * width;
    return load4(row, first);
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
  static constexpr constant uint groups = uint(HEAD_DIM) / KV_GROUP;
  static constexpr constant uint width = codes + groups;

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

  template <int KV_HEADS, int PAGE_SIZE>
  static inline half4 load4_from_pool(
      const device ushort* pages,
      uint page,
      uint slot,
      uint kind,
      uint kv_head,
      uint first) {
    constexpr uint SLICE = width * uint(PAGE_SIZE);
    const device ushort* slice =
        pages + ((ulong(page) * 2u + kind) * uint(KV_HEADS) + kv_head) * SLICE;
    if (kind == 0u) {
      return load4(slice + slot * width, first);
    }
    const ushort raw = slice[(first / KV_WORD) * uint(PAGE_SIZE) + slot];
    const half step = as_type<half>(
        slice[(codes + first / KV_GROUP) * uint(PAGE_SIZE) + slot]);
    const ushort4 code = (ushort4(raw) >> ushort4(0, 4, 8, 12)) & 15;
    return (half4(code) - 7.5h) * step;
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
    if constexpr (width % 4u == 0u) {
      const device ushort4* kw = reinterpret_cast<const device ushort4*>(row);
      const half4 steps = as_type<half4>(kw[codes / 4u]);
      for (uint group = 0; group < groups; group++) {
        const float step = float(steps[group]);
        float4 acc[QUERIES];
        for (int q = 0; q < QUERIES; q++) {
          acc[q] = float4(0.0f);
        }
        for (uint sub = 0; sub < 2u; sub++) {
          const ushort4 w = kw[group * 2u + sub];
          const uint wb = group * (KV_GROUP / KV_WORD) + sub * 4u;
          const float4 c0 = float4(half4((ushort4(w.x) >> ushort4(0, 4, 8, 12)) & 15));
          const float4 c1 = float4(half4((ushort4(w.y) >> ushort4(0, 4, 8, 12)) & 15));
          const float4 c2 = float4(half4((ushort4(w.z) >> ushort4(0, 4, 8, 12)) & 15));
          const float4 c3 = float4(half4((ushort4(w.w) >> ushort4(0, 4, 8, 12)) & 15));
#pragma unroll
          for (int q = 0; q < QUERIES; q++) {
            acc[q] = fma(queries[(wb + 0u) * uint(QUERIES) + uint(q)], c0, acc[q]);
            acc[q] = fma(queries[(wb + 1u) * uint(QUERIES) + uint(q)], c1, acc[q]);
            acc[q] = fma(queries[(wb + 2u) * uint(QUERIES) + uint(q)], c2, acc[q]);
            acc[q] = fma(queries[(wb + 3u) * uint(QUERIES) + uint(q)], c3, acc[q]);
          }
        }
        for (int q = 0; q < QUERIES; q++) {
          const float sum =
              (acc[q].x + acc[q].y + acc[q].z + acc[q].w) +
              query_sums[group * uint(QUERIES) + uint(q)];
          out[q] += sum * step;
        }
      }
      return;
    }
    for (uint group = 0; group < groups; group++) {
      float partial[QUERIES];
      for (int q = 0; q < QUERIES; q++) {
        partial[q] = query_sums[group * uint(QUERIES) + uint(q)];
      }
      for (uint i = 0; i < KV_GROUP / KV_WORD; i++) {
        const uint word = group * (KV_GROUP / KV_WORD) + i;
        const float4 code =
            float4(half4((ushort4(row[word]) >> ushort4(0, 4, 8, 12)) & 15));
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
