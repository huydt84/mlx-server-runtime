#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

constant constexpr uint KV_GROUP = 32u;
constant constexpr uint KV_WORD = 4u;
constant constexpr uint KV_RHT4_WIDTH = 33u;
constant constexpr uint KV_RHT3_WIDTH = 25u;
constant constexpr uint KV_INT8_WIDTH = 65u;

constant constexpr half KV_LLOYD3[8] = {
    -2.1519h, -1.3439h, -0.7560h, -0.2451h, 0.2451h, 0.7560h, 1.3439h, 2.1519h};

inline float4 kv_rht_sign4(uint lane) {
  uint h = (lane * 0x85EBCA6Bu) ^ 0xC2B2AE35u;
  h ^= h >> 16;
  h *= 0x7FEB352Du;
  h ^= h >> 15;
  return float4(
      (h & 1u) ? -1.0f : 1.0f,
      (h & 2u) ? -1.0f : 1.0f,
      (h & 4u) ? -1.0f : 1.0f,
      (h & 8u) ? -1.0f : 1.0f);
}

inline float4 kv_wht128_4(float4 v, uint lane) {
  const float a0 = v.x + v.y;
  const float a1 = v.x - v.y;
  const float a2 = v.z + v.w;
  const float a3 = v.z - v.w;
  float4 r = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);
#pragma unroll
  for (uint bit = 1u; bit < 32u; bit <<= 1) {
    const float4 other = simd_shuffle_xor(r, ushort(bit));
    r = (lane & bit) ? (other - r) : (r + other);
  }
  return r * 0.08838834764831845f;
}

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

inline uint kv_lloyd3_code(float x) {
  uint c = uint(x >= -1.7479f);
  c += uint(x >= -1.04995f);
  c += uint(x >= -0.50055f);
  c += uint(x >= 0.0f);
  c += uint(x >= 0.50055f);
  c += uint(x >= 1.04995f);
  c += uint(x >= 1.7479f);
  return c;
}

inline half4 kv_decode_rht3_quad(uint q12) {
  return half4(
      KV_LLOYD3[q12 & 7u],
      KV_LLOYD3[(q12 >> 3u) & 7u],
      KV_LLOYD3[(q12 >> 6u) & 7u],
      KV_LLOYD3[(q12 >> 9u) & 7u]);
}

template <typename P, int HEAD_DIM, int POOL_WIDTH = HEAD_DIM>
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

template <int HEAD_DIM, int POOL_WIDTH>
struct KVRow<ushort, HEAD_DIM, POOL_WIDTH> {
  static constexpr constant uint codes = uint(HEAD_DIM) / KV_WORD;
  static constexpr constant uint groups = uint(HEAD_DIM) / KV_GROUP;
  static constexpr constant uint width = uint(POOL_WIDTH);
  static constexpr constant bool is_rht4 = (HEAD_DIM == 128 && POOL_WIDTH == 33);
  static constexpr constant bool is_rht3 = (HEAD_DIM == 128 && POOL_WIDTH == 25);
  static constexpr constant bool is_int8 = (HEAD_DIM == 128 && POOL_WIDTH == 65);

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
    if constexpr (is_int8) {
      const device ushort* row = slice + slot * KV_INT8_WIDTH;
      const half step = as_type<half>(row[64]);
      const char4 c = char4(reinterpret_cast<const device packed_char4*>(row)[first / 4u]);
      return half4(c) * step;
    } else if constexpr (is_rht4) {
      const uint w_idx = first / KV_WORD;
      const ushort raw = kind == 0u
          ? slice[slot * KV_RHT4_WIDTH + w_idx]
          : slice[w_idx * uint(PAGE_SIZE) + slot];
      const half step = as_type<half>(
          kind == 0u
              ? slice[slot * KV_RHT4_WIDTH + 32u]
              : slice[32u * uint(PAGE_SIZE) + slot]);
      const ushort4 code = (ushort4(raw) >> ushort4(0, 4, 8, 12)) & 15;
      return (half4(code) - 7.5h) * step;
    } else if constexpr (is_rht3) {
      const uint quad = first / 4u;
      const uint word = (quad * 3u) >> 2u;
      const uint shift = (quad * 12u) & 15u;
      uint w0;
      uint w1 = 0u;
      if (kind == 0u) {
        const device ushort* row = slice + slot * KV_RHT3_WIDTH;
        w0 = uint(row[word]);
        if (shift > 4u) {
          w1 = uint(row[word + 1u]);
        }
      } else {
        w0 = uint(slice[word * uint(PAGE_SIZE) + slot]);
        if (shift > 4u) {
          w1 = uint(slice[(word + 1u) * uint(PAGE_SIZE) + slot]);
        }
      }
      const uint q12 = (shift <= 4u)
          ? ((w0 >> shift) & 0xFFFu)
          : (((w0 >> shift) | (w1 << (16u - shift))) & 0xFFFu);
      const half step = as_type<half>(
          kind == 0u
              ? slice[slot * KV_RHT3_WIDTH + 24u]
              : slice[24u * uint(PAGE_SIZE) + slot]);
      return kv_decode_rht3_quad(q12) * step;
    } else {
      if (kind == 0u) {
        return load4(slice + slot * width, first);
      }
      const ushort raw = slice[(first / KV_WORD) * uint(PAGE_SIZE) + slot];
      const half step = as_type<half>(
          slice[(codes + first / KV_GROUP) * uint(PAGE_SIZE) + slot]);
      const ushort4 code = (ushort4(raw) >> ushort4(0, 4, 8, 12)) & 15;
      return (half4(code) - 7.5h) * step;
    }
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
  constexpr uint WIDTH = uint(HEAD_DIM) / KV_WORD + GROUPS;
  const uint group = index % GROUPS;
  const device T* values = kv + ulong(index) * KV_GROUP;
  device ushort* row = out + ulong(index / GROUPS) * WIDTH;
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
  row[uint(HEAD_DIM) / KV_WORD + group] = as_type<ushort>(step);
}

template <typename T>
inline void quantize_rht4_g128_row(
    const device T* kv, device ushort* out, uint row, uint lane) {
  const device T* src = kv + ulong(row) * 128u + lane * 4u;
  const float4 v = float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
  const float4 r = kv_wht128_4(v * kv_rht_sign4(lane), lane);
  const float peak = simd_max(max(max(abs(r.x), abs(r.y)), max(abs(r.z), abs(r.w))));
  const half step = half(peak / 7.5f);
  const float inv = step > 0.0h ? 1.0f / float(step) : 0.0f;
  const uint4 q = uint4(clamp(floor(r * inv) + 8.0f, 0.0f, 15.0f));
  device ushort* dst = out + ulong(row) * KV_RHT4_WIDTH;
  dst[lane] = ushort(q.x | (q.y << 4u) | (q.z << 8u) | (q.w << 12u));
  if (lane == 0u) {
    dst[32] = as_type<ushort>(step);
  }
}

template <typename T>
inline void quantize_rht3_g128_row(
    const device T* kv, device ushort* out, uint row, uint lane) {
  const device T* src = kv + ulong(row) * 128u + lane * 4u;
  const float4 v = float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
  const float4 r = kv_wht128_4(v * kv_rht_sign4(lane), lane);
  const float ss = simd_sum(dot(r, r));
  const float rms = sqrt(ss / 128.0f + 1e-12f);
  const float4 normed = r / rms;
  const uint c0 = kv_lloyd3_code(normed.x);
  const uint c1 = kv_lloyd3_code(normed.y);
  const uint c2 = kv_lloyd3_code(normed.z);
  const uint c3 = kv_lloyd3_code(normed.w);
  const float4 cval = float4(
      float(KV_LLOYD3[c0]),
      float(KV_LLOYD3[c1]),
      float(KV_LLOYD3[c2]),
      float(KV_LLOYD3[c3]));
  const float num = simd_sum(dot(r, cval));
  const float den = simd_sum(dot(cval, cval)) + 1e-12f;
  const half step = ss > 0.0f ? half(num / den) : 0.0h;
  const uint q12 = c0 | (c1 << 3u) | (c2 << 6u) | (c3 << 9u);
  const uint base = lane & ~3u;
  const uint q0 = simd_shuffle(q12, ushort(base + 0u));
  const uint q1 = simd_shuffle(q12, ushort(base + 1u));
  const uint q2 = simd_shuffle(q12, ushort(base + 2u));
  const uint q3 = simd_shuffle(q12, ushort(base + 3u));
  device ushort* dst = out + ulong(row) * KV_RHT3_WIDTH;
  const uint sub = lane & 3u;
  const uint out_base = (lane >> 2u) * 3u;
  if (sub == 0u) {
    dst[out_base + 0u] = ushort(q0 | (q1 << 12u));
  } else if (sub == 1u) {
    dst[out_base + 1u] = ushort((q1 >> 4u) | (q2 << 8u));
  } else if (sub == 2u) {
    dst[out_base + 2u] = ushort((q2 >> 8u) | (q3 << 4u));
  }
  if (lane == 0u) {
    dst[24] = as_type<ushort>(step);
  }
}

template <typename T>
inline void quantize_int8_g128_row(
    const device T* kv, device ushort* out, uint row, uint lane) {
  const device T* src = kv + ulong(row) * 128u + lane * 4u;
  const float4 v = float4(float(src[0]), float(src[1]), float(src[2]), float(src[3]));
  const float peak = simd_max(max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
  const half step = half(peak / 127.0f);
  const float inv = step > 0.0h ? 1.0f / float(step) : 0.0f;
  const char4 q = char4(clamp(rint(v * inv), -127.0f, 127.0f));
  device ushort* dst = out + ulong(row) * KV_INT8_WIDTH;
  reinterpret_cast<device char4*>(dst)[lane] = q;
  if (lane == 0u) {
    dst[64] = as_type<ushort>(step);
  }
}

template <bool INVERSE>
inline void rht128_transform_row(
    const device float* x, device float* y, uint row, uint lane) {
  const float4 s = kv_rht_sign4(lane);
  const float4 v = reinterpret_cast<const device float4*>(x + ulong(row) * 128u)[lane];
  float4 out;
  if constexpr (INVERSE) {
    out = kv_wht128_4(v, lane) * s;
  } else {
    out = kv_wht128_4(v * s, lane);
  }
  reinterpret_cast<device float4*>(y + ulong(row) * 128u)[lane] = out;
}

}
