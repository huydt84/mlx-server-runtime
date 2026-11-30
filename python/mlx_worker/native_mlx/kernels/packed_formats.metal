#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

enum PackedFormat : int {
  PACKED_HT1 = 0,
  PACKED_HT2 = 1,
  PACKED_HT3 = 2,
  PACKED_RTR1 = 3,
  PACKED_RTR2 = 4,
  PACKED_RTR3 = 5,
  PACKED_RTR4 = 6,
  PACKED_NVFP4 = 7,
  PACKED_LM6 = 8,
  PACKED_LM8 = 9,
};

constexpr constant int PACKED_CHUNK = 16;
constexpr constant int PACKED_LUT_HALVES = 4096;
constexpr constant int PACKED_RTR1_PAIR_HALVES = 16384;
constexpr constant int PACKED_RTR1_PAIR_OFFSET = 3 * 2048 + 4 * 4096;

template <int FORMAT>
struct PackedTraits {
  static constexpr constant bool is_hash = FORMAT <= PACKED_HT3;
  static constexpr constant bool is_trellis = FORMAT <= PACKED_RTR4;
  static constexpr constant bool is_lloyd = FORMAT >= PACKED_LM6;
  static constexpr constant int bits = FORMAT == PACKED_HT1 ? 1
      : FORMAT == PACKED_HT2                               ? 2
      : FORMAT == PACKED_HT3                               ? 3
      : FORMAT <= PACKED_RTR4                              ? FORMAT - PACKED_RTR1 + 1
      : FORMAT == PACKED_NVFP4                             ? 4
      : FORMAT == PACKED_LM6                               ? 6
                                                           : 8;
  static constexpr constant int group =
      FORMAT == PACKED_HT1 || FORMAT == PACKED_HT2 ? 4 : (FORMAT == PACKED_HT3 ? 2 : 1);
  static constexpr constant int lut_entries =
      FORMAT == PACKED_HT3 ? 1024 : (is_hash ? 512 : 4096);
  static constexpr constant uint hash_shift = FORMAT == PACKED_HT3 ? 22u : 23u;
  static constexpr constant int lut_halves = is_hash ? 2048 : 4096;
  static constexpr constant int lut_offset =
      is_hash ? FORMAT * 2048 : 3 * 2048 + (FORMAT - PACKED_RTR1) * 4096;
};

inline uint packed_pair(ushort low, ushort high) {
  return as_type<uint>(ushort2(low, high));
}

template <int FORMAT, int N, bool USE_RTR1_PAIR = false>
inline void packed_decode_trellis(
    const device ushort* row,
    uint chunk,
    threadgroup const half* lut,
    thread half4* w) {
  using T = PackedTraits<FORMAT>;
  constexpr int bits = T::bits;
  constexpr int group = T::group;
  constexpr uint row_units = uint(N / PACKED_CHUNK * bits);
  uint first = row_units - (chunk + 1u) * uint(bits);
  if constexpr (FORMAT == PACKED_RTR1) {
    uint bits32 =
        packed_pair(row[first], first + 1u < row_units ? row[first + 1u] : ushort(0));
    if constexpr (USE_RTR1_PAIR) {
      threadgroup const half2* lut2 = reinterpret_cast<threadgroup const half2*>(lut);
      w[0] = half4(lut2[(bits32 >> 14) & 0x1FFFu], lut2[(bits32 >> 12) & 0x1FFFu]);
      w[1] = half4(lut2[(bits32 >> 10) & 0x1FFFu], lut2[(bits32 >> 8) & 0x1FFFu]);
      w[2] = half4(lut2[(bits32 >> 6) & 0x1FFFu], lut2[(bits32 >> 4) & 0x1FFFu]);
      w[3] = half4(lut2[(bits32 >> 2) & 0x1FFFu], lut2[bits32 & 0x1FFFu]);
    } else {
      w[0] = half4(
          lut[(bits32 >> 15) & 0xFFFu],
          lut[(bits32 >> 14) & 0xFFFu],
          lut[(bits32 >> 13) & 0xFFFu],
          lut[(bits32 >> 12) & 0xFFFu]);
      w[1] = half4(
          lut[(bits32 >> 11) & 0xFFFu],
          lut[(bits32 >> 10) & 0xFFFu],
          lut[(bits32 >> 9) & 0xFFFu],
          lut[(bits32 >> 8) & 0xFFFu]);
      w[2] = half4(
          lut[(bits32 >> 7) & 0xFFFu],
          lut[(bits32 >> 6) & 0xFFFu],
          lut[(bits32 >> 5) & 0xFFFu],
          lut[(bits32 >> 4) & 0xFFFu]);
      w[3] = half4(
          lut[(bits32 >> 3) & 0xFFFu],
          lut[(bits32 >> 2) & 0xFFFu],
          lut[(bits32 >> 1) & 0xFFFu],
          lut[bits32 & 0xFFFu]);
    }
    return;
  }
  if constexpr (FORMAT == PACKED_HT2) {
    uint u01 = *reinterpret_cast<const device uint*>(row + first);
    ushort u2 = first + 2u < row_units ? row[first + 2u] : ushort(0);
    ushort u0 = ushort(u01);
    ushort u1 = ushort(u01 >> 16);
    uint p12 = packed_pair(u1, u2);
    threadgroup const half4* lut4 = reinterpret_cast<threadgroup const half4*>(lut);
    w[0] = lut4[(((p12 >> 8) & 0xFFFu) * 0x9E3779B1u) >> 23u];
    w[1] = lut4[((uint(u1) & 0xFFFu) * 0x9E3779B1u) >> 23u];
    w[2] = lut4[(((u01 >> 8) & 0xFFFu) * 0x9E3779B1u) >> 23u];
    w[3] = lut4[((uint(u0) & 0xFFFu) * 0x9E3779B1u) >> 23u];
    return;
  }
  if constexpr (FORMAT == PACKED_RTR2) {
    uint u01 = *reinterpret_cast<const device uint*>(row + first);
    ushort u2 = first + 2u < row_units ? row[first + 2u] : ushort(0);
    ushort u0 = ushort(u01);
    ushort u1 = ushort(u01 >> 16);
    uint p12 = packed_pair(u1, u2);
    w[0] = half4(
        lut[(p12 >> 14) & 0xFFFu],
        lut[(p12 >> 12) & 0xFFFu],
        lut[(p12 >> 10) & 0xFFFu],
        lut[(p12 >> 8) & 0xFFFu]);
    w[1] = half4(
        lut[(p12 >> 6) & 0xFFFu],
        lut[(p12 >> 4) & 0xFFFu],
        lut[(p12 >> 2) & 0xFFFu],
        lut[p12 & 0xFFFu]);
    w[2] = half4(
        lut[(u01 >> 14) & 0xFFFu],
        lut[(u01 >> 12) & 0xFFFu],
        lut[(u01 >> 10) & 0xFFFu],
        lut[(u01 >> 8) & 0xFFFu]);
    w[3] = half4(
        lut[(u01 >> 6) & 0xFFFu],
        lut[(u01 >> 4) & 0xFFFu],
        lut[(u01 >> 2) & 0xFFFu],
        lut[u01 & 0xFFFu]);
    return;
  }
  if constexpr (FORMAT == PACKED_HT3) {
    ushort u0 = row[first];
    ushort u1 = row[first + 1u];
    ushort u2 = row[first + 2u];
    ushort u3 = first + 3u < row_units ? row[first + 3u] : ushort(0);
    uint p23 = packed_pair(u2, u3);
    uint p12 = packed_pair(u1, u2);
    uint p01 = packed_pair(u0, u1);
    threadgroup const half2* lut2 = reinterpret_cast<threadgroup const half2*>(lut);
    w[0] = half4(
        lut2[(((p23 >> 10) & 0xFFFu) * 0x9E3779B1u) >> 22u],
        lut2[(((p23 >> 4) & 0xFFFu) * 0x9E3779B1u) >> 22u]);
    w[1] = half4(
        lut2[(((p12 >> 14) & 0xFFFu) * 0x9E3779B1u) >> 22u],
        lut2[(((p12 >> 8) & 0xFFFu) * 0x9E3779B1u) >> 22u]);
    w[2] = half4(
        lut2[(((p12 >> 2) & 0xFFFu) * 0x9E3779B1u) >> 22u],
        lut2[(((p01 >> 12) & 0xFFFu) * 0x9E3779B1u) >> 22u]);
    w[3] = half4(
        lut2[(((p01 >> 6) & 0xFFFu) * 0x9E3779B1u) >> 22u],
        lut2[((uint(u0) & 0xFFFu) * 0x9E3779B1u) >> 22u]);
    return;
  }
  if constexpr (FORMAT == PACKED_RTR3) {
    ushort u0 = row[first];
    ushort u1 = row[first + 1u];
    ushort u2 = row[first + 2u];
    ushort u3 = first + 3u < row_units ? row[first + 3u] : ushort(0);
    uint p23 = packed_pair(u2, u3);
    uint p12 = packed_pair(u1, u2);
    uint p01 = packed_pair(u0, u1);
    w[0] = half4(
        lut[(p23 >> 13) & 0xFFFu],
        lut[(p23 >> 10) & 0xFFFu],
        lut[(p23 >> 7) & 0xFFFu],
        lut[(p23 >> 4) & 0xFFFu]);
    w[1] = half4(
        lut[(p23 >> 1) & 0xFFFu],
        lut[(p12 >> 14) & 0xFFFu],
        lut[(p12 >> 11) & 0xFFFu],
        lut[(p12 >> 8) & 0xFFFu]);
    w[2] = half4(
        lut[(p12 >> 5) & 0xFFFu],
        lut[(p12 >> 2) & 0xFFFu],
        lut[(p01 >> 15) & 0xFFFu],
        lut[(p01 >> 12) & 0xFFFu]);
    w[3] = half4(
        lut[(p01 >> 9) & 0xFFFu],
        lut[(p01 >> 6) & 0xFFFu],
        lut[(p01 >> 3) & 0xFFFu],
        lut[p01 & 0xFFFu]);
    return;
  }
  if constexpr (FORMAT == PACKED_RTR4) {
    const device uint* pair_ptr = reinterpret_cast<const device uint*>(row + first);
    uint w01 = pair_ptr[0];
    uint w23 = pair_ptr[1];
    ushort u4 = first + 4u < row_units ? row[first + 4u] : ushort(0);
    ushort u0 = ushort(w01);
    ushort u1 = ushort(w01 >> 16);
    ushort u2 = ushort(w23);
    ushort u3 = ushort(w23 >> 16);
    uint p34 = packed_pair(u3, u4);
    uint p23 = packed_pair(u2, u3);
    uint p12 = packed_pair(u1, u2);
    uint p01 = packed_pair(u0, u1);
    w[0] = half4(
        lut[(p34 >> 12) & 0xFFFu],
        lut[(p34 >> 8) & 0xFFFu],
        lut[(p34 >> 4) & 0xFFFu],
        lut[p34 & 0xFFFu]);
    w[1] = half4(
        lut[(p23 >> 12) & 0xFFFu],
        lut[(p23 >> 8) & 0xFFFu],
        lut[(p23 >> 4) & 0xFFFu],
        lut[p23 & 0xFFFu]);
    w[2] = half4(
        lut[(p12 >> 12) & 0xFFFu],
        lut[(p12 >> 8) & 0xFFFu],
        lut[(p12 >> 4) & 0xFFFu],
        lut[p12 & 0xFFFu]);
    w[3] = half4(
        lut[(p01 >> 12) & 0xFFFu],
        lut[(p01 >> 8) & 0xFFFu],
        lut[(p01 >> 4) & 0xFFFu],
        lut[p01 & 0xFFFu]);
    return;
  }
  ushort u[bits + 1];
  for (int i = 0; i < bits; i++) {
    u[i] = row[first + uint(i)];
  }
  uint next = first + uint(bits);
  u[bits] = next < row_units ? row[next] : ushort(0);
#pragma unroll
  for (int j = 0; j < PACKED_CHUNK / group; j++) {
    const int bit = (PACKED_CHUNK - 1 - (j * group + group - 1)) * bits;
    uint window =
        extract_bits(packed_pair(u[bit >> 4], u[(bit >> 4) + 1]), uint(bit & 15), 12u);
    if (T::is_hash) {
      uint index = (window * 0x9E3779B1u) >> T::hash_shift;
      if (group == 4) {
        w[j] = reinterpret_cast<threadgroup const half4*>(lut)[index];
      } else {
        half2 pair = reinterpret_cast<threadgroup const half2*>(lut)[index];
        if (j & 1) {
          w[j >> 1].zw = pair;
        } else {
          w[j >> 1].xy = pair;
        }
      }
    } else {
      w[j >> 2][j & 3] = lut[window];
    }
  }
}

template <int FORMAT>
inline void packed_decode_lloyd(
    const device ushort* row,
    uint chunk,
    threadgroup const float* levels,
    thread float4* w) {
  constexpr int bits = PackedTraits<FORMAT>::bits;
  ushort u[bits + 1];
  for (int i = 0; i < bits; i++) {
    u[i] = row[chunk * uint(bits) + uint(i)];
  }
  u[bits] = 0;
#pragma unroll
  for (int j = 0; j < PACKED_CHUNK; j++) {
    const int bit = j * bits;
    uint index = extract_bits(
        packed_pair(u[bit >> 4], u[(bit >> 4) + 1]), uint(bit & 15), uint(bits));
    w[j >> 2][j & 3] = levels[index];
  }
}

constexpr constant half PACKED_E2M1[16] = {
    0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h};

inline float packed_e4m3(uchar code) {
  uint magnitude = code & 0x7Fu;
  uint exponent = magnitude >> 3;
  uint mantissa = magnitude & 7u;
  float value = exponent == 0u
      ? float(mantissa) * 0.001953125f
      : as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
  return (code & 0x80u) ? -value : value;
}

inline void packed_decode_nvfp4(
    const device ushort* row,
    uint chunk,
    thread half4* w) {
  const device uint* pair_ptr = reinterpret_cast<const device uint*>(row + chunk * 4u);
  uint c0 = pair_ptr[0];
  uint c1 = pair_ptr[1];
  w[0] = half4(
      PACKED_E2M1[c0 & 15u],
      PACKED_E2M1[(c0 >> 4) & 15u],
      PACKED_E2M1[(c0 >> 8) & 15u],
      PACKED_E2M1[(c0 >> 12) & 15u]);
  w[1] = half4(
      PACKED_E2M1[(c0 >> 16) & 15u],
      PACKED_E2M1[(c0 >> 20) & 15u],
      PACKED_E2M1[(c0 >> 24) & 15u],
      PACKED_E2M1[(c0 >> 28) & 15u]);
  w[2] = half4(
      PACKED_E2M1[c1 & 15u],
      PACKED_E2M1[(c1 >> 4) & 15u],
      PACKED_E2M1[(c1 >> 8) & 15u],
      PACKED_E2M1[(c1 >> 12) & 15u]);
  w[3] = half4(
      PACKED_E2M1[(c1 >> 16) & 15u],
      PACKED_E2M1[(c1 >> 20) & 15u],
      PACKED_E2M1[(c1 >> 24) & 15u],
      PACKED_E2M1[(c1 >> 28) & 15u]);
}

}
