#pragma once

#include <metal_stdlib>

using namespace metal;

namespace mlx_air {

constexpr constant uint TILED_ROWS = 32;
constexpr constant uint TILED_COLUMNS = 64;
constexpr constant uint TILED_VECTORS = TILED_COLUMNS / 4;
constexpr constant uint TILED_STREAM_CHUNKS = 9;
constexpr constant uint TILED_DESCRIPTOR = 5;
constexpr constant uint TILED_BLOCK = 8;
constexpr constant uint TILED_BOOK_ROWS = 1024;
constexpr constant float TILED_BOOK_SCALE = 1.0f / 36.0f;

enum TiledFormat : int {
  TILED_LEVELS3 = 0,
  TILED_LEVELS4 = 1,
  TILED_LEVELS5 = 2,
  TILED_TRELLIS4 = 4,
  TILED_TRELLIS5 = 5,
  TILED_TRELLIS6 = 6,
  TILED_TRELLIS7 = 7,
  TILED_TRELLIS8 = 8,
};

constexpr constant half TILED_TABLE3[8] = {
    -2.1519h, -1.3439h, -0.7560h, -0.2451h, 0.2451h, 0.7560h, 1.3439h, 2.1519h};
constexpr constant half TILED_TABLE4[16] = {
    -2.7326h, -2.0690h, -1.6180h, -1.2562h, -0.9423h, -0.6568h, -0.3880h, -0.1284h,
    0.1284h,  0.3880h,  0.6568h,  0.9423h,  1.2562h,  1.6180h,  2.0690h,  2.7326h};
constexpr constant half TILED_TABLE5[32] = {
    -3.2607h, -2.6911h, -2.3177h, -2.0287h, -1.7872h, -1.5762h, -1.3863h, -1.2118h,
    -1.0488h, -0.8946h, -0.7471h, -0.6049h, -0.4667h, -0.3314h, -0.1981h, -0.0659h,
    0.0659h,  0.1981h,  0.3314h,  0.4667h,  0.6049h,  0.7471h,  0.8946h,  1.0488h,
    1.2118h,  1.3863h,  1.5762h,  1.7872h,  2.0287h,  2.3177h,  2.6911h,  3.2607h};

template <int FORMAT>
struct TiledTraits {
  static constexpr constant bool is_trellis = FORMAT >= TILED_TRELLIS4;
  static constexpr constant uint chunk_bytes = is_trellis
      ? 2u * uint(FORMAT)
      : 8u * uint(FORMAT - TILED_LEVELS3 + 3);
};

inline ushort tiled_mix(ushort x) {
  x ^= x >> 8;
  x *= ushort(0x88B5);
  x ^= x >> 7;
  x *= ushort(0xDB2D);
  x ^= x >> 9;
  return x;
}

inline half4 tiled_flip(half4 value, ushort h) {
  const ushort4 flips = ushort4(h) & ushort4(0x400, 0x800, 0x1000, 0x2000);
  return select(value, -value, bool4(flips));
}

template <typename Book>
inline half4 tiled_codeword(ushort window, Book book) {
  const ushort h = tiled_mix(window);
  half4 value = book[h & (TILED_BOOK_ROWS - 1)];
  value = (h & 0x4000) ? value.yzwx : value;
  value = (h & 0x8000) ? value.zwxy : value;
  return tiled_flip(value, h);
}

struct TiledTurnedBook {
  const device half4* rows;
};

inline half4 tiled_codeword(ushort window, TiledTurnedBook book) {
  const ushort h = tiled_mix(window);
  return tiled_flip(book.rows[TILED_BOOK_ROWS + (rotate(h, ushort(2)) & 4095)], h);
}

template <int MAX_TOKENS>
inline auto tiled_step_book(const device half4* rows) {
  if constexpr (MAX_TOKENS > 8) {
    return TiledTurnedBook{rows};
  } else {
    return rows;
  }
}

template <int BITS>
inline ushort tiled_stream_tail(const device uchar* chunk, uint lane) {
  if constexpr (BITS == 4) {
    return ushort(reinterpret_cast<const device uint2*>(chunk)[lane].y);
  } else if constexpr (BITS == 5) {
    return reinterpret_cast<const device ushort*>(chunk + 256)[lane];
  } else if constexpr (BITS == 6) {
    return ushort(reinterpret_cast<const device uint*>(chunk + 256)[lane]);
  } else if constexpr (BITS == 7) {
    return reinterpret_cast<const device ushort*>(chunk + 384)[lane];
  } else {
    return ushort(reinterpret_cast<const device uint4*>(chunk)[lane].w);
  }
}

template <int BITS>
inline void tiled_stream_halfwords(
    const device uchar* chunk, uint lane, thread ushort* halves) {
  if constexpr (BITS == 8) {
    const uint4 words = reinterpret_cast<const device uint4*>(chunk)[lane];
#pragma unroll
    for (uint i = 0; i < 4; i++) {
      halves[2 * i] = ushort(words[i] >> 16);
      halves[2 * i + 1] = ushort(words[i]);
    }
    return;
  } else {
    const uint2 words = reinterpret_cast<const device uint2*>(chunk)[lane];
    halves[0] = ushort(words.x >> 16);
    halves[1] = ushort(words.x);
    halves[2] = ushort(words.y >> 16);
    halves[3] = ushort(words.y);
    if constexpr (BITS >= 6) {
      const uint word = reinterpret_cast<const device uint*>(chunk + 256)[lane];
      halves[4] = ushort(word >> 16);
      halves[5] = ushort(word);
    }
    if constexpr (BITS == 5) {
      halves[4] = reinterpret_cast<const device ushort*>(chunk + 256)[lane];
    }
    if constexpr (BITS == 7) {
      halves[6] = reinterpret_cast<const device ushort*>(chunk + 384)[lane];
    }
  }
}

template <int FORMAT>
inline ushort tiled_start(const device uchar* tile, uint chunk, uint lane) {
  if constexpr (TiledTraits<FORMAT>::is_trellis) {
    if (chunk % TILED_STREAM_CHUNKS == 0) {
      const uint last = chunk + TILED_STREAM_CHUNKS - 1;
      return tiled_stream_tail<FORMAT>(
          tile + last * TiledTraits<FORMAT>::chunk_bytes * TILED_ROWS, lane);
    }
  }
  return 0;
}

inline half4 tiled_levels4(ushort code) {
  return half4(
      TILED_TABLE4[code & 15],
      TILED_TABLE4[(code >> 4) & 15],
      TILED_TABLE4[(code >> 8) & 15],
      TILED_TABLE4[code >> 12]);
}

template <int FORMAT, typename Book>
inline void tiled_decode(
    const device uchar* tile,
    uint chunk,
    uint lane,
    Book book,
    thread ushort& carry,
    thread half4* w) {
  constexpr uint BYTES = TiledTraits<FORMAT>::chunk_bytes;
  if constexpr (TiledTraits<FORMAT>::is_trellis) {
    ushort halves[FORMAT + 2];
    halves[0] = chunk % TILED_STREAM_CHUNKS == 0
        ? tiled_start<FORMAT>(tile, chunk, lane)
        : carry;
    halves[FORMAT + 1] = 0;
    tiled_stream_halfwords<FORMAT>(tile + chunk * BYTES * TILED_ROWS, lane, halves + 1);
    carry = halves[FORMAT];
#pragma unroll
    for (uint i = 0; i < TILED_VECTORS; i++) {
      const uint bit = (i + 1) * uint(FORMAT);
      const uint half_index = bit / 16;
      const uint shift = bit % 16;
      const uint pair =
          as_type<uint>(ushort2(halves[half_index + 1], halves[half_index]));
      w[i] = tiled_codeword(ushort(pair >> (16 - shift)), book);
    }
  } else if constexpr (FORMAT == TILED_LEVELS4) {
    const device uint4* cells =
        reinterpret_cast<const device uint4*>(tile + chunk * BYTES * TILED_ROWS);
#pragma unroll
    for (uint cell = 0; cell < 2; cell++) {
      const uint4 words = cells[cell * TILED_ROWS + lane];
#pragma unroll
      for (uint i = 0; i < 4; i++) {
        w[cell * 8 + 2 * i] = tiled_levels4(ushort(words[i]));
        w[cell * 8 + 2 * i + 1] = tiled_levels4(ushort(words[i] >> 16));
      }
    }
  } else if constexpr (FORMAT == TILED_LEVELS5) {
    const device uchar* cell = tile + chunk * BYTES * TILED_ROWS;
    const device uint4* low = reinterpret_cast<const device uint4*>(cell);
    const uint2 high = reinterpret_cast<const device uint2*>(cell + 1024)[lane];
#pragma unroll
    for (uint part = 0; part < 2; part++) {
      const uint4 words = low[part * TILED_ROWS + lane];
#pragma unroll
      for (uint i = 0; i < 8; i++) {
        const ushort code = ushort(words[i / 2] >> (16 * (i % 2)));
        const ushort top = ushort(high[part] >> (4 * i));
        w[part * 8 + i] = half4(
            TILED_TABLE5[(code & 15) | ((top & 1) << 4)],
            TILED_TABLE5[((code >> 4) & 15) | ((top & 2) << 3)],
            TILED_TABLE5[((code >> 8) & 15) | ((top & 4) << 2)],
            TILED_TABLE5[(code >> 12) | ((top & 8) << 1)]);
      }
    }
  } else {
    const uint part = chunk % 2;
    const device uchar* cell = tile + (chunk / 2) * 2 * BYTES * TILED_ROWS;
    const device uint4* planes = reinterpret_cast<const device uint4*>(cell);
    const uint4 low = planes[part * TILED_ROWS + lane];
    const uint4 tops = planes[2 * TILED_ROWS + lane];
    const uint2 high = part == 0 ? tops.xy : tops.zw;
#pragma unroll
    for (uint i = 0; i < TILED_VECTORS; i++) {
      const ushort code = ushort(low[i / 4] >> (8 * (i % 4)));
      const ushort top = ushort(high[i / 8] >> (4 * (i % 8)));
      w[i] = half4(
          TILED_TABLE3[(code & 3) | ((top & 1) << 2)],
          TILED_TABLE3[((code >> 2) & 3) | ((top & 2) << 1)],
          TILED_TABLE3[((code >> 4) & 3) | (top & 4)],
          TILED_TABLE3[((code >> 6) & 3) | ((top & 8) >> 1)]);
    }
  }
}

template <int FORMAT>
inline half tiled_chunk_scale(const device half* scales, uint chunk, uint lane) {
  if constexpr (TiledTraits<FORMAT>::is_trellis) {
    return 1.0h;
  } else if constexpr (FORMAT == TILED_LEVELS5) {
    return scales[chunk * TILED_ROWS + lane];
  } else {
    return scales[(chunk / 2) * TILED_ROWS + lane];
  }
}

template <int FORMAT>
inline float tiled_row_scale(const device half* scales, uint lane) {
  return TiledTraits<FORMAT>::is_trellis ? float(scales[lane]) * TILED_BOOK_SCALE : 1.0f;
}

struct TiledPlain {
  float operator()(uint, uint) const { return 0.0f; }
};

template <typename U>
struct TiledCorrection {
  const device U* up;
  const device float* low;
  uint rank;
  uint rows;
  uint output_rows;

  float operator()(uint offset, uint lane) const {
    const uint first = offset % output_rows;
    if (first >= rows) {
      return 0.0f;
    }
    const uint span = rank / 32;
    const device float* values = low + (offset / output_rows) * rank;
    float mine = 0.0f;
#pragma unroll
    for (uint r = 0; r < TILED_ROWS; r++) {
      const device U* factors = up + min(first + r, rows - 1) * rank;
      float part = 0.0f;
      for (uint i = lane * span; i < (lane + 1) * span; i++) {
        part += values[i] * float(factors[i]);
      }
      const float total = simd_sum(part);
      mine = r == lane ? total : mine;
    }
    return first + lane < rows ? mine : 0.0f;
  }
};

template <int SPLITS>
struct TiledPartials {
  threadgroup float* sums;
  uint split;
};

template <int FORMAT, int N, int COUNT, int SPLITS, typename Book, typename Extra>
inline void tiled_rows(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows,
    device float* y,
    const thread uint* y_offsets,
    uint count,
    TiledPartials<SPLITS> partials,
    Extra extra,
    uint lane) {
  float acc[COUNT];
#pragma unroll
  for (int t = 0; t < COUNT; t++) {
    acc[t] = 0.0f;
  }
  ushort carry = 0;
  constexpr uint CHUNKS = uint(N) / TILED_COLUMNS / uint(SPLITS);
  const uint first = partials.split * CHUNKS;
  for (uint chunk = first; chunk < first + CHUNKS; chunk++) {
    half4 w[TILED_VECTORS];
    tiled_decode<FORMAT>(tile, chunk, lane, book, carry, w);
    const float scale = float(tiled_chunk_scale<FORMAT>(scales, chunk, lane));
#pragma unroll
    for (int t = 0; t < COUNT; t++) {
      const device half4* source = reinterpret_cast<const device half4*>(
          x + ulong(x_rows[t]) * uint(N) + chunk * TILED_COLUMNS);
      float part = 0.0f;
#pragma unroll
      for (uint i = 0; i < TILED_VECTORS; i++) {
        part += dot(float4(w[i]), float4(source[i]));
      }
      acc[t] += part * scale;
    }
  }
  if (SPLITS > 1) {
#pragma unroll
    for (int t = 0; t < COUNT; t++) {
      partials.sums[(partials.split * uint(COUNT) + uint(t)) * TILED_ROWS + lane] = acc[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (partials.split != 0) {
      return;
    }
#pragma unroll
    for (int t = 0; t < COUNT; t++) {
#pragma unroll
      for (int split = 1; split < SPLITS; split++) {
        acc[t] += partials.sums[(uint(split) * uint(COUNT) + uint(t)) * TILED_ROWS + lane];
      }
    }
  }
  const float row_scale = tiled_row_scale<FORMAT>(scales, lane);
#pragma unroll
  for (int t = 0; t < COUNT; t++) {
    if (uint(t) < count) {
#pragma METAL fp contract(off)
      const float product = acc[t] * row_scale;
      y[y_offsets[t] + lane] = product + extra(y_offsets[t], lane);
    }
  }
}

inline uint tiled_block_row(uint lane) {
  return ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
}

inline uint tiled_block_column(uint lane) {
  return ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
}

template <typename T>
inline thread vec<T, 2>& tiled_share(thread simdgroup_matrix<T, 8, 8>& block) {
  return reinterpret_cast<thread vec<T, 2>&>(block.thread_elements());
}

template <int FORMAT, int N, int TOKEN_BLOCKS, typename Book>
inline void tiled_rows_blocked(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows,
    device float* y,
    const thread uint* y_offsets,
    uint count,
    threadgroup half* staged,
    uint lane) {
  constexpr uint ROW_BLOCKS = TILED_ROWS / TILED_BLOCK;
  const uint block_row = tiled_block_row(lane);
  const uint block_column = tiled_block_column(lane);
  simdgroup_matrix<float, 8, 8> acc[TOKEN_BLOCKS][ROW_BLOCKS];
#pragma unroll
  for (int t = 0; t < TOKEN_BLOCKS; t++) {
#pragma unroll
    for (uint r = 0; r < ROW_BLOCKS; r++) {
      acc[t][r] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  ushort carry = 0;
  for (uint chunk = 0; chunk < uint(N) / TILED_COLUMNS; chunk++) {
    half4 w[TILED_VECTORS];
    tiled_decode<FORMAT>(tile, chunk, lane, book, carry, w);
    const half scale = tiled_chunk_scale<FORMAT>(scales, chunk, lane);
#pragma unroll
    for (uint c = 0; c < TILED_COLUMNS; c++) {
      staged[c * TILED_ROWS + lane] = w[c / 4][c % 4] * scale;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (uint c = 0; c < TILED_COLUMNS / TILED_BLOCK; c++) {
      const uint column = c * TILED_BLOCK;
      simdgroup_matrix<half, 8, 8> weights[ROW_BLOCKS];
#pragma unroll
      for (uint r = 0; r < ROW_BLOCKS; r++) {
        tiled_share(weights[r]) = *reinterpret_cast<threadgroup const half2*>(
            staged + (column + block_row) * TILED_ROWS + r * TILED_BLOCK + block_column);
      }
#pragma unroll
      for (int t = 0; t < TOKEN_BLOCKS; t++) {
        simdgroup_matrix<half, 8, 8> input;
        tiled_share(input) = *reinterpret_cast<const device half2*>(
            x + ulong(x_rows[t]) * uint(N) + chunk * TILED_COLUMNS + column +
            block_column);
#pragma unroll
        for (uint r = 0; r < ROW_BLOCKS; r++) {
          simdgroup_multiply_accumulate(acc[t][r], input, weights[r], acc[t][r]);
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
#pragma unroll
  for (int t = 0; t < TOKEN_BLOCKS; t++) {
    if (uint(t) * TILED_BLOCK + block_row >= count) {
      continue;
    }
#pragma unroll
    for (uint r = 0; r < ROW_BLOCKS; r++) {
      const float2 totals = tiled_share(acc[t][r]);
      const uint row = r * TILED_BLOCK + block_column;
      y[y_offsets[t] + row] = totals.x * tiled_row_scale<FORMAT>(scales, row);
      y[y_offsets[t] + row + 1] =
          totals.y * tiled_row_scale<FORMAT>(scales, row + 1);
    }
  }
}

template <int FORMAT, int N, int MAX_TOKENS, int SPLITS, typename Book, typename Extra>
inline void tiled_run(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows,
    device float* y,
    const thread uint* y_offsets,
    uint count,
    threadgroup float* scratch,
    Extra extra,
    uint split,
    uint lane) {
  const TiledPartials<SPLITS> partials{scratch, split};
  threadgroup half* staged = reinterpret_cast<threadgroup half*>(scratch);
  if constexpr (MAX_TOKENS <= 8) {
    if (MAX_TOKENS == 1 || count == 1) {
      tiled_rows<FORMAT, N, 1, SPLITS>(
          tile, scales, book, x, x_rows, y, y_offsets, count, partials, extra, lane);
    } else if (MAX_TOKENS == 2 || count == 2) {
      tiled_rows<FORMAT, N, 2, SPLITS>(
          tile, scales, book, x, x_rows, y, y_offsets, count, partials, extra, lane);
    } else if (MAX_TOKENS <= 4 || count <= 4) {
      tiled_rows<FORMAT, N, 4, SPLITS>(
          tile, scales, book, x, x_rows, y, y_offsets, count, partials, extra, lane);
    } else {
      tiled_rows<FORMAT, N, 8, SPLITS>(
          tile, scales, book, x, x_rows, y, y_offsets, count, partials, extra, lane);
    }
  } else if (count <= 2) {
    tiled_rows<FORMAT, N, 2, SPLITS>(
        tile, scales, book, x, x_rows, y, y_offsets, count, partials, extra, lane);
  } else if (count <= 8) {
    tiled_rows_blocked<FORMAT, N, 1>(
        tile, scales, book, x, x_rows, y, y_offsets, count, staged, lane);
  } else if (count <= 16) {
    tiled_rows_blocked<FORMAT, N, 2>(
        tile, scales, book, x, x_rows, y, y_offsets, count, staged, lane);
  } else {
    tiled_rows_blocked<FORMAT, N, 4>(
        tile, scales, book, x, x_rows, y, y_offsets, count, staged, lane);
  }
}

template <int MAX_TOKENS>
inline uint tiled_member(uint count, uint entry, uint lane) {
  const bool per_lane = MAX_TOKENS <= 8 || count <= 2;
  const uint member = per_lane ? entry : entry * TILED_BLOCK + tiled_block_row(lane);
  return min(member, count - 1);
}

#define MLX_AIR_TILED_CASE(FORMAT)                                              \
  case FORMAT:                                                                  \
    if ((FORMATS & (1 << FORMAT)) != 0) {                                       \
      tiled_run<FORMAT, N, MAX_TOKENS, SPLITS>(                                         \
          tile, scales, book, x, x_rows, y, y_offsets, count, scratch, extra, split, \
          lane);                                                                \
    }                                                                           \
    break;

template <int FORMATS, int N, int MAX_TOKENS, int SPLITS, typename Book, typename Extra>
inline void tiled_dispatch(
    uint format,
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows,
    device float* y,
    const thread uint* y_offsets,
    uint count,
    threadgroup float* scratch,
    Extra extra,
    uint split,
    uint lane) {
  switch (int(format)) {
    MLX_AIR_TILED_CASE(TILED_LEVELS3)
    MLX_AIR_TILED_CASE(TILED_LEVELS4)
    MLX_AIR_TILED_CASE(TILED_LEVELS5)
    MLX_AIR_TILED_CASE(TILED_TRELLIS4)
    MLX_AIR_TILED_CASE(TILED_TRELLIS5)
    MLX_AIR_TILED_CASE(TILED_TRELLIS6)
    MLX_AIR_TILED_CASE(TILED_TRELLIS7)
    MLX_AIR_TILED_CASE(TILED_TRELLIS8)
    default:
      break;
  }
}

#undef MLX_AIR_TILED_CASE

template <int FORMATS, int N, int MAX_TOKENS, int SPLITS, typename Book, typename Meta, typename Extra>
inline void tiled_dense(
    const device uchar* codes,
    const device half* scales,
    const device uint* descriptors,
    Book book,
    const device half* x,
    Meta meta,
    device float* y,
    threadgroup float* scratch,
    Extra extra,
    uint unit,
    uint index,
    uint split,
    uint lane) {
  const uint tokens = meta[0];
  const uint total_rows = meta[1];
  if (index >= meta[2]) {
    return;
  }
  constexpr uint ENTRIES = MAX_TOKENS <= 8 ? MAX_TOKENS : MAX_TOKENS / 8;
  const device uint* descriptor = descriptors + index * TILED_DESCRIPTOR;
  const uint first = unit * uint(MAX_TOKENS);
  const uint count = min(uint(MAX_TOKENS), tokens - first);
  uint x_rows[ENTRIES];
  uint y_offsets[ENTRIES];
#pragma unroll
  for (uint i = 0; i < ENTRIES; i++) {
    const uint token = first + tiled_member<MAX_TOKENS>(count, i, lane);
    x_rows[i] = descriptor[4] * tokens + token;
    y_offsets[i] = token * total_rows + descriptor[3];
  }
  tiled_dispatch<FORMATS, N, MAX_TOKENS, SPLITS>(
      descriptor[0], codes + ulong(descriptor[1]) * 64, scales + descriptor[2], book,
      x, x_rows, y, y_offsets, count, scratch, extra, split, lane);
}

template <
    int FORMATS,
    int N,
    int MAX_TOKENS,
    int SPLITS,
    int SIDE,
    typename Book,
    typename Experts,
    typename Order,
    typename Units,
    typename Layout,
    typename Meta>
inline void tiled_expert(
    const device uchar* codes,
    const device half* scales,
    Layout layout,
    Book book,
    const device half* x,
    Experts experts,
    Order order,
    Units units,
    uint unit_count,
    Meta meta,
    device float* y,
    threadgroup float* scratch,
    uint unit,
    uint index,
    uint split,
    uint lane) {
  const uint slots = meta[0];
  const uint rows = meta[1];
  const uint x_div = meta[2];
  const uint start = MAX_TOKENS == 1 ? unit : units[unit];
  if (start >= slots || index * TILED_ROWS >= rows) {
    return;
  }
  constexpr uint ENTRIES = MAX_TOKENS <= 8 ? MAX_TOKENS : MAX_TOKENS / 8;
  uint count = 1;
  if (MAX_TOKENS > 1) {
    const uint end = unit + 1 < unit_count ? min(units[unit + 1], slots) : slots;
    count = end - start;
  }
  const uint expert = experts[MAX_TOKENS == 1 ? start : order[start]];
  uint x_rows[ENTRIES];
  uint y_offsets[ENTRIES];
#pragma unroll
  for (uint i = 0; i < ENTRIES; i++) {
    const uint position = start + tiled_member<MAX_TOKENS>(count, i, lane);
    const uint slot = MAX_TOKENS == 1 ? position : order[position];
    x_rows[i] = slot / x_div;
    y_offsets[i] = slot * rows + index * TILED_ROWS;
  }
  const uint format = layout[expert * 4 + uint(SIDE)];
  const uint tile_bytes = format * uint(N) / 32u * TILED_ROWS;
  const device uchar* tile =
      codes + ulong(layout[expert * 4 + 2 + uint(SIDE)]) + ulong(index) * tile_bytes;
  tiled_dispatch<FORMATS, N, MAX_TOKENS, SPLITS>(
      format, tile, scales + ulong(expert) * rows + index * TILED_ROWS, book, x, x_rows,
      y, y_offsets, count, scratch, TiledPlain{}, split, lane);
}

inline ushort tiled_byte_window(const device uchar* stream, uint bit, uint bytes) {
  const uint first = bit / 8;
  const uint word = (uint(stream[first]) << 16) |
      (uint(stream[(first + 1) % bytes]) << 8) | uint(stream[(first + 2) % bytes]);
  return ushort(word >> (8 - bit % 8));
}

template <int N, typename Book, typename Tiers, typename Rows, typename Tokens>
inline void tiled_embedding(
    Tokens tokens,
    Tiers tiers,
    Rows rows,
    const device uchar* codes4,
    const device half* scales4,
    const device uchar* codes3,
    const device half* scales3,
    const device uchar* streams,
    const device half* stream_scales,
    const device float* plain,
    Book book,
    device float* y,
    uint index,
    uint vector) {
  constexpr uint STREAM_BYTES = 126;
  constexpr uint STREAM_BITS = STREAM_BYTES * 8;
  constexpr uint GROUPS = uint(N) / 128;
  const uint token = tokens[index];
  const uint row = rows[token];
  const uint column = vector * 4;
  float4 value;
  switch (uint(tiers[token])) {
    case 0: {
      const device ushort* codes = reinterpret_cast<const device ushort*>(
          codes4 + ulong(row) * uint(N) / 2);
      value = float4(tiled_levels4(codes[vector])) *
          float(scales4[row * GROUPS + column / 128]);
      break;
    }
    case 1: {
      const device uchar* codes = codes3 + ulong(row) * uint(N) * 3 / 8;
      const uint bit = column * 3;
      const uint pair = uint(codes[bit / 8]) | (uint(codes[bit / 8 + 1]) << 8);
      const uint code = pair >> (bit % 8);
      value = float4(
                  TILED_TABLE3[code & 7],
                  TILED_TABLE3[(code >> 3) & 7],
                  TILED_TABLE3[(code >> 6) & 7],
                  TILED_TABLE3[(code >> 9) & 7]) *
          float(scales3[row * GROUPS + column / 128]);
      break;
    }
    case 2: {
      const uint stream = column / 576;
      const uint symbol = (column % 576) / 4;
      const uint bit = (symbol * 7 + STREAM_BITS - 9) % STREAM_BITS;
      const device uchar* codes =
          streams + (ulong(row) * (uint(N) / 576) + stream) * STREAM_BYTES;
      value = float4(tiled_codeword(tiled_byte_window(codes, bit, STREAM_BYTES), book)) *
          (float(stream_scales[row]) * TILED_BOOK_SCALE);
      break;
    }
    default:
      value = reinterpret_cast<const device packed_float4*>(
          plain + ulong(row) * uint(N))[vector];
  }
  reinterpret_cast<device float4*>(y + ulong(index) * uint(N))[vector] = value;
}

}
