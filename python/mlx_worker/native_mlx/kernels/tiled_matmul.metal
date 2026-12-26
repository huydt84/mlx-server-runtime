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
          TILED_TABLE3[((code >> 4) & 3) | ((top & 4))],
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

struct TiledPlain {
  static constexpr constant bool has_correction = false;

  float operator()(uint, uint) const { return 0.0f; }

  void stage_up(uint, uint, threadgroup half*, uint, uint) const {}

  half2 load_low(uint, uint, uint, uint) const { return half2(0.0h); }

  bool active(uint) const { return false; }

  uint rank_size() const { return 0u; }
};

template <typename U>
struct TiledCorrection {
  static constexpr constant bool has_correction = true;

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

  bool active(uint offset) const { return (offset % output_rows) < rows; }

  uint rank_size() const { return rank; }

  void stage_up(
      uint offset, uint kb, threadgroup half* staged, uint sg, uint lane) const {
    if (sg != 0u) {
      return;
    }
    const uint first = offset % output_rows;
    const uint r_idx = first + lane;
    const bool valid_r = r_idx < rows;
    const device U* factors = up + min(r_idx, rows - 1u) * rank + kb;
#pragma unroll
    for (uint c = 0u; c < 32u; c++) {
      staged[c * TILED_ROWS + lane] = valid_r ? half(factors[c]) : 0.0h;
    }
  }

  half2 load_low(uint offset, uint kb, uint col, uint block_column) const {
    const uint tok = offset / output_rows;
    const device float* lv = low + ulong(tok) * rank + kb + col + block_column;
    return half2(lv[0], lv[1]);
  }
};

template <int FORMAT, int N, int COUNT, typename Book, typename Extra>
inline void tiled_rows(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows,
    device float* y,
    const thread uint* y_offsets,
    uint count,
    Extra extra,
    uint lane) {
  float acc[COUNT];
#pragma unroll
  for (int t = 0; t < COUNT; t++) {
    acc[t] = 0.0f;
  }
  ushort carry = 0;
  for (uint chunk = 0; chunk < uint(N) / TILED_COLUMNS; chunk++) {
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

template <int FORMAT, int N, int TOKEN_BLOCKS, typename Book, typename Extra>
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
    Extra extra,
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
  if constexpr (TiledTraits<FORMAT>::is_trellis) {
#pragma unroll
    for (int t = 0; t < TOKEN_BLOCKS; t++) {
#pragma unroll
      for (uint r = 0; r < ROW_BLOCKS; r++) {
        const uint row = r * TILED_BLOCK + block_column;
        float2 totals = tiled_share(acc[t][r]);
        totals.x *= tiled_row_scale<FORMAT>(scales, row);
        totals.y *= tiled_row_scale<FORMAT>(scales, row + 1);
        tiled_share(acc[t][r]) = totals;
      }
    }
  }
  if constexpr (Extra::has_correction) {
    if (extra.active(y_offsets[0])) {
      for (uint kb = 0u; kb < extra.rank_size(); kb += 32u) {
        extra.stage_up(y_offsets[0], kb, staged, 0u, lane);
        simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint c = 0u; c < 4u; c++) {
          const uint col = c * TILED_BLOCK;
          simdgroup_matrix<half, 8, 8> weights[ROW_BLOCKS];
#pragma unroll
          for (uint r = 0u; r < ROW_BLOCKS; r++) {
            tiled_share(weights[r]) = *reinterpret_cast<threadgroup const half2*>(
                staged + (col + block_row) * TILED_ROWS + r * TILED_BLOCK + block_column);
          }
#pragma unroll
          for (int t = 0; t < TOKEN_BLOCKS; t++) {
            simdgroup_matrix<half, 8, 8> input;
            tiled_share(input) = extra.load_low(y_offsets[t], kb, col, block_column);
#pragma unroll
            for (uint r = 0u; r < ROW_BLOCKS; r++) {
              simdgroup_multiply_accumulate(acc[t][r], input, weights[r], acc[t][r]);
            }
          }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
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
      y[y_offsets[t] + row] = totals.x;
      y[y_offsets[t] + row + 1] = totals.y;
    }
  }
}

template <int FORMAT, int N, int MY_TB, typename Book, typename Extra>
inline void tiled_rows_dual_bm64(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows_my,
    device float* y,
    const thread uint* y_offsets_my,
    uint my_count,
    threadgroup half* staged0,
    threadgroup half* staged1,
    Extra extra,
    uint sg,
    uint lane) {
  constexpr uint ROW_BLOCKS = TILED_ROWS / TILED_BLOCK;
  constexpr uint TOTAL_CHUNKS = uint(N) / TILED_COLUMNS;
  constexpr bool IS_TRELLIS = TiledTraits<FORMAT>::is_trellis;
  constexpr uint STREAM_LEN = IS_TRELLIS ? TILED_STREAM_CHUNKS : 1u;
  constexpr uint PAIR_GROUPS = TOTAL_CHUNKS / (2u * STREAM_LEN);
  const uint block_row = tiled_block_row(lane);
  const uint block_column = tiled_block_column(lane);

  simdgroup_matrix<float, 8, 8> acc[MY_TB][ROW_BLOCKS];
#pragma unroll
  for (int t = 0; t < MY_TB; t++) {
#pragma unroll
    for (uint r = 0u; r < ROW_BLOCKS; r++) {
      acc[t][r] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  threadgroup half* my_staged = sg == 0u ? staged0 : staged1;

  for (uint pg = 0u; pg < PAIR_GROUPS; pg++) {
    const uint base0 = pg * (2u * STREAM_LEN);
    const uint base1 = base0 + STREAM_LEN;
    const uint my_base = sg == 0u ? base0 : base1;
    ushort carry = 0;
    for (uint s = 0u; s < STREAM_LEN; s++) {
      const uint my_chunk = my_base + s;
      half4 w[TILED_VECTORS];
      tiled_decode<FORMAT>(tile, my_chunk, lane, book, carry, w);
      const half scale = tiled_chunk_scale<FORMAT>(scales, my_chunk, lane);
#pragma unroll
      for (uint c = 0u; c < TILED_COLUMNS; c++) {
        my_staged[c * TILED_ROWS + lane] = w[c / 4][c % 4] * scale;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      const uint col0 = (base0 + s) * TILED_COLUMNS;
      const uint col1 = (base1 + s) * TILED_COLUMNS;
#pragma unroll
      for (uint c = 0u; c < TILED_COLUMNS / TILED_BLOCK; c++) {
        const uint column = c * TILED_BLOCK;
        simdgroup_matrix<half, 8, 8> w0[ROW_BLOCKS];
#pragma unroll
        for (uint r = 0u; r < ROW_BLOCKS; r++) {
          tiled_share(w0[r]) = *reinterpret_cast<threadgroup const half2*>(
              staged0 + (column + block_row) * TILED_ROWS + r * TILED_BLOCK + block_column);
        }
#pragma unroll
        for (int t = 0; t < MY_TB; t++) {
          simdgroup_matrix<half, 8, 8> inp;
          tiled_share(inp) = *reinterpret_cast<const device half2*>(
              x + ulong(x_rows_my[t]) * uint(N) + col0 + column + block_column);
#pragma unroll
          for (uint r = 0u; r < ROW_BLOCKS; r++) {
            simdgroup_multiply_accumulate(acc[t][r], inp, w0[r], acc[t][r]);
          }
        }
      }
#pragma unroll
      for (uint c = 0u; c < TILED_COLUMNS / TILED_BLOCK; c++) {
        const uint column = c * TILED_BLOCK;
        simdgroup_matrix<half, 8, 8> w1[ROW_BLOCKS];
#pragma unroll
        for (uint r = 0u; r < ROW_BLOCKS; r++) {
          tiled_share(w1[r]) = *reinterpret_cast<threadgroup const half2*>(
              staged1 + (column + block_row) * TILED_ROWS + r * TILED_BLOCK + block_column);
        }
#pragma unroll
        for (int t = 0; t < MY_TB; t++) {
          simdgroup_matrix<half, 8, 8> inp;
          tiled_share(inp) = *reinterpret_cast<const device half2*>(
              x + ulong(x_rows_my[t]) * uint(N) + col1 + column + block_column);
#pragma unroll
          for (uint r = 0u; r < ROW_BLOCKS; r++) {
            simdgroup_multiply_accumulate(acc[t][r], inp, w1[r], acc[t][r]);
          }
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if constexpr (IS_TRELLIS) {
#pragma unroll
    for (int t = 0; t < MY_TB; t++) {
#pragma unroll
      for (uint r = 0u; r < ROW_BLOCKS; r++) {
        const uint row = r * TILED_BLOCK + block_column;
        float2 totals = tiled_share(acc[t][r]);
        totals.x *= tiled_row_scale<FORMAT>(scales, row);
        totals.y *= tiled_row_scale<FORMAT>(scales, row + 1);
        tiled_share(acc[t][r]) = totals;
      }
    }
  }
  if constexpr (Extra::has_correction) {
    if (extra.active(y_offsets_my[0])) {
      for (uint kb = 0u; kb < extra.rank_size(); kb += 32u) {
        extra.stage_up(y_offsets_my[0], kb, staged0, sg, lane);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
        for (uint c = 0u; c < 4u; c++) {
          const uint col = c * TILED_BLOCK;
          simdgroup_matrix<half, 8, 8> weights[ROW_BLOCKS];
#pragma unroll
          for (uint r = 0u; r < ROW_BLOCKS; r++) {
            tiled_share(weights[r]) = *reinterpret_cast<threadgroup const half2*>(
                staged0 + (col + block_row) * TILED_ROWS + r * TILED_BLOCK + block_column);
          }
#pragma unroll
          for (int t = 0; t < MY_TB; t++) {
            simdgroup_matrix<half, 8, 8> input;
            tiled_share(input) = extra.load_low(y_offsets_my[t], kb, col, block_column);
#pragma unroll
            for (uint r = 0u; r < ROW_BLOCKS; r++) {
              simdgroup_multiply_accumulate(acc[t][r], input, weights[r], acc[t][r]);
            }
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }

#pragma unroll
  for (int t = 0; t < MY_TB; t++) {
    if (uint(t) * TILED_BLOCK + block_row >= my_count) {
      continue;
    }
#pragma unroll
    for (uint r = 0u; r < ROW_BLOCKS; r++) {
      const float2 totals = tiled_share(acc[t][r]);
      const uint row = r * TILED_BLOCK + block_column;
      y[y_offsets_my[t] + row] = totals.x;
      y[y_offsets_my[t] + row + 1] = totals.y;
    }
  }
}

template <int FORMAT, int N, int MY_TB, typename Book, typename Extra>
inline void tiled_rows_dual_splitk(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows_my,
    device float* y,
    const thread uint* y_offsets_my,
    uint count,
    threadgroup half* staged0,
    threadgroup half* staged1,
    Extra extra,
    uint sg,
    uint lane) {
  constexpr uint ROW_BLOCKS = TILED_ROWS / TILED_BLOCK;
  constexpr uint TOTAL_CHUNKS = uint(N) / TILED_COLUMNS;
  constexpr bool IS_TRELLIS = TiledTraits<FORMAT>::is_trellis;
  constexpr uint STREAM_LEN = IS_TRELLIS ? TILED_STREAM_CHUNKS : 1u;
  constexpr uint PAIR_GROUPS = TOTAL_CHUNKS / (2u * STREAM_LEN);
  const uint block_row = tiled_block_row(lane);
  const uint block_column = tiled_block_column(lane);

  simdgroup_matrix<float, 8, 8> acc[MY_TB][ROW_BLOCKS];
#pragma unroll
  for (int t = 0; t < MY_TB; t++) {
#pragma unroll
    for (uint r = 0u; r < ROW_BLOCKS; r++) {
      acc[t][r] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  threadgroup half* my_staged = sg == 0u ? staged0 : staged1;

  for (uint pg = 0u; pg < PAIR_GROUPS; pg++) {
    const uint my_base = pg * (2u * STREAM_LEN) + sg * STREAM_LEN;
    ushort carry = 0;
    for (uint s = 0u; s < STREAM_LEN; s++) {
      const uint my_chunk = my_base + s;
      half4 w[TILED_VECTORS];
      tiled_decode<FORMAT>(tile, my_chunk, lane, book, carry, w);
      const half scale = tiled_chunk_scale<FORMAT>(scales, my_chunk, lane);
#pragma unroll
      for (uint c = 0u; c < TILED_COLUMNS; c++) {
        my_staged[c * TILED_ROWS + lane] = w[c / 4][c % 4] * scale;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint col_base = my_chunk * TILED_COLUMNS;
#pragma unroll
      for (uint c = 0u; c < TILED_COLUMNS / TILED_BLOCK; c++) {
        const uint column = c * TILED_BLOCK;
        simdgroup_matrix<half, 8, 8> w0[ROW_BLOCKS];
#pragma unroll
        for (uint r = 0u; r < ROW_BLOCKS; r++) {
          tiled_share(w0[r]) = *reinterpret_cast<threadgroup const half2*>(
              my_staged + (column + block_row) * TILED_ROWS + r * TILED_BLOCK + block_column);
        }
#pragma unroll
        for (int t = 0; t < MY_TB; t++) {
          simdgroup_matrix<half, 8, 8> inp;
          tiled_share(inp) = *reinterpret_cast<const device half2*>(
              x + ulong(x_rows_my[t]) * uint(N) + col_base + column + block_column);
#pragma unroll
          for (uint r = 0u; r < ROW_BLOCKS; r++) {
            simdgroup_multiply_accumulate(acc[t][r], inp, w0[r], acc[t][r]);
          }
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* merge_buf = reinterpret_cast<threadgroup float*>(staged0);
  if (sg == 1u) {
#pragma unroll
    for (int t = 0; t < MY_TB; t++) {
      const uint tok = uint(t) * TILED_BLOCK + block_row;
#pragma unroll
      for (uint r = 0u; r < ROW_BLOCKS; r++) {
        const float2 totals = tiled_share(acc[t][r]);
        const uint row = r * TILED_BLOCK + block_column;
        merge_buf[tok * TILED_ROWS + row] = totals.x;
        merge_buf[tok * TILED_ROWS + row + 1] = totals.y;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
#pragma unroll
    for (int t = 0; t < MY_TB; t++) {
      const uint tok = uint(t) * TILED_BLOCK + block_row;
#pragma unroll
      for (uint r = 0u; r < ROW_BLOCKS; r++) {
        const float2 totals = tiled_share(acc[t][r]);
        const uint row = r * TILED_BLOCK + block_column;
        const float sx =
            (totals.x + merge_buf[tok * TILED_ROWS + row]) *
            tiled_row_scale<FORMAT>(scales, row);
        const float sy =
            (totals.y + merge_buf[tok * TILED_ROWS + row + 1]) *
            tiled_row_scale<FORMAT>(scales, row + 1);
        tiled_share(acc[t][r]) = float2(sx, sy);
      }
    }
    if constexpr (Extra::has_correction) {
      if (extra.active(y_offsets_my[0])) {
        for (uint kb = 0u; kb < extra.rank_size(); kb += 32u) {
          extra.stage_up(y_offsets_my[0], kb, staged1, 0u, lane);
          simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
          for (uint c = 0u; c < 4u; c++) {
            const uint col = c * TILED_BLOCK;
            simdgroup_matrix<half, 8, 8> weights[ROW_BLOCKS];
#pragma unroll
            for (uint r = 0u; r < ROW_BLOCKS; r++) {
              tiled_share(weights[r]) = *reinterpret_cast<threadgroup const half2*>(
                  staged1 + (col + block_row) * TILED_ROWS + r * TILED_BLOCK + block_column);
            }
#pragma unroll
            for (int t = 0; t < MY_TB; t++) {
              simdgroup_matrix<half, 8, 8> input;
              tiled_share(input) = extra.load_low(y_offsets_my[t], kb, col, block_column);
#pragma unroll
              for (uint r = 0u; r < ROW_BLOCKS; r++) {
                simdgroup_multiply_accumulate(acc[t][r], input, weights[r], acc[t][r]);
              }
            }
          }
          simdgroup_barrier(mem_flags::mem_threadgroup);
        }
      }
    }
#pragma unroll
    for (int t = 0; t < MY_TB; t++) {
      const uint tok = uint(t) * TILED_BLOCK + block_row;
      if (tok >= count) {
        continue;
      }
#pragma unroll
      for (uint r = 0u; r < ROW_BLOCKS; r++) {
        const float2 totals = tiled_share(acc[t][r]);
        const uint row = r * TILED_BLOCK + block_column;
        y[y_offsets_my[t] + row] = totals.x;
        y[y_offsets_my[t] + row + 1] = totals.y;
      }
    }
  }
}

template <int FORMAT, int N, int MAX_TOKENS, typename Book, typename Extra>
inline void tiled_run(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows,
    device float* y,
    const thread uint* y_offsets,
    uint count,
    threadgroup half* staged,
    Extra extra,
    uint lane) {
  if constexpr (MAX_TOKENS <= 8) {
    if (MAX_TOKENS == 1 || count == 1) {
      tiled_rows<FORMAT, N, 1>(
          tile, scales, book, x, x_rows, y, y_offsets, count, extra, lane);
    } else if (MAX_TOKENS == 2 || count == 2) {
      tiled_rows<FORMAT, N, 2>(
          tile, scales, book, x, x_rows, y, y_offsets, count, extra, lane);
    } else if (MAX_TOKENS <= 4 || count <= 4) {
      tiled_rows<FORMAT, N, 4>(
          tile, scales, book, x, x_rows, y, y_offsets, count, extra, lane);
    } else {
      tiled_rows<FORMAT, N, 8>(
          tile, scales, book, x, x_rows, y, y_offsets, count, extra, lane);
    }
  } else if (count <= 2) {
    tiled_rows<FORMAT, N, 2>(
        tile, scales, book, x, x_rows, y, y_offsets, count, extra, lane);
  } else if (count <= 8) {
    tiled_rows_blocked<FORMAT, N, 1>(
        tile, scales, book, x, x_rows, y, y_offsets, count, staged, extra, lane);
  } else if (count <= 16) {
    tiled_rows_blocked<FORMAT, N, 2>(
        tile, scales, book, x, x_rows, y, y_offsets, count, staged, extra, lane);
  } else if (count <= 24) {
    tiled_rows_blocked<FORMAT, N, 3>(
        tile, scales, book, x, x_rows, y, y_offsets, count, staged, extra, lane);
  } else {
    tiled_rows_blocked<FORMAT, N, 4>(
        tile, scales, book, x, x_rows, y, y_offsets, count, staged, extra, lane);
  }
}

template <int FORMAT, int N, typename Book, typename Extra>
inline void tiled_run_dual(
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows_my,
    device float* y,
    const thread uint* y_offsets_my,
    uint count,
    uint my_count,
    threadgroup half* staged0,
    threadgroup half* staged1,
    Extra extra,
    uint sg,
    uint lane) {
  if (count <= 32u) {
    if (count <= 8u) {
      tiled_rows_dual_splitk<FORMAT, N, 1>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, count, staged0, staged1,
          extra, sg, lane);
    } else if (count <= 16u) {
      tiled_rows_dual_splitk<FORMAT, N, 2>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, count, staged0, staged1,
          extra, sg, lane);
    } else if (count <= 24u) {
      tiled_rows_dual_splitk<FORMAT, N, 3>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, count, staged0, staged1,
          extra, sg, lane);
    } else {
      tiled_rows_dual_splitk<FORMAT, N, 4>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, count, staged0, staged1,
          extra, sg, lane);
    }
  } else {
    if (my_count <= 8u) {
      tiled_rows_dual_bm64<FORMAT, N, 1>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, my_count, staged0,
          staged1, extra, sg, lane);
    } else if (my_count <= 16u) {
      tiled_rows_dual_bm64<FORMAT, N, 2>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, my_count, staged0,
          staged1, extra, sg, lane);
    } else if (my_count <= 24u) {
      tiled_rows_dual_bm64<FORMAT, N, 3>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, my_count, staged0,
          staged1, extra, sg, lane);
    } else {
      tiled_rows_dual_bm64<FORMAT, N, 4>(
          tile, scales, book, x, x_rows_my, y, y_offsets_my, my_count, staged0,
          staged1, extra, sg, lane);
    }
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
      tiled_run<FORMAT, N, MAX_TOKENS>(                                         \
          tile, scales, book, x, x_rows, y, y_offsets, count, staged, extra, \
          lane);                                                                \
    }                                                                           \
    break;

template <int FORMATS, int N, int MAX_TOKENS, typename Book, typename Extra>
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
    threadgroup half* staged,
    Extra extra,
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

#define MLX_AIR_TILED_DUAL_CASE(FORMAT)                                         \
  case FORMAT:                                                                  \
    if ((FORMATS & (1 << FORMAT)) != 0) {                                       \
      tiled_run_dual<FORMAT, N>(                                                \
          tile, scales, book, x, x_rows_my, y, y_offsets_my, count, my_count,   \
          staged0, staged1, extra, sg, lane);                                   \
    }                                                                           \
    break;

template <int FORMATS, int N, typename Book, typename Extra>
inline void tiled_dispatch_dual(
    uint format,
    const device uchar* tile,
    const device half* scales,
    Book book,
    const device half* x,
    const thread uint* x_rows_my,
    device float* y,
    const thread uint* y_offsets_my,
    uint count,
    uint my_count,
    threadgroup half* staged0,
    threadgroup half* staged1,
    Extra extra,
    uint sg,
    uint lane) {
  switch (int(format)) {
    MLX_AIR_TILED_DUAL_CASE(TILED_LEVELS3)
    MLX_AIR_TILED_DUAL_CASE(TILED_LEVELS4)
    MLX_AIR_TILED_DUAL_CASE(TILED_LEVELS5)
    MLX_AIR_TILED_DUAL_CASE(TILED_TRELLIS4)
    MLX_AIR_TILED_DUAL_CASE(TILED_TRELLIS5)
    MLX_AIR_TILED_DUAL_CASE(TILED_TRELLIS6)
    MLX_AIR_TILED_DUAL_CASE(TILED_TRELLIS7)
    MLX_AIR_TILED_DUAL_CASE(TILED_TRELLIS8)
    default:
      break;
  }
}

#undef MLX_AIR_TILED_DUAL_CASE

template <int FORMATS, int N, int MAX_TOKENS, typename Book, typename Meta, typename Extra>
inline void tiled_dense(
    const device uchar* codes,
    const device half* scales,
    const device uint* descriptors,
    Book book,
    const device half* x,
    Meta meta,
    device float* y,
    threadgroup half* staged,
    Extra extra,
    uint unit,
    uint index,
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
  tiled_dispatch<FORMATS, N, MAX_TOKENS>(
      descriptor[0], codes + ulong(descriptor[1]) * 64, scales + descriptor[2], book,
      x, x_rows, y, y_offsets, count, staged, extra, lane);
}

template <int FORMATS, int N, typename Book, typename Meta, typename Extra>
inline void tiled_dense_dual(
    const device uchar* codes,
    const device half* scales,
    const device uint* descriptors,
    Book book,
    const device half* x,
    Meta meta,
    device float* y,
    threadgroup half* staged0,
    threadgroup half* staged1,
    Extra extra,
    uint unit,
    uint index,
    uint sg,
    uint lane) {
  const uint tokens = meta[0];
  const uint total_rows = meta[1];
  if (index >= meta[2]) {
    return;
  }
  const device uint* descriptor = descriptors + index * TILED_DESCRIPTOR;
  const uint first = unit * 64u;
  const uint count = min(64u, tokens - first);
  const uint my_base = (count > 32u && sg == 1u) ? 32u : 0u;
  const uint my_count = count > 32u ? (sg == 0u ? 32u : count - 32u) : count;
  const uint br = tiled_block_row(lane);
  uint x_rows_my[4];
  uint y_offsets_my[4];
#pragma unroll
  for (uint i = 0u; i < 4u; i++) {
    const uint token = first + my_base + min(i * TILED_BLOCK + br, my_count - 1u);
    x_rows_my[i] = descriptor[4] * tokens + token;
    y_offsets_my[i] = token * total_rows + descriptor[3];
  }
  tiled_dispatch_dual<FORMATS, N>(
      descriptor[0], codes + ulong(descriptor[1]) * 64, scales + descriptor[2], book,
      x, x_rows_my, y, y_offsets_my, count, my_count, staged0, staged1, extra, sg,
      lane);
}

template <
    int FORMATS,
    int N,
    int MAX_TOKENS,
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
    threadgroup half* staged,
    uint unit,
    uint index,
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
  tiled_dispatch<FORMATS, N, MAX_TOKENS>(
      format, tile, scales + ulong(expert) * rows + index * TILED_ROWS, book, x, x_rows,
      y, y_offsets, count, staged, TiledPlain{}, lane);
}

template <
    int FORMATS,
    int N,
    int SIDE,
    typename Book,
    typename Experts,
    typename Order,
    typename Units,
    typename Layout,
    typename Meta>
inline void tiled_expert_dual(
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
    threadgroup half* staged0,
    threadgroup half* staged1,
    uint unit,
    uint index,
    uint sg,
    uint lane) {
  const uint slots = meta[0];
  const uint rows = meta[1];
  const uint x_div = meta[2];
  const uint start = units[unit];
  if (start >= slots || index * TILED_ROWS >= rows) {
    return;
  }
  const uint end = unit + 1u < unit_count ? min(units[unit + 1u], slots) : slots;
  const uint count = end - start;
  const uint expert = experts[order[start]];
  const uint format = layout[expert * 4u + uint(SIDE)];
  const uint tile_bytes = format * uint(N) / 32u * TILED_ROWS;
  const device uchar* tile =
      codes + ulong(layout[expert * 4u + 2u + uint(SIDE)]) + ulong(index) * tile_bytes;
  const uint my_base = (count > 32u && sg == 1u) ? 32u : 0u;
  const uint my_count = count > 32u ? (sg == 0u ? 32u : count - 32u) : count;
  const uint br = tiled_block_row(lane);
  uint x_rows_my[4];
  uint y_offsets_my[4];
#pragma unroll
  for (uint i = 0u; i < 4u; i++) {
    const uint slot = order[start + my_base + min(i * TILED_BLOCK + br, my_count - 1u)];
    x_rows_my[i] = slot / x_div;
    y_offsets_my[i] = slot * rows + index * TILED_ROWS;
  }
  tiled_dispatch_dual<FORMATS, N>(
      format, tile, scales + ulong(expert) * rows + index * TILED_ROWS, book, x,
      x_rows_my, y, y_offsets_my, count, my_count, staged0, staged1, TiledPlain{},
      sg, lane);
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
