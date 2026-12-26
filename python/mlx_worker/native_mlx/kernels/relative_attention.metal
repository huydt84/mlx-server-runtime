#pragma once

#include "kv_codec.metal"
#include "paged_decode.metal"

namespace mlx_air {

template <typename P, int KV_HEADS, int HEAD_DIM, int PAGE_SIZE>
inline const device P* kv_row(
    const device P* pages, uint page, uint slot, uint kind, uint kv_head) {
  constexpr uint WIDTH = KVRow<P, HEAD_DIM>::width;
  const ulong token = ulong(page) * uint(PAGE_SIZE) + slot;
  return pages + (token * uint(2 * KV_HEADS) + kind * uint(KV_HEADS) + kv_head) * WIDTH;
}

template <int SIMDGROUPS, int SPLITS, int GQA, int EPL, int HEAD_DIM>
inline void merge_simdgroups(
    thread const OnlineSoftmax* state,
    thread const float (*o)[EPL],
    device float* out,
    device float* partial_out,
    device float* partial_max,
    device float* partial_sum,
    threadgroup PagedDecodeScratch<SIMDGROUPS, GQA, HEAD_DIM>& scratch,
    uint first_head,
    uint split,
    uint simd,
    uint lane,
    uint tid) {
  for (int g = 0; g < GQA; g++) {
    if (lane == 0) {
      scratch.maxes[g * SIMDGROUPS + simd] = state[g].max_score;
      scratch.sums[g * SIMDGROUPS + simd] = state[g].sum_exp;
    }
    for (int i = 0; i < EPL; i++) {
      scratch.outputs[(simd * GQA + g) * HEAD_DIM + lane * EPL + i] = o[g][i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint e = tid; e < GQA * HEAD_DIM; e += SIMDGROUPS * 32) {
    uint g = e / HEAD_DIM;
    float group_max = -INFINITY;
    for (int s = 0; s < SIMDGROUPS; s++) {
      group_max = max(group_max, scratch.maxes[g * SIMDGROUPS + s]);
    }
    float total = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < SIMDGROUPS; s++) {
      float factor =
          online_softmax_rescale(scratch.maxes[g * SIMDGROUPS + s], group_max);
      total += scratch.sums[g * SIMDGROUPS + s] * factor;
      acc += scratch.outputs[(s * GQA + g) * HEAD_DIM + (e % HEAD_DIM)] * factor;
    }
    if (SPLITS == 1) {
      out[first_head * HEAD_DIM + e] = total > 0.0f ? acc / total : 0.0f;
    } else {
      uint head = first_head + g;
      partial_out[(head * SPLITS + split) * HEAD_DIM + e % HEAD_DIM] = acc;
      if (e % HEAD_DIM == 0) {
        partial_max[head * SPLITS + split] = group_max;
        partial_sum[head * SPLITS + split] = total;
      }
    }
  }
}

template <int SIMDGROUPS, int SPLITS, int GQA, bool APPLY_RHT>
inline void merge_simdgroups_128(
    thread const OnlineSoftmax* state,
    thread const float4* o,
    device float* out,
    device float* partial_out,
    device float* partial_max,
    device float* partial_sum,
    threadgroup PagedDecodeScratch<SIMDGROUPS, GQA, 128>& scratch,
    uint first_head,
    uint split,
    uint simd,
    uint lane) {
  for (int g = 0; g < GQA; g++) {
    if (lane == 0) {
      scratch.maxes[g * SIMDGROUPS + simd] = state[g].max_score;
      scratch.sums[g * SIMDGROUPS + simd] = state[g].sum_exp;
    }
    reinterpret_cast<threadgroup float4*>(
        scratch.outputs + (simd * GQA + g) * 128)[lane] = o[g];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (simd == 0) {
    const float4 sv = APPLY_RHT ? kv_rht_sign4(lane) : float4(1.0f);
    for (int g = 0; g < GQA; g++) {
      float group_max = -INFINITY;
      for (int s = 0; s < SIMDGROUPS; s++) {
        group_max = max(group_max, scratch.maxes[g * SIMDGROUPS + s]);
      }
      float total = 0.0f;
      float4 acc = float4(0.0f);
      for (int s = 0; s < SIMDGROUPS; s++) {
        const float factor =
            online_softmax_rescale(scratch.maxes[g * SIMDGROUPS + s], group_max);
        total += scratch.sums[g * SIMDGROUPS + s] * factor;
        acc += reinterpret_cast<threadgroup float4*>(
            scratch.outputs + (s * GQA + g) * 128)[lane] * factor;
      }
      const float4 out4 = APPLY_RHT ? (kv_wht128_4(acc, lane) * sv) : acc;
      const uint head = first_head + uint(g);
      if constexpr (SPLITS == 1) {
        reinterpret_cast<device float4*>(out + head * 128u)[lane] =
            total > 0.0f ? (out4 / total) : float4(0.0f);
      } else {
        reinterpret_cast<device float4*>(
            partial_out + (head * uint(SPLITS) + split) * 128u)[lane] = out4;
        if (lane == 0u) {
          partial_max[head * uint(SPLITS) + split] = group_max;
          partial_sum[head * uint(SPLITS) + split] = total;
        }
      }
    }
  }
}

template <
    typename P,
    int QUERY_HEADS,
    int KV_HEADS,
    int HEAD_DIM,
    int PAGE_SIZE,
    int REL_DIM,
    int EXTENT,
    int SIMDGROUPS,
    int SPLITS,
    int MIN_KEYS,
    typename Table,
    typename RowInts,
    typename TokenInts,
    typename Sinks>
inline void relative_paged_attention(
    const device float* queries,
    const device P* pages,
    Table block_tables,
    int table_width,
    RowInts bases,
    TokenInts token_rows,
    TokenInts positions,
    const device float* rel,
    const device float* rel_proj,
    Sinks sinks,
    float scale,
    int window,
    device float* out,
    device float* partial_out,
    device float* partial_max,
    device float* partial_sum,
    threadgroup PagedDecodeScratch<SIMDGROUPS, QUERY_HEADS / KV_HEADS, HEAD_DIM>&
        scratch,
    uint2 group,
    uint simd,
    uint lane,
    uint tid) {
  constexpr int EPL = HEAD_DIM / 32;
  constexpr int GQA = QUERY_HEADS / KV_HEADS;
  constexpr bool is_int8 = is_same_v<P, ushort>;
  const uint kv_head = group.x % KV_HEADS;
  const uint query = group.x / KV_HEADS;
  const uint row = uint(token_rows[query]);
  const uint split = group.y;
  const uint first_head = query * QUERY_HEADS + kv_head * GQA;

  float qv[GQA][EPL];
  float rv[GQA];
  float o[GQA][EPL];
  OnlineSoftmax state[GQA];
  for (int g = 0; g < GQA; g++) {
    const uint head = first_head + g;
    const device float* q = queries + head * HEAD_DIM + lane * EPL;
    for (int i = 0; i < EPL; i++) {
      qv[g][i] = q[i] * scale;
      o[g][i] = 0.0f;
    }
    rv[g] = int(lane) < REL_DIM ? rel[head * REL_DIM + lane] : 0.0f;
    if (simd == 0 && split == 0) {
      state[g] = OnlineSoftmax{sinks[head], 1.0f};
    } else {
      state[g] = online_softmax_init();
    }
  }

  const int position = int(positions[query]);
  const int base = int(bases[row]);
  const int length = position + 1;
  const int start = window > 0 ? max(base, length - window) : base;
  int splits = SPLITS;
  while (splits > 1 && length - start < splits * MIN_KEYS) {
    splits /= 2;
  }
  const int span = (length - start + splits - 1) / splits;
  const int split_start = start + min(int(split), splits) * span;
  const int split_end = min(length, split_start + span);
  auto table = block_tables + row * table_width;
  for (int t = split_start + int(simd); t < split_end; t += SIMDGROUPS) {
    const uint slot = uint(t - base);
    const uint page = uint(table[slot / PAGE_SIZE]);
    const uint off = slot % PAGE_SIZE;
    float k[EPL];
    float v[EPL];
    if constexpr (is_int8) {
      constexpr uint SLICE = KV_INT8_WIDTH * uint(PAGE_SIZE);
      const device ushort* k_row =
          pages + ((ulong(page) * 2u + 0u) * uint(KV_HEADS) + kv_head) * SLICE +
          off * KV_INT8_WIDTH;
      const device ushort* v_row =
          pages + ((ulong(page) * 2u + 1u) * uint(KV_HEADS) + kv_head) * SLICE +
          off * KV_INT8_WIDTH;
      const float4 kf =
          float4(char4(reinterpret_cast<const device packed_char4*>(k_row)[lane])) *
          float(as_type<half>(k_row[64]));
      const float4 vf =
          float4(char4(reinterpret_cast<const device packed_char4*>(v_row)[lane])) *
          float(as_type<half>(v_row[64]));
      k[0] = kf.x;
      k[1] = kf.y;
      k[2] = kf.z;
      k[3] = kf.w;
      v[0] = vf.x;
      v[1] = vf.y;
      v[2] = vf.z;
      v[3] = vf.w;
    } else {
      using Row = KVRow<P, HEAD_DIM>;
      const device P* k_row = kv_row<P, KV_HEADS, HEAD_DIM, PAGE_SIZE>(
          pages, page, off, 0u, kv_head);
      const device P* v_row = kv_row<P, KV_HEADS, HEAD_DIM, PAGE_SIZE>(
          pages, page, off, 1u, kv_head);
      Row::template load<EPL>(k_row, lane * EPL, k);
      Row::template load<EPL>(v_row, lane * EPL, v);
    }
    const int distance = position - t;
    const float proj = distance < EXTENT && int(lane) < REL_DIM
        ? rel_proj[distance * REL_DIM + int(lane)]
        : 0.0f;
    for (int g = 0; g < GQA; g++) {
      float score = rv[g] * proj;
      for (int i = 0; i < EPL; i++) {
        score += qv[g][i] * k[i];
      }
      float2 scales = online_softmax_push(state[g], simd_sum(score));
      for (int i = 0; i < EPL; i++) {
        o[g][i] = o[g][i] * scales.x + scales.y * v[i];
      }
    }
  }

  merge_simdgroups<SIMDGROUPS, SPLITS, GQA, EPL, HEAD_DIM>(
      state, o, out, partial_out, partial_max, partial_sum, scratch, first_head,
      split, simd, lane, tid);
}

template <
    typename P,
    int QUERY_HEADS,
    int KV_HEADS,
    int HEAD_DIM,
    int POOL_WIDTH,
    int PAGE_SIZE,
    int REL_DIM,
    int EXTENT,
    int SIMDGROUPS,
    int SPLITS,
    int MIN_KEYS,
    typename Table,
    typename RowInts,
    typename TokenInts,
    typename Sinks>
inline void blocked_relative_paged_attention(
    const device float* queries,
    const device P* pages,
    Table block_tables,
    int table_width,
    RowInts bases,
    TokenInts token_rows,
    TokenInts positions,
    const device float* rel,
    const device float* rel_proj,
    Sinks sinks,
    float scale,
    int window,
    device float* out,
    device float* partial_out,
    device float* partial_max,
    device float* partial_sum,
    threadgroup PagedDecodeScratch<SIMDGROUPS, QUERY_HEADS / KV_HEADS, HEAD_DIM>&
        scratch,
    threadgroup float4* query_words,
    threadgroup float* query_sums,
    threadgroup float* w_tg,
    threadgroup half2* lut_tg,
    uint2 group,
    uint simd,
    uint lane,
    uint tid) {
  using Row = KVRow<ushort, HEAD_DIM, POOL_WIDTH>;
  constexpr int EPL = HEAD_DIM / 32;
  constexpr int GQA = QUERY_HEADS / KV_HEADS;
  constexpr int KEYS = 32;
  constexpr int PAGES_PER_BLOCK = KEYS / PAGE_SIZE;
  constexpr uint WIDTH = Row::width;
  constexpr uint SLICE = WIDTH * uint(PAGE_SIZE);
  const uint kv_head = group.x % KV_HEADS;
  const uint query = group.x / KV_HEADS;
  const uint row = uint(token_rows[query]);
  const uint split = group.y;
  const uint first_head = query * QUERY_HEADS + kv_head * GQA;

  const int position = int(positions[query]);
  const int base = int(bases[row]);
  const int length = position + 1;
  const int start = window > 0 ? max(base, length - window) : base;
  int splits = SPLITS;
  while (splits > 1 && length - start < splits * MIN_KEYS) {
    splits /= 2;
  }
  const int total_blocks = (length - base + KEYS - 1) / KEYS;
  const int start_block = (start - base) / KEYS;
  const int span_blocks = (total_blocks - start_block + splits - 1) / splits;
  const int block_begin = start_block + min(int(split), splits) * span_blocks;
  const int block_end = min(total_blocks, block_begin + span_blocks);
  auto table = block_tables + row * table_width;
  threadgroup float* my_w = w_tg + simd * uint(KEYS * GQA);

  if constexpr (Row::is_rht4 || Row::is_rht3) {
    threadgroup half4* q_words_h = reinterpret_cast<threadgroup half4*>(query_words);
    if constexpr (Row::is_rht3) {
      for (uint i = tid; i < 64u; i += uint(SIMDGROUPS * 32)) {
        lut_tg[i] = half2(KV_LLOYD3[i & 7u], KV_LLOYD3[(i >> 3u) & 7u]);
      }
    }
    if (simd == 0u) {
      const float4 sk = kv_rht_sign4(lane);
      for (int g = 0; g < GQA; g++) {
        const device float4* qp = reinterpret_cast<const device float4*>(
            queries + (first_head + uint(g)) * 128u);
        const float4 qv = kv_wht128_4(qp[lane] * sk, lane) * scale;
        q_words_h[lane * uint(GQA) + uint(g)] = half4(qv);
        if constexpr (Row::is_rht4) {
          const float s = simd_sum(qv.x + qv.y + qv.z + qv.w);
          if (lane == 0u) {
            query_sums[g] = -7.5f * s;
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 o[GQA];
    OnlineSoftmax state[GQA];
    for (int g = 0; g < GQA; g++) {
      o[g] = float4(0.0f);
      state[g] = simd == 0u && split == 0u
          ? OnlineSoftmax{sinks[first_head + uint(g)], 1.0f}
          : online_softmax_init();
    }

    const uint v_w0_row = (lane * 3u) >> 2u;
    const uint v_shift = (lane * 12u) & 15u;

    for (int blk = block_begin + int(simd); blk < block_end; blk += SIMDGROUPS) {
      const int p0_idx = blk * PAGES_PER_BLOCK;
      const int t0 = base + blk * KEYS;
      const int t = t0 + int(lane);
      uint page_ids[PAGES_PER_BLOCK];
#pragma unroll
      for (int p = 0; p < PAGES_PER_BLOCK; p++) {
        const bool has_page = (t0 + p * PAGE_SIZE) < length;
        page_ids[p] = has_page ? uint(table[p0_idx + p]) : uint(table[p0_idx]);
      }

      float score[GQA];
      if (t >= start && t < length) {
        const uint pg = page_ids[lane / uint(PAGE_SIZE)];
        const uint off = lane % uint(PAGE_SIZE);
        const device ushort* ks =
            pages + ((ulong(pg) * 2u + 0u) * uint(KV_HEADS) + kv_head) * SLICE;
        float4 acc[GQA];
        for (int g = 0; g < GQA; g++) {
          acc[g] = float4(0.0f);
        }
        if constexpr (Row::is_rht4) {
          const device ushort* k_row = ks + off * KV_RHT4_WIDTH;
          const device packed_ushort4* kw =
              reinterpret_cast<const device packed_ushort4*>(k_row);
          for (uint sub = 0u; sub < 8u; sub++) {
            const ushort4 w = ushort4(kw[sub]);
            const uint wb = sub * 4u;
            const half4 c0 = half4((ushort4(w.x) >> ushort4(0, 4, 8, 12)) & 15);
            const half4 c1 = half4((ushort4(w.y) >> ushort4(0, 4, 8, 12)) & 15);
            const half4 c2 = half4((ushort4(w.z) >> ushort4(0, 4, 8, 12)) & 15);
            const half4 c3 = half4((ushort4(w.w) >> ushort4(0, 4, 8, 12)) & 15);
#pragma unroll
            for (int g = 0; g < GQA; g++) {
              half4 part = q_words_h[(wb + 0u) * uint(GQA) + uint(g)] * c0;
              part = fma(q_words_h[(wb + 1u) * uint(GQA) + uint(g)], c1, part);
              part = fma(q_words_h[(wb + 2u) * uint(GQA) + uint(g)], c2, part);
              part = fma(q_words_h[(wb + 3u) * uint(GQA) + uint(g)], c3, part);
              acc[g] += float4(part);
            }
          }
          const float step = float(as_type<half>(k_row[32]));
          for (int g = 0; g < GQA; g++) {
            score[g] =
                ((acc[g].x + acc[g].y + acc[g].z + acc[g].w) + query_sums[g]) * step;
          }
        } else if constexpr (Row::is_rht3) {
          const device ushort* k_row = ks + off * KV_RHT3_WIDTH;
          const device packed_ushort2* kw =
              reinterpret_cast<const device packed_ushort2*>(k_row);
          for (uint grp = 0u; grp < 4u; grp++) {
            const ushort2 p0 = ushort2(kw[grp * 3u + 0u]);
            const ushort2 p1 = ushort2(kw[grp * 3u + 1u]);
            const ushort2 p2 = ushort2(kw[grp * 3u + 2u]);
            const uint w0 = uint(p0.x) | (uint(p0.y) << 16u);
            const uint w1 = uint(p1.x) | (uint(p1.y) << 16u);
            const uint w2 = uint(p2.x) | (uint(p2.y) << 16u);
            const uint wb = grp * 8u;
            const half4 c0 = half4(lut_tg[w0 & 63u], lut_tg[(w0 >> 6u) & 63u]);
            const half4 c1 =
                half4(lut_tg[(w0 >> 12u) & 63u], lut_tg[(w0 >> 18u) & 63u]);
            const half4 c2 = half4(
                lut_tg[(w0 >> 24u) & 63u],
                lut_tg[((w0 >> 30u) | (w1 << 2u)) & 63u]);
            const half4 c3 =
                half4(lut_tg[(w1 >> 4u) & 63u], lut_tg[(w1 >> 10u) & 63u]);
#pragma unroll
            for (int g = 0; g < GQA; g++) {
              half4 part = q_words_h[(wb + 0u) * uint(GQA) + uint(g)] * c0;
              part = fma(q_words_h[(wb + 1u) * uint(GQA) + uint(g)], c1, part);
              part = fma(q_words_h[(wb + 2u) * uint(GQA) + uint(g)], c2, part);
              part = fma(q_words_h[(wb + 3u) * uint(GQA) + uint(g)], c3, part);
              acc[g] += float4(part);
            }
            const half4 c4 =
                half4(lut_tg[(w1 >> 16u) & 63u], lut_tg[(w1 >> 22u) & 63u]);
            const half4 c5 = half4(
                lut_tg[((w1 >> 28u) | (w2 << 4u)) & 63u],
                lut_tg[(w2 >> 2u) & 63u]);
            const half4 c6 =
                half4(lut_tg[(w2 >> 8u) & 63u], lut_tg[(w2 >> 14u) & 63u]);
            const half4 c7 =
                half4(lut_tg[(w2 >> 20u) & 63u], lut_tg[(w2 >> 26u) & 63u]);
#pragma unroll
            for (int g = 0; g < GQA; g++) {
              half4 part = q_words_h[(wb + 4u) * uint(GQA) + uint(g)] * c4;
              part = fma(q_words_h[(wb + 5u) * uint(GQA) + uint(g)], c5, part);
              part = fma(q_words_h[(wb + 6u) * uint(GQA) + uint(g)], c6, part);
              part = fma(q_words_h[(wb + 7u) * uint(GQA) + uint(g)], c7, part);
              acc[g] += float4(part);
            }
          }
          const float step = float(as_type<half>(k_row[24]));
          for (int g = 0; g < GQA; g++) {
            score[g] = (acc[g].x + acc[g].y + acc[g].z + acc[g].w) * step;
          }
        }
        const int distance = position - t;
        if (distance < EXTENT) {
          const device float* proj = rel_proj + distance * REL_DIM;
          for (int g = 0; g < GQA; g++) {
            const device float* r = rel + (first_head + uint(g)) * REL_DIM;
            for (int i = 0; i < REL_DIM; i++) {
              score[g] += r[i] * proj[i];
            }
          }
        }
      } else {
        for (int g = 0; g < GQA; g++) {
          score[g] = -INFINITY;
        }
      }

      for (int g = 0; g < GQA; g++) {
        const float peak = max(state[g].max_score, simd_max(score[g]));
        const float decay = online_softmax_rescale(state[g].max_score, peak);
        const float w = score[g] > -INFINITY ? fast::exp(score[g] - peak) : 0.0f;
        state[g].sum_exp = state[g].sum_exp * decay + simd_sum(w);
        state[g].max_score = peak;
        o[g] *= decay;
        my_w[lane * uint(GQA) + uint(g)] = w;
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      for (int p = 0; p < PAGES_PER_BLOCK; p++) {
        const int p_tok0 = t0 + p * PAGE_SIZE;
        if (p_tok0 >= length) {
          break;
        }
        const uint pg = page_ids[p];
        const device ushort* vp =
            pages + ((ulong(pg) * 2u + 1u) * uint(KV_HEADS) + kv_head) * SLICE;
        if constexpr (Row::is_rht4) {
          for (int chunk = 0; chunk < PAGE_SIZE; chunk += 8) {
            const uint base_lane = uint(p * PAGE_SIZE + chunk);
            const uint4 vw = *reinterpret_cast<const device uint4*>(
                vp + lane * uint(PAGE_SIZE) + uint(chunk));
            const uint4 vs = *reinterpret_cast<const device uint4*>(
                vp + 32u * uint(PAGE_SIZE) + uint(chunk));
            ushort v_w[8];
            half v_s[8];
            unpack_uint4_to_ushort8(vw, v_w);
            unpack_uint4_to_half8(vs, v_s);
#pragma unroll
            for (int u = 0; u < 8; u++) {
              const float step = float(v_s[u]);
              threadgroup const float* wt = my_w + (base_lane + uint(u)) * uint(GQA);
              const float4 vf = float4(
                  half4((ushort4(v_w[u]) >> ushort4(0, 4, 8, 12)) & 15) - 7.5h);
#pragma unroll
              for (int g = 0; g < GQA; g++) {
                o[g] = fma(wt[g] * step, vf, o[g]);
              }
            }
          }
        } else if constexpr (Row::is_rht3) {
          for (int chunk = 0; chunk < PAGE_SIZE; chunk += 8) {
            const uint base_lane = uint(p * PAGE_SIZE + chunk);
            const uint4 vw0 = *reinterpret_cast<const device uint4*>(
                vp + v_w0_row * uint(PAGE_SIZE) + uint(chunk));
            ushort u0[8];
            unpack_uint4_to_ushort8(vw0, u0);
            ushort u1[8];
            if (v_shift > 4u) {
              const uint4 vw1 = *reinterpret_cast<const device uint4*>(
                  vp + (v_w0_row + 1u) * uint(PAGE_SIZE) + uint(chunk));
              unpack_uint4_to_ushort8(vw1, u1);
            }
            const uint4 vs = *reinterpret_cast<const device uint4*>(
                vp + 24u * uint(PAGE_SIZE) + uint(chunk));
            half v_s[8];
            unpack_uint4_to_half8(vs, v_s);
#pragma unroll
            for (int u = 0; u < 8; u++) {
              const uint q12 = v_shift <= 4u
                  ? ((uint(u0[u]) >> v_shift) & 0xFFFu)
                  : (((uint(u0[u]) >> v_shift) | (uint(u1[u]) << (16u - v_shift))) & 0xFFFu);
              const float4 vf =
                  float4(half4(lut_tg[q12 & 63u], lut_tg[(q12 >> 6u) & 63u]));
              const float step = float(v_s[u]);
              threadgroup const float* wt = my_w + (base_lane + uint(u)) * uint(GQA);
#pragma unroll
              for (int g = 0; g < GQA; g++) {
                o[g] = fma(wt[g] * step, vf, o[g]);
              }
            }
          }
        }
      }
    }

    merge_simdgroups_128<SIMDGROUPS, SPLITS, GQA, true>(
        state, o, out, partial_out, partial_max, partial_sum, scratch, first_head,
        split, simd, lane);
    return;
  }

  for (uint i = tid; i < uint(GQA * HEAD_DIM / 4); i += SIMDGROUPS * 32) {
    const uint g = i % uint(GQA);
    const device float4* q = reinterpret_cast<const device float4*>(
        queries + (first_head + g) * HEAD_DIM);
    query_words[i] = q[i / uint(GQA)] * scale;
  }
  for (uint i = tid; i < uint(GQA * HEAD_DIM / 32); i += SIMDGROUPS * 32) {
    const uint g = i % uint(GQA);
    const device float* q =
        queries + (first_head + g) * HEAD_DIM + (i / uint(GQA)) * 32u;
    float sum = 0.0f;
    for (int e = 0; e < 32; e++) {
      sum += q[e];
    }
    query_sums[i] = -7.5f * sum * scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float o[GQA][EPL];
  OnlineSoftmax state[GQA];
  for (int g = 0; g < GQA; g++) {
    for (int i = 0; i < EPL; i++) {
      o[g][i] = 0.0f;
    }
    state[g] = simd == 0 && split == 0 ? OnlineSoftmax{sinks[first_head + g], 1.0f}
                                       : online_softmax_init();
  }

  const uint v_word = (lane * uint(EPL)) / KV_WORD;
  const uint v_shift = 4u * ((lane * uint(EPL)) % KV_WORD);
  const uint v_group = (lane * uint(EPL)) / KV_GROUP;

  for (int blk = block_begin + int(simd); blk < block_end; blk += SIMDGROUPS) {
    const int p0_idx = blk * PAGES_PER_BLOCK;
    const int t0 = base + blk * KEYS;
    const int t = t0 + int(lane);
    uint page_ids[PAGES_PER_BLOCK];
#pragma unroll
    for (int p = 0; p < PAGES_PER_BLOCK; p++) {
      const bool has_page = (t0 + p * PAGE_SIZE) < length;
      page_ids[p] = has_page ? uint(table[p0_idx + p]) : uint(table[p0_idx]);
    }

    float score[GQA];
    if (t >= start && t < length) {
      const uint pg = page_ids[lane / uint(PAGE_SIZE)];
      const uint off = lane % uint(PAGE_SIZE);
      const device ushort* key =
          pages + ((ulong(pg) * 2u + 0u) * uint(KV_HEADS) + kv_head) * SLICE +
          off * WIDTH;
      Row::template dot<GQA>(key, query_words, query_sums, score);
      const int distance = position - t;
      if (distance < EXTENT) {
        const device float* proj = rel_proj + distance * REL_DIM;
        for (int g = 0; g < GQA; g++) {
          const device float* r = rel + (first_head + uint(g)) * REL_DIM;
          for (int i = 0; i < REL_DIM; i++) {
            score[g] += r[i] * proj[i];
          }
        }
      }
    } else {
      for (int g = 0; g < GQA; g++) {
        score[g] = -INFINITY;
      }
    }

    for (int g = 0; g < GQA; g++) {
      const float peak = max(state[g].max_score, simd_max(score[g]));
      const float decay = online_softmax_rescale(state[g].max_score, peak);
      const float w = score[g] > -INFINITY ? fast::exp(score[g] - peak) : 0.0f;
      state[g].sum_exp = state[g].sum_exp * decay + simd_sum(w);
      state[g].max_score = peak;
      for (int i = 0; i < EPL; i++) {
        o[g][i] *= decay;
      }
      my_w[lane * uint(GQA) + uint(g)] = w;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (int p = 0; p < PAGES_PER_BLOCK; p++) {
      if (t0 + p * PAGE_SIZE >= length) {
        break;
      }
      const uint pg = page_ids[p];
      const device ushort* vp =
          pages + ((ulong(pg) * 2u + 1u) * uint(KV_HEADS) + kv_head) * SLICE;
      for (int chunk = 0; chunk < PAGE_SIZE; chunk += 8) {
        const uint base_lane = uint(p * PAGE_SIZE + chunk);
        const uint4 vw = *reinterpret_cast<const device uint4*>(
            vp + v_word * uint(PAGE_SIZE) + uint(chunk));
        const uint4 vs = *reinterpret_cast<const device uint4*>(
            vp + (Row::codes + v_group) * uint(PAGE_SIZE) + uint(chunk));
        ushort v_w[8];
        half v_s[8];
        unpack_uint4_to_ushort8(vw, v_w);
        unpack_uint4_to_half8(vs, v_s);
#pragma unroll
        for (int u = 0; u < 8; u++) {
          const float step = float(v_s[u]);
          threadgroup const float* wt = my_w + (base_lane + uint(u)) * uint(GQA);
          if constexpr (EPL == 4) {
            const float4 vf = float4(
                half4((ushort4(v_w[u]) >> ushort4(0, 4, 8, 12)) & 15) - 7.5h);
#pragma unroll
            for (int g = 0; g < GQA; g++) {
              const float ws = wt[g] * step;
              o[g][0] = fma(ws, vf.x, o[g][0]);
              o[g][1] = fma(ws, vf.y, o[g][1]);
              o[g][2] = fma(ws, vf.z, o[g][2]);
              o[g][3] = fma(ws, vf.w, o[g][3]);
            }
          } else {
            const uint shifted = uint(v_w[u]) >> v_shift;
            float vf[EPL];
#pragma unroll
            for (int i = 0; i < EPL; i++) {
              vf[i] = float((shifted >> (4u * uint(i))) & 15u) - 7.5f;
            }
#pragma unroll
            for (int g = 0; g < GQA; g++) {
              const float ws = wt[g] * step;
#pragma unroll
              for (int i = 0; i < EPL; i++) {
                o[g][i] = fma(ws, vf[i], o[g][i]);
              }
            }
          }
        }
      }
    }
  }

  merge_simdgroups<SIMDGROUPS, SPLITS, GQA, EPL, HEAD_DIM>(
      state, o, out, partial_out, partial_max, partial_sum, scratch, first_head,
      split, simd, lane, tid);
}

inline uint rel_fa_row(uint lane) {
  return ((lane >> 4) & 1u) * 4u + ((lane >> 1) & 3u);
}

inline uint rel_fa_col(uint lane) {
  return ((lane >> 3) & 1u) * 4u + (lane & 1u) * 2u;
}

template <typename T>
inline thread vec<T, 2>& rel_fa_share(thread simdgroup_matrix<T, 8, 8>& m) {
  return reinterpret_cast<thread vec<T, 2>&>(m.thread_elements());
}

inline float rel_fa_row_max(float v) {
  v = max(v, simd_shuffle_xor(v, 1u));
  v = max(v, simd_shuffle_xor(v, 8u));
  return v;
}

inline float rel_fa_row_sum(float v) {
  v += simd_shuffle_xor(v, 1u);
  v += simd_shuffle_xor(v, 8u);
  return v;
}

template <
    typename P,
    int QUERY_HEADS,
    int KV_HEADS,
    int HEAD_DIM,
    int POOL_WIDTH,
    int PAGE_SIZE,
    int REL_DIM,
    int EXTENT,
    int Q_GROUPS,
    typename Table,
    typename Bases,
    typename Blocks,
    typename Sinks>
inline void flash_relative_paged_attention(
    const device float* queries,
    const device P* pages,
    Table block_tables,
    int table_width,
    Bases bases,
    Blocks q_blocks,
    const device float* rel,
    const device float* rel_proj,
    Sinks sinks,
    float scale,
    int window,
    device float* out,
    threadgroup half* k_tile,
    threadgroup half* v_tile,
    threadgroup half* rp_tile,
    uint2 group,
    uint sg,
    uint lane,
    uint tid) {
  using Row = KVRow<P, HEAD_DIM, POOL_WIDTH>;
  constexpr uint BK = 32u;
  constexpr uint GQA = uint(QUERY_HEADS) / uint(KV_HEADS);
  constexpr uint THREADS = uint(Q_GROUPS) * GQA * 32u;
  constexpr uint D_BLOCKS = uint(HEAD_DIM) / 8u;
  constexpr uint D4_COUNT = uint(HEAD_DIM) / 4u;
  constexpr uint K_BLOCKS = BK / 8u;
  constexpr uint K_STRIDE = BK + 8u;
  constexpr uint V_STRIDE = uint(HEAD_DIM) + 8u;

  const uint blk = group.x;
  const uint kv_head = group.y;
  const uint sg_q = sg / GQA;
  const uint g = sg % GQA;
  const uint q_head = kv_head * GQA + g;

  const uint tok_start = uint(q_blocks[blk * 4u + 0u]);
  const uint q_count = uint(q_blocks[blk * 4u + 1u]);
  const uint row = uint(q_blocks[blk * 4u + 2u]);
  const int pos0 = q_blocks[blk * 4u + 3u];
  const int base = bases[row];

  const uint br = rel_fa_row(lane);
  const uint bc = rel_fa_col(lane);
  const uint local_q = sg_q * 8u + br;
  const uint q_idx = tok_start + min(local_q, q_count - 1u);
  const int q_pos = pos0 + int(local_q);
  const bool q_valid = local_q < q_count;

  const device float* q_ptr =
      queries + (ulong(q_idx) * uint(QUERY_HEADS) + q_head) * uint(HEAD_DIM);

  half4 rel_h[REL_DIM / 4];
  const device float4* rel_ptr = reinterpret_cast<const device float4*>(
      rel + (ulong(q_idx) * uint(QUERY_HEADS) + q_head) * uint(REL_DIM));
#pragma unroll
  for (int i = 0; i < REL_DIM / 4; i++) {
    rel_h[i] = half4(rel_ptr[i]);
  }

  simdgroup_matrix<float, 8, 8> o_frag[D_BLOCKS];
#pragma unroll
  for (uint d = 0u; d < D_BLOCKS; d++) {
    o_frag[d] = simdgroup_matrix<float, 8, 8>(0.0f);
  }
  float m_val = sinks[ulong(q_idx) * uint(QUERY_HEADS) + q_head];
  float l_val = 1.0f;

  const int k_begin = window > 0 ? max(base, pos0 + 1 - window) : base;
  const int k_end = pos0 + int(q_count);
  const int q_start_window = window > 0 ? max(base, q_pos + 1 - window) : base;
  auto table = block_tables + row * table_width;

  for (int k0 = k_begin; k0 < k_end; k0 += int(BK)) {
    const uint k_tile_len = uint(min(int(BK), k_end - k0));

    for (uint elem = tid; elem < BK * D4_COUNT; elem += THREADS) {
      const uint k_local = elem / D4_COUNT;
      const uint d4 = (elem % D4_COUNT) * 4u;
      half4 kv_k = half4(0.0h);
      half4 kv_v = half4(0.0h);
      if (k_local < k_tile_len) {
        const uint slot = uint(k0 + int(k_local) - base);
        const uint page = uint(table[slot / uint(PAGE_SIZE)]);
        const uint offset = slot % uint(PAGE_SIZE);
        kv_k = Row::template load4_from_pool<KV_HEADS, PAGE_SIZE>(
            pages, page, offset, 0u, kv_head, d4);
        kv_v = Row::template load4_from_pool<KV_HEADS, PAGE_SIZE>(
            pages, page, offset, 1u, kv_head, d4);
      }
      k_tile[(d4 + 0u) * K_STRIDE + k_local] = kv_k.x;
      k_tile[(d4 + 1u) * K_STRIDE + k_local] = kv_k.y;
      k_tile[(d4 + 2u) * K_STRIDE + k_local] = kv_k.z;
      k_tile[(d4 + 3u) * K_STRIDE + k_local] = kv_k.w;
      *reinterpret_cast<threadgroup half4*>(v_tile + k_local * V_STRIDE + d4) = kv_v;
    }

    const int d_min = max(0, pos0 - (k0 + int(k_tile_len) - 1));
    const int d_max = min(EXTENT - 1, (pos0 + int(q_count) - 1) - k0);
    const bool has_rel = d_min <= d_max;
    if (has_rel) {
      const uint d_count = uint(d_max - d_min + 1);
      for (uint idx = tid; idx < d_count * uint(REL_DIM); idx += THREADS) {
        uint dd = idx / uint(REL_DIM);
        uint rr = idx % uint(REL_DIM);
        rp_tile[idx] = half(rel_proj[(uint(d_min) + dd) * uint(REL_DIM) + rr]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> s_frag[K_BLOCKS];
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      s_frag[kb] = simdgroup_matrix<float, 8, 8>(0.0f);
    }
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      simdgroup_matrix<half, 8, 8> q_frag;
      const uint q_col = d * 8u + bc;
      rel_fa_share(q_frag) = half2(q_ptr[q_col] * scale, q_ptr[q_col + 1u] * scale);
      const uint d_row = d * 8u + br;
#pragma unroll
      for (uint kb = 0u; kb < K_BLOCKS; kb++) {
        simdgroup_matrix<half, 8, 8> k_frag;
        rel_fa_share(k_frag) = *reinterpret_cast<threadgroup const half2*>(
            k_tile + d_row * K_STRIDE + kb * 8u + bc);
        simdgroup_multiply_accumulate(s_frag[kb], q_frag, k_frag, s_frag[kb]);
      }
    }

    float m_tile = -INFINITY;
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      float2 sv = rel_fa_share(s_frag[kb]);
      const int t0 = k0 + int(kb * 8u + bc);
      const int t1 = t0 + 1;
      const bool v0 = (t0 >= q_start_window) && (t0 <= q_pos);
      const bool v1 = (t1 >= q_start_window) && (t1 <= q_pos);
      if (has_rel) {
        if (v0) {
          const int dist0 = q_pos - t0;
          if (dist0 < EXTENT) {
            threadgroup const half4* rp0 = reinterpret_cast<threadgroup const half4*>(
                rp_tile + uint(dist0 - d_min) * uint(REL_DIM));
            half4 acc = rel_h[0] * rp0[0];
#pragma unroll
            for (int i = 1; i < REL_DIM / 4; i++) {
              acc = fma(rel_h[i], rp0[i], acc);
            }
            sv.x += float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w);
          }
        }
        if (v1) {
          const int dist1 = q_pos - t1;
          if (dist1 < EXTENT) {
            threadgroup const half4* rp1 = reinterpret_cast<threadgroup const half4*>(
                rp_tile + uint(dist1 - d_min) * uint(REL_DIM));
            half4 acc = rel_h[0] * rp1[0];
#pragma unroll
            for (int i = 1; i < REL_DIM / 4; i++) {
              acc = fma(rel_h[i], rp1[i], acc);
            }
            sv.y += float(acc.x) + float(acc.y) + float(acc.z) + float(acc.w);
          }
        }
      }
      sv.x = v0 ? sv.x : -INFINITY;
      sv.y = v1 ? sv.y : -INFINITY;
      rel_fa_share(s_frag[kb]) = sv;
      m_tile = max(m_tile, max(sv.x, sv.y));
    }
    m_tile = rel_fa_row_max(m_tile);

    const float m_new = max(m_val, m_tile);
    const float alpha = m_new == m_val ? 1.0f : exp(m_val - m_new);
    l_val *= alpha;
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      rel_fa_share(o_frag[d]) *= alpha;
    }
    simdgroup_matrix<half, 8, 8> p_frag[K_BLOCKS];
    float l_tile = 0.0f;
#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      float2 sv = rel_fa_share(s_frag[kb]);
      float2 pv = float2(
          sv.x > -INFINITY ? exp(sv.x - m_new) : 0.0f,
          sv.y > -INFINITY ? exp(sv.y - m_new) : 0.0f);
      l_tile += pv.x + pv.y;
      rel_fa_share(p_frag[kb]) = half2(pv);
    }
    l_val += rel_fa_row_sum(l_tile);
    m_val = m_new;

#pragma unroll
    for (uint kb = 0u; kb < K_BLOCKS; kb++) {
      const uint k_row = kb * 8u + br;
#pragma unroll
      for (uint d = 0u; d < D_BLOCKS; d++) {
        simdgroup_matrix<half, 8, 8> v_frag;
        rel_fa_share(v_frag) = *reinterpret_cast<threadgroup const half2*>(
            v_tile + k_row * V_STRIDE + d * 8u + bc);
        simdgroup_multiply_accumulate(o_frag[d], p_frag[kb], v_frag, o_frag[d]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (q_valid) {
    const float inv_l = l_val > 0.0f ? (1.0f / l_val) : 0.0f;
    device float* o_ptr =
        out + (ulong(q_idx) * uint(QUERY_HEADS) + q_head) * uint(HEAD_DIM);
#pragma unroll
    for (uint d = 0u; d < D_BLOCKS; d++) {
      float2 ov = rel_fa_share(o_frag[d]) * inv_l;
      uint col = d * 8u + bc;
      o_ptr[col] = ov.x;
      o_ptr[col + 1u] = ov.y;
    }
  }
}

}
