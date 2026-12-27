# 0023. Quantized KV (4-bit and 3-bit RHT-128 + INT8 window) for windowed models

- Status: Accepted
- Date: 2026-12-26 (amended 2026-12-27)

## Context

Inkling-2-Mini and Neutrino-2 run 48 attention visits, and 40 of them keep only
1,024 tokens. The other 8 keep the whole context: 32 KiB per token in float16,
or 4 GiB at 131,072 tokens. Fermion Research's runtime compresses this cache
(Fermion-KV), but its method is closed, so this design is our own.

Formats were compared by quantizing the 8 visits on 4,096 tokens of a reference
page and a Python file. KL is against float16, and lower is better:

| Format | KL | Top token equal |
| --- | ---: | ---: |
| 4 bits, one step per 128 values | 0.0125 | 96.2% |
| 4 bits, one step per 32 values | 0.0093 | 96.8% |
| 4 bits, minimum and maximum per 128 values | 0.0098 | 97.1% |
| 4 bits, Hadamard rotation, one step per 128 values | 0.0082 | 97.0% |
| 4-bit keys and 3-bit values, Hadamard rotation | 0.0107 | 96.8% |

Smaller keys alone did not make decoding fast. The existing single-pass
float16 kernel took 9.3 ms per token for the 8 visits at 65,536 tokens in 4 bits
and 9.7 ms in float16. A first blocked kernel (`blocked_relative_paged_attention`
over the original `(pages, page_size, 2, kv_heads, width)` layout) lowered the
8 visits at 60,000 tokens from 8.55 ms (16-bit, 230 GB/s) to 5.77–6.05 ms, but
that was still only 91–97 GB/s on an M4 Pro (273 GB/s ceiling). Decomposing that
kernel into K-only (2.82 ms) and V-only (4.21 ms) showed that the V pass spent
69% of kernel time issuing narrow 2-byte scalar `ushort` loads across strided
token rows plus 96 `simd_shuffle` broadcasts per 32 tokens.

## Decision

- **Only the global pool is quantized** (`WindowedPagedKVCacheBackend.global_bits`).
  The windowed pool has a fixed size, so compressing it saves little.
- **A row stores 4-bit codes and one float16 step per 32 values** (`quantize_kv`
  in `kv_codec.py`, `KVRow` in `kernels/kv_codec.metal`): 72 bytes instead of
  256. A rotation was slightly more accurate but adds transforms per step for
  keys, queries, and outputs. Rows are encoded independently of the step that
  appends them, so verified proposals still reproduce plain decoding.
- **Quantized global pages use a hybrid single-buffer layout** of shape
  `(pages, 2, kv_heads, page_size, width)` in `WindowedPagedKVCacheBackend`
  (same 9 KiB per token, zero extra memory):
  - Keys (`kind = 0`) are stored row-major `(page_size, width)` per
    `(page, kv_head)` so each thread of `blocked_relative_paged_attention`
    scores one key with streaming 8-byte `ushort4` loads (`KVRow::dot`).
  - Values (`kind = 1`) are stored transposed `(width, page_size)` inside the
    same slice so 32 lanes cooperatively load 8 consecutive tokens at once via
    128-bit `uint4` coalesced loads (`unpack_uint4_to_ushort8` /
    `unpack_uint4_to_half8`).
  - Softmax weights are written to threadgroup memory (`w_tg`) once per 32-key
    block instead of shuffling per token and GQA head, and `simdgroups` is
    capped to 4 for quantized blocked launches so threadgroup memory stays
    compact.
  - `WindowedBatchReservation._stage_quantized_layer` clears the layer's pool
    list slot to a zero-size sentinel during the in-place K and V writes so MLX
    sees reference count 1 and donates the pool buffer without copying it.
  - `flash_relative_paged_attention` dispatches through
    `KVRow::load4_from_pool` to read row-major keys and transposed values during
    prefill. The float16 kernel and pool layout are unchanged so float16 greedy
    outputs remain bit-identical.
- **It is off by default** (`MLX_RUNTIME_NATIVE_KV_BITS=4`), because it changes
  outputs. Families without the windowed cache reject it at startup.

Rejected after measurement on 60,000-token microbenchmarks (8 global visits, M4
Pro, vs 3.41 ms for the chosen hybrid layout):

- Storing all 16 tokens per head row-major without transposing V (5.75 ms).
- 4 lanes per key with register-resident `half4` queries (8.84–9.41 ms; >100
  registers/thread collapsed occupancy).
- Unrolled single-pass coalesced K+V at `U=4` (6.18 ms) and `U=8` (9.23–10.17 ms;
  2-byte scalar loads plus `simd_sum` overhead).
- Transposing both K and V (5.01 ms at `CHUNK=4`, 5.36 ms at `CHUNK=8`; 24
  `simd_sum` reductions per 8 keys).
- 2 lanes per key with transposed V (5.17 ms).
- Normalized `half4` V accumulation (3.61 ms, 5.5e-4 max error vs 3.41–3.58 ms
  and 1.3e-6–2.4e-6 error in float32).
- `half4` K dot products (3.22 ms, but 3.8e-3 max error vs exact float32).
- Skipping V loads on negligible weights (no net gain on dense attention and
  3.52 ms on peaked synthetic queries).

## Consequences

- A token of context takes 9 KiB instead of 32 KiB, so the same global pool holds
  3.6 times as many tokens. The windowed pool still receives up to half of the
  budget.
- In `mlx-air bench run --suite long_context` on an M4 Pro (Neutrino-2, 58,081
  prompt tokens), decode TPOT fell from 37.74 ms (16-bit) to 32.84 ms (4-bit,
  13.0% lower, CV 0.89% / 0.38%), and active KV memory fell from 1,979 MiB to
  672 MiB (-66.1%). Short-prompt decode TPOT rose slightly from 27.56 ms to
  28.13 ms (+2.0%) from quantized staging overhead, and 58K prefill TTFT was
  essentially unchanged (184.8 s vs 182.9 s).
- In direct 8-visit attention microbenchmarks, the hybrid `uint4` kernel cut
  attention latency from 5.77–6.05 ms to 3.41 ms at 60,000 tokens (162 GB/s) and
  from 11.43 ms to 6.65 ms at 120,000 tokens (166 GB/s), with max error 1.3e-6
  against exact float32 decoding of the quantized rows.
- Mean negative log-likelihood rose by 0.004 to 0.006 nats on three 2,048-token
  texts.
- Rounding differences between step shapes grow about 1.5 to 3 times, because a
  value next to a level boundary can fall on either side. Host validation allows
  a mean KL of 0.03 for 4 bits and 0.01 for 16; on Neutrino-2 and Inkling-2-Mini
  5.4 GB the measured 4-bit KL is 0.0076 and 0.0016.
- **60,000-token recall is settled:** across four 60,237-token needle-in-a-haystack
  prompts (ten 6-digit vault codes each, 40 codes total), 4-bit achieved 40/40
  (100%) exact forced recall at 0.0001–0.0010 nats per code token (matching
  30/30 at 0.0001–0.0002 nats in 16-bit across seeds 1–3). Earlier greedy
  generation loops (including 1/10 on seed 0) were greedy-trajectory artifacts
  that also occur in 16-bit (on seed 2, 4-bit finished cleanly with 10/10 codes
  while 16-bit looped; on seed 3, 16-bit finished cleanly while 4-bit looped on
  safety-policy phrasing). 4-bit stays opt-in because it changes outputs, not
  because of a long-context recall defect.

## Amendment (2026-12-27): RHT-128 4-bit and 3-bit Lloyd-Max global KV, INT8 sliding windows, and concurrency-bounded window sizing

To close the remaining ~200–350 MB memory gap against Fermion-KV at 131K tokens
(1.378 GB in the original group-32 4-bit + FP16 window format vs Fermion-KV
Balanced 1.01 GB and Compact 0.85 GB) and eliminate unnecessary windowed-pool
over-reservation for low-concurrency long-context serving, the `head_dim == 128`
quantized path was extended as follows:

- **Zero-memory RHT-128 rotation for `head_dim == 128` global KV**
  (`kv_rht_sign4`, `kv_wht128_4`, `rht128_transform_row` in
  `python/mlx_worker/native_mlx/kernels/kv_codec.metal`): a deterministic
  32-lane Rademacher sign hash plus an in-register 128-point normalized
  Walsh-Hadamard transform spreads channel outliers uniformly across all 128
  dimensions, allowing a single `float16` scale per 128-element row instead of
  four per-32 scales. Small `head_dim != 128` models retain the group-32 4-bit
  format.
  - `MLX_RUNTIME_NATIVE_KV_BITS=4` (`KV_RHT4_WIDTH = 33` `uint16`s = 66 B/row =
    **8.25 KiB/token** global, 3.88× compression): `packed_ushort4` row-major K
    loads with `half4` threadgroup queries (`q_words_h`) and transposed `uint4`
    V loads.
  - `MLX_RUNTIME_NATIVE_KV_BITS=3` (`KV_RHT3_WIDTH = 25` `uint16`s = 50 B/row =
    **6.25 KiB/token** global, 5.12× compression): 4-lane 12-bit quad packing of
    the 8 Gaussian Lloyd-Max 3-bit centroids (`KV_LLOYD3`) with least-squares
    `float16` scale, decoded via a 64-entry `half2` threadgroup pair LUT
    (`lut_tg`, 256 bytes) with `packed_ushort2` K loads and transposed `uint4` V
    loads.
- **Head-first INT8 sliding windows when global KV is quantized and
  `head_dim == 128`** (`KV_INT8_WIDTH = 65` `uint16`s = 130 B/row = **81.25
  KiB/token** across 40 sliding visits, vs 160 KiB/token in FP16):
  - 4-bit sliding windows tripled KL on Neutrino-2 (`0.01014 -> 0.02985`) and
    were rejected.
  - Routing INT8 sliding-window decode through `blocked_relative_paged_attention`
    regressed sequential 40-layer attention to `2.71 ms` vs `1.54 ms` in FP16
    because `SIMDGROUPS` was capped at 4 and every key hit the uncoalesced
    `distance < EXTENT` `rel_proj` scalar loop. Routing INT8 decode through the
    non-blocked `relative_paged_attention` kernel (`SIMDGROUPS = 8`, coalesced
    `packed_char4` K/V loads, coalesced `rel_proj` loads) recovered `~1.2–1.3 ms`
    per token across 2K–120K contexts.
  - Combined 131K active KV footprint drops from **4.465 GB** (FP16) and
    **1.378 GB** (group-32 4-bit + FP16 window) to **1.194 GB** (`kv_bits=4`,
    3.74×) and **0.925 GB** (`kv_bits=3`, 4.83× — below Fermion-KV Balanced's
    1.01 GB and within 75 MB of Compact's 0.85 GB).
- **Concurrency-bounded windowed-pool reservation** (`MLX_RUNTIME_MAX_ACTIVE_REQUESTS`
  forwarded from Rust `limits.max_active_requests` in `supervisor.rs` through
  `WorkerConfig`, `KVMemorySettings`, `KVCacheGeometry`, and
  `WindowedPagedKVCacheBackend.max_window_requests`): `_window_pages()` reserves
  at most `single * max_window_requests` pages (capped at half the KV budget)
  instead of always reserving up to 16 full windows. At `max_active_requests = 1`
  inside the 4.50 GiB `long_context` pool, global capacity rises from `73,776`
  to `137,136` tokens in 16-bit and from `262,304` to `551,616` tokens in 4-bit.
- **Verification (diagnostic and host-only):**
  - On the 4-seed 60,236-token forced-recall gate (40 hidden 6-digit codes),
    both formats achieved **40/40 (100%)** exact recall: `kv_bits=4` at
    `0.0003` raw / `0.0002` formatted mean NLL (worst `0.002`, `567.9 MiB`
    active KV), and `kv_bits=3` at `0.0006` raw / `0.0002` formatted mean NLL
    (worst `0.007`, `450.2 MiB` active KV).
  - In isolated 8-visit global decode microbenchmarks on M4 Pro, RHT4 cut
    attention latency to `3.02 ms` at 60K (`2.76×` vs FP16 `8.33 ms`, `-11.4%`
    vs group-32 `3.41 ms`) and `5.74 ms` at 120K (`2.94×` vs FP16 `16.85 ms`);
    RHT3 reached `3.32 ms` at 60K (`2.51×`) and `6.14 ms` at 120K (`2.74×`).
  - In clean 25-token full-model Neutrino-2 direct decode sweeps, 120K decode
    dropped from `47.92 ms/tok` (FP16) to `37.66 ms/tok` (RHT4+INT8, `-21.4%`,
    `1.27×`) and `37.77 ms/tok` (RHT3+INT8, `-21.2%`, `1.27×`).
  - Host-only checkpoint validation (`native_packed_checkpoints.sh`, allowing
    mean KL ≤ 0.05 for 3-bit) passed on `FermionResearch/Neutrino-2` with
    `Neutrino-2-Draft` (`kv_bits=4`: KL `0.0229`, `2.72` tok/step; `kv_bits=3`:
    KL `0.0210`, `2.49` tok/step) and `Inkling-2-Mini-LookAtMyQuant-5.4GB`
    (`kv_bits=4`: KL `0.0044`, `argmax=1.0000`; `kv_bits=3`: KL `0.0097`,
    `argmax=1.0000`, `2.01` tok/step).
  - Official `mlx-air bench run --suite long_context` on an M4 Pro
    (`benchmarks/results/long-context-rht-kv/`, 12/12 trials, 0 errors, 0.0 MiB
    swap I/O, max CV `2.02%` across all 24 rows):
    - `context_30k_c1` (29,763 tok): decode TPOT fell from `32.70 ms` (16-bit)
      to `31.08 ms` (4-bit, `-4.95%` lower, better), active KV fell from
      `1,094.0 MiB` to `323.4 MiB` (`-70.4%`, `-24.0%` vs prior 4-bit), and
      prefill TTFT fell from `81.98 s` to `71.88 s` (`-12.3%`, CV `0.02%`;
      16-bit `84.95 s -> 71.73 s`, `-15.6%`).
    - `context_60k_c1` (58,081 tok): decode TPOT fell from `36.98 ms` (16-bit)
      to `33.87 ms` (4-bit, `-8.40%` lower, better; 36 completion tokens),
      active KV fell from `1,979.0 MiB` to `550.8 MiB` (`-72.2%`, `-18.0%` vs
      prior 4-bit), and prefill TTFT fell from `182.94 s` to `158.88 s`
      (`-13.2%`, CV `0.07%`; 16-bit `184.84 s -> 159.74 s`, `-13.6%`).
    - Global pool capacity inside the same 4.50 GiB pool expanded to `137,136`
      tokens in 16-bit (`1.86×`) and `551,616` tokens in 4-bit (`2.10×`).
