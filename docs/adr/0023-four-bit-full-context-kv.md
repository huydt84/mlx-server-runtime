# 0023. Four-bit KV for layers that keep the whole context

- Status: Accepted
- Date: 2026-12-26

## Context

Inkling-2-Mini and Neutrino-2 run 48 attention visits, and 40 of them keep only
1,024 tokens. The other 8 keep the whole context: 32 KiB per token in float16,
or 4 GiB at 131,072 tokens. Fermion Research's runtime compresses this cache,
but its method is closed, so this design is our own.

Formats were compared by quantizing the 8 visits on 4,096 tokens of a reference
page and a Python file. KL is against float16, and lower is better:

| Format | KL | Top token equal |
| --- | ---: | ---: |
| 4 bits, one step per 128 values | 0.0125 | 96.2% |
| 4 bits, one step per 32 values | 0.0093 | 96.8% |
| 4 bits, minimum and maximum per 128 values | 0.0098 | 97.1% |
| 4 bits, Hadamard rotation, one step per 128 values | 0.0082 | 97.0% |
| 4-bit keys and 3-bit values, Hadamard rotation | 0.0107 | 96.8% |

Smaller keys alone did not make decoding faster. The existing kernel took 9.3 ms
per token for the 8 visits at 65,536 tokens in 4 bits and 9.7 ms in float16.
Every SIMD lane repeated the softmax update of every key, and each key's loads
waited for the previous key's arithmetic.

## Decision

- **Only the global pool is quantized** (`WindowedPagedKVCacheBackend.global_bits`).
  The windowed pool has a fixed size, so compressing it saves little.
- **A row stores 4-bit codes and one float16 step per 32 values** (`quantize_kv`
  in `kv_codec.py`, `KVRow` in `kernels/kv_codec.metal`): 72 bytes instead of
  256. A rotation was slightly more accurate but adds a product per step for keys,
  queries, and outputs. Rows are encoded independently of the step that appends
  them, so verified proposals still reproduce plain decoding.
- **Short steps over quantized pages use `blocked_relative_paged_attention`.**
  Each lane scores one of 32 keys, softmax advances once per 32 keys, and four
  values load before they are used. It launches up to 128 threadgroups instead
  of 32. The float16 kernel is unchanged, because the new summation order would
  change its greedy outputs.
- **It is off by default** (`MLX_RUNTIME_NATIVE_KV_BITS=4`), because it changes
  outputs. Families without the windowed cache reject it at startup.

Rejected after measurement: storing each head's 16 tokens of a page contiguously
(no gain without loading ahead, 0.4 ms with it), wider loads with half-precision
products (no gain), and skipping values with negligible weights (no gain on a
real 32,000-token context).

## Consequences

- A token of context takes 9 KiB instead of 32 KiB, so the same global pool holds
  3.6 times as many tokens. The windowed pool still receives up to half of the
  budget.
- Prefill does not get faster. It is limited by arithmetic, not by reading keys.
- Mean negative log-likelihood rose by 0.004 to 0.006 nats on three 2,048-token
  texts.
- Rounding differences between step shapes grow about 1.5 to 3 times, because a
  value next to a level boundary can fall on either side. Host validation allows
  a mean KL of 0.03 for 4 bits and 0.01 for 16.
- Recall at 60,000 tokens is an open question. On one prompt with ten hidden codes,
  4 bits returned 1 and fell into a loop, and float16 returned 9. Both returned 9
  at 32,000 tokens. The loss figures above come from 2,048-token texts and do not
  cover this. The default must not change before it is settled.
