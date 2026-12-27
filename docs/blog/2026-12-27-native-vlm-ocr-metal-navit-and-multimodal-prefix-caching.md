---
layout: post
title: "Native Vision-Language & Document OCR on Apple Silicon: PIL-Exact Metal Resize, Bit-Exact Vision RoPE, Batched DeepEncoder V2, and Multimodal Prefix Caching"
author: "MLX Air"
date: 2026-12-27
tags: [apple-silicon, mlx, metal, vlm, ocr, qwen3-vl, deepseek-ocr-2, prefix-cache, kernels, roofline]
excerpt: "A single 1440×900 desktop screenshot took 3,310 ms to first token on Qwen3-VL-4B, a 1024×1448 PDF page took 2,142 ms on DeepSeek-OCR-2, and even an identical second question over a cached screenshot still paid 87 ms because pixel resizing ran eagerly before the radix lookup. Profiling the M4 Pro roofline, building a zero-pixel-error fixed-point Metal bicubic resizer, fixing Metal -ffast-math RoPE drift, batching DeepEncoder V2 crops, making preprocessing lazy behind collision-free negative radix keys, rejecting three fast kernels that lost to Steel or drifted by 1 ULP, and cutting DeepSeek-OCR-2 E2E latency to 1,852 ms (-13.5%), warm Qwen3-VL TTFT to 67.3 ms (-22.7%, 46.7× faster than cold), and cold Qwen3-VL TTFT to 3,139 ms (-5.2%)."
---

## Introduction

A single 1440×900 desktop screenshot on `mlx-community/Qwen3-VL-4B-Instruct-4bit`
took **3,310.0 ms** to first token on an Apple M4 Pro. A dense 1024×1448 PDF
page on `mlx-community/DeepSeek-OCR-2-4bit` took **2,141.6 ms** end-to-end
(1,756.8 ms TTFT). Even when a follow-up question hit all 1,264 cached visual
tokens in the radix KV tree, TTFT still sat at **87.0 ms** because CPU Pillow
bicubic resizing and patchification ran eagerly before the scheduler ever
checked the prefix cache.

Before any optimization could even be measured, two architectural barriers had
to be solved:

1. **Serving VLMs without a sidecar process.** Legacy `vlm_model` ran through a
   separate `mlx-vlm` path with no paged KV pool, no radix prefix cache, and no
   continuous batching. Worse, the Rust gateway rejected image URLs longer than
   4,096 characters — blocking inline base64 data URIs for any real screenshot
   or PDF page — while `DeepSeek-OCR-2`'s `auto_map` entry in `config.json`
   caused `mlx-lm`'s `AutoTokenizer` path to pause on stdin asking to execute
   remote code.
2. **Preventing multimodal prefix-cache aliasing.** In both Qwen3-VL and
   DeepSeek-OCR-2, every visual token shares a single placeholder token ID
   (`<|image_pad|>` or `<image>`). Putting raw placeholder IDs into the radix
   tree causes two distinct screenshots of the same dimensions to hash to the
   same prefix and return KV pages belonging to the wrong image.

Once both native models ran end-to-end on `native-mlx` with collision-free
multimodal prefix keys (`b825ffc`), we measured the hardware roofline and asked
where every millisecond actually went — and which candidate Metal kernels held
up under strict greedy-parity and latency checks.

## Benchmark and Profiling Setup

All official performance numbers come from `mlx-air bench run --suite vlm` on an
Apple M4 Pro (24 GB unified memory, macOS 27.2.1, AC power, profiling disabled,
host-contention guard enabled). Each run stages a fresh relocatable binary via
`scripts/stage-mlx-air.sh`, launches the Rust gateway + native Python worker
automatically, warms up each workload with distinct prompts, and runs 2 rounds ×
2 trials (4 trials × 4 requests = 16 timed requests per workload, `temperature =
0.0`).

| Workload | Model | Input Shape | Prompt / Output Tokens | Cache State | Primary Metric |
| --- | --- | --- | ---: | --- | --- |
| `vlm_screenshot_ttft_c1` | `mlx-community/Qwen3-VL-4B-Instruct-4bit` | `1440×900` synthetic desktop UI PNG (base64 data URI) | 1,287–1,289 / 64 | `cold` | **TTFT (ms)** (lower is better) |
| `vlm_multiturn_cached_image` | `mlx-community/Qwen3-VL-4B-Instruct-4bit` | Same `1440×900` screenshot, new follow-up question | 1,287–1,289 / 64 (1,264 cached) | `warm-prefix` | **TTFT (ms)** (lower is better) |
| `ocr_dense_pdf_page` | `mlx-community/DeepSeek-OCR-2-4bit` | `1024×1448` synthetic multi-column PDF page (base64 data URI) | 1,131 / 128 | `cold` | **End-to-end latency (ms)** (lower is better) |

All component timing numbers below come from separate diagnostic profiling runs
(never mixed into the timed benchmark rows) and use interleaved A-B-A ordering
(`control → candidate → control`) to avoid Apple Silicon thermal clock drift
(our M4 Pro measures ~8.3 TFLOPS cold vs ~5.99 TFLOPS warm on sustained
`4096³` BF16 GEMMs).

### Where the Cold Milliseconds Actually Went

Before writing any Metal kernel, we broke down a single cold request on both
models on a cold-clocked M4 Pro:

- **`Qwen3-VL-4B-Instruct-4bit` (`1440×900` screenshot, 5,040 ViT patches → 1,260 visual tokens, 1,287 total prompt tokens):**
  - PNG decode (`PIL.Image.open` + RGB): **2.99 ms**
  - CPU Pillow bicubic resize + NumPy normalize + patchify: **18.70 ms**
  - 24-layer ViT vision tower: **1,209.41 ms**
    - `PatchEmbed` (`Conv3d`): 18.69 ms
    - 24× ViT attention: 757.18 ms (QKV proj + **64.8 ms** 2D RoPE + **512.5 ms** Steel SDPA + output proj)
    - 24× ViT MLP: 386.46 ms
  - 36-layer 4-bit LLM prefill (1,287 tokens, ~9.8 TFLOPs): **2,014 ms** (`qkv` 306 ms, `sdpa` 108 ms, `o_proj` 197 ms, `mlp` **1,403 ms** — solidly hardware-bound on 4-bit `quantized_matmul` compute!)
- **`DeepSeek-OCR-2-4bit` (`1024×1448` PDF page, 6× `768×768` local crops + 1× `1024×1024` global view → 1,121 visual tokens):**
  - PNG decode: **7.25 ms**
  - CPU Pillow crop + `ImageOps.pad` + bicubic resize + normalize (7 views): **29.55 ms**
  - Sequential `DeepEncoder V2` (all 7 views one by one): **1,397.73 ms**
    - SAM ViT-B 6 local `768×768` crops (sequential): **806.7 ms** (including **22.5 ms** re-interpolating the static `48×48` `pos_embed` on every call)
    - SAM ViT-B 1 global `1024×1024` view: **215.5 ms**
    - Qwen2-0.5B query encoder 6 local crops (sequential): **306.7 ms** (ballooned to **465.4 ms** when forced through a custom `x**2` RMSNorm)
    - Qwen2-0.5B query encoder 1 global view: **83.5 ms**

That breakdown immediately bounded what optimizations could win: on Qwen3-VL
cold TTFT, **~2.9 s** out of **3.3 s** is already inside MLX's hardware-bound
`quantized_matmul` and Steel SDPA kernels, so realistic cold gains live in
preprocessing (~17 ms), ViT 2D RoPE (~65 ms), and LLM 3D M-RoPE (~23 ms) — while
warm-turn and cross-system-prompt requests can skip **95%+** of the entire
vision+prefill stack. On DeepSeek-OCR-2, unbatched 6-crop execution and
redundant encoder work left nearly **300 ms** on the table.

## Runtime Improvements

### 1. Native Single-Model VLM Serving and Security Boundary

`Qwen3VLForConditionalGeneration` and `DeepseekOCR2ForCausalLM` now load
directly via `worker.model` on `native-mlx` and advertise
`supports_images = true` in `ModelStatus` ([ADR-0025](../adr/0025-native-vlm-and-multimodal-prefix-cache.md)).
Setting `worker.vlm_model` on `native-mlx` still fails fast at startup with
`VLM_UNSUPPORTED`.

On the Rust gateway, `/v1/chat/completions` accepts JSON bodies up to
`limits.max_chat_body_bytes` (default **32 MiB**) and lifts the 4,096-character
URL length limit for inline `data:image/*;base64,...` URIs. To prevent SSRF and
local file exfiltration, `decode_image_source` rejects all `http(s)://` and
`file://` URLs, rejects bare local filesystem paths unless
`MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS=1` (`limits.allow_local_image_paths = true`),
and enforces decoded pixel caps (33.5M pixels per image, 67.1M pixels total per
request).

For checkpoints like `DeepSeek-OCR-2-4bit` whose `config.json` includes
`auto_map`, `_load_local_fast_tokenizer` in `bootstrap.py` constructs
`PreTrainedTokenizerFast` directly from local `tokenizer.json`,
`tokenizer_config.json`, and `chat_template.jinja`, eliminating interactive
`trust_remote_code` stdin stalls without executing untrusted Python.

### 2. Collision-Free Multimodal Prefix Keys, Lazy Preprocessing, and `VisionFeatureCache`

Every visual token position $i$ of an image gets a deterministic negative
63-bit radix key derived from `SHA-256(image_sha256, grid_tuple, i)` in
`build_multimodal_prefix_keys`. Because all real text token IDs are
non-negative, two distinct images with identical token counts never alias in
the radix KV tree, while multi-turn requests referencing the same image reuse
all 1,264 cached visual KV tokens cleanly.

Even with radix hits working in baseline `b825ffc`, `vlm_multiturn_cached_image`
still paid **87.0 ms** TTFT because `Qwen3VLMultimodalProcessor` resized and
patchified the screenshot eagerly when building `MultimodalPrompt`. Moving pixel
preprocessing behind a lazy callable on `MultimodalState` lets both Qwen3-VL
and DeepSeek-OCR-2 skip resize, patchification, and the entire vision encoder
whenever the radix prefix cache already covers the image tokens. That single
change cut warm `vlm_multiturn_cached_image` TTFT from **87.04 ms** to
**67.25 ms** (**−19.79 ms, −22.7%**).

When a client sends the same screenshot under a *different* system prompt
(causing a radix KV miss), `VisionFeatureCache` (bounded LRU, default **256
MiB**, configurable via `MLX_RUNTIME_VLM_VISION_CACHE_BYTES`, cleared on
`benchmark_reset(clear_cache=True)`) caches the projected visual embeddings
keyed by `(image_sha256, grid_tuple)`. In host validation (`native_vlm.sh`),
the cross-system-prompt request reused the cached vision embeddings and skipped
the entire 1.2 s vision tower completely.

### 3. Mixed-Roofline Decode Pacing

Because unencoded VLM prefill steps run 1–3 s on the GPU while text decode
steps run 3–12 ms, `NativeScheduler` caps unencoded multimodal admissions to at
most one per step and paces them behind `_multimodal_decode_pacing = 4` decode
steps whenever text requests are actively decoding.

## Cache / Kernel Improvements

### 1. PIL-Exact Fixed-Point Metal Bicubic Resize & Fused Patchify (`bicubic_pil_exact.metal`)

A standard floating-point bicubic shader disagrees with Pillow's 8-bit
`Image.Resampling.BICUBIC` by ±1–2 uint8 levels because Pillow computes
separable horizontal and vertical Keys cubic (`a = -0.5`) convolutions using
fixed-point integer weights (`PRECISION_BITS = 22`) and rounds between passes.
We ported Pillow's exact `precompute_coeffs` / `normalize_coeffs_8bpc` table
generation into `build_pil_bicubic_table` and implemented two-pass fixed-point
Metal kernels in `bicubic_pil_exact.metal`, fusing the vertical pass directly
with Qwen3-VL's temporal-duplicate + spatial-merge patchification and
DeepSeek-OCR-2's `ImageOps.pad` (including Pillow's banker's rounding on odd
pad widths) + 7-view normalization.

Across 20,422,656 tested pixels (`1440×900`, `2560×1440`, `1024×1448`, random
high-frequency noise, and upscaling), the Metal resizer produced **0 uint8
pixel errors** against Pillow (`max_u8_err = 0`) and cut preprocessing latency
by **6.59×–12.23×** (diagnostic interleaved microbenchmark):

| Preprocessing Workload | CPU Pillow + NumPy (ms) | Metal Fixed-Point Fused (ms) | Speedup | Max uint8 Error |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-VL `1440×900` resize + patchify | 16.52 | 1.58 | **10.47×** | 0 |
| Qwen3-VL `2560×1440` resize + patchify | 36.80 | 3.01 | **12.23×** | 0 |
| Qwen3-VL `1024×1448` resize + patchify | 18.58 | 1.65 | **11.25×** | 0 |
| DeepSeek-OCR-2 `1024×1448` (6×768 + 1024) | 28.36 | 4.30 | **6.59×** | 0 |

### 2. Bit-Exact Fused Vision 2D RoPE and 3D Interleaved M-RoPE (`vision_rope.metal`)

In Qwen3-VL, splitting `qkv`, applying 2D rotary embeddings, and transposing
into `(H, S, D)` for SDPA launched separate MLX kernels on every one of the 24
ViT blocks, and 3D interleaved M-RoPE added another set of gather/slice/concat
ops across all 36 decoder layers.

Our first Metal RoPE kernel compiled cleanly — and failed parity with
`max_diff = 3.97656` in ViT hidden states. Two Metal defaults caused the drift:
`-ffast-math` approximated `cos()`/`sin()` inaccurately at large positions, and
FMA contraction rounded BF16 half-ULP midpoints differently from unfused
`a * cos - b * sin`. Precomputing `mx.cos`/`mx.sin` tables once per image and
adding `#pragma clang fp contract(off)` inside `vision_rope.metal` eliminated
every single differing bit:

- **Fused QKV split + 2D ViT RoPE + `(H, S, D)` transpose:** `3.122 ms → 0.412 ms`
  per ViT block (**7.58× faster**; **74.9 ms → 9.9 ms** across 24 blocks), with
  **0 / 3,225,600 differing BF16 bits** against the reference graph.
- **Fused 3D interleaved M-RoPE:** `0.872 ms → 0.243 ms` per decoder layer
  (**3.59× faster**; **31.4 ms → 8.7 ms** across 36 layers), with **0 /
  6,589,440 differing BF16 bits** against the reference graph.

### 3. Batched `DeepEncoder V2` and Native GQA Query Encoder

On `DeepSeek-OCR-2-4bit`, running the 6 local `768×768` crops sequentially
(`B = 1` six times) left the M4 Pro GPU underutilized and re-interpolated
static position tables on every crop. We made four targeted changes in
`deepseek_ocr2.py`:

1. Batched all 6 local `768×768` crops (`B = 6`) through both the SAM ViT-B
   stem (**806.7 ms → 687.9 ms**, −118.8 ms) and the 24-layer Qwen2-0.5B query
   encoder (**306.7 ms → 256.2 ms** before GQA/RoPE fusion).
2. Cached the interpolated `48×48` SAM absolute `pos_embed` (**−22.5 ms/call**)
   and relative-position lookup tables (`get_rel_pos`) by spatial shape.
3. Replaced manual `mx.repeat` KV expansion and Python RoPE in
   `DeepseekOCR2Qwen2Encoder` with native GQA `mx.fast.scaled_dot_product_attention`,
   `mx.fast.rope`, cached hybrid attention masks (bidirectional on image tokens,
   causal on learned query tokens), and fused `nn.RMSNorm`. Combined with crop
   batching, Qwen2Encoder dropped from **465.38 ms → 317.33 ms** (**1.47×
   faster**).

### 4. Rejected and Opt-In Experiments

Four candidate optimizations did not earn a place on the default serving path
and were either reverted or kept behind explicit opt-in flags:

| Experiment | Measured Result (Diagnostic) | Verdict & Exact Reason |
| --- | --- | --- |
| `_Qwen2EncoderRMSNorm` (`x**2` pow to match `mlx-vlm` bit-for-bit) | Qwen2Encoder regressed **256.2 ms → 465.4 ms** (**+209.2 ms**, 1.82× slower) | **Reverted.** `nn.RMSNorm` saved 209 ms while preserving OCR output quality. |
| `varlen_attention.metal` (packed `cu_seqlens` `simdgroup_matrix` FlashAttention on single 5,040-patch screenshot) | **24.64 ms** vs MLX Steel **20.44 ms** (0.83×); `WM=2` spilled registers (**32.77 ms**); shared-tile 3-barrier variant took **27.59 ms**; 8-image packed took **3.79 ms** vs Steel **3.77 ms** (0.99×) | **Opt-in / threshold-gated.** Auto-engages only for `≥ 16` packed images or `MLX_RUNTIME_VLM_PACKED_VIT_ATTENTION=1`. |
| `sam_relpos_attention_metal` (fused SAM decomposed rel-pos FlashAttention, `bk=16`) | **22.41 ms** vs **24.55 ms** on `6×48×48` (**1.10× faster**, eliminates 3.06 GB `attn_bias` DRAM traffic), but 7-bit BF16 softmax `p_frag` rounding dropped one whitespace character (`budget811`) on PDF 0 | **Opt-in only** (`MLX_RUNTIME_VLM_PACKED_VIT_ATTENTION=1`). Default path preserves clean spacing. |
| `Qwen3VLPatchEmbed` `Conv3d` → dense `GEMM` | **18.39 ms → 2.96 ms** (**6.21× faster**), but 1-BF16-ULP reduction-order drift flipped one greedy token (`**Main Sections` → `**Main Navigation`) | **Opt-in only** (`MLX_RUNTIME_VLM_FAST_PATCH_GEMM=1`). Default path preserves greedy parity on `vlm_screenshot-0000`. |

## Results

All rows below come from two clean, independent `mlx-air bench run --suite vlm`
runs on the same M4 Pro host, same checkpoints, same prompt fixtures, same
request parameters (`temperature = 0.0`, streaming SSE), with profiling
disabled and 0 errors across all 12 trials per run:

- **Baseline (`b825ffc`):** [`benchmarks/results/vlm-baseline-b825ffc/`](../../benchmarks/results/vlm-baseline-b825ffc/report.md) — native Qwen3-VL + DeepSeek-OCR-2 with collision-free radix prefix keys, eager CPU Pillow preprocessing, unfused ViT/M-RoPE, and sequential DeepEncoder V2.
- **Optimized (`be82198`):** [`benchmarks/results/vlm-optimized-be82198/`](../../benchmarks/results/vlm-optimized-be82198/report.md) — PIL-exact Metal resize + lazy preprocessing + `VisionFeatureCache` + bit-exact Metal vision/M-RoPE + batched DeepEncoder V2 with native GQA/RoPE/cached pos embeds + mixed-roofline decode pacing.

*(These two runs are cross-run comparisons across two commits on the same idle
AC-powered host; every row has CV between 0.04% and 0.60%.)*

| Workload (Model) | Metric (Direction) | Baseline `b825ffc` Mean (CV) | Optimized `be82198` Mean (CV) | Delta |
| --- | --- | ---: | ---: | --- |
| **`ocr_dense_pdf_page`** (`DeepSeek-OCR-2-4bit`) | **End-to-end latency, ms** (lower is better) | **2,141.635** (0.10%) | **1,852.289** (0.29%) | **−289.346 ms (−13.51%, 1.16× faster)** |
| `ocr_dense_pdf_page` | TTFT, ms (lower is better) | 1,756.806 (0.18%) | 1,470.997 (0.30%) | −285.809 ms (−16.27%, better) |
| `ocr_dense_pdf_page` | TPOT, ms (lower is better) | 3.024 (0.49%) | 2.997 (0.33%) | −0.027 ms (−0.89%, better) |
| `ocr_dense_pdf_page` | Throughput, tokens/s (higher is better) | 59.764 (0.10%) | 69.100 (0.29%) | **+9.336 tokens/s (+15.62%, better)** |
| **`vlm_multiturn_cached_image`** (`Qwen3-VL-4B-4bit`) | **TTFT, ms** (lower is better) | **87.037** (0.60%) | **67.251** (0.12%) | **−19.786 ms (−22.73%, 1.29× faster)** |
| `vlm_multiturn_cached_image` | TPOT, ms (lower is better) | 12.323 (0.25%) | 12.119 (0.58%) | −0.204 ms (−1.66%, better) |
| `vlm_multiturn_cached_image` | End-to-end latency, ms (lower is better) | 864.672 (0.24%) | 832.009 (0.55%) | −32.663 ms (−3.78%, better) |
| `vlm_multiturn_cached_image` | Throughput, tokens/s (higher is better) | 74.009 (0.25%) | 76.916 (0.54%) | **+2.907 tokens/s (+3.93%, better)** |
| **`vlm_screenshot_ttft_c1`** (`Qwen3-VL-4B-4bit`) | **TTFT, ms** (lower is better) | **3,310.022** (0.38%) | **3,139.308** (0.07%) | **−170.714 ms (−5.16%, better)** |
| `vlm_screenshot_ttft_c1` | TPOT, ms (lower is better) | 12.343 (0.58%) | 12.091 (0.09%) | −0.252 ms (−2.04%, better) |
| `vlm_screenshot_ttft_c1` | End-to-end latency, ms (lower is better) | 4,088.908 (0.41%) | 3,902.314 (0.04%) | −186.594 ms (−4.56%, better) |
| `vlm_screenshot_ttft_c1` | Throughput, tokens/s (higher is better) | 15.652 (0.41%) | 16.400 (0.04%) | **+0.748 tokens/s (+4.78%, better)** |

Comparing cold vs warm multi-turn requests on `Qwen3-VL-4B-4bit` within the
same optimized run (`be82198`), collision-free multimodal radix caching plus
lazy preprocessing cuts TTFT from **3,139.3 ms** to **67.25 ms** (**46.7×
faster**) and raises end-to-end output throughput from **16.40 tokens/s** to
**76.92 tokens/s** (**4.69× higher**).

### Parity & Host Validation Disclosed Honestly

- **Prompt/completion counts and determinism:** Across both benchmark runs, all
  16 requests per workload had identical prompt token counts (`1,287`/`1,289` on
  Qwen3-VL; `1,131` on DeepSeek-OCR-2), identical completion token counts (`64`
  on Qwen3-VL; `128` on DeepSeek-OCR-2), identical `cached_tokens` (`1,264` on
  every warm multi-turn request; `0` on every cold request), and identical
  per-prompt SHA-256 hashes across rounds within each run.
- **Exact vs 1-ULP output parity:** On `vlm_screenshot-0000`, baseline cold,
  optimized cold, optimized warm (`vlm_multiturn-0000`), and `mlx-vlm` all
  produced the exact same greedy text (`output_sha256 = 5e705ec20a...`). Across
  all 8 unique Qwen3-VL prompts, 4/8 matched baseline SHA-256 identically while
  4/8 diverged at a single BF16 tie from a `1.192e-7` (1 float32 ULP)
  normalization order difference in the fused Metal patchifier. On
  `DeepSeek-OCR-2-4bit`, switching `DeepEncoder V2` from sequential `x**2`
  RMSNorm to batched `B=6` + `nn.RMSNorm` changed 7/8 benchmark SHA-256 hashes
  at BF16 tie boundaries (typically a single bounding-box coordinate digit),
  while `DenseReferenceAttentionBackend` verified exact 128-token greedy parity
  against `mlx-vlm` and live host validation verified OCR accuracy.
- **Host validation (`bash mlx-host-validation/scripts/native_vlm.sh`):** Ran
  end-to-end on the M4 Pro in 28 s and passed all checks:
  `vlm_metal_resize_parity_ok=1`, `vlm_sidecar_rejected_ok=1`,
  `vlm_qwen3_parity_ok=1`, `vlm_qwen3_cache_hit_ok=1 cached_tokens=1280`,
  `vlm_qwen3_vision_cache_ok=1 cross_system_ms=3031.8`,
  `vlm_qwen3_anticollision_ok=1`, `vlm_security_ok=1`,
  `vlm_deepseek_ocr2_parity_ok=1 elapsed_ms=2326.7`, `vlm_validation_ok=1`.

### Reproduction Commands

```bash
bash mlx-host-validation/scripts/native_vlm.sh

bash scripts/stage-mlx-air.sh --output-dir /tmp/mlx-air-vlm
caffeinate -dims /tmp/mlx-air-vlm/bin/mlx-air bench run \
  --suite vlm --output-dir benchmarks/results/vlm-repro
```

## Next Steps

1. **Multi-image concurrent batching for `varlen_attention.metal`:** Single-image
   screenshots do not saturate enough Q-blocks for a custom `cu_seqlens` Metal
   kernel to beat MLX Steel, so packed vision attention currently activates at
   `≥ 16` images. Batching vision-tower execution across multiple concurrent
   multimodal requests in the scheduler would unlock that threshold naturally.
2. **FP32 softmax accumulator for `sam_relpos_attention_metal`:** Keeping
   `p_frag` accumulation in FP16/FP32 instead of 7-bit BF16 inside the fused
   SAM relative-position kernel could recover the 1.10× speedup and 3.06 GB
   DRAM savings without dropping whitespace tokens.
3. **LLM prefill `qmm` compute ceiling:** On cold Qwen3-VL screenshots, 2.01 s
   of the 3.14 s TTFT is pure 4-bit LLM MLP+QKV prefill at the M4 Pro's compute
   roofline; further cold-TTFT cuts require fewer visual tokens (lower `max_pixels`
   or token-merging architectures) rather than more vision-tower micro-kernels.
