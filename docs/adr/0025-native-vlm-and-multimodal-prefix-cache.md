# 0025. Native Vision-Language Serving, Multimodal Prefix Caching, and Metal Vision Kernels

- Status: Accepted
- Date: 2026-12-27

## Context

Serving vision-language models (VLMs) and document OCR models through the v1
`vlm_model` sidecar forced a separate `mlx-vlm` model process without paged KV
caching, radix prefix reuse, or continuous batching, and the Rust gateway's
`4,096`-character image URL check rejected inline base64 data URIs for
high-resolution screenshots and PDF pages.

Profiling native `Qwen3-VL-4B-Instruct-4bit` (`1440×900` screenshot, 1,287
prompt tokens) and `DeepSeek-OCR-2-4bit` (`1024×1448` dense PDF page, 1,132
prompt tokens) on an Apple M4 Pro showed four structural constraints:

1. **Single-model topology and input security.** Native VLM checkpoints
   (`Qwen3VLForConditionalGeneration`, `DeepseekOCR2ForCausalLM`) serve both
   text-only and image+text `/v1/chat/completions` traffic through `worker.model`
   without loading a second `vlm_model`. Accepting arbitrary `http(s)://` or
   `file://` URLs in the worker would create an SSRF and arbitrary local-file
   read surface.
2. **Multimodal prefix-cache aliasing and redundant vision work.** In VLM token
   streams, every visual token shares the same placeholder ID (`<|image_pad|>`
   or `<image>`). Keying the radix prefix tree on raw token IDs would collide
   distinct images that have identical token counts, returning stale KV pages
   for a different image. Even when system prompts differ and prefix KV misses,
   re-running the vision tower or CPU Pillow bicubic resize for a repeated image
   wasted 1.2–1.4 s of compute.
3. **Bit-exact Metal vision preprocessing and RoPE parity.** CPU Pillow bicubic
   resizing plus patchification took 16.5–36.8 ms per image on Qwen3-VL and
   28.4 ms per 7-view page on DeepSeek-OCR-2. Naïve floating-point GPU resize
   diverges from Pillow's 8-bit fixed-point resampling, and MLX's default
   `-ffast-math` / FMA contraction caused Metal trigonometric RoPE to drift at
   BF16 half-ULP midpoints (`max_diff = 3.98` in ViT hidden states).
4. **Mixed-roofline interference and DeepSeek-OCR-2 custom tokenizer hooks.**
   Multimodal vision prefill takes 1–3 s of compute while concurrent text decode
   steps take ~3–12 ms, starving streaming decode if multiple unencoded image
   requests enter the same step. In addition, DeepSeek-OCR-2 ships `auto_map` in
   `config.json`, causing `mlx-lm`'s `AutoTokenizer` loader to prompt on stdin
   for remote code execution.

## Decision

1. **Native VLM topology and gateway security boundary.**
   - Supported VLM architectures (`Qwen3VLForConditionalGeneration` and
     `DeepseekOCR2ForCausalLM`) are loaded directly as `worker.model` on
     `native-mlx`, reporting `supports_images = true` in `ModelStatus`. Setting
     `worker.vlm_model` with `native-mlx` remains rejected at startup with
     `VLM_UNSUPPORTED`.
   - `/v1/chat/completions` enforces a configurable `limits.max_chat_body_bytes`
     limit (default `32 MiB`) and lifts the `4,096`-character URL cap for
     inline `data:image/*;base64,...` URIs. Remote `http(s)://` and `file://`
     image URLs are rejected; bare local file paths are rejected unless
     explicitly enabled via `limits.allow_local_image_paths = true`
     (`MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS=1`). Decoded images are capped at 33.5M
     pixels per image and 67.1M pixels per request.
   - Local checkpoints whose `config.json` declares `auto_map` load
     `tokenizer.json`, `tokenizer_config.json`, and `chat_template.jinja`
     directly via `PreTrainedTokenizerFast` instead of invoking `AutoTokenizer`
     remote-code hooks.

2. **Collision-free multimodal prefix keys, lazy preprocessing, and vision feature cache.**
   - Each image placeholder position $i$ in a prompt receives a deterministic
     negative 63-bit integer key derived from
     `SHA-256(image_sha256, grid_tuple, i)` in `build_multimodal_prefix_keys`.
     Because text token IDs are non-negative, visual positions never collide
     with text tokens or with another image of the same token count, enabling
     exact radix KV prefix sharing across multi-turn conversations on the same
     image.
   - Pixel resize and patchification are deferred behind a lazy callable inside
     `MultimodalState`. When the radix prefix cache already covers all image
     positions (or the vision feature cache hits), pixel resizing and vision
     encoding are skipped completely.
   - A bounded LRU `VisionFeatureCache` (default `256 MiB`, configurable via
     `MLX_RUNTIME_VLM_VISION_CACHE_BYTES`) caches projected visual features
     keyed by `(image_sha256, grid_tuple)` across different system prompts and
     is cleared on `benchmark_reset(clear_cache=True)`.

3. **PIL-exact Metal bicubic preprocessing and bit-exact Metal vision RoPE.**
   - `bicubic_pil_exact.metal` reproduces Pillow's exact `PRECISION_BITS=22`
     fixed-point horizontal and vertical Keys cubic (`a = -0.5`) resampling and
     `ImageOps.pad` banker's rounding, fused with Qwen3-VL normalization and
     patchification and DeepSeek-OCR-2 7-view crop/pad/normalization (enabled by
     default, toggled with `MLX_RUNTIME_VLM_METAL_RESIZE=0`).
   - `vision_rope.metal` fuses Qwen3-VL ViT QKV split, 2D RoPE, and `(H, S, D)`
     transpose (`apply_vision_qkv_rope_2d_hsd_metal`) plus 3D interleaved M-RoPE
     (`apply_mrope_3d_interleaved_metal`), using `#pragma clang fp contract(off)`
     and precomputed `mx.cos`/`mx.sin` tables for zero bit drift against the
     reference graph.
   - DeepSeek-OCR-2 batches all local `768×768` crops through `DeepEncoder V2`,
     caches interpolated SAM absolute and relative position tables, and uses
     native GQA SDPA, `mx.fast.rope`, and `nn.RMSNorm` in the Qwen2-0.5B query
     encoder.
   - Optimizations that either lost to MLX Steel on single-image inputs
     (`varlen_attention.metal` auto-dispatches only for `>= 16` packed images)
     or introduced 1-ULP greedy token drift (`sam_relpos_attention_metal` and
     `PatchEmbed` Conv3d-to-GEMM) remain opt-in behind
     `MLX_RUNTIME_VLM_PACKED_VIT_ATTENTION=1` and
     `MLX_RUNTIME_VLM_FAST_PATCH_GEMM=1`.

4. **Mixed-roofline decode pacing.**
   - While text requests are actively decoding, `NativeScheduler` paces
     unencoded multimodal prefill admission to at most one unencoded image
     request per step after `_multimodal_decode_pacing` (`4`) decode steps, so
     long vision-encoder passes do not starve concurrent streaming decode.

## Consequences

- Native VLMs share the existing paged KV pool, radix prefix cache, continuous
  batching scheduler, and cancellation paths without a separate sidecar process.
- Multi-turn chat over a cached screenshot skips both image preprocessing and
  the entire vision encoder, cutting TTFT from ~3.2 s to ~87 ms on an M4 Pro.
- Storing negative keys in the radix tree assumes real text token IDs are always
  non-negative, which holds for all Hugging Face tokenizers.
- `VisionFeatureCache` consumes up to `256 MiB` outside the KV pool when warm
  and can be disabled with `MLX_RUNTIME_VLM_VISION_CACHE_BYTES=0`.
- Opt-in packed ViT attention and fast `PatchEmbed` GEMM can be reconsidered as
  defaults if a future MLX or checkpoint change eliminates single-image overhead
  and BF16 rounding drift.

## Code

- `rust/crates/gateway/src/config.rs` — `RequestLimits.max_chat_body_bytes`, `RequestLimits.allow_local_image_paths`, `DEFAULT_MAX_CHAT_BODY_BYTES`: configures the 32 MiB chat payload limit and local-path opt-in.
- `rust/crates/gateway/src/http.rs` — `chat_completions`: enforces chat body limits and routes inline multimodal requests when `supports_images` is true.
- `rust/crates/protocol/src/status.rs` — `ModelStatus.supports_images`: advertises native VLM image capability from worker to gateway.
- `python/mlx_worker/native_mlx/bootstrap.py` — `_load_local_fast_tokenizer`: loads `tokenizer.json` without triggering `auto_map` remote-code prompts.
- `python/mlx_worker/native_mlx/vision/preprocess.py` — `decode_image_source`, `build_multimodal_prefix_keys`: enforces image security/pixel caps and builds collision-free negative radix keys.
- `python/mlx_worker/native_mlx/vision/metal_preprocess.py` & `python/mlx_worker/native_mlx/kernels/bicubic_pil_exact.metal` — `build_pil_bicubic_table`, `preprocess_qwen3_vl_metal`, `preprocess_deepseek_ocr2_views_metal`: PIL-exact fixed-point Metal bicubic resize and fused patchify/view preprocessing.
- `python/mlx_worker/native_mlx/vision/kernels.py`, `python/mlx_worker/native_mlx/kernels/vision_rope.metal`, & `python/mlx_worker/native_mlx/kernels/varlen_attention.metal` — `apply_vision_qkv_rope_2d_hsd_metal`, `apply_mrope_3d_interleaved_metal`, `varlen_attention_metal`, `sam_relpos_attention_metal`: bit-exact fused vision/M-RoPE kernels and opt-in packed ViT/SAM attention.
- `python/mlx_worker/native_mlx/vision/vision_cache.py` — `VisionFeatureCache`, `vision_cache_bytes_from_env`: content-addressed LRU cache for projected vision features.
- `python/mlx_worker/native_mlx/models/qwen3_vl.py` — `Qwen3VLForConditionalGeneration`, `Qwen3VLMultimodalProcessor`: native Qwen3-VL model, lazy multimodal prep, DeepStack injection, and 3D M-RoPE.
- `python/mlx_worker/native_mlx/models/deepseek_ocr2.py` — `DeepseekOCR2ForCausalLM`, `DeepseekOCR2MultimodalProcessor`: native DeepSeek-OCR-2 model with batched DeepEncoder V2 and DeepSeek-MoE 3B decoder.
- `python/mlx_worker/native_mlx/scheduler.py` — `NativeScheduler`: mixed-roofline multimodal decode pacing and `VisionFeatureCache` reset on `benchmark_reset`.
