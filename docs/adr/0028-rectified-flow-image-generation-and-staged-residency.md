# 0028. Rectified-Flow Image Generation, Staged Residency, and Bounded Decoding

- Status: Accepted
- Date: 2026-12-27

## Context

FLUX.2-klein-4B and Z-Image-Turbo draw an image with three networks that run one
after another: a Qwen3 text encoder, a transformer that removes noise in 4 or 8
steps, and an autoencoder that turns latents into pixels. None of them generates
tokens, so the text scheduler and the KV cache do not apply.

At 1024×1024, measured on a 24 GB M4 Pro before any optimization:

1. The transformer took 24 s of a 26 s FLUX.2-klein request and 85 s of an 87 s
   Z-Image request. About 80% of a transformer block was 4-bit matrix products
   and 16% was attention. Modulation and normalization were under 1%.
2. Memory peaked at 12.7 GiB and 14.3 GiB, although the weights take 3.75 GiB and
   5.38 GiB. The peak came from the autoencoder: MLX's Winograd convolution keeps
   a transformed copy of its whole input.
3. In `bfloat16` neither our pipeline nor `mlx-vlm` is reproducible to 45 dB.
   Changing the initial noise by 1e-4 moved `mlx-vlm`'s own image to 41 dB.

## Decision

- An image checkpoint makes a standalone `image-generation` instance with its own
  worker loop, like speech and retrieval models. It serves one request at a time
  and polls for cancellation between denoising steps.
- Parity with `mlx-vlm` is judged in `float32`, where rounding does not hide
  mistakes. The gate is 45 dB for the whole image. The PSNR of the served
  `bfloat16` image is reported but not judged.
- All three networks stay loaded when their weights plus 2 GiB fit into
  `memory.utilization` of the recommended working set. Otherwise each network is
  loaded for its stage and dropped. A stage is a callback, so that no reference
  can keep a dropped network alive.
- Text features are cached for the 16 most recent prompts, keyed by tokens.
- Transformer layers unpack their 4-bit weights before the product when an input
  has at least 512 tokens. MLX's packed product unpacks the same weights again
  for every block of 32 tokens.
- `axial_rope.metal` rotates queries and keys and moves the heads in one pass.
  `group_statistics.metal` reduces group means and variances, so that group
  normalization and SiLU need no `float32` copy of the image.
- 3×3 convolutions run in bands of 128 rows. This bounds the Winograd copy and
  gives the same result as a whole convolution, up to rounding.
- `MLX_RUNTIME_IMAGE_STEP_CACHE` offers TeaCache and TaylorSeer. Both change the
  image and are off by default.

## Rejected

- **Tiled decoding.** Decoding overlapping tiles and blending them differed from a
  whole decode by 27 to 33 dB, because the autoencoder normalizes over the whole
  image, and it took about twice as long at 1024×1024. Bands bound memory without
  that error, so there is no tiling option.
- **8-bit attention.** The GPU of an M4 has no 8-bit dot product. The score matrix
  of 24 heads and 4,096 tokens took 216 ms with 8-bit integers and 43 ms with
  half-precision matrix products. There is no option for it.
- **A modulation kernel.** Modulation takes 0.9 ms of a 243 ms block. `mx.compile`
  is enough.

## Consequences

- The transformer remains the cost of an image. Its products already run close to
  what the GPU delivers for dense matrices of the same size.
- With a small memory budget every request loads the networks again, but the image
  is the same. The cost is small while macOS still holds the weights in its file
  cache.
- A 2048×2048 image still needs about 9 GiB beyond the weights. The residency rule
  only accounts for 1024×1024.
- Images are drawn one after another. Drawing several in one batch would not help
  a model that is limited by arithmetic.

## Code

- `python/mlx_worker/image_worker.py` — `run_image_worker`, `memory_budget`, `load_pipeline`: the worker loop and the memory budget.
- `python/mlx_worker/images/pipeline.py` — `Flux2Pipeline`, `ZImagePipeline`: the stages of a request.
- `python/mlx_worker/images/residency.py` — `Component`, `fits_resident`, `CaptionCache`: what stays loaded.
- `python/mlx_worker/images/weights.py` — `QuantizedProjection`: products with unpacked weights.
- `python/mlx_worker/images/kernels.py`, `native_mlx/kernels/axial_rope.metal`, `native_mlx/kernels/group_statistics.metal` — the kernels.
- `python/mlx_worker/images/autoencoder.py` — `_Convolution`: convolution in bands.
- `python/mlx_worker/images/step_cache.py` — `TeaCache`, `TaylorSeer`.
- `rust/crates/gateway/src/images.rs` — the HTTP endpoints.
- `mlx-host-validation/scripts/native_image_generation.sh` — parity, residency, and cancellation checks.
