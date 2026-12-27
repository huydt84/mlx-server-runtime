---
layout: post
title: "Drawing Images on a Mac: Where 26 Seconds and 12.7 GiB Go"
author: "MLX Air"
date: 2026-12-27
tags: [apple-silicon, mlx, metal, diffusion, images, flux2, z-image, vae, kernels, memory]
excerpt: "A 4 GB image model needed 12.7 GiB to draw a 1024x1024 picture. Convolving in bands cut that to 5.5 GiB with the same image. Why requests only got 11% to 14% faster, and why tiling, 8-bit attention, and step caching did not earn a place in the defaults."
---

## Introduction

FLUX.2-klein-4B is distilled to draw an image in four steps, and its 4-bit weights
take 3.75 GiB. Our first version was correct, but a 1024×1024 image took about
**26 s** and memory peaked at **12.7 GiB**. Z-Image-Turbo took about 87 s and
peaked at 14.3 GiB. On a 24 GB Mac that leaves little room for anything else.

We wanted to know three things:

1. What needs three times the memory of the weights?
2. How much of the time can better kernels save?
3. Do the usual shortcuts pay off here: tiling, 8-bit attention, skipping steps?

## Benchmark and Profiling Setup

All numbers come from a 24 GB M4 Pro running
`mflux-community/flux2-klein-4b-mflux-q4` and
`mflux-community/z-image-turbo-mflux-q4`.

The before/after comparison uses `mlx-air bench run --suite image_generation`,
which sends requests to the public HTTP endpoints with profiling off, one at a
time. The primary metric is end-to-end latency, including PNG encoding.

| Workload | Request |
| --- | --- |
| `image_flux2_1024_c1` | FLUX.2-klein draws 1024×1024 in 4 steps |
| `image_edit_1024_c1` | FLUX.2-klein edits a 1024×1024 picture in 4 steps |
| `image_z_1024_c1` | Z-Image-Turbo draws 1024×1024 in 8 steps |

Stage times, kernel tables, and memory come from separate diagnostic scripts that
call the pipeline directly.

### What counts as the same image

Our target was 45 dB of PSNR against `mlx-vlm`, and the first images missed it
with 23 to 39 dB. The reference cannot meet that target against itself. The 4-bit
checkpoints compute in `bfloat16`, whose rounding grows from step to step: adding
noise of 1e-4 to the starting latents of `mlx-vlm` moved its own image to 41 dB,
and 1e-3 moved it to 34 dB.

We therefore compare in `float32`, at 512×512. On our first prompt the images match
`mlx-vlm` at 78 to 86 dB, and no pixel differs by more than one level out of 255.
The prompt of the validation script is harder for Z-Image: 50.1 dB, with 2% of
pixel values off by more than one level. That is not a cost of the optimizations
below, since the code before them reached 49.6 dB on the same prompt. FLUX.2-klein
reaches 81 dB there, and 88 dB for an edit. The images we serve are in `bfloat16`
and differ visibly more: 29 dB for FLUX.2-klein and 19 dB for Z-Image.

## Runtime Improvements

### Where the time goes

One 1024×1024 image before optimization, lower is better:

| Stage | FLUX.2-klein | Z-Image-Turbo |
| --- | ---: | ---: |
| Text encoder | 0.19 s | 0.05 s |
| Transformer, per step | 5.99 s | 10.69 s |
| **Transformer, all steps** | **24.0 s** | **85.5 s** |
| Autoencoder | 1.47 s | 1.55 s |
| Peak memory | 12.7 GiB | 14.3 GiB |

We had expected the text encoder and autoencoder to take 35% to 50% of a
four-step image. They take about 6%.

### Keeping networks loaded only when they fit

The three networks run one after another. When their weights plus 2 GiB of
working memory fit the budget, all of them stay loaded. Otherwise each is loaded
for its stage and dropped. Each stage is a function that receives the network. With
the more obvious `with` block, its variable would still point at the network after
the block ends, and the memory would stay in use.

The text features of the 16 most recent prompts are kept as well. This saves a
fraction of a second when all networks are loaded, and the loading of the whole
text encoder when they are not.

The validation script serves both models with a quarter of the usable memory, which
is too little to keep any of them loaded. At 512×512 the images were identical and
macOS did not swap. FLUX.2-klein took 5.5 s, against 5.7 s for the first request
with everything loaded, and Z-Image took 18.7 s both ways. These are single requests,
and the weights were already in the file cache. Reading them from disk would cost
more.

## Cache / Kernel Improvements

### Convolution in bands

The peak came from the autoencoder. MLX computes a 3×3 convolution with the
Winograd method, which multiplies less but first writes a transformed copy of the
whole input. For 256 channels at 1024×1024 that copy takes 2.3 GiB, for an output
of 0.5 GiB. MLX also evaluated several of these layers before freeing anything.

We now evaluate each residual block on its own and run convolutions over 128 rows
at a time, with one extra row at each edge. Single convolutions got faster as well:

| 3×3 convolution | Whole image | Bands of 128 rows |
| --- | ---: | ---: |
| 1024×1024, 256→256 channels | 131 ms, +2.30 GiB | **108 ms, +0.00 GiB** |
| 1024×1024, 256→128 channels | 98 ms, +1.85 GiB | **73 ms, +0.06 GiB** |
| 1024×1024, 128→128 channels | 58 ms, +1.15 GiB | **42 ms, +0.00 GiB** |
| 512×512, 512→512 channels | 90 ms, +1.19 GiB | **84 ms, +0.14 GiB** |

Beyond the weights, a whole decode needed 8.9 GiB at first, 5.0 GiB with separate
evaluation, and 1.7 GiB with bands. Bands make the whole decode slower, 1.06 s
instead of 0.95 s, although each convolution gets faster. We accept 0.1 s of a
25 s request for that. Both decodes are equally far from a `float32` decode:
53.9 dB.

### Tiling, rejected

The usual answer to decoder memory is to decode overlapping tiles and blend them.
Compared with decoding the whole image, lower time and higher PSNR are better:

| 1024×1024 decode | Time | Extra memory | PSNR |
| --- | ---: | ---: | ---: |
| Whole | 1.36 s | 8.89 GiB | |
| 512-pixel tiles, 128 shared | 2.79 s | 2.59 GiB | 31.7 dB |
| 768-pixel tiles, 128 shared | 2.72 s | 5.01 GiB | 32.9 dB |

The autoencoder normalizes over the whole picture, so a tile gets different
brightness and contrast from the same area of a full decode. Blending hides the
seam and not the shift. Bands use less memory, take less time, and avoid the
error, so we did not ship tiling. This table was measured before the other
decoder changes.

### Normalization without a `float32` copy

Group normalization in `bfloat16` is inaccurate, so we had converted the image to
`float32` first. At 1024×1024 with 128 channels that took 36 ms per
normalization. `group_statistics.metal` computes the 32 means and variances in one
pass over the original values, and a compiled expression applies them together
with SiLU. The same step takes 4.8 ms and is as accurate.

### Rotation and head layout in one pass

Rotary embedding converted queries and keys to `float32` pairs, multiplied, and
converted back, then moved the attention heads. `axial_rope.metal` does all of it
in one pass: 0.35 ms instead of 2.87 ms for 4,128 tokens.

### Unpacking weights once

About 80% of a transformer block is 4-bit matrix products:

| Part of one FLUX.2-klein block | Before | After |
| --- | ---: | ---: |
| Input projection | 134.9 ms | 119.7–123.2 ms |
| Output projection | 59.0 ms | 53.8 ms |
| Attention | 40.2 ms | 39.8 ms |
| Rotation of queries and keys | 11.4 ms | in one kernel |
| Feed-forward activation | 6.2 ms | 2.6–3.3 ms |
| Everything else | 3.9 ms | 2.2 ms |
| **Whole block** | **243.7 ms** | **216.9–217.7 ms** |

MLX's packed product unpacks the weights again for every 32 tokens. That is right
for a few tokens and wasteful for 4,128. Unpacking the whole matrix first and
using a dense product wins from 512 tokens on: 54.8 ms instead of 59.9 ms at 4,096
tokens. Both have the same error against `float32`, 2.2e-3.

There is little left here. A dense product of this size reaches 5.9 trillion
operations per second on this GPU, and we are now at that number.

### 8-bit attention, rejected

SageAttention computes attention scores with 8-bit integers. It is fast on GPUs
with an 8-bit dot product, which the M4's GPU does not have. Scores of 24 heads
over 4,096 tokens, lower is better:

| Method | Time |
| --- | ---: |
| Half-precision 8×8 matrix products | **42.9 ms** |
| 8-bit inputs, 32-bit arithmetic | 216 ms |
| 8-bit inputs, 16-bit products | 953 ms |
| MLX's complete attention, for scale | 38.4 ms |

It was five times slower before any loss of quality, so there is no option for it.

### Skipping steps, off by default

TeaCache reuses the last result while the transformer's input has hardly changed.
TaylorSeer extrapolates from the two results before. We compared both with simply
asking for fewer steps. Three prompts at 384×384 on Z-Image-Turbo, PSNR against the
image of all eight steps:

| Method | Transformer passes | PSNR per prompt |
| --- | ---: | --- |
| 6 steps | 6 | 21.2, 16.7, 22.8 dB |
| 5 steps | 5 | 19.5, 14.4, 22.4 dB |
| TeaCache, threshold 0.2 | 6, 5, 5 | 26.3, 15.2, 20.9 dB |
| TaylorSeer | 5 | 23.5, 19.4, 21.6 dB |

TaylorSeer stays closer than five steps on two of three prompts. All of these
images look good, but they are different images: details in the background change.
Three prompts are too few to rank the methods. Both are available through
`MLX_RUNTIME_IMAGE_STEP_CACHE` and off by default. On FLUX.2-klein, whose four
steps are already far apart, skipping one gave 17 to 19 dB.

## Results

Same machine, same suite, same prompts, four trials of two images per row. Lower
latency is better. `383393b` is the first correct version; `eed3021` has everything
described above.

| 1024×1024 request, end-to-end latency | Before (`383393b`) | After (`eed3021`) | Change |
| --- | ---: | ---: | --- |
| FLUX.2-klein, draw, 4 steps | 26.11 s (CV 3.52%) | **23.12 s** (CV 0.58%) | 11% lower, better |
| FLUX.2-klein, edit, 4 steps | 60.60 s (CV 1.92%) | **52.75 s** (CV 1.16%) | 13% lower, better |
| Z-Image-Turbo, draw, 8 steps | 93.19 s (CV 0.58%) | **79.92 s** (CV 1.49%) | 14% lower, better |

Peak memory comes from the separate diagnostic scripts, lower is better:

| 1024×1024 image | Before | After |
| --- | ---: | ---: |
| FLUX.2-klein | 12.65 GiB | **5.50 GiB** |
| Z-Image-Turbo | 14.27 GiB | **7.12 GiB** |

The two builds were not measured under equal memory pressure. macOS swapped twice
while the old build was running, in an edit and in a Z-Image trial, and the
benchmark stopped. We resumed it with the same limits, and every trial in the table
ran without swapping. The new build ran from start to end without a stop. The first
old trials ran before the new build and the rest after it. The gain for Z-Image is
larger than its diagnostic step times suggest (10.69 s before, 9.88 s after, or 8%),
so part of it may come from memory pressure rather than from faster kernels.

Prompts and seeds were identical, but no image is byte-identical between the builds.
That is the `bfloat16` rounding described above. In `float32` the new build passes
the 45 dB gate against `mlx-vlm`.

Results: [`image-generation-baseline-383393b`](../../benchmarks/results/image-generation-baseline-383393b/)
and [`image-generation-optimized-eed3021`](../../benchmarks/results/image-generation-optimized-eed3021/).

### Reproduce

```bash
bash scripts/stage-mlx-air.sh --output-dir /tmp/mlx-air-images
/tmp/mlx-air-images/bin/mlx-air bench run --suite image_generation --output-dir /tmp/image-results
bash mlx-host-validation/scripts/native_image_generation.sh
```

## Next Steps

1. **Fewer operations.** The matrix products run at the speed of dense products on
   this GPU. A faster image needs less arithmetic, not a better kernel.
2. **Larger images.** A 2048×2048 decode still needs about 9 GiB beyond the weights,
   and the residency rule does not account for it.
3. **Step caching at scale.** Three prompts cannot rank TeaCache and TaylorSeer. A
   larger set with a perceptual metric could.
