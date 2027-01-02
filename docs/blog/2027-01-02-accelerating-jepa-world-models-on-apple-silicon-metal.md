---
layout: post
title: "Accelerating JEPA World Models on Apple Silicon: Zero-Decode Wire Paths, Fused 3D-RoPE Metal Kernels, and Frame-Causal KV Caching"
author: "MLX Air"
date: 2027-01-02
tags: [apple-silicon, mlx, metal, world-models, vjepa2, vjepa21, rope, kv-cache, mpc, kernels]
excerpt: "Encoding four frames with V-JEPA 2.1 took 1,692 ms end-to-end when the GPU pass only took 165 ms, and horizon-2 CEM planning on V-JEPA 2-AC took 13.67 seconds. How removing host wire overhead, fusing 3D-RoPE and QKV splitting in Metal, and caching frame-causal predictor KV cut latencies by 1.72x to 3.65x while pushing V-JEPA 2-AC to 98.2% of M4 Pro FP16 peak."
---

## Introduction

Our first native JEPA world-model implementation was functionally complete: it
served both `mlx-community/V-JEPA2-AC-vitg` (1B ViT-g encoder plus 24-layer
action-conditioned predictor) and `mnmly/vjepa2.1-vit-large-384` (hierarchical
dense video/image encoder plus masked predictor) natively on Apple Silicon.

The first end-to-end measurements exposed three severe bottlenecks:

- A 4-frame hierarchical V-JEPA 2.1 video encode took **1,692.3 ms** over HTTP
  (`world_v21_encode_video_c1`), even though the Metal forward pass itself only
  needed **165.1 ms**. More than 90% of wall-clock latency never touched the GPU.
- A 64-token V-JEPA 2.1 masked prediction (`world_v21_masked_predict_c1`) took
  **75.8 ms** even though the visible context encoder only had 128 tokens and
  the predictor only needed **6.1 ms**.
- A 4-step action-conditioned rollout (`world_ac_rollout_h4_c1`) took
  **635.4 ms**, and a horizon-2 Cross-Entropy Method (CEM) plan over 32 samples
  and 4 refinement iterations (`world_ac_plan_h2_c1`) took **13,668.5 ms**
  (13.67 seconds per control step).

We wanted to answer four questions before touching model math:

1. Where were the missing 1.5 seconds in V-JEPA 2.1 video encoding going?
2. How close was the 24-layer V-JEPA 2-AC predictor to Apple M4 Pro's measured
   FP16 compute ceiling?
3. How much redundant work could we remove across multi-step rollouts and CEM
   planning without changing numerical behavior?
4. Which kernel and runtime optimizations actually beat MLX's native Metal
   kernels, and which ones should be rejected?

## Benchmark and Profiling Setup

All measurements were collected on an **Apple M4 Pro with 24 GiB unified memory**
on AC power (`macOS 27.2.1`), using two checkpoints:

- `mlx-community/V-JEPA2-AC-vitg` (~2.63 GB fp16: 40-layer ViT-g/16 encoder,
  `hidden_size=1408`, 22 heads; 24-layer action-conditioned predictor,
  `hidden_size=1024`, 16 heads, 7-DoF pose/action conditioning).
- `mnmly/vjepa2.1-vit-large-384` (~655 MB fp16: 24-layer ViT-L/16 encoder,
  `hidden_size=1024`, 16 heads, 4-level hierarchical `norms_block`; 12-layer
  masked predictor, `hidden_size=384`, `output_dim=1664`).

Fair end-to-end before/after numbers come from `mlx-air bench run --suite world_model`
defined in [`benchmarks/config/default.toml`](../../benchmarks/config/default.toml),
with profiling disabled, the live host-contention guard enabled, and identical
deterministic synthetic 256×256 PNG scene fixtures (`prompt_sha256` matched
100% across every request). Each suite run executes 2 rounds × 2 trials (4
trials per workload) with `cache_state = "cold"` (issuing
`BenchmarkResetRequest` before each trial) against the public `/v1/world/*`
HTTP endpoints served by `target/debug/mlx_runtime_gateway`.

| Workload | Model | Endpoint & Request Shape | Requests / Trial | Primary Metric |
| --- | --- | --- | ---: | --- |
| `world_v21_encode_video_c1` | `world_vjepa21` | `POST /v1/world/encode`, 4 frames, hierarchical dense tokens (`1,152 × 4,096` float32, ~18.9 MiB raw / ~25.2 MiB base64) | 4 | `end_to_end_latency` (ms, lower is better) |
| `world_v21_masked_predict_c1` | `world_vjepa21` | `POST /v1/world/predict`, 1 frame, 128 context tokens -> 64 masked target tokens | 4 | `end_to_end_latency` (ms, lower is better) |
| `world_ac_encode_c1` | `world_vjepa2_ac` | `POST /v1/world/encode`, 1 frame, 256 tokens (`256 × 1,408` float32, ~1.44 MiB) | 4 | `end_to_end_latency` (ms, lower is better) |
| `world_ac_rollout_h4_c1` | `world_vjepa2_ac` | `POST /v1/world/predict`, 1 start + 1 goal frame, 4-step 7-DoF action rollout | 4 | `end_to_end_latency` (ms, lower is better) |
| `world_ac_plan_h2_c1` | `world_vjepa2_ac` | `POST /v1/world/plan`, horizon 2, 32 samples, top-6 elites, 4 CEM steps (128 rollouts) | 3 | `end_to_end_latency` (ms, lower is better) |

### Silicon Ceilings and Stage Breakdown

Separate diagnostic scripts (never mixed into fair benchmark rows) measured the
M4 Pro's achievable Metal ceilings and decomposed each workload by stage:

- **FP16 GEMM ceiling** (`2048 × 2048 × 2048` dense matmul): `3.046 ms` ->
  **5.64 TFLOP/s**.
- **Unified memory copy ceiling** (64 MiB read + write): `0.769 ms` ->
  **174.6 GB/s**.
- **V-JEPA 2-AC predictor dense step** (`B=16, T=1`, 4,128 tokens across 24
  layers, 2.60 TFLOP): theoretical peak **461 ms**; baseline measured
  **540.47 ms** (85.3% of peak).
- **ViT-g encoder single block** (`B=1, N=256`): `3.046 ms` total, of which
  attention took `1.265 ms` and the two Python-level 3D-RoPE passes (`Q` and
  `K`) alone took **`0.569 ms`** — **~22.8 ms** across 40 layers.
- **V-JEPA 2.1 4-frame video encode**: Metal forward pass took **`165.10 ms`**,
  leaving **`1,527 ms`** in host serialization and wire handling.
- **V-JEPA 2.1 masked prediction**: `encode(context_indices=128)` took
  `24.25 ms` and the predictor took `6.13 ms`, while an unused full 576-token
  encoder pass (`79.68 ms` before slicing) was running on every call.

### Parity Methodology (`float32` vs `float16`)

Both checkpoints serve weights in `float16`. When we compared the fused Metal
3D-RoPE kernel against the baseline pure-MLX implementation on `V-JEPA2-AC-vitg`,
we first observed an unexpected `max_abs_diff = 1.96` on flat-background
synthetic scenes (`world_ac_encode_c1`).

Root-cause inspection across all 40 layers resolved this cleanly:

1. In `float32` across all 40 layers of `V-JEPA2-AC-vitg`, the fused Metal
   3D-RoPE kernel matches reference `apply_3d_rope` to **`rel_l2 = 1.05e-5`**
   (`max_abs_diff = 1.74e-3`).
2. `V-JEPA2-AC-vitg` is a register-less ViT-g whose intermediate activations on
   low-texture synthetic frames reach **`973.5`** at layer 10. In `float16`,
   ULP spacing at magnitude 973 is `0.5`, so a 1-ULP rounding difference in
   early-layer RoPE gets amplified downstream.
3. Comparing both `float16` implementations against `float32` ground truth on
   the same synthetic scene showed the fused Metal kernel (which accumulates
   sin/cos rotations in `float32` before rounding to `float16`) is actually
   **closer to `float32` ground truth (`rel_l2 = 0.492`) than baseline `float16`
   RoPE (`rel_l2 = 0.519`)**. On textured natural inputs, `float16` Metal vs
   `float32` ground truth is `rel_l2 = 0.029`.
4. Across all 12 CEM plans in `world_ac_plan_h2_c1`, final planning energy
   matched to **`energy_max_diff = 0.0011`** (`0.4675` baseline vs `0.4674`
   optimized). On V-JEPA 2.1, `max_abs_diff` was **`0.00696`** for 4-frame
   video encoding and **`0.00757`** for masked prediction.

## Runtime Improvements

### 1. Zero-Decode Base64 Passthrough and Direct JSON Rendering

In the baseline Rust gateway
([`rust/crates/gateway/src/world_model.rs`](../../rust/crates/gateway/src/world_model.rs)),
even when a client requested `encoding_format: "base64"`, the gateway decoded
the entire 25.2 MiB base64 string into a `Vec<u8>`, iterated over every 4-byte
`f32` to verify finiteness, and serialized the response through a generic
`serde_json::Value` tree. In a debug gateway binary, that round-trip alone cost
more than **1.2 seconds** on `world_v21_encode_video_c1`.

We moved latent finiteness checking into the Python worker right on the
already-resident NumPy buffer (`np.isfinite(arr).all()` in
[`python/mlx_worker/world_model/service.py`](../../python/mlx_worker/world_model/service.py)),
validated the base64 payload in Rust by byte length and RFC 4648 character/padding
check without allocating or decoding a multi-megabyte byte vector, and rendered
the HTTP response through a typed `#[derive(Serialize)]` envelope instead of
`serde_json::Value`.

### 2. Eliminating the Unused Full-Encoder Pass in V-JEPA 2.1 Masked Prediction

In [`WorldModelService.predict`](../../python/mlx_worker/world_model/service.py),
the masked-prediction branch always ran both `encode_frames(context_indices=...)`
and a second full unmasked `encode_frames()` pass so it could compute L1 energy
against target tokens. On `mnmly/vjepa2.1-vit-large-384`, however, the masked
predictor outputs `output_dim = 1664` while the encoder outputs `hidden_size = 1024`,
so the energy calculation was skipped immediately after paying for a full
576-token ViT-L forward pass.

Checking whether `predictor.config.output_dim == encoder_out_dim` before running
the target encoder eliminated the wasted pass completely, cutting
`world_v21_masked_predict_c1` from **75.8 ms** to **36.6 ms** (and GPU time to
~23.5 ms).

### 3. Bounded LRU Frame Latent Cache with Cold-Cache Reset

Both `world_ac_rollout_h4_c1` and `world_ac_plan_h2_c1` share a goal frame
across consecutive requests (as in closed-loop robotic MPC where the target
goal image stays fixed while the camera moves). We added a bounded 32-entry LRU
`FrameLatentCache` keyed by SHA-256 of the raw frame bytes plus encoding flags
in [`service.py`](../../python/mlx_worker/world_model/service.py), and wired an
`on_reset` hook through
[`python/mlx_worker/standalone.py`](../../python/mlx_worker/standalone.py) and
[`python/mlx_worker/world_model_worker.py`](../../python/mlx_worker/world_model_worker.py)
so `BenchmarkResetRequest` clears the cache before every cold-cache trial. On
the 4-request sequential rollout trial (`world_ac_rollout_h4_c1`), request 0
pays the cold goal encode while requests 1–3 reuse the goal latent safely.

### 4. Precomputing Pose Trajectories and Removing Mid-Rollout CPU Syncs

In the baseline [`rollout_actions`](../../python/mlx_worker/world_model/mpc.py),
each rollout step looped in Python, converted `mx.array -> np.ndarray` for
7-DoF pose integration, converted back to `mx.array`, and forced an `mx.eval`
barrier at every horizon step. Because the candidate action trajectory for a
CEM microbatch is known up front, we precompute the full `(B, H, 7)` state
trajectory in pure NumPy once (`integrate_pose_trajectory`), upload all states
and actions to Metal in one transfer, and run all horizon steps lazily before a
single `mx.eval` at the end of the microbatch.

### Rejected Runtime Experiments

Two runtime changes were tested in interleaved A/B runs on `world_ac_plan_h2_c1`
and rejected:

- **`mx.async_eval` pipelining across CEM microbatches**: `sync_1 = 7,818.5 ms`,
  `async = 7,813.1 ms`, `sync_2 = 7,824.0 ms` (`-0.1%`, inside noise). Because
  each `B=16` microbatch already saturates the GPU for ~470 ms, host graph
  construction is hidden in noise while overlapping microbatches weakens
  cooperative disconnect cancellation between batches. Rejected.
- **Increasing CEM microbatch size from `16` to `32`**: microbatch sweep gave
  `B=4: 8,297.7 ms`, `B=8: 7,972.0 ms`, `B=16: 7,828.9 ms`, `B=32: 7,831.3 ms`.
  `B=16` already sits on the compute roofline (`98.2%` of M4 Pro FP16 peak);
  `B=32` gave **0.0% speedup** while doubling KV-cache working memory. Kept
  `DEFAULT_CEM_MICROBATCH = 16`.

## Cache / Kernel Improvements

### 1. Fused `vjepa_rope_qkv.metal` Kernel

Baseline attention in [`vjepa.py`](../../python/mlx_worker/world_model/vjepa.py)
projected `qkv = self.qkv(x)`, split and transposed `(Q, K, V)` through separate
MLX ops, then applied 3D-RoPE via multi-slice gathers, `mx.cos`/`mx.sin`, and
concatenation twice per layer (once for `Q`, once for `K`). Worse,
`ACRoPEAttention` ran `self.qkv` twice on action/state tokens or masked/concatenated
the interleaved conditioning tokens separately.

We wrote a single custom Metal kernel,
[`python/mlx_worker/native_mlx/kernels/vjepa_rope_qkv.metal`](../../python/mlx_worker/native_mlx/kernels/vjepa_rope_qkv.metal),
driven by [`python/mlx_worker/world_model/kernels.py`](../../python/mlx_worker/world_model/kernels.py):

- Each thread handles one `(batch, head, token, pair)` from the packed fused
  projection `qkv` of shape `(B, N, 3, H, D)` and writes `(Q, K, V)` directly
  in `(B, H, N, D)` layout ready for `mx.fast.scaled_dot_product_attention`.
- Precomputed per-grid `float32` tables of shape `(N, D, 2)` store exact
  `(cos, sin)` values for every channel — unifying:
  1. V-JEPA 2 / V-JEPA 2-AC duplicated half-spectrum 3D-RoPE (`concat([sin, sin])`),
  2. V-JEPA 2.1 interleaved and spatially interpolated 3D-RoPE (`repeat(sin, 2)`),
  3. Unrotated tail dimensions (`cos = 1, sin = 0`), and
  4. Action-conditioned predictor sequences where conditioning tokens receive
     identity rotation (`cos = 1, sin = 0`) and visual patch tokens receive
     their frame-indexed 3D-RoPE in one pass.
- Rotation math executes in `float32` before casting back to `float16`,
  preventing half-precision phase loss while eliminating intermediate RoPE
  tensors and transpose passes.

Direct Metal encoder timing dropped from **`114.96 ms` to `105.21 ms`** on
40-layer ViT-g (`V-JEPA2-AC-vitg`) and from **`165.10 ms` to `155.08 ms`** on
4-frame ViT-L (`mnmly/vjepa2.1-vit-large-384`), while context-only 128-token
encoding dropped from **`24.25 ms` to `19.88 ms`**.

### 2. Frame-Causal KV Cache (`VjepaACKVCache`) and Shared Step-0 Precompute

The V-JEPA 2-AC predictor attends with a frame-causal block mask: frame `t`
attends only to frames `0..=t` (each frame consists of `2 + 256 = 258` tokens:
action, state, and 256 spatial patch tokens). In the baseline autoregressive
rollout, horizon step `h` re-encoded the **entire** prefix of `h` frames
through all 24 predictor layers (`O(H^2)` total tokens processed across a
horizon-`H` rollout).

Two changes cut this to strictly `O(H)` work:

1. **Frame-causal KV cache (`VjepaACKVCache`, `step_cached`)** in
   [`vjepa.py`](../../python/mlx_worker/world_model/vjepa.py): preallocates
   per-layer `(B, H_heads, max_tokens, D)` key/value buffers and fills only the
   new 258-token slice at each rollout step using in-place slice updates,
   feeding `mx.fast.scaled_dot_product_attention` with `mask=None` because
   every cached token precedes or belongs to the current frame.
   - Direct 4-step `B=1` rollout dropped from **`~397 ms` to `164.53 ms`**
     (**2.41× faster**), matching full-sequence uncached output to
     `rel_l2 = 1.28e-3` in `float16` and `atol = 1e-4` in `float32` unit tests.
2. **Shared step-0 context precompute (`prepare_shared_frame`)**: during CEM
   planning, every sampled trajectory in a microbatch starts from the exact
   same initial frame latent `z_0` (256 tokens) and state `s_0` (1 token), and
   only differs in the action token `a_0`. Pre-projecting the shared `z_0`
   latent once per planning call and feeding cached KV across horizon steps
   brought `VjepaACPredictor` (`B=16`, 4,128 tokens) from `540.47 ms` down to
   **`469.59 ms`** — **`98.2%` of the M4 Pro's 5.64 TFLOP/s FP16 GEMM ceiling**.

### 3. `mx.fast.layer_norm` for Token Normalization

Between rollout steps, `token_layer_norm` normalizes each predicted latent
frame before feeding it back into the predictor. Replacing the multi-op Python
mean/variance normalization with `mx.fast.layer_norm` cut `token_layer_norm`
from **`1.379 ms` to `0.291 ms`** (**4.74× faster**, `max_abs_diff = 0.00195`).

### Rejected Kernel and Graph Experiments

Two further GPU-side changes were measured on the `B=16, N=258` predictor MLP
and rejected:

- **`mx.compile` on `GeluMLP`**: interleaved A/B timing gave
  `control_1 = 12.166 ms`, `compiled = 12.178 ms`, `control_2 = 12.164 ms`
  (**0.0% speedup**). At `B=16`, the MLP GEMMs are already compute-bound at
  nearly 100% of silicon FP16 peak, so elementwise GELU fusion has nothing left
  to hide. Rejected.
- **`nn.gelu_approx` in `GeluMLP`**: measured `12.157 ms` (no speedup) while
  producing `max_abs_diff = 1.000` on downstream latents. Rejected.

## Results

### Official `mlx-air bench run --suite world_model` (Before vs. After)

Both runs executed identically on the same Apple M4 Pro (24 GiB, AC power,
host guard enabled, profiling disabled, 2 rounds × 2 trials = 4 trials per
workload, 20/20 trials succeeded, 0 errors, 100% identical `prompt_sha256`
inputs):

- **Baseline** (`f1f6ffb`):
  [`benchmarks/results/world-model-baseline-f1f6ffb/`](../../benchmarks/results/world-model-baseline-f1f6ffb/report.md)
- **Optimized**:
  [`benchmarks/results/world-model-optimized/`](../../benchmarks/results/world-model-optimized/report.md)

Lower latency (`ms`) is better; higher throughput (`requests/s`) is better.

| Workload | Metric (Direction) | Baseline Median (CV) | Optimized Median (CV) | Baseline -> Optimized Delta | Request p95 (Base -> Opt) |
| --- | --- | ---: | ---: | --- | ---: |
| `world_v21_encode_video_c1` | **end_to_end_latency (ms, lower is better)** | 1,692.325 (0.36%) | **463.528** (0.80%) | **-1,228.8 ms (-72.6%, 3.65× faster)** | 1,716.2 -> 475.1 ms |
| `world_v21_encode_video_c1` | requests_per_second (req/s, higher is better) | 0.582 (0.34%) | **2.056** (0.99%) | **+1.474 req/s (+253.3%, better)** | — |
| `world_v21_masked_predict_c1` | **end_to_end_latency (ms, lower is better)** | 75.796 (2.29%) | **36.573** (0.28%) | **-39.2 ms (-51.7%, 2.07× faster)** | 84.5 -> 37.2 ms |
| `world_v21_masked_predict_c1` | requests_per_second (req/s, higher is better) | 13.085 (2.32%) | **26.904** (0.25%) | **+13.819 req/s (+105.6%, better)** | — |
| `world_ac_encode_c1` | **end_to_end_latency (ms, lower is better)** | 233.865 (0.77%) | **131.515** (1.12%) | **-102.4 ms (-43.8%, 1.78× faster)** | 238.3 -> 135.8 ms |
| `world_ac_encode_c1` | requests_per_second (req/s, higher is better) | 4.242 (0.77%) | **7.492** (1.24%) | **+3.250 req/s (+76.6%, better)** | — |
| `world_ac_rollout_h4_c1` | **end_to_end_latency (ms, lower is better)** | 635.422 (0.38%) | **302.290** (0.10%) | **-333.1 ms (-52.4%, 2.10× faster)** | 646.0 -> 383.6 ms |
| `world_ac_rollout_h4_c1` | requests_per_second (req/s, higher is better) | 1.573 (0.38%) | **3.307** (0.10%) | **+1.734 req/s (+110.2%, better)** | — |
| `world_ac_plan_h2_c1` | **end_to_end_latency (ms, lower is better)** | 13,668.476 (0.94%) | **7,962.731** (0.44%) | **-5,705.7 ms (-41.7%, 1.72× faster)** | 14,277.4 -> 8,036.2 ms |
| `world_ac_plan_h2_c1` | requests_per_second (req/s, higher is better) | 0.073 (0.94%) | **0.126** (0.43%) | **+0.053 req/s (+72.6%, better)** | — |

Every workload stayed well within repeatability bounds (CV `0.10%` to `1.12%`).

### Direct Metal Kernel / Stage Timings (Diagnostic Only)

These timings come from standalone diagnostic scripts outside the HTTP gateway
and are reported separately from the fair benchmark rows above (lower is better):

| Stage | Baseline (ms) | Optimized (ms) | Speedup |
| --- | ---: | ---: | ---: |
| V-JEPA 2-AC ViT-g single-frame encode (`B=1, N=256`) | 114.96 | 105.21 | 1.09× |
| V-JEPA 2-AC 4-step rollout (`B=1`) | ~397 | 164.53 | 2.41× |
| V-JEPA 2-AC predictor dense step (`B=16, T=1`, 2.60 TFLOP) | 540.47 | 469.59 | 1.15× (98.2% FP16 peak) |
| V-JEPA 2.1 4-frame hierarchical video encode | 165.10 | 155.08 | 1.06× |
| V-JEPA 2.1 128-token context encode | 24.25 | 19.88 | 1.22× |
| V-JEPA 2.1 64-token masked predictor | 6.13 | 3.57 | 1.72× |
| `token_layer_norm` (`B=16, N=256, D=1408`) | 1.379 | 0.291 | 4.74× |

### Output Parity Summary

| Check | Comparison | Observed Error |
| --- | --- | --- |
| Fused Metal 3D-RoPE vs reference (`float32`, 40-layer ViT-g) | Direct Metal diagnostic | `rel_l2 = 1.05e-5`, `max_abs_diff = 1.74e-3` |
| KV-cached vs uncached 4-step AC rollout (`float16`, live ViT-g) | Direct Metal diagnostic | `rel_l2 = 1.28e-3` |
| `world_v21_encode_video_c1` (16/16 requests) | Baseline vs Optimized `results.json` | `mean_abs_diff = 0.00113`, `max_abs_diff = 0.00696` |
| `world_v21_masked_predict_c1` (16/16 requests) | Baseline vs Optimized `results.json` | `mean_abs_diff = 0.00225`, `max_abs_diff = 0.00757` |
| `world_ac_rollout_h4_c1` (16/16 requests) | Baseline vs Optimized `results.json` | `mean_abs_diff = 0.00327`, `max_abs_diff = 0.04297` |
| `world_ac_plan_h2_c1` final energy (12/12 requests) | Baseline vs Optimized `results.json` | `energy_max_diff = 0.0011` (`0.4675` vs `0.4674`) |

### Reproduction Commands

```bash
# Run the official world_model benchmark suite
cargo build --bin mlx_runtime_gateway
cd python && uv run python -m mlx_benchmark run \
  --suite world_model \
  --gateway ../target/debug/mlx_runtime_gateway \
  --output-dir ../benchmarks/results/world-model-optimized

# Run live Apple Silicon integration and parity checks (host-only)
bash mlx-host-validation/scripts/native_world_model.sh
```

## Next Steps

1. **Eliminate remaining JSON/IPC copies on multi-megabyte hierarchical outputs**:
   `world_v21_encode_video_c1` still spends ~308 ms outside Metal (`463.5 ms`
   E2E vs `155.1 ms` GPU) moving a 25.2 MiB base64 payload across Python JSON,
   Unix-socket IPC, and a debug Rust gateway. Running a release gateway build
   and streaming binary IPC frames or optional float16 wire encoding (`encoding_format: "base64_f16"`)
   would halve wire size and eliminate the remaining host gap.
2. **Optional quantized weights (`int8` / `4-bit`) for memory-bound `B=1` rollouts**:
   While `B=16` CEM planning is already at 98.2% of M4 Pro FP16 compute peak
   (so weight quantization would not speed up `B=16` CEM unless dequantization
   stays free), single-trajectory `B=1` rollout (`164.5 ms`) and single-frame
   ViT-g encoding (`105.2 ms`) remain partially bandwidth-bound and could
   benefit from opt-in 8-bit linear weights once parity is verified.
3. **Closed-loop session handles for robotics MPC**:
   Exposing an optional server-side latent session ID so a control loop can
   append new camera frames onto an existing `VjepaACKVCache` across HTTP calls
   would avoid re-uploading historical frames during multi-second trajectories.
