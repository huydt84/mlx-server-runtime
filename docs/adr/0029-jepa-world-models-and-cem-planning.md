# 0029. Native JEPA World Models and In-Worker CEM Planning

- Status: Accepted
- Date: 2027-01-02

## Context

Yann LeCun's JEPA world models (V-JEPA 2, V-JEPA 2-AC, and V-JEPA 2.1) predict
in latent embedding space rather than pixel space. Serving them locally on
Apple Silicon imposes four constraints:

1. Upstream checkpoints diverge in weight layout and rotary embedding math.
   V-JEPA 2 and V-JEPA 2-AC use Meta's original duplicated half-spectrum 3D-RoPE
   and single final `LayerNorm`, whereas V-JEPA 2.1 switches to interleaved
   3D-RoPE, adds interpolated spatial positions, adds a dedicated `tubelet_size=1`
   image patch embedder plus modality embeddings, and uses per-level
   `norms_block` for hierarchical dense features. In addition, MLX-converted
   checkpoints store 3D convolution kernels in `(O, T, H, W, C)` layout while
   PyTorch safetensors store `(O, C, T, H, W)`.
2. Action-conditioned planning (CEM/MPC) evaluates dozens to hundreds of
   candidate action trajectories over multiple iterations. Sending each
   candidate rollout over HTTP and Unix-socket IPC would add thousands of
   round-trips and serialize megabytes of intermediate latent tensors.
3. Evaluating hundreds of CEM trajectories in one Metal batch can exceed the
   working set of a 16–24 GiB unified-memory Mac.
4. `mlx-community/V-JEPA2-AC-vitg` carries leftover base-V-JEPA 2 predictor
   fields in `config.json` (`pred_hidden_size: 384`, 12 layers) while its
   safetensors actually hold the 24-layer, 1024-wide action-conditioned
   predictor.

## Decision

- A JEPA checkpoint (`model_type` in `{vjepa2, vjepa21, vjepa2_1}`,
  `VJEPA2Model`/`VJEPA21Model` architectures, or `hf_repo` containing `vjepa2`)
  runs as a standalone `world-model` instance with its own worker loop
  (`python/mlx_worker/world_model_worker.py`) and dedicated endpoints
  `POST /v1/world/encode`, `POST /v1/world/predict`, and `POST /v1/world/plan`.
- One unified native MLX encoder (`VjepaEncoder`) serves V-JEPA 2, V-JEPA 2-AC,
  and V-JEPA 2.1 by parameterizing RoPE expansion (`interleaved` vs duplicated),
  optional RoPE interpolation, modality embeddings, and hierarchical
  `norms_block`. Weight loading infers predictor dimensions and Conv3d layout
  from safetensors shapes rather than trusting leftover config fields, and
  excludes legacy `original/*.pth` files during Hub downloads.
- Action-conditioned rollout and CEM trajectory optimization run inside the
  Python worker (`rollout_actions`, `plan_cem`) in microbatches
  (`DEFAULT_CEM_MICROBATCH = 16`), using pure NumPy extrinsic `xyz` Euler
  pose integration (`integrate_pose_trajectory`) so `scipy` is not added as a
  dependency. Cooperative cancellation is polled between CEM steps and
  microbatches.
- Multi-step action-conditioned rollouts use a frame-causal KV cache
  (`VjepaACKVCache`, `step_cached`) and shared step-0 frame precomputation
  (`prepare_shared_frame`) so horizon-`H` rollouts perform `O(H)` rather than
  `O(H^2)` predictor work while keeping `float32` parity.
- A fused Metal kernel (`vjepa_rope_qkv.metal`) splits the fused QKV projection
  and applies either duplicated V-JEPA 2 3D-RoPE, interleaved/interpolated
  V-JEPA 2.1 3D-RoPE, or AC conditioning-token identity RoPE in one pass using
  cached `float32` `(N, D, 2)` `(cos, sin)` tables.
- Latent tensors travel over IPC as base64 little-endian `float32` buffers,
  matching `EmbeddingResponse`. Worker-side NumPy finiteness checks allow the
  Rust gateway to pass validated `encoding_format: "base64"` payloads straight
  through without decoding multi-megabyte hierarchical tensors, and
  `WorldModelService` maintains a bounded 32-entry LRU `FrameLatentCache`
  cleared on `BenchmarkResetRequest`. Frame payloads are never echoed in debug
  output or error messages.

## Consequences

- V-JEPA 2-AC (`mlx-community/V-JEPA2-AC-vitg`, ~2.6 GB fp16), V-JEPA 2.1
  (`mnmly/vjepa2.1-vit-large-384`, ~0.65 GB fp16; `apiantonio/vjepa2.1-vit-base-384`),
  and official `facebook/vjepa2-*` checkpoints run natively on Apple Silicon
  with no PyTorch runtime dependency.
- World-model endpoints are custom (`/v1/world/*`) because no OpenAI schema
  exists for latent world models or MPC planning.
- Requests are stateless at the HTTP layer while sharing a bounded internal
  `FrameLatentCache` for repeated goal/context frames (resettable via
  `BenchmarkResetRequest`); if high-frequency closed-loop control later needs
  persistent multi-step `VjepaACKVCache` handles across HTTP calls, an explicit
  session cache can be added inside `WorldModelService` without changing the
  core networks.

## Code

- `python/mlx_worker/model_kind.py` — `_kind_from_config`: routes JEPA
  checkpoints to the `world-model` kind.
- `python/mlx_worker/world_model/checkpoint.py` — `is_world_model_config`,
  `detect_architecture`, `parse_world_config`, `resolve_checkpoint`: inspects
  metadata, resolves safetensors without legacy `.pth` archives, and infers
  predictor shapes from weight headers.
- `python/mlx_worker/world_model/rope.py` — `rotate_queries_or_keys`,
  `apply_3d_rope`, `build_action_block_causal_mask`: implements both V-JEPA 2
  duplicated and V-JEPA 2.1 interleaved 3D-RoPE plus frame-causal masks.
- `python/mlx_worker/native_mlx/kernels/vjepa_rope_qkv.metal` &
  `python/mlx_worker/world_model/kernels.py` — `fused_rope_qkv`,
  `vjepa_rope_table`, `ac_rope_table`: fused Metal QKV split + 3D-RoPE kernel
  and cached `float32` `(cos, sin)` tables.
- `python/mlx_worker/world_model/vjepa.py` — `VjepaEncoder`,
  `VjepaACPredictor`, `VjepaACKVCache`, `VjepaMaskedPredictor`: native MLX
  encoder, frame-causal KV-cached AC predictor, and masked predictor.
- `python/mlx_worker/world_model/mpc.py` — `compute_new_pose`,
  `integrate_pose_trajectory`, `rollout_actions`, `plan_cem`: pure NumPy pose
  composition, `mx.fast.layer_norm`, and microbatched in-worker CEM planning.
- `python/mlx_worker/world_model/weights.py` — `load_world_model`: maps all
  supported Hugging Face and MLX safetensors naming conventions.
- `python/mlx_worker/world_model/service.py` — `WorldModelService`,
  `FrameLatentCache`: frame decoding, LRU latent caching, ImageNet
  preprocessing, encode/predict/plan dispatch, and timing.
- `python/mlx_worker/world_model_worker.py` — `run_world_model_worker`:
  standalone worker bootstrap, warmup, reset hook, and request loop.
- `rust/crates/gateway/src/world_model.rs` — `WorldTask`,
  `parse_encode_request`, `parse_predict_request`, `parse_plan_request`,
  `render_encode_response`, `render_predict_response`, `render_plan_response`:
  HTTP validation and zero-decode base64 response rendering.
- `rust/crates/gateway/src/http.rs` — `ModelEndpoint::WorldModel`,
  `handle_world_model_request`: endpoint isolation, admission, and disconnect
  cancellation.
