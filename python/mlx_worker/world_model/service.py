"""Request validation, preprocessing, and serving for world-model instances."""

from __future__ import annotations

import base64
import hashlib
import time
from collections import OrderedDict
from collections.abc import Callable

import mlx.core as mx
import numpy as np
from PIL import Image

from ..ipc import (
    WorkerCommandError,
    WorldEncodeRequest,
    WorldEncodeResponse,
    WorldPlanRequest,
    WorldPlanResponse,
    WorldPooling,
    WorldPredictRequest,
    WorldPredictResponse,
)
from ..native_mlx.vision.preprocess import decode_image_source
from .checkpoint import WorldModelConfig
from .mpc import (
    WorldModelCancelled,
    l1_energy,
    plan_cem,
    rollout_actions,
    token_layer_norm,
)
from .weights import LoadedWorldModel

ShouldCancel = Callable[[], bool]


class WorldInputError(ValueError):
    """A world-model request error the client can fix. Never quotes raw images."""


def decode_frame(encoded: str) -> Image.Image:
    """Decode one base64-encoded PNG, JPEG, or WebP frame."""

    try:
        return decode_image_source(
            f"data:image/png;base64,{encoded}", allow_local_paths=False
        ).image
    except Exception as exc:
        raise WorldInputError(
            "a frame is not a readable PNG, JPEG, or WebP image"
        ) from exc


def preprocess_frames(frames: list[Image.Image], config: WorldModelConfig) -> mx.array:
    """Resize, center-crop, and ImageNet-normalize frames into ``(1, T, H, W, 3)``."""

    crop = config.crop_size
    short_side = max(crop, config.resize_short_side)
    mean = np.asarray(config.mean, dtype=np.float32).reshape(1, 1, 3)
    std = np.asarray(config.std, dtype=np.float32).reshape(1, 1, 3)
    arrays: list[np.ndarray] = []

    for image in frames:
        rgb = image.convert("RGB")
        width, height = rgb.size
        if min(width, height) != short_side:
            if width <= height:
                new_w = short_side
                new_h = max(crop, round(height * short_side / width))
            else:
                new_h = short_side
                new_w = max(crop, round(width * short_side / height))
            rgb = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (rgb.width - crop) // 2
        top = (rgb.height - crop) // 2
        cropped = rgb.crop((left, top, left + crop, top + crop))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        arr = (arr - mean) / std
        arrays.append(arr)

    stacked = np.stack(arrays, axis=0)[None, ...]
    return mx.array(stacked, dtype=mx.float32)


def encode_f32_base64(tensor: mx.array) -> tuple[str, tuple[int, ...]]:
    """Serialize an MLX tensor as base64 little-endian float32 bytes."""

    arr = np.ascontiguousarray(np.asarray(tensor.astype(mx.float32)), dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise ValueError("world model produced non-finite latent values")
    return base64.b64encode(arr.tobytes()).decode("ascii"), tuple(
        int(dim) for dim in arr.shape
    )


def pool_tokens(tokens: mx.array, pooling: WorldPooling) -> mx.array:
    """Apply ``mean`` or ``tokens`` pooling to ``(1, N, D)`` patch tokens."""

    if pooling == "mean":
        return mx.mean(tokens, axis=1)[0]
    return tokens[0]


class FrameLatentCache:
    """Bounded LRU cache of encoded single-frame latents keyed by frame SHA-256."""

    def __init__(self, capacity: int = 32) -> None:
        self._capacity = capacity
        self._entries: OrderedDict[tuple[str, bool], tuple[mx.array, int, int]] = (
            OrderedDict()
        )

    def get(self, key: tuple[str, bool]) -> tuple[mx.array, int, int] | None:
        """Return ``(tokens, h_patches, w_patches)`` when cached, refreshing LRU."""

        value = self._entries.get(key)
        if value is not None:
            self._entries.move_to_end(key)
        return value

    def put(self, key: tuple[str, bool], value: tuple[mx.array, int, int]) -> None:
        """Insert or refresh one encoded frame latent, evicting the oldest entry."""

        self._entries[key] = value
        self._entries.move_to_end(key)
        while len(self._entries) > self._capacity:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        """Drop all cached frame latents."""

        self._entries.clear()


class WorldModelService:
    """Serves encode, predict, and plan requests with one loaded world model."""

    def __init__(self, model_ref: str, loaded: LoadedWorldModel) -> None:
        self.model_ref = model_ref
        self._loaded = loaded
        self._config = loaded.config
        self._frame_cache = FrameLatentCache()

    def reset_cache(self) -> None:
        """Clear cached frame latents between cold-cache benchmark trials."""

        self._frame_cache.clear()

    def handle_encode(
        self,
        request: WorldEncodeRequest,
        should_cancel: ShouldCancel = lambda: False,
    ) -> WorldEncodeResponse | WorkerCommandError:
        """Encode frames into latent features."""

        return self._run(
            request.request_id, lambda: self._encode(request, should_cancel)
        )

    def handle_predict(
        self,
        request: WorldPredictRequest,
        should_cancel: ShouldCancel = lambda: False,
    ) -> WorldPredictResponse | WorkerCommandError:
        """Predict future or masked latent states."""

        return self._run(
            request.request_id, lambda: self._predict(request, should_cancel)
        )

    def handle_plan(
        self,
        request: WorldPlanRequest,
        should_cancel: ShouldCancel = lambda: False,
    ) -> WorldPlanResponse | WorkerCommandError:
        """Plan an action trajectory toward a goal frame using CEM."""

        return self._run(request.request_id, lambda: self._plan(request, should_cancel))

    def _run(self, request_id: str, fn: Callable[[], object]) -> object:
        try:
            return fn()
        except WorldInputError as exc:
            code, message = "INVALID_REQUEST", str(exc)
        except WorldModelCancelled:
            code, message = "WORKER_ERROR", "world model request was cancelled"
        except Exception as exc:
            code = "WORKER_ERROR"
            message = f"world model inference failed ({type(exc).__name__})"
        return WorkerCommandError(code=code, request_id=request_id, message=message)

    def _check_model(self, model: str) -> None:
        if model != self.model_ref:
            raise WorldInputError(
                f"requested model is not served by this worker "
                f"(serves world-model='{self.model_ref}')"
            )

    def _encode(
        self, request: WorldEncodeRequest, should_cancel: ShouldCancel
    ) -> WorldEncodeResponse:
        self._check_model(request.model)
        if not request.frames_base64:
            raise WorldInputError("at least one frame is required")
        if request.hierarchical and not self._config.hierarchical_layers:
            raise WorldInputError(
                f"architecture '{self._config.architecture}' does not produce hierarchical features"
            )
        t0 = time.perf_counter()
        images = [decode_frame(frame) for frame in request.frames_base64]
        video = preprocess_frames(images, self._config)
        t1 = time.perf_counter()
        if should_cancel():
            raise WorldModelCancelled()

        result = self._loaded.encoder(video, return_hierarchical=request.hierarchical)
        tokens = (
            result.hierarchical_tokens
            if request.hierarchical and result.hierarchical_tokens is not None
            else result.tokens
        )
        if request.normalize:
            tokens = token_layer_norm(tokens)
        pooled = pool_tokens(tokens, request.pooling)
        mx.eval(pooled)
        t2 = time.perf_counter()

        latent_b64, shape = encode_f32_base64(pooled)
        return WorldEncodeResponse(
            request_id=request.request_id,
            model=request.model,
            architecture=self._config.architecture,
            mode=result.mode,
            grid=result.grid,
            shape=shape,
            latent_base64=latent_b64,
            frames=len(images),
            tokens=int(tokens.shape[1]),
            preprocess_latency_ms=round((t1 - t0) * 1000),
            encode_latency_ms=round((t2 - t1) * 1000),
        )

    def _predict(
        self, request: WorldPredictRequest, should_cancel: ShouldCancel
    ) -> WorldPredictResponse:
        self._check_model(request.model)
        if not request.frames_base64:
            raise WorldInputError("at least one context frame is required")
        if request.actions:
            return self._predict_ac(request, should_cancel)
        if request.context_indices and request.target_indices:
            return self._predict_masked(request, should_cancel)
        raise WorldInputError(
            "provide either actions and states or context_indices and target_indices"
        )

    def _predict_ac(
        self, request: WorldPredictRequest, should_cancel: ShouldCancel
    ) -> WorldPredictResponse:
        predictor = self._loaded.ac_predictor
        if predictor is None:
            raise WorldInputError(
                f"model '{self.model_ref}' ({self._config.architecture}) does not have an action-conditioned predictor"
            )
        t0 = time.perf_counter()
        if should_cancel():
            raise WorldModelCancelled()

        encoded_ctx, h_patches, w_patches = self._encode_per_frame_b64(
            request.frames_base64, normalize=request.normalize
        )
        goal_latent: mx.array | None = None
        if request.goal_frames_base64:
            encoded_goal, _, _ = self._encode_per_frame_b64(
                request.goal_frames_base64[-1:], normalize=request.normalize
            )
            goal_latent = encoded_goal[:, 0, :, :]
        t1 = time.perf_counter()

        states = np.asarray(request.states, dtype=np.float32)
        actions = np.asarray(request.actions, dtype=np.float32)
        if states.shape[0] != encoded_ctx.shape[1]:
            raise WorldInputError(
                f"states length ({states.shape[0]}) must match context frames ({encoded_ctx.shape[1]})"
            )
        rollout = rollout_actions(
            predictor,
            encoded_ctx,
            states[None, :, :],
            actions[None, :, :],
            h_patches=h_patches,
            w_patches=w_patches,
            normalize_reps=request.normalize,
            should_cancel=should_cancel,
        )
        energy: float | None = None
        if goal_latent is not None:
            energy_arr = l1_energy(rollout.final_latent, goal_latent)
            mx.eval(energy_arr)
            energy = float(np.asarray(energy_arr, dtype=np.float32)[0])
        pooled = pool_tokens(rollout.final_latent, request.pooling)
        mx.eval(pooled)
        t2 = time.perf_counter()

        latent_b64, shape = encode_f32_base64(pooled)
        pred_states = tuple(
            tuple(float(v) for v in row) for row in rollout.predicted_states[0]
        )
        return WorldPredictResponse(
            request_id=request.request_id,
            model=request.model,
            architecture=self._config.architecture,
            shape=shape,
            predicted_latent_base64=latent_b64,
            predicted_states=pred_states,
            energy=energy,
            frames=len(request.frames_base64),
            steps=len(request.actions),
            encode_latency_ms=round((t1 - t0) * 1000),
            predict_latency_ms=round((t2 - t1) * 1000),
        )

    def _predict_masked(
        self, request: WorldPredictRequest, should_cancel: ShouldCancel
    ) -> WorldPredictResponse:
        predictor = self._loaded.masked_predictor
        if predictor is None:
            raise WorldInputError(
                f"model '{self.model_ref}' ({self._config.architecture}) does not have a masked latent predictor"
            )
        t0 = time.perf_counter()
        frames = [decode_frame(frame) for frame in request.frames_base64]
        video = preprocess_frames(frames, self._config)
        if should_cancel():
            raise WorldModelCancelled()

        need_hier = predictor.config.hierarchical_input_levels > 1
        num_frames = int(video.shape[1])
        h_patches = int(video.shape[2]) // self._config.patch_size
        w_patches = int(video.shape[3]) // self._config.patch_size
        is_image = (
            self._loaded.encoder.patch_embed_img is not None
            and self._config.img_temporal_dim_size is not None
            and num_frames == self._config.img_temporal_dim_size
        )
        if is_image:
            t_patches = num_frames
            mode = "image"
        else:
            padded_frames = max(
                self._config.tubelet_size,
                (
                    (num_frames + self._config.tubelet_size - 1)
                    // self._config.tubelet_size
                )
                * self._config.tubelet_size,
            )
            t_patches = padded_frames // self._config.tubelet_size
            mode = "video"
        total_tokens = t_patches * h_patches * w_patches
        ctx_indices = list(request.context_indices)
        tgt_indices = list(request.target_indices)
        for name, indices in (
            ("context_indices", ctx_indices),
            ("target_indices", tgt_indices),
        ):
            if any(idx < 0 or idx >= total_tokens for idx in indices):
                raise WorldInputError(
                    f"field '{name}' contains an index outside 0..{total_tokens - 1}"
                )

        ctx_arr = mx.array([ctx_indices], dtype=mx.int32)
        tgt_arr = mx.array([tgt_indices], dtype=mx.int32)
        ctx_enc = self._loaded.encoder(
            video, return_hierarchical=need_hier, context_indices=ctx_arr
        )
        ctx_tokens = (
            ctx_enc.hierarchical_tokens
            if need_hier and ctx_enc.hierarchical_tokens is not None
            else ctx_enc.tokens
        )
        encoder_out_dim = int(ctx_tokens.shape[-1])
        need_target_truth = predictor.config.output_dim == encoder_out_dim
        full_tokens: mx.array | None = None
        if need_target_truth:
            full_enc = self._loaded.encoder(video, return_hierarchical=need_hier)
            full_tokens = (
                full_enc.hierarchical_tokens
                if need_hier and full_enc.hierarchical_tokens is not None
                else full_enc.tokens
            )
            mx.eval(ctx_tokens, full_tokens)
        else:
            mx.eval(ctx_tokens)
        t1 = time.perf_counter()
        if should_cancel():
            raise WorldModelCancelled()

        predicted = predictor(
            ctx_tokens,
            ctx_arr,
            tgt_arr,
            h_patches=h_patches,
            w_patches=w_patches,
            mode=mode,
            mask_index=request.mask_index,
        )
        if request.normalize:
            predicted = token_layer_norm(predicted)
        energy: float | None = None
        if full_tokens is not None:
            target_truth = full_tokens[:, tgt_arr[0], :]
            if request.normalize:
                target_truth = token_layer_norm(target_truth)
            energy_arr = l1_energy(predicted, target_truth)
            mx.eval(energy_arr)
            energy = float(np.asarray(energy_arr, dtype=np.float32)[0])

        pooled = pool_tokens(predicted, request.pooling)
        mx.eval(pooled)
        t2 = time.perf_counter()

        latent_b64, shape = encode_f32_base64(pooled)
        return WorldPredictResponse(
            request_id=request.request_id,
            model=request.model,
            architecture=self._config.architecture,
            shape=shape,
            predicted_latent_base64=latent_b64,
            predicted_states=(),
            energy=energy,
            frames=len(frames),
            steps=1,
            encode_latency_ms=round((t1 - t0) * 1000),
            predict_latency_ms=round((t2 - t1) * 1000),
        )

    def _plan(
        self, request: WorldPlanRequest, should_cancel: ShouldCancel
    ) -> WorldPlanResponse:
        predictor = self._loaded.ac_predictor
        if predictor is None:
            raise WorldInputError(
                f"model '{self.model_ref}' ({self._config.architecture}) does not support action-conditioned planning"
            )
        if len(request.state) != predictor.config.state_dim:
            raise WorldInputError(
                f"state must have {predictor.config.state_dim} elements"
            )
        t0 = time.perf_counter()
        if should_cancel():
            raise WorldModelCancelled()

        encoded_ctx, h_patches, w_patches = self._encode_per_frame_b64(
            request.frames_base64[-1:], normalize=True
        )
        encoded_goal, _, _ = self._encode_per_frame_b64(
            request.goal_frames_base64[-1:], normalize=True
        )
        goal_latent = encoded_goal[:, 0, :, :]
        t1 = time.perf_counter()

        pose = np.asarray(request.state, dtype=np.float32).reshape(1, 1, -1)
        plan = plan_cem(
            predictor,
            encoded_ctx,
            goal_latent,
            pose,
            h_patches=h_patches,
            w_patches=w_patches,
            horizon=request.horizon,
            samples=request.samples,
            topk=request.topk,
            cem_steps=request.cem_steps,
            max_norm=request.max_norm,
            seed=request.seed,
            should_cancel=should_cancel,
        )
        t2 = time.perf_counter()

        return WorldPlanResponse(
            request_id=request.request_id,
            model=request.model,
            architecture=self._config.architecture,
            actions=tuple(tuple(float(v) for v in row) for row in plan.actions),
            predicted_states=tuple(
                tuple(float(v) for v in row) for row in plan.predicted_states
            ),
            energy=plan.energy,
            encode_latency_ms=round((t1 - t0) * 1000),
            plan_latency_ms=round((t2 - t1) * 1000),
        )

    def _encode_per_frame_b64(
        self, frames_b64: tuple[str, ...], *, normalize: bool
    ) -> tuple[mx.array, int, int]:
        """Encode each base64 frame with LRU caching into ``(1, T, HW, D)``."""

        per_frame: list[mx.array] = []
        h_patches = 0
        w_patches = 0
        for raw_frame in frames_b64:
            digest = hashlib.sha256(raw_frame.encode("ascii")).hexdigest()
            cache_key = (digest, normalize)
            cached = self._frame_cache.get(cache_key)
            if cached is not None:
                tokens, h_patches, w_patches = cached
            else:
                frame = decode_frame(raw_frame)
                video = preprocess_frames([frame], self._config)
                enc = self._loaded.encoder(video)
                tokens = token_layer_norm(enc.tokens) if normalize else enc.tokens
                mx.eval(tokens)
                _, h_patches, w_patches = enc.grid
                self._frame_cache.put(cache_key, (tokens, h_patches, w_patches))
            per_frame.append(tokens)
        stacked = mx.stack([item[0] for item in per_frame], axis=0)[None, ...]
        mx.eval(stacked)
        return stacked, h_patches, w_patches
