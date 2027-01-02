"""7-DoF pose integration, KV-cached action rollout, and CEM planning for V-JEPA 2-AC."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from .vjepa import VjepaACPredictor

ShouldCancel = Callable[[], bool]

DEFAULT_CEM_MICROBATCH = 16
GRIPPER_ACTION_CLIP = 0.75
GRIPPER_ZERO_THRESHOLD = 0.25


class WorldModelCancelled(Exception):
    """Raised when a client disconnects during a rollout or CEM plan."""


def token_layer_norm(tokens: mx.array, eps: float = 1e-5) -> mx.array:
    """Apply parameter-free layer normalization along the last dimension."""

    return mx.fast.layer_norm(tokens, None, None, eps)


def euler_xyz_to_matrix(angles: np.ndarray) -> np.ndarray:
    """Convert extrinsic ``xyz`` Euler angles ``(..., 3)`` to rotation matrices ``(..., 3, 3)``."""

    rx = angles[..., 0]
    ry = angles[..., 1]
    rz = angles[..., 2]
    cx, sx = np.cos(rx), np.sin(rx)
    cy, sy = np.cos(ry), np.sin(ry)
    cz, sz = np.cos(rz), np.sin(rz)

    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    row0 = np.stack([r00, r01, r02], axis=-1)
    row1 = np.stack([r10, r11, r12], axis=-1)
    row2 = np.stack([r20, r21, r22], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def matrix_to_euler_xyz(matrices: np.ndarray) -> np.ndarray:
    """Convert rotation matrices ``(..., 3, 3)`` to extrinsic ``xyz`` Euler angles ``(..., 3)``."""

    r20 = np.clip(-matrices[..., 2, 0], -1.0, 1.0)
    ry = np.arcsin(r20)
    cos_y = np.cos(ry)
    singular = np.abs(cos_y) <= 1e-6

    rx = np.where(
        singular,
        np.arctan2(-matrices[..., 1, 2], matrices[..., 1, 1]),
        np.arctan2(matrices[..., 2, 1], matrices[..., 2, 2]),
    )
    rz = np.where(
        singular,
        np.zeros_like(ry),
        np.arctan2(matrices[..., 1, 0], matrices[..., 0, 0]),
    )
    return np.stack([rx, ry, rz], axis=-1)


def compute_new_pose(poses: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Integrate 7-DoF poses ``(B, 7)`` with delta actions ``(B, 7)``."""

    new_xyz = poses[..., :3] + actions[..., :3]
    rot_pose = euler_xyz_to_matrix(poses[..., 3:6])
    rot_delta = euler_xyz_to_matrix(actions[..., 3:6])
    new_angles = matrix_to_euler_xyz(np.matmul(rot_delta, rot_pose))
    new_gripper = np.clip(poses[..., 6:7] + actions[..., 6:7], 0.0, 1.0)
    return np.concatenate([new_xyz, new_angles, new_gripper], axis=-1).astype(
        np.float32
    )


def integrate_pose_trajectory(
    initial_states: np.ndarray, actions: np.ndarray
) -> np.ndarray:
    """Precompute all rolled-out 7-DoF poses ``(B, H, 7)`` for ``actions``."""

    horizon = actions.shape[1]
    current = initial_states[:, -1, :].astype(np.float32)
    out = np.empty((actions.shape[0], horizon, 7), dtype=np.float32)
    for step in range(horizon):
        current = compute_new_pose(current, actions[:, step, :])
        out[:, step, :] = current
    return out


@dataclass(frozen=True)
class RolloutOutput:
    """Result of an action-conditioned autoregressive latent rollout."""

    final_latent: mx.array
    predicted_states: np.ndarray


def rollout_actions(
    predictor: VjepaACPredictor,
    context_tokens: mx.array,
    initial_states: np.ndarray,
    actions: np.ndarray,
    *,
    h_patches: int,
    w_patches: int,
    normalize_reps: bool = True,
    should_cancel: ShouldCancel = lambda: False,
    shared_sv_emb: mx.array | None = None,
    shared_sv_qkv: mx.array | None = None,
    sync_each_step: bool = True,
) -> RolloutOutput:
    """Roll out an action sequence autoregressively using a frame-causal KV cache.

    Args:
        predictor: Loaded action-conditioned predictor.
        context_tokens: Encoded context tokens of shape ``(B, T0, HW, D)``.
        initial_states: Initial 7-DoF states of shape ``(B, T0, 7)``.
        actions: Action sequence of shape ``(B, H, 7)``.
        h_patches: Spatial height in patches.
        w_patches: Spatial width in patches.
        normalize_reps: Whether to apply token layer normalization after each step.
        should_cancel: Cooperative cancellation callback checked between steps.
        shared_sv_emb: Optional pre-embedded ``(1, 1+HW, D_pred)`` for step 0.
        shared_sv_qkv: Optional precomputed block-0 QKV for step 0.
        sync_each_step: Whether to evaluate between horizon steps.
    """

    tokens_per_frame = h_patches * w_patches
    batch_size = int(context_tokens.shape[0])
    horizon = int(actions.shape[1])
    t0 = int(context_tokens.shape[1])
    if initial_states.shape[1] != t0:
        raise ValueError(
            f"states length ({initial_states.shape[1]}) must match encoded frame count ({t0})"
        )

    predicted_states = integrate_pose_trajectory(initial_states, actions)
    actions_mx = mx.array(actions.astype(np.float32))
    states_init_mx = mx.array(initial_states.astype(np.float32))
    states_pred_mx = mx.array(predicted_states)

    cache = predictor.make_cache()
    next_rep: mx.array

    for step in range(horizon):
        if should_cancel():
            raise WorldModelCancelled()
        is_last = step == horizon - 1
        if step == 0:
            if t0 == 1 and shared_sv_emb is not None and shared_sv_qkv is not None:
                step_actions = actions_mx[:, 0:1, :]
                next_rep = predictor.step_cached(
                    None,
                    step_actions,
                    None,
                    cache,
                    h_patches=h_patches,
                    w_patches=w_patches,
                    update_cache=not is_last,
                    shared_sv_emb=shared_sv_emb,
                    shared_sv_qkv=shared_sv_qkv,
                )
            else:
                if t0 > 1:
                    pad = mx.zeros((batch_size, t0 - 1, 7), dtype=mx.float32)
                    step_actions = mx.concatenate([pad, actions_mx[:, 0:1, :]], axis=1)
                else:
                    step_actions = actions_mx[:, 0:1, :]
                flat_ctx = context_tokens.reshape(
                    batch_size, t0 * tokens_per_frame, context_tokens.shape[-1]
                )
                next_rep = predictor.step_cached(
                    flat_ctx,
                    step_actions,
                    states_init_mx,
                    cache,
                    h_patches=h_patches,
                    w_patches=w_patches,
                    update_cache=not is_last,
                )
        else:
            next_rep = predictor.step_cached(
                next_rep,
                actions_mx[:, step : step + 1, :],
                states_pred_mx[:, step - 1 : step, :],
                cache,
                h_patches=h_patches,
                w_patches=w_patches,
                update_cache=not is_last,
            )
        if normalize_reps:
            next_rep = token_layer_norm(next_rep)
        if sync_each_step and not is_last:
            mx.eval(next_rep)

    if sync_each_step:
        mx.eval(next_rep)
    return RolloutOutput(
        final_latent=next_rep,
        predicted_states=predicted_states,
    )


def l1_energy(predicted: mx.array, goal: mx.array) -> mx.array:
    """Return per-sample mean L1 latent distance ``(B,)``."""

    diff = mx.abs(predicted.astype(mx.float32) - goal.astype(mx.float32))
    return mx.mean(diff.reshape(predicted.shape[0], -1), axis=-1)


@dataclass(frozen=True)
class CemPlanOutput:
    """Optimal action trajectory and energy returned by CEM planning."""

    actions: np.ndarray
    predicted_states: np.ndarray
    energy: float


def plan_cem(
    predictor: VjepaACPredictor,
    context_frame: mx.array,
    goal_frame: mx.array,
    context_pose: np.ndarray,
    *,
    h_patches: int,
    w_patches: int,
    horizon: int = 1,
    samples: int = 64,
    topk: int = 10,
    cem_steps: int = 5,
    max_norm: float = 0.05,
    momentum_mean: float = 0.15,
    momentum_std: float = 0.15,
    momentum_mean_gripper: float = 0.15,
    momentum_std_gripper: float = 0.15,
    microbatch_size: int = DEFAULT_CEM_MICROBATCH,
    seed: int | None = None,
    should_cancel: ShouldCancel = lambda: False,
) -> CemPlanOutput:
    """Run Cross-Entropy Method trajectory planning in V-JEPA 2-AC latent space."""

    rng = np.random.default_rng(seed)
    mean = np.zeros((horizon, 4), dtype=np.float32)
    std = np.concatenate(
        [
            np.full((horizon, 3), max_norm, dtype=np.float32),
            np.ones((horizon, 1), dtype=np.float32),
        ],
        axis=-1,
    )
    chunk_size = max(1, min(microbatch_size, samples))

    shared_sv_emb: mx.array | None = None
    shared_sv_qkv: mx.array | None = None
    if int(context_frame.shape[1]) == 1:
        shared_sv_emb, shared_sv_qkv = predictor.prepare_shared_frame(
            context_frame[:, 0, :, :],
            mx.array(context_pose.astype(np.float32)),
        )
        mx.eval(shared_sv_emb, shared_sv_qkv)

    for _ in range(cem_steps):
        if should_cancel():
            raise WorldModelCancelled()
        noise = rng.standard_normal((samples, horizon, 4)).astype(np.float32)
        sampled = noise * std[None, :, :] + mean[None, :, :]
        sampled[:, :, :3] = np.clip(sampled[:, :, :3], -max_norm, max_norm)
        sampled[:, :, 3:4] = np.clip(
            sampled[:, :, 3:4], -GRIPPER_ACTION_CLIP, GRIPPER_ACTION_CLIP
        )
        zeros_rot = np.zeros((samples, horizon, 3), dtype=np.float32)
        candidates = np.concatenate(
            [sampled[:, :, :3], zeros_rot, sampled[:, :, 3:4]], axis=-1
        )

        energies = np.empty((samples,), dtype=np.float32)
        for start in range(0, samples, chunk_size):
            if should_cancel():
                raise WorldModelCancelled()
            end = min(start + chunk_size, samples)
            batch_n = end - start
            ctx_batch = mx.broadcast_to(
                context_frame,
                (batch_n, *context_frame.shape[1:]),
            )
            pose_batch = np.repeat(context_pose, batch_n, axis=0)
            goal_batch = mx.broadcast_to(goal_frame, (batch_n, *goal_frame.shape[1:]))
            rollout = rollout_actions(
                predictor,
                ctx_batch,
                pose_batch,
                candidates[start:end],
                h_patches=h_patches,
                w_patches=w_patches,
                normalize_reps=True,
                should_cancel=should_cancel,
                shared_sv_emb=shared_sv_emb,
                shared_sv_qkv=shared_sv_qkv,
                sync_each_step=False,
            )
            batch_energy = l1_energy(rollout.final_latent, goal_batch)
            mx.eval(batch_energy)
            energies[start:end] = np.asarray(batch_energy, dtype=np.float32)

        elite_indices = np.argpartition(energies, topk - 1)[:topk]
        elites = candidates[elite_indices]
        elite_mean = np.mean(elites, axis=0)
        elite_std = np.std(elites, axis=0)

        mean = np.concatenate(
            [
                elite_mean[:, :3] * (1.0 - momentum_mean) + mean[:, :3] * momentum_mean,
                elite_mean[:, 6:7] * (1.0 - momentum_mean_gripper)
                + mean[:, 3:4] * momentum_mean_gripper,
            ],
            axis=-1,
        )
        std = np.concatenate(
            [
                elite_std[:, :3] * (1.0 - momentum_std) + std[:, :3] * momentum_std,
                elite_std[:, 6:7] * (1.0 - momentum_std_gripper)
                + std[:, 3:4] * momentum_std_gripper,
            ],
            axis=-1,
        )

    gripper = np.where(np.abs(mean[:, 3:4]) < GRIPPER_ZERO_THRESHOLD, 0.0, mean[:, 3:4])
    planned_actions = np.concatenate(
        [mean[:, :3], np.zeros((horizon, 3), dtype=np.float32), gripper],
        axis=-1,
    ).astype(np.float32)

    final_rollout = rollout_actions(
        predictor,
        context_frame,
        context_pose,
        planned_actions[None, :, :],
        h_patches=h_patches,
        w_patches=w_patches,
        normalize_reps=True,
        should_cancel=should_cancel,
        shared_sv_emb=shared_sv_emb,
        shared_sv_qkv=shared_sv_qkv,
        sync_each_step=False,
    )
    final_energy_arr = l1_energy(final_rollout.final_latent, goal_frame)
    mx.eval(final_energy_arr)
    return CemPlanOutput(
        actions=planned_actions,
        predicted_states=final_rollout.predicted_states[0],
        energy=float(np.asarray(final_energy_arr, dtype=np.float32)[0]),
    )
