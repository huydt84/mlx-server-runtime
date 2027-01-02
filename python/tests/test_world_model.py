from __future__ import annotations

import base64
import io
import json
import socket
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mlx_worker.config import WorkerConfig
from mlx_worker.ipc import (
    ModelStatus,
    WorkerCommandError,
    WorkerReady,
    WorldEncodeRequest,
    WorldEncodeResponse,
    WorldPlanRequest,
    WorldPlanResponse,
    WorldPredictRequest,
    WorldPredictResponse,
    decode_bootstrap_message,
    decode_command,
    decode_event,
    encode_event,
)
from mlx_worker.world_model.checkpoint import detect_architecture, parse_world_config
from mlx_worker.world_model.mpc import (
    compute_new_pose,
    euler_xyz_to_matrix,
    matrix_to_euler_xyz,
)

mx = pytest.importorskip("mlx.core")


def _png(color: tuple[int, int, int], size: tuple[int, int] = (32, 32)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _decode_f32(encoded: str, shape: tuple[int, ...]) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(encoded), dtype="<f4")
    return arr.reshape(shape)


def _save_tiny_vjepa2_ac(folder: Path) -> None:
    embed_dim = 24
    pred_dim = 24
    mlp_dim = 48
    config = {
        "hidden_size": embed_dim,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "mlp_ratio": 2.0,
        "patch_size": 16,
        "tubelet_size": 2,
        "crop_size": 32,
        "frames_per_clip": 8,
        "in_chans": 3,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-6,
        "qkv_bias": True,
        "ac_pred_num_heads": 2,
        "hf_repo": "facebook/vjepa2-ac-vitg",
    }
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")

    rng = np.random.default_rng(0)

    def w(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32))

    def z(shape: tuple[int, ...]) -> mx.array:
        return mx.zeros(shape, dtype=mx.float32)

    def o(shape: tuple[int, ...]) -> mx.array:
        return mx.ones(shape, dtype=mx.float32)

    tensors: dict[str, mx.array] = {
        "encoder.embeddings.patch_embeddings.proj.weight": w((embed_dim, 2, 16, 16, 3)),
        "encoder.embeddings.patch_embeddings.proj.bias": z((embed_dim,)),
        "encoder.layernorm.weight": o((embed_dim,)),
        "encoder.layernorm.bias": z((embed_dim,)),
        "predictor_embed.weight": w((pred_dim, embed_dim)),
        "predictor_embed.bias": z((pred_dim,)),
        "action_encoder.weight": w((pred_dim, 7)),
        "action_encoder.bias": z((pred_dim,)),
        "state_encoder.weight": w((pred_dim, 7)),
        "state_encoder.bias": z((pred_dim,)),
        "extrinsics_encoder.weight": w((pred_dim, 6)),
        "extrinsics_encoder.bias": z((pred_dim,)),
        "predictor_norm.weight": o((pred_dim,)),
        "predictor_norm.bias": z((pred_dim,)),
        "predictor_proj.weight": w((embed_dim, pred_dim)),
        "predictor_proj.bias": z((embed_dim,)),
    }
    for i in range(2):
        tensors.update(
            {
                f"encoder.layer.{i}.norm1.weight": o((embed_dim,)),
                f"encoder.layer.{i}.norm1.bias": z((embed_dim,)),
                f"encoder.layer.{i}.norm2.weight": o((embed_dim,)),
                f"encoder.layer.{i}.norm2.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.query.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.query.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.key.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.key.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.value.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.value.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.proj.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.proj.bias": z((embed_dim,)),
                f"encoder.layer.{i}.mlp.fc1.weight": w((mlp_dim, embed_dim)),
                f"encoder.layer.{i}.mlp.fc1.bias": z((mlp_dim,)),
                f"encoder.layer.{i}.mlp.fc2.weight": w((embed_dim, mlp_dim)),
                f"encoder.layer.{i}.mlp.fc2.bias": z((embed_dim,)),
            }
        )
        tensors.update(
            {
                f"predictor_blocks.{i}.norm1.weight": o((pred_dim,)),
                f"predictor_blocks.{i}.norm1.bias": z((pred_dim,)),
                f"predictor_blocks.{i}.norm2.weight": o((pred_dim,)),
                f"predictor_blocks.{i}.norm2.bias": z((pred_dim,)),
                f"predictor_blocks.{i}.attn.qkv.weight": w((pred_dim * 3, pred_dim)),
                f"predictor_blocks.{i}.attn.qkv.bias": z((pred_dim * 3,)),
                f"predictor_blocks.{i}.attn.proj.weight": w((pred_dim, pred_dim)),
                f"predictor_blocks.{i}.attn.proj.bias": z((pred_dim,)),
                f"predictor_blocks.{i}.mlp.fc1.weight": w((mlp_dim, pred_dim)),
                f"predictor_blocks.{i}.mlp.fc1.bias": z((mlp_dim,)),
                f"predictor_blocks.{i}.mlp.fc2.weight": w((pred_dim, mlp_dim)),
                f"predictor_blocks.{i}.mlp.fc2.bias": z((pred_dim,)),
            }
        )
    mx.save_safetensors(str(folder / "model.safetensors"), tensors)


def _save_tiny_vjepa21(folder: Path) -> None:
    embed_dim = 24
    pred_dim = 24
    mlp_dim = 48
    config = {
        "model_type": "vjepa2_1",
        "embed_dim": embed_dim,
        "depth": 4,
        "num_heads": 2,
        "mlp_hidden_dim": mlp_dim,
        "patch_size": 16,
        "tubelet_size": 2,
        "img_temporal_dim_size": 1,
        "image_size": 32,
        "use_rope": True,
        "interpolate_rope": True,
        "pretrained_grid_size": 2,
        "modality_embedding": True,
        "hierarchical_layers": [0, 1, 2, 3],
        "layer_norm_eps": 1e-6,
        "hidden_act": "gelu",
        "preprocessing": {
            "resize_short_side": 32,
            "center_crop": 32,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        "files": {
            "float16": "model-fp16.safetensors",
            "predictor_float16": "predictor-fp16.safetensors",
        },
        "predictor": {
            "embed_dim": pred_dim,
            "depth": 2,
            "num_heads": 2,
            "input_dim": embed_dim,
            "output_dim": embed_dim,
            "num_mask_tokens": 2,
        },
    }
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")

    rng = np.random.default_rng(1)

    def w(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32))

    def z(shape: tuple[int, ...]) -> mx.array:
        return mx.zeros(shape, dtype=mx.float32)

    def o(shape: tuple[int, ...]) -> mx.array:
        return mx.ones(shape, dtype=mx.float32)

    enc_tensors: dict[str, mx.array] = {
        "patch_embed.proj.weight": w((embed_dim, 3, 2, 16, 16)),
        "patch_embed.proj.bias": z((embed_dim,)),
        "patch_embed_img.proj.weight": w((embed_dim, 3, 1, 16, 16)),
        "patch_embed_img.proj.bias": z((embed_dim,)),
        "img_mod_embed": w((1, 1, embed_dim)),
        "video_mod_embed": w((1, 1, embed_dim)),
    }
    for i in range(4):
        enc_tensors.update(
            {
                f"blocks.{i}.norm1.weight": o((embed_dim,)),
                f"blocks.{i}.norm1.bias": z((embed_dim,)),
                f"blocks.{i}.norm2.weight": o((embed_dim,)),
                f"blocks.{i}.norm2.bias": z((embed_dim,)),
                f"blocks.{i}.attn.qkv.weight": w((embed_dim * 3, embed_dim)),
                f"blocks.{i}.attn.qkv.bias": z((embed_dim * 3,)),
                f"blocks.{i}.attn.proj.weight": w((embed_dim, embed_dim)),
                f"blocks.{i}.attn.proj.bias": z((embed_dim,)),
                f"blocks.{i}.mlp.fc1.weight": w((mlp_dim, embed_dim)),
                f"blocks.{i}.mlp.fc1.bias": z((mlp_dim,)),
                f"blocks.{i}.mlp.fc2.weight": w((embed_dim, mlp_dim)),
                f"blocks.{i}.mlp.fc2.bias": z((embed_dim,)),
                f"norms_block.{i}.weight": o((embed_dim,)),
                f"norms_block.{i}.bias": z((embed_dim,)),
            }
        )
    mx.save_safetensors(str(folder / "model-fp16.safetensors"), enc_tensors)

    pred_tensors: dict[str, mx.array] = {
        "predictor_embed.weight": w((pred_dim, embed_dim)),
        "predictor_embed.bias": z((pred_dim,)),
        "img_mod_embed": w((1, 1, pred_dim)),
        "video_mod_embed": w((1, 1, pred_dim)),
        "mask_tokens.0": w((1, 1, pred_dim)),
        "mask_tokens.1": w((1, 1, pred_dim)),
        "predictor_norm.weight": o((pred_dim,)),
        "predictor_norm.bias": z((pred_dim,)),
        "predictor_proj.weight": w((embed_dim, pred_dim)),
        "predictor_proj.bias": z((embed_dim,)),
    }
    for i in range(2):
        pred_tensors.update(
            {
                f"predictor_blocks.{i}.norm1.weight": o((pred_dim,)),
                f"predictor_blocks.{i}.norm1.bias": z((pred_dim,)),
                f"predictor_blocks.{i}.norm2.weight": o((pred_dim,)),
                f"predictor_blocks.{i}.norm2.bias": z((pred_dim,)),
                f"predictor_blocks.{i}.attn.qkv.weight": w((pred_dim * 3, pred_dim)),
                f"predictor_blocks.{i}.attn.qkv.bias": z((pred_dim * 3,)),
                f"predictor_blocks.{i}.attn.proj.weight": w((pred_dim, pred_dim)),
                f"predictor_blocks.{i}.attn.proj.bias": z((pred_dim,)),
                f"predictor_blocks.{i}.mlp.fc1.weight": w((mlp_dim, pred_dim)),
                f"predictor_blocks.{i}.mlp.fc1.bias": z((mlp_dim,)),
                f"predictor_blocks.{i}.mlp.fc2.weight": w((pred_dim, mlp_dim)),
                f"predictor_blocks.{i}.mlp.fc2.bias": z((pred_dim,)),
            }
        )
    mx.save_safetensors(str(folder / "predictor-fp16.safetensors"), pred_tensors)


def test_world_model_ipc_round_trip_hides_frames() -> None:
    enc_cmd = decode_command(
        b'{"type":"world_encode","request":{"request_id":"e1","model":"m",'
        b'"frames_base64":["c2VjcmV0"],"pooling":"tokens","hierarchical":true,"normalize":true}}\n'
    )
    assert enc_cmd == WorldEncodeRequest(
        request_id="e1",
        model="m",
        frames_base64=("c2VjcmV0",),
        pooling="tokens",
        hierarchical=True,
        normalize=True,
    )
    assert "c2VjcmV0" not in repr(enc_cmd)

    pred_cmd = decode_command(
        b'{"type":"world_predict","request":{"request_id":"p1","model":"m",'
        b'"frames_base64":["c2VjcmV0"],"states":[[0,0,0,0,0,0,0]],'
        b'"actions":[[0.01,0,0,0,0,0,0]],"pooling":"mean","normalize":true}}\n'
    )
    assert isinstance(pred_cmd, WorldPredictRequest)
    assert "c2VjcmV0" not in repr(pred_cmd)

    plan_cmd = decode_command(
        b'{"type":"world_plan","request":{"request_id":"pl1","model":"m",'
        b'"frames_base64":["c2VjcmV0"],"goal_frames_base64":["Z29hbA=="],'
        b'"state":[0,0,0,0,0,0,0],"horizon":2,"samples":16,"topk":4,'
        b'"cem_steps":3,"max_norm":0.05,"seed":7}}\n'
    )
    assert isinstance(plan_cmd, WorldPlanRequest)
    assert "c2VjcmV0" not in repr(plan_cmd)

    for event in (
        WorldEncodeResponse(
            "e1", "m", "vjepa2.1", "image", (1, 2, 2), (4, 24), "AA==", 1, 4, 1, 2
        ),
        WorldPredictResponse(
            "p1",
            "m",
            "vjepa2-ac",
            (24,),
            "AA==",
            ((0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),),
            0.2,
            1,
            1,
            2,
            3,
        ),
        WorldPlanResponse(
            "pl1",
            "m",
            "vjepa2-ac",
            ((0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),),
            ((0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),),
            0.1,
            2,
            10,
        ),
    ):
        assert decode_event(encode_event(event)) == event


def test_euler_and_pose_composition_are_consistent() -> None:
    angles = np.array([[0.15, -0.25, 0.4], [0.0, 0.0, 0.0]], dtype=np.float64)
    rot = euler_xyz_to_matrix(angles)
    recovered = matrix_to_euler_xyz(rot)
    np.testing.assert_allclose(recovered, angles, atol=1e-6)

    pose = np.array([[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.8]], dtype=np.float32)
    action = np.array([[0.05, -0.02, 0.01, 0.1, 0.0, 0.0, 0.5]], dtype=np.float32)
    next_pose = compute_new_pose(pose, action)
    np.testing.assert_allclose(next_pose[0, :3], [0.15, 0.18, 0.31], atol=1e-6)
    np.testing.assert_allclose(next_pose[0, 3:6], [0.1, 0.0, 0.0], atol=1e-6)
    assert next_pose[0, 6] == pytest.approx(1.0)


def test_rope_and_block_causal_mask_properties() -> None:
    from mlx_worker.world_model.rope import (
        build_action_block_causal_mask,
        rotate_queries_or_keys,
        separate_positions,
    )

    ids = mx.arange(8)
    d, h, w = separate_positions(ids, h_patches=2, w_patches=2)
    assert d.tolist() == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
    assert h.tolist() == [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0]
    assert w.tolist() == [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]

    x = mx.ones((1, 2, 4, 8), dtype=mx.float32)
    pos = mx.arange(4, dtype=mx.float32)
    r_v2 = rotate_queries_or_keys(x, pos, interleaved=False)
    r_v21 = rotate_queries_or_keys(x, pos, interleaved=True)
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(r_v21), axis=-1),
        np.linalg.norm(np.asarray(x), axis=-1),
        atol=1e-5,
    )
    np.testing.assert_allclose(np.asarray(r_v2)[:, :, 0, :], 1.0, atol=1e-5)
    assert not np.allclose(np.asarray(r_v2), np.asarray(r_v21))

    mask = np.asarray(
        build_action_block_causal_mask(
            num_frames=2, h_patches=1, w_patches=2, cond_tokens=2, dtype=mx.float32
        )
    )
    assert mask.shape == (8, 8)
    assert np.all(mask[:4, :4] == 0.0)
    assert np.all(np.isneginf(mask[:4, 4:]))
    assert np.all(mask[4:, :] == 0.0)


def test_vjepa2_ac_encode_predict_plan_and_cancel(tmp_path: Path) -> None:
    from mlx_worker.world_model.service import WorldModelService
    from mlx_worker.world_model.weights import load_world_model

    _save_tiny_vjepa2_ac(tmp_path)
    loaded = load_world_model(tmp_path)
    assert loaded.config.architecture == "vjepa2-ac"
    assert loaded.ac_predictor is not None
    service = WorldModelService("vjepa-ac", loaded)

    f1 = _png((200, 40, 20))
    f2 = _png((20, 40, 200))

    encoded = service.handle_encode(
        WorldEncodeRequest("e1", "vjepa-ac", (f1,), pooling="tokens", normalize=True)
    )
    assert isinstance(encoded, WorldEncodeResponse)
    assert encoded.architecture == "vjepa2-ac"
    assert encoded.grid == (1, 2, 2)
    assert encoded.shape == (4, 24)
    arr = _decode_f32(encoded.latent_base64, encoded.shape)
    assert np.all(np.isfinite(arr))

    predicted = service.handle_predict(
        WorldPredictRequest(
            request_id="p1",
            model="vjepa-ac",
            frames_base64=(f1,),
            goal_frames_base64=(f2,),
            states=((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5),),
            actions=((0.02, -0.01, 0.0, 0.0, 0.0, 0.0, 0.0),),
            pooling="mean",
            normalize=True,
        )
    )
    assert isinstance(predicted, WorldPredictResponse)
    assert predicted.shape == (24,)
    assert predicted.energy is not None and predicted.energy >= 0.0
    assert len(predicted.predicted_states) == 1
    assert predicted.predicted_states[0][0] == pytest.approx(0.02, abs=1e-5)

    plan_a = service.handle_plan(
        WorldPlanRequest(
            request_id="pl1",
            model="vjepa-ac",
            frames_base64=(f1,),
            goal_frames_base64=(f2,),
            state=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5),
            horizon=2,
            samples=8,
            topk=3,
            cem_steps=2,
            max_norm=0.05,
            seed=123,
        )
    )
    plan_b = service.handle_plan(
        WorldPlanRequest(
            request_id="pl2",
            model="vjepa-ac",
            frames_base64=(f1,),
            goal_frames_base64=(f2,),
            state=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5),
            horizon=2,
            samples=8,
            topk=3,
            cem_steps=2,
            max_norm=0.05,
            seed=123,
        )
    )
    assert isinstance(plan_a, WorldPlanResponse)
    assert isinstance(plan_b, WorldPlanResponse)
    assert len(plan_a.actions) == 2
    assert len(plan_a.predicted_states) == 2
    assert plan_a.actions == plan_b.actions
    assert plan_a.energy == pytest.approx(plan_b.energy, abs=1e-6)

    cancelled = service.handle_plan(
        WorldPlanRequest(
            request_id="pl3",
            model="vjepa-ac",
            frames_base64=(f1,),
            goal_frames_base64=(f2,),
            state=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5),
            horizon=1,
            samples=8,
            topk=2,
            cem_steps=3,
            max_norm=0.05,
        ),
        should_cancel=lambda: True,
    )
    assert isinstance(cancelled, WorkerCommandError)
    assert cancelled.code == "WORKER_ERROR"
    assert "cancelled" in cancelled.message


def test_vjepa21_image_video_hierarchical_and_masked_predict(tmp_path: Path) -> None:
    from mlx_worker.world_model.service import WorldModelService
    from mlx_worker.world_model.weights import load_world_model

    _save_tiny_vjepa21(tmp_path)
    loaded = load_world_model(tmp_path)
    assert loaded.config.architecture == "vjepa2.1"
    assert loaded.masked_predictor is not None
    service = WorldModelService("vjepa21", loaded)

    f1 = _png((50, 120, 220))
    f2 = _png((220, 120, 50))

    img_enc = service.handle_encode(
        WorldEncodeRequest(
            "e-img", "vjepa21", (f1,), pooling="tokens", hierarchical=True
        )
    )
    assert isinstance(img_enc, WorldEncodeResponse)
    assert img_enc.mode == "image"
    assert img_enc.grid == (1, 2, 2)
    assert img_enc.shape == (4, 96)

    vid_enc = service.handle_encode(
        WorldEncodeRequest("e-vid", "vjepa21", (f1, f2), pooling="mean")
    )
    assert isinstance(vid_enc, WorldEncodeResponse)
    assert vid_enc.mode == "video"
    assert vid_enc.grid == (1, 2, 2)
    assert vid_enc.shape == (24,)

    masked = service.handle_predict(
        WorldPredictRequest(
            request_id="p-mask",
            model="vjepa21",
            frames_base64=(f1, f2),
            context_indices=(0, 1),
            target_indices=(2, 3),
            mask_index=0,
            pooling="tokens",
            normalize=False,
        )
    )
    assert isinstance(masked, WorldPredictResponse)
    assert masked.shape == (2, 24)
    assert masked.energy is not None and masked.energy >= 0.0

    no_plan = service.handle_plan(
        WorldPlanRequest(
            request_id="pl-bad",
            model="vjepa21",
            frames_base64=(f1,),
            goal_frames_base64=(f2,),
            state=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        )
    )
    assert isinstance(no_plan, WorkerCommandError)
    assert no_plan.code == "INVALID_REQUEST"


def test_hf_vjepa2_pytorch_layout_encode_and_masked_predict(tmp_path: Path) -> None:
    from mlx_worker.world_model.service import WorldModelService
    from mlx_worker.world_model.weights import load_world_model

    embed_dim = 24
    pred_dim = 18
    mlp_dim = 48
    pred_mlp_dim = 36
    config = {
        "architectures": ["VJEPA2Model"],
        "model_type": "vjepa2",
        "hidden_size": embed_dim,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "mlp_ratio": 2.0,
        "patch_size": 16,
        "tubelet_size": 2,
        "crop_size": 32,
        "image_size": 32,
        "frames_per_clip": 8,
        "in_chans": 3,
        "hidden_act": "gelu",
        "layer_norm_eps": 1e-6,
        "qkv_bias": True,
        "pred_hidden_size": pred_dim,
        "pred_num_hidden_layers": 1,
        "pred_num_attention_heads": 3,
        "pred_mlp_ratio": 2.0,
        "pred_num_mask_tokens": 2,
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    rng = np.random.default_rng(2)

    def w(shape: tuple[int, ...], scale: float = 0.05) -> mx.array:
        return mx.array(rng.normal(0.0, scale, size=shape).astype(np.float32))

    def z(shape: tuple[int, ...]) -> mx.array:
        return mx.zeros(shape, dtype=mx.float32)

    def o(shape: tuple[int, ...]) -> mx.array:
        return mx.ones(shape, dtype=mx.float32)

    tensors: dict[str, mx.array] = {
        "encoder.embeddings.patch_embeddings.proj.weight": w((embed_dim, 3, 2, 16, 16)),
        "encoder.embeddings.patch_embeddings.proj.bias": z((embed_dim,)),
        "encoder.layernorm.weight": o((embed_dim,)),
        "encoder.layernorm.bias": z((embed_dim,)),
        "predictor.embeddings.predictor_embeddings.weight": w((pred_dim, embed_dim)),
        "predictor.embeddings.predictor_embeddings.bias": z((pred_dim,)),
        "predictor.embeddings.mask_tokens.0": w((1, 1, pred_dim)),
        "predictor.embeddings.mask_tokens.1": w((1, 1, pred_dim)),
        "predictor.layer.0.norm1.weight": o((pred_dim,)),
        "predictor.layer.0.norm1.bias": z((pred_dim,)),
        "predictor.layer.0.norm2.weight": o((pred_dim,)),
        "predictor.layer.0.norm2.bias": z((pred_dim,)),
        "predictor.layer.0.attention.query.weight": w((pred_dim, pred_dim)),
        "predictor.layer.0.attention.query.bias": z((pred_dim,)),
        "predictor.layer.0.attention.key.weight": w((pred_dim, pred_dim)),
        "predictor.layer.0.attention.key.bias": z((pred_dim,)),
        "predictor.layer.0.attention.value.weight": w((pred_dim, pred_dim)),
        "predictor.layer.0.attention.value.bias": z((pred_dim,)),
        "predictor.layer.0.attention.proj.weight": w((pred_dim, pred_dim)),
        "predictor.layer.0.attention.proj.bias": z((pred_dim,)),
        "predictor.layer.0.mlp.fc1.weight": w((pred_mlp_dim, pred_dim)),
        "predictor.layer.0.mlp.fc1.bias": z((pred_mlp_dim,)),
        "predictor.layer.0.mlp.fc2.weight": w((pred_dim, pred_mlp_dim)),
        "predictor.layer.0.mlp.fc2.bias": z((pred_dim,)),
        "predictor.layernorm.weight": o((pred_dim,)),
        "predictor.layernorm.bias": z((pred_dim,)),
        "predictor.proj.weight": w((embed_dim, pred_dim)),
        "predictor.proj.bias": z((embed_dim,)),
    }
    for i in range(2):
        tensors.update(
            {
                f"encoder.layer.{i}.norm1.weight": o((embed_dim,)),
                f"encoder.layer.{i}.norm1.bias": z((embed_dim,)),
                f"encoder.layer.{i}.norm2.weight": o((embed_dim,)),
                f"encoder.layer.{i}.norm2.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.query.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.query.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.key.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.key.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.value.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.value.bias": z((embed_dim,)),
                f"encoder.layer.{i}.attention.proj.weight": w((embed_dim, embed_dim)),
                f"encoder.layer.{i}.attention.proj.bias": z((embed_dim,)),
                f"encoder.layer.{i}.mlp.fc1.weight": w((mlp_dim, embed_dim)),
                f"encoder.layer.{i}.mlp.fc1.bias": z((mlp_dim,)),
                f"encoder.layer.{i}.mlp.fc2.weight": w((embed_dim, mlp_dim)),
                f"encoder.layer.{i}.mlp.fc2.bias": z((embed_dim,)),
            }
        )
    mx.save_safetensors(str(tmp_path / "model.safetensors"), tensors)

    loaded = load_world_model(tmp_path)
    assert loaded.config.architecture == "vjepa2"
    assert loaded.masked_predictor is not None
    service = WorldModelService("vjepa2-hf", loaded)

    f1 = _png((100, 150, 200))
    f2 = _png((200, 150, 100))
    encoded = service.handle_encode(
        WorldEncodeRequest("e-hf", "vjepa2-hf", (f1, f2), pooling="mean")
    )
    assert isinstance(encoded, WorldEncodeResponse)
    assert encoded.architecture == "vjepa2"
    assert encoded.shape == (24,)

    masked = service.handle_predict(
        WorldPredictRequest(
            request_id="p-hf",
            model="vjepa2-hf",
            frames_base64=(f1, f2),
            context_indices=(0, 2),
            target_indices=(1, 3),
            mask_index=1,
            pooling="tokens",
            normalize=False,
        )
    )
    assert isinstance(masked, WorldPredictResponse)
    assert masked.shape == (2, 24)
    assert masked.energy is not None and masked.energy >= 0.0


def test_fused_metal_rope_qkv_matches_reference() -> None:
    from mlx_worker.world_model.kernels import (
        cached_encoder_rope_table,
        fused_rope_qkv,
    )
    from mlx_worker.world_model.rope import apply_3d_rope, separate_positions

    for interleaved, interp in ((False, False), (True, True)):
        hp, wp, heads, head_dim = 2, 2, 2, 12
        seq_len = hp * wp
        rng = np.random.default_rng(7 if interleaved else 3)
        qkv = mx.array(
            rng.normal(0.0, 0.5, size=(2, seq_len, 3 * heads * head_dim)).astype(
                np.float32
            )
        )
        table = cached_encoder_rope_table(
            seq_len, hp, wp, head_dim, interleaved, interp, 2
        )
        qf, kf, vf = fused_rope_qkv(qkv, table, heads)

        qkv_r = qkv.reshape(2, seq_len, 3, heads, head_dim)
        qr = qkv_r[:, :, 0].transpose(0, 2, 1, 3)
        kr = qkv_r[:, :, 1].transpose(0, 2, 1, 3)
        vr = qkv_r[:, :, 2].transpose(0, 2, 1, 3)
        d_p, h_p, w_p = separate_positions(mx.arange(seq_len), hp, wp)
        if interp:
            h_p = h_p * 1.0 / max(hp - 1, 1)
            w_p = w_p * 1.0 / max(wp - 1, 1)
        d_dim = 2 * ((head_dim // 3) // 2)
        qr = apply_3d_rope(
            qr, d_p, h_p, w_p, d_dim, d_dim, d_dim, interleaved=interleaved
        )
        kr = apply_3d_rope(
            kr, d_p, h_p, w_p, d_dim, d_dim, d_dim, interleaved=interleaved
        )
        mx.eval(qf, kf, vf, qr, kr, vr)
        np.testing.assert_allclose(np.asarray(qf), np.asarray(qr), atol=1e-5)
        np.testing.assert_allclose(np.asarray(kf), np.asarray(kr), atol=1e-5)
        np.testing.assert_allclose(np.asarray(vf), np.asarray(vr), atol=1e-6)


def test_frame_causal_kv_cache_matches_full_sequence_predictor(
    tmp_path: Path,
) -> None:
    from mlx_worker.world_model.mpc import (
        compute_new_pose,
        rollout_actions,
        token_layer_norm,
    )
    from mlx_worker.world_model.weights import load_world_model

    _save_tiny_vjepa2_ac(tmp_path)
    loaded = load_world_model(tmp_path)
    assert loaded.ac_predictor is not None

    rng = np.random.default_rng(11)
    ctx = mx.array(rng.normal(0.0, 0.2, size=(1, 1, 4, 24)).astype(np.float32))
    init_pose = np.array([[[0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 0.5]]], dtype=np.float32)
    actions = np.array(
        [
            [
                [0.02, -0.01, 0.0, 0.0, 0.0, 0.0, 0.1],
                [-0.01, 0.03, 0.01, 0.0, 0.0, 0.0, -0.05],
                [0.0, 0.01, -0.02, 0.0, 0.0, 0.0, 0.0],
            ]
        ],
        dtype=np.float32,
    )

    frame_traj = ctx
    pose_traj = init_pose.copy()
    act_hist = None
    for step in range(3):
        a_step = actions[:, step : step + 1, :]
        act_hist = (
            a_step if act_hist is None else np.concatenate([act_hist, a_step], axis=1)
        )
        flat = frame_traj.reshape(1, frame_traj.shape[1] * 4, 24)
        pred_all = loaded.ac_predictor(
            flat,
            mx.array(act_hist),
            mx.array(pose_traj),
            h_patches=2,
            w_patches=2,
        )
        nxt = token_layer_norm(pred_all[:, -4:, :]).reshape(1, 1, 4, 24)
        nxt_pose = compute_new_pose(pose_traj[:, -1, :], a_step[:, 0, :])[:, None, :]
        frame_traj = mx.concatenate([frame_traj, nxt], axis=1)
        pose_traj = np.concatenate([pose_traj, nxt_pose], axis=1)
    ref_final = frame_traj[:, -1, :, :]

    sv_emb, sv_qkv = loaded.ac_predictor.prepare_shared_frame(
        ctx[:, 0, :, :], mx.array(init_pose)
    )
    cached = rollout_actions(
        loaded.ac_predictor,
        ctx,
        init_pose,
        actions,
        h_patches=2,
        w_patches=2,
        normalize_reps=True,
        shared_sv_emb=sv_emb,
        shared_sv_qkv=sv_qkv,
        sync_each_step=False,
    )
    mx.eval(ref_final, cached.final_latent)
    np.testing.assert_allclose(
        np.asarray(cached.final_latent), np.asarray(ref_final), atol=1e-4
    )


def test_frame_latent_cache_evicts_lru_and_resets() -> None:
    from mlx_worker.world_model.service import FrameLatentCache

    cache = FrameLatentCache(capacity=2)
    cache.put(("a", True), (mx.array([1.0]), 2, 2))
    cache.put(("b", True), (mx.array([2.0]), 2, 2))
    assert cache.get(("a", True)) is not None
    cache.put(("c", True), (mx.array([3.0]), 2, 2))
    assert cache.get(("b", True)) is None
    assert cache.get(("a", True)) is not None
    cache.clear()
    assert cache.get(("a", True)) is None


def test_parse_world_config_detects_supported_families(tmp_path: Path) -> None:
    assert detect_architecture({"model_type": "vjepa2"}) == "vjepa2"
    assert detect_architecture({"model_type": "vjepa21"}) == "vjepa2.1"
    assert detect_architecture({"model_type": "vjepa2_1"}) == "vjepa2.1"
    assert (
        detect_architecture(
            {"hf_repo": "facebook/vjepa2-ac-vitg"}, {"action_encoder.weight"}
        )
        == "vjepa2-ac"
    )
    cfg = parse_world_config(
        tmp_path,
        {
            "model_type": "vjepa2",
            "hidden_size": 1024,
            "num_hidden_layers": 24,
            "num_attention_heads": 16,
            "crop_size": 256,
            "patch_size": 16,
            "tubelet_size": 2,
        },
        {},
    )
    assert cfg.architecture == "vjepa2"
    assert not cfg.interleaved_rope
    assert cfg.grid_size == 16


def test_world_model_worker_bootstrap_and_dispatch(tmp_path: Path) -> None:
    from mlx_worker.world_model.weights import load_world_model
    from mlx_worker.world_model_worker import run_world_model_worker

    _save_tiny_vjepa2_ac(tmp_path)
    server_sock, client_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    config = WorkerConfig(socket_path="", model="tiny-ac")
    exit_code: list[int] = []

    def runner() -> None:
        exit_code.append(
            run_world_model_worker(
                client_sock,
                config,
                model_factory=lambda _ref: load_world_model(tmp_path),
            )
        )
        client_sock.close()

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()

    try:
        reader = server_sock.makefile("rb")
        statuses: list[ModelStatus] = []
        while True:
            line = reader.readline()
            assert line
            msg = decode_bootstrap_message(line)
            if isinstance(msg, WorkerReady):
                break
            assert isinstance(msg, ModelStatus)
            statuses.append(msg)
        assert statuses[-1].ready
        assert statuses[-1].kind == "world-model"

        cmd = (
            json.dumps(
                {
                    "type": "world_encode",
                    "request": {
                        "request_id": "req-1",
                        "model": "tiny-ac",
                        "frames_base64": [_png((10, 20, 30))],
                        "pooling": "mean",
                    },
                }
            ).encode("utf-8")
            + b"\n"
        )
        server_sock.sendall(cmd)
        event = decode_event(reader.readline())
        assert isinstance(event, WorldEncodeResponse)
        assert event.request_id == "req-1"
        assert event.shape == (24,)
    finally:
        reader.close()
        server_sock.close()
        thread.join(timeout=10)

    assert exit_code == [0]
