"""Gateway integration checks for native V-JEPA 2-AC and V-JEPA 2.1 world models."""

from __future__ import annotations

import argparse
import base64
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def _make_scene_png(box_xy: tuple[int, int], bg: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(img)
    x, y = box_xy
    draw.rectangle([x, y, x + 64, y + 64], fill=(230, 60, 40))
    draw.ellipse([160, 160, 224, 224], fill=(40, 180, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _post_json(
    port: int, path: str, payload: dict[str, object], timeout: float = 300.0
) -> tuple[int, dict[str, object]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def _decode_f32(b64: str, shape: list[int]) -> np.ndarray:
    arr = np.frombuffer(base64.b64decode(b64), dtype="<f4")
    return arr.reshape(shape)


def _check_common_isolation(port: int, model: str, log_path: Path, marker: str) -> None:
    status, body = _post_json(
        port,
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert status == 404, f"expected 404 on chat endpoint, got {status}: {body}"
    assert body["error"]["code"] == "ENDPOINT_NOT_SERVED"

    status, body = _post_json(
        port,
        "/v1/world/encode",
        {"model": "wrong-model", "frames": [marker]},
    )
    assert status == 400, f"expected 400 on wrong model, got {status}: {body}"
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    assert marker[:32] not in log_text, "base64 frame data leaked into gateway log"


def _check_vjepa2_ac(port: int, model: str, log_path: Path) -> None:
    frame_a = _make_scene_png((30, 30), (220, 225, 235))
    frame_b = _make_scene_png((90, 70), (220, 225, 235))

    status, enc_a = _post_json(
        port,
        "/v1/world/encode",
        {
            "model": model,
            "frames": [frame_a],
            "pooling": "tokens",
            "normalize": True,
            "encoding_format": "base64",
        },
    )
    assert status == 200, f"encode failed: {status} {enc_a}"
    assert enc_a["architecture"] == "vjepa2-ac"
    assert enc_a["grid"] == [1, 16, 16]
    assert enc_a["shape"] == [256, 1408]
    arr_a = _decode_f32(enc_a["latent"], enc_a["shape"])
    assert np.all(np.isfinite(arr_a))

    status, enc_b = _post_json(
        port,
        "/v1/world/encode",
        {
            "model": model,
            "frames": [frame_b],
            "pooling": "mean",
            "normalize": True,
            "encoding_format": "float",
        },
    )
    assert status == 200, f"encode b failed: {status} {enc_b}"
    assert enc_b["shape"] == [1408]
    vec_b = np.asarray(enc_b["latent"], dtype=np.float32)
    assert np.all(np.isfinite(vec_b))
    assert not np.allclose(arr_a.mean(axis=0), vec_b, atol=1e-3)

    status, pred = _post_json(
        port,
        "/v1/world/predict",
        {
            "model": model,
            "frames": [frame_a],
            "goal_frames": [frame_b],
            "states": [[0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 0.5]],
            "actions": [
                [0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0],
            ],
            "pooling": "mean",
            "encoding_format": "float",
        },
    )
    assert status == 200, f"predict failed: {status} {pred}"
    assert pred["architecture"] == "vjepa2-ac"
    assert pred["shape"] == [1408]
    assert len(pred["predicted_states"]) == 2
    assert abs(pred["predicted_states"][1][0] - 0.34) < 1e-4
    assert np.isfinite(pred["energy"]) and pred["energy"] > 0.0

    plan_payload = {
        "model": model,
        "frames": [frame_a],
        "goal_frames": [frame_b],
        "state": [0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 0.5],
        "horizon": 1,
        "samples": 16,
        "topk": 4,
        "cem_steps": 3,
        "max_norm": 0.05,
        "seed": 7,
    }
    status1, plan1 = _post_json(port, "/v1/world/plan", plan_payload)
    status2, plan2 = _post_json(port, "/v1/world/plan", plan_payload)
    assert status1 == 200, f"plan1 failed: {status1} {plan1}"
    assert status2 == 200, f"plan2 failed: {status2} {plan2}"
    assert plan1["architecture"] == "vjepa2-ac"
    assert len(plan1["actions"]) == 1 and len(plan1["actions"][0]) == 7
    assert np.all(np.abs(plan1["actions"][0][:3]) <= 0.05001)
    assert np.allclose(plan1["actions"], plan2["actions"], atol=1e-5)
    assert np.isfinite(plan1["energy"]) and plan1["energy"] >= 0.0

    _check_common_isolation(port, model, log_path, frame_a)
    print(
        f"vjepa2_ac_encode_ms={enc_a['usage']['encode_latency_ms']} "
        f"vjepa2_ac_predict_ms={pred['usage']['predict_latency_ms']} "
        f"vjepa2_ac_plan_ms={plan1['usage']['plan_latency_ms']} "
        f"vjepa2_ac_plan_energy={plan1['energy']:.4f}"
    )
    print("world_model_vjepa2_ac_ok=1")


def _check_vjepa21(port: int, model: str, log_path: Path) -> None:
    frame_a = _make_scene_png((40, 40), (210, 220, 240))
    frame_b = _make_scene_png((110, 80), (210, 220, 240))

    status, img_enc = _post_json(
        port,
        "/v1/world/encode",
        {
            "model": model,
            "frames": [frame_a],
            "pooling": "tokens",
            "hierarchical": True,
            "encoding_format": "base64",
        },
    )
    assert status == 200, f"vjepa2.1 image encode failed: {status} {img_enc}"
    assert img_enc["architecture"] == "vjepa2.1"
    assert img_enc["mode"] == "image"
    assert img_enc["grid"] == [1, 24, 24]
    assert img_enc["shape"] == [576, 4096]
    arr_img = _decode_f32(img_enc["latent"], img_enc["shape"])
    assert np.all(np.isfinite(arr_img))

    status, vid_enc = _post_json(
        port,
        "/v1/world/encode",
        {
            "model": model,
            "frames": [frame_a, frame_b],
            "pooling": "mean",
            "encoding_format": "float",
        },
    )
    assert status == 200, f"vjepa2.1 video encode failed: {status} {vid_enc}"
    assert vid_enc["mode"] == "video"
    assert vid_enc["grid"] == [1, 24, 24]
    assert vid_enc["shape"] == [1024]
    assert np.all(np.isfinite(np.asarray(vid_enc["latent"], dtype=np.float32)))

    status, masked = _post_json(
        port,
        "/v1/world/predict",
        {
            "model": model,
            "frames": [frame_a, frame_b],
            "context_indices": list(range(64)),
            "target_indices": list(range(64, 80)),
            "mask_index": 0,
            "pooling": "tokens",
            "encoding_format": "base64",
        },
    )
    assert status == 200, f"vjepa2.1 masked predict failed: {status} {masked}"
    assert masked["architecture"] == "vjepa2.1"
    assert masked["shape"][0] == 16
    pred_arr = _decode_f32(masked["predicted_latent"], masked["shape"])
    assert np.all(np.isfinite(pred_arr))

    status, no_plan = _post_json(
        port,
        "/v1/world/plan",
        {
            "model": model,
            "frames": [frame_a],
            "goal_frames": [frame_b],
            "state": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
    )
    assert status == 400, f"expected 400 for non-AC plan, got {status}: {no_plan}"
    assert no_plan["error"]["code"] == "INVALID_REQUEST"

    _check_common_isolation(port, model, log_path, frame_a)
    print(
        f"vjepa21_img_encode_ms={img_enc['usage']['encode_latency_ms']} "
        f"vjepa21_vid_encode_ms={vid_enc['usage']['encode_latency_ms']} "
        f"vjepa21_masked_predict_ms={masked['usage']['predict_latency_ms']}"
    )
    print("world_model_vjepa21_ok=1")


def main() -> int:
    """Run live gateway checks for a V-JEPA 2-AC or V-JEPA 2.1 instance."""

    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=("vjepa2-ac", "vjepa21"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if args.suite == "vjepa2-ac":
        _check_vjepa2_ac(args.port, args.model, args.log)
    else:
        _check_vjepa21(args.port, args.model, args.log)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
