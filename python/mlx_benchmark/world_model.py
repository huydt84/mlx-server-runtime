"""Deterministic JEPA world-model benchmark workloads."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

WORLD = "world"
"""Workload endpoint that serves /v1/world/{encode,predict,plan}."""

PROMPT_KIND = "world-model"
"""Prompt group kind describing world-model encode, predict, or plan tasks."""

WORLD_TASKS = frozenset({"encode", "predict_ac", "predict_masked", "plan"})


@dataclass(frozen=True)
class WorldBody:
    """An HTTP body for one world-model request."""

    path: str
    content_type: str
    data: bytes


def world_prompt(definition: dict[str, Any], index: int) -> tuple[str, str]:
    """Return a stable label and serialized settings for one world-model request."""

    task = str(definition["task"])
    settings: dict[str, Any] = {
        "task": task,
        "frames": int(definition.get("frames", 1)),
        "horizon": int(definition.get("horizon", 1)),
        "samples": int(definition.get("samples", 32)),
        "topk": int(definition.get("topk", 6)),
        "cem_steps": int(definition.get("cem_steps", 4)),
        "hierarchical": bool(definition.get("hierarchical", False)),
        "shared_goal": bool(definition.get("shared_goal", False)),
        "index": index,
    }
    label = f"world-{task}-{index:04d}"
    return label, json.dumps(settings, sort_keys=True)


def prompt_digest(text: str, settings: str) -> str:
    """Return the SHA-256 digest identifying one world-model request."""

    return hashlib.sha256(f"{settings}\n{text}".encode()).hexdigest()


def request_body(model: str, settings: str) -> WorldBody:
    """Build the JSON HTTP body for one world-model request."""

    cfg = json.loads(settings)
    task = str(cfg["task"])
    index = int(cfg["index"])
    num_frames = int(cfg["frames"])
    frames = [
        _scene_png_b64(
            32 + (index * 17 + step * 11) % 96, 36 + (index * 13 + step * 7) % 88
        )
        for step in range(num_frames)
    ]
    goal_xy = (
        (112, 92)
        if cfg["shared_goal"]
        else (104 + (index * 9) % 48, 84 + (index * 7) % 48)
    )
    goal_frame = _scene_png_b64(*goal_xy)

    if task == "encode":
        payload: dict[str, Any] = {
            "model": model,
            "frames": frames,
            "pooling": "tokens",
            "hierarchical": bool(cfg["hierarchical"]),
            "normalize": not bool(cfg["hierarchical"]),
            "encoding_format": "base64",
        }
        path = "encode"
    elif task == "predict_ac":
        horizon = int(cfg["horizon"])
        actions = [
            [0.015 * ((step % 2) + 1), -0.01, 0.005, 0.0, 0.0, 0.0, 0.0]
            for step in range(horizon)
        ]
        payload = {
            "model": model,
            "frames": frames[:1],
            "goal_frames": [goal_frame],
            "states": [[0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 0.5]],
            "actions": actions,
            "pooling": "mean",
            "encoding_format": "base64",
        }
        path = "predict"
    elif task == "predict_masked":
        payload = {
            "model": model,
            "frames": frames,
            "context_indices": list(range(128)),
            "target_indices": list(range(128, 192)),
            "mask_index": 0,
            "pooling": "tokens",
            "encoding_format": "base64",
        }
        path = "predict"
    elif task == "plan":
        payload = {
            "model": model,
            "frames": frames[:1],
            "goal_frames": [goal_frame],
            "state": [0.3, 0.0, 0.2, 0.0, 0.0, 0.0, 0.5],
            "horizon": int(cfg["horizon"]),
            "samples": int(cfg["samples"]),
            "topk": int(cfg["topk"]),
            "cem_steps": int(cfg["cem_steps"]),
            "max_norm": 0.05,
            "seed": index,
        }
        path = "plan"
    else:
        raise ValueError(f"unsupported world-model benchmark task: {task!r}")

    return WorldBody(
        path=path,
        content_type="application/json",
        data=json.dumps(payload, separators=(",", ":")).encode("utf-8"),
    )


@lru_cache(maxsize=64)
def _scene_png_b64(box_x: int, box_y: int) -> str:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (256, 256), (218, 224, 234))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 176, 256, 256], fill=(150, 146, 138))
    draw.rectangle([box_x, box_y, box_x + 56, box_y + 56], fill=(224, 68, 46))
    draw.ellipse([164, 152, 224, 212], fill=(48, 172, 92))
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def output_summary(payload: dict[str, Any]) -> tuple[str, list[float]]:
    """Return a SHA-256 digest and compact numeric fingerprint for parity checks."""

    obj = str(payload.get("object", ""))
    if obj == "world.plan":
        actions = [float(v) for row in payload["actions"] for v in row]
        energy = float(payload["energy"])
        values = [*actions, energy]
        digest = hashlib.sha256(
            json.dumps([round(v, 4) for v in values]).encode("utf-8")
        ).hexdigest()
        return digest, values

    key = "latent" if obj == "world.encoding" else "predicted_latent"
    raw = payload[key]
    if isinstance(raw, str):
        raw_bytes = base64.b64decode(raw)
        if len(raw_bytes) == 0 or len(raw_bytes) % 4 != 0:
            raise ValueError(
                "world-model response contains invalid base64 float32 data"
            )
        count = len(raw_bytes) // 4
        values = struct.unpack(f"<{count}f", raw_bytes)
    else:
        values = tuple(_flatten_floats(raw))
    if not values or not all(math.isfinite(v) for v in values):
        raise ValueError("world-model response contains empty or non-finite values")
    step = max(1, len(values) // 32)
    sample = [float(v) for v in values[::step][:32]]
    if "energy" in payload and payload["energy"] is not None:
        sample.append(float(payload["energy"]))
    digest = hashlib.sha256(
        json.dumps([round(v, 3) for v in sample]).encode("utf-8")
    ).hexdigest()
    return digest, sample


def _flatten_floats(value: Any) -> list[float]:
    if isinstance(value, list):
        out: list[float] = []
        for item in value:
            if isinstance(item, list):
                out.extend(_flatten_floats(item))
            else:
                out.append(float(item))
        return out
    return [float(value)]
