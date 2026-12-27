"""Deterministic image generation and editing workloads."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

IMAGES = "images"
"""Workload endpoint that draws images and generates no tokens."""

PROMPT_KIND = "image"
"""Prompt group kind whose prompts describe one image each."""

THUMBNAIL_SIDE = 8
"""Side of the thumbnail recorded to compare two software versions."""

_SUBJECTS = (
    "A red fox resting in fresh snow, soft morning light, detailed fur",
    "A street market in the rain at night, neon signs reflected in puddles",
    "A ceramic teapot on a wooden table beside a window, still life",
    "An old lighthouse on a cliff above a stormy sea, oil painting",
    'A bakery window with a hand-painted sign that reads "FRESH BREAD"',
    "A small robot watering tomato plants in a greenhouse, watercolor",
    "A mountain lake at sunrise with a single wooden canoe",
    "A portrait of an elderly fisherman in a yellow raincoat, studio light",
)
_CHANGES = (
    "Turn the scene into a snowy winter night with warm window lights",
    "Repaint the picture as a loose watercolor on rough paper",
)


@dataclass(frozen=True)
class ImageBody:
    """An HTTP body of one image request.

    Attributes:
        path: Path below ``/v1/images``.
        content_type: Content type of ``data``.
        data: Encoded request.
    """

    path: str
    content_type: str
    data: bytes


def image_prompt(definition: dict[str, Any], index: int) -> tuple[str, str]:
    """Return the text and the JSON settings of one prompt.

    The seed equals the prompt index, so every trial draws the same images.
    """

    editing = bool(definition.get("editing", False))
    texts = _CHANGES if editing else _SUBJECTS
    settings = {
        "size": f"{int(definition['width'])}x{int(definition['height'])}",
        "steps": int(definition["steps"]),
        "seed": index,
        "editing": editing,
    }
    return texts[index % len(texts)], json.dumps(settings, sort_keys=True)


def prompt_digest(text: str, settings: str) -> str:
    """Return the SHA-256 digest that identifies one image request."""

    return hashlib.sha256(f"{settings}\n{text}".encode()).hexdigest()


def request_body(model: str, text: str, settings: str) -> ImageBody:
    """Build the HTTP body of one image request."""

    fields: dict[str, Any] = {"model": model, "prompt": text, **json.loads(settings)}
    if not fields.pop("editing"):
        return ImageBody(
            "generations",
            "application/json",
            json.dumps(fields, separators=(",", ":")).encode(),
        )
    width, height = (int(side) for side in fields["size"].split("x"))
    boundary = "mlx-air-bench-image-boundary"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields.items()
    ]
    head = "".join(parts) + (
        f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
        'filename="reference.png"\r\nContent-Type: image/png\r\n\r\n'
    )
    tail = f"\r\n--{boundary}--\r\n"
    return ImageBody(
        "edits",
        f"multipart/form-data; boundary={boundary}",
        head.encode() + reference_png(width, height) + tail.encode(),
    )


@lru_cache(maxsize=4)
def reference_png(width: int, height: int) -> bytes:
    """Draw the picture that editing workloads start from."""

    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height))
    draw = ImageDraw.Draw(image)
    horizon = height * 3 // 5
    for row in range(height):
        blend = row / height
        draw.line(
            [(0, row), (width, row)],
            fill=(int(90 + 120 * blend), int(150 + 60 * blend), 220),
        )
    draw.rectangle([0, horizon, width, height], fill=(96, 140, 72))
    left, right = width // 4, width * 3 // 4
    draw.rectangle([left, height // 3, right, height * 4 // 5], fill=(178, 92, 70))
    draw.polygon(
        [(left, height // 3), (width // 2, height // 8), (right, height // 3)],
        fill=(92, 56, 48),
    )
    for column in range(3):
        x = left + (right - left) * (2 * column + 1) // 7
        draw.rectangle(
            [x, height // 2, x + width // 16, height // 2 + height // 12],
            fill=(238, 224, 150),
        )
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()


def output_summary(payload: dict[str, Any]) -> tuple[str, list[float]]:
    """Return the digest of the pixels and a coarse thumbnail of an image.

    Kernel changes may round differently, so equal pixels are not required to
    call two versions the same. The thumbnail shows whether they draw the same
    picture.
    """

    from PIL import Image

    data = base64.b64decode(payload["data"][0]["b64_json"])
    image = Image.open(io.BytesIO(data)).convert("RGB")
    thumbnail = image.resize(
        (THUMBNAIL_SIDE, THUMBNAIL_SIDE), Image.Resampling.BOX
    ).tobytes()
    if not any(thumbnail) or math.isclose(min(thumbnail), max(thumbnail)):
        raise ValueError("the image is a single flat color")
    return hashlib.sha256(image.tobytes()).hexdigest(), [
        float(value) for value in thumbnail
    ]
