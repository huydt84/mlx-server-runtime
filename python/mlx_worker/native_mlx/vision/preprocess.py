"""Image decoding, security validation, and preprocessing for native VLMs."""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image, ImageOps

DEFAULT_MAX_DECODED_IMAGE_PIXELS = 33_554_432
DEFAULT_MAX_TOTAL_DECODED_PIXELS = 67_108_864


@dataclass(frozen=True)
class DecodedImage:
    """Validated RGB image paired with its raw-bytes SHA-256 digest."""

    image: Image.Image
    sha256: str
    width: int
    height: int


@dataclass(frozen=True)
class Qwen3VLImageConfig:
    """Image preprocessing geometry loaded from a Qwen3-VL checkpoint."""

    patch_size: int = 16
    temporal_patch_size: int = 2
    merge_size: int = 2
    min_pixels: int = 65_536
    max_pixels: int = 16_777_216
    do_rescale: bool = True
    rescale_factor: float = 1.0 / 255.0
    do_normalize: bool = True
    image_mean: tuple[float, float, float] = (0.5, 0.5, 0.5)
    image_std: tuple[float, float, float] = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class PreparedImageBatch:
    """Preprocessed image tensors ready for a vision tower."""

    pixel_values: mx.array
    image_grid_thw: mx.array
    grids: tuple[tuple[int, int, int], ...]
    digests: tuple[str, ...]
    token_counts: tuple[int, ...]


def allow_local_image_paths_from_env() -> bool:
    """Return whether local image file paths are opted in via environment."""

    raw = os.environ.get("MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS", "0")
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def decode_image_source(
    url: str,
    *,
    allow_local_paths: bool | None = None,
    max_pixels: int = DEFAULT_MAX_DECODED_IMAGE_PIXELS,
) -> DecodedImage:
    """Decode and validate an image data URI or opt-in local file path.

    Args:
        url: Inline ``data:image/<type>;base64,<payload>`` URI or local path.
        allow_local_paths: Whether bare local filesystem paths are allowed.
            Defaults to ``MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS``.
        max_pixels: Maximum decoded ``width * height`` allowed for one image.

    Returns:
        A validated RGB :class:`DecodedImage` with content SHA-256 digest.

    Raises:
        ValueError: If the source violates the security policy or fails decode.
    """

    local_allowed = (
        allow_local_image_paths_from_env()
        if allow_local_paths is None
        else bool(allow_local_paths)
    )
    raw_bytes = _read_image_bytes(url, allow_local_paths=local_allowed)
    digest = hashlib.sha256(raw_bytes).hexdigest()
    previous_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            width, height = opened.size
            if width <= 0 or height <= 0:
                raise ValueError("decoded image must have positive dimensions")
            if width * height > max_pixels:
                raise ValueError(
                    f"decoded image has {width * height} pixels, exceeding limit {max_pixels}"
                )
            oriented = ImageOps.exif_transpose(opened)
            rgb = oriented.convert("RGB")
            rgb.load()
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"failed to decode image input: {exc}") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit
    return DecodedImage(
        image=rgb,
        sha256=digest,
        width=rgb.width,
        height=rgb.height,
    )


def decode_image_sources(
    urls: Sequence[str],
    *,
    allow_local_paths: bool | None = None,
    max_images: int = 5,
    max_pixels_per_image: int = DEFAULT_MAX_DECODED_IMAGE_PIXELS,
    max_total_pixels: int = DEFAULT_MAX_TOTAL_DECODED_PIXELS,
) -> tuple[DecodedImage, ...]:
    """Decode and enforce image-count and total-pixel limits across a request."""

    if len(urls) > max_images:
        raise ValueError(
            f"VLM request contains {len(urls)} images, maximum allowed is {max_images}"
        )
    decoded: list[DecodedImage] = []
    total_pixels = 0
    for url in urls:
        item = decode_image_source(
            url,
            allow_local_paths=allow_local_paths,
            max_pixels=max_pixels_per_image,
        )
        total_pixels += item.width * item.height
        if total_pixels > max_total_pixels:
            raise ValueError(
                f"total decoded pixels {total_pixels} exceed limit {max_total_pixels}"
            )
        decoded.append(item)
    return tuple(decoded)


def load_qwen3_vl_image_config(model_path: Path) -> Qwen3VLImageConfig:
    """Read Qwen3-VL image processor configuration from a checkpoint directory."""

    raw: dict[str, Any] = {}
    preproc_path = model_path / "preprocessor_config.json"
    if preproc_path.exists():
        raw.update(json.loads(preproc_path.read_text(encoding="utf-8")))
    proc_path = model_path / "processor_config.json"
    if proc_path.exists():
        proc_payload = json.loads(proc_path.read_text(encoding="utf-8"))
        image_sub = proc_payload.get("image_processor")
        if isinstance(image_sub, dict):
            raw.update(image_sub)
    size = raw.get("size") if isinstance(raw.get("size"), dict) else {}
    min_pixels = raw.get("min_pixels")
    if min_pixels is None:
        min_pixels = size.get("shortest_edge", 56 * 56)
    max_pixels = raw.get("max_pixels")
    if max_pixels is None:
        max_pixels = size.get("longest_edge", 14 * 14 * 4 * 1280)
    mean = raw.get("image_mean") or [0.5, 0.5, 0.5]
    std = raw.get("image_std") or [0.5, 0.5, 0.5]
    return Qwen3VLImageConfig(
        patch_size=int(raw.get("patch_size", 16)),
        temporal_patch_size=int(raw.get("temporal_patch_size", 2)),
        merge_size=int(raw.get("merge_size", 2)),
        min_pixels=int(min_pixels),
        max_pixels=int(max_pixels),
        do_rescale=bool(raw.get("do_rescale", True)),
        rescale_factor=float(raw.get("rescale_factor", 1.0 / 255.0)),
        do_normalize=bool(raw.get("do_normalize", True)),
        image_mean=(float(mean[0]), float(mean[1]), float(mean[2])),
        image_std=(float(std[0]), float(std[1]), float(std[2])),
    )


def smart_resize_image(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = 56 * 56,
    max_pixels: int = 14 * 14 * 4 * 1280,
) -> tuple[int, int]:
    """Compute Qwen3-VL target ``(height, width)`` matching HF ``smart_resize``."""

    if height <= 0 or width <= 0:
        raise ValueError("image dimensions must be positive")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            "absolute aspect ratio must be smaller than 200, "
            f"got {max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return int(h_bar), int(w_bar)


def preprocess_qwen3_vl_images(
    images: Sequence[DecodedImage],
    config: Qwen3VLImageConfig,
    *,
    resize_fn: Any | None = None,
) -> PreparedImageBatch:
    """Resize, normalize, and patchify decoded images for Qwen3-VL.

    Args:
        images: Decoded RGB images in prompt order.
        config: Checkpoint preprocessing geometry.
        resize_fn: Optional accelerated ``(pil_image, target_h, target_w, config) -> mx.array``
            producing patchified ``(grid_h * grid_w, C * tps * ps * ps)`` directly.

    Returns:
        Concatenated ``pixel_values``, ``image_grid_thw``, and per-image metadata.
    """

    factor = config.patch_size * config.merge_size
    merge_sq = config.merge_size * config.merge_size
    patch_chunks: list[mx.array] = []
    grids: list[tuple[int, int, int]] = []
    digests: list[str] = []
    token_counts: list[int] = []
    for item in images:
        target_h, target_w = smart_resize_image(
            item.height,
            item.width,
            factor=factor,
            min_pixels=config.min_pixels,
            max_pixels=config.max_pixels,
        )
        grid_t = 1
        grid_h = target_h // config.patch_size
        grid_w = target_w // config.patch_size
        if resize_fn is not None:
            patches = resize_fn(item.image, target_h, target_w, config)
        else:
            patches = _pil_preprocess_qwen3_vl_single(
                item.image, target_h, target_w, config
            )
        patch_chunks.append(patches)
        grids.append((grid_t, grid_h, grid_w))
        digests.append(item.sha256)
        token_counts.append((grid_t * grid_h * grid_w) // merge_sq)
    pixel_values = (
        mx.concatenate(patch_chunks, axis=0)
        if len(patch_chunks) > 1
        else patch_chunks[0]
    )
    image_grid_thw = mx.array(grids, dtype=mx.int32)
    return PreparedImageBatch(
        pixel_values=pixel_values,
        image_grid_thw=image_grid_thw,
        grids=tuple(grids),
        digests=tuple(digests),
        token_counts=tuple(token_counts),
    )


def build_multimodal_prefix_keys(
    prompt_token_ids: Sequence[int],
    *,
    image_token_id: int,
    image_digests: Sequence[str],
    image_grids: Sequence[tuple[int, ...]],
    image_token_counts: Sequence[int],
) -> tuple[int, ...]:
    """Replace placeholder visual token IDs with collision-free negative keys.

    Real vocabulary token IDs are non-negative. Replacing each visual token
    position with a negative 63-bit key derived from ``(image_sha256, grid,
    visual_offset)`` guarantees that:

    - Follow-up turns reusing the exact same image share prefix KV pages;
    - Two distinct images of identical resolution never collide on KV pages.
    """

    if not image_digests:
        return tuple(int(tok) for tok in prompt_token_ids)
    keys = [int(tok) for tok in prompt_token_ids]
    visual_cursor = 0
    image_index = 0
    in_image_offset = 0
    current_digest = ""
    current_grid = ""
    current_count = 0
    for pos, token in enumerate(keys):
        if token != image_token_id:
            continue
        while image_index < len(image_token_counts) and (
            current_count == 0 or in_image_offset >= current_count
        ):
            current_digest = image_digests[image_index]
            current_grid = "x".join(str(v) for v in image_grids[image_index])
            current_count = int(image_token_counts[image_index])
            in_image_offset = 0
            image_index += 1
        material = f"img:{current_digest}:{current_grid}:{in_image_offset}".encode()
        raw = int.from_bytes(hashlib.blake2b(material, digest_size=8).digest(), "big")
        keys[pos] = -1 - (raw & ((1 << 62) - 1))
        in_image_offset += 1
        visual_cursor += 1
    if visual_cursor != sum(image_token_counts):
        raise ValueError(
            f"visual placeholder count {visual_cursor} does not match expected "
            f"{sum(image_token_counts)}"
        )
    return tuple(keys)


def _pil_preprocess_qwen3_vl_single(
    image: Image.Image,
    target_h: int,
    target_w: int,
    config: Qwen3VLImageConfig,
) -> mx.array:
    if image.width != target_w or image.height != target_h:
        resized = image.resize((target_w, target_h), resample=Image.Resampling.BICUBIC)
    else:
        resized = image
    arr = np.transpose(np.asarray(resized, dtype=np.uint8), (2, 0, 1))
    img = arr.astype(np.float32)
    if config.do_rescale:
        img = img * np.float32(config.rescale_factor)
    if config.do_normalize:
        mean = np.array(config.image_mean, dtype=np.float32)[:, None, None]
        std = np.array(config.image_std, dtype=np.float32)[:, None, None]
        img = (img - mean) / std
    patches = np.repeat(img[None, None, ...], config.temporal_patch_size, axis=1)
    ps = config.patch_size
    tps = config.temporal_patch_size
    ms = config.merge_size
    grid_h = target_h // ps
    grid_w = target_w // ps
    patches = patches.reshape(
        1,
        1,
        tps,
        3,
        grid_h // ms,
        ms,
        ps,
        grid_w // ms,
        ms,
        ps,
    )
    patches = patches.transpose(0, 1, 4, 7, 5, 8, 3, 2, 6, 9)
    flat = patches.reshape(grid_h * grid_w, 3 * tps * ps * ps)
    return mx.array(np.ascontiguousarray(flat))


def _read_image_bytes(url: str, *, allow_local_paths: bool) -> bytes:
    if url.startswith("data:"):
        header, sep, payload = url.partition(",")
        if not sep:
            raise ValueError("malformed data URI image source")
        lower_header = header.lower()
        if not lower_header.startswith("data:image/") or not lower_header.endswith(
            ";base64"
        ):
            raise ValueError(
                "data URI image sources must use data:image/<type>;base64,<data>"
            )
        if not payload.strip():
            raise ValueError("base64 image payload must not be empty")
        try:
            return base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"invalid base64 image payload: {exc}") from exc
    if "://" in url:
        scheme = url.split("://", 1)[0]
        raise ValueError(
            f"unsupported image URL scheme '{scheme}': native-mlx disables remote image URLs by default"
        )
    if not allow_local_paths:
        raise ValueError(
            "local image paths are disabled by default; set MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS=1 to opt in"
        )
    path = Path(url).expanduser()
    if not path.is_file():
        raise ValueError(f"local image path does not exist or is not a file: {url}")
    return path.read_bytes()
