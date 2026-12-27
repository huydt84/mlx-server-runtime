"""Checks of a running image gateway, and parity of its images with mlx-vlm."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

PROMPT = "A zebralantern beside a wooden door, soft morning light"
CHANGE = "Turn the zebralantern scene into a snowy night"
PRIVATE_WORD = "zebralantern"
SEED = 11
STEPS = {"flux2": 4, "z_image": 8}
MINIMUM_PSNR_DB = 45.0
MINIMUM_STEP_CACHE_PSNR_DB = 12.0
BOUNDARY = "image-generation-checks"


def main() -> None:
    """Run one group of checks and print one line per success."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "group", choices=("gateway", "staged", "step-cache", "reference")
    )
    parser.add_argument("--kind", choices=tuple(STEPS), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--side", type=int, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--log", type=Path)
    arguments = parser.parse_args()
    if arguments.group == "gateway":
        check_requests(arguments)
        check_caption_cache(arguments)
        check_cancellation(arguments)
        text = arguments.log.read_text(encoding="utf-8", errors="replace")
        assert PRIVATE_WORD not in text, "the gateway log contains a prompt"
        print(f"image_generation_{arguments.kind}_log_privacy_ok=1", flush=True)
    elif arguments.group == "staged":
        check_staged_residency(arguments)
    elif arguments.group == "step-cache":
        check_step_caches(arguments)
    else:
        check_parity(arguments)


def check_requests(arguments: argparse.Namespace) -> None:
    """Draw, redraw, and edit images, and send requests that must fail."""

    size = f"{arguments.side}x{arguments.side}"
    body = {"model": arguments.model, "prompt": PROMPT, "size": size, "seed": SEED}
    started = time.perf_counter()
    first = draw(arguments.port, body)
    elapsed_ms = (time.perf_counter() - started) * 1000
    assert first.size == (arguments.side, arguments.side)
    first.save(arguments.images / "generated.png")
    assert pixels(draw(arguments.port, body)) == pixels(first), "a seed must repeat"
    other = draw(arguments.port, {**body, "seed": SEED + 1})
    assert pixels(other) != pixels(first), "seeds must differ"

    reference = first.resize((arguments.side // 2, arguments.side // 2))
    reference.save(arguments.images / "reference.png")
    fields = {**body, "prompt": CHANGE}
    status, payload = send_edit(arguments.port, fields, reference)
    if arguments.kind == "flux2":
        assert status == 200, payload
        edited = decode(payload)
        assert pixels(edited) != pixels(first)
        edited.save(arguments.images / "edited.png")
    else:
        assert status == 400 and "cannot edit" in payload["error"]["message"], payload

    status, payload = send(
        arguments.port, "/v1/images/generations", {**body, "size": "500x500"}
    )
    assert status == 400 and "size" in payload["error"]["message"], payload
    chat = {"model": arguments.model, "messages": [{"role": "user", "content": "hi"}]}
    status, payload = send(arguments.port, "/v1/chat/completions", chat)
    assert status == 404, payload
    print(f"image_generation_{arguments.kind}_first_latency_ms={elapsed_ms:.0f}")
    print(f"image_generation_{arguments.kind}_requests_ok=1", flush=True)


def check_cancellation(arguments: argparse.Namespace) -> None:
    """Abandon a request that takes far longer than the next one may wait."""

    size = f"{arguments.side}x{arguments.side}"
    body = {"model": arguments.model, "prompt": PROMPT, "size": size, "seed": SEED}
    short = {**body, "steps": 1}
    started = time.perf_counter()
    draw(arguments.port, short)
    alone = time.perf_counter() - started

    data = json.dumps({**body, "steps": 50, "n": 4}).encode()
    with socket.create_connection(("127.0.0.1", arguments.port)) as client:
        client.sendall(
            b"POST /v1/images/generations HTTP/1.1\r\nHost: localhost\r\n"
            b"Content-Type: application/json\r\n"
            + f"Content-Length: {len(data)}\r\n\r\n".encode()
            + data
        )
        time.sleep(1.5)
    started = time.perf_counter()
    draw(arguments.port, short)
    waited = time.perf_counter() - started
    print(f"image_generation_{arguments.kind}_after_cancel_ms={waited * 1000:.0f}")
    assert waited < 4 * alone + 2, f"{waited:.1f} s after a cancel, {alone:.1f} s alone"
    print(f"image_generation_{arguments.kind}_cancellation_ok=1", flush=True)


def check_caption_cache(arguments: argparse.Namespace) -> None:
    """Draw a new prompt twice and compare the time spent on its text."""

    body = {
        "model": arguments.model,
        "prompt": f"{PROMPT}, seen from above",
        "size": "256x256",
        "seed": SEED,
        "steps": 1,
    }
    draw(arguments.port, body)
    first = text_encode_ms(arguments.port)
    draw(arguments.port, {**body, "seed": SEED + 1})
    repeated = text_encode_ms(arguments.port)
    label = f"image_generation_{arguments.kind}"
    print(f"{label}_text_encode_ms={first:.0f}")
    print(f"{label}_repeated_text_encode_ms={repeated:.0f}")
    assert repeated <= 2 < first, "a repeated prompt must not be encoded again"
    print(f"{label}_caption_cache_ok=1", flush=True)


def text_encode_ms(port: int) -> float:
    """Return the latest text encoding time from the gateway's metrics."""

    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics") as response:
        lines = response.read().decode().splitlines()
    line = next(line for line in lines if 'kind="image_text_encode"' in line)
    return float(line.rsplit(" ", 1)[1])


def check_staged_residency(arguments: argparse.Namespace) -> None:
    """Draw an image with networks loaded one at a time and look for swapping."""

    size = f"{arguments.side}x{arguments.side}"
    body = {"model": arguments.model, "prompt": PROMPT, "size": size, "seed": SEED}
    before = swapped_out_bytes()
    started = time.perf_counter()
    image = draw(arguments.port, body)
    elapsed_ms = (time.perf_counter() - started) * 1000
    swapped = swapped_out_bytes() - before
    label = f"image_generation_{arguments.kind}_staged"
    print(f"{label}_latency_ms={elapsed_ms:.0f}")
    print(f"{label}_swapped_out_bytes={swapped}")
    resident = Image.open(arguments.images / "generated.png")
    assert pixels(image) == pixels(resident), "loading in stages changed the image"
    assert swapped == 0, "macOS swapped during a staged request"
    print(f"{label}_residency_ok=1", flush=True)


def swapped_out_bytes() -> int:
    """Return the bytes macOS has written to swap since it started."""

    report = subprocess.run(
        ["vm_stat"], check=True, capture_output=True, text=True
    ).stdout
    page = int(re.search(r"page size of (\d+) bytes", report).group(1))
    return page * int(re.search(r"Swapouts:\s+(\d+)", report).group(1))


def check_step_caches(arguments: argparse.Namespace) -> None:
    """Draw with each step cache and compare with the image of all steps."""

    from mlx_worker.image_worker import load_pipeline
    from mlx_worker.images.pipeline import ImageJob

    side, steps = arguments.side, STEPS[arguments.kind]
    job = ImageJob(PROMPT, side, side, steps, SEED)
    full = np.asarray(Image.open(arguments.images / "generated.png"))
    for name in ("teacache", "taylorseer"):
        pipeline = load_pipeline(arguments.model, step_cache=name)
        images, timings = pipeline.generate(job, lambda: False)
        Image.fromarray(images[0]).save(arguments.images / f"{name}.png")
        label = f"image_generation_{arguments.kind}_{name}"
        print(f"{label}_denoise_ms={timings.denoise * 1000:.0f}")
        ratio = psnr(images[0], full)
        print(f"{label}_psnr_db={ratio:.2f}", flush=True)
        assert ratio >= MINIMUM_STEP_CACHE_PSNR_DB, f"{name} broke the image"
        if name == "taylorseer":
            assert ratio < float("inf"), "taylorseer must skip a pass"
    print(f"image_generation_{arguments.kind}_step_cache_ok=1", flush=True)


def check_parity(arguments: argparse.Namespace) -> None:
    """Draw the same images with mlx-vlm and with the worker's pipeline.

    Both compute in float32. In bfloat16 the reference does not reproduce its
    own image after a change of 1e-4 in the noise, so the served images are
    compared for information only.
    """

    references = draw_references(arguments)
    exact = draw_exact(arguments)
    for name, reference in references.items():
        served = np.asarray(Image.open(arguments.images / f"{name}.png"))
        label = f"image_generation_{arguments.kind}_{name}"
        print(f"{label}_served_psnr_db={psnr(served, reference):.2f}")
        ratio = psnr(exact[name], reference)
        print(f"{label}_float32_psnr_db={ratio:.2f}", flush=True)
        assert ratio >= MINIMUM_PSNR_DB, f"{name} image differs from mlx-vlm"
    print(f"image_generation_{arguments.kind}_parity_ok=1", flush=True)


def draw_references(arguments: argparse.Namespace) -> dict[str, np.ndarray]:
    """Draw every image of one model with mlx-vlm."""

    side, steps = arguments.side, STEPS[arguments.kind]
    if arguments.kind == "z_image":
        pipeline = load_z_image_reference(arguments.model)
        image = pipeline.generate_array(
            PROMPT, seed=SEED, steps=steps + 1, width=side, height=side
        )
        return {"generated": np.array(image).squeeze()}
    pipeline = load_flux2_reference(arguments.model)
    size = {"seed": SEED, "steps": steps, "width": side, "height": side}
    return {
        "generated": np.array(pipeline.generate_array(PROMPT, **size)).squeeze(),
        "edited": np.array(
            pipeline.edit_array(CHANGE, [arguments.images / "reference.png"], **size)
        ).squeeze(),
    }


def draw_exact(arguments: argparse.Namespace) -> dict[str, np.ndarray]:
    """Draw every image of one model with the worker's pipeline in float32."""

    import mlx.core as mx

    from mlx_worker.images.pipeline import Flux2Pipeline, ImageJob, ZImagePipeline
    from mlx_worker.images.service import resize_reference

    side, steps = arguments.side, STEPS[arguments.kind]
    loader = Flux2Pipeline if arguments.kind == "flux2" else ZImagePipeline
    pipeline = loader.load(checkpoint_folder(arguments.model), dtype=mx.float32)

    def draw_job(job: ImageJob) -> np.ndarray:
        images, _ = pipeline.generate(job, lambda: False)
        return images[0]

    images = {"generated": draw_job(ImageJob(PROMPT, side, side, steps, SEED))}
    if arguments.kind == "flux2":
        upload = Image.open(arguments.images / "reference.png").convert("RGB")
        reference = np.asarray(resize_reference(upload, side, side))
        images["edited"] = draw_job(
            ImageJob(CHANGE, side, side, steps, SEED, references=(reference,))
        )
    return images


def load_flux2_reference(model: str) -> Any:
    """Load mlx-vlm's FLUX.2 pipeline in float32 from an mflux checkpoint."""

    import mlx.core as mx
    from mlx_vlm.models.flux2 import pipeline
    from mlx_vlm.models.flux2.constants import ModelConfig

    ModelConfig.precision = mx.float32
    pipeline.validate_model_layout = Path

    settings = pipeline.Flux2RuntimeConfig(evict_text_encoder=False, tiled_vae="off")
    return pipeline.Flux2ImageEdit(
        model_path=checkpoint_folder(model), runtime_config=settings
    )


def load_z_image_reference(model: str) -> Any:
    """Load mlx-vlm's Z-Image pipeline in float32 from an mflux checkpoint.

    mflux records the bits but not the group size, which mlx-vlm insists on.
    """

    import mlx.core as mx
    from mlx_vlm.models.z_image import weights
    from mlx_vlm.models.z_image.config import ZImageConfig
    from mlx_vlm.models.z_image.pipeline import ZImagePipeline

    read = weights._load_safetensors

    def read_mflux(folder: Path) -> tuple[dict[str, Any], dict[str, Any]]:
        tensors, _ = read(folder)
        for name, value in tensors.items():
            if mx.issubdtype(value.dtype, mx.floating):
                tensors[name] = value.astype(mx.float32)
        return tensors, {
            "quantization_mode": "affine",
            "quantization_level": 4,
            "quantization_group_size": 64,
        }

    weights._load_safetensors = read_mflux
    return ZImagePipeline(
        checkpoint_folder(model), ZImageConfig(), evict_text_encoder=False
    )


def checkpoint_folder(model: str) -> Path:
    """Return the downloaded folder the gateway served."""

    from huggingface_hub import snapshot_download

    local = Path(model).expanduser()
    if local.is_dir():
        return local
    return Path(snapshot_download(model, local_files_only=True))


def psnr(image: np.ndarray, reference: np.ndarray) -> float:
    """Return the peak signal-to-noise ratio in dB; higher is closer."""

    difference = image.astype(np.float64) - reference.astype(np.float64)
    error = float(np.mean(difference**2))
    return float("inf") if error == 0 else 10 * float(np.log10(255**2 / error))


def draw(port: int, body: dict[str, Any]) -> Image.Image:
    """Generate one image and fail on any other answer."""

    status, payload = send(port, "/v1/images/generations", body)
    assert status == 200, payload
    return decode(payload)


def decode(payload: dict[str, Any]) -> Image.Image:
    """Decode the first image of a response."""

    data = base64.b64decode(payload["data"][0]["b64_json"])
    image = Image.open(io.BytesIO(data))
    assert image.format == "PNG"
    return image.convert("RGB")


def pixels(image: Image.Image) -> bytes:
    """Return the raw pixels of an image."""

    return image.tobytes()


def send(port: int, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    """Post JSON and return the status and the decoded answer."""

    return post(port, path, "application/json", json.dumps(body).encode())


def send_edit(
    port: int, fields: dict[str, Any], reference: Image.Image
) -> tuple[int, dict[str, Any]]:
    """Post a multipart edit request."""

    buffer = io.BytesIO()
    reference.save(buffer, format="PNG")
    disposition = f"--{BOUNDARY}\r\nContent-Disposition: form-data; "
    text = "".join(
        f'{disposition}name="{name}"\r\n\r\n{value}\r\n'
        for name, value in fields.items()
    )
    text += f'{disposition}name="image"; filename="reference.png"\r\n\r\n'
    data = text.encode() + buffer.getvalue() + f"\r\n--{BOUNDARY}--\r\n".encode()
    content_type = f"multipart/form-data; boundary={BOUNDARY}"
    return post(port, "/v1/images/edits", content_type, data)


def post(
    port: int, path: str, content_type: str, data: bytes
) -> tuple[int, dict[str, Any]]:
    """Send one request to the local gateway."""

    request = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        headers={"Content-Type": content_type},
    )
    try:
        with urllib.request.urlopen(request, timeout=600) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as error:
        return error.code, json.load(error)


if __name__ == "__main__":
    main()
