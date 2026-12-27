"""Image requests of an image-generation instance: validation and encoding."""

from __future__ import annotations

import base64
import io
import math
import secrets
import time
from collections.abc import Callable

import numpy as np
from PIL import Image

from ..ipc import ImageRequest, ImageResponse, WorkerCommandError
from ..native_mlx.vision.preprocess import decode_image_source
from .pipeline import SIZE_MULTIPLE, ImageCancelled, ImageJob, ImagePipeline

DEFAULT_SIDE = 1024
MIN_SIDE = 256
MAX_SIDE = 2048

ShouldCancel = Callable[[], bool]


class ImageInputError(ValueError):
    """A request the client must change. The message never quotes the prompt."""


class ImageService:
    """Serves image requests with one loaded pipeline.

    Args:
        model_ref: Configured model, which requests must name.
        pipeline: The loaded model.
    """

    def __init__(self, model_ref: str, pipeline: ImagePipeline) -> None:
        self.model_ref = model_ref
        self._pipeline = pipeline

    def handle(
        self, request: ImageRequest, should_cancel: ShouldCancel = lambda: False
    ) -> ImageResponse | WorkerCommandError:
        """Serve one request and return the event to send to the gateway.

        A model failure names only the exception type, because its message
        could quote the prompt.
        """

        try:
            return self._draw(request, should_cancel)
        except ImageInputError as exc:
            code, message = "INVALID_REQUEST", str(exc)
        except ImageCancelled:
            code, message = "WORKER_ERROR", "image generation was cancelled"
        except Exception as exc:
            code = "WORKER_ERROR"
            message = f"image generation failed ({type(exc).__name__})"
        return WorkerCommandError(
            code=code, request_id=request.request_id, message=message
        )

    def _draw(
        self, request: ImageRequest, should_cancel: ShouldCancel
    ) -> ImageResponse:
        job = self._validate(request)
        images, timings = self._pipeline.generate(job, should_cancel)
        started = time.perf_counter()
        encoded = [base64.b64encode(encode_png(image)).decode() for image in images]
        return ImageResponse(
            request_id=request.request_id,
            model=request.model,
            images_base64=encoded,
            width=job.width,
            height=job.height,
            seed=job.seed,
            text_encode_latency_ms=round(timings.text_encode * 1000),
            denoise_latency_ms=round(timings.denoise * 1000),
            decode_latency_ms=round(timings.decode * 1000),
            image_encode_latency_ms=round((time.perf_counter() - started) * 1000),
        )

    def _validate(self, request: ImageRequest) -> ImageJob:
        if request.model != self.model_ref:
            raise ImageInputError(
                f"requested model is not served by this worker "
                f"(serves images='{self.model_ref}')"
            )
        maximum = self._pipeline.max_references
        if request.references_base64 and not maximum:
            raise ImageInputError("this model generates images but cannot edit them")
        if len(request.references_base64) > maximum:
            raise ImageInputError(f"at most {maximum} reference images are supported")
        references = [decode_reference(image) for image in request.references_base64]
        width, height = request.width, request.height
        if width is None or height is None:
            width, height = (
                edit_size(*references[0].size)
                if references
                else (DEFAULT_SIDE, DEFAULT_SIDE)
            )
        return ImageJob(
            prompt=request.prompt,
            width=width,
            height=height,
            steps=request.steps or self._pipeline.default_steps,
            seed=secrets.randbits(32) if request.seed is None else request.seed,
            count=request.count,
            references=tuple(
                np.asarray(resize_reference(image, width, height))
                for image in references
            ),
        )


def decode_reference(encoded: str) -> Image.Image:
    """Decode an uploaded reference image.

    Raises:
        ImageInputError: If the upload is not a readable image or is too large.
    """

    try:
        return decode_image_source(
            f"data:image/png;base64,{encoded}", allow_local_paths=False
        ).image
    except Exception as exc:
        raise ImageInputError(
            "a reference image is not a readable PNG, JPEG, or WebP image"
        ) from exc


def resize_reference(image: Image.Image, width: int, height: int) -> Image.Image:
    """Resize a reference to the output size, which the model expects."""

    if image.size == (width, height):
        return image
    return image.resize((width, height), Image.Resampling.LANCZOS)


def edit_size(width: int, height: int) -> tuple[int, int]:
    """Return the output size for a reference: its shape, at most one megapixel."""

    scale = min(1.0, math.sqrt(DEFAULT_SIDE**2 / (width * height)))
    return _side(width * scale), _side(height * scale)


def _side(value: float) -> int:
    rounded = int(value) // SIZE_MULTIPLE * SIZE_MULTIPLE
    return max(MIN_SIDE, min(MAX_SIDE, rounded))


def encode_png(image: np.ndarray) -> bytes:
    """Encode an RGB array as PNG."""

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG", compress_level=1)
    return buffer.getvalue()
