"""Text-to-image and image-editing pipelines."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar, Protocol

import mlx.core as mx
import numpy as np

from . import flux2, z_image
from .autoencoder import SPATIAL_SCALE, Autoencoder, load_autoencoder
from .flow import resolution_shifted_sigmas, static_shifted_sigmas
from .text_encoder import TextEncoder, load_text_encoder

MAX_CAPTION_TOKENS = 512
PATCH = 2
SIZE_MULTIPLE = SPATIAL_SCALE * PATCH


class ImageCancelled(Exception):
    """Raised between denoising steps when the client went away."""


@dataclass(frozen=True)
class ImageJob:
    """One validated generation or edit.

    Attributes:
        prompt: Text to draw.
        width: Image width in pixels, a multiple of 16.
        height: Image height in pixels, a multiple of 16.
        steps: Denoising steps.
        seed: Noise seed. Image ``n`` of a request uses ``seed + n``.
        count: Images to draw.
        references: ``(height, width, 3)`` uint8 images to edit.
    """

    prompt: str
    width: int
    height: int
    steps: int
    seed: int
    count: int = 1
    references: tuple[np.ndarray, ...] = ()

    @property
    def grid(self) -> tuple[int, int]:
        """Rows and columns of latent patches."""

        return self.height // SIZE_MULTIPLE, self.width // SIZE_MULTIPLE


@dataclass
class StageTimings:
    """Seconds one job spent in each stage.

    Attributes:
        text_encode: Prompt and reference encoding.
        denoise: Transformer passes.
        decode: Autoencoder decoding, up to host pixels.
    """

    text_encode: float = 0.0
    denoise: float = 0.0
    decode: float = 0.0

    @contextmanager
    def measure(self, stage: str) -> Iterator[None]:
        """Add the duration of a ``with`` block to one stage."""

        started = time.perf_counter()
        yield
        elapsed = time.perf_counter() - started
        setattr(self, stage, getattr(self, stage) + elapsed)


class ImagePipeline(Protocol):
    """What the worker needs from an image model."""

    default_steps: ClassVar[int]
    max_references: ClassVar[int]

    def generate(
        self, job: ImageJob, should_cancel: Callable[[], bool]
    ) -> tuple[list[np.ndarray], StageTimings]:
        """Return one uint8 RGB array per image, and where the time went."""


class CaptionTokenizer:
    """Applies a checkpoint's chat template to a prompt."""

    def __init__(self, folder: Path, *, enable_thinking: bool) -> None:
        from transformers import AutoTokenizer

        self._tokenizer: Any = AutoTokenizer.from_pretrained(
            str(folder), local_files_only=True, trust_remote_code=False
        )
        self._enable_thinking = enable_thinking

    def encode(self, prompt: str) -> list[int]:
        """Return the prompt's tokens, cut to ``MAX_CAPTION_TOKENS``."""

        text = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=self._enable_thinking,
        )
        return self._tokenizer(text)["input_ids"][:MAX_CAPTION_TOKENS]

    @property
    def padding_token(self) -> int:
        """Token that fills a caption up to its bucket."""

        return int(self._tokenizer.pad_token_id)


class Flux2Pipeline:
    """FLUX.2-klein-4B, distilled to four steps without guidance."""

    default_steps = 4
    max_references = 4
    caption_taps = (9, 18, 27)
    caption_buckets = (32, 64, 128, 256, MAX_CAPTION_TOKENS)
    normalization_eps = 1e-4

    def __init__(
        self,
        tokenizer: CaptionTokenizer,
        text_encoder: TextEncoder,
        transformer: flux2.Flux2Transformer,
        autoencoder: Autoencoder,
    ) -> None:
        self._tokenizer = tokenizer
        self._text_encoder = text_encoder
        self._transformer = transformer
        self._autoencoder = autoencoder

    @classmethod
    def load(cls, checkpoint: Path, dtype: mx.Dtype = mx.bfloat16) -> Flux2Pipeline:
        """Load every component of a checkpoint folder.

        Args:
            checkpoint: Folder with one subfolder per component.
            dtype: Type to compute in. float32 is for comparing with a reference.
        """

        return cls(
            CaptionTokenizer(checkpoint / "tokenizer", enable_thinking=False),
            load_text_encoder(
                checkpoint / "text_encoder", max(cls.caption_taps), dtype
            ),
            flux2.load_flux2_transformer(checkpoint / "transformer", dtype),
            load_autoencoder(
                checkpoint / "vae", 32, projects_latents=True, encodes=True, dtype=dtype
            ),
        )

    def generate(
        self, job: ImageJob, should_cancel: Callable[[], bool]
    ) -> tuple[list[np.ndarray], StageTimings]:
        """Return one uint8 RGB array per image, and where the time went."""

        timings = StageTimings()
        with timings.measure("text_encode"):
            caption = self.encode_caption(job.prompt)
            references = self.encode_references(job.references)
        images = []
        for index in range(job.count):
            numbered = replace(job, seed=job.seed + index)
            with timings.measure("denoise"):
                latents = self.denoise(numbered, caption, references, should_cancel)
            with timings.measure("decode"):
                images.append(to_pixels(self.decode(latents, job.grid)))
        return images, timings

    def encode_caption(self, prompt: str) -> mx.array:
        """Return text features padded to the smallest bucket that fits."""

        tokens = self._tokenizer.encode(prompt)
        length = next(size for size in self.caption_buckets if size >= len(tokens))
        padding = [self._tokenizer.padding_token] * (length - len(tokens))
        caption = self._text_encoder(
            mx.array([tokens + padding]), len(tokens), self.caption_taps
        )
        mx.eval(caption)
        return caption

    def encode_references(self, images: Sequence[np.ndarray]) -> mx.array | None:
        """Return the packed latents of all reference images."""

        if not images:
            return None
        packed = []
        for image in images:
            latents = self._autoencoder.encode(
                from_pixels(image).astype(self._transformer.dtype)
            )
            mean, deviation = self._latent_statistics()
            packed.append((_pack(latents) - mean) / deviation)
            mx.eval(packed)
        return mx.concatenate(packed, axis=1)

    def denoise(
        self,
        job: ImageJob,
        caption: mx.array,
        references: mx.array | None,
        should_cancel: Callable[[], bool],
    ) -> mx.array:
        """Return the packed latents of one image."""

        rows, columns = job.grid
        tokens = rows * columns
        noise = mx.random.normal(
            (1, flux2.LATENT_CHANNELS, rows, columns), key=mx.random.key(job.seed)
        )
        latents = (
            noise.reshape(1, -1, tokens).swapaxes(1, 2).astype(self._transformer.dtype)
        )
        rotary = flux2.rotary_positions(caption.shape[1], job.grid, len(job.references))
        sigmas = resolution_shifted_sigmas(job.steps, tokens)
        for sigma, following in pairwise(sigmas):
            if should_cancel():
                raise ImageCancelled
            image = latents
            if references is not None:
                image = mx.concatenate([latents, references], axis=1)
            flow = self._transformer(
                image, caption, self._transformer.condition(sigma), rotary
            )[:, :tokens]
            latents = latents + mx.array(following - sigma, latents.dtype) * flow
            mx.eval(latents)
        return latents

    def decode(self, latents: mx.array, grid: tuple[int, int]) -> mx.array:
        """Return the image of one set of packed latents."""

        mean, deviation = self._latent_statistics()
        return self._autoencoder.decode(_unpack(latents * deviation + mean, grid))

    def _latent_statistics(self) -> tuple[mx.array, mx.array]:
        statistics = self._autoencoder.bn
        return (
            statistics.running_mean,
            mx.sqrt(statistics.running_var + self.normalization_eps),
        )


class ZImagePipeline:
    """Z-Image-Turbo, distilled to eight steps without guidance."""

    default_steps = 8
    max_references = 0
    caption_layers = 35
    sigma_shift = 3.0
    latent_scale = 0.3611
    latent_shift = 0.1159

    def __init__(
        self,
        tokenizer: CaptionTokenizer,
        text_encoder: TextEncoder,
        transformer: z_image.ZImageTransformer,
        autoencoder: Autoencoder,
    ) -> None:
        self._tokenizer = tokenizer
        self._text_encoder = text_encoder
        self._transformer = transformer
        self._autoencoder = autoencoder

    @classmethod
    def load(cls, checkpoint: Path, dtype: mx.Dtype = mx.bfloat16) -> ZImagePipeline:
        """Load every component of a checkpoint folder.

        Args:
            checkpoint: Folder with one subfolder per component.
            dtype: Type to compute in. float32 is for comparing with a reference.
        """

        return cls(
            CaptionTokenizer(checkpoint / "tokenizer", enable_thinking=True),
            load_text_encoder(checkpoint / "text_encoder", cls.caption_layers, dtype),
            z_image.load_z_image_transformer(checkpoint / "transformer", dtype),
            load_autoencoder(
                checkpoint / "vae",
                16,
                projects_latents=False,
                encodes=False,
                dtype=dtype,
            ),
        )

    def generate(
        self, job: ImageJob, should_cancel: Callable[[], bool]
    ) -> tuple[list[np.ndarray], StageTimings]:
        """Return one uint8 RGB array per image, and where the time went."""

        timings = StageTimings()
        with timings.measure("text_encode"):
            caption = self.encode_caption(job.prompt)
        images = []
        for index in range(job.count):
            numbered = replace(job, seed=job.seed + index)
            with timings.measure("denoise"):
                latents = self.denoise(numbered, caption, should_cancel)
            with timings.measure("decode"):
                images.append(to_pixels(self.decode(latents)))
        return images, timings

    def encode_caption(self, prompt: str) -> mx.array:
        """Return refined caption tokens."""

        tokens = self._tokenizer.encode(prompt)
        features = self._text_encoder(
            mx.array([tokens]), len(tokens), (self.caption_layers,)
        )
        caption = self._transformer.refine_caption(features)
        mx.eval(caption)
        return caption

    def denoise(
        self,
        job: ImageJob,
        caption: mx.array,
        should_cancel: Callable[[], bool],
    ) -> mx.array:
        """Return the ``(1, rows, columns, 16)`` latents of one image."""

        rows, columns = job.grid
        noise = mx.random.normal(
            (1, 16, PATCH * rows, PATCH * columns), key=mx.random.key(job.seed)
        )
        latents = _patch(noise.transpose(0, 2, 3, 1))
        rotary = z_image.rotary_positions(caption.shape[1], job.grid)
        sigmas = static_shifted_sigmas(job.steps, self.sigma_shift)
        for sigma, following in pairwise(sigmas):
            if should_cancel():
                raise ImageCancelled
            flow = self._transformer(
                latents.astype(self._transformer.dtype),
                caption,
                self._transformer.embed_timestep(sigma),
                rotary,
            )
            latents = latents + (sigma - following) * flow
            mx.eval(latents)
        return _unpatch(latents, job.grid)

    def decode(self, latents: mx.array) -> mx.array:
        """Return the image of one set of latents."""

        latents = latents / self.latent_scale + self.latent_shift
        return self._autoencoder.decode(latents.astype(self._transformer.dtype))


def _pack(latents: mx.array) -> mx.array:
    """Turn ``(1, rows, columns, channels)`` into tokens of 2x2 patches.

    A token lists the four pixels of its first channel, then of the second.
    """

    batch, rows, columns, channels = latents.shape
    return (
        latents.reshape(batch, rows // PATCH, PATCH, columns // PATCH, PATCH, channels)
        .transpose(0, 1, 3, 5, 2, 4)
        .reshape(batch, -1, channels * PATCH * PATCH)
    )


def _unpack(tokens: mx.array, grid: tuple[int, int]) -> mx.array:
    batch, _, width = tokens.shape
    rows, columns = grid
    channels = width // (PATCH * PATCH)
    return (
        tokens.reshape(batch, rows, columns, channels, PATCH, PATCH)
        .transpose(0, 1, 4, 2, 5, 3)
        .reshape(batch, rows * PATCH, columns * PATCH, channels)
    )


def _patch(latents: mx.array) -> mx.array:
    """Turn latents into tokens of 2x2 patches that list whole pixels."""

    batch, rows, columns, channels = latents.shape
    return (
        latents.reshape(batch, rows // PATCH, PATCH, columns // PATCH, PATCH, channels)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(batch, -1, channels * PATCH * PATCH)
    )


def _unpatch(tokens: mx.array, grid: tuple[int, int]) -> mx.array:
    batch, _, width = tokens.shape
    rows, columns = grid
    channels = width // (PATCH * PATCH)
    return (
        tokens.reshape(batch, rows, columns, PATCH, PATCH, channels)
        .transpose(0, 1, 3, 2, 4, 5)
        .reshape(batch, rows * PATCH, columns * PATCH, channels)
    )


def from_pixels(image: np.ndarray) -> mx.array:
    """Return a uint8 RGB image as a ``[-1, 1]`` batch of one."""

    return (mx.array(image).astype(mx.float32) / 127.5 - 1.0)[None]


def to_pixels(image: mx.array) -> np.ndarray:
    """Return a decoded batch of one as a uint8 RGB array."""

    scaled = mx.clip(image[0].astype(mx.float32) / 2 + 0.5, 0, 1) * 255
    return np.array(mx.round(scaled).astype(mx.uint8))
