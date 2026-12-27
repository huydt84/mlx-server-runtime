"""Text-to-image and image-editing pipelines."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar, Protocol

import mlx.core as mx
import numpy as np

from . import flux2, z_image
from .autoencoder import SPATIAL_SCALE, Autoencoder, load_autoencoder
from .flow import resolution_shifted_sigmas, static_shifted_sigmas
from .residency import CaptionCache, Component, fits_resident
from .step_cache import create_step_cache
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


class _StagedPipeline[Transformer]:
    """Runs the stages of a request and loads the network each one needs."""

    def __init__(
        self,
        tokenizer: CaptionTokenizer,
        text_encoder: Component[TextEncoder],
        transformer: Component[Transformer],
        autoencoder: Component[Autoencoder],
        dtype: mx.Dtype,
        step_cache: str = "none",
    ) -> None:
        self._tokenizer = tokenizer
        self._text_encoder = text_encoder
        self._transformer = transformer
        self._autoencoder = autoencoder
        self._dtype = dtype
        self._step_cache = step_cache
        self._captions = CaptionCache()

    def generate(
        self, job: ImageJob, should_cancel: Callable[[], bool]
    ) -> tuple[list[np.ndarray], StageTimings]:
        """Return one uint8 RGB array per image, and where the time went."""

        timings = StageTimings()
        with timings.measure("text_encode"):
            caption = self._encode_caption(job.prompt)
            references = self._encode_references(job.references)

        def denoise(transformer: Transformer) -> list[mx.array]:
            return [
                self._denoise(
                    transformer,
                    replace(job, seed=job.seed + index),
                    caption,
                    references,
                    should_cancel,
                )
                for index in range(job.count)
            ]

        with timings.measure("denoise"):
            latents = self._transformer.run(denoise)

        def decode(autoencoder: Autoencoder) -> list[np.ndarray]:
            return [
                to_pixels(self._decode(autoencoder, image, job.grid))
                for image in latents
            ]

        with timings.measure("decode"):
            images = self._autoencoder.run(decode)
        return images, timings

    def _encode_caption(self, prompt: str) -> mx.array:
        tokens = tuple(self._tokenizer.encode(prompt))
        caption = self._captions.get(tokens)
        if caption is None:
            caption = self._text_encoder.run(
                lambda encoder: self._read_caption(encoder, list(tokens))
            )
            self._captions.put(tokens, caption)
        return caption

    def _read_caption(self, encoder: TextEncoder, tokens: list[int]) -> mx.array:
        raise NotImplementedError

    def _encode_references(self, images: Sequence[np.ndarray]) -> mx.array | None:
        raise NotImplementedError

    def _denoise(
        self,
        transformer: Transformer,
        job: ImageJob,
        caption: mx.array,
        references: mx.array | None,
        should_cancel: Callable[[], bool],
    ) -> mx.array:
        raise NotImplementedError

    def _decode(
        self, autoencoder: Autoencoder, latents: mx.array, grid: tuple[int, int]
    ) -> mx.array:
        raise NotImplementedError


class Flux2Pipeline(_StagedPipeline[flux2.Flux2Transformer]):
    """FLUX.2-klein-4B, distilled to four steps without guidance."""

    default_steps = 4
    max_references = 4
    caption_taps = (9, 18, 27)
    caption_buckets = (32, 64, 128, 256, MAX_CAPTION_TOKENS)
    normalization_eps = 1e-4

    @classmethod
    def load(
        cls,
        checkpoint: Path,
        *,
        budget_bytes: int | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        step_cache: str = "none",
    ) -> Flux2Pipeline:
        """Prepare a checkpoint folder; networks are loaded on first use.

        Args:
            checkpoint: Folder with one subfolder per component.
            budget_bytes: Memory the model may use, or ``None`` for no limit.
            dtype: Type to compute in. float32 is for comparing with a reference.
            step_cache: One of ``step_cache.STEP_CACHES``.
        """

        resident = fits_resident(checkpoint, budget_bytes)
        layers = max(cls.caption_taps)
        return cls(
            CaptionTokenizer(checkpoint / "tokenizer", enable_thinking=False),
            Component(
                lambda: load_text_encoder(checkpoint / "text_encoder", layers, dtype),
                resident=resident,
            ),
            Component(
                lambda: flux2.load_flux2_transformer(checkpoint / "transformer", dtype),
                resident=resident,
            ),
            Component(
                lambda: load_autoencoder(
                    checkpoint / "vae",
                    32,
                    projects_latents=True,
                    encodes=True,
                    dtype=dtype,
                ),
                resident=resident,
            ),
            dtype,
            step_cache,
        )

    def _read_caption(self, encoder: TextEncoder, tokens: list[int]) -> mx.array:
        """Return text features padded to the smallest bucket that fits."""

        length = next(size for size in self.caption_buckets if size >= len(tokens))
        padding = [self._tokenizer.padding_token] * (length - len(tokens))
        caption = encoder(mx.array([tokens + padding]), len(tokens), self.caption_taps)
        mx.eval(caption)
        return caption

    def _encode_references(self, images: Sequence[np.ndarray]) -> mx.array | None:
        """Return the packed latents of all reference images."""

        if not images:
            return None

        def encode(autoencoder: Autoencoder) -> mx.array:
            mean, deviation = self._latent_statistics(autoencoder)
            packed = []
            for image in images:
                latents = autoencoder.encode(from_pixels(image).astype(self._dtype))
                packed.append((_pack(latents) - mean) / deviation)
                mx.eval(packed)
            joined = mx.concatenate(packed, axis=1)
            mx.eval(joined)
            return joined

        return self._autoencoder.run(encode)

    def _denoise(
        self,
        transformer: flux2.Flux2Transformer,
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
        latents = noise.reshape(1, -1, tokens).swapaxes(1, 2).astype(self._dtype)
        rotary = flux2.rotary_positions(caption.shape[1], job.grid, len(job.references))
        sigmas = resolution_shifted_sigmas(job.steps, tokens)
        cache = create_step_cache(self._step_cache)
        for sigma, following in pairwise(sigmas):
            if should_cancel():
                raise ImageCancelled
            image = latents
            if references is not None:
                image = mx.concatenate([latents, references], axis=1)
            condition = transformer.condition(sigma)
            flow = cache.flow(
                sigma,
                last=following == sigmas[-1],
                signal=partial(transformer.first_block_input, image, condition),
                compute=partial(transformer, image, caption, condition, rotary),
            )
            step = mx.array(following - sigma, latents.dtype)
            latents = latents + step * flow[:, :tokens]
            mx.eval(latents)
        return latents

    def _decode(
        self, autoencoder: Autoencoder, latents: mx.array, grid: tuple[int, int]
    ) -> mx.array:
        """Return the image of one set of packed latents."""

        mean, deviation = self._latent_statistics(autoencoder)
        return autoencoder.decode(_unpack(latents * deviation + mean, grid))

    def _latent_statistics(self, autoencoder: Autoencoder) -> tuple[mx.array, mx.array]:
        statistics = autoencoder.bn
        return (
            statistics.running_mean,
            mx.sqrt(statistics.running_var + self.normalization_eps),
        )


class ZImagePipeline(_StagedPipeline[z_image.ZImageTransformer]):
    """Z-Image-Turbo, distilled to eight steps without guidance."""

    default_steps = 8
    max_references = 0
    caption_layers = 35
    sigma_shift = 3.0
    latent_scale = 0.3611
    latent_shift = 0.1159

    @classmethod
    def load(
        cls,
        checkpoint: Path,
        *,
        budget_bytes: int | None = None,
        dtype: mx.Dtype = mx.bfloat16,
        step_cache: str = "none",
    ) -> ZImagePipeline:
        """Prepare a checkpoint folder; networks are loaded on first use.

        Args:
            checkpoint: Folder with one subfolder per component.
            budget_bytes: Memory the model may use, or ``None`` for no limit.
            dtype: Type to compute in. float32 is for comparing with a reference.
            step_cache: One of ``step_cache.STEP_CACHES``.
        """

        resident = fits_resident(checkpoint, budget_bytes)
        layers = cls.caption_layers
        return cls(
            CaptionTokenizer(checkpoint / "tokenizer", enable_thinking=True),
            Component(
                lambda: load_text_encoder(checkpoint / "text_encoder", layers, dtype),
                resident=resident,
            ),
            Component(
                lambda: z_image.load_z_image_transformer(
                    checkpoint / "transformer", dtype
                ),
                resident=resident,
            ),
            Component(
                lambda: load_autoencoder(
                    checkpoint / "vae",
                    16,
                    projects_latents=False,
                    encodes=False,
                    dtype=dtype,
                ),
                resident=resident,
            ),
            dtype,
            step_cache,
        )

    def _read_caption(self, encoder: TextEncoder, tokens: list[int]) -> mx.array:
        caption = encoder(mx.array([tokens]), len(tokens), (self.caption_layers,))
        mx.eval(caption)
        return caption

    def _encode_references(self, images: Sequence[np.ndarray]) -> None:
        if images:
            raise ValueError("Z-Image does not edit images")

    def _denoise(
        self,
        transformer: z_image.ZImageTransformer,
        job: ImageJob,
        caption: mx.array,
        references: mx.array | None,
        should_cancel: Callable[[], bool],
    ) -> mx.array:
        """Return the patched latents of one image."""

        rows, columns = job.grid
        noise = mx.random.normal(
            (1, 16, PATCH * rows, PATCH * columns), key=mx.random.key(job.seed)
        )
        latents = _patch(noise.transpose(0, 2, 3, 1))
        refined = transformer.refine_caption(caption)
        rotary = z_image.rotary_positions(refined.shape[1], job.grid)
        sigmas = static_shifted_sigmas(job.steps, self.sigma_shift)
        cache = create_step_cache(self._step_cache)
        for sigma, following in pairwise(sigmas):
            if should_cancel():
                raise ImageCancelled
            patches = latents.astype(self._dtype)
            embedding = transformer.embed_timestep(sigma)
            flow = cache.flow(
                sigma,
                last=following == sigmas[-1],
                signal=partial(transformer.first_block_input, patches, embedding),
                compute=partial(transformer, patches, refined, embedding, rotary),
            )
            latents = latents + (sigma - following) * flow
            mx.eval(latents, refined)
        return latents

    def _decode(
        self, autoencoder: Autoencoder, latents: mx.array, grid: tuple[int, int]
    ) -> mx.array:
        """Return the image of one set of latents."""

        scaled = _unpatch(latents, grid) / self.latent_scale + self.latent_shift
        return autoencoder.decode(scaled.astype(self._dtype))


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
