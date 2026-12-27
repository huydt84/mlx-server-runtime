from __future__ import annotations

import base64
import io
import weakref
from collections.abc import Callable
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mlx_worker.images import flow
from mlx_worker.images.pipeline import (
    ImageCancelled,
    ImageJob,
    StageTimings,
    _pack,
    _patch,
    _unpack,
    _unpatch,
    from_pixels,
    to_pixels,
)
from mlx_worker.images.residency import (
    WORKING_BYTES,
    CaptionCache,
    Component,
    fits_resident,
)
from mlx_worker.images.service import ImageService, edit_size
from mlx_worker.images.step_cache import create_step_cache
from mlx_worker.ipc import (
    ImageRequest,
    ImageResponse,
    WorkerCommandError,
    decode_command,
    decode_event,
    encode_event,
)

mx = pytest.importorskip("mlx.core")


class _Pipeline:
    default_steps = 4

    def __init__(self, max_references: int = 1, error: Exception | None = None) -> None:
        self.max_references = max_references
        self.error = error
        self.jobs: list[ImageJob] = []

    def generate(
        self, job: ImageJob, should_cancel: Callable[[], bool]
    ) -> tuple[list[np.ndarray], StageTimings]:
        self.jobs.append(job)
        if self.error is not None:
            raise self.error
        image = np.full((job.height, job.width, 3), 7, dtype=np.uint8)
        return [image] * job.count, StageTimings(denoise=0.25)


def _request(**changes: object) -> ImageRequest:
    fields = {"request_id": "image-1", "model": "m", "prompt": "private words"}
    return ImageRequest(**{**fields, **changes})


def _png(width: int, height: int) -> str:
    buffer = io.BytesIO()
    Image.new("RGBA", (width, height), (255, 0, 0, 255)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_images_are_png_files_of_the_requested_size() -> None:
    pipeline = _Pipeline()
    response = ImageService("m", pipeline).handle(
        _request(width=512, height=256, seed=9, count=2)
    )
    assert isinstance(response, ImageResponse)
    assert (response.width, response.height, response.seed) == (512, 256, 9)
    assert response.denoise_latency_ms == 250
    assert len(response.images_base64) == 2
    decoded = Image.open(io.BytesIO(base64.b64decode(response.images_base64[0])))
    assert decoded.size == (512, 256)
    assert pipeline.jobs[0].steps == 4


def test_a_request_without_a_seed_reports_the_one_it_used() -> None:
    pipeline = _Pipeline()
    response = ImageService("m", pipeline).handle(_request(width=256, height=256))
    assert response.seed == pipeline.jobs[0].seed


def test_an_edit_takes_its_size_from_the_reference() -> None:
    pipeline = _Pipeline()
    response = ImageService("m", pipeline).handle(
        _request(references_base64=(_png(801, 403),))
    )
    assert (response.width, response.height) == (800, 400)
    assert pipeline.jobs[0].references[0].shape == (400, 800, 3)


@pytest.mark.parametrize(
    ("size", "expected"),
    [
        ((1024, 1024), (1024, 1024)),
        ((4000, 3000), (1168, 880)),
        ((100, 100), (256, 256)),
        ((10_000, 100), (2048, 256)),
    ],
)
def test_edit_size(size: tuple[int, int], expected: tuple[int, int]) -> None:
    assert edit_size(*size) == expected


@pytest.mark.parametrize(
    ("pipeline", "changes", "code", "message"),
    [
        (_Pipeline(), {"model": "other"}, "INVALID_REQUEST", "not served"),
        (
            _Pipeline(max_references=0),
            {"references_base64": ("AAAA",)},
            "INVALID_REQUEST",
            "cannot edit",
        ),
        (
            _Pipeline(),
            {"references_base64": ("AAAA",)},
            "INVALID_REQUEST",
            "not a readable",
        ),
        (
            _Pipeline(),
            {"references_base64": ("AAAA", "AAAA")},
            "INVALID_REQUEST",
            "at most 1",
        ),
        (_Pipeline(error=ImageCancelled()), {}, "WORKER_ERROR", "cancelled"),
        (
            _Pipeline(error=RuntimeError("private words")),
            {},
            "WORKER_ERROR",
            "RuntimeError",
        ),
    ],
)
def test_failures_never_quote_the_prompt(
    pipeline: _Pipeline, changes: dict[str, object], code: str, message: str
) -> None:
    error = ImageService("m", pipeline).handle(_request(**changes))
    assert isinstance(error, WorkerCommandError)
    assert error.code == code
    assert message in error.message
    assert "private" not in error.message


def test_image_messages_round_trip() -> None:
    command = decode_command(
        b'{"type":"image","request":{"request_id":"r","model":"m","prompt":"p",'
        b'"count":1,"seed":3,"references_base64":["AA=="]}}\n'
    )
    assert command == ImageRequest(
        request_id="r", model="m", prompt="p", seed=3, references_base64=("AA==",)
    )
    assert "'p'" not in repr(command)
    event = ImageResponse("r", "m", ("AA==",), 1024, 768, 3, denoise_latency_ms=5)
    assert decode_event(encode_event(event)) == event


@pytest.mark.parametrize(("join", "split"), [(_pack, _unpack), (_patch, _unpatch)])
def test_patches_unfold_to_the_same_latents(join, split) -> None:
    latents = mx.arange(6 * 8 * 3).reshape(1, 6, 8, 3)
    tokens = join(latents)
    assert tokens.shape == (1, 12, 12)
    assert mx.array_equal(split(tokens, (3, 4)), latents)


def test_the_two_patch_orders_differ_in_what_comes_first() -> None:
    latents = mx.arange(2 * 2 * 3).reshape(1, 2, 2, 3)
    assert _pack(latents)[0, 0, :4].tolist() == [0, 3, 6, 9]
    assert _patch(latents)[0, 0, :4].tolist() == [0, 1, 2, 3]


def test_pixels_survive_the_model_range() -> None:
    image = np.arange(0, 192, dtype=np.uint8).reshape(8, 8, 3)
    difference = to_pixels(from_pixels(image)).astype(int) - image
    assert np.abs(difference).max() <= 1


@pytest.mark.parametrize(
    "sigmas",
    [flow.resolution_shifted_sigmas(4, 4096), flow.static_shifted_sigmas(8, 3.0)],
)
def test_noise_levels_fall_from_one_to_zero(sigmas) -> None:
    assert sigmas[0] == pytest.approx(1.0)
    assert sigmas[-1] == 0.0
    assert all(high > low for high, low in pairwise(sigmas))


@pytest.mark.parametrize(("resident", "loads"), [(True, 1), (False, 3)])
def test_a_component_that_does_not_fit_is_loaded_for_every_use(
    resident: bool, loads: int
) -> None:
    loaded: list[object] = []

    def load() -> list[object]:
        loaded.append(None)
        return loaded

    component = Component(load, resident=resident)
    for _ in range(3):
        assert component.run(lambda model: model is loaded)
    assert len(loaded) == loads


def test_an_evicted_component_is_unreachable_after_its_stage() -> None:
    class Network:
        pass

    alive = []
    component = Component(Network, resident=False)
    component.run(lambda model: alive.append(weakref.ref(model)))
    assert alive[0]() is None


def test_components_stay_loaded_only_within_the_budget(tmp_path: Path) -> None:
    for name in ("text_encoder", "transformer", "vae"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "0.safetensors").write_bytes(b"0" * 100)
    needed = 300 + WORKING_BYTES
    assert fits_resident(tmp_path, None)
    assert fits_resident(tmp_path, needed)
    assert not fits_resident(tmp_path, needed - 1)


def test_the_caption_cache_drops_the_least_recently_used_prompt() -> None:
    cache = CaptionCache(capacity=2)
    cache.put((1,), mx.array(1))
    cache.put((2,), mx.array(2))
    assert cache.get((1,)).item() == 1
    cache.put((3,), mx.array(3))
    assert cache.get((2,)) is None
    assert cache.get((1,)).item() == 1
    assert cache.get((3,)).item() == 3


def _denoise_with(name: str, sigmas: list[float], drift: float) -> tuple[list, list]:
    cache = create_step_cache(name)
    computed: list[float] = []
    flows = []
    for index, sigma in enumerate(sigmas):

        def compute(sigma: float = sigma) -> mx.array:
            computed.append(sigma)
            return mx.array([3.0 * sigma + 1.0])

        flows.append(
            cache.flow(
                sigma,
                last=index == len(sigmas) - 1,
                signal=lambda index=index: mx.array([1.0 + drift * index]),
                compute=compute,
            ).item()
        )
    return computed, flows


def test_no_step_cache_runs_every_step() -> None:
    sigmas = [1.0, 0.8, 0.5, 0.1]
    assert _denoise_with("none", sigmas, 0.0)[0] == sigmas


def test_taylorseer_extrapolates_along_the_noise_level() -> None:
    sigmas = [1.0, 0.9, 0.7, 0.6, 0.3, 0.1]
    computed, flows = _denoise_with("taylorseer", sigmas, 0.0)
    assert computed == [1.0, 0.9, 0.6, 0.1]
    assert flows == pytest.approx([3.0 * sigma + 1.0 for sigma in sigmas], abs=1e-5)


def test_teacache_reuses_the_flow_until_the_input_has_drifted() -> None:
    sigmas = [1.0, 0.9, 0.8, 0.7, 0.6]
    assert _denoise_with("teacache", sigmas, 0.0)[0] == [1.0, 0.6]
    assert _denoise_with("teacache", sigmas, 0.11)[0] == [1.0, 0.8, 0.6]
    assert _denoise_with("teacache", sigmas, 0.5)[0] == sigmas


def test_teacache_handles_zero_signal_without_nan_skip() -> None:
    cache = create_step_cache("teacache")
    computed: list[float] = []
    signals = [mx.zeros((4,)), mx.zeros((4,)), mx.ones((4,)), mx.ones((4,))]
    sigmas = [1.0, 0.8, 0.5, 0.1]
    for index, (sigma, sig) in enumerate(zip(sigmas, signals, strict=True)):

        def compute(sigma: float = sigma) -> mx.array:
            computed.append(sigma)
            return mx.array([sigma])

        cache.flow(
            sigma,
            last=index == len(sigmas) - 1,
            signal=lambda sig=sig: sig,
            compute=compute,
        )

    assert computed == [1.0, 0.5, 0.1]
