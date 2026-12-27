"""Worker loop of an instance whose only model generates images."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable

from .config import WorkerConfig
from .images.pipeline import ImagePipeline
from .ipc import (
    ImageRequest,
    ImageResponse,
    ModelKind,
    WorkerCommandError,
    WorkerReady,
    encode_bootstrap_message,
)
from .standalone import (
    ShouldCancel,
    StatusReporter,
    reject_companion_models,
    require_success,
    serve_requests,
    unsupported_command,
)

KIND: ModelKind = "image-generation"
WARMUP_SIDE = 256


def run_image_worker(
    client: socket.socket,
    config: WorkerConfig,
    *,
    pipeline_factory: Callable[[str], ImagePipeline] | None = None,
) -> int:
    """Load one image model, report readiness, and serve its requests.

    Args:
        client: Connected gateway socket.
        config: Worker configuration.
        pipeline_factory: Builds the pipeline from a model reference.

    Returns:
        The process exit status.
    """

    status = StatusReporter(client, config.model, KIND)
    try:
        reject_companion_models(config, KIND)
        status.send("loading_weights")
        _limit_mlx_cache(getattr(config, "native_mlx_cache_limit_bytes", None))
        started = time.perf_counter()
        pipeline = (
            pipeline_factory(config.model)
            if pipeline_factory is not None
            else load_pipeline(
                config.model, memory_budget(config), config.image_step_cache
            )
        )

        from .images.service import ImageService

        service = ImageService(config.model, pipeline)
        status.send("warming_up")
        require_success(
            service.handle(
                ImageRequest(
                    request_id="image-warmup",
                    model=config.model,
                    prompt="A grey square.",
                    width=WARMUP_SIDE,
                    height=WARMUP_SIDE,
                    steps=1,
                    seed=0,
                )
            )
        )
        status.send_ready(int((time.perf_counter() - started) * 1000))
    except Exception as exc:
        status.send_failure(str(exc))
        return 1

    def handle(
        command: object, should_cancel: ShouldCancel
    ) -> ImageResponse | WorkerCommandError:
        if not isinstance(command, ImageRequest):
            return unsupported_command(command, KIND)
        return service.handle(command, should_cancel)

    client.sendall(encode_bootstrap_message(WorkerReady()))
    serve_requests(client, handle, KIND)
    return 0


def memory_budget(config: WorkerConfig) -> int | None:
    """Return the memory the instance may use, or ``None`` when unknown."""

    from .native_mlx.memory import recommended_working_set_bytes

    working_set = recommended_working_set_bytes()
    if working_set is None:
        return None
    return int(working_set * config.memory_utilization)


def load_pipeline(
    model_ref: str, budget_bytes: int | None = None, step_cache: str = "none"
) -> ImagePipeline:
    """Load the pipeline that matches a checkpoint's architecture.

    Args:
        model_ref: Hugging Face model id or local folder.
        budget_bytes: Memory the model may use, or ``None`` for no limit.
        step_cache: One of ``step_cache.STEP_CACHES``.

    Raises:
        ValueError: If the architecture is not supported.
    """

    from .images.checkpoint import (
        TRANSFORMER_INDEX,
        read_architecture,
        resolve_checkpoint,
    )
    from .images.pipeline import Flux2Pipeline, ZImagePipeline

    folder = resolve_checkpoint(model_ref)
    architecture = read_architecture(folder / TRANSFORMER_INDEX)
    if architecture == "flux2":
        return Flux2Pipeline.load(
            folder, budget_bytes=budget_bytes, step_cache=step_cache
        )
    if architecture == "z-image":
        return ZImagePipeline.load(
            folder, budget_bytes=budget_bytes, step_cache=step_cache
        )
    raise ValueError(f"unsupported image transformer in {model_ref}")


def _limit_mlx_cache(limit_bytes: int | None) -> None:
    if limit_bytes is None:
        return
    import mlx.core as mx

    mx.set_cache_limit(limit_bytes)
