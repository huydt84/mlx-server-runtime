"""Worker loop of an instance whose only model is a JEPA world model."""

from __future__ import annotations

import base64
import io
import socket
import time
from collections.abc import Callable

from PIL import Image

from .config import WorkerConfig
from .ipc import (
    ModelKind,
    WorkerCommandError,
    WorkerReady,
    WorldEncodeRequest,
    WorldEncodeResponse,
    WorldPlanRequest,
    WorldPlanResponse,
    WorldPredictRequest,
    WorldPredictResponse,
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
from .world_model.checkpoint import resolve_checkpoint
from .world_model.service import WorldModelService
from .world_model.weights import LoadedWorldModel, load_world_model

KIND: ModelKind = "world-model"


def run_world_model_worker(
    client: socket.socket,
    config: WorkerConfig,
    *,
    model_factory: Callable[[str], LoadedWorldModel] | None = None,
) -> int:
    """Load one JEPA world model, warm it up, and serve encode/predict/plan requests.

    Args:
        client: Connected gateway Unix socket.
        config: Worker configuration.
        model_factory: Optional factory for unit tests.

    Returns:
        The process exit status.
    """

    status = StatusReporter(client, config.model, KIND)
    try:
        reject_companion_models(config, KIND)
        status.send("loading_weights")
        _limit_mlx_cache(getattr(config, "native_mlx_cache_limit_bytes", None))
        started = time.perf_counter()
        loaded = (
            model_factory(config.model)
            if model_factory is not None
            else load_world_model(resolve_checkpoint(config.model))
        )
        service = WorldModelService(config.model, loaded)
        status.send("warming_up")
        require_success(
            service.handle_encode(
                WorldEncodeRequest(
                    request_id="world-warmup",
                    model=config.model,
                    frames_base64=(_warmup_frame_base64(),),
                    pooling="mean",
                )
            )
        )
        status.send_ready(int((time.perf_counter() - started) * 1000))
    except Exception as exc:
        status.send_failure(str(exc))
        return 1

    def handle(
        command: object, should_cancel: ShouldCancel
    ) -> (
        WorldEncodeResponse
        | WorldPredictResponse
        | WorldPlanResponse
        | WorkerCommandError
    ):
        if isinstance(command, WorldEncodeRequest):
            return service.handle_encode(command, should_cancel)
        if isinstance(command, WorldPredictRequest):
            return service.handle_predict(command, should_cancel)
        if isinstance(command, WorldPlanRequest):
            return service.handle_plan(command, should_cancel)
        return unsupported_command(command, KIND)

    client.sendall(encode_bootstrap_message(WorkerReady()))
    serve_requests(client, handle, KIND, on_reset=service.reset_cache)
    return 0


def _warmup_frame_base64() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (64, 64), (128, 128, 128)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _limit_mlx_cache(limit_bytes: int | None) -> None:
    if limit_bytes is None:
        return
    import mlx.core as mx

    mx.set_cache_limit(limit_bytes)
