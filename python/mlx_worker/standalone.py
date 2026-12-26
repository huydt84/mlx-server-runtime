"""Startup reporting shared by workers whose only model is not a chat model."""

from __future__ import annotations

import socket
import time

from .config import WorkerConfig
from .ipc import (
    ModelError,
    ModelKind,
    ModelLoadProgress,
    ModelState,
    ModelStatus,
    WorkerError,
    encode_bootstrap_message,
)


def reject_companion_models(config: WorkerConfig, kind: ModelKind) -> None:
    """Raise when settings add a second model to a standalone instance."""

    for name in ("vlm_model", "transcription_model", "drafter"):
        if getattr(config, name, None):
            raise RuntimeError(
                f"{config.model} is a {kind} model and is served alone; "
                f"remove the {name} setting"
            )


class StatusReporter:
    """Reports the load progress and outcome of a worker's only model."""

    def __init__(self, client: socket.socket, model: str, kind: ModelKind) -> None:
        self._client = client
        self._model = model
        self._kind = kind
        self._started = _now()

    def send(self, state: ModelState) -> None:
        """Report a loading state."""

        self._send(state, progress=ModelLoadProgress(current_phase=state))

    def send_ready(self, warmup_latency_ms: int) -> None:
        """Report that the model serves requests."""

        self._send("ready", ready=True, warmup_latency_ms=warmup_latency_ms)

    def send_failure(self, message: str) -> None:
        """Report that the model cannot be served, and why."""

        error = ModelError(code="MODEL_LOAD_FAILED", message=message, at=_now())
        self._send("failed", error=error)
        self._client.sendall(
            encode_bootstrap_message(WorkerError(message, error=error))
        )

    def _send(
        self,
        state: ModelState,
        *,
        ready: bool = False,
        progress: ModelLoadProgress | None = None,
        warmup_latency_ms: int | None = None,
        error: ModelError | None = None,
    ) -> None:
        now = _now()
        self._client.sendall(
            encode_bootstrap_message(
                ModelStatus(
                    model=self._model,
                    revision=self._model,
                    state=state,
                    ready=ready,
                    servable=ready,
                    progress=progress,
                    device="mps" if ready else None,
                    dtype=None,
                    loaded_at=now if ready else None,
                    started_loading_at=self._started,
                    last_transition_at=now,
                    last_error=error,
                    warmup_passed=ready,
                    last_warmup_at=now if ready else None,
                    last_warmup_latency_ms=warmup_latency_ms,
                    kind=self._kind,
                )
            )
        )


def _now() -> int:
    return int(time.time())
