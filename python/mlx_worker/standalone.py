"""Startup and request loop shared by workers whose only model is not a chat model."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable

from .command_stream import (
    drain_commands,
    is_cancelled_while_queued,
    make_should_cancel,
    read_command_line,
)
from .config import WorkerConfig
from .ipc import (
    BenchmarkResetRequest,
    BenchmarkResetState,
    CancelRequest,
    ModelError,
    ModelKind,
    ModelLoadProgress,
    ModelState,
    ModelStatus,
    WorkerCommandError,
    WorkerError,
    decode_command,
    encode_bootstrap_message,
    encode_event,
)

ShouldCancel = Callable[[], bool]
CommandHandler = Callable[[object, ShouldCancel], object]
"""Serves one decoded command and returns the event that answers it."""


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


def serve_requests(
    client: socket.socket,
    handler: CommandHandler,
    kind: ModelKind,
    *,
    on_reset: Callable[[], None] | None = None,
) -> None:
    """Serve one request at a time until the gateway closes the socket."""

    read_buffer = bytearray()
    pending_lines: list[bytes] = []
    while True:
        if pending_lines:
            raw_line = pending_lines.pop(0)
        else:
            raw_line = read_command_line(client, read_buffer, block=True)
        if not raw_line:
            return
        try:
            command = decode_command(raw_line)
        except (KeyError, TypeError, ValueError) as exc:
            event = WorkerCommandError(
                code="INVALID_REQUEST",
                request_id="unknown",
                message=f"undecodable worker command ({type(exc).__name__})",
            )
        else:
            if isinstance(command, CancelRequest):
                continue
            if isinstance(command, BenchmarkResetRequest):
                if command.clear_cache and on_reset is not None:
                    on_reset()
                event: object = BenchmarkResetState(
                    request_id=command.request_id,
                    scheduler_idle=True,
                    cache_state={},
                )
                client.sendall(encode_event(event))
                continue
            drain_commands(client, read_buffer, pending_lines)
            if command is None:
                event = unsupported_command(command, kind)
            elif is_cancelled_while_queued(pending_lines, command.request_id):
                event = WorkerCommandError(
                    code="WORKER_ERROR",
                    request_id=command.request_id,
                    message="request was cancelled while queued",
                )
            else:
                event = handler(
                    command,
                    make_should_cancel(
                        client, read_buffer, pending_lines, command.request_id
                    ),
                )
        client.sendall(encode_event(event))


def unsupported_command(command: object, kind: ModelKind) -> WorkerCommandError:
    """Return the error for a command another kind of model serves."""

    return WorkerCommandError(
        code="INVALID_REQUEST",
        request_id=getattr(command, "request_id", "unknown"),
        message=f"this worker serves only {kind} requests",
    )


def require_success(event: object) -> None:
    """Raise when a warm-up request failed."""

    if isinstance(event, WorkerCommandError):
        raise RuntimeError(f"warmup failed: {event.message}")


def _now() -> int:
    return int(time.time())
