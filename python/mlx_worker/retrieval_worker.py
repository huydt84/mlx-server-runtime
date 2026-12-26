"""Worker loop of an instance whose only model embeds or ranks texts."""

from __future__ import annotations

import socket
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .command_stream import read_command_line
from .config import WorkerConfig
from .ipc import (
    BenchmarkResetRequest,
    BenchmarkResetState,
    CancelRequest,
    ModelKind,
    WorkerCommandError,
    WorkerReady,
    decode_command,
    encode_bootstrap_message,
    encode_event,
)
from .retrieval.packed_forward import PackedText
from .retrieval.tasks import RetrievalInputError, RetrievalTask, Timings
from .standalone import StatusReporter, reject_companion_models

TOKENS_PER_STEP = 4096
"""Most tokens run together, unless a single text is longer."""


@dataclass(eq=False)
class _Job:
    request: Any
    texts: list[PackedText]
    tokenize_ms: int
    started: float = field(default_factory=time.perf_counter)
    results: list[Any] = field(default_factory=list)

    @property
    def is_done(self) -> bool:
        return len(self.results) == len(self.texts)


def run_retrieval_worker(
    client: socket.socket,
    config: WorkerConfig,
    kind: ModelKind,
    *,
    task_factory: Callable[[str, ModelKind], RetrievalTask] | None = None,
) -> int:
    """Load one retrieval model, report readiness, and serve its requests.

    Args:
        client: Connected gateway socket.
        config: Worker configuration.
        kind: ``"embedding"`` or ``"rerank"``.
        task_factory: Builds the task from a model reference and its kind.

    Returns:
        The process exit status.
    """

    status = StatusReporter(client, config.model, kind)
    try:
        reject_companion_models(config, kind)
        status.send("loading_weights")
        _limit_mlx_cache(getattr(config, "native_mlx_cache_limit_bytes", None))
        started = time.perf_counter()
        task = (task_factory or _load_task)(config.model, kind)
        status.send("warming_up")
        task.run(task.prepare(task.warmup_request()))
        status.send_ready(_elapsed_ms(started))
    except Exception as exc:
        status.send_failure(str(exc))
        return 1

    client.sendall(encode_bootstrap_message(WorkerReady()))
    RetrievalLoop(client, task).serve()
    return 0


def _load_task(model_ref: str, kind: ModelKind) -> RetrievalTask:
    from .retrieval.checkpoint import load_retrieval_checkpoint
    from .retrieval.tasks import EmbeddingTask, RerankTask

    checkpoint = load_retrieval_checkpoint(model_ref)
    return (EmbeddingTask if kind == "embedding" else RerankTask)(checkpoint)


def _limit_mlx_cache(limit_bytes: int | None) -> None:
    if limit_bytes is None:
        return
    import mlx.core as mx

    mx.set_cache_limit(limit_bytes)


class RetrievalLoop:
    """Runs one step at a time and reads commands between steps.

    A step holds texts of every waiting request that fits, so a small request
    does not wait for a large one to finish. A cancelled request stops after
    the step it is in.
    """

    def __init__(self, client: socket.socket, task: RetrievalTask) -> None:
        self._client = client
        self._task = task
        self._read_buffer = bytearray()
        self._jobs: list[_Job] = []

    def serve(self) -> None:
        """Serve requests until the gateway closes the socket."""

        while self._read_commands():
            if self._jobs:
                self._step()

    def _read_commands(self) -> bool:
        block = not self._jobs
        while True:
            line = read_command_line(self._client, self._read_buffer, block=block)
            if line is None:
                return True
            if not line:
                return False
            self._handle(line)
            block = False

    def _handle(self, line: bytes) -> None:
        try:
            command = decode_command(line)
        except (KeyError, TypeError, ValueError) as exc:
            self._fail(
                "unknown",
                f"undecodable worker command ({type(exc).__name__})",
                code="INVALID_REQUEST",
            )
            return
        if isinstance(command, CancelRequest):
            self._cancel(command.request_id)
        elif isinstance(command, BenchmarkResetRequest):
            self._send(
                BenchmarkResetState(
                    request_id=command.request_id,
                    scheduler_idle=not self._jobs,
                    cache_state={},
                )
            )
        elif self._task.accepts(command):
            self._start(command)
        else:
            self._fail(
                getattr(command, "request_id", "unknown"),
                f"this worker serves only {self._task.kind} requests",
                code="INVALID_REQUEST",
            )

    def _start(self, request: Any) -> None:
        started = time.perf_counter()
        try:
            texts = self._task.prepare(request)
        except RetrievalInputError as exc:
            self._fail(request.request_id, str(exc), code="INVALID_REQUEST")
        except Exception as exc:
            self._fail(
                request.request_id, f"tokenization failed ({type(exc).__name__})"
            )
        else:
            self._jobs.append(_Job(request, texts, _elapsed_ms(started)))

    def _cancel(self, request_id: str) -> None:
        for job in self._jobs:
            if job.request.request_id == request_id:
                self._jobs.remove(job)
                self._fail(request_id, "request was cancelled")
                return

    def _step(self) -> None:
        shares = _share_step(self._jobs)
        self._jobs.append(self._jobs.pop(0))
        self._run(shares)

    def _run(self, shares: list[tuple[_Job, list[PackedText]]]) -> None:
        """Run texts of several requests; a failure ends only its own request."""

        try:
            results = self._task.run([text for _, texts in shares for text in texts])
        except Exception as exc:
            if len(shares) == 1:
                self._end_failed(shares[0][0], exc)
                return
            for share in shares:
                self._run([share])
            return
        first = 0
        for job, texts in shares:
            job.results += results[first : first + len(texts)]
            first += len(texts)
            if job.is_done:
                self._finish(job)

    def _finish(self, job: _Job) -> None:
        try:
            response = self._task.respond(
                job.request,
                job.results,
                sum(text.total_tokens for text in job.texts),
                Timings(job.tokenize_ms, _elapsed_ms(job.started)),
            )
        except Exception as exc:
            self._end_failed(job, exc)
            return
        self._jobs.remove(job)
        self._send(response)

    def _end_failed(self, job: _Job, error: Exception) -> None:
        self._jobs.remove(job)
        self._fail(
            job.request.request_id,
            f"{self._task.kind} failed ({type(error).__name__})",
        )

    def _fail(
        self, request_id: str, message: str, *, code: str = "WORKER_ERROR"
    ) -> None:
        self._send(
            WorkerCommandError(code=code, request_id=request_id, message=message)
        )

    def _send(self, event: Any) -> None:
        self._client.sendall(encode_event(event))


def _share_step(jobs: list[_Job]) -> list[tuple[_Job, list[PackedText]]]:
    """Choose the texts of the next step, one per request in turn.

    The first request always gets a text in, whatever its length.
    """

    shares: dict[_Job, list[PackedText]] = {}
    free = TOKENS_PER_STEP
    waiting = list(jobs)
    while waiting:
        for job in list(waiting):
            position = len(job.results) + len(shares.get(job, ()))
            if position == len(job.texts):
                waiting.remove(job)
                continue
            text = job.texts[position]
            cost = len(text.tokens) if job in shares else text.total_tokens
            if shares and cost > free:
                waiting.remove(job)
                continue
            shares.setdefault(job, []).append(text)
            free -= cost
    return list(shares.items())


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)
