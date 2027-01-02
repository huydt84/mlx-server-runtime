"""Asynchronous HTTP load generation for declarative benchmark workloads."""

from __future__ import annotations

import asyncio
import hashlib
import json
import ssl
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import suppress
from functools import partial
from typing import Any
from urllib.parse import urlsplit

from mlx_benchmark.images import IMAGES, ImageBody, output_summary, request_body
from mlx_benchmark.prompts import Prompt, prompt_messages
from mlx_benchmark.retrieval import (
    RETRIEVAL_ENDPOINTS,
    output_values,
    request_payload,
)
from mlx_benchmark.speech import word_errors
from mlx_benchmark.world_model import WORLD, WorldBody
from mlx_benchmark.world_model import output_summary as world_output_summary
from mlx_benchmark.world_model import request_body as world_request_body

_MULTIPART_BOUNDARY = "----mlx-air-benchmark-audio"


class LoadGenerationError(RuntimeError):
    """An HTTP protocol or load-generation failure."""


class _HttpConnection:
    def __init__(self, host: str, port: int, use_tls: bool) -> None:
        self.host = host
        self.port = port
        self.use_tls = use_tls
        self.reader: asyncio.StreamReader | None = None
        self.writer: asyncio.StreamWriter | None = None

    async def close(self) -> None:
        if self.writer is not None:
            self.writer.close()
            try:
                await self.writer.wait_closed()
            except (ConnectionError, OSError):
                pass
        self.reader = None
        self.writer = None

    async def post_json(
        self, path: str, payload: dict[str, Any], streaming: bool
    ) -> tuple[dict[str, Any], bool]:
        body = json.dumps(payload, separators=(",", ":")).encode()
        accept = "text/event-stream" if streaming else "application/json"
        return await self._post(
            path,
            body=body,
            content_type="application/json",
            accept=accept,
            reader_fn=_read_stream_response if streaming else _read_json_response,
        )

    async def post_transcription(
        self, path: str, model: str, audio: bytes
    ) -> tuple[dict[str, Any], bool]:
        body = transcription_body(model, audio)
        return await self._post(
            path,
            body=body,
            content_type=f"multipart/form-data; boundary={_MULTIPART_BOUNDARY}",
            accept="application/json",
            reader_fn=_read_transcription_response,
        )

    async def post_retrieval(
        self, path: str, endpoint: str, payload: dict[str, Any]
    ) -> tuple[dict[str, Any], bool]:
        return await self._post(
            path,
            body=json.dumps(payload, separators=(",", ":")).encode(),
            content_type="application/json",
            accept="application/json",
            reader_fn=partial(_read_retrieval_response, endpoint),
        )

    async def post_image(
        self, path: str, body: ImageBody
    ) -> tuple[dict[str, Any], bool]:
        return await self._post(
            path,
            body=body.data,
            content_type=body.content_type,
            accept="application/json",
            reader_fn=_read_image_response,
        )

    async def post_world(
        self, path: str, body: WorldBody
    ) -> tuple[dict[str, Any], bool]:
        return await self._post(
            path,
            body=body.data,
            content_type=body.content_type,
            accept="application/json",
            reader_fn=_read_world_response,
        )

    async def _post(
        self,
        path: str,
        *,
        body: bytes,
        content_type: str,
        accept: str,
        reader_fn: Callable[
            [int, dict[str, str], asyncio.StreamReader, int],
            Awaitable[dict[str, Any]],
        ],
    ) -> tuple[dict[str, Any], bool]:
        if self.reader is None or self.writer is None:
            context = ssl.create_default_context() if self.use_tls else None
            self.reader, self.writer = await asyncio.open_connection(
                self.host,
                self.port,
                ssl=context,
                server_hostname=self.host if self.use_tls else None,
            )
        request = (
            f"POST {path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Accept: {accept}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Connection: keep-alive\r\n\r\n"
        ).encode() + body
        self.writer.write(request)
        await self.writer.drain()

        status_line = await self.reader.readline()
        if not status_line:
            raise ConnectionError("server closed the connection before the response")
        first_byte_ns = time.monotonic_ns()
        try:
            version, raw_status, _reason = status_line.decode("latin-1").split(" ", 2)
            status = int(raw_status)
        except (UnicodeDecodeError, ValueError) as error:
            raise LoadGenerationError(
                f"invalid HTTP status line: {status_line!r}"
            ) from error
        headers: dict[str, str] = {}
        while True:
            line = await self.reader.readline()
            if line in {b"\r\n", b"\n"}:
                break
            if not line:
                raise ConnectionError(
                    "server closed the connection in response headers"
                )
            try:
                key, value = line.decode("latin-1").split(":", 1)
            except (UnicodeDecodeError, ValueError) as error:
                raise LoadGenerationError(f"invalid HTTP header: {line!r}") from error
            headers[key.strip().lower()] = value.strip()

        reusable = (
            version == "HTTP/1.1"
            and headers.get("connection", "").lower() != "close"
            and (
                "content-length" in headers
                or "chunked" in headers.get("transfer-encoding", "").lower()
            )
        )
        response = await reader_fn(status, headers, self.reader, first_byte_ns)
        return response, reusable


class _AsyncHttpPool:
    def __init__(self, base_url: str, maximum_connections: int) -> None:
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or parsed.hostname is None:
            raise LoadGenerationError(f"invalid benchmark base URL: {base_url}")
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.use_tls = parsed.scheme == "https"
        self.api_path = f"{parsed.path.rstrip('/')}/v1"
        self.path = f"{parsed.path.rstrip('/')}/v1/chat/completions"
        self.transcription_path = f"{parsed.path.rstrip('/')}/v1/audio/transcriptions"
        self._available: list[_HttpConnection] = []
        self._all: list[_HttpConnection] = []
        self._semaphore = asyncio.Semaphore(maximum_connections)
        self._lock = asyncio.Lock()

    async def close(self) -> None:
        await asyncio.gather(*(connection.close() for connection in self._all))

    async def post_json(
        self, payload: dict[str, Any], streaming: bool, timeout_seconds: int
    ) -> dict[str, Any]:
        return await self._run_pooled(
            lambda connection: connection.post_json(self.path, payload, streaming),
            timeout_seconds,
        )

    async def post_transcription(
        self, model: str, prompt: Prompt, timeout_seconds: int
    ) -> dict[str, Any]:
        if prompt.audio is None:
            raise LoadGenerationError(f"speech prompt {prompt.name!r} has no audio")
        audio = prompt.audio
        return await self._run_pooled(
            lambda connection: connection.post_transcription(
                self.transcription_path, model, audio
            ),
            timeout_seconds,
        )

    async def post_retrieval(
        self, endpoint: str, model: str, prompt: Prompt, timeout_seconds: int
    ) -> dict[str, Any]:
        payload = request_payload(endpoint, model, prompt.texts)
        return await self._run_pooled(
            lambda connection: connection.post_retrieval(
                f"{self.api_path}/{endpoint}", endpoint, payload
            ),
            timeout_seconds,
        )

    async def post_image(
        self, model: str, prompt: Prompt, timeout_seconds: int
    ) -> dict[str, Any]:
        body = request_body(model, prompt.text, prompt.settings)
        return await self._run_pooled(
            lambda connection: connection.post_image(
                f"{self.api_path}/images/{body.path}", body
            ),
            timeout_seconds,
        )

    async def post_world(
        self, model: str, prompt: Prompt, timeout_seconds: int
    ) -> dict[str, Any]:
        body = world_request_body(model, prompt.settings or "{}")
        return await self._run_pooled(
            lambda connection: connection.post_world(
                f"{self.api_path}/world/{body.path}", body
            ),
            timeout_seconds,
        )

    async def _run_pooled(
        self,
        action: Callable[[_HttpConnection], Awaitable[tuple[dict[str, Any], bool]]],
        timeout_seconds: int,
    ) -> dict[str, Any]:
        await self._semaphore.acquire()
        async with self._lock:
            if self._available:
                connection = self._available.pop()
            else:
                connection = _HttpConnection(self.host, self.port, self.use_tls)
                self._all.append(connection)
        reusable = False
        try:
            response, reusable = await asyncio.wait_for(
                action(connection),
                timeout=timeout_seconds,
            )
            return response
        finally:
            if reusable:
                async with self._lock:
                    self._available.append(connection)
            else:
                await connection.close()
            self._semaphore.release()


async def execute_workloads(
    base_url: str,
    configuration: dict[str, Any],
    prompt_bank: dict[str, list[Prompt]],
    on_trial: Callable[[dict[str, Any]], None] | None = None,
    before_trial: (
        Callable[[dict[str, Any], int, list[Prompt]], Awaitable[dict[str, Any]]] | None
    ) = None,
    after_trial: (
        Callable[[dict[str, Any], dict[str, Any]], Awaitable[None]] | None
    ) = None,
    initial_request_order: int = 0,
    is_measured: Callable[[dict[str, Any], int], bool] | None = None,
    trial_watchdog: (
        Callable[[dict[str, Any], int, dict[str, Any]], Awaitable[None]] | None
    ) = None,
) -> list[dict[str, Any]]:
    """Execute every selected workload with one persistent connection pool.

    Args:
        base_url: Ready server base URL.
        configuration: Fully selected benchmark configuration.
        prompt_bank: Generated prompts keyed by group name.
        on_trial: Optional synchronous callback after each completed trial.
        is_measured: Whether an earlier part of a resumed run already holds a
            workload's trial, which is then skipped.
        trial_watchdog: Optional async monitor canceled when a trial finishes;
            any exception it raises aborts the in-flight trial immediately.

    Returns:
        Completed trial records in deterministic workload/trial order.
    """
    maximum_connections = max(
        int(workload["concurrency"]) for workload in configuration["workloads"]
    )
    pool = _AsyncHttpPool(base_url, maximum_connections)
    request_order = initial_request_order
    trials: list[dict[str, Any]] = []
    try:
        for workload in configuration["workloads"]:
            for trial_index in range(int(workload["trials"])):
                if is_measured is not None and is_measured(workload, trial_index):
                    continue
                context = (
                    await before_trial(
                        workload,
                        trial_index,
                        prompt_bank[workload["prompt_group"]],
                    )
                    if before_trial is not None
                    else {}
                )
                trial_coro = _execute_trial(
                    pool,
                    configuration,
                    workload,
                    prompt_bank[workload["prompt_group"]],
                    trial_index,
                    request_order,
                )
                if trial_watchdog is None:
                    trial, request_order = await trial_coro
                else:
                    trial, request_order = await _run_with_watchdog(
                        trial_coro,
                        trial_watchdog(workload, trial_index, context),
                    )
                if after_trial is not None:
                    await after_trial(trial, context)
                trials.append(trial)
                if on_trial is not None:
                    on_trial(trial)
    finally:
        await pool.close()
    return trials


async def _run_with_watchdog(
    work: Awaitable[Any],
    watchdog: Awaitable[None],
) -> Any:
    work_task = asyncio.create_task(work)
    watch_task = asyncio.create_task(watchdog)
    done, pending = await asyncio.wait(
        {work_task, watch_task},
        return_when=asyncio.FIRST_COMPLETED,
    )
    for task in pending:
        task.cancel()
    for task in pending:
        with suppress(asyncio.CancelledError):
            await task
    if watch_task in done:
        watch_error = watch_task.exception()
        if watch_error is not None:
            raise watch_error
    return work_task.result()


async def execute_setup_prompts(
    base_url: str,
    configuration: dict[str, Any],
    prompts: list[Prompt],
    *,
    output_tokens: int,
    concurrency: int,
    endpoint: str = "chat",
    watchdog: Callable[[], Awaitable[None]] | None = None,
) -> list[dict[str, Any]]:
    """Execute non-measured warmup or prefix-priming prompts."""

    if not prompts:
        return []
    pool = _AsyncHttpPool(base_url, max(1, concurrency))
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def execute(prompt: Prompt) -> dict[str, Any]:
        async with semaphore:
            model = configuration["models"][0]
            sampling = configuration["sampling"]
            if endpoint == "transcription":
                target_model = str(
                    model.get("transcription_model") or model["checkpoint"]
                )
                await pool.post_transcription(
                    target_model,
                    prompt,
                    int(sampling["request_timeout_seconds"]),
                )
                return {
                    "prompt_name": prompt.name,
                    "prompt_sha256": prompt.sha256,
                    "audio_seconds": float(prompt.audio_seconds or 0.0),
                }
            if endpoint == IMAGES:
                await pool.post_image(
                    model["checkpoint"],
                    prompt,
                    int(sampling["request_timeout_seconds"]),
                )
                return {
                    "prompt_name": prompt.name,
                    "prompt_sha256": prompt.sha256,
                }
            if endpoint == WORLD:
                await pool.post_world(
                    model["checkpoint"],
                    prompt,
                    int(sampling["request_timeout_seconds"]),
                )
                return {
                    "prompt_name": prompt.name,
                    "prompt_sha256": prompt.sha256,
                }
            if endpoint in RETRIEVAL_ENDPOINTS:
                response = await pool.post_retrieval(
                    endpoint,
                    model["checkpoint"],
                    prompt,
                    int(sampling["request_timeout_seconds"]),
                )
                return {
                    "prompt_name": prompt.name,
                    "prompt_sha256": prompt.sha256,
                    "prompt_tokens": response["prompt_tokens"],
                }
            payload = {
                "model": model["checkpoint"],
                "messages": prompt_messages(prompt),
                "max_tokens": output_tokens,
                "temperature": sampling["temperature"],
                "top_p": sampling["top_p"],
                "stream": False,
            }
            response = await pool.post_json(
                payload,
                False,
                int(sampling["request_timeout_seconds"]),
            )
            return {
                "prompt_name": prompt.name,
                "prompt_sha256": prompt.sha256,
                "prompt_tokens": response["prompt_tokens"],
                "completion_tokens": response["completion_tokens"],
                "cached_tokens": response["cached_tokens"],
            }

    async def run_all() -> list[dict[str, Any]]:
        return list(await asyncio.gather(*(execute(prompt) for prompt in prompts)))

    try:
        if watchdog is None:
            return await run_all()
        return await _run_with_watchdog(run_all(), watchdog())
    finally:
        await pool.close()


async def _execute_trial(
    pool: _AsyncHttpPool,
    configuration: dict[str, Any],
    workload: dict[str, Any],
    prompts: list[Prompt],
    trial_index: int,
    request_order: int,
) -> tuple[dict[str, Any], int]:
    request_count = int(workload["requests_per_trial"])
    state = _TrialState(workload, trial_index)

    def submit(request_index: int) -> asyncio.Task[dict[str, Any]]:
        nonlocal request_order
        prompt_index = (trial_index * request_count + request_index) % len(prompts)
        prompt = prompts[prompt_index]
        submission_ns, gap_ns, in_flight = state.submitted(request_index)
        task = asyncio.create_task(
            _execute_request(
                pool,
                configuration,
                workload,
                prompt,
                trial_index,
                request_index,
                request_order,
                submission_ns,
                gap_ns,
                in_flight,
                state,
            )
        )
        request_order += 1
        return task

    mode = workload["load_mode"]
    if mode == "sequential":
        requests = [await submit(index) for index in range(request_count)]
        policy = "submit-one-after-previous-completes"
    elif mode == "burst":
        tasks = [submit(index) for index in range(request_count)]
        requests = list(await asyncio.gather(*tasks))
        policy = "submit-declared-count-at-once"
    elif mode == "closed-loop":
        requests = []
        next_index = 0
        active: set[asyncio.Task[dict[str, Any]]] = set()
        while next_index < min(int(workload["concurrency"]), request_count):
            active.add(submit(next_index))
            next_index += 1
        while active:
            completed, active = await asyncio.wait(
                active, return_when=asyncio.FIRST_COMPLETED
            )
            completed_results = [task.result() for task in completed]
            completed_results.sort(key=lambda result: result["completed_monotonic_ns"])
            for result in completed_results:
                requests.append(result)
                if next_index < request_count:
                    active.add(submit(next_index))
                    next_index += 1
        policy = "replace-each-completed-request"
    else:
        raise AssertionError(f"unsupported load mode: {mode}")

    requests.sort(key=lambda request: request["request_index"])
    window_start = min(request["submitted_monotonic_ns"] for request in requests)
    window_end = max(request["completed_monotonic_ns"] for request in requests)
    elapsed_seconds = max(1, window_end - window_start) / 1_000_000_000
    completion_tokens = sum(request["completion_tokens"] for request in requests)
    audio_seconds = sum(
        float(request.get("audio_seconds", 0.0)) for request in requests
    )
    return (
        {
            "workload_name": workload["name"],
            "trial_index": trial_index,
            "load_mode": mode,
            "submission_policy": policy,
            "streaming": workload["streaming"],
            "configured_concurrency": workload["concurrency"],
            "request_count": request_count,
            "started_monotonic_ns": window_start,
            "completed_monotonic_ns": window_end,
            "declared_window_ns": window_end - window_start,
            "aggregate_output_tokens_per_second": completion_tokens / elapsed_seconds,
            "audio_seconds_per_second": audio_seconds / elapsed_seconds,
            "input_tokens_per_second": sum(
                request["prompt_tokens"] for request in requests
            )
            / elapsed_seconds,
            "requests_per_second": request_count / elapsed_seconds,
            "maximum_observed_in_flight": state.maximum_in_flight,
            "in_flight_observations": state.observations,
            "submission_gaps_ns": [
                request["submission_gap_ns"] for request in requests
            ],
            "success_count": sum(
                request["status"] == "succeeded" for request in requests
            ),
            "error_count": sum(request["status"] == "failed" for request in requests),
            "requests": requests,
        },
        request_order,
    )


class _TrialState:
    def __init__(self, workload: dict[str, Any], trial_index: int) -> None:
        self.workload_name = str(workload["name"])
        self.trial_index = trial_index
        self.in_flight = 0
        self.maximum_in_flight = 0
        self.last_submission_ns: int | None = None
        self.observations: list[dict[str, Any]] = []

    def submitted(self, request_index: int) -> tuple[int, int | None, int]:
        now = time.monotonic_ns()
        gap = None if self.last_submission_ns is None else now - self.last_submission_ns
        self.last_submission_ns = now
        self.in_flight += 1
        self.maximum_in_flight = max(self.maximum_in_flight, self.in_flight)
        self.observations.append(
            {
                "event": "submitted",
                "request_index": request_index,
                "monotonic_ns": now,
                "in_flight": self.in_flight,
            }
        )
        return now, gap, self.in_flight

    def completed(self, request_index: int, now: int) -> None:
        self.in_flight -= 1
        self.observations.append(
            {
                "event": "completed",
                "request_index": request_index,
                "monotonic_ns": now,
                "in_flight": self.in_flight,
            }
        )


async def _execute_request(
    pool: _AsyncHttpPool,
    configuration: dict[str, Any],
    workload: dict[str, Any],
    prompt: Prompt,
    trial_index: int,
    request_index: int,
    request_order: int,
    submission_ns: int,
    submission_gap_ns: int | None,
    in_flight_at_submission: int,
    state: _TrialState,
) -> dict[str, Any]:
    model = configuration["models"][0]
    sampling = configuration["sampling"]
    record: dict[str, Any] = {
        "workload_name": workload["name"],
        "trial_index": trial_index,
        "request_index": request_index,
        "prompt_group": prompt.group,
        "prompt_name": prompt.name,
        "prompt_index": prompt.index,
        "prompt_target_tokens": prompt.target_tokens,
        "prompt_sha256": prompt.sha256,
        "request_order": request_order,
        "streaming": workload["streaming"],
        "submitted_monotonic_ns": submission_ns,
        "submission_gap_ns": submission_gap_ns,
        "in_flight_at_submission": in_flight_at_submission,
        "first_byte_monotonic_ns": None,
        "first_token_monotonic_ns": None,
        "final_token_monotonic_ns": None,
        "completed_monotonic_ns": None,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "cached_tokens": 0,
        "output_sha256": None,
        "finish_reason": None,
        "status": "running",
        "error": None,
    }
    endpoint = str(workload.get("endpoint", "chat"))
    if endpoint == "transcription":
        return await _execute_transcription_request(
            pool, model, sampling, prompt, record, request_index, state
        )
    if endpoint in (IMAGES, WORLD) or endpoint in RETRIEVAL_ENDPOINTS:
        timeout_seconds = int(sampling["request_timeout_seconds"])
        checkpoint = model["checkpoint"]
        try:
            record.update(
                await (
                    pool.post_image(checkpoint, prompt, timeout_seconds)
                    if endpoint == IMAGES
                    else pool.post_world(checkpoint, prompt, timeout_seconds)
                    if endpoint == WORLD
                    else pool.post_retrieval(
                        endpoint, checkpoint, prompt, timeout_seconds
                    )
                )
            )
            record["status"] = "succeeded"
        except Exception as error:
            _record_failure(record, error)
        state.completed(request_index, int(record["completed_monotonic_ns"]))
        return record
    payload = {
        "model": model["checkpoint"],
        "messages": prompt_messages(prompt),
        "max_tokens": workload["output_tokens"],
        "temperature": sampling["temperature"],
        "top_p": sampling["top_p"],
        "stream": workload["streaming"],
    }
    if workload["streaming"]:
        payload["stream_options"] = {"include_usage": True}
    try:
        response = await pool.post_json(
            payload,
            bool(workload["streaming"]),
            int(sampling["request_timeout_seconds"]),
        )
        record.update(response)
        if (
            record["prompt_tokens"] + record["completion_tokens"]
            != record["total_tokens"]
        ):
            raise LoadGenerationError("response usage token total is inconsistent")
        if record["completion_tokens"] <= 0:
            raise LoadGenerationError("response contains no completion tokens")
        record["status"] = "succeeded"
    except Exception as error:
        _record_failure(record, error)
    state.completed(request_index, int(record["completed_monotonic_ns"]))
    return record


async def _execute_transcription_request(
    pool: _AsyncHttpPool,
    model: dict[str, Any],
    sampling: dict[str, Any],
    prompt: Prompt,
    record: dict[str, Any],
    request_index: int,
    state: _TrialState,
) -> dict[str, Any]:
    record["audio_seconds"] = float(prompt.audio_seconds or 0.0)
    target_model = str(model.get("transcription_model") or model["checkpoint"])
    try:
        response = await pool.post_transcription(
            target_model,
            prompt,
            int(sampling["request_timeout_seconds"]),
        )
        record.update(response)
        errors, words = word_errors(prompt.text, str(record["transcript_text"]))
        record["reference_word_errors"] = errors
        record["reference_words"] = words
        record["status"] = "succeeded"
    except Exception as error:
        _record_failure(record, error)
    state.completed(request_index, int(record["completed_monotonic_ns"]))
    return record


def transcription_body(model: str, audio: bytes) -> bytes:
    """Encode a ``multipart/form-data`` transcription upload.

    Args:
        model: Transcription model id sent in the ``model`` field.
        audio: WAV bytes sent as the ``file`` field.

    Returns:
        The request body, delimited by the benchmark multipart boundary.
    """

    boundary = _MULTIPART_BOUNDARY.encode()
    return b"".join(
        [
            b"--" + boundary + b"\r\n",
            b'Content-Disposition: form-data; name="model"\r\n\r\n',
            model.encode(),
            b"\r\n--" + boundary + b"\r\n",
            b'Content-Disposition: form-data; name="response_format"\r\n\r\n',
            b"json",
            b"\r\n--" + boundary + b"\r\n",
            b'Content-Disposition: form-data; name="file"; filename="speech.wav"\r\n',
            b"Content-Type: audio/wav\r\n\r\n",
            audio,
            b"\r\n--" + boundary + b"--\r\n",
        ]
    )


def _record_failure(record: dict[str, Any], error: Exception) -> None:
    now = time.monotonic_ns()
    for key in (
        "first_byte_monotonic_ns",
        "first_token_monotonic_ns",
        "final_token_monotonic_ns",
    ):
        record[key] = record[key] or now
    record["completed_monotonic_ns"] = now
    record["output_sha256"] = hashlib.sha256(b"").hexdigest()
    record["status"] = "failed"
    record["error"] = f"{type(error).__name__}: {error}"


async def _read_retrieval_response(
    endpoint: str,
    status: int,
    headers: dict[str, str],
    reader: asyncio.StreamReader,
    first_byte_ns: int,
) -> dict[str, Any]:
    body = b"".join([chunk async for chunk in _body_chunks(headers, reader)])
    completed_ns = time.monotonic_ns()
    if status != 200:
        raise LoadGenerationError(f"HTTP {status}: {body.decode(errors='replace')}")
    payload = json.loads(body)
    values = output_values(endpoint, payload)
    usage = payload["usage"]
    return {
        "first_byte_monotonic_ns": first_byte_ns,
        "first_token_monotonic_ns": completed_ns,
        "final_token_monotonic_ns": completed_ns,
        "completed_monotonic_ns": completed_ns,
        "prompt_tokens": int(usage["prompt_tokens"]),
        "total_tokens": int(usage["total_tokens"]),
        "output_sha256": hashlib.sha256(json.dumps(values).encode()).hexdigest(),
        "output_values": values,
        "finish_reason": "stop",
    }


async def _read_image_response(
    status: int,
    headers: dict[str, str],
    reader: asyncio.StreamReader,
    first_byte_ns: int,
) -> dict[str, Any]:
    body = b"".join([chunk async for chunk in _body_chunks(headers, reader)])
    completed_ns = time.monotonic_ns()
    if status != 200:
        raise LoadGenerationError(f"HTTP {status}: {body.decode(errors='replace')}")
    digest, thumbnail = output_summary(json.loads(body))
    return {
        "first_byte_monotonic_ns": first_byte_ns,
        "first_token_monotonic_ns": completed_ns,
        "final_token_monotonic_ns": completed_ns,
        "completed_monotonic_ns": completed_ns,
        "output_sha256": digest,
        "output_values": thumbnail,
        "finish_reason": "stop",
    }


async def _read_world_response(
    status: int,
    headers: dict[str, str],
    reader: asyncio.StreamReader,
    first_byte_ns: int,
) -> dict[str, Any]:
    body = b"".join([chunk async for chunk in _body_chunks(headers, reader)])
    completed_ns = time.monotonic_ns()
    if status != 200:
        raise LoadGenerationError(f"HTTP {status}: {body.decode(errors='replace')}")
    digest, values = world_output_summary(json.loads(body))
    return {
        "first_byte_monotonic_ns": first_byte_ns,
        "first_token_monotonic_ns": completed_ns,
        "final_token_monotonic_ns": completed_ns,
        "completed_monotonic_ns": completed_ns,
        "output_sha256": digest,
        "output_values": values,
        "finish_reason": "stop",
    }


async def _read_transcription_response(
    status: int,
    headers: dict[str, str],
    reader: asyncio.StreamReader,
    first_byte_ns: int,
) -> dict[str, Any]:
    body = b"".join([chunk async for chunk in _body_chunks(headers, reader)])
    if status != 200:
        raise LoadGenerationError(f"HTTP {status}: {body.decode(errors='replace')}")
    payload = json.loads(body)
    text = payload.get("text")
    if not isinstance(text, str):
        raise LoadGenerationError("transcription response contains no text")
    completed_ns = time.monotonic_ns()
    return {
        "first_byte_monotonic_ns": first_byte_ns,
        "first_token_monotonic_ns": completed_ns,
        "final_token_monotonic_ns": completed_ns,
        "completed_monotonic_ns": completed_ns,
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "transcript_text": text,
        "finish_reason": "stop",
    }


async def _read_stream_response(
    status: int,
    headers: dict[str, str],
    reader: asyncio.StreamReader,
    first_byte_ns: int,
) -> dict[str, Any]:
    output: list[str] = []
    usage: dict[str, Any] | None = None
    finish_reason: str | None = None
    first_token_ns: int | None = None
    final_token_ns: int | None = None
    error_body = bytearray()
    buffer = bytearray()
    async for chunk in _body_chunks(headers, reader):
        if status != 200:
            error_body.extend(chunk)
            continue
        buffer.extend(chunk)
        while b"\n" in buffer:
            raw_line, _, remainder = buffer.partition(b"\n")
            buffer = bytearray(remainder)
            line = raw_line.rstrip(b"\r")
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if not data or data == b"[DONE]":
                continue
            event = json.loads(data)
            choices = event.get("choices") or []
            if choices:
                content = (choices[0].get("delta") or {}).get("content")
                if content:
                    now = time.monotonic_ns()
                    first_token_ns = first_token_ns or now
                    final_token_ns = now
                    output.append(str(content))
                if choices[0].get("finish_reason") is not None:
                    finish_reason = str(choices[0]["finish_reason"])
            if event.get("usage") is not None:
                usage = event["usage"]
    if status != 200:
        raise LoadGenerationError(
            f"HTTP {status}: {error_body.decode(errors='replace')}"
        )
    if first_token_ns is None or final_token_ns is None:
        raise LoadGenerationError("stream completed without a generated token")
    if usage is None:
        raise LoadGenerationError("stream completed without usage")
    completed_ns = time.monotonic_ns()
    return _response_record(
        first_byte_ns,
        first_token_ns,
        final_token_ns,
        completed_ns,
        output,
        finish_reason,
        usage,
    )


async def _read_json_response(
    status: int,
    headers: dict[str, str],
    reader: asyncio.StreamReader,
    first_byte_ns: int,
) -> dict[str, Any]:
    body = b"".join([chunk async for chunk in _body_chunks(headers, reader)])
    if status != 200:
        raise LoadGenerationError(f"HTTP {status}: {body.decode(errors='replace')}")
    payload = json.loads(body)
    choices = payload.get("choices") or []
    if not choices:
        raise LoadGenerationError("non-streaming response contains no choice")
    content = (choices[0].get("message") or {}).get("content")
    if content is None:
        raise LoadGenerationError("non-streaming response contains no content")
    usage = payload.get("usage")
    if usage is None:
        raise LoadGenerationError("non-streaming response contains no usage")
    completed_ns = time.monotonic_ns()
    return _response_record(
        first_byte_ns,
        completed_ns,
        completed_ns,
        completed_ns,
        [str(content)],
        choices[0].get("finish_reason"),
        usage,
    )


def _response_record(
    first_byte_ns: int,
    first_token_ns: int,
    final_token_ns: int,
    completed_ns: int,
    output: list[str],
    finish_reason: Any,
    usage: dict[str, Any],
) -> dict[str, Any]:
    text = "".join(output)
    return {
        "first_byte_monotonic_ns": first_byte_ns,
        "first_token_monotonic_ns": first_token_ns,
        "final_token_monotonic_ns": final_token_ns,
        "completed_monotonic_ns": completed_ns,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
        "cached_tokens": int(
            (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
        ),
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "finish_reason": finish_reason,
    }


async def _body_chunks(
    headers: dict[str, str], reader: asyncio.StreamReader
) -> AsyncIterator[bytes]:
    if "chunked" in headers.get("transfer-encoding", "").lower():
        while True:
            size_line = await reader.readline()
            if not size_line:
                raise ConnectionError("server closed a chunked response")
            try:
                size = int(size_line.split(b";", 1)[0].strip(), 16)
            except ValueError as error:
                raise LoadGenerationError(
                    f"invalid HTTP chunk size: {size_line!r}"
                ) from error
            if size == 0:
                while True:
                    trailer = await reader.readline()
                    if trailer in {b"\r\n", b"\n"}:
                        return
                    if not trailer:
                        raise ConnectionError("server closed chunked trailers")
            data = await reader.readexactly(size)
            ending = await reader.readexactly(2)
            if ending != b"\r\n":
                raise LoadGenerationError("HTTP chunk is missing CRLF")
            yield data
    elif "content-length" in headers:
        remaining = int(headers["content-length"])
        while remaining:
            chunk = await reader.read(min(65_536, remaining))
            if not chunk:
                raise ConnectionError("server closed a fixed-length response")
            remaining -= len(chunk)
            yield chunk
    else:
        while True:
            chunk = await reader.read(65_536)
            if not chunk:
                return
            yield chunk
