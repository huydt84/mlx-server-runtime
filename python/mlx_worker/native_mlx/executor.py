"""Architecture-independent native MLX generation executor."""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

import mlx.core as mx

from .attention import AttentionBackend
from .cache import KVCacheBackend, RequestCache
from .interfaces import (
    BatchExecutionError,
    ExecutionBatch,
    ExecutionRequest,
    ForwardBatch,
    ForwardMode,
    NativeBackendOptions,
    NativeModel,
    StepRequestResult,
    StepResult,
)
from .sampling import sample_next_tokens
from .speculative import Speculator


@dataclass(frozen=True)
class _BatchLayout:
    requests: tuple[ExecutionRequest, ...]
    source_indices: tuple[int, ...]
    request_caches: tuple[RequestCache, ...]
    token_lengths: tuple[int, ...]
    cache_lengths: tuple[int, ...]
    input_ids: mx.array
    positions: mx.array
    forward_mode: ForwardMode
    draft_tokens: int = 0


@dataclass
class PreparedStep:
    """CPU-prepared step metadata that is safe to build ahead of dispatch."""

    batch: ExecutionBatch
    layout: _BatchLayout | None
    ordered_results: list[StepRequestResult | None]
    started: float
    prepare_ms: int

    @property
    def has_work(self) -> bool:
        """Return whether model work remains after request-local preflight."""

        return self.layout is not None


@dataclass
class InFlightStep:
    """MLX graph awaiting one explicit result-resolution boundary."""

    prepared: PreparedStep
    reservation: Any
    logits: mx.array
    next_tokens: mx.array
    reserve_ms: int
    forward_ms: int
    sample_ms: int
    dispatch_ms: int
    dispatch_started_ns: int
    forward_mode: ForwardMode
    committed_lengths: tuple[int, ...] | None = None
    """Cache lengths when the reservation was committed before resolution."""
    launched: bool = False
    """Whether the graph was already enqueued for asynchronous evaluation."""
    draft: mx.array | None = None
    """Proposed tokens this step verifies, possibly none of them."""
    confidences: tuple[float, ...] = ()
    """The drafter's probability of each verified token."""
    taps: mx.array | None = None
    """Target states of a verified step, read once its length is known."""
    side_outputs: list[mx.array] = field(default_factory=list)
    """Drafter state to evaluate with the step."""
    sequence: int = 0
    """Position of this step among the executor's dispatched steps."""

    @property
    def outputs(self) -> list[mx.array]:
        """Return every array this step must evaluate."""

        arrays = [self.logits, self.next_tokens, *self.side_outputs]
        arrays.extend(value for value in (self.draft, self.taps) if value is not None)
        return arrays


@dataclass
class MlxGenerationExecutor:
    """Shared causal-model executor with no request-cache lifecycle methods."""

    architecture_class: str
    model: NativeModel
    cache_backend: KVCacheBackend
    attention_backend: AttentionBackend
    speculator: Speculator | None = None
    execution_mode: str = field(init=False, default="serial")
    _dispatched_steps: int = field(init=False, default=0, repr=False)
    _last_plain_completed: tuple[str, bool, float] | None = field(
        init=False, default=None, repr=False
    )

    def load(self, options: NativeBackendOptions) -> None:
        if options.architecture_class != self.architecture_class:
            raise ValueError("executor architecture does not match backend options")

    def execute_batch(self, batch: ExecutionBatch) -> StepResult:
        """Execute all valid scheduler-selected work in one model invocation."""

        return self.execute_prepared(self.prepare_batch(batch))

    def draft_tokens(
        self, request_id: str, cache_handle: str | None, limit: int
    ) -> int:
        """Return how many tokens a request's next step should verify.

        Args:
            request_id: Request that decodes alone.
            cache_handle: Its cache.
            limit: Most tokens it can use beyond the next one.
        """

        if self.speculator is None or limit <= 0 or cache_handle is None:
            return 0
        try:
            cache = self.cache_backend.get(cache_handle, request_id)
        except ValueError:
            return 0
        return self.speculator.draft_tokens(cache, limit)

    def prepare_batch(self, batch: ExecutionBatch) -> PreparedStep:
        """Build request-independent tensors and cache metadata on the CPU."""

        started = time.perf_counter()
        layout, ordered_results = self._prepare(batch)
        return PreparedStep(
            batch=batch,
            layout=layout,
            ordered_results=ordered_results,
            started=started,
            prepare_ms=_elapsed_ms(started),
        )

    def execute_prepared(self, prepared: PreparedStep) -> StepResult:
        """Complete one already-prepared step synchronously."""

        if not prepared.has_work:
            return self._empty_result(prepared)
        return self.resolve_batch(self.dispatch_batch(prepared))

    def dispatch_batch(self, prepared: PreparedStep) -> InFlightStep:
        """Submit one MLX graph without reading its results.

        A step that verifies proposed tokens first reads the proposals.
        """

        layout = prepared.layout
        if layout is None:
            raise BatchExecutionError("EMPTY_EXECUTION_STEP", "nothing to dispatch")
        draft: mx.array | None = None
        confidences: tuple[float, ...] = ()
        if layout.draft_tokens:
            try:
                layout, draft, confidences = self._propose(layout)
            except Exception as exc:
                raise BatchExecutionError("MODEL_EXECUTION_FAILED", str(exc)) from exc
            prepared = replace(prepared, layout=layout)
        reserve_started = time.perf_counter()
        try:
            reservation = self.cache_backend.reserve_batch(
                layout.request_caches,
                layout.token_lengths,
            )
        except Exception as exc:
            raise BatchExecutionError("KV_RESERVATION_FAILED", str(exc)) from exc
        reserve_ms = _elapsed_ms(reserve_started)
        multimodal_rows = (
            tuple(request.multimodal for request in layout.requests)
            if any(request.multimodal is not None for request in layout.requests)
            else None
        )
        rope_deltas = (
            tuple(request.rope_delta for request in layout.requests)
            if any(request.rope_delta != 0 for request in layout.requests)
            else None
        )
        chunk_starts = (
            tuple(request.positions[0] for request in layout.requests)
            if multimodal_rows is not None
            else None
        )
        forward_batch = ForwardBatch(
            forward_mode=layout.forward_mode,
            token_lengths=layout.token_lengths,
            cache_lengths=layout.cache_lengths,
            attention_mask="causal",
            layer_attention=self.attention_backend.contexts(
                reservation,
                layout.forward_mode,
            ),
            logits_positions=(
                None
                if draft is not None
                else tuple(length - 1 for length in layout.token_lengths)
            ),
            device_idle=draft is not None,
            multimodal=multimodal_rows,
            rope_deltas=rope_deltas,
            chunk_starts=chunk_starts,
        )
        taps: mx.array | None = None
        side_outputs: list[mx.array] = []
        try:
            reset_graph_profile = getattr(self.model, "reset_graph_profile", None)
            if callable(reset_graph_profile):
                reset_graph_profile()
            forward_started = time.perf_counter()
            if self.speculator is None:
                logits = self.model(layout.input_ids, layout.positions, forward_batch)
            else:
                input_ids = layout.input_ids
                if draft is not None:
                    input_ids = mx.concatenate([input_ids, draft[None]], axis=1)
                logits, taps = self.model.forward_with_taps(  # type: ignore[attr-defined]
                    input_ids, forward_batch, self.speculator.drafter.taps
                )
            forward_ms = _elapsed_ms(forward_started)
            sample_started = time.perf_counter()
            if draft is not None:
                next_tokens = sample_next_tokens(
                    logits[0],
                    [layout.requests[0].sampling] * layout.token_lengths[0],
                    [
                        layout.cache_lengths[0] + index + 1
                        for index in range(layout.token_lengths[0])
                    ],
                )
            else:
                next_tokens = sample_next_tokens(
                    _last_token_logits(logits, layout.token_lengths),
                    [request.sampling for request in layout.requests],
                    [
                        cache_length + token_length
                        for cache_length, token_length in zip(
                            layout.cache_lengths, layout.token_lengths, strict=True
                        )
                    ],
                )
            sample_ms = _elapsed_ms(sample_started)
            if self.speculator is not None and draft is None:
                assert taps is not None
                side_outputs = self.speculator.read(
                    layout.request_caches,
                    layout.cache_lengths,
                    layout.token_lengths,
                    taps,
                )
                taps = None
        except Exception as exc:
            reservation.abort()
            raise BatchExecutionError("MODEL_EXECUTION_FAILED", str(exc)) from exc

        self._dispatched_steps += 1
        return InFlightStep(
            prepared=prepared,
            reservation=reservation,
            logits=logits,
            next_tokens=next_tokens,
            reserve_ms=reserve_ms,
            forward_ms=forward_ms,
            sample_ms=sample_ms,
            dispatch_ms=0,
            dispatch_started_ns=0,
            forward_mode=layout.forward_mode,
            draft=draft,
            confidences=confidences,
            taps=taps,
            side_outputs=side_outputs,
            sequence=self._dispatched_steps,
        )

    def _propose(
        self, layout: _BatchLayout
    ) -> tuple[_BatchLayout, mx.array, tuple[float, ...]]:
        """Propose tokens and shrink the step to those worth verifying."""

        assert self.speculator is not None
        draft, confidences = self.speculator.propose(
            layout.request_caches[0], layout.input_ids[0], layout.draft_tokens
        )
        count = len(confidences)
        length = layout.token_lengths[0] - layout.draft_tokens + count
        layout = replace(layout, token_lengths=(length,), draft_tokens=count)
        return layout, draft, confidences

    def resolve_batch(self, in_flight: InFlightStep) -> StepResult:
        """Resolve device outputs and commit cache state exactly once."""

        prepared = in_flight.prepared
        layout = prepared.layout
        assert layout is not None
        eval_started = time.perf_counter()
        eval_started_ns = time.perf_counter_ns()
        try:
            mx.eval(*in_flight.outputs)
            token_ids = [int(value) for value in in_flight.next_tokens.tolist()]
        except Exception as exc:
            in_flight.reservation.abort()
            raise BatchExecutionError("MODEL_EXECUTION_FAILED", str(exc)) from exc
        eval_ms = _elapsed_ms(eval_started)
        eval_completed_ns = time.perf_counter_ns()
        accepted_token_ids: tuple[int, ...] = ()
        accepted_lengths: tuple[int, ...] | None = None
        if in_flight.draft is not None:
            accepted_token_ids = _accepted_tokens(in_flight.draft, token_ids)
            accepted_lengths = (len(accepted_token_ids) + 1,)
            token_ids = [token_ids[len(accepted_token_ids)]]
        if in_flight.committed_lengths is not None:
            committed_lengths = in_flight.committed_lengths
            commit_ms = 0
        else:
            try:
                commit_started = time.perf_counter()
                if accepted_lengths is None:
                    committed_lengths = in_flight.reservation.commit()
                else:
                    committed_lengths = in_flight.reservation.commit(
                        accepted=accepted_lengths
                    )
                commit_ms = _elapsed_ms(commit_started)
            except Exception as exc:
                in_flight.reservation.abort()
                raise BatchExecutionError("CACHE_COMMIT_FAILED", str(exc)) from exc
        if self.speculator is not None:
            self._record_speculation(
                in_flight, layout, len(accepted_token_ids), token_ids
            )
        graph_profile_metrics = _graph_profile_metrics(self.model)
        for source_index, request, cache_length, token_id in zip(
            layout.source_indices,
            layout.requests,
            committed_lengths,
            token_ids,
            strict=True,
        ):
            prepared.ordered_results[source_index] = StepRequestResult(
                request_id=request.request_id,
                phase=request.phase,
                token_ids=request.token_ids,
                cache_handle=request.cache_handle,
                cache_length=cache_length,
                next_token_id=token_id,
                accepted_token_ids=accepted_token_ids,
            )
        return StepResult(
            forward_mode=layout.forward_mode,
            results=tuple(_require_result(item) for item in prepared.ordered_results),
            step_time_ms=max(1, int((time.perf_counter() - prepared.started) * 1000)),
            physical_batch_size=len(layout.requests),
            model_forward_count=1,
            metrics=self._metrics(
                executor_prepare_ms=prepared.prepare_ms,
                executor_reserve_ms=in_flight.reserve_ms,
                executor_forward_ms=in_flight.forward_ms,
                executor_sample_ms=in_flight.sample_ms,
                executor_dispatch_ms=in_flight.dispatch_ms,
                executor_dispatch_started_ns=in_flight.dispatch_started_ns,
                executor_eval_started_ns=eval_started_ns,
                executor_eval_completed_ns=eval_completed_ns,
                executor_eval_ms=eval_ms,
                executor_commit_ms=commit_ms,
                **graph_profile_metrics,
            ),
        )

    def _record_speculation(
        self,
        in_flight: InFlightStep,
        layout: _BatchLayout,
        accepted: int,
        token_ids: list[int],
    ) -> None:
        """Extend the drafter context and record what the step cost."""

        assert self.speculator is not None
        now = time.perf_counter()
        if in_flight.draft is not None:
            assert in_flight.taps is not None
            read_arrays = self.speculator.read(
                layout.request_caches,
                layout.cache_lengths,
                (accepted + 1,),
                in_flight.taps,
            )
            self.speculator.controller.record(
                in_flight.confidences,
                accepted,
                (now - in_flight.prepared.started) * 1000.0,
            )
            self._last_plain_completed = None
            if self.execution_mode == "overlap":
                self.speculator.prefetch(
                    layout.request_caches[0], token_ids[0], read_arrays
                )
        elif layout.forward_mode is ForwardMode.DECODE and len(layout.requests) == 1:
            request_id = layout.requests[0].request_id
            chained = self._dispatched_steps != in_flight.sequence
            previous = self._last_plain_completed
            elapsed_ms = None
            if previous is not None and previous[:2] == (request_id, chained):
                elapsed_ms = (now - previous[2]) * 1000.0
            self.speculator.controller.record_plain(elapsed_ms)
            self._last_plain_completed = (request_id, chained, now)
        else:
            self._last_plain_completed = None
            if (
                self.execution_mode == "overlap"
                and layout.forward_mode is ForwardMode.PREFILL
                and len(layout.requests) == 1
            ):
                self.speculator.prefetch(layout.request_caches[0], token_ids[0])

    def device_next_tokens(
        self, in_flight: InFlightStep, request_ids: tuple[str, ...]
    ) -> mx.array | None:
        """Return a dispatched step's sampled tokens for ``request_ids``.

        The tokens stay on the device. Returns ``None`` when any request did
        not run in that step.
        """

        layout = in_flight.prepared.layout
        if layout is None:
            return None
        rows = {request.request_id: row for row, request in enumerate(layout.requests)}
        if any(request_id not in rows for request_id in request_ids):
            return None
        indices = [rows[request_id] for request_id in request_ids]
        if indices == list(range(len(layout.requests))):
            return in_flight.next_tokens
        return in_flight.next_tokens[mx.array(indices, dtype=mx.int32)]

    def commit_dispatched(self, in_flight: InFlightStep) -> None:
        """Publish a dispatched step's cache append before its tokens resolve.

        The next decode step can then reserve on top of this one and read the
        new K/V through the MLX graph while this step is still running.
        """

        if in_flight.committed_lengths is not None:
            return
        try:
            in_flight.committed_lengths = in_flight.reservation.commit(
                synchronize=False
            )
        except Exception as exc:
            in_flight.reservation.abort()
            raise BatchExecutionError("CACHE_COMMIT_FAILED", str(exc)) from exc

    def discard_batch(self, in_flight: InFlightStep) -> None:
        """Synchronize outstanding work, then release its uncommitted reservation."""

        try:
            mx.eval(*in_flight.outputs)
        finally:
            in_flight.reservation.abort()

    def _empty_result(self, prepared: PreparedStep) -> StepResult:
        """Return request-local preflight errors without entering MLX."""

        return StepResult(
            forward_mode=prepared.batch.forward_mode,
            results=tuple(_require_result(item) for item in prepared.ordered_results),
            step_time_ms=max(1, int((time.perf_counter() - prepared.started) * 1000)),
            physical_batch_size=0,
            model_forward_count=0,
            metrics=self._metrics(
                executor_prepare_ms=prepared.prepare_ms,
                executor_reserve_ms=0,
                executor_forward_ms=0,
                executor_sample_ms=0,
                executor_dispatch_ms=0,
                executor_eval_ms=0,
                executor_commit_ms=0,
            ),
        )

    def _metrics(self, **execution_metrics: int) -> dict[str, object]:
        """Compose cache, attention, and executor metrics with one base mapping."""

        metrics = self.cache_backend.metrics()
        self.attention_backend.add_metrics(metrics)
        metrics.update(execution_metrics)
        return metrics

    def _prepare(
        self, batch: ExecutionBatch
    ) -> tuple[_BatchLayout | None, list[StepRequestResult | None]]:
        if not batch.requests:
            raise BatchExecutionError(
                "INVALID_EXECUTION_BATCH",
                "execution batch must contain at least one request",
            )
        request_ids = [request.request_id for request in batch.requests]
        if len(request_ids) != len(set(request_ids)):
            raise BatchExecutionError(
                "INVALID_EXECUTION_BATCH",
                "execution batch contains duplicate request IDs",
            )
        if any(request.draft_tokens for request in batch.requests) and (
            self.speculator is None
            or len(batch.requests) != 1
            or batch.requests[0].phase != "decode"
            or batch.pending_token_ids is not None
        ):
            raise BatchExecutionError(
                "INVALID_EXECUTION_BATCH",
                "proposed tokens require a drafter and a single decode request",
            )
        caches: list[RequestCache] = []
        valid_requests: list[ExecutionRequest] = []
        source_indices: list[int] = []
        token_lengths: list[int] = []
        cache_lengths: list[int] = []
        ordered_results: list[StepRequestResult | None] = [None] * len(batch.requests)

        for index, request in enumerate(batch.requests):
            cache, error = self._preflight_cache(request)
            if error is not None:
                ordered_results[index] = self._request_error(
                    request,
                    "INVALID_EXECUTION_REQUEST",
                    error,
                )
                continue
            assert cache is not None
            valid_requests.append(request)
            source_indices.append(index)
            caches.append(cache)
            token_lengths.append(len(request.token_ids) + request.draft_tokens)
            cache_lengths.append(cache.size())

        if valid_requests:
            capacity_errors = self.cache_backend.preflight(
                tuple(caches),
                tuple(token_lengths),
            )
            kept_requests: list[ExecutionRequest] = []
            kept_indices: list[int] = []
            kept_caches: list[RequestCache] = []
            kept_token_lengths: list[int] = []
            kept_cache_lengths: list[int] = []
            for request, source_index, cache, token_length, cache_length, error in zip(
                valid_requests,
                source_indices,
                caches,
                token_lengths,
                cache_lengths,
                capacity_errors,
                strict=True,
            ):
                if error is not None:
                    ordered_results[source_index] = self._request_error(
                        request,
                        "KV_CAPACITY_EXHAUSTED",
                        error,
                    )
                    continue
                kept_requests.append(request)
                kept_indices.append(source_index)
                kept_caches.append(cache)
                kept_token_lengths.append(token_length)
                kept_cache_lengths.append(cache_length)
            valid_requests = kept_requests
            source_indices = kept_indices
            caches = kept_caches
            token_lengths = kept_token_lengths
            cache_lengths = kept_cache_lengths

        if not valid_requests:
            return None, ordered_results

        if batch.pending_token_ids is not None:
            return (
                self._pending_layout(
                    batch,
                    valid_requests,
                    source_indices,
                    caches,
                    token_lengths,
                    cache_lengths,
                ),
                ordered_results,
            )

        draft_tokens = valid_requests[0].draft_tokens
        max_tokens = max(token_lengths) - draft_tokens
        token_rows: list[list[int]] = []
        position_rows: list[list[int]] = []
        for request in valid_requests:
            token_count = len(request.token_ids)
            token_rows.append(
                list(request.token_ids) + [0] * (max_tokens - token_count)
            )
            position_rows.append(
                list(request.positions)
                + [request.positions[-1]] * (max_tokens - token_count)
            )

        return (
            _BatchLayout(
                requests=tuple(valid_requests),
                source_indices=tuple(source_indices),
                request_caches=tuple(caches),
                token_lengths=tuple(token_lengths),
                cache_lengths=tuple(cache_lengths),
                input_ids=mx.array(token_rows, dtype=mx.int32),
                positions=mx.array(position_rows, dtype=mx.int32),
                forward_mode=ForwardMode.from_phases(
                    tuple(request.phase for request in valid_requests)
                ),
                draft_tokens=draft_tokens,
            ),
            ordered_results,
        )

    @staticmethod
    def _pending_layout(
        batch: ExecutionBatch,
        requests: list[ExecutionRequest],
        source_indices: list[int],
        caches: list[RequestCache],
        token_lengths: list[int],
        cache_lengths: list[int],
    ) -> _BatchLayout:
        """Lay out a decode step whose leading input tokens are on the device.

        ``pending_token_ids`` holds the input tokens of the first rows; the
        remaining rows use their own ``token_ids``.
        """

        pending = batch.pending_token_ids
        assert pending is not None
        if any(request.phase != "decode" for request in batch.requests):
            raise BatchExecutionError(
                "INVALID_EXECUTION_BATCH",
                "device-resident input tokens require a decode-only batch",
            )
        if pending.ndim != 1 or not 0 < pending.shape[0] <= len(batch.requests):
            raise BatchExecutionError(
                "INVALID_EXECUTION_BATCH",
                "device-resident input tokens must cover the leading batch rows",
            )
        pending = pending.astype(mx.int32)
        device_rows = int(pending.shape[0])
        if device_rows < len(batch.requests):
            host_tokens = [
                request.token_ids[0] for request in batch.requests[device_rows:]
            ]
            pending = mx.concatenate([pending, mx.array(host_tokens, dtype=mx.int32)])
        if len(source_indices) != len(batch.requests):
            pending = pending[mx.array(source_indices, dtype=mx.int32)]
        return _BatchLayout(
            requests=tuple(requests),
            source_indices=tuple(source_indices),
            request_caches=tuple(caches),
            token_lengths=tuple(token_lengths),
            cache_lengths=tuple(cache_lengths),
            input_ids=pending[:, None],
            positions=mx.array(
                [request.positions for request in requests], dtype=mx.int32
            ),
            forward_mode=ForwardMode.DECODE,
        )

    def _preflight_cache(
        self,
        request: ExecutionRequest,
    ) -> tuple[RequestCache | None, str | None]:
        token_count = len(request.token_ids)
        if request.phase == "decode" and token_count != 1:
            return None, "decode requires exactly one token"
        if request.phase == "prefill" and token_count == 0:
            return None, "prefill requires at least one token"
        if request.phase not in ("prefill", "decode"):
            return None, "unsupported execution phase"
        try:
            cache = self.cache_backend.get(
                request.cache_handle,
                request.request_id,
            )
        except ValueError as exc:
            return None, str(exc)
        cache_length = cache.size()
        if request.phase == "decode" and cache_length == 0:
            return None, "decode requires existing prefill state"
        expected_positions = tuple(range(cache_length, cache_length + token_count))
        if request.positions != expected_positions:
            return None, "positions do not match cache length"
        return cache, None

    def _request_error(
        self,
        request: ExecutionRequest,
        code: str,
        message: str,
    ) -> StepRequestResult:
        return StepRequestResult(
            request_id=request.request_id,
            phase=request.phase,
            token_ids=request.token_ids,
            cache_handle=request.cache_handle,
            cache_length=self.cache_backend.length(request.cache_handle),
            error_code=code,
            error_message=message,
        )


@dataclass
class MlxOverlapGenerationExecutor(MlxGenerationExecutor):
    """Same-thread MLX executor that dispatches one bounded asynchronous step."""

    execution_mode: str = field(init=False, default="overlap")
    _stream: Any = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not mx.metal.is_available():
            raise ValueError("native overlap execution requires MLX Metal")
        self._stream = mx.default_stream(mx.gpu)

    def dispatch_batch(
        self, prepared: PreparedStep, *, launch: bool = True
    ) -> InFlightStep:
        """Build the graph on the owner-thread MLX stream, then enqueue it.

        With ``launch=False`` the graph is only built; ``launch_batch``
        enqueues it later.
        """

        with mx.stream(self._stream):
            in_flight = super().dispatch_batch(prepared)
        if launch:
            self.launch_batch(in_flight)
        return in_flight

    def launch_batch(self, in_flight: InFlightStep) -> None:
        """Enqueue a built step for asynchronous evaluation, at most once.

        Enqueueing blocks while Metal's command queue is full, so enqueueing
        behind a long step can take most of that step's GPU time.
        """

        if in_flight.launched:
            return
        with mx.stream(self._stream):
            started = time.perf_counter()
            in_flight.dispatch_started_ns = time.perf_counter_ns()
            mx.async_eval(*in_flight.outputs)
            in_flight.dispatch_ms = _elapsed_ms(started)
            in_flight.side_outputs = []
        in_flight.launched = True

    def resolve_batch(self, in_flight: InFlightStep) -> StepResult:
        """Synchronize only the previously dispatched owner-thread step."""

        with mx.stream(self._stream):
            return super().resolve_batch(in_flight)

    def commit_dispatched(self, in_flight: InFlightStep) -> None:
        """Publish the outstanding step's cache append on the owner stream."""

        with mx.stream(self._stream):
            super().commit_dispatched(in_flight)

    def discard_batch(self, in_flight: InFlightStep) -> None:
        """Synchronize before releasing an outstanding cache reservation."""

        with mx.stream(self._stream):
            super().discard_batch(in_flight)


def _require_result(result: StepRequestResult | None) -> StepRequestResult:
    if result is None:
        raise BatchExecutionError(
            "INCOMPLETE_EXECUTION_RESULT",
            "executor did not produce a result for every request",
        )
    return result


def _last_token_logits(logits: mx.array, token_lengths: tuple[int, ...]) -> mx.array:
    """Return each row's last real-token logits.

    Models that honor ``ForwardBatch.logits_positions`` return one position per
    row; a model that returns every position is indexed by row length instead.
    """

    if int(logits.shape[1]) == 1:
        return logits[:, 0, :]
    indices = mx.array([length - 1 for length in token_lengths], dtype=mx.int32)
    return mx.take_along_axis(logits, indices[:, None, None], axis=1)[:, 0, :]


def _accepted_tokens(draft: mx.array, drawn: list[int]) -> tuple[int, ...]:
    """Return the leading proposals that equal the target's own tokens."""

    accepted: list[int] = []
    proposals = draft.tolist() if draft.size else []
    for proposed, token in zip(proposals, drawn[:-1], strict=True):
        if proposed != token:
            break
        accepted.append(token)
    return tuple(accepted)


def _elapsed_ms(started: float) -> int:
    return max(0, int((time.perf_counter() - started) * 1000))


def _graph_profile_metrics(model: NativeModel) -> dict[str, int]:
    read_metrics = getattr(model, "graph_profile_metrics", None)
    if not callable(read_metrics):
        return {}
    metrics = read_metrics()
    if not isinstance(metrics, dict):
        return {}
    normalized = {
        str(name): int(value)
        for name, value in metrics.items()
        if str(name).startswith("model_graph_")
    }
    projection_total = normalized.get("model_graph_projection_ms", 0) + sum(
        normalized.get(name, 0)
        for name in (
            "model_graph_q_proj_ms",
            "model_graph_k_proj_ms",
            "model_graph_v_proj_ms",
            "model_graph_o_proj_ms",
            "model_graph_lm_head_ms",
        )
    )
    if projection_total:
        normalized["model_graph_projection_total_ms"] = projection_total
    mlp_total = normalized.get("model_graph_mlp_ms", 0) + sum(
        normalized.get(name, 0)
        for name in (
            "model_graph_mlp_gate_ms",
            "model_graph_mlp_up_ms",
            "model_graph_mlp_activation_ms",
            "model_graph_mlp_down_ms",
        )
    )
    if mlp_total:
        normalized["model_graph_mlp_total_ms"] = mlp_total
    return normalized
