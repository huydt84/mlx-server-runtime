"""Scheduler that generates text one denoised block at a time."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

from .cache_coordinator import NativeCacheCoordinator
from .diffusion_executor import BlockResult, BlockWork, DiffusionExecutor
from .interfaces import BatchExecutionError, SchedulableRequest, SchedulerEvent


@dataclass
class _DiffusionState:
    """One request's finished tokens and the block being denoised.

    ``block`` is ``None`` while ``history`` holds tokens the cache does not.
    """

    work: SchedulableRequest
    history: tuple[int, ...]
    prompt_tail: tuple[int, ...]
    total_blocks: int
    block: BlockWork | None = None
    cache_handle: str | None = None
    cached_tokens: int = 0
    generated_tokens: int = 0
    refinements: int = 0
    queue_time_ms: int = 0
    cancel_requested_at: float | None = None


class BlockDiffusionScheduler:
    """Denoise the active block of every running request together.

    A tick runs one pass: a denoising pass over all active blocks, or a prefill
    chunk of one prompt. The two alternate while both kinds of work wait.
    Tokens reach the client only when their block is final, because any pass
    may still rewrite them.
    """

    def __init__(
        self,
        executor: DiffusionExecutor,
        cache_coordinator: NativeCacheCoordinator,
        *,
        max_batch_size: int,
        prefill_step_size: int,
        idle_prefill_tokens: int,
        terminal_token_ids: tuple[int, ...] = (),
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("block-diffusion batch size must be positive")
        block = executor.settings.block_size
        self._prefill_step_size = max(1, prefill_step_size // block) * block
        self._idle_prefill_tokens = max(1, idle_prefill_tokens // block) * block
        self._last_pass_prefilled = False
        self._executor = executor
        self._settings = executor.settings
        self._cache_coordinator = cache_coordinator
        self._max_batch_size = max_batch_size
        self._terminal_token_ids = frozenset(terminal_token_ids)
        self._waiting: OrderedDict[str, _DiffusionState] = OrderedDict()
        self._running: OrderedDict[str, _DiffusionState] = OrderedDict()

    def submit(self, request: SchedulableRequest) -> None:
        """Queue a request."""

        if request.request_id in self._waiting or request.request_id in self._running:
            raise ValueError(f"duplicate native request {request.request_id!r}")
        block = self._settings.block_size
        start = len(request.prompt_token_ids) // block * block
        self._waiting[request.request_id] = _DiffusionState(
            work=request,
            history=request.prompt_token_ids[:start],
            prompt_tail=request.prompt_token_ids[start:],
            total_blocks=math.ceil(
                (len(request.prompt_token_ids) + request.max_tokens) / block
            ),
        )

    def cancel(self, request_id: str) -> bool:
        """Mark a request for removal before the next pass."""

        state = self._waiting.get(request_id) or self._running.get(request_id)
        if state is None:
            return False
        state.cancel_requested_at = time.perf_counter()
        return True

    def finish(self, request_id: str) -> None:
        """Forget a request that reached a terminal state."""

        state = self._waiting.pop(request_id, None) or self._running.pop(
            request_id, None
        )
        if state is not None and state.cache_handle is not None:
            self._cache_coordinator.release(state.cache_handle)

    def tick(self) -> tuple[SchedulerEvent, ...]:
        """Admit requests, run one pass, and emit finished blocks."""

        events: list[SchedulerEvent] = []
        self._reap_cancelled(events)
        self._admit(events)
        prefills = [state for state in self._running.values() if state.block is None]
        blocks = [state for state in self._running.values() if state.block]
        if prefills and not (blocks and self._last_pass_prefilled):
            self._last_pass_prefilled = True
            chunk = self._prefill_step_size if blocks else self._idle_prefill_tokens
            self._run_pass(
                [prefills[0]], events, lambda: self._prefill(prefills[0], chunk, events)
            )
        elif blocks:
            self._last_pass_prefilled = False
            self._run_pass(blocks, events, lambda: self._denoise(blocks, events))
        return tuple(events)

    def _run_pass(
        self,
        states: list[_DiffusionState],
        events: list[SchedulerEvent],
        run: Callable[[], None],
    ) -> None:
        try:
            run()
        except BatchExecutionError as exc:
            for state in states:
                self.finish(state.work.request_id)
                events.append(
                    SchedulerEvent(
                        kind="execution_error",
                        request_id=state.work.request_id,
                        error_code=exc.code,
                        message=str(exc),
                    )
                )

    def _prefill(
        self, state: _DiffusionState, chunk: int, events: list[SchedulerEvent]
    ) -> None:
        assert state.cache_handle is not None
        started = time.perf_counter()
        tokens = state.history[state.cached_tokens : state.cached_tokens + chunk]
        self._executor.prefill(
            state.work.request_id, state.cache_handle, state.cached_tokens, tokens
        )
        state.cached_tokens += len(tokens)
        events.append(
            SchedulerEvent(
                kind="prefill_progress",
                request_id=state.work.request_id,
                phase="prefill",
                metrics={
                    "step_time_ms": _elapsed_ms(started),
                    "batch_size": 1,
                    "queue_time_ms": state.queue_time_ms,
                },
            )
        )
        self._start_block_when_cached(state)
        events.append(self._metrics_event("prefill", len(tokens), 1, started))

    def _denoise(
        self, states: list[_DiffusionState], events: list[SchedulerEvent]
    ) -> None:
        started = time.perf_counter()
        results = self._executor.denoise(
            [state.block for state in states if state.block]
        )
        step_time_ms = _elapsed_ms(started)
        for state, result in zip(states, results, strict=True):
            self._apply(state, result, step_time_ms, len(states), events)
        tokens = len(states) * self._settings.block_size
        events.append(self._metrics_event("decode", tokens, len(states), started))

    def idle(self) -> bool:
        """Return whether no request is queued or running."""

        return not self._waiting and not self._running

    def benchmark_reset(
        self, *, clear_cache: bool, reset_counters: bool
    ) -> dict[str, Any]:
        """Reset idle cache state without rebuilding the executor."""

        if not self.idle():
            raise RuntimeError("benchmark reset requires an idle scheduler")
        self._executor.clear_queued()
        return self._cache_coordinator.reset(
            clear_cache=clear_cache, reset_counters=reset_counters
        )

    def close(self) -> None:
        """Drop every request."""

        self._executor.clear_queued()
        for request_id in (*self._waiting, *self._running):
            self.finish(request_id)

    def _start_block_when_cached(self, state: _DiffusionState) -> None:
        """Open the next block once the cache holds everything before it."""

        if state.cached_tokens < len(state.history):
            return
        assert state.cache_handle is not None
        self._cache_coordinator.publish_committed(
            state.cache_handle, state.history, len(state.history)
        )
        self._executor.open_block(state.work.request_id, state.cache_handle)
        undecided = self._settings.block_size - len(state.prompt_tail)
        state.block = BlockWork(
            request_id=state.work.request_id,
            cache_handle=state.cache_handle,
            position=len(state.history),
            tokens=state.prompt_tail + (self._executor.mask_token_id,) * undecided,
            prompt_length=len(state.prompt_tail),
            passes=0,
            sampling=state.work.sampling,
        )
        state.prompt_tail = ()
        state.refinements = 0

    def _admit(self, events: list[SchedulerEvent]) -> None:
        while self._waiting and len(self._running) < self._max_batch_size:
            request_id, state = next(iter(self._waiting.items()))
            context = self._reusable_context(state)
            probe = self._cache_coordinator.probe(context)
            missing = self._missing_pages(state, probe.matched_tokens)
            if missing > 0 and self._cache_coordinator.reclaim_pages(missing):
                probe = self._cache_coordinator.probe(context)
                missing = self._missing_pages(state, probe.matched_tokens)
            if missing > 0 and self._running:
                return
            del self._waiting[request_id]
            admission = self._cache_coordinator.acquire(request_id, context, probe)
            state.cache_handle = admission.cache_handle
            state.cached_tokens = admission.cache_length
            state.queue_time_ms = int(
                (time.perf_counter() - state.work.enqueued_at) * 1000
            )
            self._running[request_id] = state
            events.append(
                SchedulerEvent(
                    kind="prefill_progress",
                    request_id=request_id,
                    phase="prefill",
                    metrics={
                        "batch_size": len(self._running),
                        "queue_time_ms": state.queue_time_ms,
                        "cached_tokens": state.cached_tokens,
                    },
                )
            )
            self._run_pass(
                [state], events, lambda s=state: self._start_block_when_cached(s)
            )

    def _reusable_context(self, state: _DiffusionState) -> tuple[int, ...]:
        """Return the tokens to look up in the prefix cache.

        The cache never matches the last token, because a decoder must run it to
        predict the next one. A denoising pass runs a new block instead, so the
        block's first token takes that place and all finalized blocks can match.
        """

        return (*state.history, self._executor.mask_token_id)

    def _missing_pages(self, state: _DiffusionState, matched_tokens: int) -> int:
        """Return how many pages a request lacks to run to its last token.

        Pages running requests may still grow into stay promised to them.
        """

        capacity = self._cache_coordinator.kv_admission_capacity()
        if capacity is None:
            return 0
        free_pages, page_size = capacity
        promised = sum(
            running.total_blocks
            - self._cache_coordinator.length(running.cache_handle) // page_size
            for running in self._running.values()
        )
        needed = state.total_blocks - matched_tokens // page_size
        return needed + promised - free_pages

    def _apply(
        self,
        state: _DiffusionState,
        result: BlockResult,
        step_time_ms: int,
        batch_size: int,
        events: list[SchedulerEvent],
    ) -> None:
        assert state.block is not None
        if self._executor.mask_token_id not in state.block.tokens:
            state.refinements += 1
        final = self._is_final(state, result)
        state.block = replace(
            state.block, tokens=result.tokens, passes=state.block.passes + 1
        )
        timing = {"step_time_ms": step_time_ms, "batch_size": batch_size}
        if not final:
            events.append(
                SchedulerEvent(
                    kind="block_progress",
                    request_id=state.work.request_id,
                    phase="decode",
                    metrics=timing,
                )
            )
            return
        self._emit_block(state, timing, events, cached=not result.changed)

    def _is_final(self, state: _DiffusionState, result: BlockResult) -> bool:
        if self._executor.mask_token_id in result.tokens:
            return False
        return (
            not result.changed or state.refinements >= self._settings.refinement_steps
        )

    def _emit_block(
        self,
        state: _DiffusionState,
        timing: dict[str, int],
        events: list[SchedulerEvent],
        *,
        cached: bool,
    ) -> None:
        """Emit a final block and move on to the next one.

        ``cached`` is false when the refinement limit ended the block after a
        pass that still changed tokens; the block then goes through prefill so
        that the cache matches the emitted tokens.
        """

        assert state.block is not None
        metrics: dict[str, int] | None = timing
        ended = False
        for token_id in state.block.tokens[state.block.prompt_length :]:
            events.append(
                SchedulerEvent(
                    kind="token",
                    request_id=state.work.request_id,
                    token_id=token_id,
                    phase="decode",
                    metrics=metrics,
                )
            )
            metrics = None
            state.generated_tokens += 1
            ended = (
                token_id in self._terminal_token_ids
                or state.generated_tokens >= state.work.max_tokens
            )
            if ended:
                self.finish(state.work.request_id)
                return
        state.history += state.block.tokens
        state.block = None
        if cached:
            state.cached_tokens = len(state.history)
            self._start_block_when_cached(state)

    def _reap_cancelled(self, events: list[SchedulerEvent]) -> None:
        for request_id, state in (*self._waiting.items(), *self._running.items()):
            if state.cancel_requested_at is None:
                continue
            stage = "python_waiting" if request_id in self._waiting else "decode"
            self.finish(request_id)
            events.append(
                SchedulerEvent(
                    kind="cancelled",
                    request_id=request_id,
                    metrics={
                        "cancellation_stage": stage,
                        "cancellation_latency_ms": _elapsed_ms(
                            state.cancel_requested_at
                        ),
                    },
                )
            )

    def _metrics_event(
        self, phase: str, tokens: int, batch_size: int, started: float
    ) -> SchedulerEvent:
        return SchedulerEvent(
            kind="metrics",
            phase=phase,
            metrics={
                "phase": phase,
                "scheduled_tokens": tokens,
                "batch_size": batch_size,
                "waiting_requests": len(self._waiting),
                "running_requests": len(self._running),
                "scheduler_tick_latency_ms": max(1, _elapsed_ms(started)),
                "scheduling_policy": "fcfs",
                "forward_mode": phase,
                "physical_batch_size": batch_size,
                "model_forward_count": 1,
                "execution_mode": "serial",
                **self._cache_coordinator.metrics(),
            },
        )


def _elapsed_ms(started: float) -> int:
    return max(0, int((time.perf_counter() - started) * 1000))
