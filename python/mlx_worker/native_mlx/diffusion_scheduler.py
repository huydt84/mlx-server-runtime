"""Scheduler that generates text one denoised block at a time."""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from .cache_coordinator import NativeCacheCoordinator
from .diffusion_executor import BlockResult, BlockWork, DiffusionExecutor
from .interfaces import BatchExecutionError, SchedulableRequest, SchedulerEvent


@dataclass
class _DiffusionState:
    """One request's finished tokens and the block being denoised."""

    work: SchedulableRequest
    history: tuple[int, ...]
    block: BlockWork
    generated_tokens: int = 0
    refinements: int = 0
    running_started_at: float | None = None
    cancel_requested_at: float | None = None

    @property
    def prompt_remaining(self) -> int:
        """Prompt tokens at the start of the active block."""

        return self.block.prompt_length


class BlockDiffusionScheduler:
    """Denoise the active block of every running request together.

    A tick runs one pass. Tokens reach the client only when their block is
    final, because any pass may still rewrite them.
    """

    def __init__(
        self,
        executor: DiffusionExecutor,
        cache_coordinator: NativeCacheCoordinator,
        *,
        max_batch_size: int,
        terminal_token_ids: tuple[int, ...] = (),
    ) -> None:
        if max_batch_size <= 0:
            raise ValueError("block-diffusion batch size must be positive")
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
        whole = len(request.prompt_token_ids) // self._settings.block_size
        start = whole * self._settings.block_size
        history = request.prompt_token_ids[:start]
        self._waiting[request.request_id] = _DiffusionState(
            work=request,
            history=history,
            block=self._new_block(request, history, request.prompt_token_ids[start:]),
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

        self._waiting.pop(request_id, None)
        self._running.pop(request_id, None)

    def tick(self) -> tuple[SchedulerEvent, ...]:
        """Admit requests, run one denoising pass, and emit finished blocks."""

        events: list[SchedulerEvent] = []
        self._reap_cancelled(events)
        self._admit(events)
        states = tuple(self._running.values())
        if not states:
            return tuple(events)
        started = time.perf_counter()
        try:
            results = self._executor.denoise(tuple(state.block for state in states))
        except BatchExecutionError as exc:
            events.extend(
                SchedulerEvent(
                    kind="execution_error",
                    request_id=state.work.request_id,
                    error_code=exc.code,
                    message=str(exc),
                )
                for state in states
            )
            for state in states:
                self.finish(state.work.request_id)
            return tuple(events)
        step_time_ms = _elapsed_ms(started)
        for state, result in zip(states, results, strict=True):
            self._apply(state, result, step_time_ms, len(states), events)
        events.append(self._metrics_event(len(states), started))
        return tuple(events)

    def idle(self) -> bool:
        """Return whether no request is queued or running."""

        return not self._waiting and not self._running

    def benchmark_reset(
        self, *, clear_cache: bool, reset_counters: bool
    ) -> dict[str, Any]:
        """Reset idle cache state without rebuilding the executor."""

        if not self.idle():
            raise RuntimeError("benchmark reset requires an idle scheduler")
        return self._cache_coordinator.reset(
            clear_cache=clear_cache, reset_counters=reset_counters
        )

    def close(self) -> None:
        """Drop every request."""

        for request_id in (*self._waiting, *self._running):
            self.finish(request_id)

    def _new_block(
        self,
        request: SchedulableRequest,
        history: tuple[int, ...],
        prompt_tail: tuple[int, ...] = (),
    ) -> BlockWork:
        undecided = self._settings.block_size - len(prompt_tail)
        return BlockWork(
            request_id=request.request_id,
            history=history,
            tokens=prompt_tail + (self._executor.mask_token_id,) * undecided,
            prompt_length=len(prompt_tail),
            passes=0,
            sampling=request.sampling,
        )

    def _admit(self, events: list[SchedulerEvent]) -> None:
        while self._waiting and len(self._running) < self._max_batch_size:
            request_id, state = self._waiting.popitem(last=False)
            state.running_started_at = time.perf_counter()
            self._running[request_id] = state
            wait_ms = int((state.running_started_at - state.work.enqueued_at) * 1000)
            events.append(
                SchedulerEvent(
                    kind="prefill_progress",
                    request_id=request_id,
                    phase="prefill",
                    metrics={
                        "batch_size": len(self._running),
                        "queue_time_ms": wait_ms,
                    },
                )
            )

    def _apply(
        self,
        state: _DiffusionState,
        result: BlockResult,
        step_time_ms: int,
        batch_size: int,
        events: list[SchedulerEvent],
    ) -> None:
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
        self._emit_block(state, timing, events)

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
    ) -> None:
        metrics: dict[str, int] | None = timing
        ended = False
        for token_id in state.block.tokens[state.prompt_remaining :]:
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
        state.block = self._new_block(state.work, state.history)
        state.refinements = 0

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

    def _metrics_event(self, batch_size: int, started: float) -> SchedulerEvent:
        return SchedulerEvent(
            kind="metrics",
            phase="decode",
            metrics={
                "phase": "decode",
                "scheduled_tokens": batch_size * self._settings.block_size,
                "batch_size": batch_size,
                "waiting_requests": len(self._waiting),
                "running_requests": len(self._running),
                "scheduler_tick_latency_ms": max(1, _elapsed_ms(started)),
                "scheduling_policy": "fcfs",
                "forward_mode": "decode",
                "physical_batch_size": batch_size,
                "model_forward_count": 1,
                "execution_mode": "serial",
                **self._cache_coordinator.metrics(),
            },
        )


def _elapsed_ms(started: float) -> int:
    return max(0, int((time.perf_counter() - started) * 1000))
