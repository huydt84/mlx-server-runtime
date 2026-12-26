"""Tests for benchmark host-contention detection, live abort, and resume."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from mlx_benchmark.host_guard import (
    HostContentionError,
    HostGuard,
    HostGuardThresholds,
    HostSnapshot,
    parse_cpu_speed_limit,
    parse_memory_free_percent,
    parse_swap_usage_mib,
    parse_vm_stat,
)
from mlx_benchmark.loadgen import _run_with_watchdog
from mlx_benchmark.resume import load_unfinished_run
from mlx_benchmark.runner import _is_valid_trial, _validate_completed_trial

_VM_STAT_SAMPLE = """
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   180998.
Pageouts:                                     139044.
Swapins:                                    33388376.
Swapouts:                                   45601285.
"""


def _snapshot(
    *,
    t_sec: float = 0.0,
    cpu_count: int = 12,
    load_1m: float = 2.5,
    memory_free_percent: int = 70,
    swap_used_mib: float = 4096.0,
    swapins_pages: int = 1_000,
    swapouts_pages: int = 2_000,
    cpu_speed_limit_percent: int | None = None,
) -> HostSnapshot:
    return HostSnapshot(
        recorded_at="2026-12-27T00:00:00+00:00",
        monotonic_ns=int(t_sec * 1e9),
        cpu_count=cpu_count,
        load_1m=load_1m,
        memory_free_percent=memory_free_percent,
        swap_used_mib=swap_used_mib,
        page_size_bytes=16384,
        swapins_pages=swapins_pages,
        swapouts_pages=swapouts_pages,
        pageouts_pages=0,
        cpu_speed_limit_percent=cpu_speed_limit_percent,
    )


def test_macos_probe_parsers_handle_real_outputs() -> None:
    assert parse_vm_stat(_VM_STAT_SAMPLE) == (16384, 33388376, 45601285, 139044)
    assert parse_swap_usage_mib(
        "total = 11264.00M  used = 9874.12M  free = 1389.88M  (encrypted)"
    ) == pytest.approx(9874.12)
    assert parse_swap_usage_mib(
        "total = 2.00G  used = 1.50G  free = 0.50G"
    ) == pytest.approx(1536.0)
    assert (
        parse_memory_free_percent(
            "The system has 25769803776.\nSystem-wide memory free percentage: 67%"
        )
        == 67
    )
    assert parse_cpu_speed_limit("Note: No CPU power status has been recorded") is None
    assert parse_cpu_speed_limit("CPU_Speed_Limit \t= 80") == 80


def test_thresholds_parse_environment_and_reject_invalid_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLX_AIR_BENCH_HOST_GUARD", "1")
    monkeypatch.setenv("MLX_AIR_BENCH_MAX_LOAD_RATIO", "0.5")
    monkeypatch.setenv("MLX_AIR_BENCH_MIN_FREE_MEMORY_PERCENT", "30")
    monkeypatch.setenv("MLX_AIR_BENCH_MAX_SWAP_IO_MIB", "32")
    monkeypatch.setenv("MLX_AIR_BENCH_HOST_POLL_SECONDS", "1.5")

    parsed = HostGuardThresholds.from_environment()
    assert parsed.enabled is True
    assert parsed.max_load_ratio == 0.5
    assert parsed.min_memory_free_percent == 30
    assert parsed.max_swap_io_mib == 32.0
    assert parsed.poll_interval_seconds == 1.5
    assert HostGuardThresholds.from_environment(enabled=False).enabled is False

    monkeypatch.setenv("MLX_AIR_BENCH_MAX_LOAD_RATIO", "0")
    with pytest.raises(ValueError, match="MAX_LOAD_RATIO"):
        HostGuardThresholds.from_environment()


def test_idle_preexisting_swap_is_clean_while_active_contention_triggers() -> None:
    guard = HostGuard(HostGuardThresholds())
    before = _snapshot(t_sec=0.0, load_1m=3.1, swap_used_mib=8192.0)
    clean_after = _snapshot(
        t_sec=10.0,
        load_1m=3.4,
        swap_used_mib=8192.0,
        swapins_pages=1_020,
        swapouts_pages=2_020,
    )
    reason, health = guard.evaluate(clean_after, before)
    assert reason is None
    assert health["contended"] is False

    cpu_spike = _snapshot(t_sec=10.0, load_1m=18.2)
    reason, health = guard.evaluate(cpu_spike, before)
    assert reason is not None and "load average" in reason
    assert health["contended"] is True

    low_mem = _snapshot(t_sec=10.0, memory_free_percent=12)
    reason, _ = guard.evaluate(low_mem, before)
    assert reason is not None and "free memory" in reason

    throttled = _snapshot(t_sec=10.0, cpu_speed_limit_percent=75)
    reason, _ = guard.evaluate(throttled, before)
    assert reason is not None and "thermal throttling" in reason

    swap_thrash = _snapshot(
        t_sec=10.0,
        swapins_pages=1_000 + 3_000,
        swapouts_pages=2_000 + 3_000,
    )
    reason, health = guard.evaluate(swap_thrash, before)
    assert reason is not None and "swap I/O" in reason
    assert health["swap_io_mib"] == pytest.approx(93.75)

    swap_reclaim = _snapshot(
        t_sec=10.0,
        load_1m=2.9,
        memory_free_percent=41,
        swap_used_mib=8192.0 - 136.0,
        swapins_pages=1_000 + 7_632,
        swapouts_pages=2_000,
    )
    reason, health = guard.evaluate(swap_reclaim, before)
    assert reason is None
    assert health["contended"] is False
    assert health["swap_io_mib"] == 0.0

    swap_growth = _snapshot(t_sec=10.0, swap_used_mib=8192.0 + 256.0)
    reason, health = guard.evaluate(swap_growth, before)
    assert reason is not None and "swap usage grew" in reason
    assert health["swap_used_delta_mib"] == pytest.approx(256.0)


def test_preflight_detects_active_swap_rate() -> None:
    samples = iter(
        [
            _snapshot(t_sec=0.0, swapins_pages=1_000, swapouts_pages=2_000),
            _snapshot(t_sec=0.5, swapins_pages=1_800, swapouts_pages=2_800),
        ]
    )
    slept: list[float] = []
    guard = HostGuard(
        HostGuardThresholds(preflight_probe_seconds=0.5, max_swap_rate_mib_s=16.0),
        sampler=lambda: next(samples),
        sleeper=slept.append,
    )

    with pytest.raises(HostContentionError, match="active swap I/O rate") as exc:
        guard.check_preflight()
    assert exc.value.phase == "preflight"
    assert slept == [0.5]


def test_mid_trial_watchdog_cancels_slow_trial_immediately() -> None:
    baseline = _snapshot(t_sec=0.0, load_1m=2.5)
    polls = iter(
        [
            _snapshot(t_sec=0.02, load_1m=3.0),
            _snapshot(t_sec=0.04, load_1m=19.5),
        ]
    )
    guard = HostGuard(
        HostGuardThresholds(poll_interval_seconds=0.02),
        sampler=lambda: next(polls),
    )
    cancelled = False

    async def slow_trial() -> str:
        nonlocal cancelled
        try:
            await asyncio.sleep(10.0)
            return "finished"
        except asyncio.CancelledError:
            cancelled = True
            raise

    with pytest.raises(HostContentionError, match="during:context_60k_c1 trial 0"):
        asyncio.run(
            _run_with_watchdog(
                slow_trial(),
                guard.watch(baseline, "context_60k_c1 trial 0"),
            )
        )
    assert cancelled is True


def test_contended_trial_fails_validation_and_is_dropped_on_resume(
    tmp_path: Path,
) -> None:
    configuration: dict[str, Any] = {
        "suite": "long_context",
        "models": [{"name": "packed_tiled", "cold_cache_allowance_tokens": 0}],
        "workloads": [
            {
                "name": "context_30k_c1",
                "requests_per_trial": 1,
                "load_mode": "sequential",
                "concurrency": 1,
                "streaming": True,
            }
        ],
    }

    def make_trial(trial_index: int, *, contended: bool) -> dict[str, Any]:
        return {
            "round": 1,
            "model": "packed_tiled",
            "runtime_configuration": "long_kv4",
            "workload_name": "context_30k_c1",
            "trial_index": trial_index,
            "load_mode": "sequential",
            "configured_concurrency": 1,
            "maximum_observed_in_flight": 1,
            "streaming": True,
            "cache_state": "cold",
            "request_count": 1,
            "success_count": 1,
            "error_count": 0,
            "runtime_metrics": {
                "mlx_requests_total": {"before": 0.0, "after": 1.0, "delta": 1.0}
            },
            "host_health": {
                "enabled": True,
                "contended": contended,
                "reason": "swap I/O 240.0 MiB during trial exceeds 64 MiB"
                if contended
                else None,
            },
            "requests": [
                {
                    "workload_name": "context_30k_c1",
                    "trial_index": trial_index,
                    "request_index": 0,
                    "request_order": trial_index,
                    "status": "succeeded",
                    "prompt_tokens": 100,
                    "completion_tokens": 16,
                    "total_tokens": 116,
                    "cached_tokens": 0,
                    "output_sha256": "abc123",
                    "submitted_monotonic_ns": 10,
                    "first_byte_monotonic_ns": 20,
                    "first_token_monotonic_ns": 30,
                    "final_token_monotonic_ns": 40,
                    "completed_monotonic_ns": 50,
                }
            ],
        }

    clean = make_trial(0, contended=False)
    dirty = make_trial(1, contended=True)
    assert _is_valid_trial(configuration, clean) is True
    assert _is_valid_trial(configuration, dirty) is False

    check_target: dict[str, Any] = {
        "configuration": configuration,
        "validation_failures": [],
    }
    _validate_completed_trial(check_target, dirty)
    assert check_target["validation_failures"][0]["code"] == "host_contention"

    saved = {
        "command": "run",
        "status": "failed",
        "failure_stage": "host_contention",
        "error": {"kind": "host_contention", "message": "swap I/O spike"},
        "configuration": configuration,
        "versions": {"distribution_sha256": "digest-1"},
        "host": {"machine": "arm64", "processor": "arm"},
        "processes": [],
        "trials": [clean, dirty],
        "host_guard": {"enabled": True},
        "host_contention_events": [{"phase": "after:context_30k_c1 trial 1"}],
    }
    (tmp_path / "results.json").write_text(json.dumps(saved), encoding="utf-8")
    fresh = {
        "configuration": configuration,
        "versions": {"distribution_sha256": "digest-1"},
        "host": {"machine": "arm64", "processor": "arm"},
        "host_guard": {"enabled": True},
    }

    resumed = load_unfinished_run(
        tmp_path,
        fresh,
        lambda trial: _is_valid_trial(configuration, trial),
        "2026-12-27T01:00:00+00:00",
    )
    assert resumed["status"] == "running"
    assert len(resumed["trials"]) == 1
    assert resumed["trials"][0]["trial_index"] == 0
    assert resumed["resumptions"][0]["kept_trials"] == 1
    assert resumed["resumptions"][0]["dropped_trials"] == 1
    assert len(resumed["host_contention_events"]) == 1
