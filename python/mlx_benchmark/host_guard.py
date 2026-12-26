"""Detect host CPU, memory, swap, and thermal contention during benchmarks."""

from __future__ import annotations

import asyncio
import os
import platform
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

_MIB = 1024 * 1024
_PAGE_SIZE_RE = re.compile(r"page size of (\d+) bytes")
_VM_STAT_LINE_RE = re.compile(r'^"?([^":]+)"?:\s+(\d+)\.?$')
_SWAP_USED_RE = re.compile(
    r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGTP]?)", re.IGNORECASE
)
_MEM_FREE_RE = re.compile(r"System-wide memory free percentage:\s*(\d+)%")
_THERM_LIMIT_RE = re.compile(r"CPU_Speed_Limit\s*=\s*(\d+)")
_UNIT_MIB = {
    "": 1.0 / _MIB,
    "K": 1.0 / 1024.0,
    "M": 1.0,
    "G": 1024.0,
    "T": 1024.0 * 1024.0,
    "P": 1024.0 * 1024.0 * 1024.0,
}


@dataclass(frozen=True)
class HostGuardThresholds:
    """Contention limits checked before, during, and after benchmark trials."""

    enabled: bool = True
    max_load_ratio: float = 0.75
    min_memory_free_percent: int = 20
    max_swap_io_mib: float = 64.0
    max_swap_used_delta_mib: float = 128.0
    max_swap_rate_mib_s: float = 16.0
    min_cpu_speed_limit_percent: int = 100
    poll_interval_seconds: float = 2.0
    preflight_probe_seconds: float = 0.5

    @classmethod
    def from_environment(cls, *, enabled: bool | None = None) -> HostGuardThresholds:
        """Build thresholds from environment variables and an optional CLI override."""

        default_enabled = _parse_bool_env("MLX_AIR_BENCH_HOST_GUARD", True)
        resolved_enabled = default_enabled if enabled is None else enabled
        max_load_ratio = _parse_float_env("MLX_AIR_BENCH_MAX_LOAD_RATIO", 0.75, 0.0)
        if max_load_ratio <= 0.0:
            raise ValueError("MLX_AIR_BENCH_MAX_LOAD_RATIO must be positive")
        min_free = _parse_int_env("MLX_AIR_BENCH_MIN_FREE_MEMORY_PERCENT", 20, 0, 100)
        max_swap_io = _parse_float_env("MLX_AIR_BENCH_MAX_SWAP_IO_MIB", 64.0, 0.0)
        max_swap_delta = _parse_float_env(
            "MLX_AIR_BENCH_MAX_SWAP_USED_DELTA_MIB", 128.0, 0.0
        )
        max_swap_rate = _parse_float_env("MLX_AIR_BENCH_MAX_SWAP_RATE_MIB_S", 16.0, 0.0)
        min_cpu_speed = _parse_int_env(
            "MLX_AIR_BENCH_MIN_CPU_SPEED_LIMIT_PERCENT", 100, 1, 100
        )
        poll_seconds = _parse_float_env("MLX_AIR_BENCH_HOST_POLL_SECONDS", 2.0, 0.0)
        if poll_seconds <= 0.0:
            raise ValueError("MLX_AIR_BENCH_HOST_POLL_SECONDS must be positive")
        preflight_seconds = _parse_float_env(
            "MLX_AIR_BENCH_HOST_PREFLIGHT_SECONDS", 0.5, 0.0
        )
        return cls(
            enabled=resolved_enabled,
            max_load_ratio=max_load_ratio,
            min_memory_free_percent=min_free,
            max_swap_io_mib=max_swap_io,
            max_swap_used_delta_mib=max_swap_delta,
            max_swap_rate_mib_s=max_swap_rate,
            min_cpu_speed_limit_percent=min_cpu_speed,
            poll_interval_seconds=poll_seconds,
            preflight_probe_seconds=preflight_seconds,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable view of the active guard configuration."""

        return {
            "enabled": self.enabled,
            "max_load_ratio": self.max_load_ratio,
            "min_memory_free_percent": self.min_memory_free_percent,
            "max_swap_io_mib": self.max_swap_io_mib,
            "max_swap_used_delta_mib": self.max_swap_used_delta_mib,
            "max_swap_rate_mib_s": self.max_swap_rate_mib_s,
            "min_cpu_speed_limit_percent": self.min_cpu_speed_limit_percent,
            "poll_interval_seconds": self.poll_interval_seconds,
            "preflight_probe_seconds": self.preflight_probe_seconds,
        }


@dataclass(frozen=True)
class HostSnapshot:
    """Point-in-time host contention metrics."""

    recorded_at: str
    monotonic_ns: int
    cpu_count: int
    load_1m: float | None = None
    memory_free_percent: int | None = None
    swap_used_mib: float | None = None
    page_size_bytes: int | None = None
    swapins_pages: int | None = None
    swapouts_pages: int | None = None
    pageouts_pages: int | None = None
    cpu_speed_limit_percent: int | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dictionary representation."""

        return {
            "recorded_at": self.recorded_at,
            "monotonic_ns": self.monotonic_ns,
            "cpu_count": self.cpu_count,
            "load_1m": self.load_1m,
            "memory_free_percent": self.memory_free_percent,
            "swap_used_mib": self.swap_used_mib,
            "page_size_bytes": self.page_size_bytes,
            "swapins_pages": self.swapins_pages,
            "swapouts_pages": self.swapouts_pages,
            "pageouts_pages": self.pageouts_pages,
            "cpu_speed_limit_percent": self.cpu_speed_limit_percent,
        }


class HostContentionError(RuntimeError):
    """Raised when competing host load or memory pressure contaminates a run."""

    def __init__(
        self,
        reason: str,
        *,
        phase: str,
        health: dict[str, Any],
    ) -> None:
        super().__init__(f"host contention detected ({phase}): {reason}")
        self.reason = reason
        self.phase = phase
        self.health = health


def parse_vm_stat(text: str) -> tuple[int | None, int | None, int | None, int | None]:
    """Parse page size and swap/pageout counters from macOS ``vm_stat`` output."""

    page_match = _PAGE_SIZE_RE.search(text)
    page_size = int(page_match.group(1)) if page_match else None
    counters: dict[str, int] = {}
    for line in text.splitlines():
        match = _VM_STAT_LINE_RE.match(line.strip())
        if match:
            counters[match.group(1)] = int(match.group(2))
    return (
        page_size,
        counters.get("Swapins"),
        counters.get("Swapouts"),
        counters.get("Pageouts"),
    )


def parse_swap_usage_mib(text: str) -> float | None:
    """Parse used swap in MiB from macOS ``sysctl vm.swapusage`` output."""

    match = _SWAP_USED_RE.search(text)
    if not match:
        return None
    factor = _UNIT_MIB.get(match.group(2).upper())
    if factor is None:
        return None
    return round(float(match.group(1)) * factor, 2)


def parse_memory_free_percent(text: str) -> int | None:
    """Parse free memory percentage from macOS ``memory_pressure -Q`` output."""

    match = _MEM_FREE_RE.search(text)
    return int(match.group(1)) if match else None


def parse_cpu_speed_limit(text: str) -> int | None:
    """Parse ``CPU_Speed_Limit`` from macOS ``pmset -g therm`` output."""

    match = _THERM_LIMIT_RE.search(text)
    return int(match.group(1)) if match else None


def sample_host_snapshot() -> HostSnapshot:
    """Capture a lightweight host health snapshot."""

    try:
        load_1m: float | None = round(float(os.getloadavg()[0]), 3)
    except OSError:
        load_1m = None
    cpu_count = max(1, int(os.cpu_count() or 1))
    memory_free: int | None = None
    swap_used: float | None = None
    page_size: int | None = None
    swapins: int | None = None
    swapouts: int | None = None
    pageouts: int | None = None
    cpu_speed_limit: int | None = None
    if platform.system() == "Darwin":
        page_size, swapins, swapouts, pageouts = parse_vm_stat(_run_probe(["vm_stat"]))
        swap_used = parse_swap_usage_mib(_run_probe(["sysctl", "-n", "vm.swapusage"]))
        memory_free = parse_memory_free_percent(_run_probe(["memory_pressure", "-Q"]))
        cpu_speed_limit = parse_cpu_speed_limit(_run_probe(["pmset", "-g", "therm"]))
    return HostSnapshot(
        recorded_at=datetime.now(UTC).isoformat(),
        monotonic_ns=time.monotonic_ns(),
        cpu_count=cpu_count,
        load_1m=load_1m,
        memory_free_percent=memory_free,
        swap_used_mib=swap_used,
        page_size_bytes=page_size,
        swapins_pages=swapins,
        swapouts_pages=swapouts,
        pageouts_pages=pageouts,
        cpu_speed_limit_percent=cpu_speed_limit,
    )


class HostGuard:
    """Monitor host contention before, during, and after benchmark trials."""

    def __init__(
        self,
        thresholds: HostGuardThresholds,
        *,
        sampler: Callable[[], HostSnapshot] = sample_host_snapshot,
        sleeper: Callable[[float], None] = time.sleep,
    ) -> None:
        self.thresholds = thresholds
        self._sampler = sampler
        self._sleeper = sleeper

    @classmethod
    def from_environment(cls, *, enabled: bool | None = None) -> HostGuard:
        """Create a guard configured from environment variables and CLI flags."""

        return cls(HostGuardThresholds.from_environment(enabled=enabled))

    def evaluate(
        self,
        current: HostSnapshot,
        baseline: HostSnapshot | None = None,
        *,
        previous: HostSnapshot | None = None,
        check_rate: bool = False,
    ) -> tuple[str | None, dict[str, Any]]:
        """Evaluate point-in-time and delta host contention limits."""

        reasons: list[str] = []
        limits = self.thresholds
        load_limit = round(current.cpu_count * limits.max_load_ratio, 2)
        if current.load_1m is not None and current.load_1m > load_limit:
            reasons.append(
                f"CPU 1m load average {current.load_1m:.2f} exceeds {load_limit:.2f} "
                f"({limits.max_load_ratio:g}x {current.cpu_count} CPUs)"
            )
        if (
            current.memory_free_percent is not None
            and current.memory_free_percent < limits.min_memory_free_percent
        ):
            reasons.append(
                f"system-wide free memory {current.memory_free_percent}% is below "
                f"{limits.min_memory_free_percent}%"
            )
        if (
            current.cpu_speed_limit_percent is not None
            and current.cpu_speed_limit_percent < limits.min_cpu_speed_limit_percent
        ):
            reasons.append(
                f"thermal throttling active "
                f"(CPU_Speed_Limit={current.cpu_speed_limit_percent}% < "
                f"{limits.min_cpu_speed_limit_percent}%)"
            )

        swap_io_mib = _swap_pressure_mib(baseline, current)
        swap_used_delta_mib = _swap_used_delta_mib(baseline, current)
        elapsed_seconds = _elapsed_seconds(baseline, current)
        if baseline is not None:
            if check_rate and swap_io_mib is not None and elapsed_seconds > 0.0:
                rate = swap_io_mib / elapsed_seconds
                if rate > limits.max_swap_rate_mib_s:
                    reasons.append(
                        f"active swap I/O rate {rate:.1f} MiB/s exceeds "
                        f"{limits.max_swap_rate_mib_s:g} MiB/s"
                    )
            if (
                not check_rate
                and swap_io_mib is not None
                and swap_io_mib > limits.max_swap_io_mib
            ):
                reasons.append(
                    f"swap I/O {swap_io_mib:.1f} MiB during trial exceeds "
                    f"{limits.max_swap_io_mib:g} MiB"
                )
            if (
                swap_used_delta_mib is not None
                and swap_used_delta_mib > limits.max_swap_used_delta_mib
            ):
                reasons.append(
                    f"swap usage grew by {swap_used_delta_mib:.1f} MiB "
                    f"(to {current.swap_used_mib:.1f} MiB), exceeding "
                    f"{limits.max_swap_used_delta_mib:g} MiB"
                )

        if previous is not None:
            interval_swap = _swap_pressure_mib(previous, current)
            interval_seconds = _elapsed_seconds(previous, current)
            if interval_swap is not None and interval_seconds > 0.0:
                interval_rate = interval_swap / interval_seconds
                if interval_rate > limits.max_swap_rate_mib_s:
                    reasons.append(
                        f"active swap I/O spike {interval_rate:.1f} MiB/s exceeds "
                        f"{limits.max_swap_rate_mib_s:g} MiB/s"
                    )

        reason = "; ".join(reasons) if reasons else None
        health = {
            "enabled": limits.enabled,
            "contended": reason is not None,
            "reason": reason,
            "before": baseline.to_dict() if baseline is not None else None,
            "after": current.to_dict(),
            "swap_io_mib": swap_io_mib,
            "swap_used_delta_mib": swap_used_delta_mib,
            "elapsed_seconds": round(elapsed_seconds, 3)
            if baseline is not None
            else None,
        }
        return reason, health

    def check_preflight(self) -> HostSnapshot | None:
        """Check host idle state before starting servers or resuming a run."""

        if not self.thresholds.enabled:
            return None
        first = self._sampler()
        reason, health = self.evaluate(first)
        if reason is not None:
            raise HostContentionError(reason, phase="preflight", health=health)
        if self.thresholds.preflight_probe_seconds > 0.0:
            self._sleeper(self.thresholds.preflight_probe_seconds)
            second = self._sampler()
            reason, health = self.evaluate(second, first, check_rate=True)
            if reason is not None:
                raise HostContentionError(reason, phase="preflight", health=health)
            return second
        return first

    def check_trial_start(self, label: str) -> HostSnapshot | None:
        """Verify the host is clean right before one trial or setup phase."""

        if not self.thresholds.enabled:
            return None
        snapshot = self._sampler()
        reason, health = self.evaluate(snapshot)
        if reason is not None:
            raise HostContentionError(reason, phase=f"before:{label}", health=health)
        return snapshot

    def check_trial_end(self, baseline: HostSnapshot | None) -> dict[str, Any]:
        """Evaluate host health right after a trial completes."""

        if not self.thresholds.enabled or baseline is None:
            return {"enabled": False, "contended": False, "reason": None}
        current = self._sampler()
        _, health = self.evaluate(current, baseline)
        return health

    async def watch(self, baseline: HostSnapshot | None, label: str) -> None:
        """Poll host health during an active trial and raise immediately on contention."""

        if not self.thresholds.enabled or baseline is None:
            await asyncio.Future()
        previous = baseline
        while True:
            await asyncio.sleep(self.thresholds.poll_interval_seconds)
            current = await asyncio.to_thread(self._sampler)
            reason, health = self.evaluate(current, baseline, previous=previous)
            if reason is not None:
                raise HostContentionError(
                    reason, phase=f"during:{label}", health=health
                )
            previous = current


def _swap_pressure_mib(
    before: HostSnapshot | None, after: HostSnapshot
) -> float | None:
    """Return active swap pressure in MiB, ignoring pure swap-file reclamation."""

    if before is None:
        return None
    page_size = after.page_size_bytes or before.page_size_bytes
    if (
        page_size is None
        or before.swapins_pages is None
        or before.swapouts_pages is None
        or after.swapins_pages is None
        or after.swapouts_pages is None
    ):
        return None
    swapin_pages = max(0, after.swapins_pages - before.swapins_pages)
    swapout_pages = max(0, after.swapouts_pages - before.swapouts_pages)
    swap_used_delta = _swap_used_delta_mib(before, after)
    if swapout_pages == 0 and (swap_used_delta is None or swap_used_delta <= 0.0):
        return 0.0
    return round((swapin_pages + swapout_pages) * page_size / _MIB, 2)


def _swap_used_delta_mib(
    before: HostSnapshot | None, after: HostSnapshot
) -> float | None:
    if before is None or before.swap_used_mib is None or after.swap_used_mib is None:
        return None
    return round(after.swap_used_mib - before.swap_used_mib, 2)


def _elapsed_seconds(before: HostSnapshot | None, after: HostSnapshot) -> float:
    if before is None:
        return 0.0
    return max(0.0, (after.monotonic_ns - before.monotonic_ns) / 1e9)


def _run_probe(command: list[str]) -> str:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout.strip() or completed.stderr.strip()


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (0/1/true/false), got {raw!r}")


def _parse_float_env(name: str, default: float, minimum: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be a number, got {raw!r}") from error
    if value < minimum:
        raise ValueError(f"{name} must be at least {minimum:g}, got {value:g}")
    return value


def _parse_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}, got {value}")
    return value
