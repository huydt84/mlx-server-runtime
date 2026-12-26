"""Continue an unfinished benchmark run from its saved results."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path
from typing import Any

_RUN_SPECIFIC_CONFIGURATION = ("base_url", "benchmark_config", "output_directory")
_MEASURED_PACKAGES = ("mlx_worker", "mlx_benchmark")
_MEASURED_SUFFIXES = (".py", ".metal")

TrialKey = tuple[int, str, str, str, int]


class ResumeError(ValueError):
    """A saved run cannot be continued."""


def distribution_digest(gateway: Path) -> str:
    """Return a digest of the gateway and the Python sources being measured."""

    digest = hashlib.sha256(gateway.read_bytes())
    for package in _MEASURED_PACKAGES:
        spec = find_spec(package)
        for location in (spec.submodule_search_locations or ()) if spec else ():
            root = Path(location)
            for path in sorted(root.rglob("*")):
                if path.suffix in _MEASURED_SUFFIXES:
                    digest.update(f"{package}/{path.relative_to(root)}\0".encode())
                    digest.update(path.read_bytes())
    return digest.hexdigest()


def trial_key(trial: dict[str, Any]) -> TrialKey:
    """Return what identifies one trial within a run."""

    return (
        int(trial["round"]),
        str(trial["model"]),
        str(trial["runtime_configuration"]),
        str(trial["workload_name"]),
        int(trial["trial_index"]),
    )


def load_unfinished_run(
    run_directory: Path,
    fresh: dict[str, Any],
    is_valid: Callable[[dict[str, Any]], bool],
    resumed_at: str,
) -> dict[str, Any]:
    """Load a saved run and drop what has to be measured again.

    Trials are kept up to the first one that fails validation, so the recorded
    request order stays contiguous.

    Args:
        run_directory: Directory of the saved run.
        fresh: Results a new run with the same arguments would start from.
        is_valid: Whether a saved trial still meets the measurement contract.
        resumed_at: Timestamp recorded for this continuation.

    Returns:
        The saved results, ready for the remaining trials.

    Raises:
        ResumeError: If the run is missing, finished, still running, or was
            measured with another configuration, distribution, or host.
    """

    path = run_directory / "results.json"
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ResumeError(f"cannot read {path}: {error}") from error
    if saved.get("command") != "run":
        raise ResumeError(f"{path} is not an mlx-air bench run result")
    if saved["status"] == "succeeded":
        raise ResumeError(f"{path} already succeeded")
    _require_stopped_server(saved)
    _require_same_measurement(saved, fresh)

    kept: list[dict[str, Any]] = []
    for trial in saved["trials"]:
        if not is_valid(trial):
            break
        kept.append(trial)
    saved.setdefault("resumptions", []).append(
        {
            "resumed_at": resumed_at,
            "kept_trials": len(kept),
            "dropped_trials": len(saved["trials"]) - len(kept),
            "previous_status": saved["status"],
            "previous_error": saved["error"],
            "host": fresh["host"],
        }
    )
    saved.update(
        status="running",
        error=None,
        completed_at=None,
        analysis=None,
        trials=kept,
        validation_failures=[],
        host_guard=fresh.get("host_guard"),
    )
    return saved


def _require_stopped_server(saved: dict[str, Any]) -> None:
    for process in saved["processes"]:
        if process["stopped_at"] is None and _is_running(int(process["pid"])):
            raise ResumeError(
                f"the run's server is still running as process {process['pid']}"
            )


def _is_running(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _require_same_measurement(saved: dict[str, Any], fresh: dict[str, Any]) -> None:
    if _comparable(saved["configuration"]) != _comparable(fresh["configuration"]):
        raise ResumeError("the saved run used another suite or configuration")
    digest = saved["versions"].get("distribution_sha256")
    if digest is None or digest != fresh["versions"]["distribution_sha256"]:
        raise ResumeError("the saved run measured another MLX Air distribution")
    if any(
        saved["host"][key] != fresh["host"][key] for key in ("machine", "processor")
    ):
        raise ResumeError("the saved run was measured on another host")


def _comparable(configuration: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in configuration.items()
        if key not in _RUN_SPECIFIC_CONFIGURATION
    }
