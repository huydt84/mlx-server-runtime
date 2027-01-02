"""Compare metrics and output parity between two benchmark result runs."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

_INVOCATION_DIRECTORY_ENV = "MLX_AIR_INVOCATION_DIRECTORY"
_BENCHMARK_EXECUTION_FAILURE = 50


def resolve_result_path(raw_path: str) -> Path:
    """Resolve a benchmark run directory or ``results.json`` path.

    Args:
        raw_path: Directory containing ``results.json`` or direct JSON file path.

    Returns:
        Absolute path to the resolved ``results.json`` file.

    Raises:
        ValueError: If the path does not point to an existing ``results.json``.
    """
    invocation = Path(os.environ.get(_INVOCATION_DIRECTORY_ENV, os.getcwd()))
    candidate = Path(raw_path).expanduser()
    resolved = candidate if candidate.is_absolute() else invocation / candidate
    if resolved.is_dir():
        resolved = resolved / "results.json"
    if not resolved.is_file():
        raise ValueError(f"benchmark result file does not exist: {resolved}")
    return resolved


def load_result(path: Path) -> dict[str, Any]:
    """Load and minimally validate one ``results.json`` document."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"failed to read {path}: {error}") from error
    if not isinstance(data, dict):
        raise ValueError(f"benchmark result must be a JSON object: {path}")
    if not isinstance(data.get("analysis"), dict) or not isinstance(
        data["analysis"].get("metrics"), list
    ):
        raise ValueError(f"benchmark result is missing analysis.metrics: {path}")
    if not isinstance(data.get("trials"), list):
        raise ValueError(f"benchmark result is missing trials: {path}")
    return data


def compare_results(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    primary_only: bool = False,
    max_rel_l2: float | None = None,
) -> dict[str, Any]:
    """Compute metric deltas and request-level parity between two runs.

    Args:
        baseline: Parsed baseline ``results.json`` payload.
        candidate: Parsed candidate ``results.json`` payload.
        baseline_label: Human-readable baseline path or label.
        candidate_label: Human-readable candidate path or label.
        primary_only: Include only each workload's primary metric row.
        max_rel_l2: Optional relative L2 tolerance for numeric ``output_values``.

    Returns:
        Structured comparison payload containing metric deltas, parity rows,
        warnings, and an overall ``parity_ok`` flag.
    """
    warnings = _configuration_warnings(baseline, candidate)
    metric_rows, missing_metrics = _compare_metrics(
        baseline, candidate, primary_only=primary_only
    )
    parity_rows = _compare_parity(baseline, candidate, max_rel_l2=max_rel_l2)

    parity_ok = not missing_metrics and all(row["parity_ok"] for row in parity_rows)
    return {
        "baseline": {
            "label": baseline_label,
            "run_id": baseline.get("run_id"),
            "status": baseline.get("status"),
            "suite": _config_field(baseline, "suite"),
            "focus": _config_field(baseline, "focus"),
        },
        "candidate": {
            "label": candidate_label,
            "run_id": candidate.get("run_id"),
            "status": candidate.get("status"),
            "suite": _config_field(candidate, "suite"),
            "focus": _config_field(candidate, "focus"),
        },
        "warnings": warnings,
        "missing_metrics": missing_metrics,
        "metrics": metric_rows,
        "parity": parity_rows,
        "parity_ok": parity_ok,
    }


def render_comparison_markdown(comparison: dict[str, Any]) -> str:
    """Render a structured benchmark comparison as Markdown."""
    base = comparison["baseline"]
    cand = comparison["candidate"]
    lines = [
        "# MLX Air Benchmark Comparison",
        "",
        f"- Baseline: `{base['label']}` (`{base['suite']}` / `{base['focus']}`, status `{base['status']}`)",
        f"- Candidate: `{cand['label']}` (`{cand['suite']}` / `{cand['focus']}`, status `{cand['status']}`)",
        f"- Parity: `{'PASS' if comparison['parity_ok'] else 'DIFF'}`",
    ]
    if comparison["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in comparison["warnings"])

    lines.extend(
        [
            "",
            "## Metrics",
            "",
            (
                "Lower latency (`ms`) is better; higher throughput "
                "(`tokens/s`, `requests/s`, `audio s/s`) is better. "
                "**Bold** rows are each workload's primary metric."
            ),
            "",
            "| model | runtime | workload | metric | baseline | candidate | delta | speedup | verdict |",
            "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in comparison["metrics"]:
        metric = f"{row['metric']} ({row['unit']})"
        if row["primary"]:
            metric = f"**{metric}**"
        delta_pct = (
            "—" if row["delta_percent"] is None else f"{row['delta_percent']:+.2f}%"
        )
        speedup = "—" if row["speedup"] is None else f"{row['speedup']:.2f}x"
        lines.append(
            f"| {row['model']} | {row['runtime_configuration']} | {row['workload']} | "
            f"{metric} | {row['baseline_mean']:.3f} | {row['candidate_mean']:.3f} | "
            f"{delta_pct} | {speedup} | {row['verdict']} |"
        )

    if comparison["missing_metrics"]:
        lines.extend(["", "## Unmatched Metrics", ""])
        lines.extend(f"- {item}" for item in comparison["missing_metrics"])

    lines.extend(
        [
            "",
            "## Input & Output Parity",
            "",
            "| model | runtime | workload | matched | prompt match | sha256 match | token match | max abs diff | rel L2 | status |",
            "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for row in comparison["parity"]:
        max_abs = "—" if row["max_abs_diff"] is None else f"{row['max_abs_diff']:.6g}"
        rel_l2 = "—" if row["max_rel_l2"] is None else f"{row['max_rel_l2']:.6g}"
        total = row["matched_requests"]
        lines.append(
            f"| {row['model']} | {row['runtime_configuration']} | {row['workload']} | "
            f"{total} | {row['prompt_matches']}/{total} | "
            f"{row['output_sha256_matches']}/{total} | "
            f"{row['token_count_matches']}/{total} | "
            f"{max_abs} | {rel_l2} | "
            f"{'PASS' if row['parity_ok'] else 'DIFF'} |"
        )
    return "\n".join(lines) + "\n"


def run_compare(arguments: Any) -> int:
    """Execute ``mlx-air bench compare`` from parsed CLI arguments."""
    try:
        baseline_path = resolve_result_path(arguments.baseline)
        candidate_path = resolve_result_path(arguments.candidate)
        baseline = load_result(baseline_path)
        candidate = load_result(candidate_path)
        comparison = compare_results(
            baseline,
            candidate,
            baseline_label=str(baseline_path),
            candidate_label=str(candidate_path),
            primary_only=bool(arguments.primary_only),
            max_rel_l2=arguments.max_rel_l2,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return _BENCHMARK_EXECUTION_FAILURE

    if arguments.format == "json":
        print(json.dumps(comparison, indent=2, sort_keys=True))
    else:
        print(render_comparison_markdown(comparison), end="")

    if arguments.require_parity and not comparison["parity_ok"]:
        return _BENCHMARK_EXECUTION_FAILURE
    return 0


def _config_field(result: dict[str, Any], field: str) -> Any:
    configuration = result.get("configuration")
    if isinstance(configuration, dict):
        return configuration.get(field)
    return None


def _configuration_warnings(
    baseline: dict[str, Any], candidate: dict[str, Any]
) -> list[str]:
    warnings: list[str] = []
    for field in ("suite", "focus"):
        base_value = _config_field(baseline, field)
        cand_value = _config_field(candidate, field)
        if base_value != cand_value:
            warnings.append(
                f"configuration {field} differs: baseline={base_value!r}, candidate={cand_value!r}"
            )
    for label, payload in (("baseline", baseline), ("candidate", candidate)):
        if payload.get("status") != "succeeded":
            warnings.append(f"{label} status is {payload.get('status')!r}")
    return warnings


def _metric_key(entry: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        str(entry.get("model", "")),
        str(entry.get("runtime_configuration", "")),
        str(entry.get("workload", "")),
        str(entry.get("metric", "")),
    )


def _compare_metrics(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    primary_only: bool,
) -> tuple[list[dict[str, Any]], list[str]]:
    base_map = {_metric_key(item): item for item in baseline["analysis"]["metrics"]}
    cand_map = {_metric_key(item): item for item in candidate["analysis"]["metrics"]}

    rows: list[dict[str, Any]] = []
    missing: list[str] = []

    for key, base_entry in base_map.items():
        if primary_only and not base_entry.get("primary"):
            continue
        cand_entry = cand_map.get(key)
        if cand_entry is None:
            missing.append(f"missing in candidate: {' / '.join(key)}")
            continue
        base_mean = float(base_entry["mean"])
        cand_mean = float(cand_entry["mean"])
        better_direction = str(base_entry.get("better_direction", "lower"))
        delta = cand_mean - base_mean
        delta_percent = (delta / base_mean * 100.0) if base_mean != 0.0 else None
        speedup = _speedup(base_mean, cand_mean, better_direction)
        verdict = _verdict(base_mean, cand_mean, better_direction)
        rows.append(
            {
                "model": key[0],
                "runtime_configuration": key[1],
                "workload": key[2],
                "metric": key[3],
                "unit": str(base_entry.get("unit", "")),
                "primary": bool(base_entry.get("primary", False)),
                "better_direction": better_direction,
                "baseline_mean": base_mean,
                "candidate_mean": cand_mean,
                "delta": delta,
                "delta_percent": delta_percent,
                "speedup": speedup,
                "verdict": verdict,
            }
        )

    for key, cand_entry in cand_map.items():
        if primary_only and not cand_entry.get("primary"):
            continue
        if key not in base_map:
            missing.append(f"missing in baseline: {' / '.join(key)}")

    return rows, missing


def _speedup(
    baseline_mean: float, candidate_mean: float, better_direction: str
) -> float | None:
    if baseline_mean <= 0.0 or candidate_mean <= 0.0:
        return None
    if better_direction == "higher":
        return candidate_mean / baseline_mean
    return baseline_mean / candidate_mean


def _verdict(baseline_mean: float, candidate_mean: float, better_direction: str) -> str:
    if math.isclose(baseline_mean, candidate_mean, rel_tol=1e-12, abs_tol=1e-12):
        return "unchanged"
    if better_direction == "higher":
        return "better" if candidate_mean > baseline_mean else "worse"
    return "better" if candidate_mean < baseline_mean else "worse"


def _index_requests(
    result: dict[str, Any],
) -> dict[tuple[str, str, str], dict[tuple[int, int, int], dict[str, Any]]]:
    indexed: dict[tuple[str, str, str], dict[tuple[int, int, int], dict[str, Any]]] = {}
    for trial in result["trials"]:
        group_key = (
            str(trial.get("model", "")),
            str(trial.get("runtime_configuration", "")),
            str(trial.get("workload_name", "")),
        )
        round_index = int(trial.get("round", 0))
        trial_index = int(trial.get("trial_index", 0))
        group = indexed.setdefault(group_key, {})
        for position, request in enumerate(trial.get("requests", [])):
            request_index = int(request.get("request_index", position))
            group[(round_index, trial_index, request_index)] = request
    return indexed


def _compare_parity(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_rel_l2: float | None,
) -> list[dict[str, Any]]:
    base_groups = _index_requests(baseline)
    cand_groups = _index_requests(candidate)
    all_groups = list(dict.fromkeys([*base_groups.keys(), *cand_groups.keys()]))

    rows: list[dict[str, Any]] = []
    for group_key in all_groups:
        base_requests = base_groups.get(group_key, {})
        cand_requests = cand_groups.get(group_key, {})
        shared_keys = sorted(base_requests.keys() & cand_requests.keys())
        base_only = len(base_requests.keys() - cand_requests.keys())
        cand_only = len(cand_requests.keys() - base_requests.keys())

        prompt_matches = 0
        sha_matches = 0
        sha_missing = 0
        token_matches = 0
        numeric_pairs = 0
        max_abs_diff: float | None = None
        max_rel_l2_observed: float | None = None

        for req_key in shared_keys:
            base_req = base_requests[req_key]
            cand_req = cand_requests[req_key]

            base_prompt = base_req.get("prompt_sha256")
            cand_prompt = cand_req.get("prompt_sha256")
            if isinstance(base_prompt, str) and base_prompt == cand_prompt:
                prompt_matches += 1

            base_sha = base_req.get("output_sha256")
            cand_sha = cand_req.get("output_sha256")
            if (
                not isinstance(base_sha, str)
                or not base_sha
                or not isinstance(cand_sha, str)
                or not cand_sha
            ):
                sha_missing += 1
            elif base_sha == cand_sha:
                sha_matches += 1

            if base_req.get("completion_tokens") == cand_req.get("completion_tokens"):
                token_matches += 1

            numeric = _numeric_diff(
                base_req.get("output_values"), cand_req.get("output_values")
            )
            if numeric is not None:
                numeric_pairs += 1
                abs_diff, rel_l2 = numeric
                max_abs_diff = (
                    abs_diff if max_abs_diff is None else max(max_abs_diff, abs_diff)
                )
                max_rel_l2_observed = (
                    rel_l2
                    if max_rel_l2_observed is None
                    else max(max_rel_l2_observed, rel_l2)
                )

        matched = len(shared_keys)
        inputs_match = (
            matched > 0
            and base_only == 0
            and cand_only == 0
            and (prompt_matches == matched)
        )
        exact_outputs_match = sha_missing == 0 and sha_matches == matched
        numeric_within_tolerance = (
            max_rel_l2 is not None
            and numeric_pairs == matched
            and max_rel_l2_observed is not None
            and max_rel_l2_observed <= max_rel_l2
        )
        parity_ok = inputs_match and (exact_outputs_match or numeric_within_tolerance)

        rows.append(
            {
                "model": group_key[0],
                "runtime_configuration": group_key[1],
                "workload": group_key[2],
                "matched_requests": matched,
                "baseline_only_requests": base_only,
                "candidate_only_requests": cand_only,
                "prompt_matches": prompt_matches,
                "output_sha256_matches": sha_matches,
                "output_sha256_missing": sha_missing,
                "token_count_matches": token_matches,
                "numeric_pairs": numeric_pairs,
                "max_abs_diff": max_abs_diff,
                "max_rel_l2": max_rel_l2_observed,
                "parity_ok": parity_ok,
            }
        )
    return rows


def _numeric_diff(
    baseline_values: Any, candidate_values: Any
) -> tuple[float, float] | None:
    if (
        not isinstance(baseline_values, list)
        or not isinstance(candidate_values, list)
        or not baseline_values
        or len(baseline_values) != len(candidate_values)
    ):
        return None
    max_abs = 0.0
    diff_sq = 0.0
    base_sq = 0.0
    for base_item, cand_item in zip(baseline_values, candidate_values, strict=True):
        if not isinstance(base_item, (int, float)) or not isinstance(
            cand_item, (int, float)
        ):
            return None
        base_f = float(base_item)
        cand_f = float(cand_item)
        if not (math.isfinite(base_f) and math.isfinite(cand_f)):
            return (math.inf, math.inf)
        diff = abs(base_f - cand_f)
        max_abs = max(max_abs, diff)
        diff_sq += diff * diff
        base_sq += base_f * base_f
    rel_l2 = math.sqrt(diff_sq) / max(math.sqrt(base_sq), 1e-12)
    return max_abs, rel_l2
