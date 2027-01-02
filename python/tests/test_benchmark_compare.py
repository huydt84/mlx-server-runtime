"""Tests for benchmark comparison CLI and mlx_benchmark packaging invariants."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from typing import Any

from mlx_benchmark.__main__ import main
from mlx_benchmark.compare import compare_results, render_comparison_markdown

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_result(
    *,
    run_id: str,
    mean_latency_ms: float,
    mean_tps: float,
    output_sha256: str | None = "abc123",
    prompt_sha256: str = "prompt1",
    completion_tokens: int = 32,
    output_values: list[float] | None = None,
    suite: str = "optimization",
    focus: str | None = "decode",
) -> dict[str, Any]:
    request: dict[str, Any] = {
        "request_index": 0,
        "prompt_sha256": prompt_sha256,
        "output_sha256": output_sha256,
        "completion_tokens": completion_tokens,
    }
    if output_values is not None:
        request["output_values"] = output_values
    return {
        "run_id": run_id,
        "status": "succeeded",
        "configuration": {"suite": suite, "focus": focus},
        "analysis": {
            "metrics": [
                {
                    "model": "primary",
                    "runtime_configuration": "overlap",
                    "workload": "decode_128_c1",
                    "metric": "end_to_end_latency",
                    "unit": "ms",
                    "better_direction": "lower",
                    "primary": True,
                    "mean": mean_latency_ms,
                },
                {
                    "model": "primary",
                    "runtime_configuration": "overlap",
                    "workload": "decode_128_c1",
                    "metric": "aggregate_output_tokens_per_second",
                    "unit": "tokens/s",
                    "better_direction": "higher",
                    "primary": False,
                    "mean": mean_tps,
                },
            ]
        },
        "trials": [
            {
                "round": 1,
                "trial_index": 0,
                "model": "primary",
                "runtime_configuration": "overlap",
                "workload_name": "decode_128_c1",
                "requests": [request],
            }
        ],
    }


def test_mlx_benchmark_modules_only_import_stdlib_at_top_level():
    """Benchmark modules stay importable by bench_delegation without third-party packages."""
    allowed_roots = set(sys.stdlib_module_names) | {"__future__", "mlx_benchmark"}
    violations: list[str] = []
    for path in sorted((REPO_ROOT / "python/mlx_benchmark").glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root not in allowed_roots:
                        violations.append(f"{path.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                root = node.module.split(".")[0]
                if root not in allowed_roots:
                    violations.append(f"{path.name}: from {node.module} import ...")
    assert violations == []


def test_compare_reports_latency_and_throughput_directions_and_exact_parity():
    """Lower latency and higher throughput both report as better with exact digest parity."""
    baseline = _make_result(run_id="base", mean_latency_ms=200.0, mean_tps=50.0)
    candidate = _make_result(run_id="cand", mean_latency_ms=100.0, mean_tps=100.0)

    comparison = compare_results(baseline, candidate)

    assert comparison["parity_ok"] is True
    by_metric = {row["metric"]: row for row in comparison["metrics"]}
    assert by_metric["end_to_end_latency"]["verdict"] == "better"
    assert by_metric["end_to_end_latency"]["speedup"] == 2.0
    assert by_metric["aggregate_output_tokens_per_second"]["verdict"] == "better"
    assert by_metric["aggregate_output_tokens_per_second"]["speedup"] == 2.0
    markdown = render_comparison_markdown(comparison)
    assert "**end_to_end_latency (ms)**" in markdown
    assert "2.00x" in markdown
    assert "1/1" in markdown


def test_compare_rejects_missing_output_sha256_instead_of_false_positive_match():
    """Missing output_sha256 on both sides is never counted as a parity match."""
    baseline = _make_result(
        run_id="base", mean_latency_ms=100.0, mean_tps=50.0, output_sha256=None
    )
    candidate = _make_result(
        run_id="cand", mean_latency_ms=90.0, mean_tps=55.0, output_sha256=None
    )

    comparison = compare_results(baseline, candidate)

    assert comparison["parity_ok"] is False
    parity = comparison["parity"][0]
    assert parity["output_sha256_matches"] == 0
    assert parity["output_sha256_missing"] == 1


def test_compare_cli_runs_without_gateway_env_and_supports_numeric_tolerance(
    tmp_path: Path, capsys: Any, monkeypatch: Any
):
    """Compare works directly on directories without gateway env vars and checks rel_l2."""
    monkeypatch.delenv("MLX_AIR_GATEWAY_EXECUTABLE", raising=False)
    monkeypatch.delenv("MLX_AIR_DEFAULT_BENCHMARK_CONFIG", raising=False)

    base_dir = tmp_path / "base"
    cand_dir = tmp_path / "cand"
    base_dir.mkdir()
    cand_dir.mkdir()
    (base_dir / "results.json").write_text(
        json.dumps(
            _make_result(
                run_id="base",
                mean_latency_ms=100.0,
                mean_tps=10.0,
                output_sha256="sha-a",
                output_values=[1.0, 2.0, 3.0],
            )
        ),
        encoding="utf-8",
    )
    (cand_dir / "results.json").write_text(
        json.dumps(
            _make_result(
                run_id="cand",
                mean_latency_ms=50.0,
                mean_tps=20.0,
                output_sha256="sha-b",
                output_values=[1.001, 2.0, 3.0],
            )
        ),
        encoding="utf-8",
    )

    strict_code = main(
        [
            "compare",
            str(base_dir),
            str(cand_dir),
            "--require-parity",
            "--format",
            "json",
        ]
    )
    assert strict_code == 50
    strict_payload = json.loads(capsys.readouterr().out)
    assert strict_payload["parity_ok"] is False
    assert strict_payload["parity"][0]["max_abs_diff"] > 0.0

    tolerant_code = main(
        [
            "compare",
            str(base_dir),
            str(cand_dir),
            "--require-parity",
            "--max-rel-l2",
            "0.01",
            "--format",
            "json",
        ]
    )
    assert tolerant_code == 0
    tolerant_payload = json.loads(capsys.readouterr().out)
    assert tolerant_payload["parity_ok"] is True
