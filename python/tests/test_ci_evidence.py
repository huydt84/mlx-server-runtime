"""Tests for the CI evidence lookup in scripts/ci_evidence.py."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

_spec = importlib.util.spec_from_file_location(
    "ci_evidence", REPO_ROOT / "scripts/ci_evidence.py"
)
ci_evidence = importlib.util.module_from_spec(_spec)
sys.modules["ci_evidence"] = ci_evidence
_spec.loader.exec_module(ci_evidence)

RUN_URL = "https://github.com/owner/repo/actions/runs/7"


def _commit(repo: Path, path: str, text: str) -> str:
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com"]
        + ["-c", "commit.gpgsign=false", "commit", "-qm", path],
        cwd=repo,
        check=True,
    )
    return ci_evidence.code_key(repo)


def test_code_key_changes_for_everything_except_documentation(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    original = _commit(tmp_path, "scripts/tool.sh", "true\n")

    assert _commit(tmp_path, "docs/how-to/guide.md", "text\n") == original
    assert _commit(tmp_path, "CHANGELOG.md", "text\n") == original

    packaged = _commit(tmp_path, "python/mlx_worker/notes.md", "text\n")
    workflow = _commit(tmp_path, ".github/workflows/ci.yml", "on: push\n")
    assert len({original, packaged, workflow}) == 3
    assert _commit(tmp_path, "scripts/tool.sh", "false\n") not in {
        original,
        packaged,
        workflow,
    }


class _FakeGitHub:
    """Serve one artifact from a CI run that finishes at a fixed time."""

    def __init__(self, run: dict[str, Any], finishes_at: float = 0.0) -> None:
        self.run = {
            "html_url": RUN_URL,
            "conclusion": "success",
            "path": ".github/workflows/ci.yml",
            "repository": {"id": 1},
            "head_repository": {"id": 1},
            **run,
        }
        self.finishes_at = finishes_at
        self.now = 0.0

    def status(self) -> str:
        return "completed" if self.now >= self.finishes_at else "in_progress"

    def api(self, path: str) -> dict[str, Any]:
        if path.startswith("actions/workflows/"):
            return {"workflow_runs": [{"status": self.status()}]}
        if path.startswith("actions/artifacts"):
            name = path.partition("&name=")[2]
            artifact = {"name": name, "expired": False, "workflow_run": {"id": 7}}
            return {"artifacts": [artifact]}
        finished = self.status() == "completed"
        return self.run if finished else {**self.run, "conclusion": None}

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.parametrize(
    "run, expected",
    [
        ({}, RUN_URL),
        ({"conclusion": "failure"}, None),
        ({"conclusion": None}, None),
        ({"path": ".github/workflows/other.yml"}, None),
        ({"head_repository": {"id": 2}}, None),
        ({"head_repository": None}, None),
    ],
)
def test_only_a_successful_ci_run_of_this_repository_is_evidence(
    monkeypatch: pytest.MonkeyPatch, run: dict[str, Any], expected: str | None
) -> None:
    monkeypatch.setattr(ci_evidence, "_api", _FakeGitHub(run).api)

    assert ci_evidence.find_evidence("key") == expected


@pytest.mark.parametrize(
    "conclusion, finishes_at, expected, waited",
    [
        ("success", 300, RUN_URL, 300),
        ("failure", 300, None, 300),
        ("failure", 0, None, 60),
        ("success", 5000, None, 1800),
    ],
)
def test_waiting_for_evidence_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
    conclusion: str,
    finishes_at: float,
    expected: str | None,
    waited: float,
) -> None:
    github = _FakeGitHub({"conclusion": conclusion}, finishes_at)
    monkeypatch.setattr(ci_evidence, "_api", github.api)
    monkeypatch.setattr(ci_evidence.time, "sleep", github.sleep)
    monkeypatch.setattr(ci_evidence.time, "monotonic", lambda: github.now)

    assert ci_evidence.wait_for_evidence("key", "commit", 1800) == expected
    assert github.now == waited


def test_waiting_for_evidence_survives_api_errors_but_never_passes_on_them(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable(path: str) -> dict[str, Any]:
        raise subprocess.CalledProcessError(1, path)

    github = _FakeGitHub({})
    monkeypatch.setattr(ci_evidence, "_api", unavailable)
    monkeypatch.setattr(ci_evidence.time, "sleep", github.sleep)
    monkeypatch.setattr(ci_evidence.time, "monotonic", lambda: github.now)

    assert ci_evidence.wait_for_evidence("key", "commit", 1800) is None
