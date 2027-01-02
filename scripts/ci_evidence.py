#!/usr/bin/env python3
"""Identify tested code and find the CI run that proves it passed.

The code key hashes every tracked file except documentation, so two commits
share a key only when their code, tests, and workflows are identical. A CI run
that passes the full validation uploads an artifact named after the key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any

CI_WORKFLOW = ".github/workflows/ci.yml"
ARTIFACT_PREFIX = "tested-code-"
PACKAGED_ROOTS = {"python", "rust"}
POLL_SECONDS = 20
RUN_CREATION_GRACE_SECONDS = 60


def is_documentation(path: str) -> bool:
    """Return whether a tracked path can never change a build or a test."""
    parsed = PurePosixPath(path)
    return parsed.suffix == ".md" and parsed.parts[0] not in PACKAGED_ROOTS


def code_key(repo_root: Path) -> str:
    """Hash the mode, blob, and path of every non-documentation file at HEAD.

    Args:
        repo_root: Repository checkout.

    Returns:
        A hexadecimal SHA-256 digest.
    """
    listing = subprocess.run(
        ["git", "ls-tree", "-r", "-z", "--full-tree", "HEAD"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    digest = hashlib.sha256()
    for entry in listing.split("\0"):
        if entry and not is_documentation(entry.partition("\t")[2]):
            digest.update(entry.encode() + b"\0")
    return digest.hexdigest()


def _api(path: str) -> Any:
    completed = subprocess.run(
        ["gh", "api", f"repos/{os.environ['GITHUB_REPOSITORY']}/{path}"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    return json.loads(completed.stdout)


def _is_trusted(run: dict[str, Any]) -> bool:
    head = run.get("head_repository") or {}
    return (
        run["conclusion"] == "success"
        and run["path"] == CI_WORKFLOW
        and head.get("id") == run["repository"]["id"]
    )


def find_evidence(key: str) -> str | None:
    """Find a successful CI run that validated the code behind a key.

    Runs from forks are ignored because a fork controls its own workflow and
    could upload an artifact with any name.

    Args:
        key: Code key from :func:`code_key`.

    Returns:
        The URL of the run, or ``None`` when no trusted run exists.
    """
    name = f"{ARTIFACT_PREFIX}{key}"
    listing = _api(f"actions/artifacts?per_page=100&name={name}")
    for artifact in listing["artifacts"]:
        if artifact["expired"] or artifact["name"] != name:
            continue
        run = _api(f"actions/runs/{artifact['workflow_run']['id']}")
        if _is_trusted(run):
            return run["html_url"]
    return None


def _ci_is_running(commit: str) -> bool:
    workflow = PurePosixPath(CI_WORKFLOW).name
    listing = _api(f"actions/workflows/{workflow}/runs?head_sha={commit}")
    return any(run["status"] != "completed" for run in listing["workflow_runs"])


def wait_for_evidence(key: str, commit: str, timeout_seconds: float) -> str | None:
    """Wait for evidence while CI for the commit can still produce it.

    Args:
        key: Code key from :func:`code_key`.
        commit: Commit whose CI run may still be in progress.
        timeout_seconds: Longest time to wait.

    Returns:
        The URL of the run, or ``None`` when the code is not proven tested.
    """
    started = time.monotonic()
    while True:
        try:
            running = _ci_is_running(commit)
            url = find_evidence(key)
        except (subprocess.SubprocessError, ValueError) as error:
            print(f"warning: GitHub API request failed: {error}", file=sys.stderr)
            running, url = True, None
        if url is not None:
            return url
        elapsed = time.monotonic() - started
        if elapsed >= timeout_seconds:
            return None
        if not running and elapsed >= RUN_CREATION_GRACE_SECONDS:
            return None
        time.sleep(POLL_SECONDS)


def main(argv: list[str] | None = None) -> int:
    """Run the command line interface.

    Args:
        argv: Arguments without the program name.

    Returns:
        Zero on success and one when no trusted CI run is found.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("key", help="print the code key of HEAD")
    commands.add_parser("find", help="print the CI run that tested HEAD")
    wait = commands.add_parser("wait", help="wait for the CI run that tests HEAD")
    wait.add_argument("--timeout-minutes", type=float, default=30)
    arguments = parser.parse_args(argv)

    key = code_key(arguments.repo_root)
    if arguments.command == "key":
        print(key)
        return 0
    if arguments.command == "find":
        url = find_evidence(key)
    else:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=arguments.repo_root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        url = wait_for_evidence(key, commit, arguments.timeout_minutes * 60)
    if url is None:
        print(f"no successful CI run tested code key {key}", file=sys.stderr)
        return 1
    print(url)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
