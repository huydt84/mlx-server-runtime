#!/usr/bin/env bash
# Run local repository checks mirroring .github/workflows/validate.yml.
# Usage: scripts/check.sh [--fast]

set -euo pipefail

usage() {
    echo "Usage: $0 [--fast]" >&2
}

FAST=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --fast)
            FAST=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage
            exit 2
            ;;
    esac
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

check_python_venv() {
    local pytest_bin="$ROOT/python/.venv/bin/pytest"
    if [[ -f "$pytest_bin" ]]; then
        local shebang
        shebang="$(head -n 1 "$pytest_bin")"
        if [[ "$shebang" == "#!"* ]]; then
            local interpreter="${shebang#\#!}"
            interpreter="${interpreter%% *}"
            if [[ "$interpreter" == /* && ! -x "$interpreter" ]]; then
                echo "error: python/.venv has a stale interpreter path: $interpreter" >&2
                echo "fix: cd python && uv venv --clear && uv sync --locked" >&2
                exit 1
            fi
        fi
    fi
}

check_python_venv

python3 scripts/release_tool.py version --repo-root . >/dev/null
python3 scripts/check_comments.py
cargo fmt --check

(
    cd python
    if [[ "$FAST" -eq 0 ]]; then
        uv sync --locked
    fi
    uv run --no-sync ruff format --check . ../scripts/release_tool.py ../scripts/check_comments.py ../scripts/ci_evidence.py
    uv run --no-sync ruff check . ../scripts/release_tool.py ../scripts/check_comments.py ../scripts/ci_evidence.py
    uv run --no-sync actionlint -shellcheck= -pyflakes= ../.github/workflows/*.yml
)

if [[ "$FAST" -eq 1 ]]; then
    exit 0
fi

cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --all-features --locked

(
    cd python
    uv run --no-sync pytest
)
