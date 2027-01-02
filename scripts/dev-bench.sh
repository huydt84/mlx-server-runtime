#!/usr/bin/env bash
# Run mlx_benchmark from a source checkout against the release gateway binary.
# Usage: scripts/dev-bench.sh [--skip-build] <bench-subcommand> [args...]

set -euo pipefail

usage() {
    echo "Usage: $0 [--skip-build] <run|diagnose|calibrate|compare> [args...]" >&2
}

SKIP_BUILD=0
if [[ "${1:-}" == "--skip-build" ]]; then
    SKIP_BUILD=1
    shift
elif [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    usage
    exit 0
fi

if [[ $# -eq 0 ]]; then
    usage
    exit 2
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CALLER_PWD="$PWD"
GATEWAY_BIN="$ROOT/target/release/mlx_runtime_gateway"

if [[ "${1}" != "compare" ]]; then
    if [[ "$SKIP_BUILD" -eq 0 || ! -x "$GATEWAY_BIN" ]]; then
        (
            cd "$ROOT"
            cargo build --release --locked -p mlx_runtime_gateway --bin mlx_runtime_gateway
        )
    fi
fi

export MLX_AIR_GATEWAY_EXECUTABLE="$GATEWAY_BIN"
export MLX_AIR_DEFAULT_BENCHMARK_CONFIG="$ROOT/benchmarks/config/default.toml"
export MLX_AIR_INVOCATION_DIRECTORY="$CALLER_PWD"

exec uv --directory "$ROOT/python" run --no-sync python -m mlx_benchmark "$@"
