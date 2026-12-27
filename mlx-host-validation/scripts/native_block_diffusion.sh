#!/usr/bin/env bash
#
# Native block-diffusion host-only validation through the public gateway. Run
# this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_block_diffusion.sh [options]
#   bash mlx-host-validation/scripts/native_block_diffusion.sh --help
#
# What it checks:
#   - speed and quality modes answer four prompts of different lengths together
#   - mlx-vlm, run on each finished answer, would not rewrite any token whose
#     lead is larger than the model's own rounding
#   - text streams block by block
#   - a prompt of at least 4096 tokens recalls a needle, and repeating it reuses
#     every whole block
#   - abandoning a generation returns every page it owned
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal and 24 GB of unified memory
#   - `uv` environment for `python/` and `cargo`
#   - network access or a warm Hugging Face cache for the checkpoint
#
# Expected success signals:
#   - `block_diffusion_speed_concurrent_ok=1`
#   - `block_diffusion_streaming_ok=1`
#   - `block_diffusion_long_recall_ok=1`
#   - `block_diffusion_prefix_reuse_ok=1`
#   - `block_diffusion_cancellation_ok=1`
#   - `block_diffusion_speed_fixed_points_ok=1`
#   - `block_diffusion_quality_concurrent_ok=1`
#   - `block_diffusion_quality_fixed_points_ok=1`
#   - `block_diffusion_validation_ok=1`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
CHECKS="$ROOT/mlx-host-validation/scripts/python/block_diffusion_checks.py"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"

cli_describe "Validate native block-diffusion serving through the public gateway."
cli_option MODEL --model MLX_BLOCK_DIFFUSION_MODEL string \
    "mlx-community/LLaDA2.1-mini-4bit" "LLaDA2 checkpoint."
cli_option PORT --port MLX_BLOCK_DIFFUSION_PORT port 18260 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_BLOCK_DIFFUSION_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for the model to become ready."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_BLOCK_DIFFUSION_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-block-diffusion" "Directory for logs and configs."
cli_option SKIP_BUILD --skip-build MLX_BLOCK_DIFFUSION_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_block_diffusion.sh --port 18261"
cli_parse "$@"
cli_require_free_port "$PORT" --port

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi

GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-block-diffusion-$PORT.sock"
CONFIG="$ARTIFACTS_DIR/runtime.toml"
mkdir -p "$ARTIFACTS_DIR"

GATEWAY_PID=""
stop_gateway() {
    if [[ -n "$GATEWAY_PID" ]] && kill -0 "$GATEWAY_PID" >/dev/null 2>&1; then
        kill "$GATEWAY_PID" >/dev/null 2>&1 || true
        wait "$GATEWAY_PID" >/dev/null 2>&1 || true
    fi
    GATEWAY_PID=""
}
trap stop_gateway EXIT

echo "[1/3] Sync Python environment and build the gateway"
if [[ "$SKIP_BUILD" == "1" ]]; then
    echo "build_skipped=1"
else
    uv --directory "$PYTHON_DIR" sync --group dev
    cargo build --manifest-path "$ROOT/Cargo.toml" -p mlx_runtime_gateway
fi

sed -e "s|^port = 8000$|port = $PORT|" \
    -e "s|^model = .*|model = \"$MODEL\"|" \
    -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
    "$ROOT/config/runtime.toml" >"$CONFIG"

STEP=2
for MODE in speed quality; do
    echo "[$STEP/3] Serve in $MODE mode, then compare the answers with mlx-vlm"
    STEP=$((STEP + 1))
    LOG="$ARTIFACTS_DIR/gateway-$MODE.log"
    ANSWERS="$ARTIFACTS_DIR/answers-$MODE.json"
    rm -f "$LOG" "$SOCKET_PATH"
    (
        cd "$ROOT"
        exec env MLX_RUNTIME_CONFIG="$CONFIG" MLX_RUNTIME_DIFFUSION_MODE="$MODE" \
            MLX_RUNTIME_KV_CACHE_BYTES=1073741824 "$GATEWAY_BIN"
    ) >"$LOG" 2>&1 &
    GATEWAY_PID=$!
    gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$LOG"
    uv --directory "$PYTHON_DIR" run python "$CHECKS" gateway \
        --port "$PORT" --model "$MODEL" --mode "$MODE" --answers "$ANSWERS"
    stop_gateway
    uv --directory "$PYTHON_DIR" run python "$CHECKS" reference \
        --model "$MODEL" --mode "$MODE" --answers "$ANSWERS"
    echo "gateway_log=$LOG"
done

echo "block_diffusion_validation_ok=1"
