#!/usr/bin/env bash
#
# Native JEPA world-model host-only validation through the public gateway. Run
# this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_world_model.sh [options]
#   bash mlx-host-validation/scripts/native_world_model.sh --help
#
# What it checks:
#   - V-JEPA 2-AC serves /v1/world/encode, /v1/world/predict (7-DoF rollout and
#     goal energy), and /v1/world/plan (deterministic CEM planning)
#   - V-JEPA 2.1 serves single-image and video /v1/world/encode (including
#     hierarchical multi-level dense features) and masked /v1/world/predict,
#     and rejects /v1/world/plan with 400 INVALID_REQUEST
#   - non-world endpoints (/v1/chat/completions) return 404 ENDPOINT_NOT_SERVED
#   - base64 frame payloads never appear in gateway logs
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal and at least 16 GB of unified memory
#   - `uv` environment for `python/` and `cargo`
#   - network access or a warm Hugging Face cache for both checkpoints
#
# Expected success signals:
#   - `world_model_vjepa2_ac_ok=1`
#   - `world_model_vjepa21_ok=1`
#   - `world_model_validation_ok=1`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
CHECKS="$ROOT/mlx-host-validation/scripts/python/world_model_checks.py"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"

cli_describe "Validate native V-JEPA 2-AC and V-JEPA 2.1 world models through the public gateway."
cli_option AC_MODEL --ac-model MLX_WORLD_MODEL_AC_MODEL string \
    "mlx-community/V-JEPA2-AC-vitg" "V-JEPA 2-AC action-conditioned world model checkpoint."
cli_option V21_MODEL --v21-model MLX_WORLD_MODEL_V21_MODEL string \
    "mnmly/vjepa2.1-vit-large-384" "V-JEPA 2.1 dense-feature world model checkpoint."
cli_option PORT --port MLX_WORLD_MODEL_PORT port 18280 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_WORLD_MODEL_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for the model to become ready."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_WORLD_MODEL_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-world-model" "Directory for logs and configs."
cli_option SKIP_BUILD --skip-build MLX_WORLD_MODEL_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_world_model.sh --port 18281"
cli_parse "$@"
cli_require_free_port "$PORT" --port

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi

GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-world-model-$PORT.sock"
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

start_gateway() {
    local model="$1"
    local log="$2"
    rm -f "$log" "$SOCKET_PATH"
    sed -e "s|^port = 8000$|port = $PORT|" \
        -e "s|^model = .*|model = \"$model\"|" \
        -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
        "$ROOT/config/runtime.toml" >"$CONFIG"
    (
        cd "$ROOT"
        exec env MLX_RUNTIME_CONFIG="$CONFIG" "$GATEWAY_BIN"
    ) >"$log" 2>&1 &
    GATEWAY_PID=$!
    gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$log"
}

echo "[2/3] Validate V-JEPA 2-AC ($AC_MODEL)"
AC_LOG="$ARTIFACTS_DIR/gateway-vjepa2-ac.log"
start_gateway "$AC_MODEL" "$AC_LOG"
uv --directory "$PYTHON_DIR" run python "$CHECKS" vjepa2-ac \
    --port "$PORT" --model "$AC_MODEL" --log "$AC_LOG"
stop_gateway
echo "gateway_log=$AC_LOG"

echo "[3/3] Validate V-JEPA 2.1 ($V21_MODEL)"
V21_LOG="$ARTIFACTS_DIR/gateway-vjepa21.log"
start_gateway "$V21_MODEL" "$V21_LOG"
uv --directory "$PYTHON_DIR" run python "$CHECKS" vjepa21 \
    --port "$PORT" --model "$V21_MODEL" --log "$V21_LOG"
stop_gateway
echo "gateway_log=$V21_LOG"

echo "world_model_validation_ok=1"
