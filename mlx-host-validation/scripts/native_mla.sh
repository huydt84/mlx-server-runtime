#!/usr/bin/env bash
#
# Native Multi-Head Latent Attention (MLA) host-only validation through the
# public gateway. Run this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_mla.sh [options]
#   bash mlx-host-validation/scripts/native_mla.sh --help
#
# What it checks:
#   - greedy completions of a short and an 8K-token prompt match mlx-lm,
#     up to a token whose lead in mlx-lm is within float16 rounding
#   - a repeated 8K-token prompt reuses at least 4096 cached latent tokens and
#     its completion matches mlx-lm by the same rule
#   - four ragged rows sharing a prefix decode together correctly
#   - abandoning a generation returns every latent page it owned
#   - a prompt of at least 30K tokens recalls a needle while active KV memory
#     stays inside a 1.5 GiB pool
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal and 24 GB of unified memory
#   - `uv` environment for `python/` and `cargo`
#   - network access or a warm Hugging Face cache for the checkpoint
#
# Expected success signals:
#   - `mla_short_parity_ok=1`
#   - `mla_long_parity_ok=1`
#   - `mla_reused_parity_ok=1`
#   - `mla_prefix_reuse_ok=1`
#   - `mla_concurrent_decode_ok=1`
#   - `mla_cancellation_ok=1`
#   - `mla_long_recall_ok=1`
#   - `mla_validation_ok=1`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
CHECKS="$ROOT/mlx-host-validation/scripts/python/mla_checks.py"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"

cli_describe "Validate native DeepSeek MLA serving through the public gateway."
cli_option MODEL --model MLX_MLA_MODEL string \
    "mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx" "DeepSeek MLA checkpoint."
cli_option PORT --port MLX_MLA_PORT port 18250 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_MLA_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for the model to become ready."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_MLA_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-mla" "Directory for logs and configs."
cli_option SKIP_BUILD --skip-build MLX_MLA_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_mla.sh --port 18251"
cli_parse "$@"
cli_require_free_port "$PORT" --port

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi

GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-mla-$PORT.sock"
CONFIG="$ARTIFACTS_DIR/runtime.toml"
LOG="$ARTIFACTS_DIR/gateway.log"
REFERENCE="$ARTIFACTS_DIR/reference.json"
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

echo "[2/3] Record mlx-lm reference completions"
uv --directory "$PYTHON_DIR" run python "$CHECKS" reference \
    --model "$MODEL" --reference "$REFERENCE"

echo "[3/3] Start the native-mlx gateway with a 1.5 GiB KV pool and run checks"
sed -e "s|^port = 8000$|port = $PORT|" \
    -e "s|^model = .*|model = \"$MODEL\"|" \
    -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
    "$ROOT/config/runtime.toml" >"$CONFIG"
rm -f "$LOG" "$SOCKET_PATH"
(
    cd "$ROOT"
    exec env MLX_RUNTIME_CONFIG="$CONFIG" MLX_RUNTIME_KV_CACHE_BYTES=1610612736 \
        "$GATEWAY_BIN"
) >"$LOG" 2>&1 &
GATEWAY_PID=$!
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$LOG"

uv --directory "$PYTHON_DIR" run python "$CHECKS" gateway \
    --port "$PORT" --model "$MODEL" --reference "$REFERENCE"
stop_gateway

echo "gateway_log=$LOG"
echo "mla_validation_ok=1"
