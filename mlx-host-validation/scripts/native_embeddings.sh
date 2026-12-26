#!/usr/bin/env bash
#
# Text embedding host-only validation through the public gateway.
# Run this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_embeddings.sh [options]
#   bash mlx-host-validation/scripts/native_embeddings.sh --help
#
# What it checks, against one gateway whose only model is the checkpoint:
#   - /v1/embeddings matches a 32-bit float reference and the similarities
#     published on the model card
#   - a batch of mixed lengths matches the same texts sent one at a time
#   - `dimensions` and `encoding_format` change only the size and encoding
#   - empty, blank, and too long inputs return 400 without quoting the text
#   - chat and rerank requests return 404
#   - an abandoned long request does not hold up the next one
#   - /metrics exposes the latency gauges and the token counter
#   - the gateway log does not contain request text
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal
#   - `uv` environment for `python/` and `cargo`
#   - network access or a warm Hugging Face cache for the checkpoint
#
# Expected success signals:
#   - `embeddings_reference_ok=1`
#   - `embeddings_batch_ok=1`
#   - `embeddings_options_ok=1`
#   - `embeddings_errors_ok=1`
#   - `embeddings_cancellation_ok=1`
#   - `embeddings_metrics_ok=1`
#   - `embeddings_privacy_ok=1`
#   - `embeddings_validation_ok=1`
#
# Expected failure signals:
#   - non-zero exit
#   - the model never becomes ready
#   - `check failed: ...` with the values that differ

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"
cli_describe "Validate text embeddings with a Qwen3 embedder through the public gateway."
cli_option MODEL --model MLX_EMBEDDINGS_MODEL string \
    "mlx-community/Qwen3-Embedding-0.6B-bf16" "Qwen3 embedding checkpoint."
cli_option PORT --port MLX_EMBEDDINGS_PORT port 18230 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_EMBEDDINGS_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for the model to become ready."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_EMBEDDINGS_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-embeddings" "Directory for logs and configs."
cli_option SKIP_BUILD --skip-build MLX_EMBEDDINGS_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_embeddings.sh --port 18231"
cli_parse "$@"
cli_require_free_port "$PORT" --port

GATEWAY_LOG="$ARTIFACTS_DIR/gateway.log"
CONFIG_PATH="$ARTIFACTS_DIR/runtime.toml"
METRICS_PATH="$ARTIFACTS_DIR/metrics.txt"
GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-embeddings-$PORT.sock"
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

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi

echo "[1/4] Sync Python environment and build the gateway"
if [[ "$SKIP_BUILD" == "1" ]]; then
    echo "build_skipped=1"
else
    uv --directory "$PYTHON_DIR" sync --group dev
    cargo build --manifest-path "$ROOT/Cargo.toml" -p mlx_runtime_gateway
fi

echo "[2/4] Start the gateway and wait for the model"
sed -e "s|^port = 8000$|port = $PORT|" \
    -e "s|^model = .*|model = \"$MODEL\"|" \
    -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
    "$ROOT/config/runtime.toml" >"$CONFIG_PATH"
rm -f "$GATEWAY_LOG" "$SOCKET_PATH"
(
    cd "$ROOT"
    exec env MLX_RUNTIME_CONFIG="$CONFIG_PATH" "$GATEWAY_BIN"
) >"$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$GATEWAY_LOG"

echo "[3/4] Compare responses with the reference and check errors"
uv --directory "$PYTHON_DIR" run python \
    "$ROOT/mlx-host-validation/scripts/python/retrieval_checks.py" \
    embeddings --port "$PORT" --model "$MODEL"

echo "[4/4] Check metrics and the log"
curl -fsS --max-time 10 "http://127.0.0.1:$PORT/metrics" >"$METRICS_PATH"
for needle in 'backend="mlx-embedding",modality="text",kind="tokenize"' \
    'backend="mlx-embedding",modality="text",kind="inference"'; do
    if ! grep -qF "$needle" "$METRICS_PATH"; then
        echo "metrics missing $needle; inspect $METRICS_PATH" >&2
        exit 1
    fi
done
if ! grep -qE '^mlx_prompt_tokens_total [1-9]' "$METRICS_PATH"; then
    echo "mlx_prompt_tokens_total was not counted; inspect $METRICS_PATH" >&2
    exit 1
fi
echo "embeddings_metrics_ok=1"
if grep -qi "zebralantern" "$GATEWAY_LOG"; then
    echo "request text reached the gateway log: $GATEWAY_LOG" >&2
    exit 1
fi
echo "embeddings_privacy_ok=1"
echo "gateway_log=$GATEWAY_LOG"
echo "embeddings_validation_ok=1"
