#!/usr/bin/env bash
#
# Native vision-language and document OCR host-only validation through the
# public gateway. Run this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_vlm.sh [options]
#   bash mlx-host-validation/scripts/native_vlm.sh --help
#
# What it checks:
#   - PIL-exact Metal bicubic resize matches Pillow with zero uint8 pixel error
#   - Qwen3-VL-4B served as worker.model matches mlx-vlm reference greedy tokens
#   - multi-turn screenshot reuse hits multimodal radix prefix cache and
#     cross-prompt vision cache; distinct images never collide
#   - security boundary accepts large base64 screenshots, rejects remote URLs,
#     rejects local paths by default, and rejects worker.vlm_model on native-mlx
#   - DeepSeek-OCR-2 served as worker.model extracts exact structured Markdown
#     table text from a dense synthetic PDF page
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal
#   - `uv` environment for `python/` and `cargo`
#   - network access or warm Hugging Face cache for Qwen3-VL-4B and DeepSeek-OCR-2
#
# Expected success signals:
#   - `vlm_metal_resize_parity_ok=1`
#   - `vlm_sidecar_rejected_ok=1`
#   - `vlm_qwen3_parity_ok=1`
#   - `vlm_qwen3_cache_hit_ok=1`
#   - `vlm_qwen3_anticollision_ok=1`
#   - `vlm_qwen3_vision_cache_ok=1`
#   - `vlm_security_ok=1`
#   - `vlm_deepseek_ocr2_parity_ok=1`
#   - `vlm_validation_ok=1`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"

cli_describe "Validate native Qwen3-VL and DeepSeek-OCR-2 serving through the public gateway."
cli_option QWEN_MODEL --qwen-model MLX_VLM_QWEN_MODEL string \
    "mlx-community/Qwen3-VL-4B-Instruct-4bit" "Qwen3-VL checkpoint."
cli_option OCR_MODEL --ocr-model MLX_VLM_OCR_MODEL string \
    "mlx-community/DeepSeek-OCR-2-4bit" "DeepSeek-OCR-2 checkpoint."
cli_option PORT --port MLX_VLM_PORT port 18240 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_VLM_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for each model to become ready."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_VLM_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-vlm" "Directory for logs and configs."
cli_option SKIP_BUILD --skip-build MLX_VLM_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_vlm.sh --port 18241"
cli_parse "$@"
cli_require_free_port "$PORT" --port

GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-vlm-$PORT.sock"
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

echo "[1/5] Sync Python environment and build the gateway"
if [[ "$SKIP_BUILD" == "1" ]]; then
    echo "build_skipped=1"
else
    uv --directory "$PYTHON_DIR" sync --group dev
    cargo build --manifest-path "$ROOT/Cargo.toml" -p mlx_runtime_gateway
fi

echo "[2/5] Verify PIL-exact Metal resize parity and native-mlx sidecar rejection"
uv --directory "$PYTHON_DIR" run python \
    "$ROOT/mlx-host-validation/scripts/python/vlm_checks.py" \
    resize-parity

SIDECAR_CFG="$ARTIFACTS_DIR/sidecar.toml"
SIDECAR_LOG="$ARTIFACTS_DIR/sidecar.log"
sed -e "s|^port = 8000$|port = $PORT|" \
    -e "s|^model = .*|model = \"$QWEN_MODEL\"|" \
    -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
    "$ROOT/config/runtime.toml" >"$SIDECAR_CFG"
printf '\n[worker.vlm]\n' >/dev/null
python3 - "$SIDECAR_CFG" "$QWEN_MODEL" <<'PY'
from pathlib import Path
import sys
p = Path(sys.argv[1])
text = p.read_text(encoding="utf-8")
text = text.replace(f'model = "{sys.argv[2]}"', f'model = "{sys.argv[2]}"\nvlm_model = "{sys.argv[2]}"', 1)
p.write_text(text, encoding="utf-8")
PY
rm -f "$SIDECAR_LOG" "$SOCKET_PATH"
if (
    cd "$ROOT"
    MLX_RUNTIME_CONFIG="$SIDECAR_CFG" "$GATEWAY_BIN"
) >"$SIDECAR_LOG" 2>&1; then
    echo "check failed: gateway unexpectedly accepted worker.vlm_model on native-mlx" >&2
    exit 1
fi
echo "vlm_sidecar_rejected_ok=1"

echo "[3/5] Start native-mlx gateway with Qwen3-VL and run parity/cache/security checks"
QWEN_CFG="$ARTIFACTS_DIR/qwen3_vl.toml"
QWEN_LOG="$ARTIFACTS_DIR/qwen3_vl.log"
sed -e "s|^port = 8000$|port = $PORT|" \
    -e "s|^model = .*|model = \"$QWEN_MODEL\"|" \
    -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
    "$ROOT/config/runtime.toml" >"$QWEN_CFG"
rm -f "$QWEN_LOG" "$SOCKET_PATH"
(
    cd "$ROOT"
    exec env MLX_RUNTIME_CONFIG="$QWEN_CFG" "$GATEWAY_BIN"
) >"$QWEN_LOG" 2>&1 &
GATEWAY_PID=$!
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$QWEN_LOG"

uv --directory "$PYTHON_DIR" run python \
    "$ROOT/mlx-host-validation/scripts/python/vlm_checks.py" \
    qwen3-vl --port "$PORT" --model "$QWEN_MODEL"
stop_gateway

echo "[4/5] Start native-mlx gateway with DeepSeek-OCR-2 and run OCR parity check"
OCR_CFG="$ARTIFACTS_DIR/deepseek_ocr2.toml"
OCR_LOG="$ARTIFACTS_DIR/deepseek_ocr2.log"
sed -e "s|^port = 8000$|port = $PORT|" \
    -e "s|^model = .*|model = \"$OCR_MODEL\"|" \
    -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
    "$ROOT/config/runtime.toml" >"$OCR_CFG"
rm -f "$OCR_LOG" "$SOCKET_PATH"
(
    cd "$ROOT"
    exec env MLX_RUNTIME_CONFIG="$OCR_CFG" "$GATEWAY_BIN"
) >"$OCR_LOG" 2>&1 &
GATEWAY_PID=$!
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$OCR_LOG"

uv --directory "$PYTHON_DIR" run python \
    "$ROOT/mlx-host-validation/scripts/python/vlm_checks.py" \
    deepseek-ocr2 --port "$PORT" --model "$OCR_MODEL"
stop_gateway

echo "[5/5] Native VLM validation complete"
echo "qwen_gateway_log=$QWEN_LOG"
echo "ocr_gateway_log=$OCR_LOG"
echo "vlm_validation_ok=1"
