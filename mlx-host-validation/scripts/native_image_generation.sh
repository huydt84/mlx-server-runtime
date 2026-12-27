#!/usr/bin/env bash
#
# Native image generation host-only validation through the public gateway. Run
# this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_image_generation.sh [options]
#   bash mlx-host-validation/scripts/native_image_generation.sh --help
#
# What it checks:
#   - FLUX.2-klein and Z-Image-Turbo return PNG files of the requested size
#   - a seed draws the same pixels again, and another seed draws other ones
#   - the pipeline's images match mlx-vlm to at least 45 dB in float32
#   - FLUX.2-klein edits an uploaded picture; Z-Image refuses to
#   - invalid sizes and chat requests are refused
#   - abandoning a request frees the model before its last step
#   - prompts never appear in the gateway log
#   - a repeated prompt is not encoded again
#   - with a quarter of the memory the networks are loaded one at a time, the
#     image stays the same, and macOS does not swap
#   - images drawn with a step cache skip passes and stay recognizable
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal and 16 GB of unified memory
#   - `uv` environment for `python/` and `cargo`
#   - network access or a warm Hugging Face cache for both checkpoints
#
# Expected success signals:
#   - `image_generation_<flux2|z_image>_requests_ok=1`
#   - `image_generation_<flux2|z_image>_cancellation_ok=1`
#   - `image_generation_<flux2|z_image>_caption_cache_ok=1`
#   - `image_generation_<flux2|z_image>_staged_residency_ok=1`
#   - `image_generation_<flux2|z_image>_step_cache_ok=1`
#   - `image_generation_<flux2|z_image>_parity_ok=1`
#   - `image_generation_validation_ok=1`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
CHECKS="$ROOT/mlx-host-validation/scripts/python/image_generation_checks.py"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"

cli_describe "Validate native image generation and editing through the public gateway."
cli_option FLUX2_MODEL --flux2-model MLX_IMAGE_GENERATION_FLUX2_MODEL string \
    "mflux-community/flux2-klein-4b-mflux-q4" "FLUX.2-klein checkpoint."
cli_option Z_IMAGE_MODEL --z-image-model MLX_IMAGE_GENERATION_Z_IMAGE_MODEL string \
    "mflux-community/z-image-turbo-mflux-q4" "Z-Image-Turbo checkpoint."
cli_option SIDE --side MLX_IMAGE_GENERATION_SIDE int 512 "Image side in pixels."
cli_option PORT --port MLX_IMAGE_GENERATION_PORT port 18270 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_IMAGE_GENERATION_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for the model to become ready."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_IMAGE_GENERATION_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-image-generation" "Directory for logs and configs."
cli_option SKIP_BUILD --skip-build MLX_IMAGE_GENERATION_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_image_generation.sh --port 18271"
cli_parse "$@"
cli_require_free_port "$PORT" --port

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi

GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-image-generation-$PORT.sock"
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
    local utilization="$1"
    rm -f "$LOG" "$SOCKET_PATH"
    sed -e "s|^port = 8000$|port = $PORT|" \
        -e "s|^model = .*|model = \"$MODEL\"|" \
        -e "s|^ipc_path = .*|ipc_path = \"$SOCKET_PATH\"|" \
        -e "s|^utilization = .*|utilization = $utilization|" \
        "$ROOT/config/runtime.toml" >"$CONFIG"
    (
        cd "$ROOT"
        exec env MLX_RUNTIME_CONFIG="$CONFIG" "$GATEWAY_BIN"
    ) >"$LOG" 2>&1 &
    GATEWAY_PID=$!
    gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$LOG"
}

STEP=2
for KIND in flux2 z_image; do
    MODEL="$FLUX2_MODEL"
    [[ "$KIND" == "z_image" ]] && MODEL="$Z_IMAGE_MODEL"
    echo "[$STEP/3] Serve $MODEL, then compare its images with mlx-vlm"
    STEP=$((STEP + 1))
    LOG="$ARTIFACTS_DIR/gateway-$KIND.log"
    IMAGES="$ARTIFACTS_DIR/$KIND"
    mkdir -p "$IMAGES"
    start_gateway 0.5
    uv --directory "$PYTHON_DIR" run python "$CHECKS" gateway --kind "$KIND" \
        --port "$PORT" --model "$MODEL" --side "$SIDE" --images "$IMAGES" --log "$LOG"
    stop_gateway
    start_gateway 0.25
    uv --directory "$PYTHON_DIR" run python "$CHECKS" staged --kind "$KIND" \
        --port "$PORT" --model "$MODEL" --side "$SIDE" --images "$IMAGES"
    stop_gateway
    uv --directory "$PYTHON_DIR" run python "$CHECKS" step-cache --kind "$KIND" \
        --model "$MODEL" --side "$SIDE" --images "$IMAGES"
    uv --directory "$PYTHON_DIR" run python "$CHECKS" reference --kind "$KIND" \
        --model "$MODEL" --side "$SIDE" --images "$IMAGES"
    echo "gateway_log=$LOG"
done

echo "image_generation_validation_ok=1"
