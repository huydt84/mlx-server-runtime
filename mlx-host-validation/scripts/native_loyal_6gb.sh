#!/usr/bin/env bash
#
# native-v2 Loyal-6GB (GGUF Qwen3.8-27B ternary Hadamard) host-only validation.
# Run this on an Apple Silicon Mac with Metal available.
#
# Starts the Rust gateway with the native-mlx backend serving `LoyalAI/loyal-6gb`
# (or a local `.gguf` checkpoint), then verifies readiness, non-streaming and
# streaming `/v1/chat/completions`, tool calling (`qwen3_coder`), mid-stream
# cancellation, follow-up recovery, and KV cache cleanup through `/metrics`.
#
# Usage:
#   bash mlx-host-validation/scripts/native_loyal_6gb.sh [options]
#   bash mlx-host-validation/scripts/native_loyal_6gb.sh --help
#
# Host requirements:
#   - Apple Silicon (`arm64`) with a Metal-capable MLX environment
#   - `cargo` and `uv` environment for `python/`
#   - `LoyalAI/loyal-6gb` in the Hugging Face cache or a local `loyal-6gb.gguf`
#
# Expected success signals:
#   - `ready_ok=1`
#   - `non_stream_ok=1`
#   - `stream_ok=1`
#   - `tool_call_ok=1`
#   - `cancel_recovery_ok=1`
#   - `metrics_cleanup_ok=1`
#   - `loyal_6gb_ok=1`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"

cli_describe "Validate end-to-end native-mlx serving of LoyalAI/loyal-6gb through the Rust gateway."
cli_option CHECKPOINT --checkpoint MLX_LOYAL_6GB_CHECKPOINT string \
    "LoyalAI/loyal-6gb" "Loyal-6GB checkpoint: cached Hugging Face repo or local .gguf path."
cli_option PORT --port MLX_LOYAL_6GB_PORT port 18212 \
    "Gateway port."
cli_option KV_CACHE_BYTES --kv-cache-bytes MLX_LOYAL_6GB_KV_CACHE_BYTES int \
    $((512 * 1024 * 1024)) "Native paged KV budget in bytes."
cli_option HEALTH_TIMEOUT --health-timeout MLX_LOYAL_6GB_HEALTH_TIMEOUT int 300 \
    "Seconds to wait for gateway readiness including startup warmup."
cli_option MAX_TOKENS --max-tokens MLX_LOYAL_6GB_MAX_TOKENS int 96 \
    "Maximum completion tokens per validation request."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_LOYAL_6GB_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-native-loyal-6gb" "Directory for gateway logs, config, and captures."
cli_option SKIP_BUILD --skip-build MLX_LOYAL_6GB_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_loyal_6gb.sh --skip-build"
cli_parse "$@"
cli_require_free_port "$PORT" --port

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi

mkdir -p "$ARTIFACTS_DIR"
BASE_URL="http://127.0.0.1:$PORT"
GATEWAY_LOG="$ARTIFACTS_DIR/gateway.log"
CONFIG_PATH="$ARTIFACTS_DIR/runtime.toml"
NON_STREAM_JSON="$ARTIFACTS_DIR/non-stream.json"
STREAM_TXT="$ARTIFACTS_DIR/stream.txt"
TOOL_JSON="$ARTIFACTS_DIR/tool-call.json"
CANCEL_TXT="$ARTIFACTS_DIR/cancel.txt"
FOLLOWUP_JSON="$ARTIFACTS_DIR/followup.json"
METRICS_TXT="$ARTIFACTS_DIR/metrics.txt"
GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
GATEWAY_PID=""
STREAM_PID=""

cleanup() {
    if [[ -n "$STREAM_PID" ]] && kill -0 "$STREAM_PID" >/dev/null 2>&1; then
        kill "$STREAM_PID" >/dev/null 2>&1 || true
        wait "$STREAM_PID" >/dev/null 2>&1 || true
    fi
    if [[ -n "$GATEWAY_PID" ]] && kill -0 "$GATEWAY_PID" >/dev/null 2>&1; then
        kill "$GATEWAY_PID" >/dev/null 2>&1 || true
        wait "$GATEWAY_PID" >/dev/null 2>&1 || true
    fi
}
trap cleanup EXIT

if [[ "$SKIP_BUILD" == "1" ]]; then
    echo "build_skipped=1"
else
    echo "[1/6] Build Rust gateway and sync Python environment"
    (cd "$ROOT" && cargo build -p mlx_runtime_gateway)
    uv --directory "$PYTHON_DIR" sync --group dev
fi

cat > "$CONFIG_PATH" <<EOF
[server]
host = "127.0.0.1"
port = ${PORT}

[worker]
backend = "native-mlx"
model = "${CHECKPOINT}"
python_executable = "${PYTHON_DIR}/.venv/bin/python"
startup_timeout_seconds = ${HEALTH_TIMEOUT}

[memory]
kv_cache_bytes = ${KV_CACHE_BYTES}

[limits]
max_total_tokens_per_request = 4096

[telemetry]
enable_prometheus = true
metrics_path = "/metrics"
EOF

echo "[2/6] Start gateway on ${BASE_URL}"
rm -f "$GATEWAY_LOG"
(
    cd "$ROOT"
    MLX_RUNTIME_CONFIG="$CONFIG_PATH" \
    MLX_RUNTIME_BACKEND="native-mlx" \
    exec "$GATEWAY_BIN" >"$GATEWAY_LOG" 2>&1
) &
GATEWAY_PID="$!"
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$GATEWAY_LOG"
echo "ready_ok=1"

echo "[3/6] Non-streaming chat completion"
curl -fsS -m 180 \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${CHECKPOINT}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is 84 * 3 / 2? Show a brief calculation.\"}],\"max_tokens\":${MAX_TOKENS},\"temperature\":0.0,\"stream\":false}" \
    "${BASE_URL}/v1/chat/completions" > "$NON_STREAM_JSON"

python3 - "$NON_STREAM_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
choice = data["choices"][0]
msg = choice["message"]
content = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
assert content.strip(), f"empty non-streaming content: {data}"
assert "126" in content, f"expected 126 in arithmetic answer, got: {content!r}"
usage = data.get("usage") or {}
assert int(usage.get("completion_tokens", 0)) > 0, f"zero completion tokens: {usage}"
print(f"non_stream_tokens={usage['completion_tokens']}")
PY
echo "non_stream_ok=1"

echo "[4/6] Streaming chat completion"
curl -fsS -N -m 180 \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${CHECKPOINT}\",\"messages\":[{\"role\":\"user\",\"content\":\"Reply with one short sentence about prime numbers.\"}],\"max_tokens\":${MAX_TOKENS},\"temperature\":0.0,\"stream\":true}" \
    "${BASE_URL}/v1/chat/completions" > "$STREAM_TXT"

python3 - "$STREAM_TXT" <<'PY'
import json, sys
raw = open(sys.argv[1]).read()
assert "data: [DONE]" in raw, "missing [DONE] marker in SSE stream"
chunks = 0
text = []
for line in raw.splitlines():
    if not line.startswith("data: "):
        continue
    payload = line[6:].strip()
    if payload == "[DONE]":
        continue
    obj = json.loads(payload)
    delta = obj["choices"][0].get("delta") or {}
    part = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
    if part:
        chunks += 1
        text.append(part)
assert chunks > 0 and "".join(text).strip(), "empty SSE stream"
print(f"stream_chunks={chunks}")
PY
echo "stream_ok=1"

echo "[5/6] Tool-calling completion (qwen3_coder)"
curl -fsS -m 180 \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${CHECKPOINT}\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Lisbon right now?\"}],\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Current temperature in a city\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],\"max_tokens\":160,\"temperature\":0.0,\"stream\":false}" \
    "${BASE_URL}/v1/chat/completions" > "$TOOL_JSON"

python3 - "$TOOL_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
choice = data["choices"][0]
calls = choice["message"].get("tool_calls") or []
assert calls, f"expected tool_calls in response, got: {data}"
fn = calls[0]["function"]
assert fn["name"] == "get_weather", f"unexpected function: {fn}"
args = json.loads(fn["arguments"])
assert "lisbon" in str(args.get("city", "")).lower(), f"unexpected args: {args}"
print(f"tool_call={fn['name']}({args})")
PY
echo "tool_call_ok=1"

echo "[6/6] Mid-stream cancellation, follow-up recovery, and metrics cleanup"
curl -sS -N -m 180 \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${CHECKPOINT}\",\"messages\":[{\"role\":\"user\",\"content\":\"Write a detailed essay about the history of computing from 1940 to 2020.\"}],\"max_tokens\":256,\"temperature\":0.0,\"stream\":true}" \
    "${BASE_URL}/v1/chat/completions" > "$CANCEL_TXT" 2>/dev/null &
STREAM_PID=$!
sleep 2
kill "$STREAM_PID" >/dev/null 2>&1 || true
wait "$STREAM_PID" >/dev/null 2>&1 || true
STREAM_PID=""

curl -fsS -m 180 \
    -H "Content-Type: application/json" \
    -d "{\"model\":\"${CHECKPOINT}\",\"messages\":[{\"role\":\"user\",\"content\":\"Say ok.\"}],\"max_tokens\":48,\"temperature\":0.0,\"stream\":false}" \
    "${BASE_URL}/v1/chat/completions" > "$FOLLOWUP_JSON"

python3 - "$FOLLOWUP_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
msg = data["choices"][0]["message"]
text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
assert text.strip(), f"empty follow-up response: {data}"
PY
echo "cancel_recovery_ok=1"

sleep 1
curl -fsS "${BASE_URL}/metrics" > "$METRICS_TXT"
python3 - "$METRICS_TXT" "$FOLLOWUP_JSON" <<'PY'
import json, math, re, sys
text = open(sys.argv[1]).read()
followup = json.load(open(sys.argv[2]))
assert 'backend="native-mlx"' in text, "missing native-mlx backend label"
assert "mlx_latency_by_backend_ms" in text, "missing mlx_latency_by_backend_ms"
assert 'mlx_worker_cancellations_by_backend_total{backend="native-mlx"' in text, (
    "missing native worker cancellation counter"
)
used = re.search(
    r'mlx_kv_cache_pages_by_backend\{[^}]*state="used"[^}]*\}\s+([0-9.]+)',
    text,
)
assert used is not None, "missing used page gauge"
usage = followup["usage"]
followup_pages = math.ceil((usage["prompt_tokens"] + usage["completion_tokens"]) / 16)
assert int(float(used.group(1))) <= followup_pages, (
    f"KV pages leaked: used={used.group(1)} > followup_pages={followup_pages}"
)
print(f"metrics_used_pages_last_step={int(float(used.group(1)))}")
PY
echo "metrics_cleanup_ok=1"
echo "loyal_6gb_ok=1"
