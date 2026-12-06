#!/usr/bin/env bash
#
# native-v2 Qwen4-MoE host-only validation for this repository.
# Run this on an Apple Silicon Mac with Metal available.
#
# Starts the Rust gateway with the native-mlx backend serving
# `unsloth/Qwen4-35B-A3B-MLX-4bit` (with SSD-backed Engram, token embeddings,
# and budget-bounded MoE residency on 24 GiB Macs), then verifies readiness,
# non-streaming and streaming `/v1/chat/completions`, mid-stream cancellation,
# follow-up recovery, and KV cache cleanup through `/metrics`.
#
# Usage:
#   bash mlx-host-validation/scripts/native_qwen4.sh [options]
#   bash mlx-host-validation/scripts/native_qwen4.sh --help
#
# Host requirements:
#   - Apple Silicon (`arm64`) with a Metal-capable MLX environment
#   - `cargo` and `uv` environment for `python/`
#   - `unsloth/Qwen4-35B-A3B-MLX-4bit` text shards in the Hugging Face cache
#
# Expected success signals:
#   - `ready_ok=1`
#   - `non_stream_ok=1`
#   - `stream_ok=1`
#   - `cancel_recovery_ok=1`
#   - `metrics_cleanup_ok=1`
#   - `qwen4_ok=1`

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"

cli_describe "Validate end-to-end native-mlx serving of Qwen4-35B-A3B-MLX-4bit through the Rust gateway."
cli_option CHECKPOINT --checkpoint MLX_QWEN4_CHECKPOINT string \
    "unsloth/Qwen4-35B-A3B-MLX-4bit" "Qwen4 checkpoint: cached Hugging Face repo or local directory."
cli_option PORT --port MLX_QWEN4_PORT port 18210 \
    "Gateway port."
cli_option KV_CACHE_BYTES --kv-cache-bytes MLX_QWEN4_KV_CACHE_BYTES int \
    $((256 * 1024 * 1024)) "Native paged KV budget in bytes."
cli_option HEALTH_TIMEOUT --health-timeout MLX_QWEN4_HEALTH_TIMEOUT int 300 \
    "Seconds to wait for gateway readiness including startup warmup."
cli_option MAX_TOKENS --max-tokens MLX_QWEN4_MAX_TOKENS int 48 \
    "Maximum completion tokens per validation request."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_QWEN4_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-native-qwen4" "Directory for gateway logs, config, and captures."
cli_option SKIP_BUILD --skip-build MLX_QWEN4_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_qwen4.sh --skip-build"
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
    echo "[1/5] Build Rust gateway and sync Python environment"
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

echo "[2/5] Start gateway on ${BASE_URL}"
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

echo "[3/5] Non-streaming /v1/chat/completions"
NON_STREAM_PAYLOAD="$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Explain in two concise sentences why Apple Silicon unified memory helps local LLM inference."}], "temperature": 0.0, "max_tokens": int(sys.argv[2]), "stream": False}))' "$CHECKPOINT" "$MAX_TOKENS")"
curl -sS --fail --max-time 180 \
    -H "Content-Type: application/json" \
    -d "$NON_STREAM_PAYLOAD" \
    "${BASE_URL}/v1/chat/completions" > "$NON_STREAM_JSON"

python3 - "$NON_STREAM_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
choices = data.get("choices") or []
assert len(choices) == 1, data
content = choices[0]["message"]["content"]
usage = data.get("usage") or {}
assert isinstance(content, str) and len(content.strip()) > 20, content
assert int(usage.get("prompt_tokens", 0)) > 0, usage
assert int(usage.get("completion_tokens", 0)) > 0, usage
print(f"non_stream_prompt_tokens={usage['prompt_tokens']}")
print(f"non_stream_completion_tokens={usage['completion_tokens']}")
print(f"non_stream_finish_reason={choices[0].get('finish_reason')}")
print("non_stream_ok=1")
PY

echo "[4/5] Streaming /v1/chat/completions and mid-stream cancellation"
STREAM_PAYLOAD="$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "List three advantages of mixture-of-experts models briefly."}], "temperature": 0.0, "max_tokens": int(sys.argv[2]), "stream": True}))' "$CHECKPOINT" "$MAX_TOKENS")"
python3 - "${BASE_URL}/v1/chat/completions" "$STREAM_PAYLOAD" "$STREAM_TXT" <<'PY'
import json, sys, time, urllib.request
url, payload, out_path = sys.argv[1], sys.argv[2].encode("utf-8"), sys.argv[3]
req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
first_token_t = None
chunks = 0
text_parts = []
done = False
lines = []
with urllib.request.urlopen(req, timeout=180) as resp:
    for raw in resp:
        line = raw.decode("utf-8").strip()
        if not line:
            continue
        lines.append(line)
        if not line.startswith("data: "):
            continue
        body = line[6:]
        if body == "[DONE]":
            done = True
            break
        obj = json.loads(body)
        delta = (obj.get("choices") or [{}])[0].get("delta") or {}
        piece = delta.get("content")
        if piece:
            if first_token_t is None:
                first_token_t = time.perf_counter()
            chunks += 1
            text_parts.append(piece)
t_end = time.perf_counter()
open(out_path, "w").write("\n".join(lines) + "\n")
assert done, "SSE stream did not terminate with [DONE]"
assert first_token_t is not None and chunks >= 5, f"too few streamed chunks: {chunks}"
ttft_ms = (first_token_t - t0) * 1000.0
decode_s = max(1e-6, t_end - first_token_t)
tok_s = max(0, chunks - 1) / decode_s
print(f"stream_ttft_ms={ttft_ms:.1f}")
print(f"stream_chunks={chunks}")
print(f"stream_decode_tok_s={tok_s:.2f}")
print("stream_ok=1")
PY

CANCEL_PAYLOAD="$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Write a long detailed essay about computer architecture."}], "temperature": 0.0, "max_tokens": 128, "stream": True}))' "$CHECKPOINT")"
curl -sS -N --max-time 60 \
    -H "Content-Type: application/json" \
    -d "$CANCEL_PAYLOAD" \
    "${BASE_URL}/v1/chat/completions" > "$CANCEL_TXT" &
STREAM_PID="$!"
sleep 1.5
kill "$STREAM_PID" >/dev/null 2>&1 || true
wait "$STREAM_PID" >/dev/null 2>&1 || true
STREAM_PID=""
sleep 0.5

FOLLOWUP_PAYLOAD="$(python3 -c 'import json, sys; print(json.dumps({"model": sys.argv[1], "messages": [{"role": "user", "content": "Reply with the single word OK."}], "temperature": 0.0, "max_tokens": 16, "stream": False}))' "$CHECKPOINT")"
curl -sS --fail --max-time 120 \
    -H "Content-Type: application/json" \
    -d "$FOLLOWUP_PAYLOAD" \
    "${BASE_URL}/v1/chat/completions" > "$FOLLOWUP_JSON"
python3 - "$FOLLOWUP_JSON" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
content = data["choices"][0]["message"]["content"]
assert isinstance(content, str) and len(content.strip()) > 0, data
print("cancel_recovery_ok=1")
PY

echo "[5/5] Check /metrics and KV cache cleanup"
curl -sS --fail --max-time 10 "${BASE_URL}/metrics" > "$METRICS_TXT"
python3 - "$METRICS_TXT" "$FOLLOWUP_JSON" <<'PY'
import json, math, re, sys
text = open(sys.argv[1]).read()
followup = json.load(open(sys.argv[2]))
assert 'backend="native-mlx"' in text, "missing native-mlx backend label"
assert 'backend="paged-mlx-qwen4"' in text, "missing paged-mlx-qwen4 cache label"
assert "mlx_latency_by_backend_ms" in text, "missing mlx_latency_by_backend_ms"
assert 'mlx_worker_cancellations_by_backend_total{backend="native-mlx"' in text, (
    "missing native worker cancellation counter"
)
used = re.search(
    r'mlx_kv_cache_pages_by_backend\{[^}]*backend="paged-mlx-qwen4"[^}]*state="used"[^}]*\}\s+([0-9.]+)',
    text,
)
assert used is not None, "missing used page gauge"
usage = followup["usage"]
followup_pages = math.ceil((usage["prompt_tokens"] + usage["completion_tokens"]) / 16)
assert int(float(used.group(1))) <= followup_pages, (
    f"KV pages leaked from prior/cancelled requests: used={used.group(1)} > followup_pages={followup_pages}"
)
print(f"metrics_used_pages_last_step={int(float(used.group(1)))}")
print("metrics_cleanup_ok=1")
PY

echo "qwen4_ok=1"
