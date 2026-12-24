#!/usr/bin/env bash
#
# Supertonic 3 text-to-speech host-only validation through the public gateway.
# Run this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_speech_synthesis.sh [options]
#   bash mlx-host-validation/scripts/native_speech_synthesis.sh --help
#
# What it checks, against one gateway whose only model is the checkpoint:
#   - /ready reports the model
#   - /v1/audio/speech returns mono 48 kHz OGG/Opus for English, Vietnamese,
#     and Japanese, and the same WAV bytes for the same request
#   - an unknown voice, language, or format and an empty or too long input
#     return 400 without quoting the input
#   - chat and transcription requests return 404
#   - a short request still succeeds after an abandoned long one
#   - /metrics exposes the audio duration counter and speech latency gauges
#   - the gateway log does not contain the input text
#
# It does not judge how the speech sounds: listen to the clips it leaves in the
# captures directory.
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal
#   - `uv` environment for `python/`, `cargo`, and `ffmpeg` with libopus
#   - network access or a warm Hugging Face cache for the checkpoint
#
# Expected success signals:
#   - `speech_privacy_ok=1`
#   - `speech_ready_ok=1`
#   - `speech_opus_ok=1`
#   - `speech_wav_ok=1`
#   - `speech_errors_ok=1`
#   - `speech_metrics_ok=1`
#   - `speech_synthesis_validation_ok=1`
#
# Expected failure signals:
#   - non-zero exit
#   - the model never becomes ready
#   - silent or malformed audio, or an unexpected HTTP status

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"
cli_describe "Validate text-to-speech with a Supertonic 3 checkpoint through the public gateway."
cli_option MODEL --model MLX_SPEECH_SYNTHESIS_MODEL string \
    "ambassadia/supertonic-3-mlx" "Supertonic 3 checkpoint in the MLX layout."
cli_option PORT --port MLX_SPEECH_SYNTHESIS_PORT port 18220 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_SPEECH_SYNTHESIS_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for the model to become ready."
cli_option REQUEST_TIMEOUT --request-timeout MLX_SPEECH_SYNTHESIS_REQUEST_TIMEOUT int 60 \
    "Seconds allowed for each HTTP request."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_SPEECH_SYNTHESIS_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-speech-synthesis" "Directory for logs, configs, and captures."
cli_option SKIP_BUILD --skip-build MLX_SPEECH_SYNTHESIS_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_speech_synthesis.sh --port 18221"
cli_parse "$@"
cli_require_free_port "$PORT" --port

BASE_URL="http://127.0.0.1:$PORT"
GATEWAY_LOG="$ARTIFACTS_DIR/gateway.log"
CONFIG_PATH="$ARTIFACTS_DIR/runtime.toml"
CAPTURE_DIR="$ARTIFACTS_DIR/captures"
GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-speech-synthesis-$PORT.sock"
SPEECH_PATH="/v1/audio/speech"
mkdir -p "$CAPTURE_DIR"

GATEWAY_PID=""
stop_gateway() {
    if [[ -n "$GATEWAY_PID" ]] && kill -0 "$GATEWAY_PID" >/dev/null 2>&1; then
        kill "$GATEWAY_PID" >/dev/null 2>&1 || true
        wait "$GATEWAY_PID" >/dev/null 2>&1 || true
    fi
    GATEWAY_PID=""
}
trap stop_gateway EXIT

post_json() {
    local name="$1" path="$2" expected="$3" body="$4"
    local status
    status=$(printf '%s' "$body" | curl -sS --max-time "$REQUEST_TIMEOUT" \
        -o "$CAPTURE_DIR/$name" -D "$CAPTURE_DIR/$name.headers" -w '%{http_code}' \
        -X POST "$BASE_URL$path" -H 'Content-Type: application/json' --data-binary @-)
    if [[ "$status" != "$expected" ]]; then
        echo "$name: expected HTTP $expected, got $status; inspect $CAPTURE_DIR/$name and $GATEWAY_LOG" >&2
        exit 1
    fi
}

speech_body() {
    printf '{"model":"%s","voice":"%s","language":"%s","response_format":"%s","input":"%s"}' \
        "$MODEL" "$1" "$2" "$3" "$4"
}

if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi
for tool in ffmpeg ffprobe; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "$tool is required: brew install ffmpeg" >&2
        exit 1
    fi
done

echo "[1/6] Sync Python environment and build the gateway"
if [[ "$SKIP_BUILD" == "1" ]]; then
    echo "build_skipped=1"
else
    uv --directory "$PYTHON_DIR" sync --group dev
    cargo build --manifest-path "$ROOT/Cargo.toml" -p mlx_runtime_gateway
fi

echo "[2/6] Start the gateway and wait for the model"
uv --directory "$PYTHON_DIR" run python - <<'PY' \
    "$ROOT/config/runtime.toml" "$CONFIG_PATH" "$MODEL" "$PORT" "$SOCKET_PATH"
import pathlib
import sys

source_path, config_path, model, port, socket_path = sys.argv[1:]
config = pathlib.Path(source_path).read_text()
for old, new in (
    ("port = 8000", f"port = {port}"),
    ('model = "mlx-community/Qwen2.5-7B-Instruct-4bit"', f'model = "{model}"'),
    ('ipc_path = "/tmp/mlx-runtime.sock"', f'ipc_path = "{socket_path}"'),
):
    if old not in config:
        raise SystemExit(f"config/runtime.toml no longer contains {old!r}")
    config = config.replace(old, new, 1)
pathlib.Path(config_path).write_text(config)
PY
rm -f "$GATEWAY_LOG" "$SOCKET_PATH"
(
    cd "$ROOT"
    exec env MLX_RUNTIME_CONFIG="$CONFIG_PATH" "$GATEWAY_BIN"
) >"$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$GATEWAY_LOG"
curl -fsS --max-time 10 "$BASE_URL/ready" >"$CAPTURE_DIR/ready.json"

echo "[3/6] Synthesize speech"
ENGLISH="Zebra lantern: the meeting moved to Thursday, and the total is 12,450 dollars."
post_json en.ogg "$SPEECH_PATH" 200 "$(speech_body F1 en opus "$ENGLISH")"
post_json vi.ogg "$SPEECH_PATH" 200 \
    "$(speech_body F1 vi opus "Cuộc họp đã chuyển sang thứ Năm, tổng là 12.450.000 đồng.")"
post_json ja.ogg "$SPEECH_PATH" 200 \
    "$(speech_body F1 ja opus "会議は木曜日に変更され、合計は12,450円です。")"
post_json first.wav "$SPEECH_PATH" 200 "$(speech_body M1 en wav "$ENGLISH")"
post_json second.wav "$SPEECH_PATH" 200 "$(speech_body M1 en wav "$ENGLISH")"

echo "[4/6] Error paths and endpoints that are not served"
LONG_TEXT="$(printf 'Zebra %.0s' {1..683})"
post_json unknown-voice.json "$SPEECH_PATH" 400 "$(speech_body nova en opus "$ENGLISH")"
post_json unknown-language.json "$SPEECH_PATH" 400 "$(speech_body F1 xx opus "$ENGLISH")"
post_json unknown-format.json "$SPEECH_PATH" 400 "$(speech_body F1 en aac "$ENGLISH")"
post_json empty.json "$SPEECH_PATH" 400 "$(speech_body F1 en opus "  ")"
post_json too-long.json "$SPEECH_PATH" 400 "$(speech_body F1 en opus "$LONG_TEXT")"
post_json chat.json /v1/chat/completions 404 \
    "{\"model\":\"$MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Zebra lantern\"}]}"
post_json transcription.json /v1/audio/transcriptions 404 '{}'

echo "[5/6] Abandon a long request, then send a short one"
printf '%s' "$(speech_body F1 en opus "${LONG_TEXT:0:4096}")" |
    curl -s --max-time 1 -o /dev/null -X POST "$BASE_URL$SPEECH_PATH" \
        -H 'Content-Type: application/json' --data-binary @- || true
post_json after-abandoned.ogg "$SPEECH_PATH" 200 "$(speech_body F1 en opus "Hello.")"
curl -fsS --max-time 10 "$BASE_URL/metrics" >"$CAPTURE_DIR/metrics.txt"

echo "[6/6] Verify captured responses"
if grep -qiE "zebra|lantern|cuộc họp|会議" "$GATEWAY_LOG"; then
    echo "input text reached the gateway log: $GATEWAY_LOG" >&2
    exit 1
fi
echo "speech_privacy_ok=1"
uv --directory "$PYTHON_DIR" run python - <<'PY' "$CAPTURE_DIR" "$MODEL"
import array
import json
import pathlib
import subprocess
import sys
import wave

captures = pathlib.Path(sys.argv[1])
ready = json.loads((captures / "ready.json").read_text())
if ready["model"] != sys.argv[2] or not ready["ready"]:
    raise SystemExit(f"/ready: {ready}")
print("speech_ready_ok=1")


def decoded_samples(name: str) -> array.array:
    command = ["ffmpeg", "-v", "error", "-i", str(captures / name), "-f", "s16le", "-"]
    return array.array("h", subprocess.run(command, capture_output=True, check=True).stdout)


def content_type(name: str) -> str:
    for line in (captures / f"{name}.headers").read_text().lower().splitlines():
        if line.startswith("content-type:"):
            return line.split(":", 1)[1].strip()
    raise SystemExit(f"{name}: no content type")


for name in ("en.ogg", "vi.ogg", "ja.ogg", "after-abandoned.ogg"):
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-of", "json", "-show_entries"]
        + ["stream=codec_name,channels,sample_rate:format=format_name,duration"]
        + [str(captures / name)],
        capture_output=True,
        check=True,
    )
    details = json.loads(probe.stdout)
    stream, container = details["streams"][0], details["format"]
    found = (
        content_type(name),
        container["format_name"],
        stream["codec_name"],
        stream["channels"],
        stream["sample_rate"],
    )
    if found != ("audio/ogg", "ogg", "opus", 1, "48000"):
        raise SystemExit(f"{name}: {found}")
    duration = float(container["duration"])
    shortest = 0.3 if name == "after-abandoned.ogg" else 2.0
    if not shortest < duration < 20.0:
        raise SystemExit(f"{name}: implausible duration {duration}")
    if max(map(abs, decoded_samples(name))) < 1000:
        raise SystemExit(f"{name}: the clip is silent")
    print(f"speech_duration_{name.split('.')[0].replace('-', '_')}={duration:.2f}")
print("speech_opus_ok=1")

with wave.open(str(captures / "first.wav")) as clip:
    found = (clip.getnchannels(), clip.getsampwidth(), clip.getframerate())
if found != (1, 2, 44100) or content_type("first.wav") != "audio/wav":
    raise SystemExit(f"first.wav: {found} {content_type('first.wav')}")
if (captures / "first.wav").read_bytes() != (captures / "second.wav").read_bytes():
    raise SystemExit("the same request returned different audio")
print("speech_wav_ok=1")

for name in ("unknown-voice", "unknown-language", "unknown-format", "empty", "too-long"):
    body = (captures / f"{name}.json").read_text()
    error = json.loads(body)["error"]
    if error["code"] != "INVALID_REQUEST" or not error["message"] or not error["type"]:
        raise SystemExit(f"{name}: {error}")
    if "zebra" in body.lower():
        raise SystemExit(f"{name}: the error quotes the input")
for name in ("chat", "transcription"):
    error = json.loads((captures / f"{name}.json").read_text())["error"]
    if error["code"] != "ENDPOINT_NOT_SERVED":
        raise SystemExit(f"{name}: {error}")
print("speech_errors_ok=1")

metrics = (captures / "metrics.txt").read_text()
for needle in (
    'mlx_audio_output_ms_by_backend_total{backend="mlx-speech"}',
    'kind="speech_inference"',
    'kind="speech_encode"',
):
    if needle not in metrics:
        raise SystemExit(f"metrics missing {needle}")
print("speech_metrics_ok=1")
PY

echo "gateway_log=$GATEWAY_LOG"
echo "captures=$CAPTURE_DIR"
echo "speech_synthesis_validation_ok=1"
