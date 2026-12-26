#!/usr/bin/env bash
#
# Whisper speech-to-text host-only validation through the public gateway.
# Run this on an Apple Silicon Mac with Metal available.
#
# Usage:
#   bash mlx-host-validation/scripts/native_audio_transcription.sh [options]
#   bash mlx-host-validation/scripts/native_audio_transcription.sh --help
#
# What it checks, against one native-mlx gateway that serves a chat model and
# a Whisper transcription model in the same worker:
#   - the transcription model warms up and reports ready on /models/{model}/ready
#   - /v1/audio/transcriptions returns the spoken sentence for json, text,
#     verbose_json (segments + words), srt, and vtt
#   - /v1/audio/translations runs the translate task
#   - an m4a upload succeeds when ffmpeg is on PATH, and returns 400 naming
#     ffmpeg when it is not
#   - a ~90-second upload with pauses (longer than one 30-second Whisper
#     window) returns every sentence, with ordered segments that reach past
#     30 seconds and stay inside the audio, in json and in verbose_json with
#     word timestamps; with --transcription-vad auto this exercises the
#     voice-activity chunked batch path, with off the sequential window path
#   - a missing file returns 400 and /v1/audio/speech returns 404
#   - a chat completion still succeeds after the audio requests
#   - /metrics exposes the audio duration counter and audio latency gauges
#
# Then, against a second gateway whose only model is the Whisper checkpoint:
#   - /ready reports the Whisper model
#   - an ogg/opus upload returns the sentence, language `en`, and a duration
#     (skipped without ffmpeg)
#   - chat and speech requests return 404
#   - the gateway log does not contain the transcript
#
# Speech comes from the macOS `say` command, so the expected words are fixed.
#
# Host requirements:
#   - Apple Silicon (`arm64`) with Metal
#   - `uv` environment for `python/`, `cargo`, and macOS `say`
#   - network access or a warm Hugging Face cache for both checkpoints
#
# Expected success signals:
#   - `transcription_ready_ok=1`
#   - `transcription_json_ok=1`
#   - `transcription_formats_ok=1`
#   - `transcription_verbose_ok=1`
#   - `translation_ok=1`
#   - `ffmpeg_format_ok=1`
#   - `transcription_long_audio_ok=1`
#   - `audio_errors_ok=1`
#   - `chat_after_audio_ok=1`
#   - `audio_metrics_ok=1`
#   - `standalone_transcription_ok=1`
#   - `audio_transcription_validation_ok=1`
#
# Expected failure signals:
#   - non-zero exit
#   - gateway or transcription model never becomes ready
#   - a transcript missing the spoken words, or an unexpected HTTP status

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_DIR="$ROOT/python"
# shellcheck source=lib/cli.sh
source "$ROOT/mlx-host-validation/scripts/lib/cli.sh"
# shellcheck source=lib/gateway.sh
source "$ROOT/mlx-host-validation/scripts/lib/gateway.sh"
cli_describe "Validate Whisper transcription and translation endpoints next to a native-mlx chat model through the public gateway."
cli_option CHECKPOINT --checkpoint MLX_AUDIO_TRANSCRIPTION_CHECKPOINT string \
    "mlx-community/Qwen3-4B-Instruct-2507-4bit" "Chat checkpoint served by native-mlx next to Whisper."
cli_option TRANSCRIPTION_MODEL --transcription-model MLX_AUDIO_TRANSCRIPTION_MODEL string \
    "mlx-community/whisper-large-v3-turbo-asr-fp16" "Whisper checkpoint served on the audio endpoints."
cli_option QUANTIZATION --transcription-quantization MLX_AUDIO_TRANSCRIPTION_QUANTIZATION string \
    "none" "worker.transcription_quantization: none, 8bit, or 4bit."
cli_option VAD --transcription-vad MLX_AUDIO_TRANSCRIPTION_VAD string \
    "auto" "worker.transcription_vad: auto (chunk long audio by voice activity) or off."
cli_option KV_CACHE --kv-cache-memory MLX_AUDIO_TRANSCRIPTION_KV_CACHE string "1GiB" \
    "KV pool of the chat model; one short chat request needs little."
cli_option PORT --port MLX_AUDIO_TRANSCRIPTION_PORT port 18200 "Gateway port."
cli_option HEALTH_TIMEOUT --health-timeout MLX_AUDIO_TRANSCRIPTION_HEALTH_TIMEOUT int 600 \
    "Seconds to wait for the chat model and then the transcription model to become ready."
cli_option REQUEST_TIMEOUT --request-timeout MLX_AUDIO_TRANSCRIPTION_REQUEST_TIMEOUT int 300 \
    "Seconds allowed for each HTTP request."
cli_option ARTIFACTS_DIR --artifacts-dir MLX_AUDIO_TRANSCRIPTION_ARTIFACTS_DIR path \
    "${TMPDIR:-/tmp}/mlx-runtime-audio-transcription" "Directory for logs, configs, audio, and captures."
cli_option SKIP_BUILD --skip-build MLX_AUDIO_TRANSCRIPTION_SKIP_BUILD bool 0 \
    "Skip uv sync and cargo build; reuse the existing environment and gateway binary."
cli_example "bash mlx-host-validation/scripts/native_audio_transcription.sh --port 18210"
cli_example "bash mlx-host-validation/scripts/native_audio_transcription.sh --transcription-model mlx-community/whisper-tiny-asr-fp16"
cli_example "bash mlx-host-validation/scripts/native_audio_transcription.sh --transcription-quantization 8bit --transcription-vad off"
cli_parse "$@"
case "$QUANTIZATION" in none | 8bit | 4bit) ;; *)
    echo "--transcription-quantization must be none, 8bit, or 4bit, got $QUANTIZATION" >&2
    exit 2
    ;;
esac
case "$VAD" in auto | off) ;; *)
    echo "--transcription-vad must be auto or off, got $VAD" >&2
    exit 2
    ;;
esac
cli_require_free_port "$PORT" --port

BASE_URL="http://127.0.0.1:$PORT"
GATEWAY_LOG="$ARTIFACTS_DIR/gateway.log"
CONFIG_PATH="$ARTIFACTS_DIR/runtime.toml"
CAPTURE_DIR="$ARTIFACTS_DIR/captures"
SPEECH_WAV="$ARTIFACTS_DIR/speech.wav"
SPEECH_M4A="$ARTIFACTS_DIR/speech.m4a"
SPEECH_OGG="$ARTIFACTS_DIR/speech.ogg"
LONG_SCRIPT="$ARTIFACTS_DIR/long-speech.txt"
LONG_WAV="$ARTIFACTS_DIR/long-speech.wav"
STANDALONE_LOG="$ARTIFACTS_DIR/standalone-gateway.log"
STANDALONE_CONFIG_PATH="$ARTIFACTS_DIR/standalone-runtime.toml"
GATEWAY_BIN="$ROOT/target/debug/mlx_runtime_gateway"
SOCKET_PATH="/tmp/mlx-audio-transcription-$PORT.sock"
SENTENCE="The quick brown fox jumps over the lazy dog."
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
    status=$(curl -sS --max-time "$REQUEST_TIMEOUT" -o "$CAPTURE_DIR/$name" -w '%{http_code}' \
        -X POST "$BASE_URL$path" -H 'Content-Type: application/json' --data "$body")
    if [[ "$status" != "$expected" ]]; then
        echo "$path: expected HTTP $expected, got $status; inspect $CAPTURE_DIR/$name" >&2
        exit 1
    fi
}

post_audio() {
    local name="$1" endpoint="$2" expected="$3"
    shift 3
    local status
    status=$(curl -sS --max-time "$REQUEST_TIMEOUT" -o "$CAPTURE_DIR/$name" -w '%{http_code}' \
        -X POST "$BASE_URL/v1/audio/$endpoint" "$@")
    if [[ "$status" != "$expected" ]]; then
        echo "$name: expected HTTP $expected, got $status; inspect $CAPTURE_DIR/$name and $GATEWAY_LOG" >&2
        exit 1
    fi
}

echo "[1/7] Sync Python environment and build the gateway"
if [[ "$SKIP_BUILD" == "1" ]]; then
    echo "build_skipped=1"
else
    uv --directory "$PYTHON_DIR" sync --group dev
    cargo build --manifest-path "$ROOT/Cargo.toml" -p mlx_runtime_gateway
fi
if [[ "$(uname -m)" != "arm64" ]]; then
    echo "expected Apple Silicon arm64 host" >&2
    exit 1
fi

echo "[2/7] Synthesize speech and write the runtime config"
say -o "$SPEECH_WAV" --data-format=LEI16@16000 "$SENTENCE"
say -o "$SPEECH_M4A" --file-format=m4af --data-format=aac "$SENTENCE"
: >"$LONG_SCRIPT"
for _round in 1 2 3; do
    for line in \
        "The harbor opened at dawn and the fishing boats returned with silver nets." \
        "Our committee approved the new library budget after a long debate." \
        "A sudden thunderstorm flooded the narrow streets near the old cathedral." \
        "The engineers tested the bridge with heavy trucks for three days." \
        "Fresh oranges and warm bread were sold at the corner market every morning." \
        "The orchestra rehearsed the symphony until the violins sounded perfect." \
        "Several volunteers planted maple trees along the river path in autumn." \
        "The pilot announced a smooth landing despite the strong mountain winds."; do
        printf '%s [[slnc 800]]\n' "$line" >>"$LONG_SCRIPT"
    done
done
say -o "$LONG_WAV" --file-format=WAVE --data-format=LEI16@16000 -f "$LONG_SCRIPT"
uv --directory "$PYTHON_DIR" run python - <<'PY' \
    "$ROOT/config/runtime.toml" "$CONFIG_PATH" "$CHECKPOINT" "$TRANSCRIPTION_MODEL" "$PORT" "$SOCKET_PATH" "$STANDALONE_CONFIG_PATH" "$KV_CACHE" "$QUANTIZATION" "$VAD"
import pathlib
import sys

source = pathlib.Path(sys.argv[1]).read_text()
for needle in ("port = 8000", 'model = "mlx-community/Qwen2.5-7B-Instruct-4bit"', 'ipc_path = "/tmp/mlx-runtime.sock"'):
    if needle not in source:
        raise SystemExit(f"config/runtime.toml no longer contains {needle!r}")
source = source.replace("port = 8000", f"port = {sys.argv[5]}", 1)
source = source.replace('backend = "v1"', 'backend = "native-mlx"')
mode_lines = (
    f'transcription_quantization = "{sys.argv[9]}"\n'
    f'transcription_vad = "{sys.argv[10]}"'
)
source = source.replace(
    'model = "mlx-community/Qwen2.5-7B-Instruct-4bit"',
    f'model = "{sys.argv[3]}"\ntranscription_model = "{sys.argv[4]}"\n{mode_lines}',
    1,
)
source = source.replace(
    'ipc_path = "/tmp/mlx-runtime.sock"',
    f'ipc_path = "{sys.argv[6]}"',
    1,
)
pathlib.Path(sys.argv[2]).write_text(
    source.replace("utilization = 0.5\n", f'utilization = 0.5\nkv_cache_bytes = "{sys.argv[8]}"\n', 1)
)
if "utilization = 0.5\n" not in source:
    raise SystemExit("config/runtime.toml no longer contains 'utilization = 0.5'")
standalone = source.replace(
    f'model = "{sys.argv[3]}"\ntranscription_model = "{sys.argv[4]}"\n{mode_lines}',
    f'model = "{sys.argv[4]}"\n{mode_lines}',
    1,
)
pathlib.Path(sys.argv[7]).write_text(standalone)
PY

echo "[3/7] Start the gateway and wait for both models"
rm -f "$GATEWAY_LOG" "$SOCKET_PATH"
(
    cd "$ROOT"
    exec env MLX_RUNTIME_CONFIG="$CONFIG_PATH" "$GATEWAY_BIN"
) >"$GATEWAY_LOG" 2>&1 &
GATEWAY_PID=$!
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$GATEWAY_LOG"
ENCODED_MODEL="${TRANSCRIPTION_MODEL//\//%2F}"
deadline=$((SECONDS + HEALTH_TIMEOUT))
until curl -sf --max-time 2 "$BASE_URL/models/$ENCODED_MODEL/ready" >/dev/null; do
    state="$(curl -s --max-time 2 "$BASE_URL/models/$ENCODED_MODEL/status" || true)"
    if [[ "$state" == *'"state":"failed"'* ]]; then
        echo "transcription model failed to load: $state" >&2
        gateway_log_tail "$GATEWAY_LOG"
        exit 1
    fi
    if ((SECONDS >= deadline)); then
        echo "transcription model not ready within ${HEALTH_TIMEOUT}s: $state" >&2
        gateway_log_tail "$GATEWAY_LOG"
        exit 1
    fi
    sleep 1
done
echo "transcription_ready_ok=1"

echo "[4/7] Transcribe and translate"
MODEL_FIELD=(-F "model=$TRANSCRIPTION_MODEL")
post_audio json.json transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_WAV" -F language=en
post_audio text.txt transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_WAV" -F response_format=text
post_audio subtitles.srt transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_WAV" -F response_format=srt
post_audio subtitles.vtt transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_WAV" -F response_format=vtt
post_audio verbose.json transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_WAV" \
    -F response_format=verbose_json -F "timestamp_granularities[]=word" -F "timestamp_granularities[]=segment"
post_audio translation.json translations 200 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_WAV" -F response_format=verbose_json
if command -v ffmpeg >/dev/null 2>&1; then
    FFMPEG_PRESENT=1
    post_audio m4a.json transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_M4A"
else
    FFMPEG_PRESENT=0
    post_audio m4a.json transcriptions 400 "${MODEL_FIELD[@]}" -F "file=@$SPEECH_M4A"
fi
post_audio long.json transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$LONG_WAV"
post_audio long-verbose.json transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$LONG_WAV" \
    -F response_format=verbose_json -F "timestamp_granularities[]=word" -F "timestamp_granularities[]=segment"

echo "[5/7] Error paths and chat after audio"
post_audio missing-file.json transcriptions 400 "${MODEL_FIELD[@]}"
SPEECH_BODY='{"model":"tts","input":"hello","voice":"alloy"}'
post_json speech.json /v1/audio/speech 404 "$SPEECH_BODY"
post_json chat.json /v1/chat/completions 200 \
    "{\"model\":\"$CHECKPOINT\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}],\"max_tokens\":8,\"temperature\":0}"
curl -fsS --max-time 10 "$BASE_URL/metrics" >"$CAPTURE_DIR/metrics.txt"

echo "[6/7] Verify captured responses"
uv --directory "$PYTHON_DIR" run python - <<'PY' "$CAPTURE_DIR" "$FFMPEG_PRESENT"
import json
import pathlib
import re
import sys

captures = pathlib.Path(sys.argv[1])
ffmpeg_present = sys.argv[2] == "1"
expected = {"quick", "brown", "fox", "lazy", "dog"}


def words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def require_sentence(name: str, text: str) -> None:
    missing = expected - words(text)
    if missing:
        raise SystemExit(f"{name}: transcript {text!r} is missing {sorted(missing)}")


payload = json.loads((captures / "json.json").read_text())
require_sentence("json", payload["text"])
if payload["language"] != "en" or not 1.0 < payload["duration"] < 10.0:
    raise SystemExit(f"json: language/duration {payload['language']}/{payload['duration']}")
if payload["usage"]["type"] != "duration" or payload["usage"]["seconds"] < 1:
    raise SystemExit(f"json: unexpected usage {payload['usage']}")
print(f"transcription_json_text={payload['text']!r}")
print("transcription_json_ok=1")

text = (captures / "text.txt").read_text()
require_sentence("text", text)
srt = (captures / "subtitles.srt").read_text()
if not re.match(r"1\n\d\d:\d\d:\d\d,\d{3} --> \d\d:\d\d:\d\d,\d{3}\n", srt):
    raise SystemExit(f"srt: unexpected body {srt!r}")
require_sentence("srt", srt)
vtt = (captures / "subtitles.vtt").read_text()
if not re.match(r"WEBVTT\n\n\d\d:\d\d:\d\d\.\d{3} --> ", vtt):
    raise SystemExit(f"vtt: unexpected body {vtt!r}")
print("transcription_formats_ok=1")

verbose = json.loads((captures / "verbose.json").read_text())
if verbose["task"] != "transcribe" or verbose["language"] != "english":
    raise SystemExit(f"verbose_json: task/language {verbose['task']}/{verbose['language']}")
if not verbose["segments"] or not verbose["words"]:
    raise SystemExit("verbose_json: segments or words are empty")
if not 1.0 < verbose["duration"] < 10.0:
    raise SystemExit(f"verbose_json: implausible duration {verbose['duration']}")
ends = [word["end"] for word in verbose["words"]]
if ends != sorted(ends) or ends[-1] > verbose["duration"] + 0.5:
    raise SystemExit(f"verbose_json: word timestamps out of order or range: {ends}")
require_sentence("verbose_json", " ".join(word["word"] for word in verbose["words"]))
print(f"transcription_word_count={len(verbose['words'])}")
print("transcription_verbose_ok=1")

translation = json.loads((captures / "translation.json").read_text())
if translation["task"] != "translate":
    raise SystemExit(f"translation: task {translation['task']}")
require_sentence("translation", translation["text"])
print("translation_ok=1")

m4a = json.loads((captures / "m4a.json").read_text())
if ffmpeg_present:
    require_sentence("m4a", m4a["text"])
    print("ffmpeg_format_branch=decoded")
else:
    if "ffmpeg" not in m4a["error"]["message"]:
        raise SystemExit(f"m4a without ffmpeg: error does not name ffmpeg: {m4a}")
    print("ffmpeg_format_branch=rejected_without_ffmpeg")
print("ffmpeg_format_ok=1")

long_expected = {
    "harbor",
    "budget",
    "thunderstorm",
    "engineers",
    "oranges",
    "orchestra",
    "maple",
    "pilot",
}
long_json = json.loads((captures / "long.json").read_text())
long_missing = long_expected - words(long_json["text"])
if long_missing:
    raise SystemExit(f"long json missing {sorted(long_missing)}: {long_json['text']!r}")
long_verbose = json.loads((captures / "long-verbose.json").read_text())
if long_verbose["duration"] <= 60.0:
    raise SystemExit(f"long verbose_json duration too short: {long_verbose['duration']}")
long_segments = long_verbose["segments"]
if not long_segments or long_segments[-1]["end"] <= 30.0:
    raise SystemExit(f"long verbose_json segments did not pass 30s: {long_segments}")
if long_segments[-1]["end"] > long_verbose["duration"] + 2.0:
    raise SystemExit(f"long verbose_json segments exceeded duration: {long_segments[-1]}")
seg_starts = [seg["start"] for seg in long_segments]
if seg_starts != sorted(seg_starts):
    raise SystemExit(f"long verbose_json segments out of order: {seg_starts}")
if not long_verbose["words"]:
    raise SystemExit("long verbose_json returned no words")
print(f"transcription_long_duration={long_verbose['duration']}")
print("transcription_long_audio_ok=1")

missing = json.loads((captures / "missing-file.json").read_text())
if "'file' is required" not in missing["error"]["message"]:
    raise SystemExit(f"missing file: unexpected error {missing}")
print("audio_errors_ok=1")

chat = json.loads((captures / "chat.json").read_text())
if not chat["choices"][0]["message"]["content"].strip():
    raise SystemExit("chat after audio returned empty content")
print("chat_after_audio_ok=1")

metrics = (captures / "metrics.txt").read_text()
for needle in (
    'mlx_audio_input_ms_by_backend_total{backend="mlx-audio",task="transcribe"}',
    'mlx_audio_input_ms_by_backend_total{backend="mlx-audio",task="translate"}',
    'kind="audio_inference"',
    'modality="audio",kind="gateway_queue"',
):
    if needle not in metrics:
        raise SystemExit(f"metrics missing {needle}")
print("audio_metrics_ok=1")
PY

echo "[7/7] Serve the Whisper checkpoint as the only model"
stop_gateway
rm -f "$STANDALONE_LOG" "$SOCKET_PATH"
(
    cd "$ROOT"
    exec env MLX_RUNTIME_CONFIG="$STANDALONE_CONFIG_PATH" "$GATEWAY_BIN"
) >"$STANDALONE_LOG" 2>&1 &
GATEWAY_PID=$!
gateway_wait_ready "$PORT" "$HEALTH_TIMEOUT" "$GATEWAY_PID" "$STANDALONE_LOG"
curl -fsS --max-time 10 "$BASE_URL/ready" >"$CAPTURE_DIR/standalone-ready.json"
STANDALONE_UPLOAD="$SPEECH_WAV"
if [[ "$FFMPEG_PRESENT" == "1" ]]; then
    ffmpeg -nostdin -v error -y -i "$SPEECH_WAV" -c:a libopus -b:a 32k -ar 48000 -ac 1 "$SPEECH_OGG"
    STANDALONE_UPLOAD="$SPEECH_OGG"
fi
post_audio standalone.json transcriptions 200 "${MODEL_FIELD[@]}" -F "file=@$STANDALONE_UPLOAD"
post_json standalone-chat.json /v1/chat/completions 404 \
    "{\"model\":\"$TRANSCRIPTION_MODEL\",\"messages\":[{\"role\":\"user\",\"content\":\"Say hello.\"}]}"
post_json standalone-speech.json /v1/audio/speech 404 "$SPEECH_BODY"
if grep -qi "brown fox" "$STANDALONE_LOG"; then
    echo "transcript text reached the gateway log: $STANDALONE_LOG" >&2
    exit 1
fi
uv --directory "$PYTHON_DIR" run python - <<'PY' "$CAPTURE_DIR" "$TRANSCRIPTION_MODEL"
import json
import pathlib
import sys

captures = pathlib.Path(sys.argv[1])
ready = json.loads((captures / "standalone-ready.json").read_text())
if ready["model"] != sys.argv[2] or not ready["ready"]:
    raise SystemExit(f"standalone /ready: {ready}")
payload = json.loads((captures / "standalone.json").read_text())
if "brown fox" not in payload["text"].lower() or payload["language"] != "en":
    raise SystemExit(f"standalone transcription: {payload}")
if not 1.0 < payload["duration"] < 10.0:
    raise SystemExit(f"standalone duration: {payload['duration']}")
for name in ("standalone-chat.json", "standalone-speech.json"):
    error = json.loads((captures / name).read_text())["error"]
    if error["code"] != "ENDPOINT_NOT_SERVED":
        raise SystemExit(f"{name}: {error}")
print("standalone_transcription_ok=1")
PY

echo "gateway_log=$GATEWAY_LOG"
echo "audio_transcription_validation_ok=1"
