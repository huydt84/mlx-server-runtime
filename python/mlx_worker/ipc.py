"""Line-based IPC helpers for bootstrap and inference frames, including VLM image content."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

ModelState = Literal[
    "not_loaded",
    "downloading",
    "verifying",
    "loading_weights",
    "initializing_runtime",
    "warming_up",
    "ready",
    "degraded",
    "failed",
    "unloading",
]

ModelKind = Literal[
    "chat",
    "speech-to-text",
    "text-to-speech",
    "embedding",
    "rerank",
    "image-generation",
    "world-model",
]
"""What a model does, which decides the HTTP endpoints an instance serves."""

WorldPooling = Literal["mean", "tokens"]
"""How world-model patch tokens are reduced before encoding."""

SpeechFormat = Literal["opus", "wav"]
"""Encoding of a synthesized clip: OGG/Opus or 16-bit PCM WAV."""


@dataclass(frozen=True)
class WorkerReady:
    """Worker ready signal."""


@dataclass(frozen=True)
class WorkerError:
    """Worker startup error."""

    message: str
    error: ModelError | None = None


@dataclass(frozen=True)
class ModelError:
    """Model lifecycle error information."""

    code: str
    message: str
    at: int
    backend: str | None = None
    stage: str | None = None
    category: str | None = None
    detail: str | None = None


@dataclass(frozen=True)
class ModelLoadProgress:
    """Optional model loading progress details."""

    downloaded_bytes: int | None = None
    total_bytes: int | None = None
    loaded_tensors: int | None = None
    total_tensors: int | None = None
    current_phase: str | None = None


@dataclass(frozen=True)
class ModelStatus:
    """Detailed model lifecycle status."""

    model: str
    revision: str | None
    state: ModelState
    ready: bool
    servable: bool
    progress: ModelLoadProgress | None
    device: str | None
    dtype: str | None
    loaded_at: int | None
    started_loading_at: int | None
    last_transition_at: int
    last_error: ModelError | None
    warmup_passed: bool
    last_warmup_at: int | None
    last_warmup_latency_ms: int | None
    kind: ModelKind | None = None
    supports_images: bool = False


@dataclass(frozen=True)
class ImageContent:
    """An image URL or local path for VLM requests."""

    url: str
    detail: str = "auto"


@dataclass(frozen=True)
class TextContent:
    """A text segment within a multi-part message."""

    text: str


ContentPart = ImageContent | TextContent


@dataclass(frozen=True)
class ToolCall:
    """One function call made by the assistant.

    *arguments* is JSON text for an object, as in the OpenAI API.
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ToolCallDelta:
    """A complete tool call streamed at *index* within the reply."""

    index: int
    call: ToolCall


@dataclass(frozen=True)
class ChatMessage:
    """One chat message from the OpenAI-style request.

    For text-only requests, *content* is a plain string (backward compatible).
    For VLM requests, *content* is a list of ``ContentPart`` items (text or image).
    An assistant message that only calls tools has empty *content*.
    """

    role: Literal["system", "user", "assistant", "tool"]
    content: str | tuple[ContentPart, ...]
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None


@dataclass(frozen=True)
class ChatCompletionRequest:
    """A non-streaming worker request."""

    request_id: str
    model: str
    messages: list[ChatMessage]
    max_tokens: int
    temperature: float
    top_p: float
    max_prompt_tokens: int
    max_completion_tokens: int
    max_total_tokens_per_request: int
    stop: tuple[str, ...] = ()
    stream: bool = False
    tools: tuple[dict[str, Any], ...] = ()
    parallel_tool_calls: bool = True


@dataclass(frozen=True)
class ChatCompletionResponse:
    """A non-streaming worker response."""

    request_id: str
    model: str
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    image_count: int | None = None
    image_preprocess_latency_ms: int | None = None
    prompt_template_latency_ms: int | None = None
    prompt_cache_hit: bool | None = None
    cached_tokens: int | None = None
    prompt_cache_bytes: int | None = None
    active_batch_cache_bytes: int | None = None
    prompt_batch_size: int | None = None
    decode_batch_size: int | None = None
    configured_prompt_batch_size: int | None = None
    configured_decode_batch_size: int | None = None
    backend: str | None = None
    modality: str | None = None
    apc_mode: str | None = None
    scheduler_stage: str | None = None
    cancellation_stage: str | None = None
    queue_time_ms: int | None = None
    gateway_queue_wait_ms: int | None = None
    scheduler_queue_wait_ms: int | None = None
    prefill_time_ms: int | None = None
    ttft_ms: int | None = None
    decode_time_ms: int | None = None
    completion_time_ms: int | None = None
    scheduler_tick_latency_ms: int | None = None
    cancellation_latency_ms: int | None = None
    arbitration_delay_ms: int | None = None
    worker_cancellation_count: int | None = None
    worker_error_count: int | None = None
    vision_feature_cache_hit: bool | None = None
    vision_feature_cache_bytes: int | None = None
    vision_feature_cache_entries: int | None = None
    vision_feature_cache_evictions: int | None = None
    vision_encoder_latency_ms: int | None = None
    embedding_latency_ms: int | None = None
    prompt_cache_entries: int | None = None
    prompt_cache_evictions: int | None = None
    peak_memory_bytes: int | None = None
    image_width: int | None = None
    image_height: int | None = None
    reasoning: str | None = None
    tool_calls: tuple[ToolCall, ...] = ()
    tool_parser: str | None = None
    tool_parse_failures: int | None = None


@dataclass(frozen=True)
class ChatCompletionDelta:
    """A streamed completion delta."""

    request_id: str
    delta: str
    reasoning: str | None = None
    tool_calls: tuple[ToolCallDelta, ...] = ()


@dataclass(frozen=True)
class CancelRequest:
    """A cancellation request for an in-flight completion."""

    request_id: str


@dataclass(frozen=True)
class BenchmarkResetRequest:
    """An idle-only benchmark state reset request."""

    request_id: str
    clear_cache: bool
    reset_counters: bool


@dataclass(frozen=True)
class BenchmarkResetState:
    """Worker state returned after a benchmark reset."""

    request_id: str
    scheduler_idle: bool
    cache_state: dict[str, Any]
    model_preserved: bool = True
    graphs_preserved: bool = True


@dataclass(frozen=True)
class TranscriptionRequest:
    """An audio transcription or translation request.

    Attributes:
        request_id: Gateway-assigned request identifier.
        model: Speech-to-text model requested by the client.
        task: ``"transcribe"`` or ``"translate"`` (any language to English).
        audio_base64: Uploaded audio file bytes, standard base64 encoded.
        filename: Uploaded file name, used only as a format hint.
        language: Input language code or name; detected when ``None``.
        prompt: Text that conditions the first decoding window.
        temperature: Sampling temperature; ``0`` enables temperature fallback.
        word_timestamps: Whether word-level timestamps are requested.
    """

    request_id: str
    model: str
    task: Literal["transcribe", "translate"]
    audio_base64: str
    filename: str | None = None
    language: str | None = None
    prompt: str | None = None
    temperature: float = 0.0
    word_timestamps: bool = False


@dataclass(frozen=True)
class TranscriptionSegment:
    """One decoded Whisper segment."""

    id: int
    seek: int
    start: float
    end: float
    text: str
    tokens: tuple[int, ...]
    temperature: float
    avg_logprob: float
    compression_ratio: float
    no_speech_prob: float


@dataclass(frozen=True)
class TranscriptionWord:
    """One word with timestamps."""

    word: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptionResponse:
    """A completed transcription or translation.

    Attributes:
        request_id: Request identifier copied from the request.
        model: Model that served the request.
        task: Task that was run.
        text: Full output text.
        language: Input language as the lowercase English name Whisper uses.
        language_code: Same language as an ISO 639-1 code.
        duration: Decoded input duration in seconds.
        segments: Decoded segments.
        words: Words with timestamps, when requested.
        audio_decode_latency_ms: Time spent decoding the upload into samples.
        inference_latency_ms: Time spent in Whisper inference.
    """

    request_id: str
    model: str
    task: Literal["transcribe", "translate"]
    text: str
    language: str
    language_code: str
    duration: float
    segments: tuple[TranscriptionSegment, ...] = ()
    words: tuple[TranscriptionWord, ...] = ()
    audio_decode_latency_ms: int | None = None
    inference_latency_ms: int | None = None


@dataclass(frozen=True)
class SpeechRequest:
    """A text-to-speech request.

    Attributes:
        request_id: Gateway-assigned request identifier.
        model: Text-to-speech model requested by the client.
        input: Plain text to speak. Left out of ``repr`` so it cannot reach a
            log or an error message.
        voice: Voice name provided by the model.
        language: ISO 639-1 language of the text, when the client names one.
        response_format: Encoding of the returned clip.
    """

    request_id: str
    model: str
    input: str = field(repr=False)
    voice: str
    language: str | None = None
    response_format: SpeechFormat = "opus"


@dataclass(frozen=True)
class SpeechResponse:
    """A synthesized clip.

    Attributes:
        request_id: Request identifier copied from the request.
        model: Model that served the request.
        audio_base64: Encoded clip, standard base64 encoded.
        duration: Clip duration in seconds.
        inference_latency_ms: Time spent in model inference.
        audio_encode_latency_ms: Time spent encoding samples.
    """

    request_id: str
    model: str
    audio_base64: str = field(repr=False)
    duration: float
    inference_latency_ms: int | None = None
    audio_encode_latency_ms: int | None = None


@dataclass(frozen=True)
class ImageRequest:
    """An image generation or editing request.

    Attributes:
        request_id: Gateway-assigned request identifier.
        model: Image model requested by the client.
        prompt: Text to draw or change to make. Left out of ``repr`` so it
            cannot reach a log or an error message.
        width: Image width in pixels, or ``None`` to let the worker choose.
        height: Image height in pixels, or ``None`` to let the worker choose.
        steps: Denoising steps, or ``None`` for the model's default.
        seed: Noise seed, or ``None`` for a random one.
        count: Images to draw.
        references_base64: Encoded reference images to edit.
    """

    request_id: str
    model: str
    prompt: str = field(repr=False)
    width: int | None = None
    height: int | None = None
    steps: int | None = None
    seed: int | None = None
    count: int = 1
    references_base64: tuple[str, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class ImageResponse:
    """The images of one request.

    Attributes:
        request_id: Request identifier copied from the request.
        model: Model that served the request.
        images_base64: PNG files, each standard base64 encoded.
        width: Image width in pixels.
        height: Image height in pixels.
        seed: Noise seed of the first image; each later image adds one.
        text_encode_latency_ms: Time spent encoding the prompt and references.
        denoise_latency_ms: Time spent in denoising steps.
        decode_latency_ms: Time spent turning latents into pixels.
        image_encode_latency_ms: Time spent encoding PNG files.
    """

    request_id: str
    model: str
    images_base64: tuple[str, ...] = field(repr=False)
    width: int
    height: int
    seed: int
    text_encode_latency_ms: int | None = None
    denoise_latency_ms: int | None = None
    decode_latency_ms: int | None = None
    image_encode_latency_ms: int | None = None


@dataclass(frozen=True)
class EmbeddingRequest:
    """A text embedding request.

    Attributes:
        request_id: Gateway-assigned request identifier.
        model: Embedding model requested by the client.
        inputs: Texts to embed. Left out of ``repr`` so they cannot reach a
            log or an error message.
        dimensions: Leading components to keep; all when ``None``.
    """

    request_id: str
    model: str
    inputs: tuple[str, ...] = field(repr=False)
    dimensions: int | None = None


@dataclass(frozen=True)
class EmbeddingResponse:
    """The embeddings of one request.

    Attributes:
        request_id: Request identifier copied from the request.
        model: Model that served the request.
        embeddings: One vector per input: little-endian 32-bit floats, standard
            base64 encoded.
        prompt_tokens: Tokens the model read.
        tokenize_latency_ms: Time spent turning text into tokens.
        inference_latency_ms: Time from the first forward step to the last
            result.
    """

    request_id: str
    model: str
    embeddings: tuple[str, ...] = field(repr=False)
    prompt_tokens: int
    tokenize_latency_ms: int | None = None
    inference_latency_ms: int | None = None


@dataclass(frozen=True)
class RerankRequest:
    """A request to score documents against one query.

    Attributes:
        request_id: Gateway-assigned request identifier.
        model: Reranker model requested by the client.
        query: Query every document is scored against, left out of ``repr``.
        documents: Documents to score, left out of ``repr``.
        instruction: Task description; the model's default when ``None``.
    """

    request_id: str
    model: str
    query: str = field(repr=False)
    documents: tuple[str, ...] = field(repr=False)
    instruction: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class RerankResponse:
    """Relevance scores of one rerank request.

    Attributes:
        request_id: Request identifier copied from the request.
        model: Model that served the request.
        scores: One relevance probability per document, in request order.
        prompt_tokens: Tokens of every query-document prompt, counting a shared
            prefix once per document.
        tokenize_latency_ms: Time spent turning text into tokens.
        inference_latency_ms: Time from the first forward step to the last
            result.
    """

    request_id: str
    model: str
    scores: tuple[float, ...]
    prompt_tokens: int
    tokenize_latency_ms: int | None = None
    inference_latency_ms: int | None = None


@dataclass(frozen=True)
class WorldEncodeRequest:
    """Request to encode frames with a world model."""

    request_id: str
    model: str
    frames_base64: tuple[str, ...] = field(repr=False)
    pooling: WorldPooling = "mean"
    hierarchical: bool = False
    normalize: bool = False


@dataclass(frozen=True)
class WorldEncodeResponse:
    """Encoded world-model latent representation."""

    request_id: str
    model: str
    architecture: str
    mode: str
    grid: tuple[int, int, int]
    shape: tuple[int, ...]
    latent_base64: str = field(repr=False)
    frames: int
    tokens: int
    preprocess_latency_ms: int | None = None
    encode_latency_ms: int | None = None


@dataclass(frozen=True)
class WorldPredictRequest:
    """Request to predict future or masked latent states."""

    request_id: str
    model: str
    frames_base64: tuple[str, ...] = field(repr=False)
    goal_frames_base64: tuple[str, ...] = field(default=(), repr=False)
    states: tuple[tuple[float, ...], ...] = ()
    actions: tuple[tuple[float, ...], ...] = ()
    context_indices: tuple[int, ...] = ()
    target_indices: tuple[int, ...] = ()
    mask_index: int = 0
    pooling: WorldPooling = "mean"
    normalize: bool = True


@dataclass(frozen=True)
class WorldPredictResponse:
    """Predicted world-model latent state."""

    request_id: str
    model: str
    architecture: str
    shape: tuple[int, ...]
    predicted_latent_base64: str = field(repr=False)
    predicted_states: tuple[tuple[float, ...], ...]
    energy: float | None
    frames: int
    steps: int
    encode_latency_ms: int | None = None
    predict_latency_ms: int | None = None


@dataclass(frozen=True)
class WorldPlanRequest:
    """Request to plan an action sequence with CEM."""

    request_id: str
    model: str
    frames_base64: tuple[str, ...] = field(repr=False)
    goal_frames_base64: tuple[str, ...] = field(repr=False)
    state: tuple[float, ...]
    horizon: int = 1
    samples: int = 64
    topk: int = 10
    cem_steps: int = 5
    max_norm: float = 0.05
    seed: int | None = None


@dataclass(frozen=True)
class WorldPlanResponse:
    """Planned action trajectory from CEM model-predictive control."""

    request_id: str
    model: str
    architecture: str
    actions: tuple[tuple[float, ...], ...]
    predicted_states: tuple[tuple[float, ...], ...]
    energy: float
    encode_latency_ms: int | None = None
    plan_latency_ms: int | None = None


@dataclass(frozen=True)
class WorkerCommandError:
    """A worker-side request failure."""

    code: str
    request_id: str
    message: str


@dataclass(frozen=True)
class SchedulerMetricsEvent:
    """Per-step native scheduler metrics event."""

    backend: str
    modality: str
    phase: Literal["prefill", "decode"]
    scheduled_tokens: int
    batch_size: int
    waiting_requests: int
    running_requests: int
    scheduler_tick_latency_ms: int
    scheduler_select_ms: int | None = None
    scheduler_cache_probe_ms: int | None = None
    scheduler_cache_acquire_ms: int | None = None
    scheduler_cache_publish_ms: int | None = None
    scheduler_apply_ms: int | None = None
    scheduler_queue_wait_ms: int | None = None
    cancellation_latency_ms: int | None = None
    scheduling_policy: str | None = None
    execution_mode: str | None = None
    forward_mode: str | None = None
    physical_batch_size: int | None = None
    model_forward_count: int | None = None
    cache_backend: str | None = None
    attention_backend: str | None = None
    attention_mode: str | None = None
    attention_time_ms: int | None = None
    executor_prepare_ms: int | None = None
    executor_reserve_ms: int | None = None
    executor_forward_ms: int | None = None
    executor_sample_ms: int | None = None
    executor_dispatch_ms: int | None = None
    executor_eval_ms: int | None = None
    executor_commit_ms: int | None = None
    model_graph_embedding_ms: int | None = None
    model_graph_projection_total_ms: int | None = None
    model_graph_attention_ms: int | None = None
    model_graph_mlp_total_ms: int | None = None
    model_graph_norm_ms: int | None = None
    model_graph_lm_head_ms: int | None = None
    model_graph_layer_total_ms: int | None = None
    model_graph_worst_layer_ms: int | None = None
    model_graph_worst_layer_index: int | None = None
    total_pages: int | None = None
    used_pages: int | None = None
    free_pages: int | None = None
    pinned_pages: int | None = None
    internal_fragmentation_tokens: int | None = None
    active_kv_bytes: int | None = None
    allocation_failures: int | None = None
    page_size: int | None = None
    prefix_strategy: str | None = None
    prefix_queries: int | None = None
    prefix_hits: int | None = None
    prefix_misses: int | None = None
    prefix_reused_tokens: int | None = None
    prefix_reused_pages: int | None = None
    prefix_entries: int | None = None
    prefix_bytes: int | None = None
    prefix_pinned_pages: int | None = None
    prefix_collisions_rejected: int | None = None
    prefix_evictions: int | None = None
    radix_nodes: int | None = None
    radix_splits: int | None = None
    radix_shared_pages: int | None = None
    radix_protected_pages: int | None = None
    radix_evictable_pages: int | None = None
    radix_tree_depth: int | None = None
    radix_leaf_evictions: int | None = None


def encode_bootstrap_message(
    message: WorkerReady | WorkerError | ModelStatus,
) -> bytes:
    """Encode a worker bootstrap message."""

    if isinstance(message, WorkerReady):
        return b"READY\n"
    if isinstance(message, WorkerError):
        if message.error is None:
            sanitized = message.message.replace("\n", " ")
            return f"ERROR\t{sanitized}\n".encode()
        payload = {
            "message": message.message.replace("\n", " "),
            "error": asdict(message.error),
        }
        return f"ERROR\t{json.dumps(payload)}\n".encode()

    return f"STATUS\t{json.dumps(asdict(message))}\n".encode()


def _model_error_from_dict(data: dict[str, Any] | None) -> ModelError | None:
    if data is None:
        return None
    return ModelError(
        code=data["code"],
        message=data["message"],
        at=data["at"],
        backend=data.get("backend"),
        stage=data.get("stage"),
        category=data.get("category"),
        detail=data.get("detail"),
    )


def _model_progress_from_dict(
    data: dict[str, Any] | None,
) -> ModelLoadProgress | None:
    if data is None:
        return None
    return ModelLoadProgress(
        downloaded_bytes=data.get("downloaded_bytes"),
        total_bytes=data.get("total_bytes"),
        loaded_tensors=data.get("loaded_tensors"),
        total_tensors=data.get("total_tensors"),
        current_phase=data.get("current_phase"),
    )


def decode_bootstrap_message(
    raw_line: bytes,
) -> WorkerReady | WorkerError | ModelStatus | None:
    """Decode a worker bootstrap message."""

    line = raw_line.decode("utf-8", errors="replace").strip()
    if line == "READY":
        return WorkerReady()

    if line.startswith("ERROR\t"):
        payload = line.split("\t", 1)[1]
        try:
            decoded = json.loads(payload)
        except json.JSONDecodeError:
            return WorkerError(message=payload)
        if not isinstance(decoded, dict):
            return WorkerError(message=payload)
        return WorkerError(
            message=str(decoded.get("message", payload)),
            error=_model_error_from_dict(decoded.get("error")),
        )

    if line.startswith("STATUS\t"):
        payload = json.loads(line.split("\t", 1)[1])
        return ModelStatus(
            model=payload["model"],
            revision=payload.get("revision"),
            state=payload["state"],
            ready=payload["ready"],
            servable=payload["servable"],
            progress=_model_progress_from_dict(payload.get("progress")),
            device=payload.get("device"),
            dtype=payload.get("dtype"),
            loaded_at=payload.get("loaded_at"),
            started_loading_at=payload.get("started_loading_at"),
            last_transition_at=payload["last_transition_at"],
            last_error=_model_error_from_dict(payload.get("last_error")),
            warmup_passed=payload["warmup_passed"],
            last_warmup_at=payload.get("last_warmup_at"),
            last_warmup_latency_ms=payload.get("last_warmup_latency_ms"),
            kind=payload.get("kind"),
            supports_images=bool(payload.get("supports_images", False)),
        )

    return None


def encode_command(request: ChatCompletionRequest) -> bytes:
    """Encode a gateway command."""

    payload = {
        "type": "chat_completion",
        "request": {
            "request_id": request.request_id,
            "model": request.model,
            "messages": [_encode_chat_message(message) for message in request.messages],
            "max_tokens": request.max_tokens,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_prompt_tokens": request.max_prompt_tokens,
            "max_completion_tokens": request.max_completion_tokens,
            "max_total_tokens_per_request": request.max_total_tokens_per_request,
            "stop": list(request.stop),
            "stream": request.stream,
        },
    }
    if request.tools:
        payload["request"]["tools"] = json.dumps(list(request.tools))
        payload["request"]["parallel_tool_calls"] = request.parallel_tool_calls
    return (json.dumps(payload) + "\n").encode("utf-8")


def _encode_chat_message(message: ChatMessage) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "role": message.role,
        "content": _encode_content(message.content),
    }
    if message.tool_calls:
        payload["tool_calls"] = [_encode_tool_call(call) for call in message.tool_calls]
    for key in ("tool_call_id", "name", "reasoning_content"):
        value = getattr(message, key)
        if value is not None:
            payload[key] = value
    return payload


def _decode_chat_message(payload: dict[str, Any]) -> ChatMessage:
    return ChatMessage(
        role=payload["role"],
        content=_decode_content(payload["content"]),
        tool_calls=_decode_tool_calls(payload.get("tool_calls")),
        tool_call_id=payload.get("tool_call_id"),
        name=payload.get("name"),
        reasoning_content=payload.get("reasoning_content"),
    )


def _encode_tool_call(call: ToolCall) -> dict[str, Any]:
    return {
        "id": call.id,
        "type": "function",
        "function": {"name": call.name, "arguments": call.arguments},
    }


def _decode_tool_call(payload: dict[str, Any]) -> ToolCall:
    function = payload["function"]
    return ToolCall(
        id=payload["id"],
        name=function["name"],
        arguments=function["arguments"],
    )


def _decode_tool_calls(payload: list[dict[str, Any]] | None) -> tuple[ToolCall, ...]:
    return tuple(_decode_tool_call(call) for call in payload or ())


def _decode_tools(raw: str | None) -> tuple[dict[str, Any], ...]:
    """Decode tool definitions, which travel as JSON text to keep key order."""

    return tuple(json.loads(raw)) if raw else ()


def _decode_content(
    raw: str | list[dict[str, Any]],
) -> str | tuple[ContentPart, ...]:
    """Decode message content that may be plain text or multi-part VLM content."""
    if isinstance(raw, str):
        return raw
    parts: list[ContentPart] = []
    for item in raw:
        item_type = item.get("type")
        if item_type == "text":
            parts.append(TextContent(text=item["text"]))
        elif item_type == "image_url":
            url_data = item["image_url"]
            parts.append(
                ImageContent(
                    url=url_data["url"],
                    detail=url_data.get("detail", "auto"),
                )
            )
        else:
            parts.append(TextContent(text=str(item)))
    return tuple(parts)


def _encode_content(
    content: str | tuple[ContentPart, ...],
) -> str | list[dict[str, Any]]:
    """Encode message content for JSON serialization."""
    if isinstance(content, str):
        return content
    serialized: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, TextContent):
            serialized.append({"type": "text", "text": part.text})
        elif isinstance(part, ImageContent):
            serialized.append(
                {
                    "type": "image_url",
                    "image_url": {"url": part.url, "detail": part.detail},
                }
            )
    return serialized


def decode_command(
    raw_line: bytes,
) -> (
    ChatCompletionRequest
    | CancelRequest
    | BenchmarkResetRequest
    | TranscriptionRequest
    | SpeechRequest
    | ImageRequest
    | EmbeddingRequest
    | RerankRequest
    | WorldEncodeRequest
    | WorldPredictRequest
    | WorldPlanRequest
    | None
):
    """Decode a gateway command."""

    payload = json.loads(raw_line.decode("utf-8"))
    if payload.get("type") == "transcription":
        request = payload["request"]
        task = request["task"]
        if task not in ("transcribe", "translate"):
            raise ValueError(f"unsupported transcription task: {task!r}")
        return TranscriptionRequest(
            request_id=request["request_id"],
            model=request["model"],
            task=task,
            audio_base64=request["audio_base64"],
            filename=request.get("filename"),
            language=request.get("language"),
            prompt=request.get("prompt"),
            temperature=float(request.get("temperature", 0.0)),
            word_timestamps=bool(request.get("word_timestamps", False)),
        )
    if payload.get("type") == "speech":
        request = payload["request"]
        response_format = request["response_format"]
        if response_format not in ("opus", "wav"):
            raise ValueError(f"unsupported speech format: {response_format!r}")
        return SpeechRequest(
            request_id=request["request_id"],
            model=request["model"],
            input=request["input"],
            voice=request["voice"],
            language=request.get("language"),
            response_format=response_format,
        )
    if payload.get("type") == "image":
        request = payload["request"]
        references = tuple(request.get("references_base64", ()))
        return ImageRequest(**{**request, "references_base64": references})
    if payload.get("type") == "embedding":
        request = payload["request"]
        return EmbeddingRequest(
            request_id=request["request_id"],
            model=request["model"],
            inputs=tuple(request["inputs"]),
            dimensions=request.get("dimensions"),
        )
    if payload.get("type") == "rerank":
        request = payload["request"]
        return RerankRequest(
            request_id=request["request_id"],
            model=request["model"],
            query=request["query"],
            documents=tuple(request["documents"]),
            instruction=request.get("instruction"),
        )
    if payload.get("type") == "world_encode":
        request = payload["request"]
        pooling = request.get("pooling", "mean")
        if pooling not in ("mean", "tokens"):
            raise ValueError(f"unsupported world pooling: {pooling!r}")
        return WorldEncodeRequest(
            request_id=request["request_id"],
            model=request["model"],
            frames_base64=tuple(request["frames_base64"]),
            pooling=pooling,
            hierarchical=bool(request.get("hierarchical", False)),
            normalize=bool(request.get("normalize", False)),
        )
    if payload.get("type") == "world_predict":
        request = payload["request"]
        pooling = request.get("pooling", "mean")
        if pooling not in ("mean", "tokens"):
            raise ValueError(f"unsupported world pooling: {pooling!r}")
        return WorldPredictRequest(
            request_id=request["request_id"],
            model=request["model"],
            frames_base64=tuple(request["frames_base64"]),
            goal_frames_base64=tuple(request.get("goal_frames_base64", ())),
            states=tuple(tuple(float(v) for v in s) for s in request.get("states", ())),
            actions=tuple(
                tuple(float(v) for v in a) for a in request.get("actions", ())
            ),
            context_indices=tuple(int(i) for i in request.get("context_indices", ())),
            target_indices=tuple(int(i) for i in request.get("target_indices", ())),
            mask_index=int(request.get("mask_index", 0)),
            pooling=pooling,
            normalize=bool(request.get("normalize", True)),
        )
    if payload.get("type") == "world_plan":
        request = payload["request"]
        return WorldPlanRequest(
            request_id=request["request_id"],
            model=request["model"],
            frames_base64=tuple(request["frames_base64"]),
            goal_frames_base64=tuple(request["goal_frames_base64"]),
            state=tuple(float(v) for v in request["state"]),
            horizon=int(request.get("horizon", 1)),
            samples=int(request.get("samples", 64)),
            topk=int(request.get("topk", 10)),
            cem_steps=int(request.get("cem_steps", 5)),
            max_norm=float(request.get("max_norm", 0.05)),
            seed=request.get("seed"),
        )
    if payload.get("type") != "chat_completion":
        if payload.get("type") == "cancel_request":
            return CancelRequest(request_id=payload["request_id"])
        if payload.get("type") == "benchmark_reset":
            return BenchmarkResetRequest(
                request_id=payload["request_id"],
                clear_cache=bool(payload.get("clear_cache", True)),
                reset_counters=bool(payload.get("reset_counters", True)),
            )
        return None
    request = payload["request"]
    return ChatCompletionRequest(
        request_id=request["request_id"],
        model=request["model"],
        messages=[_decode_chat_message(message) for message in request["messages"]],
        max_tokens=request["max_tokens"],
        temperature=request["temperature"],
        top_p=request["top_p"],
        max_prompt_tokens=request["max_prompt_tokens"],
        max_completion_tokens=request["max_completion_tokens"],
        max_total_tokens_per_request=request["max_total_tokens_per_request"],
        stop=tuple(str(item) for item in request.get("stop", [])),
        stream=request.get("stream", False),
        tools=_decode_tools(request.get("tools")),
        parallel_tool_calls=request.get("parallel_tool_calls", True),
    )


def encode_event(
    event: (
        ChatCompletionResponse
        | ChatCompletionDelta
        | WorkerCommandError
        | SchedulerMetricsEvent
        | BenchmarkResetState
        | TranscriptionResponse
        | SpeechResponse
        | ImageResponse
        | EmbeddingResponse
        | RerankResponse
        | WorldEncodeResponse
        | WorldPredictResponse
        | WorldPlanResponse
    ),
) -> bytes:
    """Encode a worker event."""

    payload: dict[str, Any]
    if isinstance(event, ChatCompletionResponse):
        payload = {
            "type": "chat_completion",
            "response": {
                "request_id": event.request_id,
                "model": event.model,
                "text": event.text,
                "finish_reason": event.finish_reason,
                "prompt_tokens": event.prompt_tokens,
                "completion_tokens": event.completion_tokens,
                "image_count": event.image_count,
                "image_preprocess_latency_ms": event.image_preprocess_latency_ms,
                "prompt_template_latency_ms": event.prompt_template_latency_ms,
                "prompt_cache_hit": event.prompt_cache_hit,
                "cached_tokens": event.cached_tokens,
                "prompt_cache_bytes": event.prompt_cache_bytes,
                "active_batch_cache_bytes": event.active_batch_cache_bytes,
                "prompt_batch_size": event.prompt_batch_size,
                "decode_batch_size": event.decode_batch_size,
                "backend": event.backend,
                "scheduler_stage": event.scheduler_stage,
                "cancellation_stage": event.cancellation_stage,
                "queue_time_ms": event.queue_time_ms,
                "gateway_queue_wait_ms": event.gateway_queue_wait_ms,
                "scheduler_queue_wait_ms": event.scheduler_queue_wait_ms,
                "prefill_time_ms": event.prefill_time_ms,
                "ttft_ms": event.ttft_ms,
                "decode_time_ms": event.decode_time_ms,
                "completion_time_ms": event.completion_time_ms,
                "cancellation_latency_ms": event.cancellation_latency_ms,
                "vision_feature_cache_hit": event.vision_feature_cache_hit,
                "vision_feature_cache_bytes": event.vision_feature_cache_bytes,
                "vision_feature_cache_entries": event.vision_feature_cache_entries,
                "vision_feature_cache_evictions": event.vision_feature_cache_evictions,
                "prompt_cache_entries": event.prompt_cache_entries,
                "prompt_cache_evictions": event.prompt_cache_evictions,
                "peak_memory_bytes": event.peak_memory_bytes,
                "image_width": event.image_width,
                "image_height": event.image_height,
                "vision_encoder_latency_ms": event.vision_encoder_latency_ms,
                "embedding_latency_ms": event.embedding_latency_ms,
            },
            "image_count": event.image_count,
            "image_preprocess_latency_ms": event.image_preprocess_latency_ms,
            "prompt_template_latency_ms": event.prompt_template_latency_ms,
            "prompt_cache_hit": event.prompt_cache_hit,
            "cached_tokens": event.cached_tokens,
            "prompt_cache_bytes": event.prompt_cache_bytes,
            "active_batch_cache_bytes": event.active_batch_cache_bytes,
            "prompt_batch_size": event.prompt_batch_size,
            "decode_batch_size": event.decode_batch_size,
            "configured_prompt_batch_size": event.configured_prompt_batch_size,
            "configured_decode_batch_size": event.configured_decode_batch_size,
            "backend": event.backend,
            "modality": event.modality,
            "apc_mode": event.apc_mode,
            "scheduler_stage": event.scheduler_stage,
            "cancellation_stage": event.cancellation_stage,
            "queue_time_ms": event.queue_time_ms,
            "gateway_queue_wait_ms": event.gateway_queue_wait_ms,
            "scheduler_queue_wait_ms": event.scheduler_queue_wait_ms,
            "prefill_time_ms": event.prefill_time_ms,
            "ttft_ms": event.ttft_ms,
            "decode_time_ms": event.decode_time_ms,
            "completion_time_ms": event.completion_time_ms,
            "scheduler_tick_latency_ms": event.scheduler_tick_latency_ms,
            "cancellation_latency_ms": event.cancellation_latency_ms,
            "arbitration_delay_ms": event.arbitration_delay_ms,
            "worker_cancellation_count": event.worker_cancellation_count,
            "worker_error_count": event.worker_error_count,
            "vision_feature_cache_hit": event.vision_feature_cache_hit,
            "vision_feature_cache_bytes": event.vision_feature_cache_bytes,
            "vision_feature_cache_entries": event.vision_feature_cache_entries,
            "vision_feature_cache_evictions": event.vision_feature_cache_evictions,
            "vision_encoder_latency_ms": event.vision_encoder_latency_ms,
            "embedding_latency_ms": event.embedding_latency_ms,
            "prompt_cache_entries": event.prompt_cache_entries,
            "prompt_cache_evictions": event.prompt_cache_evictions,
            "peak_memory_bytes": event.peak_memory_bytes,
            "image_width": event.image_width,
            "image_height": event.image_height,
        }
        if event.reasoning is not None:
            payload["response"]["reasoning"] = event.reasoning
        if event.tool_calls:
            payload["response"]["tool_calls"] = [
                _encode_tool_call(call) for call in event.tool_calls
            ]
        if event.tool_parser is not None:
            payload["response"]["tool_parser"] = event.tool_parser
            payload["response"]["tool_parse_failures"] = event.tool_parse_failures
    elif isinstance(event, ChatCompletionDelta):
        payload = {
            "type": "chat_completion_delta",
            "delta": {
                "request_id": event.request_id,
                "delta": event.delta,
            },
        }
        if event.reasoning is not None:
            payload["delta"]["reasoning"] = event.reasoning
        if event.tool_calls:
            payload["delta"]["tool_calls"] = [
                {"index": item.index, **_encode_tool_call(item.call)}
                for item in event.tool_calls
            ]
    elif isinstance(event, WorkerCommandError):
        payload = {
            "type": "error",
            "code": event.code,
            "request_id": event.request_id,
            "message": event.message.replace("\n", " "),
        }
    elif isinstance(event, SchedulerMetricsEvent):
        payload = {
            "type": "scheduler_metrics",
            "metrics": asdict(event),
        }
    elif isinstance(event, TranscriptionResponse):
        response = asdict(event)
        for key in ("audio_decode_latency_ms", "inference_latency_ms"):
            if response[key] is None:
                del response[key]
        payload = {"type": "transcription", "response": response}
    elif isinstance(event, SpeechResponse):
        payload = {"type": "speech", "response": asdict(event)}
    elif isinstance(event, ImageResponse):
        payload = {"type": "image", "response": asdict(event)}
    elif isinstance(event, EmbeddingResponse):
        payload = {"type": "embedding", "response": asdict(event)}
    elif isinstance(event, RerankResponse):
        payload = {"type": "rerank", "response": asdict(event)}
    elif isinstance(event, WorldEncodeResponse):
        payload = {"type": "world_encode", "response": asdict(event)}
    elif isinstance(event, WorldPredictResponse):
        payload = {"type": "world_predict", "response": asdict(event)}
    elif isinstance(event, WorldPlanResponse):
        payload = {"type": "world_plan", "response": asdict(event)}
    else:
        payload = {
            "type": "benchmark_reset",
            "state": asdict(event),
        }

    return (json.dumps(payload) + "\n").encode("utf-8")


def decode_event(
    raw_line: bytes,
) -> (
    ChatCompletionResponse
    | ChatCompletionDelta
    | WorkerCommandError
    | SchedulerMetricsEvent
    | BenchmarkResetState
    | TranscriptionResponse
    | SpeechResponse
    | ImageResponse
    | EmbeddingResponse
    | RerankResponse
    | WorldEncodeResponse
    | WorldPredictResponse
    | WorldPlanResponse
    | None
):
    """Decode a worker event."""

    payload = json.loads(raw_line.decode("utf-8"))
    if payload.get("type") == "transcription":
        response = payload["response"]
        return TranscriptionResponse(
            request_id=response["request_id"],
            model=response["model"],
            task=response["task"],
            text=response["text"],
            language=response["language"],
            language_code=response["language_code"],
            duration=response["duration"],
            segments=tuple(
                TranscriptionSegment(**{**segment, "tokens": tuple(segment["tokens"])})
                for segment in response.get("segments", [])
            ),
            words=tuple(
                TranscriptionWord(**word) for word in response.get("words", [])
            ),
            audio_decode_latency_ms=response.get("audio_decode_latency_ms"),
            inference_latency_ms=response.get("inference_latency_ms"),
        )
    if payload.get("type") == "speech":
        return SpeechResponse(**payload["response"])
    if payload.get("type") == "image":
        response = payload["response"]
        images = tuple(response["images_base64"])
        return ImageResponse(**{**response, "images_base64": images})
    if payload.get("type") == "embedding":
        response = payload["response"]
        return EmbeddingResponse(
            **{**response, "embeddings": tuple(response["embeddings"])}
        )
    if payload.get("type") == "rerank":
        response = payload["response"]
        return RerankResponse(**{**response, "scores": tuple(response["scores"])})
    if payload.get("type") == "world_encode":
        response = payload["response"]
        grid = response["grid"]
        return WorldEncodeResponse(
            **{
                **response,
                "grid": (int(grid[0]), int(grid[1]), int(grid[2])),
                "shape": tuple(int(dim) for dim in response["shape"]),
            }
        )
    if payload.get("type") == "world_predict":
        response = payload["response"]
        return WorldPredictResponse(
            **{
                **response,
                "shape": tuple(int(dim) for dim in response["shape"]),
                "predicted_states": tuple(
                    tuple(float(v) for v in state)
                    for state in response.get("predicted_states", ())
                ),
            }
        )
    if payload.get("type") == "world_plan":
        response = payload["response"]
        return WorldPlanResponse(
            **{
                **response,
                "actions": tuple(
                    tuple(float(v) for v in action) for action in response["actions"]
                ),
                "predicted_states": tuple(
                    tuple(float(v) for v in state)
                    for state in response["predicted_states"]
                ),
            }
        )
    if payload.get("type") == "chat_completion":
        response = payload["response"]
        return ChatCompletionResponse(
            request_id=response["request_id"],
            model=response["model"],
            text=response["text"],
            finish_reason=response["finish_reason"],
            prompt_tokens=response["prompt_tokens"],
            completion_tokens=response["completion_tokens"],
            image_count=response.get("image_count"),
            image_preprocess_latency_ms=response.get("image_preprocess_latency_ms"),
            prompt_template_latency_ms=response.get("prompt_template_latency_ms"),
            prompt_cache_hit=response.get("prompt_cache_hit"),
            cached_tokens=response.get("cached_tokens"),
            prompt_cache_bytes=response.get("prompt_cache_bytes"),
            active_batch_cache_bytes=response.get("active_batch_cache_bytes"),
            prompt_batch_size=response.get("prompt_batch_size"),
            decode_batch_size=response.get("decode_batch_size"),
            backend=response.get("backend"),
            scheduler_stage=response.get("scheduler_stage"),
            cancellation_stage=response.get("cancellation_stage"),
            queue_time_ms=response.get("queue_time_ms"),
            gateway_queue_wait_ms=response.get("gateway_queue_wait_ms"),
            scheduler_queue_wait_ms=response.get("scheduler_queue_wait_ms"),
            prefill_time_ms=response.get("prefill_time_ms"),
            ttft_ms=response.get("ttft_ms"),
            decode_time_ms=response.get("decode_time_ms"),
            completion_time_ms=response.get("completion_time_ms"),
            cancellation_latency_ms=response.get("cancellation_latency_ms"),
            vision_feature_cache_hit=response.get("vision_feature_cache_hit"),
            vision_feature_cache_bytes=response.get("vision_feature_cache_bytes"),
            vision_encoder_latency_ms=response.get("vision_encoder_latency_ms"),
            embedding_latency_ms=response.get("embedding_latency_ms"),
            reasoning=response.get("reasoning"),
            tool_calls=_decode_tool_calls(response.get("tool_calls")),
            tool_parser=response.get("tool_parser"),
            tool_parse_failures=response.get("tool_parse_failures"),
        )
    if payload.get("type") == "chat_completion_delta":
        delta = payload["delta"]
        return ChatCompletionDelta(
            request_id=delta["request_id"],
            delta=delta["delta"],
            reasoning=delta.get("reasoning"),
            tool_calls=tuple(
                ToolCallDelta(index=item["index"], call=_decode_tool_call(item))
                for item in delta.get("tool_calls") or ()
            ),
        )
    if payload.get("type") == "error":
        return WorkerCommandError(
            code=payload["code"],
            request_id=payload["request_id"],
            message=payload["message"],
        )
    if payload.get("type") == "scheduler_metrics":
        metrics = payload["metrics"]
        return SchedulerMetricsEvent(
            backend=metrics["backend"],
            modality=metrics["modality"],
            phase=metrics["phase"],
            scheduled_tokens=metrics["scheduled_tokens"],
            batch_size=metrics["batch_size"],
            waiting_requests=metrics["waiting_requests"],
            running_requests=metrics["running_requests"],
            scheduler_tick_latency_ms=metrics["scheduler_tick_latency_ms"],
            scheduler_select_ms=metrics.get("scheduler_select_ms"),
            scheduler_cache_probe_ms=metrics.get("scheduler_cache_probe_ms"),
            scheduler_cache_acquire_ms=metrics.get("scheduler_cache_acquire_ms"),
            scheduler_cache_publish_ms=metrics.get("scheduler_cache_publish_ms"),
            scheduler_apply_ms=metrics.get("scheduler_apply_ms"),
            scheduler_queue_wait_ms=metrics.get("scheduler_queue_wait_ms"),
            cancellation_latency_ms=metrics.get("cancellation_latency_ms"),
            scheduling_policy=metrics.get("scheduling_policy"),
            execution_mode=metrics.get("execution_mode"),
            forward_mode=metrics.get("forward_mode"),
            physical_batch_size=metrics.get("physical_batch_size"),
            model_forward_count=metrics.get("model_forward_count"),
            cache_backend=metrics.get("cache_backend"),
            attention_backend=metrics.get("attention_backend"),
            attention_mode=metrics.get("attention_mode"),
            attention_time_ms=metrics.get("attention_time_ms"),
            executor_prepare_ms=metrics.get("executor_prepare_ms"),
            executor_reserve_ms=metrics.get("executor_reserve_ms"),
            executor_forward_ms=metrics.get("executor_forward_ms"),
            executor_sample_ms=metrics.get("executor_sample_ms"),
            executor_dispatch_ms=metrics.get("executor_dispatch_ms"),
            executor_eval_ms=metrics.get("executor_eval_ms"),
            executor_commit_ms=metrics.get("executor_commit_ms"),
            model_graph_embedding_ms=metrics.get("model_graph_embedding_ms"),
            model_graph_projection_total_ms=metrics.get(
                "model_graph_projection_total_ms"
            ),
            model_graph_attention_ms=metrics.get("model_graph_attention_ms"),
            model_graph_mlp_total_ms=metrics.get("model_graph_mlp_total_ms"),
            model_graph_norm_ms=metrics.get("model_graph_norm_ms"),
            model_graph_lm_head_ms=metrics.get("model_graph_lm_head_ms"),
            model_graph_layer_total_ms=metrics.get("model_graph_layer_total_ms"),
            model_graph_worst_layer_ms=metrics.get("model_graph_worst_layer_ms"),
            model_graph_worst_layer_index=metrics.get("model_graph_worst_layer_index"),
            total_pages=metrics.get("total_pages"),
            used_pages=metrics.get("used_pages"),
            free_pages=metrics.get("free_pages"),
            pinned_pages=metrics.get("pinned_pages"),
            internal_fragmentation_tokens=metrics.get("internal_fragmentation_tokens"),
            active_kv_bytes=metrics.get("active_kv_bytes"),
            allocation_failures=metrics.get("allocation_failures"),
            page_size=metrics.get("page_size"),
            prefix_strategy=metrics.get("prefix_strategy"),
            prefix_queries=metrics.get("prefix_queries"),
            prefix_hits=metrics.get("prefix_hits"),
            prefix_misses=metrics.get("prefix_misses"),
            prefix_reused_tokens=metrics.get("prefix_reused_tokens"),
            prefix_reused_pages=metrics.get("prefix_reused_pages"),
            prefix_entries=metrics.get("prefix_entries"),
            prefix_bytes=metrics.get("prefix_bytes"),
            prefix_pinned_pages=metrics.get("prefix_pinned_pages"),
            prefix_collisions_rejected=metrics.get("prefix_collisions_rejected"),
            prefix_evictions=metrics.get("prefix_evictions"),
            radix_nodes=metrics.get("radix_nodes"),
            radix_splits=metrics.get("radix_splits"),
            radix_shared_pages=metrics.get("radix_shared_pages"),
            radix_protected_pages=metrics.get("radix_protected_pages"),
            radix_evictable_pages=metrics.get("radix_evictable_pages"),
            radix_tree_depth=metrics.get("radix_tree_depth"),
            radix_leaf_evictions=metrics.get("radix_leaf_evictions"),
        )
    if payload.get("type") == "benchmark_reset":
        state = payload["state"]
        return BenchmarkResetState(
            request_id=state["request_id"],
            scheduler_idle=state["scheduler_idle"],
            cache_state=dict(state["cache_state"]),
            model_preserved=state["model_preserved"],
            graphs_preserved=state["graphs_preserved"],
        )
    return None


def has_image_content(content: str | tuple[ContentPart, ...]) -> bool:
    """Return True when the message content includes at least one image."""
    if isinstance(content, str):
        return False
    return any(isinstance(part, ImageContent) for part in content)


def request_has_images(request: ChatCompletionRequest) -> bool:
    """Return True when any message in the request contains image content."""
    return any(has_image_content(msg.content) for msg in request.messages)


encode_message = encode_bootstrap_message
decode_message = decode_bootstrap_message
