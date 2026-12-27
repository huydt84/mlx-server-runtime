"""Typed native MLX runtime, scheduler, cache, and executor boundaries."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal, Protocol

import mlx.core as mx

if TYPE_CHECKING:
    from ..ipc import ChatCompletionRequest


ExecutionPhase = Literal["prefill", "decode"]


class ForwardMode(str, Enum):
    """Physical model-forward shape selected for one scheduler step."""

    PREFILL = "prefill"
    DECODE = "decode"
    MIXED = "mixed"

    @classmethod
    def from_phases(cls, phases: Sequence[ExecutionPhase]) -> ForwardMode:
        """Derive one physical forward mode from request-local phases."""

        has_prefill = False
        has_decode = False
        for phase in phases:
            if phase == "prefill":
                has_prefill = True
            elif phase == "decode":
                has_decode = True
        if has_prefill and not has_decode:
            return cls.PREFILL
        if has_decode and not has_prefill:
            return cls.DECODE
        if has_prefill and has_decode:
            return cls.MIXED
        raise ValueError("execution batch must contain prefill or decode work")


@dataclass(frozen=True)
class SamplingParams:
    """Executor-visible sampling parameters.

    Attributes:
        temperature: ``0`` selects the most likely token; higher values
            sample from the temperature-scaled distribution.
        top_p: Nucleus mass kept when sampling; ignored when greedy.
        seed: Per-request seed; with the token position it fixes every draw.
    """

    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0


class LayerAttentionContext(Protocol):
    """Pure-KV model-facing attention operation.

    Hybrid convolution state is deliberately not part of this protocol.  A
    pure transformer model therefore cannot accidentally pay for hybrid state
    handling on every layer.
    """

    def append_and_attend(
        self,
        queries: mx.array,
        keys: mx.array,
        values: mx.array,
        *,
        scale: float,
        mask: str | None = None,
        window_size: int | None = None,
    ) -> mx.array:
        """Stage K/V append and attend over committed plus staged history."""


class HybridLayerAttentionContext(LayerAttentionContext, Protocol):
    """Attention plus request-local state for hybrid architectures only."""

    def prepare_conv_state(self, values: mx.array, cache_size: int) -> mx.array:
        """Prefix values with request-local state."""

    def stage_conv_state(self, combined: mx.array, cache_size: int) -> None:
        """Stage request-local state for transactional commit."""

    def recurrent_state(self, shape: tuple[int, ...], dtype: Any) -> mx.array:
        """Return request-local recurrent state stacked on a batch axis.

        Requests without committed state get zeros of ``shape`` and ``dtype``.
        """

    def stage_recurrent_state(self, state: mx.array) -> None:
        """Stage batch-stacked recurrent state for transactional commit."""

    def token_mask(self, seq_len: int) -> mx.array | None:
        """Return a ``(batch, seq_len)`` real-token mask, ``None`` if unpadded."""


@dataclass
class MultimodalState:
    """Mutable per-request vision encoding state cleared once prefill finishes."""

    encoded_image_features: mx.array | None = None
    encoded_deepstack: tuple[mx.array, ...] | None = None
    vision_encode_ms: int = 0
    multimodal_merge_ms: int = 0
    vision_cache_hits: int = 0
    vision_cache_misses: int = 0
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class MultimodalPrompt:
    """Per-request multimodal tensors and position metadata."""

    pixel_values: Any | None
    image_grid_thw: mx.array | None
    image_digests: tuple[str, ...]
    image_grids: tuple[tuple[int, ...], ...]
    image_token_counts: tuple[int, ...]
    visual_token_indices: tuple[int, ...]
    prompt_length: int
    mrope_positions: mx.array | None = None
    rope_delta: int = 0
    image_decode_ms: int = 0
    image_preprocess_ms: int = 0
    extra: dict[str, Any] = field(default_factory=dict)
    state: MultimodalState = field(default_factory=MultimodalState)


@dataclass(frozen=True)
class ForwardBatch:
    """Model-facing metadata for one physical tensor invocation."""

    forward_mode: ForwardMode
    token_lengths: tuple[int, ...]
    cache_lengths: tuple[int, ...]
    attention_mask: str | None
    layer_attention: tuple[LayerAttentionContext, ...]
    logits_positions: tuple[int, ...] | None = None
    """Per-row token index to compute logits for; ``None`` means every token."""
    device_idle: bool = False
    """Whether the device waits for this step, so that a model may launch the
    first layers while it still builds the others."""
    multimodal: tuple[MultimodalPrompt | None, ...] | None = None
    """Per-row multimodal payloads when any row in the step carries images."""
    rope_deltas: tuple[int, ...] | None = None
    """Per-row scalar M-RoPE position deltas applied during decode."""
    chunk_starts: tuple[int, ...] | None = None
    """Per-row prompt start indices for slicing multimodal chunks."""


def select_logits_positions(hidden: mx.array, forward_batch: ForwardBatch) -> mx.array:
    """Keep only the hidden rows whose logits the caller asked for.

    Projecting every prefill token onto the vocabulary costs as much as several
    transformer layers, and the executor samples only one token per row.

    Args:
        hidden: Final hidden states shaped ``(batch, tokens, hidden_size)``.
        forward_batch: Metadata naming the token index to keep for each row.

    Returns:
        ``hidden`` unchanged when no positions are requested, otherwise the
        selected rows shaped ``(batch, 1, hidden_size)``.
    """

    positions = forward_batch.logits_positions
    if positions is None:
        return hidden
    if len(set(positions)) == 1:
        index = positions[0]
        return hidden[:, index : index + 1, :]
    indices = mx.array(positions, dtype=mx.int32)[:, None, None]
    return mx.take_along_axis(hidden, indices, axis=1)


class NativeModel(Protocol):
    """Architecture model: token tensors and metadata in, logits out."""

    num_layers: int

    def __call__(
        self,
        input_ids: mx.array,
        positions: mx.array,
        forward_batch: ForwardBatch,
    ) -> mx.array: ...

    def load_weights(
        self, weights: Sequence[tuple[str, mx.array]], *, strict: bool = True
    ) -> None: ...


@dataclass(frozen=True)
class ExecutionRequest:
    """Executor-visible token work for one request.

    Raw prompts, HTTP state, queue policy, and SSE state stay outside this
    boundary.
    """

    request_id: str
    phase: ExecutionPhase
    token_ids: tuple[int, ...]
    positions: tuple[int, ...]
    cache_handle: str | None
    sampling: SamplingParams = SamplingParams()
    draft_tokens: int = 0
    """Tokens a drafter proposes after ``token_ids`` for this step to verify."""
    multimodal: MultimodalPrompt | None = None
    """Optional multimodal payload attached during prefill."""
    rope_delta: int = 0
    """Scalar M-RoPE decode offset for multimodal requests."""


@dataclass(frozen=True)
class ExecutionBatch:
    """Scheduler-owned batch passed into one executor step.

    ``pending_token_ids`` lets a decode step consume the previous step's
    sampled tokens while they are still on the device: one entry for each of
    the leading requests, used instead of their ``token_ids``, which then only
    carry a one-token placeholder for validation. Later requests use their own
    ``token_ids``.
    """

    requests: tuple[ExecutionRequest, ...]
    pending_token_ids: mx.array | None = None

    @property
    def forward_mode(self) -> ForwardMode:
        """Derive the model-forward mode without duplicating phase state."""

        return ForwardMode.from_phases(
            tuple(request.phase for request in self.requests)
        )


@dataclass(frozen=True)
class StepRequestResult:
    """Per-request executor output for one model step."""

    request_id: str
    phase: ExecutionPhase
    token_ids: tuple[int, ...]
    cache_handle: str | None
    cache_length: int
    next_token_id: int | None = None
    accepted_token_ids: tuple[int, ...] = ()
    """Verified proposals that precede ``next_token_id``."""
    model_terminal: bool = False
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True)
class StepResult:
    """Executor output returned to the scheduler."""

    forward_mode: ForwardMode
    results: tuple[StepRequestResult, ...]
    step_time_ms: int
    physical_batch_size: int
    model_forward_count: int
    metrics: dict[str, Any] = field(default_factory=dict)


class BatchExecutionError(RuntimeError):
    """Non-attributable failure for one physical executor invocation."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class NativeBackendOptions:
    """Native backend startup options owned by Python runtime."""

    model: str
    architecture_class: str


class NativeMlxExecutor(Protocol):
    """Model-step executor boundary for native MLX."""

    def load(self, options: NativeBackendOptions) -> None:
        """Load native model resources."""

    def execute_batch(self, batch: ExecutionBatch) -> StepResult:
        """Run one homogeneous or mixed model step."""


@dataclass(frozen=True)
class PrefixProbe:
    """Side-effect-free prefix lookup result."""

    matched_tokens: int = 0
    matched_pages: int = 0
    cache_handle: str | None = None


@dataclass(frozen=True)
class CacheAdmission:
    """Scheduler-visible cache acquisition result."""

    cache_handle: str
    cache_length: int
    reused_tokens: int = 0
    reused_pages: int = 0


@dataclass(frozen=True)
class CachePublication:
    """Result of publishing committed prefill state."""

    published_tokens: int = 0
    published_pages: int = 0


class CacheCoordinator(Protocol):
    """Only cache lifecycle surface available to the scheduler."""

    def probe(self, token_ids: tuple[int, ...]) -> PrefixProbe: ...

    def acquire(
        self,
        request_id: str,
        token_ids: tuple[int, ...],
        probe: PrefixProbe | None = None,
    ) -> CacheAdmission: ...

    def publish_committed(
        self,
        cache_handle: str,
        token_ids: tuple[int, ...],
        committed_length: int,
    ) -> CachePublication: ...

    def length(self, cache_handle: str | None) -> int: ...

    def release(self, cache_handle: str | None) -> None: ...

    def metrics(self) -> dict[str, Any]: ...


class NativeMlxDiagnostics(Protocol):
    """Explicit diagnostics surface for parity and tracing."""

    def forward_token_ids(self, token_ids: Sequence[int]) -> Any:
        """Run direct model forward on finalized token IDs."""

    def prefill_then_decode_tokens(
        self, prompt_token_ids: Sequence[int], decode_steps: int
    ) -> tuple[list[int], list[int], int]:
        """Run deterministic prefill plus decode parity helper."""

    def trace_to_mlx_lm(
        self,
        checkpoint: str,
        token_ids: Sequence[int],
        *,
        prompt_fingerprint: str,
        output_dir: Any,
        decode_steps: int,
        tolerance_atol: float = 2e-2,
        tolerance_rtol: float = 2e-2,
        sample_size: int = 8,
        selected_dumps: Sequence[str] = (),
        stop_on_first_divergence: bool = True,
    ) -> Any:
        """Trace native and reference checkpoints through explicit adapter."""


class NativeScheduler(Protocol):
    """Token-level scheduler boundary for native MLX."""

    def submit(self, request: SchedulableRequest) -> None:
        """Queue typed token work."""

    def cancel(self, request_id: str) -> bool: ...

    def finish(self, request_id: str) -> None:
        """Release scheduler-owned state and cache for a terminal request."""

    def tick(self) -> tuple[SchedulerEvent, ...]: ...

    def idle(self) -> bool: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class SchedulableRequest:
    """Model-independent token work accepted by the scheduler."""

    request_id: str
    prompt_token_ids: tuple[int, ...]
    sampling: SamplingParams
    enqueued_at: float
    max_tokens: int = 0
    priority: int = 0
    prefix_key_tokens: tuple[int, ...] | None = None
    multimodal: MultimodalPrompt | None = None


SchedulerEventKind = Literal[
    "token",
    "cancelled",
    "execution_error",
    "metrics",
    "prefill_progress",
    "block_progress",
]


@dataclass(frozen=True)
class SchedulerEvent:
    """Typed scheduler output consumed by the runtime."""

    kind: SchedulerEventKind
    request_id: str | None = None
    token_id: int | None = None
    cache_length: int | None = None
    phase: ExecutionPhase | None = None
    error_code: str | None = None
    message: str | None = None
    metrics: Any | None = None


@dataclass(frozen=True)
class RuntimeEvent:
    """Typed runtime output transported by the worker."""

    kind: Literal["delta", "response", "error", "metrics"]
    payload: Any


class NativeRuntime(Protocol):
    """Public-request lifecycle seam driven by worker transport."""

    last_warmup_latency_ms: int

    def warmup(self) -> None: ...

    def submit(self, request: ChatCompletionRequest) -> None: ...

    def cancel(self, request_id: str) -> bool: ...

    def tick(self) -> tuple[RuntimeEvent, ...]: ...

    def idle(self) -> bool: ...

    def close(self) -> None: ...
