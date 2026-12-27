"""Tests for native LLaDA2 block-diffusion generation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest
from mlx.utils import tree_flatten

from mlx_worker.config import load_config
from mlx_worker.native_mlx.cache_coordinator import NativeCacheCoordinator
from mlx_worker.native_mlx.diffusion import DiffusionSettings, denoise_block
from mlx_worker.native_mlx.diffusion_executor import DiffusionExecutor
from mlx_worker.native_mlx.diffusion_scheduler import BlockDiffusionScheduler
from mlx_worker.native_mlx.execution_backends import build_native_execution_backend
from mlx_worker.native_mlx.interfaces import (
    ForwardBatch,
    ForwardMode,
    SamplingParams,
    SchedulableRequest,
)
from mlx_worker.native_mlx.mapping import WeightIndex, WeightMappingBug
from mlx_worker.native_mlx.models.llada2 import (
    LLaDA2MoeModelLM,
    LLaDA2WeightAdapter,
    build_llada2_model,
    parse_llada2_config,
)
from mlx_worker.native_mlx.prefix_cache import (
    PrefixCompatibilityFingerprint,
    RadixPrefixCache,
)
from mlx_worker.native_mlx.registry import get_architecture_spec

MASK = 63
GREEDY = SamplingParams()
SPEED = DiffusionSettings.for_mode(block_size=8)


def _payload() -> dict[str, object]:
    return {
        "architectures": ["LLaDA2MoeModelLM"],
        "model_type": "llada2_moe",
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 48,
        "moe_intermediate_size": 16,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rotary_dim": 8,
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "num_shared_experts": 1,
        "n_group": 4,
        "topk_group": 2,
        "routed_scaling_factor": 2.5,
        "first_k_dense_replace": 1,
        "mask_token_id": MASK,
        "dtype": "bfloat16",
    }


@pytest.fixture(scope="module")
def model() -> LLaDA2MoeModelLM:
    """Build a float32 model, whose cached and full passes choose equal tokens.

    In bfloat16 the two round differently, which flips near ties.
    """

    mx.random.seed(11)
    config = parse_llada2_config(_payload())
    weights = [
        (name, mx.random.normal(value.shape) * 0.3)
        for name, value in tree_flatten(LLaDA2MoeModelLM(config).parameters())
    ]
    return build_llada2_model(config, weights)


def _scheduler(
    model: LLaDA2MoeModelLM,
    settings: DiffusionSettings,
    *,
    terminal: tuple[int, ...] = (),
    max_batch_size: int = 4,
    prefill_step_size: int = 1024,
    pages: int = 64,
) -> BlockDiffusionScheduler:
    spec = get_architecture_spec("LLaDA2MoeModelLM")
    assert spec is not None
    geometry = replace(spec.cache_geometry_factory(model.config), dtype=mx.float32)
    token_bytes = 8 * geometry.num_layers * geometry.num_kv_heads * geometry.head_dim
    bundle = build_native_execution_backend(
        "native-metal-paged-sdpa",
        geometry,
        page_size=settings.block_size,
        cache_budget_bytes=pages * settings.block_size * token_bytes,
        cache_family=spec.cache_family,
    )
    return BlockDiffusionScheduler(
        DiffusionExecutor(
            architecture_class="LLaDA2MoeModelLM",
            model=model,
            cache_backend=bundle.cache_backend,
            attention_backend=bundle.attention_backend,
            settings=settings,
            mask_token_id=MASK,
        ),
        NativeCacheCoordinator(
            bundle.cache_backend,
            RadixPrefixCache(
                backend=bundle.cache_backend,
                compatibility=PrefixCompatibilityFingerprint(
                    checkpoint="synthetic",
                    architecture_class="LLaDA2MoeModelLM",
                    tokenizer_assets_hash="",
                    model_dtype="bfloat16",
                    kv_dtype="bfloat16",
                    quantization="None",
                    page_size=settings.block_size,
                ),
                page_size=settings.block_size,
                max_entries=pages,
                max_bytes=1 << 30,
            ),
        ),
        max_batch_size=max_batch_size,
        prefill_step_size=prefill_step_size,
        idle_prefill_tokens=1024,
        terminal_token_ids=terminal,
    )


def _request(
    name: str, prompt: list[int], max_tokens: int, sampling: SamplingParams = GREEDY
) -> SchedulableRequest:
    return SchedulableRequest(
        request_id=name,
        prompt_token_ids=tuple(prompt),
        sampling=sampling,
        enqueued_at=0.0,
        max_tokens=max_tokens,
    )


def _flatten(blocks: list[list[int]]) -> list[int]:
    return [token for block in blocks for token in block]


def _run(
    scheduler: BlockDiffusionScheduler, requests: list[SchedulableRequest]
) -> dict[str, list[list[int]]]:
    """Return each request's tokens grouped by the tick that emitted them."""

    for request in requests:
        scheduler.submit(request)
    emitted: dict[str, list[list[int]]] = {item.request_id: [] for item in requests}
    while not scheduler.idle():
        tick: dict[str, list[int]] = {}
        for event in scheduler.tick():
            assert event.kind != "execution_error", event.message
            if event.kind == "token":
                tick.setdefault(event.request_id, []).append(event.token_id)
        for name, tokens in tick.items():
            emitted[name].append(tokens)
    return emitted


def _run_submitted(
    scheduler: BlockDiffusionScheduler, joining: SchedulableRequest
) -> dict[str, list[int]]:
    """Add a request to a running scheduler and return the tokens that follow."""

    scheduler.submit(joining)
    tokens: dict[str, list[int]] = {}
    while not scheduler.idle():
        for event in scheduler.tick():
            if event.kind == "token":
                tokens.setdefault(event.request_id, []).append(event.token_id)
    return tokens


class _WholeSequenceAttention:
    def __init__(self, mask: mx.array) -> None:
        self._mask = mask

    def append_and_attend(self, queries, keys, values, *, scale, mask=None):
        del mask
        return mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=scale, mask=self._mask
        )


def _reference_generate(
    model: LLaDA2MoeModelLM,
    prompt: list[int],
    length: int,
    settings: DiffusionSettings,
) -> list[int]:
    """Follow the published LLaDA2 ``generate`` loop one position at a time."""

    size = settings.block_size
    tokens = list(prompt)
    while len(tokens) < len(prompt) + length:
        start = len(tokens) // size * size
        block = tokens[start:] + [MASK] * (size - len(tokens) + start)
        fixed = len(tokens) - start
        post_steps = 0
        while True:
            unmasked = MASK not in block
            post_steps += unmasked
            if post_steps > settings.refinement_steps:
                break
            sequence = tokens[:start] + block
            ids = mx.arange(len(sequence)) // size
            attention = _WholeSequenceAttention(ids[:, None] >= ids[None])
            logits = model(
                mx.array([sequence]),
                mx.arange(len(sequence))[None],
                ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    token_lengths=(len(sequence),),
                    cache_lengths=(0,),
                    attention_mask=None,
                    layer_attention=(attention,) * model.num_layers,
                ),
            )[0, -size:].astype(mx.float32)
            logits[:, MASK] = -mx.inf
            best = mx.argmax(logits, axis=-1).tolist()
            confidence = mx.softmax(logits, axis=-1).max(axis=-1).tolist()
            masked = [i for i in range(size) if block[i] == MASK]
            chosen = [i for i in masked if confidence[i] > settings.threshold]
            if masked and not chosen:
                chosen = [max(masked, key=lambda i: confidence[i])]
            edits = [
                i
                for i in range(fixed, size)
                if i not in masked
                and confidence[i] > settings.editing_threshold
                and best[i] != block[i]
            ]
            for i in chosen + edits:
                block[i] = best[i]
            if unmasked and not edits:
                break
        tokens = tokens[:start] + block
    return tokens[len(prompt) : len(prompt) + length]


def test_denoise_block_reveals_confident_tokens_and_keeps_the_prompt() -> None:
    logits = mx.zeros((2, 4, 8))
    logits[0, 0, 5] = 20.0
    logits[0, 1, 6] = 20.0
    logits[0, 2, 7] = 20.0
    logits[0, 3, 1] = 1.0
    logits[1, 2, 4] = 1.0
    tokens = mx.array([[2, 3, 0, 0], [2, 0, 0, 0]])

    accepted, changed = denoise_block(
        logits,
        tokens,
        mx.array([1, 1]),
        mask_token_id=0,
        settings=DiffusionSettings(threshold=0.7, editing_threshold=0.5),
        samplings=(GREEDY, GREEDY),
        positions=(0, 0),
        passes=(0, 0),
    )

    assert accepted.tolist() == [[2, 6, 7, 0], [2, 0, 4, 0]]
    assert changed.tolist() == [True, True]


def test_denoise_block_decides_a_token_when_the_model_favours_the_mask() -> None:
    logits = mx.zeros((1, 2, 8))
    logits[..., 0] = 20.0
    logits[0, 1, 3] = 2.0

    accepted, changed = denoise_block(
        logits,
        mx.zeros((1, 2), dtype=mx.int32),
        mx.array([0]),
        mask_token_id=0,
        settings=DiffusionSettings(),
        samplings=(GREEDY,),
        positions=(0,),
        passes=(0,),
    )

    assert accepted.tolist() == [[0, 3]]
    assert changed.tolist() == [True]


@pytest.mark.parametrize("mode", ["speed", "quality"])
@pytest.mark.parametrize("prompt_length", [3, 8, 21])
def test_generation_matches_the_published_loop(
    model: LLaDA2MoeModelLM, mode: str, prompt_length: int
) -> None:
    settings = DiffusionSettings.for_mode(mode, block_size=8, refinement_steps=3)
    prompt = [(7 * index + 1) % 60 for index in range(prompt_length)]

    emitted = _run(_scheduler(model, settings), [_request("a", prompt, 24)])["a"]

    assert _flatten(emitted) == _reference_generate(model, prompt, 24, settings)
    assert len(emitted[0]) == 8 - prompt_length % 8
    assert all(len(block) == 8 for block in emitted[1:-1])


def test_batched_requests_match_requests_run_alone(model: LLaDA2MoeModelLM) -> None:
    settings = DiffusionSettings.for_mode(block_size=8, refinement_steps=2)
    sampled = SamplingParams(temperature=0.8, top_p=0.9, seed=3)
    requests = [
        _request("short", [1, 2, 3], 20),
        _request("long", list(range(1, 30)), 12),
        _request("sampled", [9, 8, 7, 6], 16, sampled),
    ]

    together = _run(_scheduler(model, settings), requests)

    for request in requests:
        alone = _run(_scheduler(model, settings), [request])[request.request_id]
        assert _flatten(together[request.request_id]) == _flatten(alone)


@pytest.mark.parametrize("ticks", [1, 2, 3, 4])
def test_a_request_that_joins_mid_block_changes_no_tokens(
    model: LLaDA2MoeModelLM, ticks: int
) -> None:
    settings = DiffusionSettings.for_mode("quality")
    first, second = _request("first", [5, 6, 7], 24), _request("second", [9, 8], 24)
    alone = {
        request.request_id: _run(_scheduler(model, settings), [request])
        for request in (first, second)
    }
    scheduler = _scheduler(model, settings)
    scheduler.submit(first)
    tokens = [
        event.token_id
        for _ in range(ticks)
        for event in scheduler.tick()
        if event.kind == "token"
    ]
    joined = _run_submitted(scheduler, second)
    assert tokens + joined["first"] == _flatten(alone["first"]["first"])
    assert joined["second"] == _flatten(alone["second"]["second"])


def test_generation_stops_at_a_terminal_token_inside_a_block(
    model: LLaDA2MoeModelLM,
) -> None:
    settings = DiffusionSettings.for_mode(block_size=8, refinement_steps=2)
    tokens = _flatten(
        _run(_scheduler(model, settings), [_request("a", [4, 5], 30)])["a"]
    )
    terminal = tokens[10]

    stopped = _run(
        _scheduler(model, settings, terminal=(terminal,)), [_request("a", [4, 5], 30)]
    )["a"]

    assert _flatten(stopped) == tokens[: tokens.index(terminal) + 1]


def test_cancellation_inside_a_block_emits_no_partial_tokens(
    model: LLaDA2MoeModelLM,
) -> None:
    scheduler = _scheduler(model, DiffusionSettings(block_size=8, threshold=0.99))
    scheduler.submit(_request("a", [1, 2, 3], 16))
    first = scheduler.tick()
    assert scheduler.cancel("a")

    events = scheduler.tick()

    assert "token" not in {event.kind for event in first}
    assert [event.kind for event in events] == ["cancelled"]
    assert events[0].metrics["cancellation_stage"] == "decode"
    assert scheduler.idle()


def test_weight_mapping_strips_the_checkpoint_prefix() -> None:
    names = {
        "language_model.lm_head.weight": "a",
        "language_model.model.layers.1.mlp.gate.expert_bias": "a",
        "language_model.model.layers.1.mlp.switch_mlp.up_proj.scales": "a",
    }
    plan = LLaDA2WeightAdapter().build_plan(WeightIndex(Path("."), names, ("a",)))

    assert [entry.canonical_name for entry in plan.entries] == [
        name.removeprefix("language_model.") for name in names
    ]
    with pytest.raises(WeightMappingBug):
        LLaDA2WeightAdapter().build_plan(
            WeightIndex(Path("."), {"model.extra": "a"}, ("a",))
        )


def test_config_rejects_unsupported_llada2_variants() -> None:
    with pytest.raises(ValueError, match="rope_scaling"):
        parse_llada2_config(_payload() | {"rope_scaling": {"type": "linear"}})
    with pytest.raises(ValueError, match="num_experts"):
        parse_llada2_config({k: v for k, v in _payload().items() if k != "num_experts"})


def test_diffusion_settings_load_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("MLX_RUNTIME_DIFFUSION_MODE", "quality")
    monkeypatch.setenv("MLX_RUNTIME_DIFFUSION_BLOCK_SIZE", "16")
    monkeypatch.setenv("MLX_RUNTIME_DIFFUSION_THRESHOLD", "0.9")
    monkeypatch.setenv("MLX_RUNTIME_DIFFUSION_T2T_STEPS", "4")

    config = load_config()

    assert config.diffusion_mode == "quality"
    assert config.diffusion_block_size == 16
    assert config.diffusion_threshold == 0.9
    assert config.diffusion_refinement_steps == 4
    for name, value in (("MODE", "fast"), ("BLOCK_SIZE", "64"), ("THRESHOLD", "1")):
        with monkeypatch.context() as scope:
            scope.setenv(f"MLX_RUNTIME_DIFFUSION_{name}", value)
            with pytest.raises(ValueError, match=name):
                load_config()


def _cache_metrics(scheduler: BlockDiffusionScheduler) -> dict[str, object]:
    return scheduler._cache_coordinator.metrics()


def test_a_denoising_pass_runs_only_the_active_block(
    model: LLaDA2MoeModelLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    sizes: list[int] = []
    hidden_states = LLaDA2MoeModelLM.hidden_states

    def record(self, token_ids, positions, forward_batch):
        sizes.append(int(token_ids.shape[1]))
        return hidden_states(self, token_ids, positions, forward_batch)

    monkeypatch.setattr(LLaDA2MoeModelLM, "hidden_states", record)

    _run(_scheduler(model, SPEED), [_request("a", list(range(1, 51)), 12)])

    assert sizes[0] == 48
    assert set(sizes[1:]) == {8}


@pytest.mark.parametrize("tail", [0, 5])
def test_a_repeated_prompt_reuses_whole_blocks(
    model: LLaDA2MoeModelLM, tail: int
) -> None:
    prompt = [(5 * index + 2) % 60 for index in range(40 + tail)]
    scheduler = _scheduler(model, SPEED)
    first = _run(scheduler, [_request("a", prompt, 20)])["a"]

    scheduler.submit(_request("b", prompt, 20))
    admitted = next(e for e in scheduler.tick() if e.kind == "prefill_progress")
    scheduler.cancel("b")
    scheduler.tick()
    second = _run(scheduler, [_request("c", prompt, 20)])["c"]

    assert admitted.metrics["cached_tokens"] == 40
    assert _flatten(second) == _flatten(first)


def test_a_follow_up_turn_reuses_generated_blocks(model: LLaDA2MoeModelLM) -> None:
    prompt = list(range(1, 14))
    scheduler = _scheduler(model, SPEED)
    answer = _flatten(_run(scheduler, [_request("a", prompt, 24)])["a"])
    follow_up = [*prompt, *answer, 7, 7, 7]

    scheduler.submit(_request("b", follow_up, 8))
    admitted = next(e for e in scheduler.tick() if e.kind == "prefill_progress")

    assert admitted.metrics["cached_tokens"] == 32


def test_cancellation_inside_a_block_frees_its_pages(model: LLaDA2MoeModelLM) -> None:
    scheduler = _scheduler(model, DiffusionSettings(block_size=8, threshold=0.99))
    scheduler.submit(_request("a", [1, 2, 3], 16))
    scheduler.tick()
    held = _cache_metrics(scheduler)["used_pages"]

    scheduler.cancel("a")
    scheduler.tick()

    assert held == 1
    assert _cache_metrics(scheduler)["used_pages"] == 0


def test_a_request_waits_until_running_requests_leave_enough_pages(
    model: LLaDA2MoeModelLM,
) -> None:
    scheduler = _scheduler(model, SPEED, pages=6)
    scheduler.submit(_request("a", list(range(1, 17)), 16))
    scheduler.submit(_request("b", list(range(20, 36)), 16))

    first = scheduler.tick()
    emitted: dict[str, int] = {}
    while not scheduler.idle():
        for event in scheduler.tick():
            assert event.kind != "execution_error", event.message
            if event.kind == "token":
                emitted[event.request_id] = emitted.get(event.request_id, 0) + 1

    started = [e.request_id for e in first if e.kind == "prefill_progress"]
    assert set(started) == {"a"}
    assert emitted == {"a": 16, "b": 16}


def test_a_long_prompt_does_not_stop_running_blocks(model: LLaDA2MoeModelLM) -> None:
    scheduler = _scheduler(model, SPEED, prefill_step_size=8)
    scheduler.submit(_request("short", [1, 2, 3], 40))
    scheduler.tick()
    scheduler.submit(_request("long", list(range(1, 60)), 8))

    phases = [
        next(e.phase for e in reversed(events) if e.kind == "metrics")
        for events in (scheduler.tick() for _ in range(6))
    ]

    assert phases == ["prefill", "decode"] * 3


def test_zero_refinement_steps_does_not_queue_an_extra_pass(
    model: LLaDA2MoeModelLM, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = DiffusionSettings(block_size=8, threshold=0.0, refinement_steps=0)
    scheduler = _scheduler(model, settings)
    passes = 0
    original = DiffusionExecutor._denoise_pass

    def count_passes(self, work, tokens):
        nonlocal passes
        passes += 1
        return original(self, work, tokens)

    monkeypatch.setattr(DiffusionExecutor, "_denoise_pass", count_passes)
    emitted = _run(scheduler, [_request("a", [1, 2, 3], 5)])["a"]

    assert len(_flatten(emitted)) == 5
    assert passes == 1
    assert scheduler._executor._queued is None


def test_prefill_and_close_clear_any_queued_pass(model: LLaDA2MoeModelLM) -> None:
    settings = DiffusionSettings(block_size=8, threshold=0.99, refinement_steps=1)
    scheduler = _scheduler(model, settings)
    scheduler.submit(_request("a", [1, 2, 3], 16))
    scheduler.tick()
    assert scheduler._executor._queued is not None

    scheduler.close()
    assert scheduler._executor._queued is None
