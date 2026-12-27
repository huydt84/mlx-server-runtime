"""Native MLX architecture detection and construction."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import mlx.core as mx

from ..ipc import ModelError
from ..prism_hadamard import generation_eos_token_ids, is_prism_hadamard_checkpoint
from .cache import KVCacheBackend
from .cache_coordinator import NativeCacheCoordinator
from .diagnostics import ModelDiagnostics
from .diffusion import DiffusionSettings
from .diffusion_executor import DiffusionExecutor
from .execution_backends import (
    DEFAULT_NATIVE_EXECUTION_BACKEND,
    build_native_execution_backend,
    validate_native_execution_backend_id,
)
from .executor import MlxGenerationExecutor, MlxOverlapGenerationExecutor
from .gguf import (
    find_gguf_file,
    gguf_to_raw_config,
    load_gguf_tokenizer,
    read_gguf_header,
)
from .graph_profile import GraphProfiledModel
from .interfaces import NativeBackendOptions
from .mapping import (
    WeightArtifactValidationError,
    WeightMappingBug,
)
from .memory import (
    KVMemoryError,
    KVMemoryPlan,
    KVMemorySettings,
    activation_reserve_bytes,
    plan_kv_pool,
    recommended_working_set_bytes,
    resolve_max_total_tokens,
    step_reserve_bytes,
    weights_nbytes,
)
from .prefix_cache import (
    BlockHashPrefixCache,
    NoPrefixCache,
    PrefixCompatibilityFingerprint,
    RadixPrefixCache,
)
from .registry import (
    ArchitectureExecutionPlan,
    ArchitectureSpec,
    architecture_for_model_type,
    get_architecture_spec,
)
from .speculative import DrafterCheckpoint, Speculator


@dataclass(frozen=True)
class NativeArchitecture:
    """Detected architecture metadata."""

    model: str
    model_path: Path
    architecture_class: str
    raw_config: dict[str, Any]
    spec: ArchitectureSpec
    execution_plan: ArchitectureExecutionPlan


@dataclass(frozen=True)
class BootstrapArtifacts:
    """Fully constructed model-independent serving dependencies."""

    architecture: NativeArchitecture
    execution_backend_id: str
    options: NativeBackendOptions
    executor: MlxGenerationExecutor | DiffusionExecutor
    cache_coordinator: NativeCacheCoordinator
    diagnostics: ModelDiagnostics
    tokenizer: Any
    decode_target: Any
    eos_token_ids: tuple[int, ...]
    kv_memory: KVMemoryPlan | None = None
    max_total_tokens: int | None = None
    multimodal_processor: Any | None = None
    supports_images: bool = False


class NativeBootstrapFailure(RuntimeError):
    """Structured native startup failure."""

    def __init__(self, error: ModelError) -> None:
        super().__init__(error.message)
        self.error = error


def build_native_artifacts(
    model: str,
    stage_callback: Any | None = None,
    *,
    cache_budget_bytes: int = 8 * 1024 * 1024,
    cache_max_entries: int | None = 32,
    kv_page_size: int = 16,
    kv_bits: int = 16,
    execution_backend_id: str = DEFAULT_NATIVE_EXECUTION_BACKEND,
    execution_mode: str = "serial",
    prefix_cache_strategy: str = "radix",
    graph_profile: bool = False,
    memory: KVMemorySettings | None = None,
    drafter: str | None = None,
    max_vlm_images: int = 5,
    diffusion: DiffusionSettings | None = None,
) -> BootstrapArtifacts:
    """Validate and construct the registered architecture and shared executor.

    Args:
        model: Model identifier or local path.
        stage_callback: Receives ``(stage, state)`` startup transitions.
        cache_budget_bytes: Fixed KV pool size used when ``memory`` is None.
        cache_max_entries: Prefix-cache entry limit, one entry per KV page.
            ``None`` lets the prefix cache hold every page of the KV pool; the
            scheduler evicts entries when admission needs their pages.
        kv_page_size: Tokens per KV page.
        kv_bits: Bits per stored KV element of layers that keep the whole context.
        execution_backend_id: Registered execution backend.
        execution_mode: ``serial`` or ``overlap``.
        prefix_cache_strategy: ``radix`` or ``block-hash``.
        graph_profile: Wrap the model for graph profiling.
        memory: Size the KV pool from memory settings after the weights load
            and derive the per-request token limit from it.
        drafter: Drafter checkpoint that enables speculative decoding.
        diffusion: Denoising settings of a block-diffusion model.

    Returns:
        The constructed serving dependencies.
    """

    if execution_mode not in {"serial", "overlap"}:
        raise _failure(
            "INVALID_NATIVE_EXECUTION_MODE",
            "native execution mode must be serial or overlap",
            "backend_selection",
            "invalid_configuration",
            execution_mode,
        )
    try:
        validate_native_execution_backend_id(execution_backend_id)
    except ValueError as exc:
        raise _failure(
            "UNSUPPORTED_NATIVE_EXECUTION_BACKEND",
            str(exc),
            "backend_selection",
            "invalid_configuration",
            execution_backend_id,
        ) from exc
    architecture = detect_native_architecture(model)
    if architecture.spec.denoises_blocks:
        diffusion = diffusion or DiffusionSettings()
        kv_page_size = diffusion.block_size
    if stage_callback:
        stage_callback("artifact_validation", "verifying")
    try:
        plan = architecture.execution_plan
        config = plan.parse_config(architecture.raw_config)
    except ValueError as exc:
        raise _failure(
            "INVALID_NATIVE_CONFIG",
            str(exc),
            "artifact_validation",
            "malformed_checkpoint",
            str(architecture.model_path / "config.json"),
        ) from exc
    if kv_bits != 16 and plan.cache_family != "windowed":
        raise _failure(
            "KV_BITS_UNSUPPORTED",
            f"{architecture.architecture_class} stores 16-bit KV only",
            "backend_selection",
            "invalid_configuration",
            str(kv_bits),
        )
    try:
        index = plan.load_weight_index(architecture.model_path)
    except WeightArtifactValidationError as exc:
        raise _failure(
            "INVALID_WEIGHT_ARTIFACTS",
            str(exc),
            "artifact_validation",
            "malformed_checkpoint",
            str(architecture.model_path),
        ) from exc
    try:
        mapping_plan = plan.create_weight_adapter().build_plan(index)
    except WeightMappingBug as exc:
        raise _failure(
            "WEIGHT_MAPPING_UNSUPPORTED",
            str(exc),
            "weight_mapping",
            "supported_class_bug",
            model,
        ) from exc
    try:
        weights = plan.load_weights(index, mapping_plan)
    except WeightArtifactValidationError as exc:
        raise _failure(
            "INVALID_WEIGHT_ARTIFACTS",
            str(exc),
            "artifact_validation",
            "malformed_checkpoint",
            str(architecture.model_path),
        ) from exc
    drafter_checkpoint = _open_drafter(drafter, architecture)
    if stage_callback:
        stage_callback("weight_mapping", "loading_weights")
    kv_memory: KVMemoryPlan | None = None
    cache_limit: int | None = None
    if memory is not None:
        step_memory = architecture.spec.step_memory
        cache_limit = memory.buffer_cache_limit_bytes
        if step_memory is None:
            reserve = activation_reserve_bytes(
                architecture.raw_config,
                prefill_tokens=memory.prefill_tokens,
                prefill_rows=memory.prefill_rows,
                buffer_cache_limit_bytes=cache_limit,
            )
        else:
            cache_limit = min(cache_limit, step_memory.buffer_cache_bytes)
            reserve = step_reserve_bytes(
                step_memory,
                prefill_tokens=memory.prefill_tokens,
                buffer_cache_limit_bytes=cache_limit,
            )
        try:
            kv_memory = plan_kv_pool(
                kv_cache_bytes=memory.kv_cache_bytes,
                utilization=memory.utilization,
                working_set_bytes=recommended_working_set_bytes(),
                weights_bytes=weights_nbytes(weights)
                + (drafter_checkpoint.nbytes if drafter_checkpoint else 0),
                reserve_bytes=reserve,
            )
        except KVMemoryError as exc:
            raise _failure(
                "KV_MEMORY_INSUFFICIENT",
                str(exc),
                "kv_memory_planning",
                "invalid_configuration",
                model,
            ) from exc
        cache_budget_bytes = kv_memory.pool_bytes
    try:
        with _loading_buffers(cache_limit):
            native_model = plan.create_model(config, weights)
            drafter_model = (
                drafter_checkpoint.build(native_model) if drafter_checkpoint else None
            )
        config = getattr(native_model, "resolved_config", config)
        if graph_profile:
            native_model = GraphProfiledModel(native_model)
        geometry = replace(plan.cache_geometry(config), kv_bits=kv_bits)
        if memory is not None:
            rows = 1 if architecture.spec.shares_idle_prefill else memory.prefill_rows
            geometry = replace(
                geometry,
                max_append_tokens=max(1, memory.prefill_tokens // rows),
                max_window_requests=max(1, memory.max_active_requests),
            )
        speculator = None
        if drafter_checkpoint is not None and drafter_model is not None:
            speculator = Speculator.from_drafter(drafter_model)
            cache_budget_bytes = int(
                cache_budget_bytes * (1.0 - drafter_checkpoint.kv_share)
            )
        execution_backend = build_native_execution_backend(
            execution_backend_id,
            geometry,
            page_size=kv_page_size,
            cache_budget_bytes=cache_budget_bytes,
            cache_family=plan.cache_family,
        )
        cache_backend = execution_backend.cache_backend
        attention_backend = execution_backend.attention_backend
        if cache_max_entries is None:
            cache_max_entries = max(1, int(getattr(cache_backend, "num_pages", 32)))
        prefix_cache = _build_prefix_cache(
            strategy=prefix_cache_strategy,
            supports_prefix_cache=plan.supports_prefix_cache,
            backend=cache_backend,
            model=model,
            model_path=architecture.model_path,
            architecture_class=architecture.architecture_class,
            model_config=config,
            page_size=kv_page_size,
            cache_budget_bytes=cache_budget_bytes,
            cache_max_entries=cache_max_entries,
        )
        cache_coordinator = NativeCacheCoordinator(
            backend=cache_backend,
            prefix_cache=prefix_cache,
        )
        executor: MlxGenerationExecutor | DiffusionExecutor
        if architecture.spec.denoises_blocks:
            executor = DiffusionExecutor(
                architecture_class=architecture.architecture_class,
                model=native_model,
                cache_backend=cache_backend,
                attention_backend=attention_backend,
                settings=diffusion or DiffusionSettings(),
                mask_token_id=config.mask_token_id,
            )
        else:
            executor_type = (
                MlxOverlapGenerationExecutor
                if execution_mode == "overlap"
                else MlxGenerationExecutor
            )
            executor = executor_type(
                architecture_class=architecture.architecture_class,
                model=native_model,
                cache_backend=cache_backend,
                attention_backend=attention_backend,
                speculator=speculator,
            )
    except Exception as exc:
        raise _failure(
            "NATIVE_EXECUTOR_CONSTRUCTION_FAILED",
            str(exc),
            "native_executor_construction",
            "supported_class_bug",
            model,
        ) from exc
    max_total_tokens: int | None = None
    if memory is not None:
        max_total_tokens = _resolve_request_limit(cache_backend, memory, model)
    if stage_callback:
        stage_callback("native_executor_construction", "initializing_runtime")
    if stage_callback:
        stage_callback("prompt_tokenizer_readiness", "initializing_runtime")
    tokenizer, decode_target, eos = _load_tokenizer(architecture.model_path)
    multimodal_processor = (
        plan.create_multimodal_processor(
            architecture.model_path,
            config,
            max_images=max_vlm_images,
        )
        if plan.create_multimodal_processor is not None
        else None
    )
    return BootstrapArtifacts(
        architecture=architecture,
        execution_backend_id=execution_backend.backend_id,
        options=NativeBackendOptions(
            model=model,
            architecture_class=architecture.architecture_class,
        ),
        executor=executor,
        cache_coordinator=cache_coordinator,
        diagnostics=ModelDiagnostics(
            model=native_model,
            executor=executor,
            cache_coordinator=cache_coordinator,
            model_config=config,
        ),
        tokenizer=tokenizer,
        decode_target=decode_target,
        eos_token_ids=eos,
        kv_memory=kv_memory,
        max_total_tokens=max_total_tokens,
        multimodal_processor=multimodal_processor,
        supports_images=plan.supports_images,
    )


@contextmanager
def _loading_buffers(cache_limit: int | None) -> Iterator[None]:
    """Keep no freed buffers while weights load, then apply ``cache_limit``.

    Assembling weights frees buffers that serving never reuses.

    Args:
        cache_limit: Freed buffers MLX may retain afterwards; ``None`` restores
            the previous limit.
    """

    previous = mx.set_cache_limit(0)
    try:
        yield
    finally:
        mx.set_cache_limit(previous if cache_limit is None else cache_limit)


def _open_drafter(
    drafter: str | None, architecture: NativeArchitecture
) -> DrafterCheckpoint | None:
    """Validate the configured drafter before any weights load."""

    if drafter is None:
        return None
    try:
        return architecture.spec.load_drafter(
            resolve_model_path(drafter), architecture.model_path
        )
    except ValueError as exc:
        raise _failure(
            "DRAFTER_UNSUPPORTED",
            str(exc),
            "artifact_validation",
            "invalid_configuration",
            drafter,
        ) from exc


def _resolve_request_limit(
    cache_backend: KVCacheBackend,
    memory: KVMemorySettings,
    model: str,
) -> int:
    """Fit the per-request token limit to the paged pool's capacity."""

    num_pages = getattr(cache_backend, "num_pages", None)
    page_size = getattr(cache_backend, "page_size", None)
    bytes_per_page = getattr(cache_backend, "bytes_per_page", None)
    if not num_pages or not page_size or not bytes_per_page:
        return memory.max_total_tokens_per_request
    try:
        return resolve_max_total_tokens(
            capacity_tokens=int(num_pages) * int(page_size),
            configured=memory.max_total_tokens_per_request,
            explicit=memory.max_total_tokens_explicit,
            bytes_per_token=int(bytes_per_page) // int(page_size),
        )
    except KVMemoryError as exc:
        raise _failure(
            "KV_MEMORY_INSUFFICIENT",
            str(exc),
            "kv_memory_planning",
            "invalid_configuration",
            model,
        ) from exc


def _build_prefix_cache(
    *,
    strategy: str,
    supports_prefix_cache: bool,
    backend: KVCacheBackend,
    model: str,
    model_path: Path,
    architecture_class: str,
    model_config: Any,
    page_size: int,
    cache_budget_bytes: int,
    cache_max_entries: int,
) -> NoPrefixCache | BlockHashPrefixCache | RadixPrefixCache:
    if not supports_prefix_cache:
        return NoPrefixCache()
    compatibility = PrefixCompatibilityFingerprint(
        checkpoint=_checkpoint_identity(model, model_path),
        architecture_class=architecture_class,
        tokenizer_assets_hash=_tokenizer_assets_hash(model_path),
        model_dtype=str(getattr(model_config, "kv_cache_dtype", "float16")),
        kv_dtype=str(getattr(model_config, "kv_cache_dtype", "float16")),
        quantization=str(getattr(model_config, "quantization", None)),
        page_size=page_size,
    )
    if strategy == "block-hash":
        return BlockHashPrefixCache(
            backend=backend,
            compatibility=compatibility,
            page_size=page_size,
            max_entries=cache_max_entries,
            max_bytes=cache_budget_bytes,
        )
    if strategy == "radix":
        return RadixPrefixCache(
            backend=backend,
            compatibility=compatibility,
            page_size=page_size,
            max_entries=cache_max_entries,
            max_bytes=cache_budget_bytes,
        )
    raise ValueError(
        "MLX_RUNTIME_NATIVE_PREFIX_CACHE_STRATEGY must be block-hash or radix"
    )


def _checkpoint_identity(model: str, model_path: Path) -> str:
    gguf_path = find_gguf_file(model_path)
    if gguf_path is not None:
        stat = gguf_path.stat()
        return f"{model}|{gguf_path.resolve()}|gguf:{stat.st_size}:{stat.st_mtime_ns}"
    config_path = model_path / "config.json"
    stat = config_path.stat()
    return f"{model}|{model_path.resolve()}|config:{stat.st_size}:{stat.st_mtime_ns}"


def _tokenizer_assets_hash(model_path: Path) -> str:
    digest = hashlib.sha256()
    gguf_path = find_gguf_file(model_path)
    if gguf_path is not None:
        stat = gguf_path.stat()
        digest.update(f"{gguf_path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return digest.hexdigest()
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        path = model_path / name
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        if path.exists():
            digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def detect_native_architecture(model: str) -> NativeArchitecture:
    """Resolve config.json or GGUF header and select one registered model."""

    path = resolve_model_path(model)
    gguf_path = find_gguf_file(path)
    if gguf_path is not None:
        try:
            payload = gguf_to_raw_config(read_gguf_header(gguf_path))
        except Exception as exc:
            raise _failure(
                "INVALID_MODEL_CONFIG",
                f"could not parse {gguf_path}: {exc}",
                "artifact_validation",
                "malformed_checkpoint",
                str(gguf_path),
            ) from exc
        config_source = str(gguf_path)
    else:
        config_path = path / "config.json"
        try:
            payload = json.loads(config_path.read_text())
        except Exception as exc:
            raise _failure(
                "INVALID_MODEL_CONFIG",
                f"could not parse {config_path}: {exc}",
                "artifact_validation",
                "malformed_checkpoint",
                str(config_path),
            ) from exc
        config_source = str(config_path)
    architectures = payload.get("architectures")
    name = (
        architectures[0] if isinstance(architectures, list) and architectures else None
    )
    if name is None:
        name = architecture_for_model_type(payload.get("model_type"))
    if not isinstance(name, str) or not name:
        raise _failure(
            "MISSING_ARCHITECTURES",
            "config.json is missing architectures[0]",
            "architecture_detection",
            "malformed_checkpoint",
            config_source,
        )
    spec = get_architecture_spec(name)
    if spec is None:
        raise _failure(
            "UNSUPPORTED_ARCHITECTURE_CLASS",
            f"native-mlx does not implement {name}",
            "architecture_detection",
            "unsupported_class",
            model,
        )
    try:
        payload = spec.load_config(path, payload)
    except ValueError as exc:
        raise _failure(
            "INVALID_MODEL_CONFIG",
            str(exc),
            "artifact_validation",
            "malformed_checkpoint",
            str(path),
        ) from exc
    return NativeArchitecture(model, path, name, payload, spec, spec.resolve)


def _load_tokenizer(model_path: Path) -> tuple[Any, Any, tuple[int, ...]]:
    gguf_path = find_gguf_file(model_path)
    if gguf_path is not None:
        try:
            return load_gguf_tokenizer(gguf_path)
        except Exception as exc:
            raise _failure(
                "TOKENIZER_LOAD_FAILED",
                str(exc),
                "prompt_tokenizer_readiness",
                "malformed_checkpoint",
                str(gguf_path),
            ) from exc
    bare = _load_bare_tokenizer(model_path)
    if bare is not None:
        return bare
    local_fast = _load_local_fast_tokenizer(model_path)
    if local_fast is not None:
        return local_fast
    required = ("tokenizer.json", "tokenizer_config.json")
    missing = [name for name in required if not (model_path / name).exists()]
    if missing:
        raise _failure(
            "MISSING_TOKENIZER_ASSET",
            "missing tokenizer assets: " + ", ".join(missing),
            "prompt_tokenizer_readiness",
            "malformed_checkpoint",
            str(model_path),
        )
    try:
        from mlx_lm.utils import load_tokenizer

        wrapper = load_tokenizer(model_path)
    except Exception as exc:
        raise _failure(
            "TOKENIZER_LOAD_FAILED",
            str(exc),
            "prompt_tokenizer_readiness",
            "malformed_checkpoint",
            str(model_path),
        ) from exc
    raw = getattr(wrapper, "_tokenizer", None) or getattr(wrapper, "tokenizer", None)
    decode_target = raw or wrapper
    eos_set: list[int] = []
    for candidate in (
        getattr(wrapper, "eos_token_ids", None),
        getattr(raw, "eos_token_ids", None),
        getattr(raw, "eos_token_id", None),
    ):
        if candidate is None:
            continue
        values = [candidate] if isinstance(candidate, int) else list(candidate)
        for value in values:
            token_id = int(value)
            if token_id not in eos_set:
                eos_set.append(token_id)
    eos = eos_set
    if is_prism_hadamard_checkpoint(model_path):
        eos += [
            value for value in generation_eos_token_ids(model_path) if value not in eos
        ]
    return wrapper, decode_target, tuple(eos)


def _load_bare_tokenizer(
    model_path: Path,
) -> tuple[Any, Any, tuple[int, ...]] | None:
    """Load a tokenizer whose settings live outside ``tokenizer_config.json``.

    Returns:
        The tokenizer as :func:`_load_tokenizer` returns it, or ``None`` unless
        the checkpoint replaces ``tokenizer_config.json`` with a
        ``chat_template.jinja`` and an ``eos_token_id`` in ``config.json``.
    """

    vocabulary = model_path / "tokenizer.json"
    template = model_path / "chat_template.jinja"
    if (model_path / "tokenizer_config.json").exists() or not (
        vocabulary.exists() and template.exists()
    ):
        return None
    try:
        eos = json.loads((model_path / "config.json").read_text()).get("eos_token_id")
    except (OSError, ValueError, AttributeError):
        return None
    if not isinstance(eos, int):
        return None
    try:
        from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer.from_file(str(vocabulary))
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend,
            eos_token=backend.id_to_token(eos),
            chat_template=template.read_text(encoding="utf-8"),
            clean_up_tokenization_spaces=False,
        )
        wrapper = TokenizerWrapper(
            tokenizer, BPEStreamingDetokenizer, eos_token_ids=[eos]
        )
    except Exception as exc:
        raise _failure(
            "TOKENIZER_LOAD_FAILED",
            str(exc),
            "prompt_tokenizer_readiness",
            "malformed_checkpoint",
            str(model_path),
        ) from exc
    return wrapper, tokenizer, (eos,)


def _load_local_fast_tokenizer(
    model_path: Path,
) -> tuple[Any, Any, tuple[int, ...]] | None:
    """Load a local ``tokenizer.json`` without executing ``auto_map`` code.

    Checkpoints that publish ``auto_map`` in ``config.json`` can cause
    ``AutoTokenizer.from_pretrained`` to prompt interactively for remote-code
    execution. When ``tokenizer.json`` is present, constructing
    :class:`PreTrainedTokenizerFast` directly avoids remote code entirely.
    """

    config_path = model_path / "config.json"
    vocabulary = model_path / "tokenizer.json"
    if not config_path.exists() or not vocabulary.exists():
        return None
    try:
        raw_config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if "auto_map" not in raw_config:
        return None
    tok_cfg: dict[str, Any] = {}
    tok_cfg_path = model_path / "tokenizer_config.json"
    if tok_cfg_path.exists():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            tok_cfg = {}
    chat_template = tok_cfg.get("chat_template")
    template_path = model_path / "chat_template.jinja"
    if not chat_template and template_path.exists():
        chat_template = template_path.read_text(encoding="utf-8")
    try:
        from mlx_lm.tokenizer_utils import BPEStreamingDetokenizer, TokenizerWrapper
        from tokenizers import Tokenizer
        from transformers import PreTrainedTokenizerFast

        backend = Tokenizer.from_file(str(vocabulary))
        eos_set: list[int] = []
        raw_eos = raw_config.get("eos_token_id")
        if isinstance(raw_eos, int):
            eos_set.append(int(raw_eos))
        elif isinstance(raw_eos, list):
            for value in raw_eos:
                if isinstance(value, int) and int(value) not in eos_set:
                    eos_set.append(int(value))

        def _extract_token(value: Any) -> str | None:
            if isinstance(value, str):
                return value
            if isinstance(value, dict) and isinstance(value.get("content"), str):
                return value["content"]
            return None

        bos_token = _extract_token(tok_cfg.get("bos_token"))
        eos_token = _extract_token(tok_cfg.get("eos_token"))
        pad_token = _extract_token(tok_cfg.get("pad_token"))
        unk_token = _extract_token(tok_cfg.get("unk_token"))
        if eos_token is not None:
            eos_from_tok = backend.token_to_id(eos_token)
            if eos_from_tok is not None and int(eos_from_tok) not in eos_set:
                eos_set.append(int(eos_from_tok))
        elif eos_set:
            eos_token = backend.id_to_token(eos_set[0])
        if bos_token is None and isinstance(raw_config.get("bos_token_id"), int):
            bos_token = backend.id_to_token(int(raw_config["bos_token_id"]))
        init_kwargs: dict[str, Any] = {
            "tokenizer_object": backend,
            "clean_up_tokenization_spaces": bool(
                tok_cfg.get("clean_up_tokenization_spaces", False)
            ),
        }
        if bos_token is not None:
            init_kwargs["bos_token"] = bos_token
        if eos_token is not None:
            init_kwargs["eos_token"] = eos_token
        if pad_token is not None:
            init_kwargs["pad_token"] = pad_token
        if unk_token is not None:
            init_kwargs["unk_token"] = unk_token
        if isinstance(chat_template, str):
            init_kwargs["chat_template"] = chat_template
        tokenizer = PreTrainedTokenizerFast(**init_kwargs)
        wrapper = TokenizerWrapper(
            tokenizer,
            BPEStreamingDetokenizer,
            eos_token_ids=eos_set or None,
        )
    except Exception as exc:
        raise _failure(
            "TOKENIZER_LOAD_FAILED",
            str(exc),
            "prompt_tokenizer_readiness",
            "malformed_checkpoint",
            str(model_path),
        ) from exc
    return wrapper, tokenizer, tuple(eos_set)


def resolve_model_path(model: str) -> Path:
    """Resolve a local path or cached Hugging Face checkpoint."""

    path = Path(model)
    if path.is_file():
        return path if path.suffix.lower() == ".gguf" else path.parent
    if path.is_dir():
        return path
    try:
        from mlx_lm.utils import hf_repo_to_path

        return Path(hf_repo_to_path(model))
    except Exception as exc:
        cached = _resolve_cached_text_snapshot(model)
        if cached is not None:
            return cached
        raise _failure(
            "MODEL_RESOLUTION_FAILED",
            str(exc),
            "artifact_validation",
            "malformed_checkpoint",
            model,
        ) from exc


def _resolve_cached_text_snapshot(model: str) -> Path | None:
    try:
        from huggingface_hub import snapshot_download

        resolved = Path(
            snapshot_download(
                model,
                local_files_only=True,
                ignore_patterns=["model-vision.safetensors"],
            )
        )
    except Exception:
        return None
    if (resolved / "config.json").exists() or find_gguf_file(resolved) is not None:
        return resolved
    return None


def build_finalized_token_ids(
    model_path: Path,
    messages: list[dict[str, str]],
) -> list[int]:
    """Build runtime-equivalent finalized prompt tokens for diagnostics."""

    tokenizer, _, _ = _load_tokenizer(Path(model_path))
    values = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
    )
    return [int(value) for value in values]


def _failure(
    code: str,
    message: str,
    stage: str,
    category: str,
    detail: str,
) -> NativeBootstrapFailure:
    return NativeBootstrapFailure(
        ModelError(
            code=code,
            message=f"{message}. Start with --backend v1 to serve through mlx-lm.",
            at=int(time.time()),
            backend="native-mlx",
            stage=stage,
            category=category,
            detail=detail,
        )
    )
