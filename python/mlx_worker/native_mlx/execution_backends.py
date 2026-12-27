"""Compatible cache-and-attention backend construction for native MLX."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from ..native_backend_ids import (
    DEFAULT_NATIVE_EXECUTION_BACKEND,
    NATIVE_EXECUTION_BACKEND_IDS,
)
from .attention import (
    AttentionBackend,
    HybridPagedMetalAttentionBackend,
    PagedMetalAttentionBackend,
)
from .cache import (
    HybridPagedKVCacheBackend,
    KVCacheBackend,
    KVCacheGeometry,
    PagedKVCacheBackend,
)
from .diffusion_cache import (
    BlockDiffusionAttentionBackend,
    BlockDiffusionCacheBackend,
)
from .mla_attention import MlaPagedMetalAttentionBackend
from .mla_cache import MlaPagedKVCacheBackend
from .qwen4_attention import Qwen4PagedMetalAttentionBackend
from .qwen4_cache import Qwen4PagedKVCacheBackend
from .windowed_attention import WindowedMetalAttentionBackend
from .windowed_cache import WindowedPagedKVCacheBackend


@dataclass(frozen=True)
class NativeExecutionBackendBundle:
    """A validated cache and attention pairing selected at startup."""

    backend_id: str
    cache_backend: KVCacheBackend
    attention_backend: AttentionBackend

    def validate(self) -> None:
        """Reject incompatible cache and attention implementations."""

        capabilities = self.attention_backend.capabilities
        if capabilities.backend_id != self.backend_id:
            raise ValueError(
                "execution backend identifier does not match attention capabilities"
            )
        capabilities.validate_cache_backend(self.cache_backend)


ExecutionBackendFactory = Callable[
    [KVCacheGeometry, int, int, str], NativeExecutionBackendBundle
]


def _build_native_metal_paged_sdpa(
    geometry: KVCacheGeometry,
    page_size: int,
    cache_budget_bytes: int,
    cache_family: str = "kv",
) -> NativeExecutionBackendBundle:
    if cache_family == "windowed":
        return _build_windowed(geometry, page_size, cache_budget_bytes)
    if geometry.kv_bits != 16:
        raise ValueError(f"the {cache_family} KV cache stores 16-bit values only")
    if cache_family == "qwen4":
        return _build_qwen4(geometry, page_size, cache_budget_bytes)
    if cache_family == "mla":
        return _build_mla(geometry, page_size, cache_budget_bytes)
    if cache_family == "block_diffusion":
        return _build_block_diffusion(geometry, page_size, cache_budget_bytes)
    backend_type = (
        HybridPagedKVCacheBackend if cache_family == "hybrid" else PagedKVCacheBackend
    )
    attention_type = (
        HybridPagedMetalAttentionBackend
        if cache_family == "hybrid"
        else PagedMetalAttentionBackend
    )
    if cache_family not in {"kv", "hybrid"}:
        raise ValueError(f"unsupported native cache family {cache_family!r}")
    cache_backend = backend_type(
        num_layers=geometry.num_layers,
        num_kv_heads=geometry.num_kv_heads,
        head_dim=geometry.head_dim,
        page_size=page_size,
        budget_bytes=cache_budget_bytes,
        dtype=geometry.dtype,
        kv_layer_indices=geometry.kv_layer_indices,
    )
    bundle = NativeExecutionBackendBundle(
        backend_id=DEFAULT_NATIVE_EXECUTION_BACKEND,
        cache_backend=cache_backend,
        attention_backend=attention_type(),
    )
    bundle.validate()
    return bundle


def _build_windowed(
    geometry: KVCacheGeometry, page_size: int, cache_budget_bytes: int
) -> NativeExecutionBackendBundle:
    bundle = NativeExecutionBackendBundle(
        backend_id=DEFAULT_NATIVE_EXECUTION_BACKEND,
        cache_backend=WindowedPagedKVCacheBackend(
            num_layers=geometry.num_layers,
            num_kv_heads=geometry.num_kv_heads,
            head_dim=geometry.head_dim,
            page_size=page_size,
            budget_bytes=cache_budget_bytes,
            window_layers=frozenset(geometry.window_layer_indices),
            window_size=geometry.window_size,
            max_append_tokens=geometry.max_append_tokens,
            dtype=geometry.dtype,
            global_bits=geometry.kv_bits,
            max_window_requests=geometry.max_window_requests,
        ),
        attention_backend=WindowedMetalAttentionBackend(),
    )
    bundle.validate()
    return bundle


def _build_qwen4(
    geometry: KVCacheGeometry, page_size: int, cache_budget_bytes: int
) -> NativeExecutionBackendBundle:
    bundle = NativeExecutionBackendBundle(
        backend_id=DEFAULT_NATIVE_EXECUTION_BACKEND,
        cache_backend=Qwen4PagedKVCacheBackend(
            num_layers=geometry.num_layers,
            num_kv_heads=geometry.num_kv_heads,
            head_dim=geometry.head_dim,
            page_size=page_size,
            budget_bytes=cache_budget_bytes,
            dtype=geometry.dtype,
            kv_layer_indices=geometry.kv_layer_indices,
        ),
        attention_backend=Qwen4PagedMetalAttentionBackend(),
    )
    bundle.validate()
    return bundle


def _build_mla(
    geometry: KVCacheGeometry, page_size: int, cache_budget_bytes: int
) -> NativeExecutionBackendBundle:
    bundle = NativeExecutionBackendBundle(
        backend_id=DEFAULT_NATIVE_EXECUTION_BACKEND,
        cache_backend=MlaPagedKVCacheBackend(
            num_layers=geometry.num_layers,
            head_dim=geometry.head_dim,
            page_size=page_size,
            budget_bytes=cache_budget_bytes,
            dtype=geometry.dtype,
        ),
        attention_backend=MlaPagedMetalAttentionBackend(),
    )
    bundle.validate()
    return bundle


def _build_block_diffusion(
    geometry: KVCacheGeometry, page_size: int, cache_budget_bytes: int
) -> NativeExecutionBackendBundle:
    bundle = NativeExecutionBackendBundle(
        backend_id=DEFAULT_NATIVE_EXECUTION_BACKEND,
        cache_backend=BlockDiffusionCacheBackend(
            num_layers=geometry.num_layers,
            num_kv_heads=geometry.num_kv_heads,
            head_dim=geometry.head_dim,
            page_size=page_size,
            budget_bytes=cache_budget_bytes,
            dtype=geometry.dtype,
        ),
        attention_backend=BlockDiffusionAttentionBackend(),
    )
    bundle.validate()
    return bundle


_EXECUTION_BACKEND_FACTORIES: dict[str, ExecutionBackendFactory] = {
    DEFAULT_NATIVE_EXECUTION_BACKEND: _build_native_metal_paged_sdpa,
}

if frozenset(_EXECUTION_BACKEND_FACTORIES) != frozenset(
    NATIVE_EXECUTION_BACKEND_IDS
):  # pragma: no cover - import-time maintenance guard
    raise RuntimeError("native execution backend identifiers and factories disagree")


def available_native_execution_backends() -> tuple[str, ...]:
    """Return stable native execution backend identifiers."""

    return NATIVE_EXECUTION_BACKEND_IDS


def validate_native_execution_backend_id(backend_id: str) -> None:
    """Reject unknown backend identifiers without constructing MLX state."""

    if backend_id not in _EXECUTION_BACKEND_FACTORIES:
        choices = ", ".join(available_native_execution_backends())
        raise ValueError(
            f"unsupported native execution backend {backend_id!r}; expected one of: {choices}"
        )


def build_native_execution_backend(
    backend_id: str,
    geometry: KVCacheGeometry,
    *,
    page_size: int,
    cache_budget_bytes: int,
    cache_family: str = "kv",
) -> NativeExecutionBackendBundle:
    """Construct and validate one registered execution backend bundle."""

    validate_native_execution_backend_id(backend_id)
    factory = _EXECUTION_BACKEND_FACTORIES[backend_id]
    bundle = factory(geometry, page_size, cache_budget_bytes, cache_family)
    bundle.validate()
    return bundle
