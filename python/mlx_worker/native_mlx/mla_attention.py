"""Paged MLA attention backend over the single-buffer latent KV pool."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import mlx.core as mx

from ..native_backend_ids import DEFAULT_NATIVE_EXECUTION_BACKEND
from .attention import AttentionBackendCapabilities, _step_attention_mask
from .cache import BatchCacheReservation
from .interfaces import ForwardMode
from .mla_cache import MlaBatchReservation, MlaPagedKVCacheBackend

ExpandKvFn = Callable[[mx.array], tuple[mx.array, mx.array]]


@dataclass
class MlaPagedLayerAttentionContext:
    """Layer-local MLA latent append and attention dispatch."""

    reservation: MlaBatchReservation
    layer_index: int
    forward_mode: ForwardMode
    attention_backend: MlaPagedMetalAttentionBackend
    step_masks: dict[int | None, mx.array | str | None] = field(default_factory=dict)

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
        del queries, keys, values, scale, mask, window_size
        raise NotImplementedError(
            "MLA attention context requires append_and_attend_mla"
        )

    def append_and_attend_mla(
        self,
        q_nope: mx.array,
        q_pe: mx.array,
        kv_latent: mx.array,
        k_pe: mx.array,
        *,
        expand_kv: ExpandKvFn,
        w_uk: mx.array | None = None,
        w_uv: mx.array | None = None,
        scale: float,
        mask: str | None = None,
    ) -> mx.array:
        """Append ``[kv_latent || k_pe]`` to the latent pool and attend."""

        del w_uk, w_uv
        if mask not in (None, "causal"):
            raise ValueError("MLA paged attention received unsupported mask")
        batch_size, num_heads, seq_len, _ = (int(size) for size in q_nope.shape)
        kv_lora_rank = int(kv_latent.shape[-1])
        k_pe_squeezed = k_pe[:, 0, :, :]
        packed_latent = mx.concatenate([kv_latent, k_pe_squeezed], axis=-1)
        if packed_latent.dtype != self.reservation.backend.dtype:
            packed_latent = packed_latent.astype(self.reservation.backend.dtype)
        latent_cache = self.reservation.stage_layer_latent(
            self.layer_index, packed_latent
        )
        started = time.perf_counter()
        if self.reservation.cache_lengths == (0,):
            full_latent = kv_latent
            full_k_pe = k_pe
        else:
            dense_latent = self.reservation.gather_dense_latent(latent_cache)
            full_latent = dense_latent[..., :kv_lora_rank]
            full_k_pe = dense_latent[..., kv_lora_rank:][:, None, :, :]

        k_nope, values = expand_kv(full_latent)
        total_len = int(full_k_pe.shape[2])
        k_pe_expanded = mx.broadcast_to(
            full_k_pe,
            (batch_size, num_heads, total_len, int(full_k_pe.shape[-1])),
        )
        queries = mx.concatenate([q_nope, q_pe], axis=-1)
        keys = mx.concatenate([k_nope, k_pe_expanded], axis=-1)
        if None not in self.step_masks:
            self.step_masks[None] = _step_attention_mask(
                self.reservation.cache_lengths,
                self.reservation.token_lengths,
                seq_len,
                total_len,
                window_size=None,
            )
        output = mx.fast.scaled_dot_product_attention(
            queries,
            keys,
            values,
            scale=scale,
            mask=self.step_masks[None],
        )
        self.attention_backend.record_attention(
            self.forward_mode.value,
            max(0, int((time.perf_counter() - started) * 1000)),
        )
        return output


@dataclass
class MlaPagedMetalAttentionBackend:
    """MLA paged attention backend paired with ``MlaPagedKVCacheBackend``."""

    capabilities: ClassVar[AttentionBackendCapabilities] = AttentionBackendCapabilities(
        backend_id=DEFAULT_NATIVE_EXECUTION_BACKEND,
        cache_backend_types=(MlaPagedKVCacheBackend,),
        reservation_types=(MlaBatchReservation,),
        supported_masks=frozenset(("causal", None)),
        supported_forward_modes=frozenset(ForwardMode),
        requires_metal=True,
        consumes_page_tables_directly=True,
    )
    _attention_time_ms: int = field(default=0, init=False)
    _dispatch_counts: dict[str, int] = field(
        default_factory=lambda: {"prefill": 0, "decode": 0, "mixed": 0},
        init=False,
    )

    def contexts(
        self,
        reservation: BatchCacheReservation,
        forward_mode: ForwardMode,
    ) -> tuple[MlaPagedLayerAttentionContext, ...]:
        self.capabilities.validate_context(reservation, forward_mode)
        assert isinstance(reservation, MlaBatchReservation)
        step_masks: dict[int | None, mx.array | str | None] = {}
        return tuple(
            MlaPagedLayerAttentionContext(
                reservation=reservation,
                layer_index=index,
                forward_mode=forward_mode,
                attention_backend=self,
                step_masks=step_masks,
            )
            for index in range(reservation.backend.num_layers)
        )

    def record_attention(self, forward_mode: str, elapsed_ms: int) -> None:
        self._attention_time_ms += elapsed_ms
        self._dispatch_counts[forward_mode] = (
            self._dispatch_counts.get(forward_mode, 0) + 1
        )

    def add_metrics(self, metrics: dict[str, Any]) -> None:
        metrics["attention_backend"] = self.capabilities.backend_id
        metrics["attention_time_ms"] = self._attention_time_ms
        metrics["attention_dispatch_counts"] = dict(self._dispatch_counts)


__all__ = [
    "MlaPagedLayerAttentionContext",
    "MlaPagedMetalAttentionBackend",
]
