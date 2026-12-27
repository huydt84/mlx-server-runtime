"""Paged MLA attention backend over the single-buffer latent KV pool."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import mlx.core as mx

from ..native_backend_ids import DEFAULT_NATIVE_EXECUTION_BACKEND
from .attention import AttentionBackendCapabilities, _step_attention_mask
from .cache import BatchCacheReservation
from .flash_mla_prefill import (
    flash_mla_sliced_prefill_attention,
    mla_prefill_k_slice_from_env,
    supports_flash_mla_prefill,
)
from .interfaces import ForwardMode
from .mla_cache import MlaBatchReservation, MlaPagedKVCacheBackend
from .paged_mla_decode import heads_per_group, paged_mla_decode_attention

ExpandKvFn = Callable[[mx.array], tuple[mx.array, mx.array]]

DEFAULT_MLA_ABSORB_CROSSOVER = 128


def _mla_absorb_crossover_from_env() -> int:
    raw = os.environ.get("MLX_RUNTIME_MLA_ABSORB_CROSSOVER")
    if raw is None or not raw.strip():
        return DEFAULT_MLA_ABSORB_CROSSOVER
    return max(0, int(raw.strip()))


def _should_use_absorbed(
    *,
    seq_len: int,
    cache_len: int,
    has_absorbed_weights: bool,
    crossover: int,
) -> bool:
    if not has_absorbed_weights or crossover <= 0:
        return False
    if seq_len >= crossover:
        return False
    return cache_len > 0 or seq_len == 1


@dataclass
class MlaPagedLayerAttentionContext:
    """Layer-local MLA latent append and dual-path absorbed/unabsorbed dispatch."""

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
        max_cache_len = max(self.reservation.cache_lengths)
        use_absorbed = _should_use_absorbed(
            seq_len=seq_len,
            cache_len=max_cache_len,
            has_absorbed_weights=(w_uk is not None and w_uv is not None),
            crossover=self.attention_backend.absorb_crossover,
        )

        if use_absorbed and self._reads_pool_directly(q_nope, kv_lora_rank):
            assert w_uk is not None and w_uv is not None
            output = self._attend_paged_latents(
                latent_cache, q_nope, q_pe, w_uk, w_uv, scale=scale
            )
            self._record(started)
            return output

        if self.reservation.cache_lengths == (0,):
            dense_latent = packed_latent
        else:
            dense_latent = self.reservation.gather_dense_latent(latent_cache)

        if use_absorbed:
            assert w_uk is not None and w_uv is not None
            if None not in self.step_masks:
                self.step_masks[None] = _step_attention_mask(
                    self.reservation.cache_lengths,
                    self.reservation.token_lengths,
                    seq_len,
                    int(dense_latent.shape[1]),
                    window_size=None,
                )
            q_absorbed = mx.matmul(q_nope, w_uk[None, :, :, :])
            q_full = mx.concatenate([q_absorbed, q_pe], axis=-1)
            k_full = dense_latent[:, None, :, :]
            v_latent = dense_latent[:, None, :, :kv_lora_rank]
            attn_latent = mx.fast.scaled_dot_product_attention(
                q_full,
                k_full,
                v_latent,
                scale=scale,
                mask=self.step_masks[None],
            )
            output = mx.matmul(attn_latent, w_uv[None, :, :, :])
        elif self._uses_flash_prefill(q_nope, q_pe, dense_latent, w_uv):
            output = flash_mla_sliced_prefill_attention(
                q_nope,
                q_pe,
                dense_latent,
                kv_lora_rank=kv_lora_rank,
                expand_kv=expand_kv,
                w_uk=w_uk,
                w_uv=w_uv,
                cache_lengths=self.reservation.cache_lengths,
                total_lengths=self.reservation.total_lengths,
                scale=scale,
                causal=(mask == "causal"),
                k_slice=self.attention_backend.prefill_k_slice,
            )
        else:
            if None not in self.step_masks:
                self.step_masks[None] = _step_attention_mask(
                    self.reservation.cache_lengths,
                    self.reservation.token_lengths,
                    seq_len,
                    int(dense_latent.shape[1]),
                    window_size=None,
                )
            full_latent = dense_latent[..., :kv_lora_rank]
            full_k_pe = dense_latent[..., kv_lora_rank:][:, None, :, :]
            k_nope, values = expand_kv(full_latent)
            k_pe_expanded = mx.broadcast_to(
                full_k_pe,
                (
                    batch_size,
                    num_heads,
                    int(full_k_pe.shape[2]),
                    int(full_k_pe.shape[-1]),
                ),
            )
            queries = mx.concatenate([q_nope, q_pe], axis=-1)
            keys = mx.concatenate([k_nope, k_pe_expanded], axis=-1)
            output = mx.fast.scaled_dot_product_attention(
                queries,
                keys,
                values,
                scale=scale,
                mask=self.step_masks[None],
            )
        self._record(started)
        return output

    def _uses_flash_prefill(
        self,
        q_nope: mx.array,
        q_pe: mx.array,
        dense_latent: mx.array,
        w_uv: mx.array | None,
    ) -> bool:
        if dense_latent.dtype != q_nope.dtype or q_pe.dtype != q_nope.dtype:
            return False
        nope_dim = int(q_nope.shape[-1])
        rope_dim = int(q_pe.shape[-1])
        val_dim = int(w_uv.shape[-1]) if w_uv is not None else nope_dim
        return supports_flash_mla_prefill(nope_dim, rope_dim, val_dim, q_nope.dtype)

    def _reads_pool_directly(self, q_nope: mx.array, value_dim: int) -> bool:
        _, num_heads, seq_len, _ = (int(size) for size in q_nope.shape)
        backend = self.reservation.backend
        return (
            seq_len == 1
            and mx.metal.is_available()
            and backend.dtype in (mx.float16, mx.bfloat16)
            and heads_per_group(num_heads, backend.head_dim, value_dim) > 0
        )

    def _attend_paged_latents(
        self,
        latent_cache: mx.array,
        q_nope: mx.array,
        q_pe: mx.array,
        w_uk: mx.array,
        w_uv: mx.array,
        *,
        scale: float,
    ) -> mx.array:
        block_tables, lengths = self.reservation.page_table_inputs()
        attended = paged_mla_decode_attention(
            mx.concatenate([mx.matmul(q_nope, w_uk[None]), q_pe], axis=-1),
            latent_cache,
            block_tables,
            lengths,
            value_dim=int(w_uv.shape[1]),
            max_length=self.reservation.max_total_length,
            scale=scale,
        )
        return mx.matmul(attended, w_uv[None])

    def _record(self, started: float) -> None:
        self.attention_backend.record_attention(
            self.forward_mode.value,
            max(0, int((time.perf_counter() - started) * 1000)),
        )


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
    absorb_crossover: int = field(default_factory=_mla_absorb_crossover_from_env)
    prefill_k_slice: int = field(default_factory=mla_prefill_k_slice_from_env)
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
