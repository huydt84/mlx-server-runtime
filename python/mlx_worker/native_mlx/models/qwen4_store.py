"""Direct safetensors SSD store and budget-aware residency for Qwen4-MoE."""

from __future__ import annotations

import fcntl
import json
import os
import re
import struct
import sys
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx import nn

from ..activations import swiglu
from ..mapping import (
    WeightArtifactValidationError,
    WeightIndex,
    WeightMappingPlan,
)
from ..memory import recommended_working_set_bytes

_SAFETENSORS_DTYPES: dict[str, tuple[Any, int]] = {
    "BOOL": (mx.bool_, 1),
    "U8": (mx.uint8, 1),
    "I8": (mx.int8, 1),
    "U16": (mx.uint16, 2),
    "I16": (mx.int16, 2),
    "F16": (mx.float16, 2),
    "BF16": (mx.bfloat16, 2),
    "U32": (mx.uint32, 4),
    "I32": (mx.int32, 4),
    "F32": (mx.float32, 4),
    "U64": (mx.uint64, 8),
    "I64": (mx.int64, 8),
}

_IGNORED_PREFIXES = ("vision_tower.", "model.visual.", "visual.", "mtp.", "model.mtp.")
_MOE_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.mlp\.switch_mlp\.")
_NGRAM_RE = re.compile(
    r"^model\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(\d+)\."
)
_ENGRAM_AUTO_OFFLOAD_THRESHOLD_BYTES = 256 * 1024 * 1024
_DEFAULT_GPU_WEIGHT_FRACTION = 0.82
_DEFAULT_OFFLOADED_MOE_CACHE_EXPERTS = 64
_DEFAULT_IO_WORKERS = 8
_MACOS_F_NOCACHE = 48
STORE_WEIGHT_KEY = "__qwen4_store__"


@dataclass(frozen=True)
class TensorSliceSpec:
    """Byte layout of one tensor inside a safetensors shard."""

    source_file: str
    data_offset: int
    nbytes: int
    dtype: Any
    itemsize: int
    shape: tuple[int, ...]

    @property
    def row_bytes(self) -> int:
        if not self.shape or self.shape[0] <= 0:
            return self.nbytes
        return self.nbytes // self.shape[0]

    @property
    def row_shape(self) -> tuple[int, ...]:
        return self.shape[1:]


@dataclass(frozen=True)
class QuantSpec:
    """Quantization parameters for one linear or embedding projection."""

    group_size: int
    bits: int
    mode: str = "affine"


@dataclass(frozen=True)
class Qwen4ResidencyPlan:
    """Residency decision for Qwen4 embeddings, Engram tables, and MoE layers."""

    offload_engram: bool
    offload_embed: bool
    offloaded_moe_layers: frozenset[int]
    moe_cache_experts: int
    cache_reserve_bytes: int
    wired_limit_bytes: int | None = None


@dataclass
class _ExpertWeights:
    """Quantized or dense weight tensors for one MoE expert."""

    gate_weight: mx.array
    gate_scales: mx.array | None
    gate_biases: mx.array | None
    up_weight: mx.array
    up_scales: mx.array | None
    up_biases: mx.array | None
    down_weight: mx.array
    down_scales: mx.array | None
    down_biases: mx.array | None


class SafetensorsTensorStore:
    """Read-only safetensors store serving rows via GIL-releasing parallel pread."""

    def __init__(
        self,
        model_path: Path,
        source_files: tuple[str, ...],
        *,
        residency: Qwen4ResidencyPlan,
        io_workers: int = _DEFAULT_IO_WORKERS,
    ) -> None:
        self.model_path = model_path
        self.residency = residency
        self.nbytes = residency.cache_reserve_bytes
        self._fds: dict[str, int] = {}
        self._nocache_fds: dict[str, int] = {}
        self._specs: dict[str, TensorSliceSpec] = {}
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, io_workers),
            thread_name_prefix="qwen4-ssd",
        )
        self._load_headers(source_files)

    def _load_headers(self, source_files: tuple[str, ...]) -> None:
        for source_file in source_files:
            path = self.model_path / source_file
            header, data_base = read_safetensors_header(path)
            for name, meta in header.items():
                if name == "__metadata__" or not isinstance(meta, dict):
                    continue
                dtype_info = _SAFETENSORS_DTYPES.get(str(meta.get("dtype")))
                if dtype_info is None:
                    continue
                offsets = meta.get("data_offsets")
                shape = meta.get("shape")
                if not isinstance(offsets, list) or len(offsets) != 2:
                    continue
                if not isinstance(shape, list):
                    continue
                start, end = int(offsets[0]), int(offsets[1])
                dtype, itemsize = dtype_info
                self._specs[name] = TensorSliceSpec(
                    source_file=source_file,
                    data_offset=data_base + start,
                    nbytes=end - start,
                    dtype=dtype,
                    itemsize=itemsize,
                    shape=tuple(int(dim) for dim in shape),
                )

    def has_tensor(self, name: str) -> bool:
        """Return whether the safetensors store indexes ``name``."""

        return name in self._specs

    def spec(self, name: str) -> TensorSliceSpec:
        """Return the byte-offset specification for ``name``."""

        return self._specs[name]

    def _fd(self, source_file: str, *, bypass_cache: bool) -> int:
        table = self._nocache_fds if bypass_cache else self._fds
        fd = table.get(source_file)
        if fd is None:
            fd = os.open(self.model_path / source_file, os.O_RDONLY)
            if bypass_cache and sys.platform == "darwin":
                with suppress(OSError):
                    fcntl.fcntl(fd, _MACOS_F_NOCACHE, 1)
            table[source_file] = fd
        return fd

    def pread_rows_bytes(
        self,
        name: str,
        row_indices: list[int],
        *,
        bypass_cache: bool = False,
    ) -> bytes:
        """Read selected leading-axis rows as one contiguous raw byte buffer."""

        spec = self._specs[name]
        fd = self._fd(spec.source_file, bypass_cache=bypass_cache)
        row_bytes = spec.row_bytes
        base = spec.data_offset
        if len(row_indices) == 1:
            return os.pread(fd, row_bytes, base + row_indices[0] * row_bytes)
        buf = bytearray(len(row_indices) * row_bytes)
        dst = memoryview(buf)
        for index, row in enumerate(row_indices):
            start = index * row_bytes
            dst[start : start + row_bytes] = os.pread(
                fd, row_bytes, base + row * row_bytes
            )
        return bytes(buf)

    def bytes_to_array(self, name: str, raw: bytes, row_count: int) -> mx.array:
        """Convert raw bytes read for ``name`` into an MLX array."""

        spec = self._specs[name]
        return (
            mx.array(memoryview(raw), dtype=mx.uint8)
            .view(spec.dtype)
            .reshape((row_count, *spec.row_shape))
        )

    def read_quantized_rows_raw(
        self,
        prefix: str,
        row_indices: list[int],
        *,
        bypass_cache: bool = False,
    ) -> tuple[bytes, bytes | None, bytes | None]:
        """Read raw bytes for weight, scales, and biases rows of a tensor prefix."""

        w_bytes = self.pread_rows_bytes(
            f"{prefix}.weight",
            row_indices,
            bypass_cache=bypass_cache,
        )
        s_name = f"{prefix}.scales"
        b_name = f"{prefix}.biases"
        s_bytes = (
            self.pread_rows_bytes(s_name, row_indices, bypass_cache=bypass_cache)
            if s_name in self._specs
            else None
        )
        b_bytes = (
            self.pread_rows_bytes(b_name, row_indices, bypass_cache=bypass_cache)
            if b_name in self._specs
            else None
        )
        return w_bytes, s_bytes, b_bytes

    def submit_ngram_reads(
        self,
        prefixes: tuple[str, ...],
        unique_rows_per_head: list[list[int]],
    ) -> Future[list[tuple[bytes, bytes | None, bytes | None]]]:
        """Dispatch parallel F_NOCACHE SSD reads for all n-gram embedding heads."""

        def _read_all() -> list[tuple[bytes, bytes | None, bytes | None]]:
            if len(prefixes) <= 1:
                return [
                    self.read_quantized_rows_raw(prefix, rows, bypass_cache=True)
                    for prefix, rows in zip(prefixes, unique_rows_per_head, strict=True)
                ]
            futures = [
                self._executor.submit(
                    self.read_quantized_rows_raw,
                    prefix,
                    rows,
                    bypass_cache=True,
                )
                for prefix, rows in zip(prefixes, unique_rows_per_head, strict=True)
            ]
            return [future.result() for future in futures]

        return self._executor.submit(_read_all)

    def submit_experts_raw(
        self,
        layer_prefix: str,
        expert_ids: list[int],
    ) -> Future[
        list[
            tuple[
                int,
                tuple[bytes, bytes | None, bytes | None],
                tuple[bytes, bytes | None, bytes | None],
                tuple[bytes, bytes | None, bytes | None],
            ]
        ]
    ]:
        """Dispatch parallel GIL-releasing pread calls for missed MoE experts."""

        gate_prefix = f"{layer_prefix}.gate_proj"
        up_prefix = f"{layer_prefix}.up_proj"
        down_prefix = f"{layer_prefix}.down_proj"

        def _read_one(
            eid: int,
        ) -> tuple[
            int,
            tuple[bytes, bytes | None, bytes | None],
            tuple[bytes, bytes | None, bytes | None],
            tuple[bytes, bytes | None, bytes | None],
        ]:
            return (
                eid,
                self.read_quantized_rows_raw(gate_prefix, [eid]),
                self.read_quantized_rows_raw(up_prefix, [eid]),
                self.read_quantized_rows_raw(down_prefix, [eid]),
            )

        def _read_all() -> list[
            tuple[
                int,
                tuple[bytes, bytes | None, bytes | None],
                tuple[bytes, bytes | None, bytes | None],
                tuple[bytes, bytes | None, bytes | None],
            ]
        ]:
            if len(expert_ids) == 1:
                return [_read_one(expert_ids[0])]
            futures = [self._executor.submit(_read_one, eid) for eid in expert_ids]
            return [future.result() for future in futures]

        return self._executor.submit(_read_all)

    def finish_experts_raw(
        self,
        layer_prefix: str,
        future: Future[
            list[
                tuple[
                    int,
                    tuple[bytes, bytes | None, bytes | None],
                    tuple[bytes, bytes | None, bytes | None],
                    tuple[bytes, bytes | None, bytes | None],
                ]
            ]
        ],
    ) -> dict[int, _ExpertWeights]:
        """Wait for prefetched raw expert bytes and build main-thread MLX arrays."""

        gate_prefix = f"{layer_prefix}.gate_proj"
        up_prefix = f"{layer_prefix}.up_proj"
        down_prefix = f"{layer_prefix}.down_proj"
        loaded: dict[int, _ExpertWeights] = {}
        for eid, gate_raw, up_raw, down_raw in future.result():
            gw, gs, gb = _raw_triplet_to_arrays(self, gate_prefix, gate_raw)
            uw, us, ub = _raw_triplet_to_arrays(self, up_prefix, up_raw)
            dw, ds, db = _raw_triplet_to_arrays(self, down_prefix, down_raw)
            loaded[eid] = _ExpertWeights(
                gate_weight=gw,
                gate_scales=gs,
                gate_biases=gb,
                up_weight=uw,
                up_scales=us,
                up_biases=ub,
                down_weight=dw,
                down_scales=ds,
                down_biases=db,
            )
        return loaded

    def read_experts_parallel(
        self,
        layer_prefix: str,
        expert_ids: list[int],
    ) -> dict[int, _ExpertWeights]:
        """Read MoE experts in parallel via GIL-releasing pread, converting on main thread."""

        return self.finish_experts_raw(
            layer_prefix,
            self.submit_experts_raw(layer_prefix, expert_ids),
        )

    def read_experts_batched_pread(
        self,
        layer_prefix: str,
        expert_ids: list[int],
    ) -> _ExpertWeights:
        """Read a batch of experts via parallel pread directly into stacked MLX arrays."""

        gate_prefix = f"{layer_prefix}.gate_proj"
        up_prefix = f"{layer_prefix}.up_proj"
        down_prefix = f"{layer_prefix}.down_proj"
        names = [
            f"{gate_prefix}.weight",
            f"{gate_prefix}.scales",
            f"{gate_prefix}.biases",
            f"{up_prefix}.weight",
            f"{up_prefix}.scales",
            f"{up_prefix}.biases",
            f"{down_prefix}.weight",
            f"{down_prefix}.scales",
            f"{down_prefix}.biases",
        ]
        futures: list[Future[bytes] | None] = [
            (
                self._executor.submit(self.pread_rows_bytes, name, expert_ids)
                if name in self._specs
                else None
            )
            for name in names
        ]
        count = len(expert_ids)
        results: list[mx.array | None] = [
            (
                self.bytes_to_array(name, future.result(), count)
                if future is not None
                else None
            )
            for name, future in zip(names, futures, strict=True)
        ]
        assert results[0] is not None
        assert results[3] is not None
        assert results[6] is not None
        return _ExpertWeights(
            gate_weight=results[0],
            gate_scales=results[1],
            gate_biases=results[2],
            up_weight=results[3],
            up_scales=results[4],
            up_biases=results[5],
            down_weight=results[6],
            down_scales=results[7],
            down_biases=results[8],
        )

    def close(self) -> None:
        """Close open file descriptors and I/O worker threads."""

        self._executor.shutdown(wait=False)
        for fd in (*self._fds.values(), *self._nocache_fds.values()):
            with suppress(OSError):
                os.close(fd)
        self._fds.clear()
        self._nocache_fds.clear()

    def __del__(self) -> None:
        self.close()


def _raw_triplet_to_arrays(
    store: SafetensorsTensorStore,
    prefix: str,
    triplet: tuple[bytes, bytes | None, bytes | None],
) -> tuple[mx.array, mx.array | None, mx.array | None]:
    w_raw, s_raw, b_raw = triplet
    w = store.bytes_to_array(f"{prefix}.weight", w_raw, 1)[0]
    s = (
        store.bytes_to_array(f"{prefix}.scales", s_raw, 1)[0]
        if s_raw is not None
        else None
    )
    b = (
        store.bytes_to_array(f"{prefix}.biases", b_raw, 1)[0]
        if b_raw is not None
        else None
    )
    return w, s, b


class OffloadedEmbedding(nn.Module):
    """Embedding layer that reads only requested rows from SafetensorsTensorStore."""

    def __init__(
        self,
        store: SafetensorsTensorStore,
        prefix: str,
        quant: QuantSpec | None,
        *,
        bypass_cache: bool = False,
    ) -> None:
        super().__init__()
        self._store = store
        self._prefix = prefix
        self._quant = quant
        self._bypass_cache = bypass_cache

    def __call__(self, indices: mx.array) -> mx.array:
        mx.eval(indices)
        flat = indices.reshape(-1).tolist()
        unique, inverse = _deduplicate_indices(flat)
        raw = self._store.read_quantized_rows_raw(
            self._prefix,
            unique,
            bypass_cache=self._bypass_cache,
        )
        rows = self.dequantize_raw(raw, len(unique))
        if len(unique) == len(flat) and inverse == list(range(len(flat))):
            return rows.reshape(*indices.shape, -1)
        inv = mx.array(inverse, dtype=mx.int32)
        return mx.take(rows, inv, axis=0).reshape(*indices.shape, -1)

    def dequantize_raw(
        self,
        raw: tuple[bytes, bytes | None, bytes | None],
        row_count: int,
    ) -> mx.array:
        """Decode raw safetensors bytes for ``row_count`` rows on Metal."""

        w_raw, s_raw, b_raw = raw
        w = self._store.bytes_to_array(f"{self._prefix}.weight", w_raw, row_count)
        if self._quant is None or s_raw is None:
            return w
        s = self._store.bytes_to_array(f"{self._prefix}.scales", s_raw, row_count)
        b = (
            self._store.bytes_to_array(f"{self._prefix}.biases", b_raw, row_count)
            if b_raw is not None
            else None
        )
        return mx.dequantize(
            w,
            s,
            b,
            group_size=self._quant.group_size,
            bits=self._quant.bits,
            mode=self._quant.mode,
        )


class OffloadedSwitchGLU(nn.Module):
    """MoE SwitchGLU backed by parallel pread with direct decode qmm and GPU LRU cache."""

    def __init__(
        self,
        store: SafetensorsTensorStore,
        layer_prefix: str,
        *,
        gate_quant: QuantSpec | None,
        up_quant: QuantSpec | None,
        down_quant: QuantSpec | None,
        cache_capacity: int = 0,
    ) -> None:
        super().__init__()
        self._store = store
        self._layer_prefix = layer_prefix
        self._gate_quant = gate_quant
        self._up_quant = up_quant
        self._down_quant = down_quant
        self._cache_capacity = max(0, int(cache_capacity))
        self._cache: OrderedDict[int, _ExpertWeights] = OrderedDict()

    def __call__(self, x: mx.array, indices: mx.array) -> mx.array:
        mx.eval(indices)
        flat = indices.reshape(-1).tolist()
        unique, inverse = _deduplicate_indices(flat)

        is_single_token = (
            int(x.shape[0]) == 1
            and int(x.shape[1]) == 1
            and len(unique) == len(flat)
            and inverse == list(range(len(flat)))
        )
        if is_single_token and self._cache_capacity > 0:
            return self._forward_single_token_overlapped(x, unique)

        if self._cache_capacity == 0:
            batched = self._store.read_experts_batched_pread(self._layer_prefix, unique)
        else:
            experts = self._fetch_experts(unique)
            batched = _stack_experts(experts)

        local_indices = mx.array(inverse, dtype=mx.uint32).reshape(indices.shape)
        x_exp = mx.expand_dims(x, (-2, -3))
        do_sort = local_indices.size >= 64
        selected = local_indices
        inv_sort = None
        if do_sort:
            x_exp, selected, inv_sort = _gather_sort(x_exp, local_indices)

        gate = _switch_project(
            x_exp,
            batched.gate_weight,
            batched.gate_scales,
            batched.gate_biases,
            selected,
            self._gate_quant,
            sorted_indices=do_sort,
        )
        up = _switch_project(
            x_exp,
            batched.up_weight,
            batched.up_scales,
            batched.up_biases,
            selected,
            self._up_quant,
            sorted_indices=do_sort,
        )
        output = _switch_project(
            swiglu(gate, up),
            batched.down_weight,
            batched.down_scales,
            batched.down_biases,
            selected,
            self._down_quant,
            sorted_indices=do_sort,
        )
        if do_sort:
            assert inv_sort is not None
            output = _scatter_unsort(output, inv_sort, local_indices.shape)
        return output.squeeze(-2)

    def _forward_single_token_overlapped(
        self,
        x: mx.array,
        expert_ids: list[int],
    ) -> mx.array:
        hits: list[tuple[int, _ExpertWeights]] = []
        misses: list[tuple[int, int]] = []
        for pos, eid in enumerate(expert_ids):
            cached = self._cache.get(eid)
            if cached is not None:
                hits.append((pos, cached))
            else:
                misses.append((pos, eid))

        miss_future = (
            self._store.submit_experts_raw(
                self._layer_prefix,
                [eid for _, eid in misses],
            )
            if misses
            else None
        )

        x2 = x.reshape(1, -1)
        outputs: list[mx.array | None] = [None] * len(expert_ids)
        hit_arrays: list[mx.array] = []
        for pos, expert in hits:
            out = self._run_single_expert(x2, expert)
            outputs[pos] = out
            hit_arrays.append(out)
        if hit_arrays and miss_future is not None:
            mx.async_eval(*hit_arrays)

        if miss_future is not None:
            loaded = self._store.finish_experts_raw(self._layer_prefix, miss_future)
            for pos, eid in misses:
                expert = loaded[eid]
                self._cache[eid] = expert
                outputs[pos] = self._run_single_expert(x2, expert)

        for eid in expert_ids:
            self._cache.move_to_end(eid)
        while len(self._cache) > self._cache_capacity:
            self._cache.popitem(last=False)

        resolved = [item for item in outputs if item is not None]
        return mx.stack(resolved, axis=1).reshape(1, 1, len(expert_ids), -1)

    def _run_single_expert(self, x2: mx.array, expert: _ExpertWeights) -> mx.array:
        gate = _single_project(
            x2,
            expert.gate_weight,
            expert.gate_scales,
            expert.gate_biases,
            self._gate_quant,
        )
        up = _single_project(
            x2,
            expert.up_weight,
            expert.up_scales,
            expert.up_biases,
            self._up_quant,
        )
        return _single_project(
            swiglu(gate, up),
            expert.down_weight,
            expert.down_scales,
            expert.down_biases,
            self._down_quant,
        )

    def _fetch_experts(self, expert_ids: list[int]) -> list[_ExpertWeights]:
        missed = [eid for eid in expert_ids if eid not in self._cache]
        loaded = (
            self._store.read_experts_parallel(self._layer_prefix, missed)
            if missed
            else {}
        )
        result: list[_ExpertWeights] = []
        for eid in expert_ids:
            weights = self._cache.get(eid)
            if weights is None:
                weights = loaded[eid]
                self._cache[eid] = weights
            self._cache.move_to_end(eid)
            result.append(weights)
        while len(self._cache) > self._cache_capacity:
            self._cache.popitem(last=False)
        return result


def _single_project(
    x: mx.array,
    weight: mx.array,
    scales: mx.array | None,
    biases: mx.array | None,
    quant: QuantSpec | None,
) -> mx.array:
    if quant is not None and scales is not None:
        return mx.quantized_matmul(
            x,
            weight,
            scales,
            biases,
            transpose=True,
            group_size=quant.group_size,
            bits=quant.bits,
            mode=quant.mode,
        )
    return x @ weight.T


def _switch_project(
    x: mx.array,
    weight: mx.array,
    scales: mx.array | None,
    biases: mx.array | None,
    indices: mx.array,
    quant: QuantSpec | None,
    *,
    sorted_indices: bool,
) -> mx.array:
    if quant is not None and scales is not None:
        return mx.gather_qmm(
            x,
            weight,
            scales,
            biases,
            rhs_indices=indices,
            transpose=True,
            group_size=quant.group_size,
            bits=quant.bits,
            mode=quant.mode,
            sorted_indices=sorted_indices,
        )
    return mx.gather_mm(
        x,
        weight.swapaxes(-1, -2),
        rhs_indices=indices,
        sorted_indices=sorted_indices,
    )


def _stack_experts(experts: list[_ExpertWeights]) -> _ExpertWeights:
    return _ExpertWeights(
        gate_weight=mx.stack([e.gate_weight for e in experts], axis=0),
        gate_scales=(
            mx.stack([e.gate_scales for e in experts], axis=0)
            if experts[0].gate_scales is not None
            else None
        ),
        gate_biases=(
            mx.stack([e.gate_biases for e in experts], axis=0)
            if experts[0].gate_biases is not None
            else None
        ),
        up_weight=mx.stack([e.up_weight for e in experts], axis=0),
        up_scales=(
            mx.stack([e.up_scales for e in experts], axis=0)
            if experts[0].up_scales is not None
            else None
        ),
        up_biases=(
            mx.stack([e.up_biases for e in experts], axis=0)
            if experts[0].up_biases is not None
            else None
        ),
        down_weight=mx.stack([e.down_weight for e in experts], axis=0),
        down_scales=(
            mx.stack([e.down_scales for e in experts], axis=0)
            if experts[0].down_scales is not None
            else None
        ),
        down_biases=(
            mx.stack([e.down_biases for e in experts], axis=0)
            if experts[0].down_biases is not None
            else None
        ),
    )


def _gather_sort(x: mx.array, indices: mx.array) -> tuple[mx.array, mx.array, mx.array]:
    *_, m = indices.shape
    indices = indices.flatten()
    order = mx.argsort(indices)
    inv_order = mx.argsort(order)
    return x.flatten(0, -3)[order // m], indices[order], inv_order


def _scatter_unsort(
    x: mx.array, inv_order: mx.array, shape: tuple[int, ...]
) -> mx.array:
    x = x[inv_order]
    return mx.unflatten(x, 0, shape)


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    """Read only the JSON header of a safetensors file without mapping tensor data."""

    try:
        with path.open("rb") as handle:
            (header_size,) = struct.unpack("<Q", handle.read(8))
            if header_size <= 0 or header_size > path.stat().st_size:
                raise ValueError("invalid safetensors header size")
            header = json.loads(handle.read(header_size))
    except (OSError, ValueError, struct.error, json.JSONDecodeError) as exc:
        raise WeightArtifactValidationError(
            f"could not read {path.name} header: {exc}"
        ) from exc
    if not isinstance(header, dict):
        raise WeightArtifactValidationError(f"{path.name} header is not a JSON object")
    return header, 8 + header_size


def load_qwen4_weight_index(model_path: Path) -> WeightIndex:
    """Index Qwen4 text safetensors without requiring vision or MTP shards."""

    index_path = model_path / "model.safetensors.index.json"
    if not index_path.exists():
        single = model_path / "model.safetensors"
        if single.exists():
            header, _ = read_safetensors_header(single)
            names = [
                str(name)
                for name in header
                if name != "__metadata__" and not name.startswith(_IGNORED_PREFIXES)
            ]
            if not names:
                raise WeightArtifactValidationError(
                    f"{single.name} has no text tensors"
                )
            return WeightIndex(
                model_path=model_path,
                weight_map=dict.fromkeys(names, single.name),
                source_files=(single.name,),
            )
        raise WeightArtifactValidationError(
            f"missing native weight index: {index_path.name}"
        )

    try:
        payload = json.loads(index_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise WeightArtifactValidationError(
            f"could not parse {index_path.name}: {exc}"
        ) from exc
    raw_map = payload.get("weight_map")
    if not isinstance(raw_map, dict) or not raw_map:
        raise WeightArtifactValidationError(
            f"{index_path.name} is missing non-empty weight_map"
        )

    filtered: dict[str, str] = {}
    for key, value in raw_map.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise WeightArtifactValidationError(
                f"{index_path.name} contains non-string weight entries"
            )
        if key.startswith(_IGNORED_PREFIXES):
            continue
        filtered[key] = value
    if not filtered:
        raise WeightArtifactValidationError(
            f"{index_path.name} contains no text tensors"
        )
    source_files = tuple(sorted(set(filtered.values())))
    missing = [name for name in source_files if not (model_path / name).exists()]
    if missing:
        raise WeightArtifactValidationError(
            "missing native weight files: " + ", ".join(missing)
        )
    return WeightIndex(
        model_path=model_path,
        weight_map=filtered,
        source_files=source_files,
    )


def plan_qwen4_residency(
    model_path: Path,
    source_files: tuple[str, ...],
    *,
    working_set_bytes: int | None = None,
) -> Qwen4ResidencyPlan:
    """Compute which Qwen4 tables stay on SSD so GPU memory fits the working set."""

    engram_bytes = 0
    embed_bytes = 0
    dense_bytes = 0
    moe_layer_bytes: dict[int, int] = {}
    moe_expert_count = 0

    for source_file in source_files:
        header, _ = read_safetensors_header(model_path / source_file)
        for name, meta in header.items():
            if name == "__metadata__" or not isinstance(meta, dict):
                continue
            if name.startswith(_IGNORED_PREFIXES):
                continue
            offsets = meta.get("data_offsets")
            if not isinstance(offsets, list) or len(offsets) != 2:
                continue
            size = int(offsets[1]) - int(offsets[0])
            if _NGRAM_RE.match(name) is not None or ".ngram_embedding." in name:
                engram_bytes += size
            elif name.startswith("model.embed_tokens."):
                embed_bytes += size
            elif (match := _MOE_LAYER_RE.match(name)) is not None:
                layer = int(match.group(1))
                moe_layer_bytes[layer] = moe_layer_bytes.get(layer, 0) + size
                shape = meta.get("shape")
                if isinstance(shape, list) and shape and not moe_expert_count:
                    moe_expert_count = int(shape[0])
            else:
                dense_bytes += size

    offload_engram_env = _env_bool("MLX_RUNTIME_QWEN4_OFFLOAD_ENGRAM")
    if offload_engram_env is not None:
        offload_engram = offload_engram_env and engram_bytes > 0
    else:
        offload_engram = engram_bytes >= _ENGRAM_AUTO_OFFLOAD_THRESHOLD_BYTES

    ws = (
        working_set_bytes
        if working_set_bytes is not None
        else recommended_working_set_bytes()
    )
    budget_fraction = _env_float(
        "MLX_RUNTIME_QWEN4_GPU_WEIGHT_FRACTION",
        _DEFAULT_GPU_WEIGHT_FRACTION,
    )
    gpu_budget = int(ws * budget_fraction) if ws is not None and ws > 0 else None

    total_moe_bytes = sum(moe_layer_bytes.values())
    non_engram_bytes = dense_bytes + embed_bytes + total_moe_bytes
    engram_resident_bytes = 0 if offload_engram else engram_bytes

    offload_embed_env = _env_bool("MLX_RUNTIME_QWEN4_OFFLOAD_EMBED")
    if offload_embed_env is not None:
        offload_embed = offload_embed_env and embed_bytes > 0
    elif gpu_budget is not None:
        offload_embed = (non_engram_bytes + engram_resident_bytes) > gpu_budget
    else:
        offload_embed = False

    embed_resident_bytes = 0 if offload_embed else embed_bytes
    cache_experts_env = _env_optional_int("MLX_RUNTIME_QWEN4_MOE_CACHE_EXPERTS")
    resident_override = _env_optional_int("MLX_RUNTIME_QWEN4_RESIDENT_MOE_LAYERS")

    all_moe_layers = sorted(moe_layer_bytes)
    if not all_moe_layers:
        return Qwen4ResidencyPlan(
            offload_engram=offload_engram,
            offload_embed=offload_embed,
            offloaded_moe_layers=frozenset(),
            moe_cache_experts=0,
            cache_reserve_bytes=0,
            wired_limit_bytes=ws,
        )

    fixed_bytes = dense_bytes + embed_resident_bytes + engram_resident_bytes
    all_fit = gpu_budget is None or (fixed_bytes + total_moe_bytes) <= gpu_budget
    if cache_experts_env is not None:
        cache_experts = max(0, cache_experts_env)
    elif all_fit and resident_override is None:
        cache_experts = 0
    else:
        cache_experts = min(
            _DEFAULT_OFFLOADED_MOE_CACHE_EXPERTS,
            max(0, moe_expert_count // 2),
        )

    if resident_override is not None:
        resident_count = max(0, min(len(all_moe_layers), resident_override))
    elif gpu_budget is None or all_fit:
        resident_count = len(all_moe_layers)
    else:
        available = max(0, gpu_budget - fixed_bytes)
        resident_count = _fit_resident_moe_layers(
            all_moe_layers,
            moe_layer_bytes,
            available_bytes=available,
            cache_experts=cache_experts,
            total_experts=max(1, moe_expert_count),
        )

    offloaded_layers = frozenset(all_moe_layers[resident_count:])
    cache_reserve = 0
    if offloaded_layers and cache_experts > 0 and moe_expert_count > 0:
        clamped = min(cache_experts, moe_expert_count)
        for layer in offloaded_layers:
            cache_reserve += (moe_layer_bytes[layer] * clamped) // moe_expert_count
    wired_limit = (
        ws if (ws is not None and (offload_engram or offloaded_layers)) else None
    )
    return Qwen4ResidencyPlan(
        offload_engram=offload_engram,
        offload_embed=offload_embed,
        offloaded_moe_layers=offloaded_layers,
        moe_cache_experts=cache_experts if offloaded_layers else 0,
        cache_reserve_bytes=cache_reserve,
        wired_limit_bytes=wired_limit,
    )


def _fit_resident_moe_layers(
    layers: list[int],
    layer_bytes: dict[int, int],
    *,
    available_bytes: int,
    cache_experts: int,
    total_experts: int,
) -> int:
    clamped_cache = min(max(0, cache_experts), total_experts)
    best = 0
    for count in range(len(layers) + 1):
        resident = sum(layer_bytes[layer] for layer in layers[:count])
        cached = sum(
            (layer_bytes[layer] * clamped_cache) // total_experts
            for layer in layers[count:]
        )
        if resident + cached <= available_bytes:
            best = count
        else:
            break
    return best


def load_qwen4_weights(
    index: WeightIndex,
    plan: WeightMappingPlan,
) -> list[tuple[str, Any]]:
    """Load GPU-resident Qwen4 weights shard-by-shard and open the SSD tensor store."""

    residency = plan_qwen4_residency(index.model_path, index.source_files)
    if residency.wired_limit_bytes is not None and residency.wired_limit_bytes > 0:
        with suppress(Exception):
            mx.set_wired_limit(residency.wired_limit_bytes)
    needs_store = (
        residency.offload_engram
        or residency.offload_embed
        or bool(residency.offloaded_moe_layers)
    )
    store = (
        SafetensorsTensorStore(
            index.model_path,
            index.source_files,
            residency=residency,
        )
        if needs_store
        else None
    )

    by_file: dict[str, list[Any]] = {}
    for entry in plan.entries:
        if _is_offloaded_canonical(entry.canonical_name, residency):
            continue
        by_file.setdefault(entry.source_file, []).append(entry)

    loaded: list[tuple[str, Any]] = []
    for source_file, entries in by_file.items():
        try:
            tensors = mx.load(str(index.model_path / source_file))
        except Exception as exc:
            if store is not None:
                store.close()
            raise WeightArtifactValidationError(
                f"could not load native weights from {source_file}: {exc}"
            ) from exc
        shard_arrays: list[mx.array] = []
        for entry in entries:
            if entry.source_name not in tensors:
                if store is not None:
                    store.close()
                raise WeightArtifactValidationError(
                    f"missing tensor {entry.source_name!r} in {source_file}"
                )
            array = tensors[entry.source_name]
            loaded.append((entry.canonical_name, array))
            shard_arrays.append(array)
        del tensors
        if shard_arrays:
            mx.eval(*shard_arrays)
        mx.clear_cache()

    if store is not None:
        loaded.append((STORE_WEIGHT_KEY, store))
    return loaded


def _is_offloaded_canonical(name: str, residency: Qwen4ResidencyPlan) -> bool:
    if residency.offload_engram and ".ngram_embedding." in name:
        return True
    if residency.offload_embed and name.startswith("model.embed_tokens."):
        return True
    if residency.offloaded_moe_layers:
        match = _MOE_LAYER_RE.match(name)
        if match is not None and int(match.group(1)) in residency.offloaded_moe_layers:
            return True
    return False


def _deduplicate_indices(flat: list[int]) -> tuple[list[int], list[int]]:
    seen: dict[int, int] = {}
    unique: list[int] = []
    inverse: list[int] = []
    for value in flat:
        pos = seen.get(value)
        if pos is None:
            pos = len(unique)
            seen[value] = pos
            unique.append(value)
        inverse.append(pos)
    return unique, inverse


def _env_bool(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    return None


def _env_optional_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


__all__ = [
    "STORE_WEIGHT_KEY",
    "OffloadedEmbedding",
    "OffloadedSwitchGLU",
    "QuantSpec",
    "Qwen4ResidencyPlan",
    "SafetensorsTensorStore",
    "TensorSliceSpec",
    "load_qwen4_weight_index",
    "load_qwen4_weights",
    "plan_qwen4_residency",
    "read_safetensors_header",
]
