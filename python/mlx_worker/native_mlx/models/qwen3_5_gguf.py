"""GGUF weight mapping, loading, and fused module installation for Qwen3.5/3.8.

Loads single-file GGUF checkpoints (such as ``LoyalAI/loyal-6gb``) directly
into :class:`~mlx_worker.native_mlx.models.qwen3_5.Qwen3_5ForCausalLM`:

- decoder ``TQ1_0`` weights are losslessly unpacked on GPU into bit-interleaved
  ``TQ2_0`` (2.0625 bpw) and parallel projections sharing an input width are
  concatenated into fused banks (``in_proj_qkvz``, ``qkv_proj``,
  ``gate_up_proj``, ``in_proj_ab``);
- ``output.weight`` (``Q3_K``) pre-decodes its 16 half scales per block;
- ``token_embd.weight`` stays in compact ``Q2_K``;
- norms, conv1d, and projections run in ``float16`` activations/KV (matching
  ``float32`` greedy output within ``5e-3`` max logit diff).
"""

from __future__ import annotations

import mmap
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

from ..ggml_quants import (
    GgmlQ2KEmbedding,
    GgmlQ3KLinear,
    GgmlTq2Linear,
    split_q2_k_bytes,
    split_q3_k_bytes,
    unpack_tq1_0_to_tq2_0,
)
from ..gguf import (
    GGML_TYPE_BF16,
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_TQ1_0,
    find_gguf_file,
    read_gguf_header,
)
from ..mapping import (
    WeightArtifactValidationError,
    WeightIndex,
    WeightMappingBug,
    WeightMappingEntry,
    WeightMappingPlan,
)

_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

_GLOBAL_MAP: Mapping[str, str] = {
    "token_embd.weight": "model.embed_tokens.weight",
    "output_norm.weight": "model.norm.weight",
    "output.weight": "lm_head.weight",
}

_LAYER_MAP: Mapping[str, str] = {
    "attn_norm.weight": "input_layernorm.weight",
    "post_attention_norm.weight": "post_attention_layernorm.weight",
    "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
    "attn_gate.weight": "linear_attn.in_proj_z.weight",
    "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
    "ssm_beta.weight": "linear_attn.in_proj_b.weight",
    "ssm_a": "linear_attn.A_log",
    "ssm_dt.bias": "linear_attn.dt_bias",
    "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    "ssm_norm.weight": "linear_attn.norm.weight",
    "ssm_out.weight": "linear_attn.out_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
}

_IGNORED_LAYER_PREFIXES = ("nextn.",)
_F32_ONLY_SUFFIXES = ("linear_attn.A_log", "linear_attn.dt_bias")


@dataclass(frozen=True)
class GgufHadamardConfig:
    """Validated Prism Hadamard metadata embedded in a GGUF header."""

    block_size: int
    sign_mode: str
    rotated_canonical_modules: frozenset[str]
    signs_by_width: Mapping[int, tuple[int, ...]]
    gdn_v_grouped: bool


def parse_gguf_hadamard(payload: Mapping[str, Any]) -> GgufHadamardConfig | None:
    """Parse ``prism_hadamard`` section synthesized by :mod:`native_mlx.gguf`."""

    raw = payload.get("prism_hadamard")
    if not isinstance(raw, Mapping):
        return None
    canonical_modules: set[str] = set()
    for name in raw.get("weight_names", ()):
        canonical = canonicalize_gguf_qwen3_5_name(str(name))
        if canonical is not None and canonical.endswith(".weight"):
            canonical_modules.add(canonical.removesuffix(".weight"))
    signs_by_width = {
        int(width): tuple(int(v) for v in values)
        for width, values in (raw.get("signs_by_width") or {}).items()
    }
    return GgufHadamardConfig(
        block_size=int(raw["block_size"]),
        sign_mode=str(raw["sign_mode"]),
        rotated_canonical_modules=frozenset(canonical_modules),
        signs_by_width=signs_by_width,
        gdn_v_grouped=bool(raw.get("gdn_v_grouped", False)),
    )


def is_gguf_index(index: WeightIndex) -> bool:
    """Return whether ``index`` points to a single GGUF checkpoint file."""

    return len(index.source_files) == 1 and index.source_files[0].lower().endswith(
        ".gguf"
    )


def load_gguf_weight_index(model_path: Path) -> WeightIndex | None:
    """Return a :class:`WeightIndex` if ``model_path`` is a GGUF checkpoint."""

    gguf_path = find_gguf_file(model_path)
    if gguf_path is None:
        return None
    try:
        gguf = read_gguf_header(gguf_path)
    except Exception as exc:
        raise WeightArtifactValidationError(
            f"could not read GGUF header from {gguf_path.name}: {exc}"
        ) from exc
    if not gguf.tensors:
        raise WeightArtifactValidationError(f"{gguf_path.name} contains no tensors")
    return WeightIndex(
        model_path=gguf_path.parent,
        weight_map=dict.fromkeys(gguf.tensors, gguf_path.name),
        source_files=(gguf_path.name,),
    )


def canonicalize_gguf_qwen3_5_name(
    source_name: str, *, num_trunk_layers: int | None = None
) -> str | None:
    """Map one GGUF Qwen3.5 tensor name into canonical native MLX naming."""

    if source_name in _GLOBAL_MAP:
        return _GLOBAL_MAP[source_name]
    match = _BLK_RE.match(source_name)
    if match is None:
        raise WeightMappingBug(
            f"Qwen3.5 GGUF has no mapping rule for tensor {source_name!r}"
        )
    layer_idx = int(match.group(1))
    if num_trunk_layers is not None and layer_idx >= num_trunk_layers:
        return None
    suffix = match.group(2)
    if suffix.startswith(_IGNORED_LAYER_PREFIXES):
        return None
    target = _LAYER_MAP.get(suffix)
    if target is None:
        raise WeightMappingBug(
            f"Qwen3.5 GGUF has no mapping rule for tensor {source_name!r}"
        )
    return f"model.layers.{layer_idx}.{target}"


def build_gguf_mapping_plan(
    index: WeightIndex, architecture_class: str
) -> WeightMappingPlan:
    """Build a canonical mapping plan for a Qwen3.5 GGUF checkpoint."""

    gguf_path = index.model_path / index.source_files[0]
    gguf = read_gguf_header(gguf_path)
    block_count = int(gguf.metadata["qwen35.block_count"])
    nextn_layers = int(gguf.metadata.get("qwen35.nextn_predict_layers", 0))
    trunk_layers = block_count - nextn_layers

    entries: list[WeightMappingEntry] = []
    for name, source_file in index.weight_map.items():
        canonical = canonicalize_gguf_qwen3_5_name(name, num_trunk_layers=trunk_layers)
        if canonical is None:
            continue
        entries.append(
            WeightMappingEntry(
                canonical_name=canonical,
                source_name=name,
                source_file=source_file,
            )
        )
    if not entries:
        raise WeightMappingBug("Qwen3.5 GGUF produced empty mapping plan")
    return WeightMappingPlan(
        architecture_class=architecture_class,
        source_files=index.source_files,
        entries=tuple(entries),
    )


def load_gguf_qwen3_5_weights(
    index: WeightIndex, plan: WeightMappingPlan
) -> list[tuple[str, mx.array]]:
    """Load and transform GGUF Qwen3.5 tensors into aligned, fused MLX weights.

    Undoes llama.cpp's tiled GDN V-head ordering back into grouped ordering,
    converts ``ssm_a`` into ``A_log``, unpacks ``TQ1_0`` losslessly to
    ``TQ2_0`` on GPU, and casts norm/conv weights to ``float16``.
    """

    gguf_path = index.model_path / plan.source_files[0]
    try:
        gguf = read_gguf_header(gguf_path)
    except Exception as exc:
        raise WeightArtifactValidationError(
            f"could not read GGUF header from {gguf_path.name}: {exc}"
        ) from exc

    meta = gguf.metadata
    num_k_heads = int(meta["qwen35.ssm.group_count"])
    num_v_heads = int(meta["qwen35.ssm.time_step_rank"])
    head_k_dim = int(meta["qwen35.ssm.state_size"])
    head_v_dim = int(meta["qwen35.ssm.inner_size"]) // num_v_heads
    qk_dim = 2 * num_k_heads * head_k_dim
    need_untile = num_v_heads > num_k_heads and num_v_heads % num_k_heads == 0
    num_v_per_k = num_v_heads // num_k_heads if need_untile else 1

    loaded: dict[str, mx.array] = {}
    pending_eval: list[mx.array] = []
    with (
        gguf_path.open("rb") as handle,
        mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf,
    ):
        for entry in plan.entries:
            info = gguf.tensors.get(entry.source_name)
            if info is None:
                raise WeightArtifactValidationError(
                    f"missing tensor {entry.source_name!r} in {gguf_path.name}"
                )
            start = gguf.data_offset + info.offset
            end = start + info.nbytes
            raw = np.frombuffer(buf, dtype=np.uint8, count=info.nbytes, offset=start)
            try:
                if len(raw) != info.nbytes or end > len(buf):
                    raise WeightArtifactValidationError(
                        f"truncated GGUF tensor {entry.source_name!r}"
                    )
                for name, array in _convert_tensor(
                    canonical=entry.canonical_name,
                    ggml_type=info.ggml_type,
                    shape=info.shape,
                    raw=raw,
                    need_untile=need_untile,
                    num_k_heads=num_k_heads,
                    num_v_per_k=num_v_per_k,
                    head_v_dim=head_v_dim,
                    qk_dim=qk_dim,
                ):
                    loaded[name] = array
                    if info.ggml_type == GGML_TYPE_TQ1_0:
                        pending_eval.append(array)
            finally:
                del raw
            if len(pending_eval) >= 48:
                mx.eval(*pending_eval)
                pending_eval.clear()
    if pending_eval:
        mx.eval(*pending_eval)
        pending_eval.clear()

    _fuse_parallel_banks(loaded)
    return list(loaded.items())


def _fuse_parallel_banks(weights: dict[str, mx.array]) -> None:
    """Concatenate parallel projections sharing one input into single banks."""

    layer_indices = sorted(
        {
            int(match.group(1))
            for key in weights
            if (match := re.match(r"^model\.layers\.(\d+)\.", key)) is not None
        }
    )
    pending: list[mx.array] = []
    for idx in layer_indices:
        prefix = f"model.layers.{idx}"
        pending.extend(
            _fuse_tq2(
                weights,
                (f"{prefix}.mlp.gate_proj", f"{prefix}.mlp.up_proj"),
                f"{prefix}.mlp.gate_up_proj",
            )
        )
        pending.extend(
            _fuse_tq2(
                weights,
                (
                    f"{prefix}.linear_attn.in_proj_qkv",
                    f"{prefix}.linear_attn.in_proj_z",
                ),
                f"{prefix}.linear_attn.in_proj_qkvz",
            )
        )
        pending.extend(
            _fuse_tq2(
                weights,
                (
                    f"{prefix}.self_attn.q_proj",
                    f"{prefix}.self_attn.k_proj",
                    f"{prefix}.self_attn.v_proj",
                ),
                f"{prefix}.self_attn.qkv_proj",
            )
        )
        a_key = f"{prefix}.linear_attn.in_proj_a.weight"
        b_key = f"{prefix}.linear_attn.in_proj_b.weight"
        if a_key in weights and b_key in weights:
            fused_ab = mx.concatenate([weights.pop(a_key), weights.pop(b_key)], axis=0)
            weights[f"{prefix}.linear_attn.in_proj_ab.weight"] = fused_ab
            pending.append(fused_ab)
        if len(pending) >= 32:
            mx.eval(*pending)
            pending.clear()
    if pending:
        mx.eval(*pending)


def _fuse_tq2(
    weights: dict[str, mx.array],
    sources: tuple[str, ...],
    target: str,
) -> tuple[mx.array, ...]:
    if not all(
        f"{src}.qs" in weights and f"{src}.scales" in weights for src in sources
    ):
        return ()
    qs = mx.concatenate([weights.pop(f"{src}.qs") for src in sources], axis=0)
    scales = mx.concatenate([weights.pop(f"{src}.scales") for src in sources], axis=0)
    weights[f"{target}.qs"] = qs
    weights[f"{target}.scales"] = scales
    return (qs, scales)


def install_gguf_modules(
    model: nn.Module,
    weights: list[tuple[str, mx.array]],
    hadamard: GgufHadamardConfig | None,
    *,
    activation_dtype: Any = mx.float16,
) -> None:
    """Replace quantized GGUF layers and wire fused Hadamard execution."""

    weight_names = {name for name, _ in weights}
    shared_signs: dict[int, mx.array] = {}
    if hadamard is not None:
        for width, values in hadamard.signs_by_width.items():
            shared_signs[width] = mx.array(values, dtype=activation_dtype)

    if "model.embed_tokens.dm" in weight_names:
        emb = model.model.embed_tokens
        model.model.embed_tokens = GgmlQ2KEmbedding(
            int(emb.weight.shape[0]),
            int(emb.weight.shape[1]),
            output_dtype=activation_dtype,
        )

    if hasattr(model, "lm_head") and "lm_head.sc" in weight_names:
        head = model.lm_head
        model.lm_head = GgmlQ3KLinear(
            int(head.weight.shape[1]),
            int(head.weight.shape[0]),
        )

    can_fuse_fwht = (
        hadamard is not None
        and hadamard.block_size == 1024
        and hadamard.sign_mode == "explicit-post"
    )

    for layer_idx, layer in enumerate(model.model.layers):
        prefix = f"model.layers.{layer_idx}"
        hidden = int(layer.input_layernorm.weight.shape[0])
        if layer.is_linear:
            lin = layer.linear_attn
            qkvz_key = f"{prefix}.linear_attn.in_proj_qkvz"
            if f"{qkvz_key}.qs" in weight_names:
                qkv_rot = (
                    hadamard is not None
                    and f"{prefix}.linear_attn.in_proj_qkv"
                    in hadamard.rotated_canonical_modules
                )
                lin.in_proj_qkvz = _make_tq2(
                    hidden,
                    lin.conv_dim + lin.value_dim,
                    hadamard if qkv_rot else None,
                    shared_signs,
                )
                del lin.in_proj_qkv
                del lin.in_proj_z
                if can_fuse_fwht and qkv_rot and hidden in shared_signs:
                    layer.attach_fused_input_signs(shared_signs[hidden])
            if f"{prefix}.linear_attn.in_proj_ab.weight" in weight_names:
                lin.in_proj_ab = nn.Linear(hidden, lin.num_v_heads * 2, bias=False)
                del lin.in_proj_a
                del lin.in_proj_b
            _replace_tq2(
                lin,
                "out_proj",
                f"{prefix}.linear_attn.out_proj",
                weight_names,
                hadamard,
                shared_signs,
            )
            if (
                can_fuse_fwht
                and lin.head_v_dim == 128
                and lin.value_dim % 1024 == 0
                and f"{prefix}.linear_attn.out_proj"
                in hadamard.rotated_canonical_modules
                and lin.value_dim in shared_signs
            ):
                lin.attach_fused_out_signs(shared_signs[lin.value_dim])
        else:
            attn = layer.self_attn
            qkv_key = f"{prefix}.self_attn.qkv_proj"
            if f"{qkv_key}.qs" in weight_names:
                q_rot = (
                    hadamard is not None
                    and f"{prefix}.self_attn.q_proj"
                    in hadamard.rotated_canonical_modules
                )
                q_dim = attn.n_heads * attn.head_dim * 2
                kv_dim = attn.n_kv_heads * attn.head_dim
                attn.qkv_proj = _make_tq2(
                    hidden,
                    q_dim + 2 * kv_dim,
                    hadamard if q_rot else None,
                    shared_signs,
                )
                del attn.q_proj
                del attn.k_proj
                del attn.v_proj
                if can_fuse_fwht and q_rot and hidden in shared_signs:
                    layer.attach_fused_input_signs(shared_signs[hidden])
            _replace_tq2(
                attn,
                "o_proj",
                f"{prefix}.self_attn.o_proj",
                weight_names,
                hadamard,
                shared_signs,
            )
            o_in = attn.n_heads * attn.head_dim
            if (
                can_fuse_fwht
                and o_in % 1024 == 0
                and f"{prefix}.self_attn.o_proj" in hadamard.rotated_canonical_modules
                and o_in in shared_signs
            ):
                attn.attach_fused_o_signs(shared_signs[o_in])

        mlp = layer.mlp
        gu_key = f"{prefix}.mlp.gate_up_proj"
        if f"{gu_key}.qs" in weight_names:
            inner = int(mlp.gate_proj.weight.shape[0])
            gu_rot = (
                hadamard is not None
                and f"{prefix}.mlp.gate_proj" in hadamard.rotated_canonical_modules
            )
            down_rot = (
                hadamard is not None
                and f"{prefix}.mlp.down_proj" in hadamard.rotated_canonical_modules
            )
            mlp.gate_up_proj = _make_tq2(
                hidden,
                2 * inner,
                hadamard if gu_rot else None,
                shared_signs,
            )
            del mlp.gate_proj
            del mlp.up_proj
            if can_fuse_fwht and gu_rot and hidden in shared_signs:
                layer.attach_fused_post_signs(shared_signs[hidden])
            if can_fuse_fwht and down_rot and inner in shared_signs:
                mlp.attach_fused_down_signs(shared_signs[inner])
        else:
            _replace_tq2(
                mlp,
                "gate_proj",
                f"{prefix}.mlp.gate_proj",
                weight_names,
                hadamard,
                shared_signs,
            )
            _replace_tq2(
                mlp,
                "up_proj",
                f"{prefix}.mlp.up_proj",
                weight_names,
                hadamard,
                shared_signs,
            )
        _replace_tq2(
            mlp,
            "down_proj",
            f"{prefix}.mlp.down_proj",
            weight_names,
            hadamard,
            shared_signs,
        )


def _make_tq2(
    in_dims: int,
    out_dims: int,
    hadamard: GgufHadamardConfig | None,
    shared_signs: Mapping[int, mx.array],
) -> GgmlTq2Linear:
    layer = GgmlTq2Linear(
        in_dims,
        out_dims,
        hadamard_block=hadamard.block_size if hadamard is not None else 0,
        sign_mode=hadamard.sign_mode if hadamard is not None else "identity",
    )
    if hadamard is not None and in_dims in shared_signs:
        layer.attach_signs(shared_signs[in_dims])
    return layer


def _replace_tq2(
    parent: nn.Module,
    attr: str,
    full_path: str,
    weight_names: set[str],
    hadamard: GgufHadamardConfig | None,
    shared_signs: Mapping[int, mx.array],
) -> None:
    if f"{full_path}.qs" not in weight_names:
        return
    linear = getattr(parent, attr)
    out_dims, in_dims = int(linear.weight.shape[0]), int(linear.weight.shape[1])
    use_hadamard = (
        hadamard is not None and full_path in hadamard.rotated_canonical_modules
    )
    setattr(
        parent,
        attr,
        _make_tq2(in_dims, out_dims, hadamard if use_hadamard else None, shared_signs),
    )


def _untile_axis0(
    arr: np.ndarray, num_k_heads: int, num_v_per_k: int, head_dim: int
) -> np.ndarray:
    """Permute axis 0 from tiled ``(rep, nk, head_dim, ...)`` to grouped."""

    rest = arr.shape[1:]
    reshaped = arr.reshape(num_v_per_k, num_k_heads, head_dim, *rest)
    transposed = np.transpose(reshaped, (1, 0, 2, *range(3, reshaped.ndim)))
    return np.ascontiguousarray(transposed.reshape(arr.shape))


def _convert_tensor(
    *,
    canonical: str,
    ggml_type: int,
    shape: tuple[int, ...],
    raw: np.ndarray,
    need_untile: bool,
    num_k_heads: int,
    num_v_per_k: int,
    head_v_dim: int,
    qk_dim: int,
) -> list[tuple[str, mx.array]]:
    prefix = canonical.removesuffix(".weight")
    if ggml_type == GGML_TYPE_TQ1_0:
        rows, cols = shape
        if need_untile and canonical.endswith("linear_attn.in_proj_qkv.weight"):
            raw = _untile_tq1_v_rows(
                raw, rows, cols, qk_dim, num_k_heads, num_v_per_k, head_v_dim
            )
        elif need_untile and canonical.endswith("linear_attn.in_proj_z.weight"):
            row_bytes = (cols // 256) * 54
            view = raw.reshape(rows, row_bytes)
            raw = _untile_axis0(view, num_k_heads, num_v_per_k, head_v_dim).reshape(-1)
        qs, scales = unpack_tq1_0_to_tq2_0(raw, rows, cols, evaluate=False)
        return [
            (f"{prefix}.qs", qs),
            (f"{prefix}.scales", scales),
        ]

    if ggml_type == GGML_TYPE_Q3_K:
        rows, cols = shape
        hmask, qs, sc = split_q3_k_bytes(raw, rows, cols)
        return [
            (f"{prefix}.hmask", hmask),
            (f"{prefix}.qs", qs),
            (f"{prefix}.sc", sc),
        ]

    if ggml_type == GGML_TYPE_Q2_K:
        rows, cols = shape
        scales, qs, dm = split_q2_k_bytes(raw, rows, cols)
        return [
            (f"{prefix}.scales", scales),
            (f"{prefix}.qs", qs),
            (f"{prefix}.dm", dm),
        ]

    if ggml_type == GGML_TYPE_F32:
        arr = np.array(raw.view(np.float32).reshape(shape), copy=True)
    elif ggml_type == GGML_TYPE_F16:
        arr = np.array(raw.view(np.float16).reshape(shape), copy=True)
    elif ggml_type == GGML_TYPE_BF16:
        arr_u16 = np.array(raw.view(np.uint16).reshape(shape), copy=True)
        return [(canonical, mx.array(arr_u16).view(mx.bfloat16))]
    else:
        raise WeightArtifactValidationError(
            f"unsupported GGML tensor type {ggml_type} for {canonical!r}"
        )

    if need_untile:
        if canonical.endswith(
            (
                "linear_attn.in_proj_a.weight",
                "linear_attn.in_proj_b.weight",
                "linear_attn.A_log",
                "linear_attn.dt_bias",
            )
        ):
            arr = _untile_axis0(arr, num_k_heads, num_v_per_k, 1)
        elif canonical.endswith("linear_attn.conv1d.weight"):
            qk_part = arr[:qk_dim]
            v_part = _untile_axis0(arr[qk_dim:], num_k_heads, num_v_per_k, head_v_dim)
            arr = np.concatenate([qk_part, v_part], axis=0)

    if canonical.endswith("linear_attn.A_log"):
        arr = np.log(np.maximum(-arr.astype(np.float32), 1e-30))
    elif canonical.endswith("linear_attn.conv1d.weight"):
        arr = arr[:, :, np.newaxis]

    if not canonical.endswith(_F32_ONLY_SUFFIXES):
        arr = arr.astype(np.float16)

    return [(canonical, mx.array(arr))]


def _untile_tq1_v_rows(
    raw: np.ndarray,
    rows: int,
    cols: int,
    qk_dim: int,
    num_k_heads: int,
    num_v_per_k: int,
    head_v_dim: int,
) -> np.ndarray:
    row_bytes = (cols // 256) * 54
    view = raw.reshape(rows, row_bytes)
    qk_rows = view[:qk_dim]
    v_rows = _untile_axis0(view[qk_dim:], num_k_heads, num_v_per_k, head_v_dim)
    return np.ascontiguousarray(np.concatenate([qk_rows, v_rows], axis=0)).reshape(-1)
