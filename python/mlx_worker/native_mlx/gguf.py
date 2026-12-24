"""GGUF v3 checkpoint reader, config synthesizer, and embedded tokenizer loader.

Supports single-file GGUF checkpoints (such as ``LoyalAI/loyal-6gb``) without
requiring an external ``gguf`` package. The header is parsed once to extract
metadata and tensor offsets, and quantized tensors (``TQ1_0``, ``Q2_K``,
``Q3_K``) are read directly from disk in compact byte form without expanding to
floating point.
"""

from __future__ import annotations

import importlib
import mmap
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_DEFAULT_ALIGNMENT = 32

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_BF16 = 30
GGML_TYPE_TQ1_0 = 34

GGML_BLOCK_SPECS: Mapping[int, tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_TQ1_0: (256, 54),
}

GGUF_MODEL_TYPE_QWEN35 = "gguf_qwen35"

_SCALAR_STRUCTS: Mapping[int, struct.Struct] = {
    0: struct.Struct("<B"),
    1: struct.Struct("<b"),
    2: struct.Struct("<H"),
    3: struct.Struct("<h"),
    4: struct.Struct("<I"),
    5: struct.Struct("<i"),
    6: struct.Struct("<f"),
    7: struct.Struct("<?"),
    10: struct.Struct("<Q"),
    11: struct.Struct("<q"),
    12: struct.Struct("<d"),
}
_SCALAR_NP_DTYPES: Mapping[int, Any] = {
    0: np.dtype("<u1"),
    1: np.dtype("<i1"),
    2: np.dtype("<u2"),
    3: np.dtype("<i2"),
    4: np.dtype("<u4"),
    5: np.dtype("<i4"),
    6: np.dtype("<f4"),
    7: np.dtype("bool"),
    10: np.dtype("<u8"),
    11: np.dtype("<i8"),
    12: np.dtype("<f8"),
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9

_QWEN35_SPLIT_REGEX = (
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|"
    "\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"
)
_SUPPORTED_HADAMARD_SIGN_MODES = frozenset(("identity", "explicit", "explicit-post"))


@dataclass(frozen=True)
class GgufTensorInfo:
    """Header descriptor for one tensor inside a GGUF file.

    Attributes:
        name: GGUF tensor name (for example ``blk.0.attn_qkv.weight``).
        ggml_dims: Dimensions in GGML order (innermost axis first).
        ggml_type: Numeric GGML tensor type code.
        offset: Byte offset from the start of the GGUF tensor data section.
        nbytes: Stored byte length of the tensor payload.
    """

    name: str
    ggml_dims: tuple[int, ...]
    ggml_type: int
    offset: int
    nbytes: int

    @property
    def shape(self) -> tuple[int, ...]:
        """Return dimensions in row-major (outermost-first) order."""

        return tuple(reversed(self.ggml_dims))


@dataclass(frozen=True)
class GgufFile:
    """Parsed GGUF v3 header and tensor table."""

    path: Path
    version: int
    alignment: int
    data_offset: int
    metadata: dict[str, Any]
    tensors: dict[str, GgufTensorInfo]

    def read_raw(self, name: str) -> bytes:
        """Read the raw byte payload of one tensor from disk."""

        info = self.tensors[name]
        with self.path.open("rb") as handle:
            handle.seek(self.data_offset + info.offset)
            payload = handle.read(info.nbytes)
        if len(payload) != info.nbytes:
            raise ValueError(
                f"truncated GGUF tensor {name!r}: expected {info.nbytes} bytes"
            )
        return payload


def find_gguf_file(model_path: Path) -> Path | None:
    """Return the GGUF checkpoint file when ``model_path`` is a GGUF model.

    A directory that contains ``config.json`` is treated as a standard
    safetensors/packed checkpoint rather than GGUF.
    """

    path = Path(model_path)
    if path.is_file():
        return path if path.suffix.lower() == ".gguf" else None
    if not path.is_dir() or (path / "config.json").exists():
        return None
    matches = sorted(path.glob("*.gguf"))
    if len(matches) == 1:
        return matches[0]
    return None


def read_gguf_header(path: Path, *, include_tokenizer_arrays: bool = False) -> GgufFile:
    """Parse the metadata and tensor table of a GGUF file without reading data.

    Args:
        path: Path to the ``.gguf`` file.
        include_tokenizer_arrays: Keep large vocabulary/merge arrays in
            ``metadata``. Set ``False`` during config/weight inspection to
            avoid decoding 500k Python strings unnecessarily.

    Returns:
        The parsed :class:`GgufFile`.

    Raises:
        ValueError: If the file header is malformed or uses an unsupported
            GGUF version.
    """

    file_path = Path(path)
    with file_path.open("rb") as handle:
        size = file_path.stat().st_size
        if size < 24:
            raise ValueError(f"{file_path.name} is too small to be a GGUF file")
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as buf:
            magic = buf[:4]
            if magic != GGUF_MAGIC:
                raise ValueError(f"{file_path.name} does not start with GGUF magic")
            version, tensor_count, kv_count = struct.unpack_from("<IQQ", buf, 4)
            if version not in (2, 3):
                raise ValueError(f"unsupported GGUF version {version}")
            offset = 24
            metadata: dict[str, Any] = {}
            skip_keys = (
                frozenset()
                if include_tokenizer_arrays
                else frozenset(
                    (
                        "tokenizer.ggml.tokens",
                        "tokenizer.ggml.merges",
                        "tokenizer.ggml.token_type",
                        "tokenizer.ggml.scores",
                    )
                )
            )
            for _ in range(kv_count):
                key, offset = _read_string(buf, offset)
                (vtype,) = struct.unpack_from("<I", buf, offset)
                offset += 4
                if key in skip_keys:
                    offset = _skip_value(buf, offset, vtype)
                else:
                    value, offset = _read_value(buf, offset, vtype)
                    metadata[key] = value
            alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
            if alignment <= 0 or (alignment & (alignment - 1)) != 0:
                raise ValueError(f"invalid GGUF alignment {alignment}")
            tensors: dict[str, GgufTensorInfo] = {}
            for _ in range(tensor_count):
                name, offset = _read_string(buf, offset)
                (ndim,) = struct.unpack_from("<I", buf, offset)
                offset += 4
                dims = struct.unpack_from(f"<{ndim}Q", buf, offset)
                offset += 8 * ndim
                ggml_type, rel_offset = struct.unpack_from("<IQ", buf, offset)
                offset += 12
                nbytes = ggml_tensor_nbytes(dims, ggml_type)
                tensors[name] = GgufTensorInfo(
                    name=name,
                    ggml_dims=tuple(int(d) for d in dims),
                    ggml_type=int(ggml_type),
                    offset=int(rel_offset),
                    nbytes=nbytes,
                )
            data_offset = ((offset + alignment - 1) // alignment) * alignment
    return GgufFile(
        path=file_path,
        version=int(version),
        alignment=alignment,
        data_offset=data_offset,
        metadata=metadata,
        tensors=tensors,
    )


def ggml_tensor_nbytes(ggml_dims: tuple[int, ...], ggml_type: int) -> int:
    """Compute stored byte size of a GGML tensor."""

    if ggml_type not in GGML_BLOCK_SPECS:
        raise ValueError(f"unsupported GGML tensor type {ggml_type}")
    block_elems, block_bytes = GGML_BLOCK_SPECS[ggml_type]
    if not ggml_dims:
        return block_bytes
    inner = int(ggml_dims[0])
    if inner % block_elems != 0:
        raise ValueError(
            f"GGML inner dimension {inner} is not divisible by block size {block_elems}"
        )
    rows = 1
    for dim in ggml_dims[1:]:
        rows *= int(dim)
    return rows * (inner // block_elems) * block_bytes


def gguf_to_raw_config(gguf: GgufFile) -> dict[str, Any]:
    """Synthesize a native ``config.json`` payload from GGUF metadata.

    Currently supports dense Qwen3.5 / Qwen3.8 text checkpoints
    (``general.architecture == "qwen35"``), including Prism Hadamard-rotated
    ternary checkpoints such as ``LoyalAI/loyal-6gb``.
    """

    meta = gguf.metadata
    arch = meta.get("general.architecture")
    if arch != "qwen35":
        raise ValueError(f"native-mlx does not implement GGUF architecture {arch!r}")

    block_count = int(meta["qwen35.block_count"])
    nextn_layers = int(meta.get("qwen35.nextn_predict_layers", 0))
    trunk_layers = block_count - nextn_layers
    if trunk_layers <= 0:
        raise ValueError("GGUF qwen35 has no trunk decoder layers")

    embd_info = gguf.tensors.get("token_embd.weight")
    if embd_info is None or len(embd_info.ggml_dims) != 2:
        raise ValueError("GGUF qwen35 is missing 2D token_embd.weight")
    vocab_size = int(embd_info.ggml_dims[1])
    hidden_size = int(meta["qwen35.embedding_length"])
    head_dim = int(meta.get("qwen35.attention.key_length", 0))
    if head_dim <= 0:
        head_dim = hidden_size // int(meta["qwen35.attention.head_count"])
    rotary_dim = int(meta.get("qwen35.rope.dimension_count", head_dim // 4))
    partial_rotary_factor = rotary_dim / head_dim
    num_v_heads = int(meta["qwen35.ssm.time_step_rank"])
    num_k_heads = int(meta["qwen35.ssm.group_count"])
    state_size = int(meta["qwen35.ssm.state_size"])
    inner_size = int(meta["qwen35.ssm.inner_size"])
    head_v_dim = inner_size // num_v_heads

    payload: dict[str, Any] = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": GGUF_MODEL_TYPE_QWEN35,
        "gguf_file": gguf.path.name,
        "text_config": {
            "model_type": "qwen3_5_text",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": int(meta["qwen35.feed_forward_length"]),
            "num_hidden_layers": trunk_layers,
            "num_attention_heads": int(meta["qwen35.attention.head_count"]),
            "num_key_value_heads": int(meta["qwen35.attention.head_count_kv"]),
            "head_dim": head_dim,
            "rms_norm_eps": float(
                meta.get("qwen35.attention.layer_norm_rms_epsilon", 1e-6)
            ),
            "max_position_embeddings": int(meta.get("qwen35.context_length", 262144)),
            "linear_num_value_heads": num_v_heads,
            "linear_num_key_heads": num_k_heads,
            "linear_key_head_dim": state_size,
            "linear_value_head_dim": head_v_dim,
            "linear_conv_kernel_dim": int(meta["qwen35.ssm.conv_kernel"]),
            "full_attention_interval": int(
                meta.get("qwen35.full_attention_interval", 4)
            ),
            "tie_word_embeddings": "output.weight" not in gguf.tensors,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": float(meta.get("qwen35.rope.freq_base", 10_000_000.0)),
                "partial_rotary_factor": partial_rotary_factor,
            },
        },
    }

    if "prism.hadamard.version" in meta:
        payload["prism_hadamard"] = _extract_prism_hadamard(meta)
    return payload


def _extract_prism_hadamard(meta: Mapping[str, Any]) -> dict[str, Any]:
    version = int(meta["prism.hadamard.version"])
    if version != 1:
        raise ValueError(f"unsupported prism.hadamard.version {version}")
    transform = str(meta.get("prism.hadamard.transform", ""))
    if transform != "normalized-sylvester-walsh-hadamard":
        raise ValueError(f"unsupported prism.hadamard.transform {transform!r}")
    axis = str(meta.get("prism.hadamard.axis", ""))
    if axis != "input-last-dimension":
        raise ValueError(f"unsupported prism.hadamard.axis {axis!r}")
    sign_mode = str(meta.get("prism.hadamard.sign_mode", ""))
    if sign_mode not in _SUPPORTED_HADAMARD_SIGN_MODES:
        raise ValueError(f"unsupported prism.hadamard.sign_mode {sign_mode!r}")
    block_size = int(meta["prism.hadamard.block_size"])
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"invalid prism.hadamard.block_size {block_size}")
    weight_names = list(meta.get("prism.hadamard.weight_names") or ())
    if not weight_names:
        raise ValueError("prism.hadamard.weight_names is empty")
    signs_by_width: dict[int, list[int]] = {}
    if sign_mode in ("explicit", "explicit-post"):
        widths = [int(w) for w in meta.get("prism.hadamard.sign_widths", ())]
        values = [int(v) for v in meta.get("prism.hadamard.sign_values", ())]
        if not widths:
            raise ValueError(
                f"prism.hadamard.sign_mode={sign_mode!r} requires sign_widths"
            )
        cursor = 0
        for width in widths:
            if width <= 0 or width % block_size != 0 or cursor + width > len(values):
                raise ValueError(f"invalid prism.hadamard sign width {width}")
            chunk = values[cursor : cursor + width]
            if any(v not in (-1, 1) for v in chunk):
                raise ValueError("prism.hadamard sign values must be +/-1")
            signs_by_width[width] = chunk
            cursor += width
        if cursor != len(values):
            raise ValueError("prism.hadamard sign_values length mismatch")
    return {
        "version": version,
        "block_size": block_size,
        "sign_mode": sign_mode,
        "weight_names": weight_names,
        "signs_by_width": signs_by_width,
        "gdn_v_grouped": bool(meta.get("prism.hadamard.gdn_v_grouped", False)),
    }


def load_gguf_tokenizer(gguf_path: Path) -> tuple[Any, Any, tuple[int, ...]]:
    """Build an ``mlx_lm``-compatible tokenizer from GGUF embedded metadata.

    Returns:
        ``(tokenizer_wrapper, decode_target, eos_token_ids)`` matching
        :func:`mlx_worker.native_mlx.bootstrap._load_tokenizer`.
    """

    from mlx_lm.tokenizer_utils import (
        BPEStreamingDetokenizer,
        TokenizerWrapper,
        _infer_tool_parser,
    )
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, normalizers
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
    from tokenizers.processors import ByteLevel as ByteLevelProcessor
    from transformers import PreTrainedTokenizerFast

    gguf = read_gguf_header(gguf_path, include_tokenizer_arrays=True)
    meta = gguf.metadata
    model_kind = meta.get("tokenizer.ggml.model")
    if model_kind != "gpt2":
        raise ValueError(f"unsupported GGUF tokenizer model {model_kind!r}")

    tokens = meta.get("tokenizer.ggml.tokens")
    merges = meta.get("tokenizer.ggml.merges")
    token_types = meta.get("tokenizer.ggml.token_type")
    if not tokens or not merges:
        raise ValueError("GGUF tokenizer is missing tokens or merges")

    vocab: dict[str, int] = {}
    added: list[AddedToken] = []
    if token_types is not None and len(token_types) == len(tokens):
        for idx, (tok, ttype) in enumerate(zip(tokens, token_types, strict=True)):
            ttype_int = int(ttype)
            if ttype_int == 1:
                vocab[tok] = idx
            elif ttype_int in (3, 4):
                vocab[tok] = idx
                added.append(
                    AddedToken(
                        tok,
                        single_word=False,
                        lstrip=False,
                        rstrip=False,
                        normalized=False,
                        special=(ttype_int == 3),
                    )
                )
    else:
        vocab = {tok: idx for idx, tok in enumerate(tokens)}

    merge_pairs = [tuple(entry.split(" ", 1)) for entry in merges]
    backend = Tokenizer(BPE(vocab=vocab, merges=merge_pairs, byte_fallback=False))
    if meta.get("tokenizer.ggml.normalizer.nfc", False):
        backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = Sequence(
        [
            Split(Regex(_QWEN35_SPLIT_REGEX), behavior="isolated", invert=False),
            ByteLevel(add_prefix_space=False, trim_offsets=False, use_regex=False),
        ]
    )
    backend.post_processor = ByteLevelProcessor(
        add_prefix_space=False, trim_offsets=False, use_regex=False
    )
    backend.decoder = decoders.ByteLevel(
        add_prefix_space=False, trim_offsets=False, use_regex=False
    )
    if added:
        backend.add_tokens(added)

    eos_id = meta.get("tokenizer.ggml.eos_token_id")
    pad_id = meta.get("tokenizer.ggml.padding_token_id")
    bos_id = meta.get("tokenizer.ggml.bos_token_id")
    eos_token = tokens[int(eos_id)] if eos_id is not None else None
    pad_token = tokens[int(pad_id)] if pad_id is not None else None
    chat_template = meta.get("tokenizer.chat_template")

    fast = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        eos_token=eos_token,
        pad_token=pad_token,
        bos_token=None,
        chat_template=chat_template,
        clean_up_tokenization_spaces=bool(
            meta.get("tokenizer.ggml.clean_spaces", False)
        ),
        model_max_length=int(meta.get("qwen35.context_length", 262144)),
    )

    eos_ids: list[int] = []
    for candidate in (eos_id, bos_id, pad_id):
        if candidate is not None and int(candidate) not in eos_ids:
            eos_ids.append(int(candidate))

    tool_parser_type = _infer_tool_parser(fast)
    tool_parser = None
    tool_call_start = None
    tool_call_end = None
    if tool_parser_type is not None:
        tool_module = importlib.import_module(f"mlx_lm.tool_parsers.{tool_parser_type}")
        tool_parser = tool_module.parse_tool_call
        tool_call_start = tool_module.tool_call_start
        tool_call_end = tool_module.tool_call_end

    wrapper = TokenizerWrapper(
        fast,
        BPEStreamingDetokenizer,
        eos_token_ids=eos_ids,
        tool_parser=tool_parser,
        tool_call_start=tool_call_start,
        tool_call_end=tool_call_end,
    )
    return wrapper, fast, tuple(eos_ids)


def _read_string(buf: Any, offset: int) -> tuple[str, int]:
    (length,) = struct.unpack_from("<Q", buf, offset)
    start = offset + 8
    end = start + length
    return bytes(buf[start:end]).decode("utf-8"), end


def _read_value(buf: Any, offset: int, vtype: int) -> tuple[Any, int]:
    if vtype == _GGUF_TYPE_STRING:
        return _read_string(buf, offset)
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack_from("<IQ", buf, offset)
        offset += 12
        if elem_type in _SCALAR_NP_DTYPES:
            dtype = _SCALAR_NP_DTYPES[elem_type]
            nbytes = count * dtype.itemsize
            arr = np.frombuffer(buf, dtype=dtype, count=count, offset=offset)
            return arr.tolist(), offset + nbytes
        values: list[Any] = []
        for _ in range(count):
            val, offset = _read_value(buf, offset, elem_type)
            values.append(val)
        return values, offset
    packer = _SCALAR_STRUCTS.get(vtype)
    if packer is None:
        raise ValueError(f"unsupported GGUF metadata type {vtype}")
    return packer.unpack_from(buf, offset)[0], offset + packer.size


def _skip_value(buf: Any, offset: int, vtype: int) -> int:
    if vtype == _GGUF_TYPE_STRING:
        (length,) = struct.unpack_from("<Q", buf, offset)
        return offset + 8 + length
    if vtype == _GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack_from("<IQ", buf, offset)
        offset += 12
        if elem_type in _SCALAR_STRUCTS:
            return offset + count * _SCALAR_STRUCTS[elem_type].size
        for _ in range(count):
            offset = _skip_value(buf, offset, elem_type)
        return offset
    packer = _SCALAR_STRUCTS.get(vtype)
    if packer is None:
        raise ValueError(f"unsupported GGUF metadata type {vtype}")
    return offset + packer.size
