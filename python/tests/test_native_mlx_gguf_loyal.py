"""Unit tests for GGUF Qwen3.5/3.8 (Loyal-6GB) loader, kernels, and forward path."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker.native_mlx.bootstrap import (
    NativeBootstrapFailure,
    detect_native_architecture,
)
from mlx_worker.native_mlx.ggml_quants import (
    hadamard_explicit_post,
    q2_k_embed,
    q3_k_matmul,
    rmsnorm128_silu_hadamard_explicit_post,
    rmsnorm_hadamard_explicit_post,
    sigmoid_gate_hadamard_explicit_post,
    split_q2_k_bytes,
    split_q3_k_bytes,
    split_tq1_0_bytes,
    swiglu_hadamard_explicit_post,
    tq1_0_matmul,
    tq2_0_matmul,
    unpack_tq1_0_to_tq2_0,
)
from mlx_worker.native_mlx.gguf import (
    GGML_TYPE_F16,
    GGML_TYPE_F32,
    GGML_TYPE_Q2_K,
    GGML_TYPE_Q3_K,
    GGML_TYPE_TQ1_0,
    find_gguf_file,
    gguf_to_raw_config,
    read_gguf_header,
)
from mlx_worker.native_mlx.models.qwen3_5 import (
    Qwen3_5WeightAdapter,
    build_qwen3_5_model,
    load_qwen3_5_weight_index,
    load_qwen3_5_weights,
    parse_qwen3_5_config,
)
from mlx_worker.native_mlx.models.qwen3_5_gguf import _untile_axis0


def _ref_dequant_tq1_0(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    nb = cols // 256
    blocks = raw.reshape(rows, nb, 54)
    pow3 = (1, 3, 9, 27, 81)
    out = np.zeros((rows, nb, 256), dtype=np.float32)
    qs = blocks[:, :, :48]
    qh = blocks[:, :, 48:52]
    d = (
        blocks[:, :, 52:54]
        .copy()
        .view(np.float16)
        .reshape(rows, nb, 1)
        .astype(np.float32)
    )
    for n in range(5):
        q0 = (qs[:, :, :32].astype(np.uint16) * pow3[n]) & 0xFF
        out[:, :, n * 32 : (n + 1) * 32] = ((q0 * 3) >> 8).astype(np.int16) - 1
        q1 = (qs[:, :, 32:48].astype(np.uint16) * pow3[n]) & 0xFF
        out[:, :, 160 + n * 16 : 160 + (n + 1) * 16] = ((q1 * 3) >> 8).astype(
            np.int16
        ) - 1
    for n in range(4):
        q2 = (qh.astype(np.uint16) * pow3[n]) & 0xFF
        out[:, :, 240 + n * 4 : 240 + (n + 1) * 4] = ((q2 * 3) >> 8).astype(
            np.int16
        ) - 1
    return (out * d).reshape(rows, cols)


def _ref_dequant_q2_k(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    nb = cols // 256
    blocks = raw.reshape(rows, nb, 84)
    scales = blocks[:, :, :16]
    qs = blocks[:, :, 16:80]
    dm = (
        blocks[:, :, 80:84]
        .copy()
        .view(np.float16)
        .reshape(rows, nb, 2)
        .astype(np.float32)
    )
    d = dm[:, :, 0:1]
    dmin = dm[:, :, 1:2]
    out = np.zeros((rows, nb, 256), dtype=np.float32)
    for half_idx in range(2):
        q_slice = qs[:, :, half_idx * 32 : (half_idx + 1) * 32]
        is_base = half_idx * 8
        for j in range(4):
            shift = j * 2
            sc0 = scales[:, :, is_base + 2 * j : is_base + 2 * j + 1]
            dl0 = d * (sc0 & 0xF)
            ml0 = dmin * (sc0 >> 4)
            q0 = (q_slice[:, :, :16] >> shift) & 3
            out[:, :, half_idx * 128 + j * 32 : half_idx * 128 + j * 32 + 16] = (
                dl0 * q0 - ml0
            )
            sc1 = scales[:, :, is_base + 2 * j + 1 : is_base + 2 * j + 2]
            dl1 = d * (sc1 & 0xF)
            ml1 = dmin * (sc1 >> 4)
            q1 = (q_slice[:, :, 16:32] >> shift) & 3
            out[:, :, half_idx * 128 + j * 32 + 16 : half_idx * 128 + j * 32 + 32] = (
                dl1 * q1 - ml1
            )
    return out.reshape(rows, cols)


def _ref_dequant_q3_k(raw: np.ndarray, rows: int, cols: int) -> np.ndarray:
    nb = cols // 256
    blocks = raw.reshape(rows, nb, 110)
    hmask = blocks[:, :, :32]
    qs = blocks[:, :, 32:96]
    sc_u32 = blocks[:, :, 96:108].copy().view(np.uint32).reshape(rows, nb, 3)
    d_all = (
        blocks[:, :, 108:110]
        .copy()
        .view(np.float16)
        .reshape(rows, nb, 1)
        .astype(np.float32)
    )
    km1 = np.uint32(0x03030303)
    km2 = np.uint32(0x0F0F0F0F)
    a0, a1, tmp = sc_u32[:, :, 0], sc_u32[:, :, 1], sc_u32[:, :, 2]
    u0 = (a0 & km2) | (((tmp >> 0) & km1) << 4)
    u1 = (a1 & km2) | (((tmp >> 2) & km1) << 4)
    u2 = ((a0 >> 4) & km2) | (((tmp >> 4) & km1) << 4)
    u3 = ((a1 >> 4) & km2) | (((tmp >> 6) & km1) << 4)
    sc_signed = (
        np.stack([u0, u1, u2, u3], axis=-1)
        .view(np.uint8)
        .reshape(rows, nb, 16)
        .astype(np.int32)
        - 32
    )
    out = np.zeros((rows, nb, 256), dtype=np.float32)
    m_bit = 0
    is_idx = 0
    for half_idx in range(2):
        q_slice = qs[:, :, half_idx * 32 : (half_idx + 1) * 32]
        for j in range(4):
            shift = j * 2
            m = 1 << m_bit
            m_bit += 1
            dl0 = d_all * sc_signed[:, :, is_idx : is_idx + 1]
            is_idx += 1
            q0 = ((q_slice[:, :, :16] >> shift) & 3).astype(np.int32) - np.where(
                (hmask[:, :, :16] & m) != 0, 0, 4
            )
            out[:, :, half_idx * 128 + j * 32 : half_idx * 128 + j * 32 + 16] = dl0 * q0
            dl1 = d_all * sc_signed[:, :, is_idx : is_idx + 1]
            is_idx += 1
            q1 = ((q_slice[:, :, 16:32] >> shift) & 3).astype(np.int32) - np.where(
                (hmask[:, :, 16:32] & m) != 0, 0, 4
            )
            out[:, :, half_idx * 128 + j * 32 + 16 : half_idx * 128 + j * 32 + 32] = (
                dl1 * q1
            )
    return out.reshape(rows, cols)


def _pack_gguf_str(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_gguf_kv(key: str, vtype: int, value: Any) -> bytes:
    out = bytearray(_pack_gguf_str(key))
    out.extend(struct.pack("<I", vtype))
    if vtype == 4:
        out.extend(struct.pack("<I", int(value)))
    elif vtype == 5:
        out.extend(struct.pack("<i", int(value)))
    elif vtype == 6:
        out.extend(struct.pack("<f", float(value)))
    elif vtype == 7:
        out.extend(struct.pack("<?", bool(value)))
    elif vtype == 8:
        out.extend(_pack_gguf_str(str(value)))
    elif vtype == 9:
        elem_type, items = value
        out.extend(struct.pack("<IQ", elem_type, len(items)))
        for item in items:
            if elem_type == 5:
                out.extend(struct.pack("<i", int(item)))
            elif elem_type == 8:
                out.extend(_pack_gguf_str(str(item)))
            else:
                raise AssertionError(f"unexpected elem_type {elem_type}")
    else:
        raise AssertionError(f"unexpected vtype {vtype}")
    return bytes(out)


def _write_synthetic_qwen35_gguf(path: Path) -> None:
    """Write a minimal valid 2-layer Qwen3.5 GGUF with TQ1_0, Q2_K, Q3_K."""

    rng = np.random.default_rng(1234)
    hidden = 1024
    inner = 1024
    vocab = 32
    kv_dim = 256
    q_dim = 512
    n_heads = 2
    n_kv = 1
    head_dim = 128
    lin_k_heads = 2
    lin_v_heads = 4
    lin_kd = 128
    lin_vd = 128
    conv_dim = 2 * lin_k_heads * lin_kd + lin_v_heads * lin_vd
    val_dim = lin_v_heads * lin_vd

    def rand_tq1(rows: int, cols: int) -> bytes:
        nb = cols // 256
        blk = np.zeros((rows, nb, 54), dtype=np.uint8)
        blk[:, :, :48] = rng.integers(0, 243, size=(rows, nb, 48), dtype=np.uint8)
        blk[:, :, 48:52] = rng.integers(0, 81, size=(rows, nb, 4), dtype=np.uint8)
        sc = rng.uniform(-0.05, 0.05, size=(rows, nb)).astype(np.float16)
        blk[:, :, 52:54] = sc.view(np.uint8).reshape(rows, nb, 2)
        return blk.tobytes()

    def rand_q2k(rows: int, cols: int) -> bytes:
        nb = cols // 256
        blk = np.zeros((rows, nb, 84), dtype=np.uint8)
        blk[:, :, :80] = rng.integers(0, 256, size=(rows, nb, 80), dtype=np.uint8)
        dm = rng.uniform(0.01, 0.05, size=(rows, nb, 2)).astype(np.float16)
        blk[:, :, 80:84] = dm.view(np.uint8).reshape(rows, nb, 4)
        return blk.tobytes()

    def rand_q3k(rows: int, cols: int) -> bytes:
        nb = cols // 256
        blk = np.zeros((rows, nb, 110), dtype=np.uint8)
        blk[:, :, :108] = rng.integers(0, 256, size=(rows, nb, 108), dtype=np.uint8)
        d = rng.uniform(0.01, 0.05, size=(rows, nb)).astype(np.float16)
        blk[:, :, 108:110] = d.view(np.uint8).reshape(rows, nb, 2)
        return blk.tobytes()

    tensors: list[tuple[str, tuple[int, ...], int, bytes]] = [
        ("token_embd.weight", (hidden, vocab), GGML_TYPE_Q2_K, rand_q2k(vocab, hidden)),
        ("output.weight", (hidden, vocab), GGML_TYPE_Q3_K, rand_q3k(vocab, hidden)),
        (
            "output_norm.weight",
            (hidden,),
            GGML_TYPE_F32,
            np.ones((hidden,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.0.attn_norm.weight",
            (hidden,),
            GGML_TYPE_F32,
            np.ones((hidden,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.0.post_attention_norm.weight",
            (hidden,),
            GGML_TYPE_F32,
            np.ones((hidden,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.0.attn_qkv.weight",
            (hidden, conv_dim),
            GGML_TYPE_TQ1_0,
            rand_tq1(conv_dim, hidden),
        ),
        (
            "blk.0.attn_gate.weight",
            (hidden, val_dim),
            GGML_TYPE_TQ1_0,
            rand_tq1(val_dim, hidden),
        ),
        (
            "blk.0.ssm_alpha.weight",
            (hidden, lin_v_heads),
            GGML_TYPE_F16,
            rng.uniform(-0.1, 0.1, size=(lin_v_heads, hidden))
            .astype(np.float16)
            .tobytes(),
        ),
        (
            "blk.0.ssm_beta.weight",
            (hidden, lin_v_heads),
            GGML_TYPE_F16,
            rng.uniform(-0.1, 0.1, size=(lin_v_heads, hidden))
            .astype(np.float16)
            .tobytes(),
        ),
        (
            "blk.0.ssm_a",
            (lin_v_heads,),
            GGML_TYPE_F32,
            np.full((lin_v_heads,), -0.05, dtype=np.float32).tobytes(),
        ),
        (
            "blk.0.ssm_dt.bias",
            (lin_v_heads,),
            GGML_TYPE_F32,
            np.zeros((lin_v_heads,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.0.ssm_conv1d.weight",
            (4, conv_dim),
            GGML_TYPE_F32,
            rng.uniform(-0.1, 0.1, size=(conv_dim, 4)).astype(np.float32).tobytes(),
        ),
        (
            "blk.0.ssm_norm.weight",
            (lin_vd,),
            GGML_TYPE_F32,
            np.ones((lin_vd,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.0.ssm_out.weight",
            (val_dim, hidden),
            GGML_TYPE_TQ1_0,
            rand_tq1(hidden, val_dim),
        ),
        (
            "blk.0.ffn_gate.weight",
            (hidden, inner),
            GGML_TYPE_TQ1_0,
            rand_tq1(inner, hidden),
        ),
        (
            "blk.0.ffn_up.weight",
            (hidden, inner),
            GGML_TYPE_TQ1_0,
            rand_tq1(inner, hidden),
        ),
        (
            "blk.0.ffn_down.weight",
            (inner, hidden),
            GGML_TYPE_TQ1_0,
            rand_tq1(hidden, inner),
        ),
        (
            "blk.1.attn_norm.weight",
            (hidden,),
            GGML_TYPE_F32,
            np.ones((hidden,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.1.post_attention_norm.weight",
            (hidden,),
            GGML_TYPE_F32,
            np.ones((hidden,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.1.attn_q.weight",
            (hidden, q_dim),
            GGML_TYPE_TQ1_0,
            rand_tq1(q_dim, hidden),
        ),
        (
            "blk.1.attn_k.weight",
            (hidden, kv_dim // 2),
            GGML_TYPE_TQ1_0,
            rand_tq1(kv_dim // 2, hidden),
        ),
        (
            "blk.1.attn_v.weight",
            (hidden, kv_dim // 2),
            GGML_TYPE_TQ1_0,
            rand_tq1(kv_dim // 2, hidden),
        ),
        (
            "blk.1.attn_output.weight",
            (n_heads * head_dim, hidden),
            GGML_TYPE_TQ1_0,
            rand_tq1(hidden, n_heads * head_dim),
        ),
        (
            "blk.1.attn_q_norm.weight",
            (head_dim,),
            GGML_TYPE_F32,
            np.ones((head_dim,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.1.attn_k_norm.weight",
            (head_dim,),
            GGML_TYPE_F32,
            np.ones((head_dim,), dtype=np.float32).tobytes(),
        ),
        (
            "blk.1.ffn_gate.weight",
            (hidden, inner),
            GGML_TYPE_TQ1_0,
            rand_tq1(inner, hidden),
        ),
        (
            "blk.1.ffn_up.weight",
            (hidden, inner),
            GGML_TYPE_TQ1_0,
            rand_tq1(inner, hidden),
        ),
        (
            "blk.1.ffn_down.weight",
            (inner, hidden),
            GGML_TYPE_TQ1_0,
            rand_tq1(hidden, inner),
        ),
    ]

    rotated_names = [
        "blk.0.attn_qkv.weight",
        "blk.0.attn_gate.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.1.attn_q.weight",
        "blk.1.attn_k.weight",
        "blk.1.attn_v.weight",
        "blk.1.ffn_gate.weight",
        "blk.1.ffn_up.weight",
        "blk.1.ffn_down.weight",
    ]
    signs_1024 = rng.choice([-1, 1], size=(hidden,)).tolist()

    kvs = [
        ("general.architecture", 8, "qwen35"),
        ("qwen35.block_count", 4, 3),
        ("qwen35.nextn_predict_layers", 4, 1),
        ("qwen35.context_length", 4, 4096),
        ("qwen35.embedding_length", 4, hidden),
        ("qwen35.feed_forward_length", 4, inner),
        ("qwen35.attention.head_count", 4, n_heads),
        ("qwen35.attention.head_count_kv", 4, n_kv),
        ("qwen35.attention.key_length", 4, head_dim),
        ("qwen35.attention.layer_norm_rms_epsilon", 6, 1e-6),
        ("qwen35.rope.freq_base", 6, 10_000_000.0),
        ("qwen35.rope.dimension_count", 4, 32),
        ("qwen35.full_attention_interval", 4, 2),
        ("qwen35.ssm.conv_kernel", 4, 4),
        ("qwen35.ssm.state_size", 4, lin_kd),
        ("qwen35.ssm.group_count", 4, lin_k_heads),
        ("qwen35.ssm.time_step_rank", 4, lin_v_heads),
        ("qwen35.ssm.inner_size", 4, val_dim),
        ("prism.hadamard.version", 4, 1),
        ("prism.hadamard.block_size", 4, 1024),
        ("prism.hadamard.transform", 8, "normalized-sylvester-walsh-hadamard"),
        ("prism.hadamard.axis", 8, "input-last-dimension"),
        ("prism.hadamard.sign_mode", 8, "explicit-post"),
        ("prism.hadamard.weight_names", 9, (8, rotated_names)),
        ("prism.hadamard.sign_widths", 9, (5, [hidden])),
        ("prism.hadamard.sign_values", 9, (5, signs_1024)),
        ("prism.hadamard.gdn_v_grouped", 7, True),
    ]

    header = bytearray(b"GGUF")
    header.extend(struct.pack("<IQQ", 3, len(tensors), len(kvs)))
    for key, vtype, value in kvs:
        header.extend(_pack_gguf_kv(key, vtype, value))

    align = 32
    data_blob = bytearray()
    offsets: list[int] = []
    for _, _, _, payload in tensors:
        pad = (-len(data_blob)) % align
        if pad:
            data_blob.extend(b"\0" * pad)
        offsets.append(len(data_blob))
        data_blob.extend(payload)

    for (name, dims, ggml_type, _), rel_off in zip(tensors, offsets, strict=True):
        header.extend(_pack_gguf_str(name))
        header.extend(struct.pack("<I", len(dims)))
        for dim in dims:
            header.extend(struct.pack("<Q", dim))
        header.extend(struct.pack("<IQ", ggml_type, rel_off))

    pad = (-len(header)) % align
    if pad:
        header.extend(b"\0" * pad)

    path.write_bytes(bytes(header) + bytes(data_blob))


def test_tq1_and_tq2_kernels_match_ggml_reference_across_regimes() -> None:
    """TQ1_0 matvec and all four TQ2_0 dispatch regimes match GGML reference."""

    rng = np.random.default_rng(11)
    rows, cols = 131, 1024
    nb = cols // 256
    blocks = np.zeros((rows, nb, 54), dtype=np.uint8)
    blocks[:, :, :48] = rng.integers(0, 243, size=(rows, nb, 48), dtype=np.uint8)
    blocks[:, :, 48:52] = rng.integers(0, 81, size=(rows, nb, 4), dtype=np.uint8)
    scales = rng.uniform(-0.1, 0.1, size=(rows, nb)).astype(np.float16)
    blocks[:, :, 52:54] = scales.view(np.uint8).reshape(rows, nb, 2)
    raw = blocks.reshape(-1)
    w_ref = _ref_dequant_tq1_0(raw, rows, cols)

    qs1, qh1, sc1 = split_tq1_0_bytes(raw, rows, cols)
    x_f32 = rng.standard_normal((2, cols)).astype(np.float32)
    y_tq1 = np.array(tq1_0_matmul(mx.array(x_f32), qs1, qh1, sc1))
    assert np.max(np.abs(y_tq1 - x_f32 @ w_ref.T)) < 1e-4

    qs2, sc2 = unpack_tq1_0_to_tq2_0(raw, rows, cols)
    for m_tokens in (1, 3, 4, 7, 8, 35):
        x_np = rng.standard_normal((m_tokens, cols)).astype(np.float16)
        y_ref = x_np.astype(np.float32) @ w_ref.T
        y_gpu = np.array(tq2_0_matmul(mx.array(x_np), qs2, sc2), dtype=np.float32)
        assert np.max(np.abs(y_gpu - y_ref)) < 5e-3


def test_q3_k_and_q2_k_kernels_match_ggml_reference() -> None:
    """Vectorized Q3_K matmul and Q2_K embedding lookup match GGML reference."""

    rng = np.random.default_rng(22)
    rows, cols = 131, 1024
    nb = cols // 256

    q3_blk = np.zeros((rows, nb, 110), dtype=np.uint8)
    q3_blk[:, :, :108] = rng.integers(0, 256, size=(rows, nb, 108), dtype=np.uint8)
    d3 = rng.uniform(-0.005, 0.005, size=(rows, nb)).astype(np.float16)
    q3_blk[:, :, 108:110] = d3.view(np.uint8).reshape(rows, nb, 2)
    raw_q3 = q3_blk.reshape(-1)
    w3_ref = _ref_dequant_q3_k(raw_q3, rows, cols)
    hm, qs3, sc3 = split_q3_k_bytes(raw_q3, rows, cols)
    for m_tokens in (1, 4, 10):
        x_np = rng.standard_normal((m_tokens, cols)).astype(np.float16)
        y_ref = x_np.astype(np.float32) @ w3_ref.T
        y_gpu = np.array(q3_k_matmul(mx.array(x_np), hm, qs3, sc3), dtype=np.float32)
        assert np.allclose(y_gpu, y_ref, rtol=3e-3, atol=1e-2)

    q2_blk = np.zeros((rows, nb, 84), dtype=np.uint8)
    q2_blk[:, :, :80] = rng.integers(0, 256, size=(rows, nb, 80), dtype=np.uint8)
    dm = rng.uniform(0.01, 0.05, size=(rows, nb, 2)).astype(np.float16)
    q2_blk[:, :, 80:84] = dm.view(np.uint8).reshape(rows, nb, 4)
    raw_q2 = q2_blk.reshape(-1)
    w2_ref = _ref_dequant_q2_k(raw_q2, rows, cols)
    sc2, qs2, dm2 = split_q2_k_bytes(raw_q2, rows, cols)
    ids = np.array([0, 5, 64, 130], dtype=np.int32)
    e_gpu = np.array(q2_k_embed(mx.array(ids), sc2, qs2, dm2, dtype=mx.float32))
    assert np.max(np.abs(e_gpu - w2_ref[ids])) < 1e-5


def test_fused_fwht1024_kernels_match_reference() -> None:
    """Standalone and fused FWHT1024 explicit-post kernels match MLX reference."""

    rng = np.random.default_rng(33)
    width = 2048
    x = mx.array(rng.standard_normal((2, 3, width)).astype(np.float16))
    g = mx.array(rng.standard_normal((2, 3, width)).astype(np.float16))
    w = mx.array(rng.uniform(0.5, 1.5, size=(width,)).astype(np.float16))
    signs = mx.array(rng.choice([-1.0, 1.0], size=(width,)).astype(np.float16))

    def ref_rot(val: mx.array) -> mx.array:
        r = mx.hadamard_transform(
            val.astype(mx.float32).reshape(-1, 1024), scale=1.0 / 32.0
        ).reshape(val.shape)
        return (r * signs.astype(mx.float32)).astype(mx.float16)

    out_plain = hadamard_explicit_post(x, 1024, signs)
    assert float(mx.max(mx.abs(out_plain - ref_rot(x))).item()) < 5e-3

    gu = mx.concatenate([x, g], axis=-1)
    sw_ref = ref_rot(
        x.astype(mx.float32) * mx.sigmoid(x.astype(mx.float32)) * g.astype(mx.float32)
    )
    out_sw = swiglu_hadamard_explicit_post(gu, signs)
    assert float(mx.max(mx.abs(out_sw - sw_ref)).item()) < 5e-3

    norm_ref = mx.fast.rms_norm(x, w, 1e-6)
    out_rn, out_n = rmsnorm_hadamard_explicit_post(
        x, w, signs, 1e-6, return_normed=True
    )
    assert float(mx.max(mx.abs(out_rn - ref_rot(norm_ref))).item()) < 5e-3
    assert float(mx.max(mx.abs(out_n - norm_ref)).item()) < 5e-3

    sig_ref = ref_rot(x.astype(mx.float32) * mx.sigmoid(g.astype(mx.float32)))
    out_sig = sigmoid_gate_hadamard_explicit_post(x, g, signs)
    assert float(mx.max(mx.abs(out_sig - sig_ref)).item()) < 5e-3

    x4 = x.reshape(2, 3, width // 128, 128)
    g4 = g.reshape(2, 3, width // 128, 128)
    w128 = mx.array(rng.uniform(0.5, 1.5, size=(128,)).astype(np.float16))
    n128 = mx.fast.rms_norm(x4, w128, 1e-6).astype(mx.float32)
    silu_g = g4.astype(mx.float32) * mx.sigmoid(g4.astype(mx.float32))
    gdn_ref = ref_rot((n128 * silu_g).reshape(2, 3, width))
    out_gdn = rmsnorm128_silu_hadamard_explicit_post(x4, g4, w128, signs, 1e-6)
    assert float(mx.max(mx.abs(out_gdn - gdn_ref)).item()) < 5e-3


def test_untile_axis0_inverts_tiled_v_heads() -> None:
    """GDN V-head un-tiling maps tiled (rep, nk, hd) back to grouped (nk, rep, hd)."""

    nk, rep, hd = 4, 3, 2
    grouped = np.arange(nk * rep * hd).reshape(nk, rep, hd)
    tiled = np.transpose(grouped, (1, 0, 2)).reshape(nk * rep * hd)
    restored = _untile_axis0(tiled, nk, rep, hd)
    assert np.array_equal(restored, grouped.reshape(-1))


def test_synthetic_qwen35_gguf_detection_load_and_build(tmp_path: Path) -> None:
    """Synthetic Qwen3.5 GGUF checkpoint detects, maps, fuses, and builds cleanly."""

    gguf_file = tmp_path / "loyal-test.gguf"
    _write_synthetic_qwen35_gguf(gguf_file)

    assert find_gguf_file(tmp_path) == gguf_file
    assert find_gguf_file(gguf_file) == gguf_file

    header = read_gguf_header(gguf_file)
    raw_cfg = gguf_to_raw_config(header)
    assert raw_cfg["text_config"]["num_hidden_layers"] == 2
    assert raw_cfg["prism_hadamard"]["sign_mode"] == "explicit-post"

    arch = detect_native_architecture(str(tmp_path))
    assert arch.architecture_class == "Qwen3_5ForConditionalGeneration"

    config = parse_qwen3_5_config(arch.raw_config)
    index = load_qwen3_5_weight_index(arch.model_path)
    plan = Qwen3_5WeightAdapter().build_plan(index)
    weights = load_qwen3_5_weights(index, plan)
    model = build_qwen3_5_model(config, weights)

    assert model.resolved_config.kv_cache_dtype == "float16"
    assert hasattr(model.model.layers[0].linear_attn, "in_proj_qkvz")
    assert hasattr(model.model.layers[0].linear_attn, "in_proj_ab")
    assert hasattr(model.model.layers[1].self_attn, "qkv_proj")
    assert hasattr(model.model.layers[0].mlp, "gate_up_proj")


def test_malformed_gguf_fails_architecture_detection(tmp_path: Path) -> None:
    """Corrupt GGUF file raises structured NativeBootstrapFailure."""

    bad = tmp_path / "broken.gguf"
    bad.write_bytes(b"NOT_A_GGUF_FILE_PAYLOAD_1234567890")
    with pytest.raises(NativeBootstrapFailure) as exc_info:
        detect_native_architecture(str(tmp_path))
    assert exc_info.value.error.code == "INVALID_MODEL_CONFIG"
