"""Accelerated native MLX execution engine for Whisper speech-to-text.

Wraps a loaded ``mlx-audio`` Whisper checkpoint and replaces its unoptimized
execution path with:

- Cached Hann window and Slaney mel filterbanks.
- Compiled ``mx.fast.scaled_dot_product_attention`` audio encoder blocks.
- Single-pass 30-second window encoding with pre-transposed cross-attention KV
  caches reused across language detection, temperature fallbacks, and word
  timestamp alignment.
- Compiled static-KV decoder steps using fused fp16 Metal GEMV kernels for
  single windows and batched GEMMs for voice-activity-chunked long audio,
  GPU-resident timestamp/suppression logit rules (zero per-token host syncs),
  and pipelined ``mx.async_eval`` execution.
- GPU Metal median filtering and dynamic time warping for word timestamps.
- Optional in-place 8-bit or 4-bit weight quantization at load time.
"""

from __future__ import annotations

import itertools
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import numpy as np
from mlx import nn

from .native_mlx.whisper_kernels import (
    can_use_fp16_gemv,
    gemv_bias,
    gemv_bias_gelu,
    gemv_bias_residual,
    gpu_dtw,
    gpu_median_filter,
)
from .whisper_vad import SpeechChunk, speech_chunks

_SAMPLE_RATE = 16_000
_N_FFT = 400
_HOP_LENGTH = 160
_CHUNK_LENGTH = 30
_N_SAMPLES = _CHUNK_LENGTH * _SAMPLE_RATE
_N_FRAMES = _N_SAMPLES // _HOP_LENGTH
_FRAMES_PER_SECOND = _SAMPLE_RATE // _HOP_LENGTH
_TOKENS_PER_SECOND = _SAMPLE_RATE // (_HOP_LENGTH * 2)
_LAYER_NORM_EPS = 1e-5
_COMPACT_CACHE_THRESHOLD = 256
_PUNCTUATION = "\"'“¿([{-\"'.。,，!！?？:：”)]}、"
_SENTENCE_END_MARKS = ".。!！?？"
DEFAULT_VAD_BATCH_SIZE = 16
QUANTIZATION_BITS = {"8bit": 8, "4bit": 4}
QUANTIZATION_GROUP_SIZE = 64


def quantize_whisper(model: Any, quantization: str) -> None:
    """Quantize a Whisper model's linear and embedding layers in place.

    Args:
        model: Loaded ``mlx-audio`` Whisper model.
        quantization: ``none``, ``8bit``, or ``4bit``.

    Raises:
        ValueError: ``quantization`` is not a supported mode.
    """

    if quantization == "none":
        return
    bits = QUANTIZATION_BITS.get(quantization)
    if bits is None:
        raise ValueError(
            f"unsupported transcription quantization {quantization!r}; "
            "use none, 8bit, or 4bit"
        )
    nn.quantize(model, group_size=QUANTIZATION_GROUP_SIZE, bits=bits)


@dataclass(frozen=True)
class _DenseEncoderLayer:
    attn_ln_w: mx.array
    attn_ln_b: mx.array
    w_qkv: mx.array
    b_qkv: mx.array
    w_out: mx.array
    b_out: mx.array
    mlp_ln_w: mx.array
    mlp_ln_b: mx.array
    w_mlp1: mx.array
    b_mlp1: mx.array
    w_mlp2: mx.array
    b_mlp2: mx.array


@dataclass(frozen=True)
class _DenseDecoderLayer:
    attn_ln_w: mx.array
    attn_ln_b: mx.array
    w_qkv: mx.array
    b_qkv: mx.array
    w_out: mx.array
    b_out: mx.array
    cross_ln_w: mx.array
    cross_ln_b: mx.array
    w_cross_q: mx.array
    b_cross_q: mx.array
    w_cross_kv: mx.array
    b_cross_kv: mx.array
    w_cross_out: mx.array
    b_cross_out: mx.array
    mlp_ln_w: mx.array
    mlp_ln_b: mx.array
    w_mlp1: mx.array
    b_mlp1: mx.array
    w_mlp2: mx.array
    b_mlp2: mx.array


@dataclass(frozen=True)
class _EncodedWindow:
    audio_features: mx.array
    cross_k: tuple[mx.array, ...]
    cross_v: tuple[mx.array, ...]

    def slice(self, index: int) -> _EncodedWindow:
        """Return a batch-1 encoded window for row ``index``."""

        end = index + 1
        return _EncodedWindow(
            audio_features=self.audio_features[index:end],
            cross_k=tuple(k[index:end] for k in self.cross_k),
            cross_v=tuple(v[index:end] for v in self.cross_v),
        )

    def take(self, indices: Sequence[int]) -> _EncodedWindow:
        """Return a sub-batch encoded window for ``indices``."""

        if len(indices) == int(self.audio_features.shape[0]) and list(indices) == list(
            range(len(indices))
        ):
            return self
        idx = mx.array(list(indices), dtype=mx.int32)
        return _EncodedWindow(
            audio_features=mx.take(self.audio_features, idx, axis=0),
            cross_k=tuple(mx.take(k, idx, axis=0) for k in self.cross_k),
            cross_v=tuple(mx.take(v, idx, axis=0) for v in self.cross_v),
        )


@dataclass(frozen=True)
class _DecoderRuleCache:
    tokenizer: Any
    suppress_mask: mx.array
    first_step_mask: mx.array
    eot: int
    sot: int
    timestamp_begin: int
    no_timestamps: int | None
    no_speech: int | None
    sot_sequence: tuple[int, ...]
    sot_sequence_notimestamps: tuple[int, ...]


def _is_dense_linear(layer: Any) -> bool:
    return isinstance(layer, nn.Linear) and not isinstance(layer, nn.QuantizedLinear)


def _pad_or_trim(array: mx.array, length: int, axis: int = -1) -> mx.array:
    size = int(array.shape[axis])
    if size > length:
        slices = [slice(None)] * array.ndim
        slices[axis] = slice(0, length)
        array = array[tuple(slices)]
    elif size < length:
        pad_widths = [(0, 0)] * array.ndim
        pad_widths[axis] = (0, length - size)
        array = mx.pad(array, pad_widths)
    return array


def _bias_or_zeros(layer: nn.Linear, dtype: mx.Dtype) -> mx.array:
    bias = getattr(layer, "bias", None)
    if bias is not None:
        return bias
    return mx.zeros((int(layer.weight.shape[0]),), dtype=dtype)


class FastWhisperModel:
    """High-throughput MLX Whisper executor preserving ``mlx-audio`` parity.

    Args:
        model: A loaded ``mlx_audio.stt.models.whisper.Model`` instance.
        vad_model: Optional preloaded Silero VAD model. When provided (or when
            ``vad_loader`` is set), audio longer than 30 seconds is split into
            speech chunks and encoded/decoded in batches.
        vad_loader: Optional lazy loader invoked once on the first audio upload
            longer than 30 seconds when ``vad_model`` is not already loaded.
        batch_size: Maximum number of VAD chunks encoded and decoded together.
    """

    def __init__(
        self,
        model: Any,
        *,
        vad_model: Any | None = None,
        vad_loader: Callable[[], Any] | None = None,
        batch_size: int = DEFAULT_VAD_BATCH_SIZE,
    ) -> None:
        from mlx_audio.utils import hanning, mel_filters

        self.model = model
        self.dims = model.dims
        self.dtype = model.dtype
        self._vad_model = vad_model
        self._vad_loader = vad_loader
        self._vad_batch_size = max(1, int(batch_size))
        self._enc_head_dim = self.dims.n_audio_state // self.dims.n_audio_head
        self._enc_scale = self._enc_head_dim**-0.5
        self._dec_head_dim = self.dims.n_text_state // self.dims.n_text_head
        self._dec_scale = self._dec_head_dim**-0.5

        self._hann_window = hanning(_N_FFT, periodic=True)
        self._mel_filters = mel_filters(
            _SAMPLE_RATE, _N_FFT, self.dims.n_mels, norm="slaney", mel_scale=None
        )
        self._vocab_arange = mx.arange(self.dims.n_vocab, dtype=mx.int32)
        self._kv_arange_compact = mx.arange(_COMPACT_CACHE_THRESHOLD, dtype=mx.int32)
        self._kv_arange_full = mx.arange(self.dims.n_text_ctx, dtype=mx.int32)

        self._dense_encoder_layers = self._pack_encoder_layers()
        self._dense_decoder_layers = self._pack_decoder_layers()
        self._use_metal_gemv = self._check_metal_gemv_support()
        self._dense_lm_head = isinstance(
            model.decoder.token_embedding, nn.Embedding
        ) and not isinstance(model.decoder.token_embedding, nn.QuantizedEmbedding)

        self._compiled_enc_block = self._build_compiled_encoder_block()
        self._compiled_dec_steps: dict[tuple[int, bool, bool, bool, int, int], Any] = {}
        self._compiled_batch_dec_steps: dict[
            tuple[int, bool, bool, bool, int, int], Any
        ] = {}
        self._rule_cache: dict[
            tuple[str, str, str | tuple[int, ...] | None, float | None],
            _DecoderRuleCache,
        ] = {}
        self._lang_mask_cache: (
            tuple[mx.array, tuple[int, ...], tuple[str, ...]] | None
        ) = None

        to_eval: list[Any] = [
            self._hann_window,
            self._mel_filters,
            self._vocab_arange,
            self._kv_arange_compact,
            self._kv_arange_full,
        ]
        if self._dense_encoder_layers is not None:
            to_eval.extend(self._dense_encoder_layers)
        if self._dense_decoder_layers is not None:
            to_eval.extend(self._dense_decoder_layers)
        mx.eval(to_eval)

    def _pack_encoder_layers(self) -> tuple[_DenseEncoderLayer, ...] | None:
        layers: list[_DenseEncoderLayer] = []
        for blk in self.model.encoder.blocks:
            linears = (
                blk.attn.query,
                blk.attn.key,
                blk.attn.value,
                blk.attn.out,
                blk.mlp1,
                blk.mlp2,
            )
            if not all(_is_dense_linear(layer) for layer in linears):
                return None
            w_qkv = mx.concatenate(
                [blk.attn.query.weight, blk.attn.key.weight, blk.attn.value.weight],
                axis=0,
            )
            b_qkv = mx.concatenate(
                [
                    _bias_or_zeros(blk.attn.query, self.dtype),
                    _bias_or_zeros(blk.attn.key, self.dtype),
                    _bias_or_zeros(blk.attn.value, self.dtype),
                ],
                axis=0,
            )
            layers.append(
                _DenseEncoderLayer(
                    attn_ln_w=blk.attn_ln.weight,
                    attn_ln_b=blk.attn_ln.bias,
                    w_qkv=w_qkv,
                    b_qkv=b_qkv,
                    w_out=blk.attn.out.weight,
                    b_out=_bias_or_zeros(blk.attn.out, self.dtype),
                    mlp_ln_w=blk.mlp_ln.weight,
                    mlp_ln_b=blk.mlp_ln.bias,
                    w_mlp1=blk.mlp1.weight,
                    b_mlp1=_bias_or_zeros(blk.mlp1, self.dtype),
                    w_mlp2=blk.mlp2.weight,
                    b_mlp2=_bias_or_zeros(blk.mlp2, self.dtype),
                )
            )
        return tuple(layers)

    def _pack_decoder_layers(self) -> tuple[_DenseDecoderLayer, ...] | None:
        layers: list[_DenseDecoderLayer] = []
        for blk in self.model.decoder.blocks:
            linears = (
                blk.attn.query,
                blk.attn.key,
                blk.attn.value,
                blk.attn.out,
                blk.cross_attn.query,
                blk.cross_attn.key,
                blk.cross_attn.value,
                blk.cross_attn.out,
                blk.mlp1,
                blk.mlp2,
            )
            if not all(_is_dense_linear(layer) for layer in linears):
                return None
            w_qkv = mx.concatenate(
                [blk.attn.query.weight, blk.attn.key.weight, blk.attn.value.weight],
                axis=0,
            )
            b_qkv = mx.concatenate(
                [
                    _bias_or_zeros(blk.attn.query, self.dtype),
                    _bias_or_zeros(blk.attn.key, self.dtype),
                    _bias_or_zeros(blk.attn.value, self.dtype),
                ],
                axis=0,
            )
            w_cross_kv = mx.concatenate(
                [blk.cross_attn.key.weight, blk.cross_attn.value.weight], axis=0
            )
            b_cross_kv = mx.concatenate(
                [
                    _bias_or_zeros(blk.cross_attn.key, self.dtype),
                    _bias_or_zeros(blk.cross_attn.value, self.dtype),
                ],
                axis=0,
            )
            layers.append(
                _DenseDecoderLayer(
                    attn_ln_w=blk.attn_ln.weight,
                    attn_ln_b=blk.attn_ln.bias,
                    w_qkv=w_qkv,
                    b_qkv=b_qkv,
                    w_out=blk.attn.out.weight,
                    b_out=_bias_or_zeros(blk.attn.out, self.dtype),
                    cross_ln_w=blk.cross_attn_ln.weight,
                    cross_ln_b=blk.cross_attn_ln.bias,
                    w_cross_q=blk.cross_attn.query.weight,
                    b_cross_q=_bias_or_zeros(blk.cross_attn.query, self.dtype),
                    w_cross_kv=w_cross_kv,
                    b_cross_kv=b_cross_kv,
                    w_cross_out=blk.cross_attn.out.weight,
                    b_cross_out=_bias_or_zeros(blk.cross_attn.out, self.dtype),
                    mlp_ln_w=blk.mlp_ln.weight,
                    mlp_ln_b=blk.mlp_ln.bias,
                    w_mlp1=blk.mlp1.weight,
                    b_mlp1=_bias_or_zeros(blk.mlp1, self.dtype),
                    w_mlp2=blk.mlp2.weight,
                    b_mlp2=_bias_or_zeros(blk.mlp2, self.dtype),
                )
            )
        return tuple(layers)

    def _check_metal_gemv_support(self) -> bool:
        if self._dense_decoder_layers is None or self.dtype != mx.float16:
            return False
        first = self._dense_decoder_layers[0]
        return all(
            can_use_fp16_gemv(w)
            for w in (
                first.w_qkv,
                first.w_out,
                first.w_cross_q,
                first.w_cross_out,
                first.w_mlp1,
                first.w_mlp2,
            )
        )

    def _build_compiled_encoder_block(self):
        n_head = self.dims.n_audio_head
        head_dim = self._enc_head_dim
        n_state = self.dims.n_audio_state
        scale = self._enc_scale

        @mx.compile
        def _block(
            x: mx.array,
            aln_w: mx.array,
            aln_b: mx.array,
            w_qkv: mx.array,
            b_qkv: mx.array,
            w_out: mx.array,
            b_out: mx.array,
            mln_w: mx.array,
            mln_b: mx.array,
            w_mlp1: mx.array,
            b_mlp1: mx.array,
            w_mlp2: mx.array,
            b_mlp2: mx.array,
        ) -> mx.array:
            h = mx.fast.layer_norm(x, aln_w, aln_b, _LAYER_NORM_EPS)
            qkv = (h @ w_qkv.T + b_qkv).reshape(
                x.shape[0], x.shape[1], 3, n_head, head_dim
            )
            q = qkv[:, :, 0].transpose(0, 2, 1, 3)
            k = qkv[:, :, 1].transpose(0, 2, 1, 3)
            v = qkv[:, :, 2].transpose(0, 2, 1, 3)
            attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
            attn = attn.transpose(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], n_state)
            x = x + (attn @ w_out.T + b_out)
            h_mlp = mx.fast.layer_norm(x, mln_w, mln_b, _LAYER_NORM_EPS)
            return x + (nn.gelu(h_mlp @ w_mlp1.T + b_mlp1) @ w_mlp2.T + b_mlp2)

        return _block

    def log_mel_spectrogram(
        self, audio: np.ndarray | mx.array, padding: int = _N_SAMPLES
    ) -> mx.array:
        """Compute the Whisper log-Mel spectrogram with cached filterbanks."""

        from mlx_audio.utils import stft

        samples = audio if isinstance(audio, mx.array) else mx.array(audio)
        if padding > 0:
            samples = mx.pad(samples, (0, padding))
        freqs = stft(
            samples,
            window=self._hann_window,
            n_fft=_N_FFT,
            hop_length=_HOP_LENGTH,
        )
        magnitudes = freqs[:-1, :].abs().square()
        mel_spec = magnitudes @ self._mel_filters.T
        log_spec = mx.maximum(mel_spec, 1e-10).log10()
        log_spec = mx.maximum(log_spec, log_spec.max() - 8.0)
        return (log_spec + 4.0) / 4.0

    def encode_window(self, mel_segment: mx.array) -> _EncodedWindow:
        """Run the audio encoder and precompute decoder cross-attention KV."""

        mel_batch = mel_segment[None] if mel_segment.ndim == 2 else mel_segment
        audio_features = self._run_encoder(mel_batch)
        cross_k, cross_v = self._compute_cross_kv(audio_features)
        return _EncodedWindow(
            audio_features=audio_features,
            cross_k=cross_k,
            cross_v=cross_v,
        )

    def _run_encoder(self, mel_batch: mx.array) -> mx.array:
        enc = self.model.encoder
        x = nn.gelu(enc.conv1(mel_batch))
        x = nn.gelu(enc.conv2(x))
        x = x + enc._positional_embedding
        if self._dense_encoder_layers is not None:
            fn = self._compiled_enc_block
            for layer in self._dense_encoder_layers:
                x = fn(
                    x,
                    layer.attn_ln_w,
                    layer.attn_ln_b,
                    layer.w_qkv,
                    layer.b_qkv,
                    layer.w_out,
                    layer.b_out,
                    layer.mlp_ln_w,
                    layer.mlp_ln_b,
                    layer.w_mlp1,
                    layer.b_mlp1,
                    layer.w_mlp2,
                    layer.b_mlp2,
                )
        else:
            n_head = self.dims.n_audio_head
            head_dim = self._enc_head_dim
            n_state = self.dims.n_audio_state
            scale = self._enc_scale
            for blk in enc.blocks:
                h = mx.fast.layer_norm(
                    x, blk.attn_ln.weight, blk.attn_ln.bias, _LAYER_NORM_EPS
                )
                q = (
                    blk.attn.query(h)
                    .reshape(x.shape[0], x.shape[1], n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                k = (
                    blk.attn.key(h)
                    .reshape(x.shape[0], x.shape[1], n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                v = (
                    blk.attn.value(h)
                    .reshape(x.shape[0], x.shape[1], n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                attn = (
                    mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
                    .transpose(0, 2, 1, 3)
                    .reshape(x.shape[0], x.shape[1], n_state)
                )
                x = x + blk.attn.out(attn)
                h_mlp = mx.fast.layer_norm(
                    x, blk.mlp_ln.weight, blk.mlp_ln.bias, _LAYER_NORM_EPS
                )
                x = x + blk.mlp2(nn.gelu(blk.mlp1(h_mlp)))
        return mx.fast.layer_norm(
            x, enc.ln_post.weight, enc.ln_post.bias, _LAYER_NORM_EPS
        )

    def _compute_cross_kv(
        self, audio_features: mx.array
    ) -> tuple[tuple[mx.array, ...], tuple[mx.array, ...]]:
        n_batch, n_ctx, _ = audio_features.shape
        n_head = self.dims.n_text_head
        head_dim = self._dec_head_dim
        cross_k: list[mx.array] = []
        cross_v: list[mx.array] = []
        if self._dense_decoder_layers is not None:
            for layer in self._dense_decoder_layers:
                kv = (audio_features @ layer.w_cross_kv.T + layer.b_cross_kv).reshape(
                    n_batch, n_ctx, 2, n_head, head_dim
                )
                cross_k.append(kv[:, :, 0].transpose(0, 2, 1, 3))
                cross_v.append(kv[:, :, 1].transpose(0, 2, 1, 3))
        else:
            for blk in self.model.decoder.blocks:
                ck = (
                    blk.cross_attn.key(audio_features)
                    .reshape(n_batch, n_ctx, n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                cv = (
                    blk.cross_attn.value(audio_features)
                    .reshape(n_batch, n_ctx, n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                cross_k.append(ck)
                cross_v.append(cv)
        return tuple(cross_k), tuple(cross_v)

    def _project_logits(self, hidden: mx.array) -> mx.array:
        emb = self.model.decoder.token_embedding
        if self._dense_lm_head:
            return hidden @ emb.weight.T
        return emb.as_linear(hidden)

    def _decoder_prefill(
        self,
        tokens: mx.array,
        window: _EncodedWindow,
        *,
        cache_len: int | None = None,
        capture_cross_qk_layers: frozenset[int] = frozenset(),
    ) -> tuple[
        mx.array,
        list[mx.array],
        list[mx.array],
        dict[int, mx.array],
    ]:
        dec = self.model.decoder
        n_batch, seq_len = int(tokens.shape[0]), int(tokens.shape[1])
        n_head = self.dims.n_text_head
        head_dim = self._dec_head_dim
        n_state = self.dims.n_text_state
        scale = self._dec_scale

        x = dec.token_embedding(tokens) + dec.positional_embedding[:seq_len]
        causal_mask = (
            nn.MultiHeadAttention.create_additive_causal_mask(seq_len).astype(
                self.dtype
            )
            if seq_len > 1
            else None
        )
        self_k: list[mx.array] = []
        self_v: list[mx.array] = []
        captured_qk: dict[int, mx.array] = {}
        zero_idx = mx.array(0, dtype=mx.int32)

        for idx, blk in enumerate(dec.blocks):
            if self._dense_decoder_layers is not None:
                layer = self._dense_decoder_layers[idx]
                h = mx.fast.layer_norm(
                    x, layer.attn_ln_w, layer.attn_ln_b, _LAYER_NORM_EPS
                )
                qkv = (h @ layer.w_qkv.T + layer.b_qkv).reshape(
                    n_batch, seq_len, 3, n_head, head_dim
                )
                q = qkv[:, :, 0].transpose(0, 2, 1, 3)
                k = qkv[:, :, 1].transpose(0, 2, 1, 3)
                v = qkv[:, :, 2].transpose(0, 2, 1, 3)
                attn = (
                    mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=causal_mask
                    )
                    .transpose(0, 2, 1, 3)
                    .reshape(n_batch, seq_len, n_state)
                )
                x = x + (attn @ layer.w_out.T + layer.b_out)

                hc = mx.fast.layer_norm(
                    x, layer.cross_ln_w, layer.cross_ln_b, _LAYER_NORM_EPS
                )
                qc = (
                    (hc @ layer.w_cross_q.T + layer.b_cross_q)
                    .reshape(n_batch, seq_len, n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                ck = window.cross_k[idx]
                cv = window.cross_v[idx]
                if idx in capture_cross_qk_layers:
                    captured_qk[idx] = (qc * scale) @ ck.transpose(0, 1, 3, 2)
                cattn = (
                    mx.fast.scaled_dot_product_attention(qc, ck, cv, scale=scale)
                    .transpose(0, 2, 1, 3)
                    .reshape(n_batch, seq_len, n_state)
                )
                x = x + (cattn @ layer.w_cross_out.T + layer.b_cross_out)

                hm = mx.fast.layer_norm(
                    x, layer.mlp_ln_w, layer.mlp_ln_b, _LAYER_NORM_EPS
                )
                x = x + (
                    nn.gelu(hm @ layer.w_mlp1.T + layer.b_mlp1) @ layer.w_mlp2.T
                    + layer.b_mlp2
                )
            else:
                h = mx.fast.layer_norm(
                    x, blk.attn_ln.weight, blk.attn_ln.bias, _LAYER_NORM_EPS
                )
                q = (
                    blk.attn.query(h)
                    .reshape(n_batch, seq_len, n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                k = (
                    blk.attn.key(h)
                    .reshape(n_batch, seq_len, n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                v = (
                    blk.attn.value(h)
                    .reshape(n_batch, seq_len, n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                attn = (
                    mx.fast.scaled_dot_product_attention(
                        q, k, v, scale=scale, mask=causal_mask
                    )
                    .transpose(0, 2, 1, 3)
                    .reshape(n_batch, seq_len, n_state)
                )
                x = x + blk.attn.out(attn)

                hc = mx.fast.layer_norm(
                    x, blk.cross_attn_ln.weight, blk.cross_attn_ln.bias, _LAYER_NORM_EPS
                )
                qc = (
                    blk.cross_attn.query(hc)
                    .reshape(n_batch, seq_len, n_head, head_dim)
                    .transpose(0, 2, 1, 3)
                )
                ck = window.cross_k[idx]
                cv = window.cross_v[idx]
                if idx in capture_cross_qk_layers:
                    captured_qk[idx] = (qc * scale) @ ck.transpose(0, 1, 3, 2)
                cattn = (
                    mx.fast.scaled_dot_product_attention(qc, ck, cv, scale=scale)
                    .transpose(0, 2, 1, 3)
                    .reshape(n_batch, seq_len, n_state)
                )
                x = x + blk.cross_attn.out(cattn)

                hm = mx.fast.layer_norm(
                    x, blk.mlp_ln.weight, blk.mlp_ln.bias, _LAYER_NORM_EPS
                )
                x = x + blk.mlp2(nn.gelu(blk.mlp1(hm)))

            if cache_len is not None:
                sk = mx.zeros((n_batch, n_head, cache_len, head_dim), dtype=self.dtype)
                sv = mx.zeros((n_batch, n_head, cache_len, head_dim), dtype=self.dtype)
                sk = mx.slice_update(sk, k, start_indices=zero_idx, axes=(2,))
                sv = mx.slice_update(sv, v, start_indices=zero_idx, axes=(2,))
                self_k.append(sk)
                self_v.append(sv)

        x = mx.fast.layer_norm(x, dec.ln.weight, dec.ln.bias, _LAYER_NORM_EPS)
        return x, self_k, self_v, captured_qk

    def _detect_language_from_window(self, window: _EncodedWindow) -> str:
        if not self.model.is_multilingual:
            return "en"
        tokenizer = self.model.get_tokenizer()
        if self._lang_mask_cache is None:
            lang_tokens = tokenizer.all_language_tokens
            lang_codes = tokenizer.all_language_codes
            mask_np = np.full((self.dims.n_vocab,), -np.inf, dtype=np.float32)
            mask_np[list(lang_tokens)] = 0.0
            mask = mx.array(mask_np)
            mx.eval(mask)
            self._lang_mask_cache = (mask, lang_tokens, lang_codes)
        lang_mask, lang_tokens, lang_codes = self._lang_mask_cache
        sot = mx.array([[tokenizer.sot]], dtype=mx.int32)
        hidden, _, _, _ = self._decoder_prefill(sot, window)
        logits = self._project_logits(hidden[0, 0:1])[0].astype(mx.float32) + lang_mask
        best_token = int(mx.argmax(logits, axis=-1).item())
        for token_id, code in zip(lang_tokens, lang_codes):
            if token_id == best_token:
                return code
        return "en"

    def _get_rule_cache(
        self,
        language: str,
        task: str,
        suppress_tokens_spec: str | tuple[int, ...] | None,
        max_initial_timestamp: float | None,
    ) -> _DecoderRuleCache:
        key = (language, task, suppress_tokens_spec, max_initial_timestamp)
        cached = self._rule_cache.get(key)
        if cached is not None:
            return cached

        from mlx_audio.stt.models.whisper.decoding import get_suppress_tokens

        tokenizer = self.model.get_tokenizer(language=language, task=task)
        n_vocab = self.dims.n_vocab
        suppress_np = np.zeros((n_vocab,), dtype=np.float32)
        if suppress_tokens_spec:
            spec_arg: Any = (
                list(suppress_tokens_spec)
                if isinstance(suppress_tokens_spec, tuple)
                else suppress_tokens_spec
            )
            suppress_ids = get_suppress_tokens(tokenizer, spec_arg)
            suppress_np[list(suppress_ids)] = -np.inf
        if tokenizer.no_timestamps is not None:
            suppress_np[tokenizer.no_timestamps] = -np.inf
        suppress_mask = mx.array(suppress_np)

        first_np = np.zeros((n_vocab,), dtype=np.float32)
        blank_ids = tokenizer.encode(" ") + [tokenizer.eot]
        first_np[blank_ids] = -np.inf
        first_np[: tokenizer.timestamp_begin] = -np.inf
        if max_initial_timestamp is not None:
            precision = _CHUNK_LENGTH / self.dims.n_audio_ctx
            max_idx = round(max_initial_timestamp / precision)
            last_allowed = tokenizer.timestamp_begin + max_idx
            first_np[last_allowed + 1 :] = -np.inf
        first_step_mask = mx.array(first_np)
        mx.eval(suppress_mask, first_step_mask)

        entry = _DecoderRuleCache(
            tokenizer=tokenizer,
            suppress_mask=suppress_mask,
            first_step_mask=first_step_mask,
            eot=tokenizer.eot,
            sot=tokenizer.sot,
            timestamp_begin=tokenizer.timestamp_begin,
            no_timestamps=tokenizer.no_timestamps,
            no_speech=tokenizer.no_speech,
            sot_sequence=tuple(tokenizer.sot_sequence),
            sot_sequence_notimestamps=tuple(
                tokenizer.sot_sequence_including_notimestamps
            ),
        )
        self._rule_cache[key] = entry
        return entry

    def _get_compiled_decode_step(
        self,
        cache_len: int,
        use_timestamps: bool,
        greedy: bool,
        use_rep_penalty: bool,
        eot: int,
        timestamp_begin: int,
    ):
        key = (cache_len, use_timestamps, greedy, use_rep_penalty, eot, timestamp_begin)
        cached = self._compiled_dec_steps.get(key)
        if cached is not None:
            return cached

        dec = self.model.decoder
        n_layers = len(dec.blocks)
        n_head = self.dims.n_text_head
        head_dim = self._dec_head_dim
        n_state = self.dims.n_text_state
        scale = self._dec_scale
        dense_layers = self._dense_decoder_layers
        use_metal = self._use_metal_gemv
        dense_lm = self._dense_lm_head
        tok_emb_w = dec.token_embedding.weight if dense_lm else None
        pos_emb = dec.positional_embedding
        ln_w = dec.ln.weight
        ln_b = dec.ln.bias
        kv_arange = (
            self._kv_arange_compact
            if cache_len == _COMPACT_CACHE_THRESHOLD
            else self._kv_arange_full
        )
        vocab_arange = self._vocab_arange
        dtype = self.dtype
        zero_f16 = mx.array(0.0, dtype=dtype)
        neg_inf_f16 = mx.array(-mx.inf, dtype=dtype)
        neg_inf_f32 = mx.array(-mx.inf, dtype=mx.float32)
        zero_f32 = mx.array(0.0, dtype=mx.float32)
        eot_arr = mx.array(eot, dtype=mx.int32)
        ts_begin_arr = mx.array(timestamp_begin, dtype=mx.int32)
        is_ts_const = vocab_arange >= timestamp_begin
        is_text_const = vocab_arange < eot
        not_is_ts_const = ~is_ts_const

        def _forward_layers(
            token_id: mx.array,
            pos: mx.array,
            kv_args: tuple[mx.array, ...],
        ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
            self_k = kv_args[:n_layers]
            self_v = kv_args[n_layers : 2 * n_layers]
            cross_k = kv_args[2 * n_layers : 3 * n_layers]
            cross_v = kv_args[3 * n_layers : 4 * n_layers]

            x = (
                tok_emb_w[token_id]
                if tok_emb_w is not None
                else dec.token_embedding(token_id)
            ) + pos_emb[pos][None, None, :]
            kv_mask = mx.where(kv_arange <= pos, zero_f16, neg_inf_f16)[
                None, None, None, :
            ]
            new_k: list[mx.array] = []
            new_v: list[mx.array] = []

            for idx in range(n_layers):
                if dense_layers is not None:
                    layer = dense_layers[idx]
                    h = mx.fast.layer_norm(
                        x, layer.attn_ln_w, layer.attn_ln_b, _LAYER_NORM_EPS
                    )
                    if use_metal:
                        qkv = gemv_bias(h, layer.w_qkv, layer.b_qkv).reshape(
                            1, 1, 3, n_head, head_dim
                        )
                    else:
                        qkv = (h @ layer.w_qkv.T + layer.b_qkv).reshape(
                            1, 1, 3, n_head, head_dim
                        )
                    q = qkv[:, :, 0].transpose(0, 2, 1, 3)
                    kn = qkv[:, :, 1].transpose(0, 2, 1, 3)
                    vn = qkv[:, :, 2].transpose(0, 2, 1, 3)

                    sk = mx.slice_update(self_k[idx], kn, start_indices=pos, axes=(2,))
                    sv = mx.slice_update(self_v[idx], vn, start_indices=pos, axes=(2,))
                    new_k.append(sk)
                    new_v.append(sv)

                    attn = (
                        mx.fast.scaled_dot_product_attention(
                            q, sk, sv, scale=scale, mask=kv_mask
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(1, 1, n_state)
                    )
                    if use_metal:
                        x = gemv_bias_residual(attn, layer.w_out, layer.b_out, x)
                    else:
                        x = x + (attn @ layer.w_out.T + layer.b_out)

                    hc = mx.fast.layer_norm(
                        x, layer.cross_ln_w, layer.cross_ln_b, _LAYER_NORM_EPS
                    )
                    if use_metal:
                        qc = (
                            gemv_bias(hc, layer.w_cross_q, layer.b_cross_q)
                            .reshape(1, 1, n_head, head_dim)
                            .transpose(0, 2, 1, 3)
                        )
                    else:
                        qc = (
                            (hc @ layer.w_cross_q.T + layer.b_cross_q)
                            .reshape(1, 1, n_head, head_dim)
                            .transpose(0, 2, 1, 3)
                        )
                    cattn = (
                        mx.fast.scaled_dot_product_attention(
                            qc, cross_k[idx], cross_v[idx], scale=scale
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(1, 1, n_state)
                    )
                    if use_metal:
                        x = gemv_bias_residual(
                            cattn, layer.w_cross_out, layer.b_cross_out, x
                        )
                    else:
                        x = x + (cattn @ layer.w_cross_out.T + layer.b_cross_out)

                    hm = mx.fast.layer_norm(
                        x, layer.mlp_ln_w, layer.mlp_ln_b, _LAYER_NORM_EPS
                    )
                    if use_metal:
                        mlp_h = gemv_bias_gelu(hm, layer.w_mlp1, layer.b_mlp1)
                        x = gemv_bias_residual(mlp_h, layer.w_mlp2, layer.b_mlp2, x)
                    else:
                        x = x + (
                            nn.gelu(hm @ layer.w_mlp1.T + layer.b_mlp1) @ layer.w_mlp2.T
                            + layer.b_mlp2
                        )
                else:
                    blk = dec.blocks[idx]
                    h = mx.fast.layer_norm(
                        x, blk.attn_ln.weight, blk.attn_ln.bias, _LAYER_NORM_EPS
                    )
                    q = (
                        blk.attn.query(h)
                        .reshape(1, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    kn = (
                        blk.attn.key(h)
                        .reshape(1, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    vn = (
                        blk.attn.value(h)
                        .reshape(1, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    sk = mx.slice_update(self_k[idx], kn, start_indices=pos, axes=(2,))
                    sv = mx.slice_update(self_v[idx], vn, start_indices=pos, axes=(2,))
                    new_k.append(sk)
                    new_v.append(sv)
                    attn = (
                        mx.fast.scaled_dot_product_attention(
                            q, sk, sv, scale=scale, mask=kv_mask
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(1, 1, n_state)
                    )
                    x = x + blk.attn.out(attn)

                    hc = mx.fast.layer_norm(
                        x,
                        blk.cross_attn_ln.weight,
                        blk.cross_attn_ln.bias,
                        _LAYER_NORM_EPS,
                    )
                    qc = (
                        blk.cross_attn.query(hc)
                        .reshape(1, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    cattn = (
                        mx.fast.scaled_dot_product_attention(
                            qc, cross_k[idx], cross_v[idx], scale=scale
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(1, 1, n_state)
                    )
                    x = x + blk.cross_attn.out(cattn)

                    hm = mx.fast.layer_norm(
                        x, blk.mlp_ln.weight, blk.mlp_ln.bias, _LAYER_NORM_EPS
                    )
                    x = x + blk.mlp2(nn.gelu(blk.mlp1(hm)))

            x = mx.fast.layer_norm(x, ln_w, ln_b, _LAYER_NORM_EPS)
            return x, new_k, new_v

        def _finish_step(
            x: mx.array,
            pos: mx.array,
            last_was_ts: mx.array,
            penult_was_ts: mx.array,
            last_ts: mx.array,
            done: mx.array,
            sum_lp: mx.array,
            suppress_mask: mx.array,
            temperature_arr: mx.array | None,
            seen_mask: mx.array | None,
            rep_penalty_arr: mx.array | None,
            new_k: list[mx.array],
            new_v: list[mx.array],
        ):
            logits = (
                (x.reshape(1, n_state) @ tok_emb_w.T)[0].astype(mx.float32)
                if tok_emb_w is not None
                else dec.token_embedding.as_linear(x.reshape(1, n_state))[0].astype(
                    mx.float32
                )
            ) + suppress_mask

            if (
                use_rep_penalty
                and seen_mask is not None
                and rep_penalty_arr is not None
            ):
                penalized = mx.where(
                    logits > zero_f32,
                    logits / rep_penalty_arr,
                    logits * rep_penalty_arr,
                )
                logits = mx.where(seen_mask, penalized, logits)

            if use_timestamps:
                has_ts = last_ts >= timestamp_begin
                min_allowed_ts = mx.where(
                    has_ts,
                    mx.where((~last_was_ts) | penult_was_ts, last_ts + 1, last_ts),
                    ts_begin_arr,
                )
                rule_invalid = (
                    (last_was_ts & penult_was_ts & is_ts_const)
                    | (last_was_ts & (~penult_was_ts) & is_text_const)
                    | (is_ts_const & (vocab_arange < min_allowed_ts))
                )
                masked_logits = mx.where(rule_invalid, neg_inf_f32, logits)
                force_ts = mx.logsumexp(
                    masked_logits[timestamp_begin:], axis=-1
                ) > mx.max(masked_logits[:timestamp_begin], axis=-1)
                masked_logits = mx.where(
                    force_ts & not_is_ts_const, neg_inf_f32, masked_logits
                )
            else:
                masked_logits = logits

            if greedy or temperature_arr is None:
                next_tok = mx.argmax(masked_logits, axis=-1).astype(mx.int32)
            else:
                next_tok = mx.random.categorical(
                    masked_logits / temperature_arr
                ).astype(mx.int32)

            lse = mx.logsumexp(masked_logits, axis=-1)
            tok_lp = masked_logits[next_tok] - lse

            next_tok = mx.where(done, eot_arr, next_tok)
            new_sum_lp = sum_lp + mx.where(done, zero_f32, tok_lp)
            new_done = done | (next_tok == eot_arr)

            next_is_ts = next_tok >= timestamp_begin
            new_last_ts = mx.where(next_is_ts, next_tok, last_ts)

            if use_rep_penalty and seen_mask is not None:
                new_seen = seen_mask | (vocab_arange == next_tok)
                return (
                    next_tok.reshape(1, 1),
                    pos + 1,
                    next_is_ts,
                    last_was_ts,
                    new_last_ts,
                    new_done,
                    new_sum_lp,
                    new_seen,
                    *new_k,
                    *new_v,
                )
            return (
                next_tok.reshape(1, 1),
                pos + 1,
                next_is_ts,
                last_was_ts,
                new_last_ts,
                new_done,
                new_sum_lp,
                *new_k,
                *new_v,
            )

        if greedy and not use_rep_penalty:

            def _step_fast_greedy(
                token_id: mx.array,
                pos: mx.array,
                last_was_ts: mx.array,
                penult_was_ts: mx.array,
                last_ts: mx.array,
                done: mx.array,
                sum_lp: mx.array,
                suppress_mask: mx.array,
                *kv_args: mx.array,
            ):
                x, new_k, new_v = _forward_layers(token_id, pos, kv_args)
                return _finish_step(
                    x,
                    pos,
                    last_was_ts,
                    penult_was_ts,
                    last_ts,
                    done,
                    sum_lp,
                    suppress_mask,
                    None,
                    None,
                    None,
                    new_k,
                    new_v,
                )

            compiled = mx.compile(_step_fast_greedy)
        elif not use_rep_penalty:

            def _step_fast_sample(
                token_id: mx.array,
                pos: mx.array,
                last_was_ts: mx.array,
                penult_was_ts: mx.array,
                last_ts: mx.array,
                done: mx.array,
                sum_lp: mx.array,
                suppress_mask: mx.array,
                temperature_arr: mx.array,
                *kv_args: mx.array,
            ):
                x, new_k, new_v = _forward_layers(token_id, pos, kv_args)
                return _finish_step(
                    x,
                    pos,
                    last_was_ts,
                    penult_was_ts,
                    last_ts,
                    done,
                    sum_lp,
                    suppress_mask,
                    temperature_arr,
                    None,
                    None,
                    new_k,
                    new_v,
                )

            compiled = mx.compile(
                _step_fast_sample, inputs=mx.random.state, outputs=mx.random.state
            )
        else:

            def _step_with_rep(
                token_id: mx.array,
                pos: mx.array,
                last_was_ts: mx.array,
                penult_was_ts: mx.array,
                last_ts: mx.array,
                done: mx.array,
                sum_lp: mx.array,
                suppress_mask: mx.array,
                temperature_arr: mx.array,
                seen_mask: mx.array,
                rep_penalty_arr: mx.array,
                *kv_args: mx.array,
            ):
                x, new_k, new_v = _forward_layers(token_id, pos, kv_args)
                return _finish_step(
                    x,
                    pos,
                    last_was_ts,
                    penult_was_ts,
                    last_ts,
                    done,
                    sum_lp,
                    suppress_mask,
                    temperature_arr,
                    seen_mask,
                    rep_penalty_arr,
                    new_k,
                    new_v,
                )

            compiled = (
                mx.compile(_step_with_rep)
                if greedy
                else mx.compile(
                    _step_with_rep, inputs=mx.random.state, outputs=mx.random.state
                )
            )

        self._compiled_dec_steps[key] = compiled
        return compiled

    def _decode_window(
        self,
        window: _EncodedWindow,
        rules: _DecoderRuleCache,
        *,
        language: str,
        temperature: float,
        prompt: list[int] | None,
        without_timestamps: bool,
        repetition_penalty: float | None,
        sample_len: int | None,
    ) -> Any:
        from mlx_audio.stt.models.whisper.decoding import (
            DecodingResult,
            compression_ratio,
        )

        n_ctx = self.dims.n_text_ctx
        max_sample_len = sample_len or (n_ctx // 2)
        sot_seq = (
            list(rules.sot_sequence_notimestamps)
            if without_timestamps
            else list(rules.sot_sequence)
        )
        initial_tokens = list(sot_seq)
        if prompt:
            initial_tokens = (
                [rules.tokenizer.sot_prev]
                + list(prompt)[-(n_ctx // 2 - 1) :]
                + initial_tokens
            )
        sample_begin = len(initial_tokens)
        sot_index = initial_tokens.index(rules.sot)
        max_steps = min(max_sample_len, n_ctx - sample_begin)
        if max_steps <= 0:
            return DecodingResult(
                audio_features=window.audio_features[0],
                language=language,
                tokens=[],
                text="",
                avg_logprob=0.0,
                no_speech_prob=float("nan"),
                temperature=temperature,
                compression_ratio=1.0,
            )

        cache_len = (
            _COMPACT_CACHE_THRESHOLD
            if sample_begin + max_steps <= _COMPACT_CACHE_THRESHOLD
            else n_ctx
        )

        init_arr = mx.array([initial_tokens], dtype=mx.int32)
        hidden, self_k, self_v, _ = self._decoder_prefill(
            init_arr, window, cache_len=cache_len
        )

        if rules.no_speech is not None and sot_index != sample_begin - 1:
            selected_hidden = mx.stack(
                [hidden[0, sot_index], hidden[0, sample_begin - 1]], axis=0
            )
            pair_logits = self._project_logits(selected_hidden).astype(mx.float32)
            sot_logits = pair_logits[0]
            logits0 = pair_logits[1]
        else:
            last_logits = self._project_logits(
                hidden[0, sample_begin - 1 : sample_begin]
            )[0].astype(mx.float32)
            sot_logits = last_logits
            logits0 = last_logits

        if rules.no_speech is not None:
            no_speech_prob_arr = mx.softmax(sot_logits, axis=-1)[rules.no_speech]
        else:
            no_speech_prob_arr = mx.array(float("nan"), dtype=mx.float32)

        use_rep = repetition_penalty is not None
        if use_rep:
            seen_np = np.zeros((self.dims.n_vocab,), dtype=bool)
            for tok in initial_tokens:
                if 0 <= tok < self.dims.n_vocab:
                    seen_np[tok] = True
            seen_mask = mx.array(seen_np)
            rep_pen_arr = mx.array(float(repetition_penalty), dtype=mx.float32)
        else:
            seen_mask = mx.zeros((1,), dtype=mx.bool_)
            rep_pen_arr = mx.array(1.0, dtype=mx.float32)

        step0_logits = logits0 + rules.suppress_mask
        if use_rep:
            pen0 = mx.where(
                step0_logits > 0.0,
                step0_logits / rep_pen_arr,
                step0_logits * rep_pen_arr,
            )
            step0_logits = mx.where(seen_mask, pen0, step0_logits)
        if not without_timestamps:
            step0_logits = step0_logits + rules.first_step_mask
        else:
            blank_mask_np = np.zeros((self.dims.n_vocab,), dtype=np.float32)
            blank_mask_np[rules.tokenizer.encode(" ") + [rules.eot]] = -np.inf
            step0_logits = step0_logits + mx.array(blank_mask_np)

        greedy = temperature == 0.0
        temp_arr = mx.array(float(temperature) if not greedy else 1.0, dtype=mx.float32)
        if greedy:
            tok0 = mx.argmax(step0_logits, axis=-1).astype(mx.int32)
        else:
            tok0 = mx.random.categorical(step0_logits / temp_arr).astype(mx.int32)
        lse0 = mx.logsumexp(step0_logits, axis=-1)
        sum_lp = step0_logits[tok0] - lse0

        eot_arr = mx.array(rules.eot, dtype=mx.int32)
        ts_begin_arr = mx.array(rules.timestamp_begin, dtype=mx.int32)
        done = tok0 == eot_arr
        last_was_ts = tok0 >= ts_begin_arr
        penult_was_ts = mx.array(True)
        last_ts = mx.where(
            last_was_ts, tok0, mx.array(rules.timestamp_begin - 1, dtype=mx.int32)
        )
        if use_rep:
            seen_mask = seen_mask | (self._vocab_arange == tok0)

        generated: list[mx.array] = [tok0]
        cur_tok = tok0.reshape(1, 1)
        pos = mx.array(sample_begin, dtype=mx.int32)

        step_fn = self._get_compiled_decode_step(
            cache_len=cache_len,
            use_timestamps=not without_timestamps,
            greedy=greedy,
            use_rep_penalty=use_rep,
            eot=rules.eot,
            timestamp_begin=rules.timestamp_begin,
        )
        n_layers = len(self.model.decoder.blocks)
        prev_done: mx.array | None = done
        mx.async_eval(cur_tok, done, sum_lp, no_speech_prob_arr, *self_k, *self_v)

        step = 1
        while step < max_steps:
            chunk_size = 2 if step < 8 else (4 if step < 32 else 8)
            chunk_end = min(max_steps, step + chunk_size)
            for _ in range(step, chunk_end):
                if greedy and not use_rep:
                    out = step_fn(
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        rules.suppress_mask,
                        *self_k,
                        *self_v,
                        *window.cross_k,
                        *window.cross_v,
                    )
                    (
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                    ) = out[:7]
                    self_k = list(out[7 : 7 + n_layers])
                    self_v = list(out[7 + n_layers : 7 + 2 * n_layers])
                elif not use_rep:
                    out = step_fn(
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        rules.suppress_mask,
                        temp_arr,
                        *self_k,
                        *self_v,
                        *window.cross_k,
                        *window.cross_v,
                    )
                    (
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                    ) = out[:7]
                    self_k = list(out[7 : 7 + n_layers])
                    self_v = list(out[7 + n_layers : 7 + 2 * n_layers])
                else:
                    out = step_fn(
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        rules.suppress_mask,
                        temp_arr,
                        seen_mask,
                        rep_pen_arr,
                        *self_k,
                        *self_v,
                        *window.cross_k,
                        *window.cross_v,
                    )
                    (
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        seen_mask,
                    ) = out[:8]
                    self_k = list(out[8 : 8 + n_layers])
                    self_v = list(out[8 + n_layers : 8 + 2 * n_layers])
                generated.append(cur_tok[0, 0])
            mx.async_eval(cur_tok, done, sum_lp, *self_k, *self_v)
            if prev_done is not None and bool(prev_done.item()):
                break
            prev_done = done
            step = chunk_end

        stacked = mx.stack(generated, axis=0)
        mx.eval(stacked, sum_lp, no_speech_prob_arr)
        raw_tokens = stacked.tolist()
        if rules.eot in raw_tokens:
            tokens_out = raw_tokens[: raw_tokens.index(rules.eot)]
        else:
            tokens_out = raw_tokens

        text = rules.tokenizer.decode(tokens_out).strip()
        avg_logprob = float(sum_lp.item()) / (len(tokens_out) + 1)
        no_speech_prob = float(no_speech_prob_arr.item())
        return DecodingResult(
            audio_features=window.audio_features[0],
            language=language,
            tokens=tokens_out,
            text=text,
            avg_logprob=avg_logprob,
            no_speech_prob=no_speech_prob,
            temperature=temperature,
            compression_ratio=compression_ratio(text),
        )

    def _get_vad_model(self) -> Any | None:
        if self._vad_model is None and self._vad_loader is not None:
            self._vad_model = self._vad_loader()
        return self._vad_model

    def _get_compiled_batch_decode_step(
        self,
        *,
        cache_len: int,
        use_timestamps: bool,
        greedy: bool,
        use_rep_penalty: bool,
        eot: int,
        timestamp_begin: int,
    ):
        key = (
            cache_len,
            use_timestamps,
            greedy,
            use_rep_penalty,
            eot,
            timestamp_begin,
        )
        cached = self._compiled_batch_dec_steps.get(key)
        if cached is not None:
            return cached

        dec = self.model.decoder
        n_layers = len(dec.blocks)
        n_head = self.dims.n_text_head
        head_dim = self._dec_head_dim
        n_state = self.dims.n_text_state
        scale = self._dec_scale
        dtype = self.dtype
        kv_arange = (
            self._kv_arange_compact
            if cache_len == _COMPACT_CACHE_THRESHOLD
            else self._kv_arange_full
        )
        vocab_arange = self._vocab_arange
        is_ts_const = vocab_arange >= timestamp_begin
        not_is_ts_const = ~is_ts_const
        is_text_const = vocab_arange < eot
        zero_dtype = mx.array(0.0, dtype=dtype)
        neg_inf_dtype = mx.array(-np.inf, dtype=dtype)
        neg_inf_f32 = mx.array(-np.inf, dtype=mx.float32)
        zero_f32 = mx.array(0.0, dtype=mx.float32)
        eot_arr = mx.array(eot, dtype=mx.int32)
        ts_begin_arr = mx.array(timestamp_begin, dtype=mx.int32)
        dense_layers = self._dense_decoder_layers
        pos_emb = dec.positional_embedding
        ln_w = dec.ln.weight
        ln_b = dec.ln.bias
        tok_emb_w = dec.token_embedding.weight if self._dense_lm_head else None

        def _forward_layers(
            token_id: mx.array,
            pos: mx.array,
            kv_args: tuple[mx.array, ...],
        ) -> tuple[mx.array, list[mx.array], list[mx.array]]:
            n_batch = token_id.shape[0]
            self_k = kv_args[:n_layers]
            self_v = kv_args[n_layers : 2 * n_layers]
            cross_k = kv_args[2 * n_layers : 3 * n_layers]
            cross_v = kv_args[3 * n_layers : 4 * n_layers]

            x = dec.token_embedding(token_id) + pos_emb[pos].reshape(1, 1, n_state)
            attn_mask = mx.where(kv_arange <= pos, zero_dtype, neg_inf_dtype).reshape(
                1, 1, 1, cache_len
            )

            new_k: list[mx.array] = []
            new_v: list[mx.array] = []

            if dense_layers is not None:
                for idx in range(n_layers):
                    layer = dense_layers[idx]
                    h = mx.fast.layer_norm(
                        x, layer.attn_ln_w, layer.attn_ln_b, _LAYER_NORM_EPS
                    )
                    qkv = (h @ layer.w_qkv.T + layer.b_qkv).reshape(
                        n_batch, 1, 3, n_head, head_dim
                    )
                    q = qkv[:, :, 0].transpose(0, 2, 1, 3)
                    k = qkv[:, :, 1].transpose(0, 2, 1, 3)
                    v = qkv[:, :, 2].transpose(0, 2, 1, 3)
                    sk = mx.slice_update(self_k[idx], k, start_indices=pos, axes=(2,))
                    sv = mx.slice_update(self_v[idx], v, start_indices=pos, axes=(2,))
                    new_k.append(sk)
                    new_v.append(sv)
                    attn = (
                        mx.fast.scaled_dot_product_attention(
                            q, sk, sv, scale=scale, mask=attn_mask
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(n_batch, 1, n_state)
                    )
                    x = x + (attn @ layer.w_out.T + layer.b_out)

                    hc = mx.fast.layer_norm(
                        x, layer.cross_ln_w, layer.cross_ln_b, _LAYER_NORM_EPS
                    )
                    qc = (
                        (hc @ layer.w_cross_q.T + layer.b_cross_q)
                        .reshape(n_batch, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    cattn = (
                        mx.fast.scaled_dot_product_attention(
                            qc, cross_k[idx], cross_v[idx], scale=scale
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(n_batch, 1, n_state)
                    )
                    x = x + (cattn @ layer.w_cross_out.T + layer.b_cross_out)

                    hm = mx.fast.layer_norm(
                        x, layer.mlp_ln_w, layer.mlp_ln_b, _LAYER_NORM_EPS
                    )
                    x = x + (
                        nn.gelu(hm @ layer.w_mlp1.T + layer.b_mlp1) @ layer.w_mlp2.T
                        + layer.b_mlp2
                    )
            else:
                for idx, blk in enumerate(dec.blocks):
                    h = mx.fast.layer_norm(
                        x, blk.attn_ln.weight, blk.attn_ln.bias, _LAYER_NORM_EPS
                    )
                    q = (
                        blk.attn.query(h)
                        .reshape(n_batch, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    k = (
                        blk.attn.key(h)
                        .reshape(n_batch, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    v = (
                        blk.attn.value(h)
                        .reshape(n_batch, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    sk = mx.slice_update(self_k[idx], k, start_indices=pos, axes=(2,))
                    sv = mx.slice_update(self_v[idx], v, start_indices=pos, axes=(2,))
                    new_k.append(sk)
                    new_v.append(sv)
                    attn = (
                        mx.fast.scaled_dot_product_attention(
                            q, sk, sv, scale=scale, mask=attn_mask
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(n_batch, 1, n_state)
                    )
                    x = x + blk.attn.out(attn)

                    hc = mx.fast.layer_norm(
                        x,
                        blk.cross_attn_ln.weight,
                        blk.cross_attn_ln.bias,
                        _LAYER_NORM_EPS,
                    )
                    qc = (
                        blk.cross_attn.query(hc)
                        .reshape(n_batch, 1, n_head, head_dim)
                        .transpose(0, 2, 1, 3)
                    )
                    cattn = (
                        mx.fast.scaled_dot_product_attention(
                            qc, cross_k[idx], cross_v[idx], scale=scale
                        )
                        .transpose(0, 2, 1, 3)
                        .reshape(n_batch, 1, n_state)
                    )
                    x = x + blk.cross_attn.out(cattn)

                    hm = mx.fast.layer_norm(
                        x, blk.mlp_ln.weight, blk.mlp_ln.bias, _LAYER_NORM_EPS
                    )
                    x = x + blk.mlp2(nn.gelu(blk.mlp1(hm)))

            x = mx.fast.layer_norm(x, ln_w, ln_b, _LAYER_NORM_EPS)
            return x, new_k, new_v

        def _finish_step(
            x: mx.array,
            pos: mx.array,
            last_was_ts: mx.array,
            penult_was_ts: mx.array,
            last_ts: mx.array,
            done: mx.array,
            sum_lp: mx.array,
            suppress_mask: mx.array,
            temperature_arr: mx.array | None,
            seen_mask: mx.array | None,
            rep_penalty_arr: mx.array | None,
            new_k: list[mx.array],
            new_v: list[mx.array],
        ):
            hidden_rows = x[:, 0, :]
            logits = (
                (hidden_rows @ tok_emb_w.T).astype(mx.float32)
                if tok_emb_w is not None
                else dec.token_embedding.as_linear(hidden_rows).astype(mx.float32)
            ) + suppress_mask[None, :]

            if (
                use_rep_penalty
                and seen_mask is not None
                and rep_penalty_arr is not None
            ):
                penalized = mx.where(
                    logits > zero_f32,
                    logits / rep_penalty_arr,
                    logits * rep_penalty_arr,
                )
                logits = mx.where(seen_mask, penalized, logits)

            if use_timestamps:
                has_ts = (last_ts >= timestamp_begin)[:, None]
                min_allowed_ts = mx.where(
                    has_ts,
                    mx.where(
                        (~last_was_ts[:, None]) | penult_was_ts[:, None],
                        last_ts[:, None] + 1,
                        last_ts[:, None],
                    ),
                    ts_begin_arr,
                )
                rule_invalid = (
                    ((last_was_ts & penult_was_ts)[:, None] & is_ts_const[None, :])
                    | (
                        (last_was_ts & (~penult_was_ts))[:, None]
                        & is_text_const[None, :]
                    )
                    | (is_ts_const[None, :] & (vocab_arange[None, :] < min_allowed_ts))
                )
                masked_logits = mx.where(rule_invalid, neg_inf_f32, logits)
                force_ts = mx.logsumexp(
                    masked_logits[:, timestamp_begin:], axis=-1, keepdims=True
                ) > mx.max(masked_logits[:, :timestamp_begin], axis=-1, keepdims=True)
                masked_logits = mx.where(
                    force_ts & not_is_ts_const[None, :], neg_inf_f32, masked_logits
                )
            else:
                masked_logits = logits

            if greedy or temperature_arr is None:
                next_tok = mx.argmax(masked_logits, axis=-1).astype(mx.int32)
            else:
                next_tok = mx.random.categorical(
                    masked_logits / temperature_arr
                ).astype(mx.int32)

            lse = mx.logsumexp(masked_logits, axis=-1)
            tok_lp = (
                mx.take_along_axis(masked_logits, next_tok[:, None], axis=-1)[:, 0]
                - lse
            )

            next_tok = mx.where(done, eot_arr, next_tok)
            new_sum_lp = sum_lp + mx.where(done, zero_f32, tok_lp)
            new_done = done | (next_tok == eot_arr)

            next_is_ts = next_tok >= timestamp_begin
            new_last_ts = mx.where(next_is_ts, next_tok, last_ts)

            if use_rep_penalty and seen_mask is not None:
                new_seen = seen_mask | (vocab_arange[None, :] == next_tok[:, None])
                return (
                    next_tok[:, None],
                    pos + 1,
                    next_is_ts,
                    last_was_ts,
                    new_last_ts,
                    new_done,
                    new_sum_lp,
                    new_seen,
                    *new_k,
                    *new_v,
                )
            return (
                next_tok[:, None],
                pos + 1,
                next_is_ts,
                last_was_ts,
                new_last_ts,
                new_done,
                new_sum_lp,
                *new_k,
                *new_v,
            )

        if greedy and not use_rep_penalty:

            def _batch_step_fast_greedy(
                token_id: mx.array,
                pos: mx.array,
                last_was_ts: mx.array,
                penult_was_ts: mx.array,
                last_ts: mx.array,
                done: mx.array,
                sum_lp: mx.array,
                suppress_mask: mx.array,
                *kv_args: mx.array,
            ):
                x, new_k, new_v = _forward_layers(token_id, pos, kv_args)
                return _finish_step(
                    x,
                    pos,
                    last_was_ts,
                    penult_was_ts,
                    last_ts,
                    done,
                    sum_lp,
                    suppress_mask,
                    None,
                    None,
                    None,
                    new_k,
                    new_v,
                )

            compiled = mx.compile(_batch_step_fast_greedy)
        elif not use_rep_penalty:

            def _batch_step_fast_sample(
                token_id: mx.array,
                pos: mx.array,
                last_was_ts: mx.array,
                penult_was_ts: mx.array,
                last_ts: mx.array,
                done: mx.array,
                sum_lp: mx.array,
                suppress_mask: mx.array,
                temperature_arr: mx.array,
                *kv_args: mx.array,
            ):
                x, new_k, new_v = _forward_layers(token_id, pos, kv_args)
                return _finish_step(
                    x,
                    pos,
                    last_was_ts,
                    penult_was_ts,
                    last_ts,
                    done,
                    sum_lp,
                    suppress_mask,
                    temperature_arr,
                    None,
                    None,
                    new_k,
                    new_v,
                )

            compiled = mx.compile(
                _batch_step_fast_sample, inputs=mx.random.state, outputs=mx.random.state
            )
        else:

            def _batch_step_with_rep(
                token_id: mx.array,
                pos: mx.array,
                last_was_ts: mx.array,
                penult_was_ts: mx.array,
                last_ts: mx.array,
                done: mx.array,
                sum_lp: mx.array,
                suppress_mask: mx.array,
                temperature_arr: mx.array,
                seen_mask: mx.array,
                rep_penalty_arr: mx.array,
                *kv_args: mx.array,
            ):
                x, new_k, new_v = _forward_layers(token_id, pos, kv_args)
                return _finish_step(
                    x,
                    pos,
                    last_was_ts,
                    penult_was_ts,
                    last_ts,
                    done,
                    sum_lp,
                    suppress_mask,
                    temperature_arr,
                    seen_mask,
                    rep_penalty_arr,
                    new_k,
                    new_v,
                )

            compiled = (
                mx.compile(_batch_step_with_rep)
                if greedy
                else mx.compile(
                    _batch_step_with_rep,
                    inputs=mx.random.state,
                    outputs=mx.random.state,
                )
            )

        self._compiled_batch_dec_steps[key] = compiled
        return compiled

    def _decode_windows_batch(
        self,
        window: _EncodedWindow,
        rules: _DecoderRuleCache,
        *,
        language: str,
        temperature: float,
        prompt: list[int] | None,
        without_timestamps: bool,
        repetition_penalty: float | None,
        sample_len: int | None,
    ) -> list[Any]:
        from mlx_audio.stt.models.whisper.decoding import (
            DecodingResult,
            compression_ratio,
        )

        n_batch = int(window.audio_features.shape[0])
        if n_batch == 1:
            return [
                self._decode_window(
                    window,
                    rules,
                    language=language,
                    temperature=temperature,
                    prompt=prompt,
                    without_timestamps=without_timestamps,
                    repetition_penalty=repetition_penalty,
                    sample_len=sample_len,
                )
            ]

        n_ctx = self.dims.n_text_ctx
        max_sample_len = sample_len or (n_ctx // 2)
        sot_seq = (
            list(rules.sot_sequence_notimestamps)
            if without_timestamps
            else list(rules.sot_sequence)
        )
        initial_tokens = list(sot_seq)
        if prompt:
            initial_tokens = (
                [rules.tokenizer.sot_prev]
                + list(prompt)[-(n_ctx // 2 - 1) :]
                + initial_tokens
            )
        sample_begin = len(initial_tokens)
        sot_index = initial_tokens.index(rules.sot)
        max_steps = min(max_sample_len, n_ctx - sample_begin)
        if max_steps <= 0:
            return [
                DecodingResult(
                    audio_features=window.audio_features[row],
                    language=language,
                    tokens=[],
                    text="",
                    avg_logprob=0.0,
                    no_speech_prob=float("nan"),
                    temperature=temperature,
                    compression_ratio=1.0,
                )
                for row in range(n_batch)
            ]

        cache_len = (
            _COMPACT_CACHE_THRESHOLD
            if sample_begin + max_steps <= _COMPACT_CACHE_THRESHOLD
            else n_ctx
        )

        init_arr = mx.repeat(
            mx.array([initial_tokens], dtype=mx.int32), n_batch, axis=0
        )
        hidden, self_k, self_v, _ = self._decoder_prefill(
            init_arr, window, cache_len=cache_len
        )

        if rules.no_speech is not None and sot_index != sample_begin - 1:
            selected_hidden = mx.stack(
                [hidden[:, sot_index, :], hidden[:, sample_begin - 1, :]], axis=1
            )
            pair_logits = self._project_logits(selected_hidden).astype(mx.float32)
            sot_logits = pair_logits[:, 0, :]
            logits0 = pair_logits[:, 1, :]
        else:
            last_logits = self._project_logits(hidden[:, sample_begin - 1, :]).astype(
                mx.float32
            )
            sot_logits = last_logits
            logits0 = last_logits

        if rules.no_speech is not None:
            no_speech_prob_arr = mx.softmax(sot_logits, axis=-1)[:, rules.no_speech]
        else:
            no_speech_prob_arr = mx.full((n_batch,), float("nan"), dtype=mx.float32)

        use_rep = repetition_penalty is not None
        if use_rep:
            seen_np = np.zeros((n_batch, self.dims.n_vocab), dtype=bool)
            for tok in initial_tokens:
                if 0 <= tok < self.dims.n_vocab:
                    seen_np[:, tok] = True
            seen_mask = mx.array(seen_np)
            rep_pen_arr = mx.array(float(repetition_penalty), dtype=mx.float32)
        else:
            seen_mask = mx.zeros((n_batch, 1), dtype=mx.bool_)
            rep_pen_arr = mx.array(1.0, dtype=mx.float32)

        step0_logits = logits0 + rules.suppress_mask[None, :]
        if use_rep:
            pen0 = mx.where(
                step0_logits > 0.0,
                step0_logits / rep_pen_arr,
                step0_logits * rep_pen_arr,
            )
            step0_logits = mx.where(seen_mask, pen0, step0_logits)
        if not without_timestamps:
            step0_logits = step0_logits + rules.first_step_mask[None, :]
        else:
            blank_mask_np = np.zeros((self.dims.n_vocab,), dtype=np.float32)
            blank_mask_np[rules.tokenizer.encode(" ") + [rules.eot]] = -np.inf
            step0_logits = step0_logits + mx.array(blank_mask_np)[None, :]

        greedy = temperature == 0.0
        temp_arr = mx.array(float(temperature) if not greedy else 1.0, dtype=mx.float32)
        if greedy:
            tok0 = mx.argmax(step0_logits, axis=-1).astype(mx.int32)
        else:
            tok0 = mx.random.categorical(step0_logits / temp_arr).astype(mx.int32)
        lse0 = mx.logsumexp(step0_logits, axis=-1)
        sum_lp = mx.take_along_axis(step0_logits, tok0[:, None], axis=-1)[:, 0] - lse0

        eot_arr = mx.array(rules.eot, dtype=mx.int32)
        ts_begin_arr = mx.array(rules.timestamp_begin, dtype=mx.int32)
        done = tok0 == eot_arr
        last_was_ts = tok0 >= ts_begin_arr
        penult_was_ts = mx.ones((n_batch,), dtype=mx.bool_)
        last_ts = mx.where(
            last_was_ts,
            tok0,
            mx.full((n_batch,), rules.timestamp_begin - 1, dtype=mx.int32),
        )
        if use_rep:
            seen_mask = seen_mask | (self._vocab_arange[None, :] == tok0[:, None])

        generated: list[mx.array] = [tok0]
        cur_tok = tok0[:, None]
        pos = mx.array(sample_begin, dtype=mx.int32)

        step_fn = self._get_compiled_batch_decode_step(
            cache_len=cache_len,
            use_timestamps=not without_timestamps,
            greedy=greedy,
            use_rep_penalty=use_rep,
            eot=rules.eot,
            timestamp_begin=rules.timestamp_begin,
        )
        n_layers = len(self.model.decoder.blocks)
        prev_done: mx.array | None = done
        mx.async_eval(cur_tok, done, sum_lp, no_speech_prob_arr, *self_k, *self_v)

        step = 1
        while step < max_steps:
            chunk_size = 2 if step < 8 else (4 if step < 32 else 8)
            chunk_end = min(max_steps, step + chunk_size)
            for _ in range(step, chunk_end):
                if greedy and not use_rep:
                    out = step_fn(
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        rules.suppress_mask,
                        *self_k,
                        *self_v,
                        *window.cross_k,
                        *window.cross_v,
                    )
                    (
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                    ) = out[:7]
                    self_k = list(out[7 : 7 + n_layers])
                    self_v = list(out[7 + n_layers : 7 + 2 * n_layers])
                elif not use_rep:
                    out = step_fn(
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        rules.suppress_mask,
                        temp_arr,
                        *self_k,
                        *self_v,
                        *window.cross_k,
                        *window.cross_v,
                    )
                    (
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                    ) = out[:7]
                    self_k = list(out[7 : 7 + n_layers])
                    self_v = list(out[7 + n_layers : 7 + 2 * n_layers])
                else:
                    out = step_fn(
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        rules.suppress_mask,
                        temp_arr,
                        seen_mask,
                        rep_pen_arr,
                        *self_k,
                        *self_v,
                        *window.cross_k,
                        *window.cross_v,
                    )
                    (
                        cur_tok,
                        pos,
                        last_was_ts,
                        penult_was_ts,
                        last_ts,
                        done,
                        sum_lp,
                        seen_mask,
                    ) = out[:8]
                    self_k = list(out[8 : 8 + n_layers])
                    self_v = list(out[8 + n_layers : 8 + 2 * n_layers])
                generated.append(cur_tok[:, 0])
            mx.async_eval(cur_tok, done, sum_lp, *self_k, *self_v)
            if prev_done is not None and bool(mx.all(prev_done).item()):
                break
            prev_done = done
            step = chunk_end

        stacked = mx.stack(generated, axis=1)
        mx.eval(stacked, sum_lp, no_speech_prob_arr)
        raw_rows = stacked.tolist()
        sum_lps = sum_lp.tolist()
        no_speech_probs = no_speech_prob_arr.tolist()
        results: list[Any] = []
        for row, raw_tokens in enumerate(raw_rows):
            if rules.eot in raw_tokens:
                tokens_out = raw_tokens[: raw_tokens.index(rules.eot)]
            else:
                tokens_out = raw_tokens
            text = rules.tokenizer.decode(tokens_out).strip()
            avg_logprob = float(sum_lps[row]) / (len(tokens_out) + 1)
            results.append(
                DecodingResult(
                    audio_features=window.audio_features[row],
                    language=language,
                    tokens=tokens_out,
                    text=text,
                    avg_logprob=avg_logprob,
                    no_speech_prob=float(no_speech_probs[row]),
                    temperature=temperature,
                    compression_ratio=compression_ratio(text),
                )
            )
        return results

    def _decode_batch_with_fallback(
        self,
        window: _EncodedWindow,
        rules: _DecoderRuleCache,
        *,
        language: str,
        temperatures: Sequence[float],
        prompt: list[int] | None,
        without_timestamps: bool,
        repetition_penalty: float | None,
        sample_len: int | None,
        compression_ratio_threshold: float | None,
        logprob_threshold: float | None,
        no_speech_threshold: float | None,
    ) -> list[Any]:
        n_batch = int(window.audio_features.shape[0])
        results: list[Any] = [None] * n_batch
        pending = list(range(n_batch))
        for temp in temperatures:
            sub_window = window.take(pending)
            decoded = self._decode_windows_batch(
                sub_window,
                rules,
                language=language,
                temperature=temp,
                prompt=prompt,
                without_timestamps=without_timestamps,
                repetition_penalty=repetition_penalty,
                sample_len=sample_len,
            )
            retry: list[int] = []
            for idx, decode_result in zip(pending, decoded, strict=True):
                results[idx] = decode_result
                needs_fallback = False
                if (
                    compression_ratio_threshold is not None
                    and decode_result.compression_ratio > compression_ratio_threshold
                ):
                    needs_fallback = True
                if (
                    logprob_threshold is not None
                    and decode_result.avg_logprob < logprob_threshold
                ):
                    needs_fallback = True
                if (
                    no_speech_threshold is not None
                    and decode_result.no_speech_prob > no_speech_threshold
                    and logprob_threshold is not None
                    and decode_result.avg_logprob < logprob_threshold
                ):
                    needs_fallback = False
                if needs_fallback:
                    retry.append(idx)
            pending = retry
            if not pending:
                break
        return results

    @staticmethod
    def _chunk_segments(
        tokenizer: Any,
        *,
        chunk: SpeechChunk,
        frames: int,
        result: Any,
        time_precision: float,
    ) -> list[dict[str, Any]]:
        seek = round(chunk.start / _HOP_LENGTH)
        offset = chunk.start / _SAMPLE_RATE
        duration = frames * _HOP_LENGTH / _SAMPLE_RATE
        begin = tokenizer.timestamp_begin
        tokens = np.array(result.tokens, dtype=np.int64)
        is_timestamp = tokens >= begin
        single_timestamp_ending = is_timestamp[-2:].tolist() == [False, True]
        consecutive = (
            np.where(np.logical_and(is_timestamp[:-1], is_timestamp[1:]))[0] + 1
        )

        def make_segment(
            start: float, end: float, seg_tokens: np.ndarray
        ) -> dict[str, Any]:
            token_list = seg_tokens.tolist()
            text_tokens = [token for token in token_list if token < tokenizer.eot]
            return {
                "seek": seek,
                "start": float(start),
                "end": float(end),
                "text": tokenizer.decode(text_tokens),
                "tokens": token_list,
                "temperature": result.temperature,
                "avg_logprob": result.avg_logprob,
                "compression_ratio": result.compression_ratio,
                "no_speech_prob": result.no_speech_prob,
            }

        segments: list[dict[str, Any]] = []
        if len(consecutive) > 0:
            slices = consecutive.tolist()
            if single_timestamp_ending:
                slices.append(len(tokens))
            last_slice = 0
            for current_slice in slices:
                sliced = tokens[last_slice:current_slice]
                segments.append(
                    make_segment(
                        offset + (int(sliced[0]) - begin) * time_precision,
                        offset + (int(sliced[-1]) - begin) * time_precision,
                        sliced,
                    )
                )
                last_slice = current_slice
            rest = tokens[last_slice:]
            if not single_timestamp_ending and np.any(rest < tokenizer.eot):
                start = (
                    (int(rest[0]) - begin) * time_precision
                    if rest[0] >= begin
                    else segments[-1]["end"] - offset
                )
                segments.append(make_segment(offset + start, offset + duration, rest))
        else:
            end = duration
            timestamps = tokens[is_timestamp]
            if len(timestamps) > 0 and int(timestamps[-1]) != begin:
                end = (int(timestamps[-1]) - begin) * time_precision
            segments.append(make_segment(offset, offset + end, tokens))
        return segments

    def _generate_chunked(
        self,
        samples: np.ndarray,
        *,
        vad_model: Any,
        language: str | None,
        task: str,
        temperatures: Sequence[float],
        initial_prompt: str | None,
        without_timestamps: bool,
        word_timestamps: bool,
        prepend_punctuations: str,
        append_punctuations: str,
        suppress_spec: str | tuple[int, ...] | None,
        max_init_ts: float | None,
        repetition_penalty: float | None,
        sample_len: int | None,
        compression_ratio_threshold: float | None,
        logprob_threshold: float | None,
        no_speech_threshold: float | None,
    ) -> Any:
        from mlx_audio.stt.models.whisper.whisper import STTOutput

        chunks = speech_chunks(vad_model, samples)
        if not chunks:
            resolved_language = language
            if resolved_language is None:
                if not self.model.is_multilingual:
                    resolved_language = "en"
                else:
                    mel_head = self.log_mel_spectrogram(
                        samples[:_N_SAMPLES], padding=_N_SAMPLES
                    )
                    head_frames = min(
                        _N_FRAMES, max(0, int(mel_head.shape[-2]) - _N_FRAMES)
                    )
                    mel_window = _pad_or_trim(
                        mel_head[:head_frames], _N_FRAMES, axis=-2
                    ).astype(self.dtype)
                    resolved_language = self._detect_language_from_window(
                        self.encode_window(mel_window)
                    )
            return STTOutput(text="", segments=[], language=resolved_language)

        input_stride = _N_FRAMES // self.dims.n_audio_ctx
        time_precision = input_stride * _HOP_LENGTH / _SAMPLE_RATE
        rules: _DecoderRuleCache | None = None
        tokenizer: Any | None = None
        prompt_tokens: list[int] | None = None
        resolved_language = language
        all_segments: list[dict[str, Any]] = []
        last_speech_timestamp = 0.0

        for group_start in range(0, len(chunks), self._vad_batch_size):
            group = chunks[group_start : group_start + self._vad_batch_size]
            mel_windows: list[mx.array] = []
            frame_counts: list[int] = []
            for chunk in group:
                mel = self.log_mel_spectrogram(
                    samples[chunk.start : chunk.end], padding=_N_SAMPLES
                )
                count = min(_N_FRAMES, max(0, int(mel.shape[-2]) - _N_FRAMES))
                mel_windows.append(
                    _pad_or_trim(mel[:count], _N_FRAMES, axis=-2).astype(self.dtype)
                )
                frame_counts.append(count)
            encoded_batch = self.encode_window(mx.stack(mel_windows, axis=0))
            mx.eval(
                encoded_batch.audio_features,
                *encoded_batch.cross_k,
                *encoded_batch.cross_v,
            )

            if rules is None:
                if resolved_language is None:
                    if not self.model.is_multilingual:
                        resolved_language = "en"
                    else:
                        resolved_language = self._detect_language_from_window(
                            encoded_batch.slice(0)
                        )
                rules = self._get_rule_cache(
                    resolved_language, task, suppress_spec, max_init_ts
                )
                tokenizer = rules.tokenizer
                if initial_prompt is not None:
                    prompt_tokens = tokenizer.encode(" " + initial_prompt.strip())

            assert resolved_language is not None and tokenizer is not None
            results = self._decode_batch_with_fallback(
                encoded_batch,
                rules,
                language=resolved_language,
                temperatures=temperatures,
                prompt=prompt_tokens,
                without_timestamps=without_timestamps,
                repetition_penalty=repetition_penalty,
                sample_len=sample_len,
                compression_ratio_threshold=compression_ratio_threshold,
                logprob_threshold=logprob_threshold,
                no_speech_threshold=no_speech_threshold,
            )

            for index, (chunk, frames, result) in enumerate(
                zip(group, frame_counts, results, strict=True)
            ):
                if no_speech_threshold is not None:
                    should_skip = result.no_speech_prob > no_speech_threshold
                    if (
                        logprob_threshold is not None
                        and result.avg_logprob > logprob_threshold
                    ):
                        should_skip = False
                    if should_skip:
                        continue
                current = self._chunk_segments(
                    tokenizer,
                    chunk=chunk,
                    frames=frames,
                    result=result,
                    time_precision=time_precision,
                )
                if word_timestamps and current:
                    self._add_word_timestamps(
                        segments=current,
                        window=encoded_batch.slice(index),
                        tokenizer=tokenizer,
                        num_frames=frames,
                        prepend_punctuations=prepend_punctuations,
                        append_punctuations=append_punctuations,
                        last_speech_timestamp=last_speech_timestamp,
                    )
                    words = [
                        word for segment in current for word in segment.get("words", [])
                    ]
                    if words:
                        last_speech_timestamp = float(words[-1]["end"])
                for segment in current:
                    if (
                        segment["start"] == segment["end"]
                        or not segment["text"].strip()
                    ):
                        segment["text"] = ""
                        segment["tokens"] = []
                        segment["words"] = []
                all_segments.extend(
                    {"id": seg_id, **segment}
                    for seg_id, segment in enumerate(current, start=len(all_segments))
                )

        assert tokenizer is not None and resolved_language is not None
        text_tokens = [
            token
            for segment in all_segments
            for token in segment["tokens"]
            if token < tokenizer.eot
        ]
        return STTOutput(
            text=tokenizer.decode(text_tokens),
            segments=all_segments,
            language=resolved_language,
        )

    def _find_alignment(
        self,
        window: _EncodedWindow,
        tokenizer: Any,
        text_tokens: list[int],
        num_frames: int,
        *,
        medfilt_width: int = 7,
        qk_scale: float = 1.0,
    ) -> list[Any]:
        from mlx_audio.stt.models.whisper.timing import WordTiming

        if not text_tokens:
            return []

        tokens = mx.array(
            [
                [
                    *tokenizer.sot_sequence,
                    tokenizer.no_timestamps,
                    *text_tokens,
                    tokenizer.eot,
                ]
            ],
            dtype=mx.int32,
        )
        alignment_heads = self.model.alignment_heads.tolist()
        needed_layers = frozenset(int(layer_idx) for layer_idx, _ in alignment_heads)
        hidden, _, _, captured_qk = self._decoder_prefill(
            tokens, window, capture_cross_qk_layers=needed_layers
        )
        sot_len = len(tokenizer.sot_sequence)
        sampled_hidden = hidden[0, sot_len:-2]
        sampled_logits = self._project_logits(sampled_hidden)[:, : tokenizer.eot]
        token_probs = mx.softmax(sampled_logits, precise=True, axis=-1)
        text_token_probs = mx.take_along_axis(
            token_probs, mx.array(text_tokens, dtype=mx.int32)[:, None], axis=1
        ).squeeze(1)

        half_frames = num_frames // 2
        weights = mx.stack(
            [
                captured_qk[int(layer_idx)][0, int(head_idx), :, :half_frames]
                for layer_idx, head_idx in alignment_heads
            ],
            axis=0,
        )
        weights = mx.softmax(weights * qk_scale, axis=-1, precise=True).astype(
            mx.float32
        )
        mean = mx.mean(weights, axis=-2, keepdims=True)
        std = mx.var(weights, axis=-2, keepdims=True, ddof=0).sqrt()
        weights = (weights - mean) / std
        weights = gpu_median_filter(weights, medfilt_width)
        matrix = mx.mean(weights, axis=0)[sot_len:-1]
        mx.eval(text_token_probs, matrix)

        text_token_probs_np = np.array(text_token_probs)
        text_indices, time_indices = gpu_dtw(-matrix)

        words, word_tokens = tokenizer.split_to_word_tokens(
            text_tokens + [tokenizer.eot]
        )
        if len(word_tokens) <= 1:
            return []
        word_boundaries = np.pad(np.cumsum([len(t) for t in word_tokens[:-1]]), (1, 0))
        jumps = np.pad(np.diff(text_indices), (1, 0), constant_values=1).astype(bool)
        jump_times = time_indices[jumps] / _TOKENS_PER_SECOND
        start_times = jump_times[word_boundaries[:-1]]
        end_times = jump_times[word_boundaries[1:]]
        word_probabilities = [
            float(np.mean(text_token_probs_np[i:j]))
            for i, j in itertools.pairwise(word_boundaries)
        ]
        return [
            WordTiming(word, tok_slice, float(start), float(end), prob)
            for word, tok_slice, start, end, prob in zip(
                words, word_tokens, start_times, end_times, word_probabilities
            )
        ]

    def _add_word_timestamps(
        self,
        *,
        segments: list[dict[str, Any]],
        window: _EncodedWindow,
        tokenizer: Any,
        num_frames: int,
        prepend_punctuations: str,
        append_punctuations: str,
        last_speech_timestamp: float,
    ) -> None:
        from mlx_audio.stt.models.whisper.timing import merge_punctuations

        if not segments:
            return

        text_tokens_per_segment = [
            [token for token in segment["tokens"] if token < tokenizer.eot]
            for segment in segments
        ]
        text_tokens = list(itertools.chain.from_iterable(text_tokens_per_segment))
        alignment = self._find_alignment(window, tokenizer, text_tokens, num_frames)
        word_durations = np.array([t.end - t.start for t in alignment])
        word_durations = word_durations[word_durations.nonzero()]
        median_duration = (
            min(0.7, float(np.median(word_durations)))
            if len(word_durations) > 0
            else 0.0
        )
        max_duration = median_duration * 2.0

        if len(word_durations) > 0:
            for i in range(1, len(alignment)):
                if alignment[i].end - alignment[i].start > max_duration:
                    if alignment[i].word in _SENTENCE_END_MARKS:
                        alignment[i].end = alignment[i].start + max_duration
                    elif alignment[i - 1].word in _SENTENCE_END_MARKS:
                        alignment[i].start = alignment[i].end - max_duration

        merge_punctuations(alignment, prepend_punctuations, append_punctuations)

        time_offset = segments[0]["seek"] * _HOP_LENGTH / _SAMPLE_RATE
        word_index = 0
        for segment, seg_text_tokens in zip(segments, text_tokens_per_segment):
            saved_tokens = 0
            words: list[dict[str, Any]] = []
            while word_index < len(alignment) and saved_tokens < len(seg_text_tokens):
                timing = alignment[word_index]
                if timing.word:
                    words.append(
                        {
                            "word": timing.word,
                            "start": float(round(time_offset + timing.start, 2)),
                            "end": float(round(time_offset + timing.end, 2)),
                            "probability": float(timing.probability),
                        }
                    )
                saved_tokens += len(timing.tokens)
                word_index += 1

            if words:
                if words[0]["end"] - last_speech_timestamp > median_duration * 4 and (
                    words[0]["end"] - words[0]["start"] > max_duration
                    or (
                        len(words) > 1
                        and words[1]["end"] - words[0]["start"] > max_duration * 2
                    )
                ):
                    if (
                        len(words) > 1
                        and words[1]["end"] - words[1]["start"] > max_duration
                    ):
                        boundary = max(
                            words[1]["end"] / 2, words[1]["end"] - max_duration
                        )
                        words[0]["end"] = words[1]["start"] = boundary
                    words[0]["start"] = max(0.0, words[0]["end"] - max_duration)

                if (
                    segment["start"] < words[0]["end"]
                    and segment["start"] - 0.5 > words[0]["start"]
                ):
                    words[0]["start"] = max(
                        0.0, min(words[0]["end"] - median_duration, segment["start"])
                    )
                else:
                    segment["start"] = words[0]["start"]

                if (
                    segment["end"] > words[-1]["start"]
                    and segment["end"] + 0.5 < words[-1]["end"]
                ):
                    words[-1]["end"] = max(
                        words[-1]["start"] + median_duration, segment["end"]
                    )
                else:
                    segment["end"] = words[-1]["end"]

                last_speech_timestamp = segment["end"]

            segment["words"] = words

    def generate(
        self,
        audio: str | np.ndarray | mx.array,
        *,
        verbose: bool | None = None,
        language: str | None = None,
        task: str = "transcribe",
        temperature: float | tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0),
        compression_ratio_threshold: float | None = 2.4,
        logprob_threshold: float | None = -1.0,
        no_speech_threshold: float | None = 0.6,
        condition_on_previous_text: bool = True,
        initial_prompt: str | None = None,
        return_timestamps: bool = True,
        word_timestamps: bool = False,
        prepend_punctuations: str = "\"'“¿([{-",
        append_punctuations: str = "\"'.。,，!！?？:：”)]}、",
        clip_timestamps: str | list[float] = "0",
        hallucination_silence_threshold: float | None = None,
        hotwords: list[str] | None = None,
        **decode_options: Any,
    ) -> Any:
        """Transcribe or translate audio using the accelerated MLX pipeline."""

        from mlx_audio.stt.models.whisper.whisper import STTOutput, _get_end
        from mlx_audio.stt.utils import load_audio, merge_hotwords

        if decode_options.get("beam_size") is not None or (
            decode_options.get("best_of") is not None
            and decode_options.get("best_of", 1) > 1
        ):
            return self.model.generate(
                audio,
                verbose=verbose,
                language=language,
                task=task,
                temperature=temperature,
                compression_ratio_threshold=compression_ratio_threshold,
                logprob_threshold=logprob_threshold,
                no_speech_threshold=no_speech_threshold,
                condition_on_previous_text=condition_on_previous_text,
                initial_prompt=initial_prompt,
                return_timestamps=return_timestamps,
                word_timestamps=word_timestamps,
                prepend_punctuations=prepend_punctuations,
                append_punctuations=append_punctuations,
                clip_timestamps=clip_timestamps,
                hallucination_silence_threshold=hallucination_silence_threshold,
                hotwords=hotwords,
                **decode_options,
            )

        initial_prompt = merge_hotwords(initial_prompt, hotwords)
        if word_timestamps:
            return_timestamps = True
        without_timestamps = not return_timestamps

        samples = load_audio(audio) if isinstance(audio, str) else audio
        raw_suppress = decode_options.get("suppress_tokens", "-1")
        suppress_spec: str | tuple[int, ...] | None
        if raw_suppress is None or raw_suppress == "":
            suppress_spec = None
        elif isinstance(raw_suppress, str):
            suppress_spec = raw_suppress
        else:
            suppress_spec = tuple(int(tok) for tok in raw_suppress)
        max_init_ts = decode_options.get("max_initial_timestamp", 1.0)
        repetition_penalty = decode_options.get("repetition_penalty")
        sample_len = decode_options.get("sample_len")
        temperatures = (
            (float(temperature),)
            if isinstance(temperature, (int, float))
            else tuple(float(t) for t in temperature)
        )

        if (
            (self._vad_model is not None or self._vad_loader is not None)
            and clip_timestamps == "0"
            and hallucination_silence_threshold is None
        ):
            samples_np = np.asarray(samples, dtype=np.float32).reshape(-1)
            if samples_np.size > _N_SAMPLES:
                vad_model = self._get_vad_model()
                if vad_model is not None:
                    if word_timestamps and task == "translate":
                        warnings.warn(
                            "Word-level timestamps on translations may not be reliable."
                        )
                    return self._generate_chunked(
                        samples_np,
                        vad_model=vad_model,
                        language=language,
                        task=task,
                        temperatures=temperatures,
                        initial_prompt=initial_prompt,
                        without_timestamps=without_timestamps,
                        word_timestamps=word_timestamps,
                        prepend_punctuations=prepend_punctuations,
                        append_punctuations=append_punctuations,
                        suppress_spec=suppress_spec,
                        max_init_ts=max_init_ts,
                        repetition_penalty=repetition_penalty,
                        sample_len=sample_len,
                        compression_ratio_threshold=compression_ratio_threshold,
                        logprob_threshold=logprob_threshold,
                        no_speech_threshold=no_speech_threshold,
                    )

        mel = self.log_mel_spectrogram(samples, padding=_N_SAMPLES)
        content_frames = int(mel.shape[-2]) - _N_FRAMES
        content_duration = float(content_frames * _HOP_LENGTH / _SAMPLE_RATE)

        first_window_cache: tuple[int, _EncodedWindow] | None = None
        if language is None:
            if not self.model.is_multilingual:
                language = "en"
            else:
                first_size = min(_N_FRAMES, max(0, content_frames))
                mel_first = _pad_or_trim(mel[:first_size], _N_FRAMES, axis=-2).astype(
                    self.dtype
                )
                first_window = self.encode_window(mel_first)
                language = self._detect_language_from_window(first_window)
                first_window_cache = (first_size, first_window)

        rules = self._get_rule_cache(language, task, suppress_spec, max_init_ts)
        tokenizer = rules.tokenizer

        if isinstance(clip_timestamps, str):
            parsed_clips = [
                float(ts)
                for ts in (clip_timestamps.split(",") if clip_timestamps else [])
            ]
        else:
            parsed_clips = [float(ts) for ts in clip_timestamps]
        seek_points = [round(ts * _FRAMES_PER_SECOND) for ts in parsed_clips]
        if not seek_points:
            seek_points.append(0)
        if len(seek_points) % 2 == 1:
            seek_points.append(content_frames)
        else:
            seek_points[-1] = min(content_frames, seek_points[-1])
        seek_clips = list(zip(seek_points[::2], seek_points[1::2]))

        if word_timestamps and task == "translate":
            warnings.warn("Word-level timestamps on translations may not be reliable.")

        input_stride = _N_FRAMES // self.dims.n_audio_ctx
        time_precision = input_stride * _HOP_LENGTH / _SAMPLE_RATE
        all_tokens: list[int] = []
        all_segments: list[dict[str, Any]] = []
        prompt_reset_since = 0

        if initial_prompt is not None:
            initial_prompt_tokens = tokenizer.encode(" " + initial_prompt.strip())
            all_tokens.extend(initial_prompt_tokens)
        else:
            initial_prompt_tokens = []

        def decode_with_fallback(
            window: _EncodedWindow, prompt_tokens: list[int]
        ) -> Any:
            decode_result = None
            for temp in temperatures:
                decode_result = self._decode_window(
                    window,
                    rules,
                    language=language,
                    temperature=temp,
                    prompt=prompt_tokens,
                    without_timestamps=without_timestamps,
                    repetition_penalty=repetition_penalty,
                    sample_len=sample_len,
                )
                needs_fallback = False
                if (
                    compression_ratio_threshold is not None
                    and decode_result.compression_ratio > compression_ratio_threshold
                ):
                    needs_fallback = True
                if (
                    logprob_threshold is not None
                    and decode_result.avg_logprob < logprob_threshold
                ):
                    needs_fallback = True
                if (
                    no_speech_threshold is not None
                    and decode_result.no_speech_prob > no_speech_threshold
                    and logprob_threshold is not None
                    and decode_result.avg_logprob < logprob_threshold
                ):
                    needs_fallback = False
                if not needs_fallback:
                    break
            return decode_result

        def new_segment(
            *,
            seek_pos: int,
            start: float,
            end: float,
            seg_tokens: np.ndarray,
            result: Any,
        ) -> dict[str, Any]:
            token_list = seg_tokens.tolist()
            text_tokens = [token for token in token_list if token < tokenizer.eot]
            return {
                "seek": seek_pos,
                "start": float(start),
                "end": float(end),
                "text": tokenizer.decode(text_tokens),
                "tokens": token_list,
                "temperature": result.temperature,
                "avg_logprob": result.avg_logprob,
                "compression_ratio": result.compression_ratio,
                "no_speech_prob": result.no_speech_prob,
            }

        last_speech_timestamp = 0.0
        seek = seek_clips[0][0]
        for seek_clip_start, seek_clip_end in seek_clips:
            seek = seek_clip_start
            while seek < seek_clip_end:
                time_offset = float(seek * _HOP_LENGTH / _SAMPLE_RATE)
                window_end_time = float((seek + _N_FRAMES) * _HOP_LENGTH / _SAMPLE_RATE)
                segment_size = min(
                    _N_FRAMES, content_frames - seek, seek_clip_end - seek
                )
                segment_duration = segment_size * _HOP_LENGTH / _SAMPLE_RATE

                if (
                    seek == 0
                    and first_window_cache is not None
                    and first_window_cache[0] == segment_size
                ):
                    window = first_window_cache[1]
                    first_window_cache = None
                else:
                    mel_segment = _pad_or_trim(
                        mel[seek : seek + segment_size], _N_FRAMES, axis=-2
                    ).astype(self.dtype)
                    window = self.encode_window(mel_segment)

                result = decode_with_fallback(window, all_tokens[prompt_reset_since:])
                tokens = np.array(result.tokens)

                if no_speech_threshold is not None:
                    should_skip = result.no_speech_prob > no_speech_threshold
                    if (
                        logprob_threshold is not None
                        and result.avg_logprob > logprob_threshold
                    ):
                        should_skip = False
                    if should_skip:
                        seek += segment_size
                        continue

                previous_seek = seek
                current_segments: list[dict[str, Any]] = []

                timestamp_tokens = tokens >= tokenizer.timestamp_begin
                single_timestamp_ending = timestamp_tokens[-2:].tolist() == [
                    False,
                    True,
                ]
                consecutive = np.where(
                    np.logical_and(timestamp_tokens[:-1], timestamp_tokens[1:])
                )[0]
                consecutive += 1
                if len(consecutive) > 0:
                    slices = consecutive.tolist()
                    if single_timestamp_ending:
                        slices.append(len(tokens))
                    last_slice = 0
                    for current_slice in slices:
                        sliced_tokens = tokens[last_slice:current_slice]
                        start_ts_pos = (
                            sliced_tokens[0].item() - tokenizer.timestamp_begin
                        )
                        end_ts_pos = (
                            sliced_tokens[-1].item() - tokenizer.timestamp_begin
                        )
                        current_segments.append(
                            new_segment(
                                seek_pos=previous_seek,
                                start=time_offset + start_ts_pos * time_precision,
                                end=time_offset + end_ts_pos * time_precision,
                                seg_tokens=sliced_tokens,
                                result=result,
                            )
                        )
                        last_slice = current_slice
                    if single_timestamp_ending:
                        seek += segment_size
                    else:
                        last_ts_pos = (
                            tokens[last_slice - 1].item() - tokenizer.timestamp_begin
                        )
                        seek += last_ts_pos * input_stride
                else:
                    duration = segment_duration
                    timestamps = tokens[timestamp_tokens.nonzero()[0]]
                    if (
                        len(timestamps) > 0
                        and timestamps[-1].item() != tokenizer.timestamp_begin
                    ):
                        last_ts_pos = timestamps[-1].item() - tokenizer.timestamp_begin
                        duration = last_ts_pos * time_precision
                    current_segments.append(
                        new_segment(
                            seek_pos=previous_seek,
                            start=time_offset,
                            end=time_offset + duration,
                            seg_tokens=tokens,
                            result=result,
                        )
                    )
                    seek += segment_size

                if word_timestamps:
                    self._add_word_timestamps(
                        segments=current_segments,
                        window=window,
                        tokenizer=tokenizer,
                        num_frames=segment_size,
                        prepend_punctuations=prepend_punctuations,
                        append_punctuations=append_punctuations,
                        last_speech_timestamp=last_speech_timestamp,
                    )
                    if not single_timestamp_ending:
                        last_word_end = _get_end(current_segments)
                        if last_word_end is not None and last_word_end > time_offset:
                            seek = round(last_word_end * _FRAMES_PER_SECOND)

                    if hallucination_silence_threshold is not None:
                        threshold = hallucination_silence_threshold
                        if not single_timestamp_ending:
                            last_word_end = _get_end(current_segments)
                            if (
                                last_word_end is not None
                                and last_word_end > time_offset
                            ):
                                remaining_duration = window_end_time - last_word_end
                                if remaining_duration > threshold:
                                    seek = round(last_word_end * _FRAMES_PER_SECOND)
                                else:
                                    seek = previous_seek + segment_size

                        first_segment = _next_words_segment(current_segments)
                        if first_segment is not None and _is_segment_anomaly(
                            first_segment
                        ):
                            gap = first_segment["start"] - time_offset
                            if gap > threshold:
                                seek = previous_seek + round(gap * _FRAMES_PER_SECOND)
                                continue

                        hal_last_end = last_speech_timestamp
                        for seg_idx in range(len(current_segments)):
                            segment = current_segments[seg_idx]
                            if not segment["words"]:
                                continue
                            if _is_segment_anomaly(segment):
                                next_seg = _next_words_segment(
                                    current_segments[seg_idx + 1 :]
                                )
                                hal_next_start = (
                                    next_seg["words"][0]["start"]
                                    if next_seg is not None
                                    else time_offset + segment_duration
                                )
                                silence_before = (
                                    segment["start"] - hal_last_end > threshold
                                    or segment["start"] < threshold
                                    or segment["start"] - time_offset < 2.0
                                )
                                silence_after = (
                                    hal_next_start - segment["end"] > threshold
                                    or _is_segment_anomaly(next_seg)
                                    or window_end_time - segment["end"] < 2.0
                                )
                                if silence_before and silence_after:
                                    seek = round(
                                        max(time_offset + 1.0, segment["start"])
                                        * _FRAMES_PER_SECOND
                                    )
                                    if content_duration - segment["end"] < threshold:
                                        seek = content_frames
                                    current_segments[seg_idx:] = []
                                    break
                            hal_last_end = segment["end"]

                    last_word_end = _get_end(current_segments)
                    if last_word_end is not None:
                        last_speech_timestamp = last_word_end

                for segment in current_segments:
                    if (
                        segment["start"] == segment["end"]
                        or segment["text"].strip() == ""
                    ):
                        segment["text"] = ""
                        segment["tokens"] = []
                        segment["words"] = []

                all_segments.extend(
                    {"id": idx, **segment}
                    for idx, segment in enumerate(
                        current_segments, start=len(all_segments)
                    )
                )
                all_tokens.extend(
                    token for segment in current_segments for token in segment["tokens"]
                )

                if not condition_on_previous_text or result.temperature > 0.5:
                    prompt_reset_since = len(all_tokens)

        return STTOutput(
            text=tokenizer.decode(all_tokens[len(initial_prompt_tokens) :]),
            segments=all_segments,
            language=language,
        )


def _word_anomaly_score(word: dict[str, Any]) -> float:
    probability = float(word.get("probability", 0.0))
    duration = float(word["end"]) - float(word["start"])
    score = 0.0
    if probability < 0.15:
        score += 1.0
    if duration < 0.133:
        score += (0.133 - duration) * 15.0
    if duration > 2.0:
        score += duration - 2.0
    return score


def _is_segment_anomaly(segment: dict[str, Any] | None) -> bool:
    if segment is None or not segment.get("words"):
        return False
    words = [w for w in segment["words"] if w["word"] not in _PUNCTUATION][:8]
    score = sum(_word_anomaly_score(w) for w in words)
    return score >= 3.0 or score + 0.01 >= len(words)


def _next_words_segment(segments: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((s for s in segments if s.get("words")), None)
