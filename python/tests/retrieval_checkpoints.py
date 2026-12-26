"""Small random Qwen3 retrieval checkpoints for tests."""

from __future__ import annotations

import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors

from mlx_worker.native_mlx.models.qwen3 import Qwen3ForCausalLM, parse_qwen3_config

SPECIAL_TOKENS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
POOLING_MODULES = [{"type": "sentence_transformers.models.Pooling"}]
RERANK_TEMPLATE = (
    '{{ messages | selectattr("role", "eq", "query") }}'
    '{{ messages | selectattr("role", "eq", "document") }}'
)


def write_checkpoint(
    folder: Path, kind: str, *, dtype: mx.Dtype = mx.float16, bits: int | None = None
) -> str:
    """Write a two-layer model with a byte-level tokenizer.

    Args:
        folder: Existing directory to write to.
        kind: ``"embedding"`` or ``"rerank"``.
        dtype: Type of the stored weights.
        bits: Affine quantization width, or ``None`` for plain weights.

    Returns:
        The path, usable as a model reference.
    """

    tokenizer = _tokenizer(append_end=kind == "embedding")
    tokenizer.save(str(folder / "tokenizer.json"))
    config = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": 128,
        "intermediate_size": 192,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "vocab_size": tokenizer.get_vocab_size(),
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000,
        "tie_word_embeddings": True,
        "torch_dtype": "bfloat16" if dtype == mx.bfloat16 else "float16",
    }
    mx.random.seed(7)
    model = Qwen3ForCausalLM(parse_qwen3_config(config))
    model.set_dtype(dtype)
    if bits is not None:
        from mlx import nn

        nn.quantize(model, group_size=64, bits=bits)
        config["quantization"] = {"group_size": 64, "bits": bits}
    mx.save_safetensors(
        str(folder / "model.safetensors"), dict(tree_flatten(model.parameters()))
    )
    (folder / "config.json").write_text(json.dumps(config))
    if kind == "embedding":
        (folder / "modules.json").write_text(json.dumps(POOLING_MODULES))
    else:
        (folder / "chat_template.jinja").write_text(RERANK_TEMPLATE)
    return str(folder)


def _tokenizer(*, append_end: bool) -> Tokenizer:
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocabulary = [*alphabet, "ye", "yes", "no", *SPECIAL_TOKENS]
    tokenizer = Tokenizer(
        models.BPE(
            {token: index for index, token in enumerate(vocabulary)},
            [("y", "e"), ("ye", "s"), ("n", "o")],
        )
    )
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(list(SPECIAL_TOKENS))
    if append_end:
        end = SPECIAL_TOKENS[0]
        tokenizer.post_processor = processors.TemplateProcessing(
            single=f"$A {end}",
            special_tokens=[(end, tokenizer.token_to_id(end))],
        )
    return tokenizer
