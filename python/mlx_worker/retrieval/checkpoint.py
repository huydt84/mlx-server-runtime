"""Loads a retrieval checkpoint onto the native Qwen3 graph."""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx
from tokenizers import Tokenizer

from ..native_mlx.bootstrap import detect_native_architecture
from ..native_mlx.mapping import load_mapped_weights, load_weight_index
from ..native_mlx.models.qwen3 import (
    Qwen3ForCausalLM,
    Qwen3WeightAdapter,
    build_qwen3_model,
    parse_qwen3_config,
)


@dataclass(frozen=True)
class RetrievalCheckpoint:
    """A loaded model and its tokenizer.

    Attributes:
        model: Native Qwen3 graph whose plain weights are ``float16``.
        tokenizer: Tokenizer without truncation or padding.
    """

    model: Qwen3ForCausalLM
    tokenizer: Tokenizer


def load_retrieval_checkpoint(model_ref: str) -> RetrievalCheckpoint:
    """Load a Qwen3 embedder or reranker.

    Args:
        model_ref: Hugging Face repository id or local checkpoint path.

    Returns:
        The model, ready to run, and its tokenizer.

    Raises:
        RuntimeError: If the checkpoint is not a supported Qwen3 model.
    """

    architecture = detect_native_architecture(model_ref)
    if architecture.architecture_class != "Qwen3ForCausalLM":
        raise RuntimeError(
            f"{architecture.architecture_class} is not a supported retrieval model"
        )
    path = architecture.model_path
    config = parse_qwen3_config(architecture.raw_config)
    index = load_weight_index(path)
    weights = load_mapped_weights(index, Qwen3WeightAdapter().build_plan(index))
    model = build_qwen3_model(config, weights)
    model.set_dtype(mx.float16)
    mx.clear_cache()
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return RetrievalCheckpoint(model, tokenizer)
