"""What an embedder and a reranker read and return.

A task turns a request into tokenized texts, runs any group of texts, and turns
the results of one request into its response. The worker loop decides which
texts run together, including texts of different requests.
"""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import mlx.core as mx
import numpy as np

from ..ipc import (
    EmbeddingRequest,
    EmbeddingResponse,
    ModelKind,
    RerankRequest,
    RerankResponse,
)
from .checkpoint import RetrievalCheckpoint
from .packed_forward import PackedText, last_hidden_states

DEFAULT_INSTRUCTION = (
    "Given a web search query, retrieve relevant passages that answer the query"
)
"""Task description Qwen3-Reranker was trained with for web search."""

RERANK_SYSTEM = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    "the Query and the Instruct provided. Note that the answer can only be "
    '"yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class RetrievalInputError(ValueError):
    """A request the model cannot serve; the message never quotes its text."""


@dataclass(frozen=True)
class Timings:
    """Where the time of one request went, in milliseconds."""

    tokenize_ms: int
    inference_ms: int


class RetrievalTask(Protocol):
    """One kind of retrieval model."""

    kind: ModelKind

    def accepts(self, command: object) -> bool:
        """Return whether this model serves a decoded command."""

    def warmup_request(self) -> Any:
        """Return a small request that exercises the whole path."""

    def prepare(self, request: Any) -> list[PackedText]:
        """Turn a request into tokenized texts, one per result."""

    def run(self, texts: Sequence[PackedText]) -> list[Any]:
        """Return one result per text."""

    def respond(
        self, request: Any, results: list[Any], prompt_tokens: int, timings: Timings
    ) -> Any:
        """Build the response of a request from its results."""


class EmbeddingTask:
    """Last-token pooling and L2 normalization, as Qwen3-Embedding expects."""

    kind: ModelKind = "embedding"

    def __init__(self, checkpoint: RetrievalCheckpoint) -> None:
        self._model = checkpoint.model
        self._tokenizer = checkpoint.tokenizer
        self._limit = checkpoint.model.config.max_position_embeddings
        self._width = checkpoint.model.config.hidden_size

    def accepts(self, command: object) -> bool:
        """Return whether a command is an embedding request."""

        return isinstance(command, EmbeddingRequest)

    def warmup_request(self) -> EmbeddingRequest:
        """Return a small request that exercises the whole path."""

        return EmbeddingRequest("embedding-warmup", "", ("Ready.",))

    def prepare(self, request: EmbeddingRequest) -> list[PackedText]:
        """Tokenize every input; the tokenizer appends the pooled token."""

        if request.dimensions is not None and request.dimensions > self._width:
            raise RetrievalInputError(
                f"field 'dimensions' must be at most {self._width}"
            )
        texts = [
            PackedText(encoding.ids)
            for encoding in self._tokenizer.encode_batch(request.inputs)
        ]
        _check_lengths("input", texts, self._limit)
        return texts

    def run(self, texts: Sequence[PackedText]) -> list[np.ndarray]:
        """Return the unnormalized vector of each text."""

        hidden = last_hidden_states(self._model, texts)
        return list(_finite(hidden.astype(mx.float32)))

    def respond(
        self,
        request: EmbeddingRequest,
        results: list[np.ndarray],
        prompt_tokens: int,
        timings: Timings,
    ) -> EmbeddingResponse:
        """Shorten, normalize, and encode the vectors of one request."""

        vectors = np.stack(results)[:, : request.dimensions]
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        return EmbeddingResponse(
            request_id=request.request_id,
            model=request.model,
            embeddings=tuple(
                base64.b64encode(vector.astype("<f4").tobytes()).decode("ascii")
                for vector in vectors
            ),
            prompt_tokens=prompt_tokens,
            tokenize_latency_ms=timings.tokenize_ms,
            inference_latency_ms=timings.inference_ms,
        )


class RerankTask:
    """Probability of ``yes`` against ``no`` after a judgement prompt."""

    kind: ModelKind = "rerank"

    def __init__(self, checkpoint: RetrievalCheckpoint) -> None:
        self._model = checkpoint.model
        self._tokenizer = checkpoint.tokenizer
        self._limit = checkpoint.model.config.max_position_embeddings
        self._suffix = self._encode(RERANK_SUFFIX)
        self._answers = mx.array(
            [_single_token(self._encode, answer) for answer in ("no", "yes")]
        )

    def accepts(self, command: object) -> bool:
        """Return whether a command is a rerank request."""

        return isinstance(command, RerankRequest)

    def warmup_request(self) -> RerankRequest:
        """Return a small request that exercises the whole path."""

        return RerankRequest("rerank-warmup", "", "Ready?", ("Ready.",))

    def prepare(self, request: RerankRequest) -> list[PackedText]:
        """Build one judgement prompt per document; they share their start."""

        instruction = request.instruction or DEFAULT_INSTRUCTION
        prefix = tuple(
            self._encode(
                f"{RERANK_SYSTEM}<Instruct>: {instruction}\n"
                f"<Query>: {request.query}\n<Document>:"
            )
        )
        documents = self._tokenizer.encode_batch(
            [f" {document}" for document in request.documents],
            add_special_tokens=False,
        )
        texts = [
            PackedText(document.ids + self._suffix, prefix) for document in documents
        ]
        _check_lengths("documents", texts, self._limit)
        return texts

    def run(self, texts: Sequence[PackedText]) -> list[float]:
        """Return the relevance probability of each text."""

        hidden = last_hidden_states(self._model, texts).astype(mx.float32)
        no, yes = self._model.model.embed_tokens(self._answers).astype(mx.float32)
        return _finite(mx.sigmoid(hidden @ (yes - no))).tolist()

    def respond(
        self,
        request: RerankRequest,
        results: list[float],
        prompt_tokens: int,
        timings: Timings,
    ) -> RerankResponse:
        """Return the scores in document order."""

        return RerankResponse(
            request_id=request.request_id,
            model=request.model,
            scores=tuple(results),
            prompt_tokens=prompt_tokens,
            tokenize_latency_ms=timings.tokenize_ms,
            inference_latency_ms=timings.inference_ms,
        )

    def _encode(self, text: str) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=False).ids


def _single_token(encode: Any, text: str) -> int:
    tokens = encode(text)
    if len(tokens) != 1:
        raise RuntimeError(f"the tokenizer has no single token for {text!r}")
    return tokens[0]


def _finite(values: mx.array) -> np.ndarray:
    """Evaluate results, refusing those a ``float16`` overflow has spoiled."""

    results = np.array(values)
    if not np.isfinite(results).all():
        raise FloatingPointError("the model produced a non-finite result")
    return results


def _check_lengths(field: str, texts: list[PackedText], limit: int) -> None:
    for index, text in enumerate(texts):
        if text.total_tokens > limit:
            raise RetrievalInputError(
                f"field '{field}[{index}]' has {text.total_tokens} tokens; "
                f"the maximum is {limit}"
            )
