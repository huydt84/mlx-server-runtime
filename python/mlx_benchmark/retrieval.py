"""Deterministic text batches for embedding and reranking workloads."""

from __future__ import annotations

import base64
import hashlib
import json
import math
import random
import struct
from collections.abc import Sequence
from typing import Any

EMBEDDINGS = "embeddings"
RERANK = "rerank"
RETRIEVAL_ENDPOINTS = frozenset({EMBEDDINGS, RERANK})
"""Workload endpoints that read a batch of texts and generate no tokens."""

PROMPT_KIND = "text-batch"
"""Prompt group kind whose prompts hold several texts each."""

LONE_VECTOR_VALUES = 16
"""Values recorded of the vector of a request with one text."""

TOKENS_PER_WORD = 1.375
"""Qwen tokens per word of the generated text."""


def batch_texts(
    rng: random.Random,
    words: Sequence[str],
    *,
    marker: str,
    count: int,
    shortest_tokens: int,
    longest_tokens: int,
    query_tokens: int = 0,
) -> tuple[str, ...]:
    """Generate texts whose lengths spread evenly on a logarithmic scale.

    Args:
        rng: Seeded generator of the prompt group.
        words: Vocabulary of the texts.
        marker: Text that makes the batch unique.
        count: Number of texts.
        shortest_tokens: Approximate length of the shortest text.
        longest_tokens: Approximate length of the longest text.
        query_tokens: Approximate length of a query put before the texts, or 0
            for none.

    Returns:
        The query, if any, and then the texts in shuffled length order.
    """

    ratio = longest_tokens / shortest_tokens
    lengths = [
        shortest_tokens * ratio ** (index / max(1, count - 1)) for index in range(count)
    ]
    rng.shuffle(lengths)
    if query_tokens:
        lengths.insert(0, query_tokens)
    return tuple(
        f"{marker} {index}: "
        + " ".join(
            rng.choice(words) for _ in range(max(1, round(length / TOKENS_PER_WORD)))
        )
        for index, length in enumerate(lengths)
    )


def batch_digest(texts: Sequence[str]) -> str:
    """Return the SHA-256 digest that identifies a batch of texts."""

    return hashlib.sha256(json.dumps(list(texts)).encode()).hexdigest()


def request_payload(endpoint: str, model: str, texts: Sequence[str]) -> dict[str, Any]:
    """Build the JSON body of a workload request.

    A rerank request scores every text but the first against the first.
    """

    if endpoint == RERANK:
        return {"model": model, "query": texts[0], "documents": list(texts[1:])}
    return {"model": model, "input": list(texts), "encoding_format": "base64"}


def output_values(endpoint: str, payload: dict[str, Any]) -> list[float]:
    """Return the numbers that compare the output of two software versions.

    Rerank requests return their scores in document order. Embedding requests
    return the cosine similarity of each vector to the next one, because the
    vectors themselves would dominate the result file. A lone vector has no
    neighbour, so its first values stand for it.
    """

    if endpoint == RERANK:
        ranked = sorted(payload["results"], key=lambda result: result["index"])
        return [float(result["relevance_score"]) for result in ranked]
    vectors = [_vector(item["embedding"]) for item in payload["data"]]
    if len(vectors) == 1:
        return list(vectors[0][:LONE_VECTOR_VALUES])
    return [
        math.sumprod(vector, vectors[(index + 1) % len(vectors)])
        for index, vector in enumerate(vectors)
    ]


def _vector(encoded: str) -> tuple[float, ...]:
    data = base64.b64decode(encoded)
    return struct.unpack(f"<{len(data) // 4}f", data)
