"""Checks of a running embedding or rerank gateway against an MLX LM reference.

The reference runs each text alone through MLX LM's Qwen3 graph with weights
expanded to 32-bit floats, so its rounding error is far below the served
model's.
"""

from __future__ import annotations

import argparse
import base64
import json
import socket
import struct
import time
import urllib.error
import urllib.request
from typing import Any

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.utils import dequantize_model

QUERY_PROMPT = (
    "Instruct: Given a web search query, retrieve relevant passages that answer the "
    "query\nQuery:"
)
QUERIES = ("What is the capital of China?", "Explain gravity")
PASSAGES = (
    "The capital of China is Beijing.",
    (
        "Gravity is a force that attracts two bodies towards each other. It gives "
        "weight to physical objects and is responsible for the movement of planets "
        "around the sun."
    ),
)
PUBLISHED_SIMILARITY = ((0.7646, 0.1414), (0.1355, 0.6000))
"""Query-passage cosines on the Qwen3-Embedding-0.6B model card."""

RERANK_HEAD = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on "
    'the Query and the Instruct provided. Note that the answer can only be "yes" or '
    '"no".<|im_end|>\n<|im_start|>user\n<Instruct>: Given a web search query, '
    "retrieve relevant passages that answer the query\n"
)
RERANK_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PRIVATE_WORD = "zebralantern"


def main() -> None:
    """Run every check of one endpoint and print one line per success."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("endpoint", choices=("embeddings", "rerank"))
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model", required=True)
    arguments = parser.parse_args()
    client = Client(arguments.port, arguments.model)
    if arguments.endpoint == "embeddings":
        check_embeddings(client)
    else:
        check_rerank(client)


class Client:
    """Sends JSON requests to the gateway."""

    def __init__(self, port: int, model: str) -> None:
        self.port = port
        self.model = model

    def post(self, path: str, expected: int = 200, **fields: Any) -> dict[str, Any]:
        """Return the JSON body and fail on an unexpected status."""

        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps({"model": self.model, **fields}).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                status, body = response.status, response.read()
        except urllib.error.HTTPError as error:
            status, body = error.code, error.read()
        require(status == expected, f"{path}: expected {expected}, got {status}")
        if status != 200:
            require(PRIVATE_WORD.encode() not in body, f"{path}: error quotes the text")
        return json.loads(body)

    def abandon(self, path: str, **fields: Any) -> None:
        """Send a request and close the connection without reading the answer."""

        body = json.dumps({"model": self.model, **fields}).encode()
        head = (
            f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", self.port)) as connection:
            connection.sendall(head.encode() + body)
            time.sleep(0.3)


class Reference:
    """MLX LM's Qwen3 graph in 32-bit floats."""

    def __init__(self, model_ref: str) -> None:
        self.model, tokenizer = load(model_ref)
        self.tokenizer = tokenizer._tokenizer
        self.model.set_dtype(mx.float32)
        dequantize_model(self.model)

    def embedding(self, text: str) -> np.ndarray:
        """Return the normalized last hidden state of a text."""

        tokens = self.tokenizer(text)["input_ids"]
        hidden = np.array(self.model.model(mx.array([tokens]))[0, -1])
        return hidden / np.linalg.norm(hidden)

    def score(self, query: str, document: str) -> float:
        """Return the probability of ``yes`` from the full vocabulary head."""

        text = f"{RERANK_HEAD}<Query>: {query}\n<Document>: {document}{RERANK_TAIL}"
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        logits = self.model(mx.array([tokens]))[0, -1]
        no, yes = self.tokenizer.convert_tokens_to_ids(["no", "yes"])
        return float(mx.softmax(mx.stack([logits[no], logits[yes]]))[1])


def check_embeddings(client: Client) -> None:
    """Check values, options, errors, and cancellation of ``/v1/embeddings``."""

    path = "/v1/embeddings"
    reference = Reference(client.model)
    texts = [QUERY_PROMPT + query for query in QUERIES]
    texts += [*PASSAGES, "x", *varied_texts(24, 700)]
    body = client.post(path, input=texts)
    vectors = np.array([item["embedding"] for item in body["data"]])
    require(vectors.shape == (len(texts), 1024), f"shape {vectors.shape}")
    require(np.abs(np.linalg.norm(vectors, axis=1) - 1).max() < 1e-4, "not unit length")
    expected = np.stack([reference.embedding(text) for text in texts])
    worst = float((vectors * expected).sum(axis=1).min())
    print(f"embeddings_reference_min_cosine={worst:.6f}")
    require(worst > 0.999, "embeddings differ from the reference")
    similarity = vectors[:2] @ vectors[2:4].T
    require(
        np.abs(similarity - np.array(PUBLISHED_SIMILARITY)).max() < 0.01,
        f"similarities differ from the model card: {similarity.tolist()}",
    )
    print("embeddings_reference_ok=1")

    alone = np.array(
        [client.post(path, input=text)["data"][0]["embedding"] for text in texts]
    )
    worst = float((vectors * alone).sum(axis=1).min())
    print(f"embeddings_batch_min_cosine={worst:.6f}")
    require(worst > 0.999, "a batch differs from single requests")
    print("embeddings_batch_ok=1")

    short = np.array(
        client.post(path, input="x", dimensions=256)["data"][0]["embedding"]
    )
    cut = alone[4][:256] / np.linalg.norm(alone[4][:256])
    require(short.shape == (256,) and short @ cut > 0.9999, "dimensions are wrong")
    encoded = client.post(path, input="x", encoding_format="base64")
    data = base64.b64decode(encoded["data"][0]["embedding"])
    decoded = np.array(struct.unpack(f"<{len(data) // 4}f", data))
    require(decoded @ alone[4] > 0.9999, "base64 differs from float")
    print("embeddings_options_ok=1")

    client.post(path, 400, input=[])
    client.post(path, 400, input=[PRIVATE_WORD, " "])
    client.post(path, 400, input=PRIVATE_WORD, dimensions=4096)
    client.post(path, 400, input=f"{PRIVATE_WORD} " * 30_000)
    client.post("/v1/rerank", 404, query=PRIVATE_WORD, documents=["x"])
    check_unserved_chat(client)
    print("embeddings_errors_ok=1")
    check_cancellation(client, path, {"input": varied_texts(200, 2000)}, {"input": "x"})
    print("embeddings_cancellation_ok=1")


def check_rerank(client: Client) -> None:
    """Check scores, ranking, errors, and cancellation of ``/v1/rerank``."""

    path = "/v1/rerank"
    reference = Reference(client.model)
    documents = [
        *PASSAGES,
        "\nleading newline",
        "  spaces",
        "x",
        *varied_texts(24, 500),
    ]
    served: list[float] = []
    expected: list[float] = []
    for query in QUERIES:
        body = client.post(path, query=query, documents=documents)
        ranked = body["results"]
        scores = [result["relevance_score"] for result in ranked]
        require(scores == sorted(scores, reverse=True), "results are not sorted")
        by_index = {result["index"]: result["relevance_score"] for result in ranked}
        served += [by_index[index] for index in range(len(documents))]
        expected += [reference.score(query, document) for document in documents]
        best = documents[ranked[0]["index"]]
        require(best == PASSAGES[QUERIES.index(query)], f"wrong best for {query!r}")
    worst = float(np.abs(np.array(served) - np.array(expected)).max())
    print(f"rerank_reference_max_delta={worst:.6f}")
    require(worst < 0.05, "scores differ from the reference")
    print("rerank_reference_ok=1")

    alone = [
        client.post(path, query=QUERIES[0], documents=[document])["results"][0]
        for document in documents
    ]
    worst = max(
        abs(single["relevance_score"] - score)
        for single, score in zip(alone, served, strict=False)
    )
    print(f"rerank_batch_max_delta={worst:.6f}")
    require(worst < 0.05, "a batch differs from single requests")
    print("rerank_batch_ok=1")

    top = client.post(
        path,
        query=QUERIES[1],
        documents=[{"text": passage} for passage in PASSAGES],
        top_n=1,
        return_documents=True,
    )["results"]
    require(
        [(r["index"], r["document"]["text"]) for r in top] == [(1, PASSAGES[1])],
        f"top_n: {len(top)} results",
    )
    print("rerank_options_ok=1")

    client.post(path, 400, query=PRIVATE_WORD, documents=[])
    client.post(path, 400, query="", documents=[PRIVATE_WORD])
    client.post(path, 400, query="q", documents=[f"{PRIVATE_WORD} " * 30_000])
    client.post("/v1/embeddings", 404, input=PRIVATE_WORD)
    check_unserved_chat(client)
    print("rerank_errors_ok=1")
    check_cancellation(
        client,
        path,
        {"query": "q", "documents": varied_texts(200, 2000)},
        {"query": "q", "documents": ["x"]},
    )
    print("rerank_cancellation_ok=1")


def check_unserved_chat(client: Client) -> None:
    """Require a 404 with a stable code from the chat endpoint."""

    messages = [{"role": "user", "content": PRIVATE_WORD}]
    body = client.post("/v1/chat/completions", 404, messages=messages)
    require(body["error"]["code"] == "ENDPOINT_NOT_SERVED", str(body))


def check_cancellation(
    client: Client, path: str, long: dict[str, Any], short: dict[str, Any]
) -> None:
    """Require a short request to overtake the rest of an abandoned long one."""

    client.abandon(path, **long)
    started = time.perf_counter()
    client.post(path, **short)
    waited = time.perf_counter() - started
    print(f"wait_after_abandoned_request_seconds={waited:.2f}")
    require(waited < 10, "an abandoned request kept the worker busy")


def varied_texts(count: int, longest: int) -> list[str]:
    """Return texts of ``count`` different lengths, in words."""

    words = ("river", "copper", "engine", "library", "monday", "return", "x = 1;")
    return [
        " ".join(
            words[(index * 7 + position * (index + 3)) % len(words)]
            for position in range(4 + (longest - 4) * index // max(1, count - 1))
        )
        for index in range(count)
    ]


def require(condition: Any, message: str) -> None:
    """Stop with a message unless a condition holds."""

    if not condition:
        raise SystemExit(f"check failed: {message}")


if __name__ == "__main__":
    main()
