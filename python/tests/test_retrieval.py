from __future__ import annotations

import base64
import json
import socket
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import numpy as np
import pytest

from mlx_worker import retrieval_worker
from mlx_worker.ipc import (
    BenchmarkResetState,
    EmbeddingRequest,
    EmbeddingResponse,
    ModelStatus,
    RerankRequest,
    RerankResponse,
    WorkerCommandError,
    WorkerError,
    WorkerReady,
    decode_bootstrap_message,
    decode_command,
    decode_event,
    encode_event,
)
from mlx_worker.model_kind import detect_model_kind
from mlx_worker.retrieval import packed_forward
from mlx_worker.retrieval.checkpoint import load_retrieval_checkpoint
from mlx_worker.retrieval.packed_forward import PackedText
from mlx_worker.retrieval.tasks import (
    EmbeddingTask,
    RerankTask,
    RetrievalInputError,
    Timings,
)

from .retrieval_checkpoints import write_checkpoint

TEXTS = ("short", "a much longer text " * 9, "middle sized words", "x")
TIMINGS = Timings(tokenize_ms=1, inference_ms=2)


@pytest.fixture(scope="module")
def embedder(tmp_path_factory: pytest.TempPathFactory) -> EmbeddingTask:
    folder = tmp_path_factory.mktemp("embedder")
    return EmbeddingTask(
        load_retrieval_checkpoint(write_checkpoint(folder, "embedding"))
    )


@pytest.fixture(scope="module", params=[None, 4])
def reranker(
    tmp_path_factory: pytest.TempPathFactory, request: pytest.FixtureRequest
) -> RerankTask:
    folder = tmp_path_factory.mktemp("reranker")
    path = write_checkpoint(folder, "rerank", bits=request.param)
    return RerankTask(load_retrieval_checkpoint(path))


def _embed(task: EmbeddingTask, texts: tuple[str, ...], **options: Any) -> np.ndarray:
    request = EmbeddingRequest("e", "m", texts, **options)
    response = task.respond(request, task.run(task.prepare(request)), 0, TIMINGS)
    return np.stack(
        [np.frombuffer(base64.b64decode(v), "<f4") for v in response.embeddings]
    )


def _tokens(text: PackedText) -> list[int]:
    return [*text.prefix, *text.tokens]


def _last_hidden(task: Any, text: PackedText) -> mx.array:
    """Run one text through the chat model's own graph."""

    class Attend:
        def append_and_attend(self, q: Any, k: Any, v: Any, *, scale: float, **_: Any):
            return mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask="causal"
            )

    model = task._model
    hidden = model.model(
        mx.array([_tokens(text)]),
        mx.zeros((1, 1), dtype=mx.int32),
        (Attend(),) * model.num_layers,
        "causal",
    )
    return hidden[0, -1]


def test_kind_is_read_from_the_checkpoint_files(tmp_path: Path) -> None:
    for name in ("embedding", "rerank", "chat"):
        (tmp_path / name).mkdir()
    assert detect_model_kind(write_checkpoint(tmp_path / "embedding", "embedding")) == (
        "embedding"
    )
    assert detect_model_kind(write_checkpoint(tmp_path / "rerank", "rerank")) == (
        "rerank"
    )
    scored = tmp_path / "chat"
    (scored / "config.json").write_text('{"model_type": "qwen3"}')
    assert detect_model_kind(str(scored)) == "chat"
    (scored / "modules.json").write_text('[{"type": "x.models.LogitScore"}]')
    assert detect_model_kind(str(scored)) == "rerank"
    (scored / "modules.json").write_text("not json")
    assert detect_model_kind(str(scored)) == "chat"


def test_embeddings_match_one_text_at_a_time(embedder: EmbeddingTask) -> None:
    vectors = _embed(embedder, TEXTS)
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)
    for text, vector in zip(TEXTS, vectors, strict=True):
        packed = embedder.prepare(EmbeddingRequest("e", "m", (text,)))[0]
        expected = np.array(_last_hidden(embedder, packed).astype(mx.float32))
        assert vector @ expected / np.linalg.norm(expected) > 0.9999


def test_dimensions_shorten_and_renormalize(embedder: EmbeddingTask) -> None:
    full = _embed(embedder, TEXTS)
    short = _embed(embedder, TEXTS, dimensions=16)
    assert short.shape == (len(TEXTS), 16)
    expected = full[:, :16] / np.linalg.norm(full[:, :16], axis=1, keepdims=True)
    np.testing.assert_allclose(short, expected, atol=1e-5)
    with pytest.raises(RetrievalInputError, match="at most 128"):
        _embed(embedder, TEXTS, dimensions=129)


@pytest.mark.parametrize("expand_from", [1, 1_000_000])
def test_scores_match_the_full_vocabulary_head(
    reranker: RerankTask, expand_from: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packed_forward, "EXPAND_WEIGHTS_TOKENS", expand_from)
    texts = [
        text
        for query in ("which?", "another query")
        for text in reranker.prepare(RerankRequest("r", "m", query, TEXTS))
    ]
    texts = texts[::2] + texts[1::2]
    scores = reranker.run(texts)
    tokenizer = reranker._tokenizer
    no, yes = (tokenizer.token_to_id(token) for token in ("no", "yes"))
    for text, score in zip(texts, scores, strict=True):
        hidden = _last_hidden(reranker, text)
        logits = reranker._model.model.embed_tokens.as_linear(hidden[None])[0]
        pair = mx.softmax(mx.stack([logits[no], logits[yes]]).astype(mx.float32))
        assert score == pytest.approx(float(pair[1]), abs=2e-3)


def test_prompt_holds_the_instruction_query_and_document(reranker: RerankTask) -> None:
    request = RerankRequest("r", "m", "the query", ("the document",))
    text = reranker._tokenizer.decode(
        _tokens(reranker.prepare(request)[0]), skip_special_tokens=False
    )
    assert text.startswith("<|im_start|>system\nJudge whether the Document")
    assert (
        "<Instruct>: Given a web search query, retrieve relevant passages that answer "
        "the query\n<Query>: the query\n<Document>: the document<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    ) in text


def test_too_long_text_is_named_by_position(embedder: EmbeddingTask) -> None:
    with pytest.raises(RetrievalInputError) as error:
        embedder.prepare(EmbeddingRequest("e", "m", ("ok", "secret" * 1000)))
    assert "input[1]" in str(error.value)
    assert "maximum is 4096" in str(error.value)
    assert "secret" not in str(error.value)


def test_retrieval_events_round_trip_and_requests_hide_their_text() -> None:
    for event in (
        EmbeddingResponse("e", "m", ("AACAPw==",), 3, 1, 2),
        RerankResponse("r", "m", (0.5, 0.25), 9, 1, 2),
    ):
        assert decode_event(encode_event(event)) == event
    command = decode_command(_line("embedding", "e", inputs=["private"]))
    assert command == EmbeddingRequest("e", "m", ("private",))
    assert "private" not in repr(command)
    command = decode_command(_line("rerank", "r", query="private", documents=["b"]))
    assert command == RerankRequest("r", "m", "private", ("b",))
    assert "private" not in repr(command)


class LengthTask:
    """Returns the length of each text and records which ran together."""

    kind = "embedding"

    def __init__(self) -> None:
        self.steps: list[list[int]] = []
        self.before_step: Any = lambda: None

    def accepts(self, command: object) -> bool:
        return isinstance(command, EmbeddingRequest)

    def warmup_request(self) -> EmbeddingRequest:
        return EmbeddingRequest("warmup", "m", ("w",))

    def prepare(self, request: EmbeddingRequest) -> list[PackedText]:
        if "too long" in request.inputs:
            raise RetrievalInputError("field 'input[0]' is too long")
        return [PackedText([0] * len(text)) for text in request.inputs]

    def run(self, texts: Any) -> list[int]:
        self.before_step()
        self.steps.append([len(text.tokens) for text in texts])
        if 13 in self.steps[-1]:
            raise ValueError("private detail")
        return self.steps[-1]

    def respond(
        self, request: Any, results: list[int], prompt_tokens: int, timings: Timings
    ) -> EmbeddingResponse:
        return EmbeddingResponse(
            request.request_id, "m", tuple(map(str, results)), prompt_tokens
        )


def _line(kind: str, request_id: str, **fields: Any) -> bytes:
    request = {"request_id": request_id, "model": "m", **fields}
    return (json.dumps({"type": kind, "request": request}) + "\n").encode()


def _cancel(request_id: str) -> bytes:
    return (
        json.dumps({"type": "cancel_request", "request_id": request_id}) + "\n"
    ).encode()


def _serve(task: LengthTask, lines: list[bytes], count: int) -> list[Any]:
    """Queue every line, start the loop, and return its first events."""

    worker_end, gateway_end = socket.socketpair()
    gateway_end.settimeout(10)
    loop = retrieval_worker.RetrievalLoop(worker_end, task)
    thread = threading.Thread(target=loop.serve)
    with worker_end, gateway_end:
        gateway_end.sendall(b"".join(lines))
        thread.start()
        with gateway_end.makefile("rb") as stream:
            events = [decode_event(stream.readline()) for _ in range(count)]
        gateway_end.shutdown(socket.SHUT_WR)
        thread.join(10)
    assert not thread.is_alive()
    return events


def test_worker_answers_in_order_and_reports_bad_commands() -> None:
    events = _serve(
        LengthTask(),
        [
            _line("embedding", "a", inputs=["12", "1234"]),
            b"not json\n",
            _line("rerank", "b", query="q", documents=["d"]),
            _line("embedding", "c", inputs=["too long"]),
            b'{"type":"benchmark_reset","request_id":"reset"}\n',
        ],
        5,
    )
    by_id = {event.request_id: event for event in events}
    assert by_id["a"].embeddings == ("2", "4")
    assert by_id["a"].prompt_tokens == 6
    assert [by_id[name].code for name in ("unknown", "b", "c")] == [
        "INVALID_REQUEST"
    ] * 3
    assert by_id["c"].message == "field 'input[0]' is too long"
    assert isinstance(by_id["reset"], BenchmarkResetState)


def test_worker_survives_a_failed_request_without_quoting_it() -> None:
    first, second = _serve(
        LengthTask(),
        [
            _line("embedding", "a", inputs=["x" * 13]),
            _line("embedding", "b", inputs=["ok"]),
        ],
        2,
    )
    assert first == WorkerCommandError(
        "WORKER_ERROR", "a", "embedding failed (ValueError)"
    )
    assert second.embeddings == ("2",)


def test_worker_runs_a_small_request_beside_a_large_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(retrieval_worker, "TOKENS_PER_STEP", 10)
    task = LengthTask()
    first, second, third = _serve(
        task,
        [
            _line("embedding", "large", inputs=["1234", "123", "12", "1" * 20, "1"]),
            _line("embedding", "small", inputs=["12"]),
            _line("embedding", "long", inputs=["1" * 30]),
        ],
        3,
    )
    assert task.steps == [[4, 3, 2], [30], [2], [20], [1]]
    assert first.embeddings == ("2",)
    assert second.embeddings == ("30",)
    assert third.embeddings == ("4", "3", "2", "20", "1")


def test_worker_drops_a_request_cancelled_while_queued() -> None:
    task = LengthTask()
    events = _serve(
        task,
        [
            _line("embedding", "a", inputs=["1"]),
            _line("embedding", "b", inputs=["22"]),
            _cancel("b"),
            _cancel("never-seen"),
        ],
        2,
    )
    assert {event.request_id: type(event) for event in events} == {
        "a": EmbeddingResponse,
        "b": WorkerCommandError,
    }
    assert all(2 not in step for step in task.steps)


def test_worker_stops_a_running_request_between_steps() -> None:
    worker_end, gateway_end = socket.socketpair()
    gateway_end.settimeout(10)
    task = LengthTask()
    task.before_step = lambda: gateway_end.sendall(_cancel("a"))
    loop = retrieval_worker.RetrievalLoop(worker_end, task)
    thread = threading.Thread(target=loop.serve)
    with worker_end, gateway_end:
        thread.start()
        gateway_end.sendall(_line("embedding", "a", inputs=["x" * 4000] * 40))
        with gateway_end.makefile("rb") as stream:
            event = decode_event(stream.readline())
        gateway_end.shutdown(socket.SHUT_WR)
        thread.join(10)
    assert event == WorkerCommandError("WORKER_ERROR", "a", "request was cancelled")
    assert sum(map(len, task.steps)) < 40


def _bootstrap(config: SimpleNamespace, **options: Any) -> tuple[int, list[Any]]:
    worker_end, gateway_end = socket.socketpair()
    with gateway_end:
        gateway_end.shutdown(socket.SHUT_WR)
        with worker_end:
            status = retrieval_worker.run_retrieval_worker(
                worker_end, config, "embedding", **options
            )
        with gateway_end.makefile("rb") as stream:
            return status, [decode_bootstrap_message(line) for line in stream]


def test_startup_reports_the_kind_and_readiness() -> None:
    config = SimpleNamespace(model="m")
    status, messages = _bootstrap(config, task_factory=lambda _ref, _kind: LengthTask())
    assert status == 0
    assert messages[-1] == WorkerReady()
    states = [item for item in messages if isinstance(item, ModelStatus)]
    assert [item.state for item in states] == ["loading_weights", "warming_up", "ready"]
    assert {item.kind for item in states} == {"embedding"}


def test_startup_refuses_companion_models_and_other_architectures(
    tmp_path: Path,
) -> None:
    status, messages = _bootstrap(SimpleNamespace(model="m", drafter="d"))
    assert status == 1
    assert isinstance(messages[-1], WorkerError)
    assert "drafter" in messages[-1].message

    (tmp_path / "config.json").write_text(
        '{"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2"}'
    )
    status, messages = _bootstrap(SimpleNamespace(model=str(tmp_path)))
    assert status == 1
    assert isinstance(messages[-1], WorkerError)
