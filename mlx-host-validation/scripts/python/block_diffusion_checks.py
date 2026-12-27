"""Host-only checks for native block-diffusion serving."""

from __future__ import annotations

import argparse
import json
import re
import socket
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

BLOCK_SIZE = 32
MASK_TOKEN_ID = 156895
ANSWER_TOKENS = 128
NEEDLE = "copper-lantern-7319"
EDITING_THRESHOLDS = {"speed": 0.0, "quality": 0.5}
TIE_MARGIN = 1.0
RELEASE_TIMEOUT_SECONDS = 15


def main() -> None:
    """Run the gateway or the reference stage."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("gateway", "reference"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--answers", type=Path, required=True)
    parser.add_argument("--mode", choices=tuple(EDITING_THRESHOLDS), required=True)
    parser.add_argument("--port", type=int)
    arguments = parser.parse_args()
    if arguments.stage == "gateway":
        check_gateway(
            Client(arguments.port, arguments.model), arguments.mode, arguments.answers
        )
    else:
        check_fixed_points(arguments.model, arguments.mode, arguments.answers)


def check_gateway(client: Client, mode: str, output: Path) -> None:
    """Check answers, and in speed mode reuse, cancellation, and recall."""

    prompts = answer_prompts()
    with ThreadPoolExecutor(len(prompts)) as pool:
        concurrent = list(
            pool.map(lambda prompt: client.answer(prompt, ANSWER_TOKENS), prompts)
        )
    require("80" in concurrent[0], f"wrong average speed: {concurrent[0]!r}")
    require("def " in concurrent[1], f"no Python function: {concurrent[1]!r}")
    print(f"block_diffusion_{mode}_concurrent_ok=1", flush=True)
    texts = [client.answer(prompt, ANSWER_TOKENS) for prompt in prompts]
    require("80" in texts[0], f"wrong average speed: {texts[0]!r}")
    require("def " in texts[1], f"no Python function: {texts[1]!r}")
    output.write_text(
        json.dumps(
            [
                {"prompt": prompt, "text": text}
                for prompt, text in zip(prompts, texts, strict=True)
            ]
        ),
        encoding="utf-8",
    )
    if mode != "speed":
        return
    check_block_streaming(client)
    check_long_recall(client)
    check_cancellation(client)


def check_block_streaming(client: Client) -> None:
    """Require text to arrive while later blocks are still being denoised."""

    arrivals = client.stream_arrivals(answer_prompts()[1], ANSWER_TOKENS)
    first, last = arrivals[0], arrivals[-1]
    print(f"block_diffusion_first_text_seconds={first:.2f}")
    print(f"block_diffusion_last_text_seconds={last:.2f}")
    require(first < last / 2, "the answer did not stream block by block")
    print("block_diffusion_streaming_ok=1", flush=True)


def check_long_recall(client: Client) -> None:
    """Require recall from a long prompt, and its reuse by a repeated request."""

    lines = [ledger_line(index) for index in range(240)]
    lines.insert(80, f"The vault passphrase is {NEEDLE}.")
    prompt = "\n".join(lines) + "\nWhat is the vault passphrase? Reply with it only."
    cold_seconds, cold = timed(lambda: client.chat(prompt, BLOCK_SIZE))
    warm_seconds, warm = timed(lambda: client.chat(prompt, BLOCK_SIZE))
    prompt_tokens = cold["usage"]["prompt_tokens"]
    cached = warm["usage"]["prompt_tokens_details"]["cached_tokens"]
    print(f"block_diffusion_long_prompt_tokens={prompt_tokens}")
    print(f"block_diffusion_long_cold_seconds={cold_seconds:.2f}")
    print(f"block_diffusion_long_warm_seconds={warm_seconds:.2f}")
    print(f"block_diffusion_cached_tokens={cached}")
    require(prompt_tokens >= 4096, "the long prompt is shorter than 4096 tokens")
    for body in (cold, warm):
        text = body["choices"][0]["message"]["content"]
        require(NEEDLE in text, f"the needle was not recalled: {text!r}")
    print("block_diffusion_long_recall_ok=1")
    require(
        cached == prompt_tokens // BLOCK_SIZE * BLOCK_SIZE,
        "a repeated prompt did not reuse all of its whole blocks",
    )
    print("block_diffusion_prefix_reuse_ok=1", flush=True)


def check_cancellation(client: Client) -> None:
    """Require an abandoned generation to return every page it owned.

    The gateway notices a closed connection a moment after it closes, so the
    pages may come back within ``RELEASE_TIMEOUT_SECONDS``.
    """

    before = pages_outside_prefix_cache(client)
    client.abandon_mid_generation(
        "Write a very long story about a lighthouse keeper.", 2000
    )
    deadline = time.monotonic() + RELEASE_TIMEOUT_SECONDS
    after = pages_outside_prefix_cache(client)
    while after != before and time.monotonic() < deadline:
        after = pages_outside_prefix_cache(client)
    print(f"block_diffusion_request_pages_before={before:.0f}")
    print(f"block_diffusion_request_pages_after_cancellation={after:.0f}")
    require(after == before, "an abandoned generation kept its pages")
    print("block_diffusion_cancellation_ok=1", flush=True)


def pages_outside_prefix_cache(client: Client) -> float:
    """Return used pages the prefix cache does not hold, after a tiny request."""

    client.answer("Reply with OK.", 2)
    time.sleep(1)
    page = client.metrics()
    used = metric(page, "mlx_kv_cache_pages_by_backend", 'state="used"')
    return used - metric(page, "mlx_prefix_cache_entries_by_backend")


def check_fixed_points(model_ref: str, mode: str, answers_path: Path) -> None:
    """Require mlx-vlm to agree with every token of every finished block.

    A block is finished when a pass over it changes nothing, so mlx-vlm run on
    the finished text must prefer each token as well. Adding masked blocks that
    a query cannot see changes logits of this 4-bit model enough to flip tokens
    with leads of up to 1.0, so smaller leads count as ties.
    """

    import mlx.core as mx

    model, tokenizer = load_reference(model_ref)
    checked = ties = 0
    for index, answer in enumerate(json.loads(answers_path.read_text("utf-8"))):
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": answer["prompt"]}],
            add_generation_prompt=True,
            return_dict=False,
        )
        tokens = [
            *prompt,
            *tokenizer.encode(answer["text"], add_special_tokens=False),
        ]
        tokens = tokens[: len(tokens) // BLOCK_SIZE * BLOCK_SIZE]
        blocks = mx.arange(len(tokens)) // BLOCK_SIZE
        logits = model.language_model(
            mx.array([tokens]), mask=(blocks[:, None] >= blocks[None])[None, None]
        ).logits[0, len(prompt) :]
        logits = logits.astype(mx.float32)
        logits[:, MASK_TOKEN_ID] = -mx.inf
        chosen = mx.array(tokens[len(prompt) :])[:, None]
        leads = logits.max(axis=-1) - mx.take_along_axis(logits, chosen, axis=-1)[:, 0]
        confidence = mx.softmax(logits, axis=-1).max(axis=-1)
        editable = confidence > EDITING_THRESHOLDS[mode]
        disagreements = [
            lead
            for lead, counts in zip(leads.tolist(), editable.tolist(), strict=True)
            if counts and lead > 0
        ]
        worst = max(disagreements, default=0.0)
        print(
            f"block_diffusion_{mode}_answer_{index}_tokens={len(leads)} "
            f"ties={len(disagreements)} largest_lead={worst:.4f}",
            flush=True,
        )
        require(worst <= TIE_MARGIN, "mlx-vlm would still rewrite a finished block")
        checked += len(leads)
        ties += len(disagreements)
    print(f"block_diffusion_{mode}_agreeing_tokens={checked - ties}/{checked}")
    print(f"block_diffusion_{mode}_fixed_points_ok=1", flush=True)


def load_reference(model_ref: str) -> tuple[Any, Any]:
    """Load the checkpoint into mlx-vlm's graph without running remote code."""

    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx import nn
    from mlx_vlm.models.llada2_moe import Model, ModelConfig

    from mlx_worker.native_mlx.bootstrap import _load_tokenizer

    local = Path(model_ref).expanduser()
    path = local if local.exists() else Path(snapshot_download(model_ref))
    config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    weights: dict[str, mx.array] = {}
    for shard in sorted(path.glob("*.safetensors")):
        weights.update(mx.load(str(shard)))
    model = Model(ModelConfig.from_dict(config))
    nn.quantize(
        model,
        group_size=config["quantization"]["group_size"],
        bits=config["quantization"]["bits"],
        class_predicate=lambda name, module: (
            hasattr(module, "to_quantized") and f"{name}.scales" in weights
        ),
    )
    model.load_weights(list(weights.items()), strict=True)
    _, tokenizer, _ = _load_tokenizer(path)
    return model, tokenizer


def answer_prompts() -> list[str]:
    """Return prompts of different lengths that are answered together."""

    return [
        "A train travels 120 km in 1.5 hours, then 80 km in 1 hour. "
        + "What is its average speed? Show the steps.",
        "Write a Python function that checks whether a string is a palindrome.",
        "Explain in three sentences why the sky is blue.",
        "\n".join(ledger_line(index) for index in range(20))
        + "\nWrite a Python dataclass for one line of this ledger.",
    ]


def ledger_line(index: int) -> str:
    """Return one deterministic, unique line of filler text."""

    goods = ("copper", "timber", "salt", "linen", "glass", "barley", "wool")
    ports = ("Bergen", "Porto", "Tallinn", "Genoa", "Cork")
    amount = (index * 7919) % 997
    return (
        f"Line {index}: {amount} crates of {goods[index % 7]} left "
        f"{ports[index % 5]} on ship {index % 89}."
    )


def timed(run: Any) -> tuple[float, Any]:
    """Return how long ``run`` took and its result."""

    started = time.perf_counter()
    result = run()
    return time.perf_counter() - started, result


class Client:
    """Sends requests to the gateway."""

    def __init__(self, port: int, model: str) -> None:
        self.port = port
        self.model = model

    def chat(self, prompt: str, max_tokens: int) -> dict[str, Any]:
        """Return the body of a greedy chat completion."""

        with self._open(prompt, max_tokens, stream=False) as response:
            return json.loads(response.read())

    def answer(self, prompt: str, max_tokens: int) -> str:
        """Return the text of a greedy chat completion."""

        return self.chat(prompt, max_tokens)["choices"][0]["message"]["content"]

    def stream_arrivals(self, prompt: str, max_tokens: int) -> list[float]:
        """Return the seconds after which each piece of text arrived."""

        started = time.perf_counter()
        arrivals = []
        with self._open(prompt, max_tokens, stream=True) as response:
            for line in response:
                if b'"content":"' in line and b'"content":""' not in line:
                    arrivals.append(time.perf_counter() - started)
        require(arrivals, "the stream carried no text")
        return arrivals

    def abandon_mid_generation(self, prompt: str, max_tokens: int) -> None:
        """Close a streaming request after its first content events."""

        body = self._payload(prompt, max_tokens, stream=True)
        head = (
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", self.port)) as connection:
            connection.settimeout(60)
            connection.sendall(head.encode() + body)
            received = b""
            while received.count(b"data: ") < 8:
                chunk = connection.recv(4096)
                require(chunk, "the stream ended before it could be abandoned")
                received += chunk

    def metrics(self) -> str:
        """Return the Prometheus metrics page."""

        url = f"http://127.0.0.1:{self.port}/metrics"
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read().decode()

    def _open(self, prompt: str, max_tokens: int, *, stream: bool) -> Any:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=self._payload(prompt, max_tokens, stream=stream),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(request, timeout=290)

    def _payload(self, prompt: str, max_tokens: int, *, stream: bool) -> bytes:
        return json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": stream,
            }
        ).encode()


def metric(page: str, name: str, label: str = "") -> float:
    """Return the first sample of a metric whose labels contain ``label``."""

    for labels, value in re.findall(rf"^{name}\{{(.*)\}} (\S+)$", page, re.MULTILINE):
        if label in labels:
            return float(value)
    raise SystemExit(f"check failed: metric {name} {label} is missing")


def require(condition: Any, message: str) -> None:
    """Stop with a message unless a condition holds."""

    if not condition:
        raise SystemExit(f"check failed: {message}")


if __name__ == "__main__":
    main()
