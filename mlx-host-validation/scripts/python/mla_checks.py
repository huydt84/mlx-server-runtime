"""Host-only checks for native Multi-Head Latent Attention serving."""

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

BYTES_PER_LATENT_TOKEN = 27 * 576 * 2
KV_LIMIT_BYTES = 1536 * 1024 * 1024
NEEDLE = "copper-lantern-7319"
PARITY_TOKENS = 48
MIN_MATCHED_SHARE = 0.75
TIE_MARGIN = 0.0625
RELEASE_TIMEOUT_SECONDS = 15


def main() -> None:
    """Run the reference or the gateway stage."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("reference", "gateway"))
    parser.add_argument("--model", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--port", type=int)
    arguments = parser.parse_args()
    if arguments.stage == "reference":
        write_reference(arguments.model, arguments.reference)
    else:
        check_gateway(arguments.port, arguments.model, arguments.reference)


def write_reference(model_ref: str, output: Path) -> None:
    """Record mlx-lm greedy completions and each token's lead over the runner-up."""

    import mlx.core as mx
    from mlx_lm import load, stream_generate
    from mlx_lm.sample_utils import make_sampler

    model, tokenizer = load(model_ref)
    answers = {}
    for name, prompt in (parity_prompts() | concurrent_prompts()).items():
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], add_generation_prompt=True
        )
        chosen: list[int] = []
        margins: list[float] = []
        for chunk in stream_generate(
            model,
            tokenizer,
            tokens,
            max_tokens=PARITY_TOKENS,
            sampler=make_sampler(0.0),
        ):
            second, first = mx.sort(chunk.logprobs)[-2:].tolist()
            if chunk.token not in tokenizer.eos_token_ids:
                chosen.append(chunk.token)
                margins.append(first - second)
        answers[name] = {
            "prefixes": [
                tokenizer.decode(chosen[:count]).lstrip()
                for count in range(len(chosen) + 1)
            ],
            "margins": margins,
        }
        print(f"reference_{name}_prompt_tokens={len(tokens)}", flush=True)
    output.write_text(json.dumps(answers), encoding="utf-8")


def check_gateway(port: int, model: str, reference: Path) -> None:
    """Check parity, prefix reuse, concurrency, cancellation, and long recall."""

    client = Client(port, model)
    answers = json.loads(reference.read_text(encoding="utf-8"))
    matched = 0
    for name, prompt in parity_prompts().items():
        body = client.chat(prompt, PARITY_TOKENS)
        text = body["choices"][0]["message"]["content"]
        matched += check_parity(name, text, **answers[name])

    repeated = client.chat(parity_prompts()["long"], PARITY_TOKENS)
    cached = repeated["usage"]["prompt_tokens_details"]["cached_tokens"]
    print(f"mla_prefix_cached_tokens={cached}")
    require(cached >= 4096, "a repeated long prompt did not reuse its prefix")
    check_parity(
        "reused", repeated["choices"][0]["message"]["content"], **answers["long"]
    )
    print("mla_prefix_reuse_ok=1", flush=True)

    matched += check_concurrency(client, answers)
    expected = sum(len(answer["margins"]) for answer in answers.values())
    print(f"mla_matched_tokens={matched}/{expected}")
    require(
        matched >= MIN_MATCHED_SHARE * expected,
        "ties ended too many completions early to call this parity",
    )
    check_cancellation(client)
    check_long_recall(client)


def check_parity(
    name: str, text: str, prefixes: list[str], margins: list[float]
) -> int:
    """Require mlx-lm's tokens up to the first tie in half-precision logits.

    Logits between 16 and 32 are 1/64 apart in float16, so a lead of at most
    ``TIE_MARGIN`` over the runner-up is within rounding of the KV layout.

    Returns:
        How many reference tokens the completion matched.
    """

    text = text.lstrip()
    matched = sum(text.startswith(prefix) for prefix in prefixes[1:])
    print(f"mla_{name}_matched_tokens={matched}/{len(margins)}")
    if text != prefixes[-1]:
        margin = margins[matched] if matched < len(margins) else float("inf")
        print(f"mla_{name}_divergence_margin={margin:.4f}")
        require(
            margin <= TIE_MARGIN,
            f"{name} differs from mlx-lm:\n{text!r}\n{prefixes[-1]!r}",
        )
    print(f"mla_{name}_parity_ok=1", flush=True)
    return matched


def check_concurrency(client: Client, answers: dict[str, Any]) -> int:
    """Require four ragged rows decoded together to match mlx-lm.

    Returns:
        How many reference tokens the four completions matched.
    """

    prompts = concurrent_prompts()
    with ThreadPoolExecutor(len(prompts)) as pool:
        texts = pool.map(
            lambda prompt: client.answer(prompt, PARITY_TOKENS), prompts.values()
        )
        matched = sum(
            check_parity(name, text, **answers[name])
            for name, text in zip(prompts, texts, strict=True)
        )
    print("mla_concurrent_decode_ok=1", flush=True)
    return matched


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
    print(f"mla_request_pages_before={before:.0f}")
    print(f"mla_request_pages_after_cancellation={after:.0f}")
    require(after == before, "an abandoned generation kept latent pages")
    print("mla_cancellation_ok=1", flush=True)


def pages_outside_prefix_cache(client: Client) -> float:
    """Return used pages the prefix cache does not hold, after a tiny request.

    The worker reports page counts while it finishes a request, so the tiny
    request's own partial page is part of the count.
    """

    client.answer("Reply with OK.", 2)
    time.sleep(1)
    page = client.metrics()
    used = metric(page, "mlx_kv_cache_pages_by_backend", 'state="used"')
    return used - metric(page, "mlx_prefix_cache_entries_by_backend")


def check_long_recall(client: Client) -> None:
    """Require recall from a 32K prompt inside the 1.5 GiB latent pool."""

    lines = [ledger_line(index) for index in range(1340)]
    lines.insert(400, f"The vault passphrase is {NEEDLE}.")
    prompt = "\n".join(lines) + "\nWhat is the vault passphrase? Reply with it only."
    started = time.perf_counter()
    body = client.chat(prompt, 24)
    prompt_tokens = body["usage"]["prompt_tokens"]
    active = metric(client.metrics(), "mlx_kv_cache_active_bytes_by_backend")
    print(f"mla_long_prompt_tokens={prompt_tokens}")
    print(f"mla_long_seconds={time.perf_counter() - started:.1f}")
    print(f"mla_long_active_kv_mib={active / 2**20:.0f}")
    require(prompt_tokens >= 30_000, "the long prompt is shorter than 30K tokens")
    text = body["choices"][0]["message"]["content"]
    require(NEEDLE in text, f"the needle was not recalled: {text!r}")
    require(
        prompt_tokens * BYTES_PER_LATENT_TOKEN * 0.95 <= active < KV_LIMIT_BYTES,
        "active KV memory does not match the latent pool layout",
    )
    print("mla_long_recall_ok=1", flush=True)


def ledger_line(index: int) -> str:
    """Return one deterministic, unique line of filler text."""

    goods = ("copper", "timber", "salt", "linen", "glass", "barley", "wool")
    ports = ("Bergen", "Porto", "Tallinn", "Genoa", "Cork")
    amount = (index * 7919) % 997
    return (
        f"Line {index}: {amount} crates of {goods[index % 7]} left "
        f"{ports[index % 5]} on ship {index % 89}."
    )


def ledger(lines: int) -> str:
    """Return the first ``lines`` ledger lines."""

    return "\n".join(ledger_line(index) for index in range(lines))


def parity_prompts() -> dict[str, str]:
    """Return the short and the 8K-token parity prompts."""

    return {
        "short": "Write a Python function that checks whether a string is a palindrome.",
        "long": ledger(360) + "\nExplain in two sentences what this ledger records.",
    }


def concurrent_prompts() -> dict[str, str]:
    """Return four prompts of different lengths that share a ledger."""

    tasks = (
        "Describe the format of one ledger line.",
        "Name three goods and three ports that the ledger mentions, as a list.",
        "Write a Python regular expression that parses one ledger line.",
        "Write a Python dataclass for one ledger line, with a type for each field.",
    )
    return {
        f"row_{index}": f"{ledger(100 + 20 * index)}\n{task}"
        for index, task in enumerate(tasks)
    }


class Client:
    """Sends requests to the gateway."""

    def __init__(self, port: int, model: str) -> None:
        self.port = port
        self.model = model

    def chat(self, prompt: str, max_tokens: int) -> dict[str, Any]:
        """Return the body of a greedy chat completion."""

        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/chat/completions",
            data=self._payload(prompt, max_tokens, stream=False),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=290) as response:
            return json.loads(response.read())

    def answer(self, prompt: str, max_tokens: int) -> str:
        """Return the text of a greedy chat completion."""

        return self.chat(prompt, max_tokens)["choices"][0]["message"]["content"]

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
