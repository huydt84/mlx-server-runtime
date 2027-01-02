"""Deterministic prompt-bank generation for MLX Air benchmarks."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Any

from mlx_benchmark import images as image_prompts
from mlx_benchmark import mail_assistant, retrieval, speech, vlm
from mlx_benchmark import world_model as world_prompts

_WORDS = (
    "amber",
    "cedar",
    "indigo",
    "quartz",
    "silver",
    "violet",
    "maple",
    "cobalt",
    "willow",
    "copper",
    "saffron",
    "granite",
    "juniper",
    "pearl",
    "crimson",
    "linen",
)

_CODING_TASKS = (
    "a Python class for an LRU cache with get and put methods in constant time",
    "a Python function that merges overlapping integer intervals",
    "a TypeScript function that debounces another function",
    "a Python function that parses a CSV line with quoted fields",
    "a Rust function that returns the longest common prefix of a slice of strings",
    "a Python generator that yields the nodes of a binary tree level by level",
    "a JSON document describing three books with title, author, year, and tags",
    "a SQL schema for customers, orders, and order items with foreign keys",
    "a Python function that finds the shortest path in a weighted graph",
    "a Go function that validates that brackets in a string are balanced",
    "a Python dataclass for a bank account with deposit and withdraw methods",
    "a JavaScript function that groups an array of objects by a key",
)


@dataclass(frozen=True)
class Prompt:
    """One generated prompt and its reproducibility metadata."""

    group: str
    name: str
    index: int
    target_tokens: int
    text: str
    sha256: str
    system: str | None = None
    audio: bytes | None = None
    audio_seconds: float | None = None
    texts: tuple[str, ...] = ()
    images: tuple[str, ...] = ()
    settings: str = ""


def prompt_messages(prompt: Prompt) -> list[dict[str, Any]]:
    """Return the chat messages sent for ``prompt``."""

    if prompt.images:
        content: Any = [
            {"type": "image_url", "image_url": {"url": uri}} for uri in prompt.images
        ]
        if prompt.text:
            content.append({"type": "text", "text": prompt.text})
    else:
        content = prompt.text
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    if prompt.system is not None:
        messages.insert(0, {"role": "system", "content": prompt.system})
    return messages


def _digest(text: str, system: str | None) -> str:
    material = text if system is None else f"{system}\n\n{text}"
    return hashlib.sha256(material.encode()).hexdigest()


def generate_prompt_bank(configuration: dict[str, Any]) -> dict[str, list[Prompt]]:
    """Generate every selected measured prompt group, keyed by group name."""
    seed = int(configuration["sampling"]["seed"])
    return {
        name: _generate_group(name, definition, seed, "measured")
        for name, definition in configuration["prompts"].items()
    }


def generate_warmup_prompts(
    configuration: dict[str, Any], workload: dict[str, Any]
) -> list[Prompt]:
    """Generate one concurrency's worth of warmup prompts shaped like a workload.

    Warmup prompts use a separate seed namespace, so they never match measured
    prompt text or share a measured prompt's prefix.
    """
    group = workload["prompt_group"]
    definition = {
        **configuration["prompts"][group],
        "count": int(workload["concurrency"]),
    }
    seed = int(configuration["sampling"]["seed"])
    return _generate_group(f"warmup-{group}", definition, seed, "warmup")


def shared_prefix_prime_prompts(
    prompts: list[Prompt], *, trial_index: int, request_count: int
) -> list[Prompt]:
    """Build one non-measured suffix per shared prefix used by a trial.

    A prompt with a system message shares that message with every prompt of
    the same task, so its priming request repeats the system message with a
    benchmark-only user message.
    """

    selected = [
        prompts[(trial_index * request_count + index) % len(prompts)]
        for index in range(request_count)
    ]
    primes: dict[str, Prompt] = {}
    marker = ". Unique suffix "
    for prompt in selected:
        if prompt.images:
            digest = hashlib.sha256("|".join(prompt.images).encode("utf-8")).hexdigest()
            if digest in primes:
                continue
            text = (
                f"Benchmark-only priming turn {trial_index}-{len(primes)}; "
                "briefly acknowledge the image."
            )
            primes[digest] = Prompt(
                group=prompt.group,
                name=f"prime-{prompt.name}",
                index=prompt.index,
                target_tokens=prompt.target_tokens,
                text=text,
                sha256=hashlib.sha256(f"{digest}:{text}".encode()).hexdigest(),
                system=prompt.system,
                images=prompt.images,
            )
            continue
        if prompt.system is not None:
            digest = hashlib.sha256(prompt.system.encode()).hexdigest()
            if digest in primes:
                continue
            text = (
                f"Output language: {mail_assistant.OUTPUT_LANGUAGE}\n\n<email>\n"
                f"Benchmark-only priming email {trial_index}-{len(primes)}; this "
                "email is intentionally absent from measured prompts.\n</email>"
            )
            primes[digest] = Prompt(
                group=prompt.group,
                name=f"prime-{prompt.name}",
                index=prompt.index,
                target_tokens=prompt.target_tokens,
                text=text,
                sha256=_digest(text, prompt.system),
                system=prompt.system,
            )
            continue
        shared, separator, _suffix = prompt.text.partition(marker)
        if not separator:
            raise ValueError(
                f"shared-prefix prompt {prompt.name!r} has no unique-suffix marker"
            )
        digest = hashlib.sha256(shared.encode()).hexdigest()
        if digest in primes:
            continue
        text = (
            f"{shared}. Benchmark-only priming suffix {trial_index}-{len(primes)}; "
            "this suffix is intentionally absent from measured prompts"
        )
        primes[digest] = Prompt(
            group=prompt.group,
            name=f"prime-{prompt.name}",
            index=prompt.index,
            target_tokens=prompt.target_tokens,
            text=text,
            sha256=hashlib.sha256(text.encode()).hexdigest(),
        )
    return list(primes.values())


def _generate_group(
    name: str, definition: dict[str, Any], seed: int, material: str
) -> list[Prompt]:
    group_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{name}".encode()).digest()[:8], "big"
    )
    rng = random.Random(group_seed)
    count = int(definition["count"])
    target_tokens = int(definition["target_tokens"])
    kind = str(definition["kind"])
    prompts: list[Prompt] = []
    tasks = mail_assistant.task_names()
    for index in range(count):
        system: str | None = None
        if kind == "speech":
            sentences = speech.speech_transcript(rng, target_tokens)
            text = " ".join(sentences)
            audio = speech.synthesize_speech(
                sentences,
                voice=str(definition.get("voice", speech.DEFAULT_VOICE)),
                pause_ms=int(definition.get("pause_ms", 0)),
            )
            prompts.append(
                Prompt(
                    group=name,
                    name=f"{name}-{index:04d}",
                    index=index,
                    target_tokens=target_tokens,
                    text=text,
                    sha256=speech.audio_digest(audio),
                    audio=audio,
                    audio_seconds=speech.wav_duration_seconds(audio),
                )
            )
            continue
        if kind == "mail-assistant":
            task = tasks[index % len(tasks)]
            system = mail_assistant.system_message(task)
            text = mail_assistant.user_message(
                rng, index, mail_assistant.body_tokens_for(rng, task, target_tokens)
            )
            prompts.append(
                Prompt(
                    group=name,
                    name=f"{name}-{index:04d}-{task}",
                    index=index,
                    target_tokens=target_tokens,
                    text=text,
                    sha256=_digest(text, system),
                    system=system,
                )
            )
            continue
        if kind == vlm.PROMPT_KIND:
            text, images, digest = vlm.build_image_chat_prompt(
                scene=str(definition.get("scene", "screenshot")),
                width=int(definition["width"]),
                height=int(definition["height"]),
                seed=seed,
                index=index,
                shared_image=bool(definition.get("shared_image", False)),
                material=material,
            )
            prompts.append(
                Prompt(
                    group=name,
                    name=f"{name}-{index:04d}",
                    index=index,
                    target_tokens=target_tokens,
                    text=text,
                    sha256=digest,
                    images=images,
                )
            )
            continue
        if kind == image_prompts.PROMPT_KIND:
            text, settings = image_prompts.image_prompt(definition, index)
            prompts.append(
                Prompt(
                    group=name,
                    name=f"{name}-{index:04d}",
                    index=index,
                    target_tokens=target_tokens,
                    text=text,
                    sha256=image_prompts.prompt_digest(text, settings),
                    settings=settings,
                )
            )
            continue
        if kind == world_prompts.PROMPT_KIND:
            text, settings = world_prompts.world_prompt(definition, index)
            prompts.append(
                Prompt(
                    group=name,
                    name=f"{name}-{index:04d}",
                    index=index,
                    target_tokens=target_tokens,
                    text=text,
                    sha256=world_prompts.prompt_digest(text, settings),
                    settings=settings,
                )
            )
            continue
        if kind == retrieval.PROMPT_KIND:
            texts = retrieval.batch_texts(
                rng,
                _WORDS,
                marker=f"mlx-air {material} {index}",
                count=int(definition["texts"]),
                shortest_tokens=int(definition["shortest_tokens"]),
                longest_tokens=target_tokens,
                query_tokens=int(definition.get("query_tokens", 0)),
            )
            prompts.append(
                Prompt(
                    group=name,
                    name=f"{name}-{index:04d}",
                    index=index,
                    target_tokens=target_tokens,
                    text="",
                    sha256=retrieval.batch_digest(texts),
                    texts=texts,
                )
            )
            continue
        words = [rng.choice(_WORDS) for _ in range(max(1, target_tokens - 8))]
        marker = f"mlx-air {material} {name} {index}"
        if kind == "decode-promoting":
            text = (
                f"{marker}. Produce a detailed numbered sequence with exactly the "
                f"requested number of steps. Source material: {' '.join(words)}"
            )
        elif kind == "coding":
            text = (
                f"Write {_CODING_TASKS[index % len(_CODING_TASKS)]}. Then add a "
                f"short usage example and explain the approach. Task id: {marker}"
            )
        elif kind == "shared-prefix":
            suffixes = int(definition["suffixes_per_group"])
            prefix_index = index // suffixes
            prefix_rng = random.Random(
                int.from_bytes(
                    hashlib.sha256(
                        f"{seed}:{name}:prefix:{prefix_index}".encode()
                    ).digest()[:8],
                    "big",
                )
            )
            shared_tokens = max(1, target_tokens * 3 // 4)
            shared = " ".join(prefix_rng.choice(_WORDS) for _ in range(shared_tokens))
            suffix = " ".join(words[: max(1, target_tokens - shared_tokens - 8)])
            text = (
                f"mlx-air shared prefix {prefix_index}: {shared}. "
                f"Unique suffix {index}: {suffix}"
            )
        elif kind == "cache-pressure":
            unique = hashlib.sha256(
                f"{seed}:{name}:unique:{index}".encode()
            ).hexdigest()
            text = f"{marker} unique-prefix-{unique}. Summarize: {' '.join(words)}"
        else:
            text = f"{marker}. Summarize the following material: {' '.join(words)}"
        prompts.append(
            Prompt(
                group=name,
                name=f"{name}-{index:04d}",
                index=index,
                target_tokens=target_tokens,
                text=text,
                sha256=hashlib.sha256(text.encode()).hexdigest(),
            )
        )
    return prompts
