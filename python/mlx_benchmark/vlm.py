"""Deterministic synthetic multimodal image prompts for VLM and OCR benchmarks."""

from __future__ import annotations

import base64
import hashlib
import io
import random
from functools import lru_cache
from typing import Any

PROMPT_KIND = "image-chat"
SCENE_KINDS = frozenset({"screenshot", "pdf"})

_SCREENSHOT_QUESTIONS = (
    "List the main sections and metrics visible in this application window.",
    "Summarize the status panel and highlighted values shown on this screen.",
    "Describe the navigation items and active chart displayed in the interface.",
    "Identify any warnings, numbers, and button labels visible in this screenshot.",
)

_PDF_PROMPT = "<image>\n<|grounding|>Convert the document to markdown."


@lru_cache(maxsize=32)
def _render_scene_png_data_uri(
    scene: str,
    width: int,
    height: int,
    variant_seed: int,
) -> tuple[str, str]:
    """Render a deterministic synthetic PNG data URI and its SHA-256 digest."""

    rng = random.Random(variant_seed)
    if scene == "pdf":
        image = _render_dense_pdf_page(width, height, rng)
    else:
        image = _render_desktop_screenshot(width, height, rng)
    buf = io.BytesIO()
    image.save(buf, format="PNG", compress_level=1)
    raw = buf.getvalue()
    digest = hashlib.sha256(raw).hexdigest()
    uri = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
    return uri, digest


def build_image_chat_prompt(
    *,
    scene: str,
    width: int,
    height: int,
    seed: int,
    index: int,
    shared_image: bool,
    material: str,
) -> tuple[str, tuple[str, ...], str]:
    """Return ``(text, (image_data_uri,), sha256)`` for one VLM benchmark prompt."""

    image_key = 0 if shared_image else index
    variant_seed = int.from_bytes(
        hashlib.sha256(
            f"{seed}:{material}:{scene}:{width}x{height}:{image_key}".encode()
        ).digest()[:8],
        "big",
    )
    uri, img_digest = _render_scene_png_data_uri(scene, width, height, variant_seed)
    if scene == "pdf":
        text = _PDF_PROMPT
    else:
        question = _SCREENSHOT_QUESTIONS[index % len(_SCREENSHOT_QUESTIONS)]
        text = f"Request {material}-{index}: {question}"
    combined = hashlib.sha256(f"{img_digest}:{text}".encode()).hexdigest()
    return text, (uri,), combined


def _render_desktop_screenshot(width: int, height: int, rng: random.Random) -> Any:
    from PIL import Image, ImageDraw

    bg = (242 + rng.randint(-6, 6), 245 + rng.randint(-6, 6), 250)
    image = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(image)
    nav_w = max(180, width // 6)
    top_h = max(48, height // 15)
    draw.rectangle([0, 0, width, top_h], fill=(24, 30, 44))
    draw.rectangle([0, top_h, nav_w, height], fill=(35, 43, 60))
    draw.text((18, top_h // 3), "MLX Air Local Agent Workspace", fill=(240, 244, 252))
    nav_items = ("Overview", "Models", "Retrieval", "Vision", "Benchmarks", "Logs")
    for idx, label in enumerate(nav_items):
        y = top_h + 24 + idx * 44
        fill = (
            (66, 98, 168)
            if idx == (rng.randint(0, len(nav_items) - 1))
            else (48, 58, 78)
        )
        draw.rectangle([14, y, nav_w - 14, y + 32], fill=fill)
        draw.text((28, y + 9), label, fill=(235, 240, 248))
    card_top = top_h + 24
    card_w = (width - nav_w - 72) // 3
    card_h = max(110, height // 6)
    metrics = (
        ("Active Requests", f"{rng.randint(1, 16)}"),
        ("KV Residency", f"{rng.randint(24, 78)}%"),
        ("Throughput", f"{rng.randint(60, 240)} tok/s"),
    )
    for col, (title, value) in enumerate(metrics):
        x0 = nav_w + 24 + col * (card_w + 12)
        draw.rectangle(
            [x0, card_top, x0 + card_w, card_top + card_h],
            fill=(255, 255, 255),
            outline=(205, 212, 224),
            width=2,
        )
        draw.text((x0 + 16, card_top + 16), title, fill=(95, 106, 124))
        draw.text((x0 + 16, card_top + 52), value, fill=(22, 30, 46))
    chart_top = card_top + card_h + 24
    chart_bottom = height - 28
    chart_left = nav_w + 24
    chart_right = width - 24
    draw.rectangle(
        [chart_left, chart_top, chart_right, chart_bottom],
        fill=(255, 255, 255),
        outline=(205, 212, 224),
        width=2,
    )
    bars = 12
    bar_span = max(20, (chart_right - chart_left - 48) // bars)
    for i in range(bars):
        bx0 = chart_left + 24 + i * bar_span
        bx1 = bx0 + max(10, bar_span - 12)
        bar_h = rng.randint(40, max(60, chart_bottom - chart_top - 80))
        draw.rectangle(
            [bx0, chart_bottom - 36 - bar_h, bx1, chart_bottom - 36],
            fill=(56, 118, 214) if i % 2 == 0 else (72, 168, 126),
        )
        draw.text((bx0 + 2, chart_bottom - 24), f"T{i + 1}", fill=(75, 84, 98))
    return image


def _render_dense_pdf_page(width: int, height: int, rng: random.Random) -> Any:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    margin = 48
    draw.text(
        (margin, margin),
        f"Technical Benchmark Report #{rng.randint(100, 999)}",
        fill=(15, 15, 15),
    )
    draw.line(
        [(margin, margin + 28), (width - margin, margin + 28)],
        fill=(40, 40, 40),
        width=2,
    )
    col_gap = 36
    col_w = (width - 2 * margin - col_gap) // 2
    y = margin + 48
    for row in range(18):
        val_a = rng.randint(10, 999)
        val_b = rng.randint(10, 999)
        draw.text(
            (margin, y),
            f"{row + 1}. Section A-{row + 1}: latency {val_a} ms across M4 Pro cores.",
            fill=(25, 25, 25),
        )
        draw.text(
            (margin + col_w + col_gap, y),
            f"Note B-{row + 1}: memory budget {val_b} MiB with zero swap.",
            fill=(25, 25, 25),
        )
        y += 28
    table_top = y + 24
    cols = ("Workload", "Latency (ms)", "Throughput", "Status")
    col_step = (width - 2 * margin) // len(cols)
    draw.rectangle(
        [margin, table_top, width - margin, table_top + 32],
        fill=(230, 236, 245),
        outline=(80, 80, 80),
    )
    for idx, heading in enumerate(cols):
        draw.text(
            (margin + idx * col_step + 10, table_top + 9), heading, fill=(10, 10, 10)
        )
    for r in range(8):
        ry = table_top + 32 + r * 30
        if ry + 30 > height - margin:
            break
        draw.rectangle([margin, ry, width - margin, ry + 30], outline=(140, 140, 140))
        cells = (
            f"case_{r + 1}",
            f"{rng.randint(12, 420)}.{rng.randint(0, 9)}",
            f"{rng.randint(40, 320)} tok/s",
            "PASS",
        )
        for idx, cell in enumerate(cells):
            draw.text((margin + idx * col_step + 10, ry + 8), cell, fill=(20, 20, 20))
    return image
