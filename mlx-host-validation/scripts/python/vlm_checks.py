"""Host-only HTTP validation helpers for native VLM and document OCR serving."""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any

import mlx.core as mx
import numpy as np
from PIL import Image


def _fail(message: str) -> None:
    print(f"check failed: {message}", file=sys.stderr)
    raise SystemExit(1)


def _post_json(
    port: int,
    path: str,
    payload: dict[str, Any],
    *,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any], float]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return resp.status, json.loads(resp.read().decode("utf-8")), elapsed_ms
    except urllib.error.HTTPError as exc:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = {"raw": raw}
        return exc.code, parsed, elapsed_ms


def _solid_png_uri(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    img = Image.new("RGB", (width, height), rgb)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _check_resize_parity() -> None:
    from mlx_benchmark.vlm import build_image_chat_prompt
    from mlx_worker.native_mlx.vision.metal_preprocess import (
        pil_exact_bicubic_resize_metal,
        preprocess_qwen3_vl_metal,
    )
    from mlx_worker.native_mlx.vision.preprocess import (
        Qwen3VLImageConfig,
        _pil_preprocess_qwen3_vl_single,
        decode_image_source,
        smart_resize_image,
    )

    cfg = Qwen3VLImageConfig()
    for scene, w, h in (("screenshot", 1440, 900), ("pdf", 1024, 1448)):
        _, (uri,), _ = build_image_chat_prompt(
            scene=scene,
            width=w,
            height=h,
            seed=20260715,
            index=0,
            shared_image=False,
            material="measured",
        )
        img = decode_image_source(uri, allow_local_paths=False).image
        th, tw = smart_resize_image(
            h, w, factor=32, min_pixels=cfg.min_pixels, max_pixels=cfg.max_pixels
        )
        pil_u8 = np.asarray(
            img.resize((tw, th), resample=Image.Resampling.BICUBIC), dtype=np.uint8
        )
        met_u8 = np.array(
            pil_exact_bicubic_resize_metal(
                mx.array(np.asarray(img, dtype=np.uint8)), th, tw
            )
        )
        if not np.array_equal(pil_u8, met_u8):
            diff = int(
                np.max(np.abs(pil_u8.astype(np.int32) - met_u8.astype(np.int32)))
            )
            _fail(
                f"Metal bicubic resize differed from PIL on {scene}: max_u8_err={diff}"
            )
        p_pil = _pil_preprocess_qwen3_vl_single(img, th, tw, cfg)
        p_met = preprocess_qwen3_vl_metal(img, th, tw, cfg)
        mx.eval(p_pil, p_met)
        patch_err = float(mx.max(mx.abs(p_pil - p_met)).item())
        if patch_err >= 1e-6:
            _fail(f"Metal patchify diff {patch_err} >= 1e-6 on {scene}")
    print("vlm_metal_resize_parity_ok=1")


def _check_qwen3_vl(port: int, model: str) -> None:
    import mlx_vlm
    from mlx_vlm.prompt_utils import apply_chat_template

    from mlx_benchmark.vlm import build_image_chat_prompt
    from mlx_worker.native_mlx.vision.preprocess import decode_image_source

    text_q, (screenshot_uri,), _ = build_image_chat_prompt(
        scene="screenshot",
        width=1440,
        height=900,
        seed=20260715,
        index=0,
        shared_image=False,
        material="measured",
    )
    assert len(screenshot_uri) > 4096

    status, cold_resp, cold_ms = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": screenshot_uri}},
                        {"type": "text", "text": text_q},
                    ],
                }
            ],
            "max_tokens": 32,
            "temperature": 0.0,
            "stream": False,
        },
    )
    if status != 200:
        _fail(f"Qwen3-VL screenshot request failed with {status}: {cold_resp}")
    native_text = cold_resp["choices"][0]["message"]["content"]

    status_txt, txt_resp, _ = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "user", "content": "Reply with the exact word: READY"}
            ],
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": False,
        },
    )
    if status_txt != 200:
        _fail(f"Qwen3-VL text-only request failed with {status_txt}: {txt_resp}")

    ref_model, ref_proc = mlx_vlm.load(model)
    ref_prompt = apply_chat_template(ref_proc, ref_model.config, text_q, num_images=1)
    decoded_img = decode_image_source(screenshot_uri, allow_local_paths=False).image
    ref_out = mlx_vlm.generate(
        ref_model,
        ref_proc,
        ref_prompt,
        image=[decoded_img],
        max_tokens=32,
        temperature=0.0,
        verbose=False,
    )
    if native_text != ref_out.text:
        _fail(
            f"Qwen3-VL greedy parity mismatch:\n  native={native_text!r}\n  ref   ={ref_out.text!r}"
        )
    del ref_model, ref_proc
    mx.clear_cache()
    print("vlm_qwen3_parity_ok=1")

    status2, warm_resp, warm_ms = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": screenshot_uri}},
                        {"type": "text", "text": text_q},
                    ],
                },
                {"role": "assistant", "content": native_text},
                {
                    "role": "user",
                    "content": "Repeat only the workspace title shown at the top.",
                },
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        },
    )
    if status2 != 200:
        _fail(f"Qwen3-VL warm follow-up failed with {status2}: {warm_resp}")
    cached_tokens = (
        warm_resp.get("usage", {})
        .get("prompt_tokens_details", {})
        .get("cached_tokens", 0)
    )
    if not cached_tokens or int(cached_tokens) < 512:
        _fail(
            f"expected warm multi-turn cached_tokens >= 512, got {cached_tokens} "
            f"(cold_ms={cold_ms:.1f}, warm_ms={warm_ms:.1f})"
        )
    print(f"vlm_qwen3_cache_hit_ok=1 cached_tokens={cached_tokens}")

    status_vc, vc_resp, vc_ms = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "Be concise and factual."},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": screenshot_uri}},
                        {"type": "text", "text": "Name the application title."},
                    ],
                },
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        },
    )
    if status_vc != 200:
        _fail(
            f"Qwen3-VL vision-cache cross-system request failed: {status_vc} {vc_resp}"
        )
    print(f"vlm_qwen3_vision_cache_ok=1 cross_system_ms={vc_ms:.1f}")

    red_uri = _solid_png_uri(320, 240, (220, 20, 20))
    blue_uri = _solid_png_uri(320, 240, (20, 40, 220))
    q_color = "What single primary color fills this entire image?"
    st_r, resp_r, _ = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": red_uri}},
                        {"type": "text", "text": q_color},
                    ],
                }
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        },
    )
    st_b, resp_b, _ = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": blue_uri}},
                        {"type": "text", "text": q_color},
                    ],
                }
            ],
            "max_tokens": 16,
            "temperature": 0.0,
            "stream": False,
        },
    )
    if st_r != 200 or st_b != 200:
        _fail(f"anti-collision requests failed: red={st_r}, blue={st_b}")
    ans_r = resp_r["choices"][0]["message"]["content"].lower()
    ans_b = resp_b["choices"][0]["message"]["content"].lower()
    blue_cached = (
        resp_b.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens", 0)
        or 0
    )
    if "red" not in ans_r or "blue" not in ans_b or int(blue_cached) >= 32:
        _fail(
            f"anti-collision failed: red={ans_r!r}, blue={ans_b!r}, blue_cached={blue_cached}"
        )
    print("vlm_qwen3_anticollision_ok=1")

    for label, bad_url in (
        ("remote-https", "https://example.com/secret.png"),
        ("local-path", "/etc/hosts"),
    ):
        st_bad, body_bad, _ = _post_json(
            port,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": bad_url}},
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ],
                "max_tokens": 8,
                "temperature": 0.0,
                "stream": False,
            },
        )
        if st_bad != 400:
            _fail(f"security check {label} expected 400, got {st_bad}: {body_bad}")
    print("vlm_security_ok=1")


def _check_deepseek_ocr2(port: int, model: str) -> None:
    from mlx_benchmark.vlm import build_image_chat_prompt

    prompt_text, (pdf_uri,), _ = build_image_chat_prompt(
        scene="pdf",
        width=1024,
        height=1448,
        seed=20260715,
        index=0,
        shared_image=False,
        material="measured",
    )
    status, resp, elapsed_ms = _post_json(
        port,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": pdf_uri}},
                        {"type": "text", "text": prompt_text},
                    ],
                }
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "stream": False,
        },
    )
    if status != 200:
        _fail(f"DeepSeek-OCR-2 request failed with {status}: {resp}")
    out_text = resp["choices"][0]["message"]["content"]
    expected_substrings = (
        "<|ref|>table<|/ref|>",
        "1. Section A-1: latency 146 ms across M4 Pro cores.",
        "Note B-1: memory budget 811 MiB with zero swap.",
        "2. Section A-2: latency 654 ms across M4 Pro cores.",
        "Note B-2: memory budget 82 MiB with zero swap.",
    )
    for expected in expected_substrings:
        if expected not in out_text:
            _fail(f"DeepSeek-OCR-2 output missing {expected!r}; got {out_text!r}")
    print(f"vlm_deepseek_ocr2_parity_ok=1 elapsed_ms={elapsed_ms:.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Native VLM host validation checks")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("resize-parity")
    q_parser = sub.add_parser("qwen3-vl")
    q_parser.add_argument("--port", type=int, required=True)
    q_parser.add_argument("--model", required=True)
    o_parser = sub.add_parser("deepseek-ocr2")
    o_parser.add_argument("--port", type=int, required=True)
    o_parser.add_argument("--model", required=True)
    args = parser.parse_args()
    if args.command == "resize-parity":
        _check_resize_parity()
    elif args.command == "qwen3-vl":
        _check_qwen3_vl(args.port, args.model)
    elif args.command == "deepseek-ocr2":
        _check_deepseek_ocr2(args.port, args.model)


if __name__ == "__main__":
    main()
