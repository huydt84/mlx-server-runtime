# MLX Air Benchmark Report

- Run: `vlm-baseline-b825ffc`
- Status: `succeeded`
- Suite: `vlm`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | **end_to_end_latency (ms)** | 4 | 2141.635 | 2141.144 | 2139.532–2144.719 | 0.10% | 2154.486 |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | ttft (ms) | 4 | 1756.806 | 1755.851 | 1754.336–1761.186 | 0.18% | 1771.799 |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | tpot (ms) | 4 | 3.024 | 3.025 | 3.009–3.037 | 0.49% | 3.105 |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | aggregate_output_tokens_per_second (tokens/s) | 4 | 59.764 | 59.777 | 59.678–59.823 | 0.10% | — |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | **ttft (ms)** | 4 | 87.037 | 87.100 | 86.408–87.541 | 0.60% | 88.429 |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | tpot (ms) | 4 | 12.323 | 12.322 | 12.295–12.352 | 0.25% | 12.500 |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | end_to_end_latency (ms) | 4 | 864.672 | 864.716 | 862.400–866.855 | 0.24% | 876.853 |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | aggregate_output_tokens_per_second (tokens/s) | 4 | 74.009 | 74.005 | 73.820–74.204 | 0.25% | — |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | **ttft (ms)** | 4 | 3310.022 | 3304.383 | 3302.374–3328.948 | 0.38% | 3347.974 |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | tpot (ms) | 4 | 12.343 | 12.324 | 12.281–12.443 | 0.58% | 12.678 |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | end_to_end_latency (ms) | 4 | 4088.908 | 4081.338 | 4078.799–4114.158 | 0.41% | 4140.331 |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 15.652 | 15.681 | 15.556–15.690 | 0.41% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | 0 | sequential | 1 | 4 | 0 |
| 1 | vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | 1 | sequential | 1 | 4 | 0 |
| 1 | ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | 0 | sequential | 1 | 4 | 0 |
| 1 | ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | 1 | sequential | 1 | 4 | 0 |
| 2 | vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | 0 | sequential | 1 | 4 | 0 |
| 2 | vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | 1 | sequential | 1 | 4 | 0 |
| 2 | ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | 0 | sequential | 1 | 4 | 0 |
| 2 | ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | 1 | sequential | 1 | 4 | 0 |
