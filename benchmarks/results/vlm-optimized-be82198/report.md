# MLX Air Benchmark Report

- Run: `vlm-optimized-be82198`
- Status: `succeeded`
- Suite: `vlm`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | **end_to_end_latency (ms)** | 4 | 1852.289 | 1850.252 | 1848.365–1860.286 | 0.29% | 1876.015 |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | ttft (ms) | 4 | 1470.997 | 1469.093 | 1468.162–1477.639 | 0.30% | 1493.994 |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | tpot (ms) | 4 | 2.997 | 2.996 | 2.988–3.007 | 0.33% | 3.038 |
| ocr_deepseek2 | vlm_native | ocr_dense_pdf_page | aggregate_output_tokens_per_second (tokens/s) | 4 | 69.100 | 69.176 | 68.803–69.246 | 0.29% | — |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | **ttft (ms)** | 4 | 67.251 | 67.248 | 67.173–67.335 | 0.12% | 67.638 |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | tpot (ms) | 4 | 12.119 | 12.092 | 12.070–12.222 | 0.58% | 12.243 |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | end_to_end_latency (ms) | 4 | 832.009 | 830.297 | 828.828–838.613 | 0.55% | 840.192 |
| vlm_qwen3 | vlm_native | vlm_multiturn_cached_image | aggregate_output_tokens_per_second (tokens/s) | 4 | 76.916 | 77.073 | 76.309–77.210 | 0.54% | — |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | **ttft (ms)** | 4 | 3139.308 | 3139.980 | 3136.432–3140.840 | 0.07% | 3167.652 |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | tpot (ms) | 4 | 12.091 | 12.091 | 12.082–12.101 | 0.09% | 12.113 |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | end_to_end_latency (ms) | 4 | 3902.314 | 3902.980 | 3899.968–3903.327 | 0.04% | 3930.528 |
| vlm_qwen3 | vlm_native | vlm_screenshot_ttft_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 16.400 | 16.397 | 16.396–16.410 | 0.04% | — |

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
