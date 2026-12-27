# MLX Air Benchmark Report

- Run: `mla-optimized-57766c2`
- Status: `succeeded`
- Suite: `mla`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| mla_coder | mla_native | mla_long_context_16k_c1 | **tpot (ms)** | 4 | 13.259 | 13.257 | 13.207–13.315 | 0.34% | 13.308 |
| mla_coder | mla_native | mla_long_context_16k_c1 | ttft (ms) | 4 | 40909.273 | 40895.584 | 40840.169–41005.754 | 0.17% | 40991.660 |
| mla_coder | mla_native | mla_long_context_16k_c1 | end_to_end_latency (ms) | 4 | 42111.179 | 42077.022 | 41593.412–42697.260 | 1.38% | 42671.603 |
| mla_coder | mla_native | mla_long_context_16k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 2.151 | 2.148 | 1.297–3.010 | 45.80% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 21.736 | 21.743 | 20.675–22.785 | 5.52% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | ttft (ms) | 4 | 12790.320 | 12665.212 | 12252.494–13578.364 | 5.01% | 19739.450 |
| mla_coder | mla_native | mla_long_context_32k_c4 | tpot (ms) | 4 | 79.163 | 79.215 | 77.136–81.087 | 2.04% | 124.999 |
| mla_coder | mla_native | mla_long_context_32k_c4 | end_to_end_latency (ms) | 4 | 22471.465 | 22476.377 | 22318.501–22614.605 | 0.73% | 22923.785 |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | mla_coder | mla_native | mla_long_context_16k_c1 | 0 | sequential | 1 | 1 | 0 |
| 1 | mla_coder | mla_native | mla_long_context_16k_c1 | 1 | sequential | 1 | 1 | 0 |
| 1 | mla_coder | mla_native | mla_long_context_32k_c4 | 0 | burst | 4 | 4 | 0 |
| 1 | mla_coder | mla_native | mla_long_context_32k_c4 | 1 | burst | 4 | 4 | 0 |
| 2 | mla_coder | mla_native | mla_long_context_16k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | mla_coder | mla_native | mla_long_context_16k_c1 | 1 | sequential | 1 | 1 | 0 |
| 2 | mla_coder | mla_native | mla_long_context_32k_c4 | 0 | burst | 4 | 4 | 0 |
| 2 | mla_coder | mla_native | mla_long_context_32k_c4 | 1 | burst | 4 | 4 | 0 |
