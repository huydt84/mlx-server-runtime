# MLX Air Benchmark Report

- Run: `mla-optimized-c55fc68`
- Status: `succeeded`
- Suite: `mla`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| mla_coder | mla_native | mla_long_context_16k_c1 | **tpot (ms)** | 4 | 15.750 | 15.641 | 15.256–16.460 | 3.69% | 16.389 |
| mla_coder | mla_native | mla_long_context_16k_c1 | ttft (ms) | 4 | 28345.779 | 28364.696 | 28259.365–28394.358 | 0.22% | 28393.644 |
| mla_coder | mla_native | mla_long_context_16k_c1 | end_to_end_latency (ms) | 4 | 29947.808 | 29974.565 | 29504.877–30337.228 | 1.41% | 30328.337 |
| mla_coder | mla_native | mla_long_context_16k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 3.430 | 3.431 | 2.629–4.227 | 26.72% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 27.165 | 27.239 | 26.853–27.330 | 0.81% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | ttft (ms) | 4 | 9318.365 | 9340.118 | 9137.456–9455.768 | 1.46% | 15306.856 |
| mla_coder | mla_native | mla_long_context_32k_c4 | tpot (ms) | 4 | 73.470 | 73.190 | 73.072–74.428 | 0.88% | 119.148 |
| mla_coder | mla_native | mla_long_context_32k_c4 | end_to_end_latency (ms) | 4 | 18624.053 | 18684.388 | 18390.520–18736.918 | 0.85% | 18811.880 |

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
