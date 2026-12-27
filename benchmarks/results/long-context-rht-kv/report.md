# MLX Air Benchmark Report

- Run: `long-context-rht-kv`
- Status: `succeeded`
- Suite: `long_context`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | long_kv16 | context_30k_c1 | **tpot (ms)** | 2 | 32.696 | 32.696 | 32.693–32.699 | 0.01% | 32.698 |
| packed_tiled | long_kv16 | context_30k_c1 | ttft (ms) | 2 | 71728.870 | 71728.870 | 71561.574–71896.166 | 0.33% | 71879.436 |
| packed_tiled | long_kv16 | context_30k_c1 | end_to_end_latency (ms) | 2 | 73168.183 | 73168.183 | 73001.303–73335.063 | 0.32% | 73318.375 |
| packed_tiled | long_kv16 | context_30k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.601 | 0.601 | 0.600–0.603 | 0.32% | — |
| packed_tiled | long_kv16 | context_60k_c1 | **tpot (ms)** | 2 | 36.975 | 36.975 | 36.941–37.008 | 0.13% | 37.005 |
| packed_tiled | long_kv16 | context_60k_c1 | ttft (ms) | 2 | 159736.030 | 159736.030 | 157930.888–161541.171 | 1.60% | 161360.657 |
| packed_tiled | long_kv16 | context_60k_c1 | end_to_end_latency (ms) | 2 | 164433.022 | 164433.022 | 162632.078–166233.966 | 1.55% | 166053.872 |
| packed_tiled | long_kv16 | context_60k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.779 | 0.779 | 0.770–0.787 | 1.55% | — |
| packed_tiled | long_kv16 | decode_128_c1 | **tpot (ms)** | 2 | 28.312 | 28.312 | 28.085–28.539 | 1.13% | 29.047 |
| packed_tiled | long_kv16 | decode_128_c1 | ttft (ms) | 2 | 364.995 | 364.995 | 362.210–367.780 | 1.08% | 377.209 |
| packed_tiled | long_kv16 | decode_128_c1 | end_to_end_latency (ms) | 2 | 3652.761 | 3652.761 | 3621.836–3683.687 | 1.20% | 4060.017 |
| packed_tiled | long_kv16 | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 31.895 | 31.895 | 31.625–32.165 | 1.20% | — |
| packed_tiled | long_kv4 | context_30k_c1 | **tpot (ms)** | 2 | 31.078 | 31.078 | 30.964–31.191 | 0.52% | 31.180 |
| packed_tiled | long_kv4 | context_30k_c1 | ttft (ms) | 2 | 71875.169 | 71875.169 | 71866.981–71883.358 | 0.02% | 71882.539 |
| packed_tiled | long_kv4 | context_30k_c1 | end_to_end_latency (ms) | 2 | 75823.414 | 75823.414 | 75817.087–75829.741 | 0.01% | 75829.109 |
| packed_tiled | long_kv4 | context_30k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 1.688 | 1.688 | 1.688–1.688 | 0.01% | — |
| packed_tiled | long_kv4 | context_60k_c1 | **tpot (ms)** | 2 | 33.867 | 33.867 | 33.383–34.351 | 2.02% | 34.303 |
| packed_tiled | long_kv4 | context_60k_c1 | ttft (ms) | 2 | 158875.955 | 158875.955 | 158796.068–158955.842 | 0.07% | 158947.853 |
| packed_tiled | long_kv4 | context_60k_c1 | end_to_end_latency (ms) | 2 | 160094.619 | 160094.619 | 160031.699–160157.540 | 0.06% | 160151.248 |
| packed_tiled | long_kv4 | context_60k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.225 | 0.225 | 0.225–0.225 | 0.06% | — |
| packed_tiled | long_kv4 | decode_128_c1 | **tpot (ms)** | 2 | 28.949 | 28.949 | 28.901–28.997 | 0.23% | 29.038 |
| packed_tiled | long_kv4 | decode_128_c1 | ttft (ms) | 2 | 367.117 | 367.117 | 365.572–368.662 | 0.60% | 374.391 |
| packed_tiled | long_kv4 | decode_128_c1 | end_to_end_latency (ms) | 2 | 3885.789 | 3885.789 | 3881.240–3890.338 | 0.17% | 4057.860 |
| packed_tiled | long_kv4 | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 31.460 | 31.460 | 31.423–31.497 | 0.17% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | packed_tiled | long_kv16 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | long_kv16 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 1 | packed_tiled | long_kv16 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
| 1 | packed_tiled | long_kv4 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | long_kv4 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 1 | packed_tiled | long_kv4 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv4 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | long_kv4 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv4 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv16 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | long_kv16 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv16 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
