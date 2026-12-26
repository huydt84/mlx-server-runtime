# MLX Air Benchmark Report

- Run: `out_kv2`
- Status: `succeeded`
- Suite: `long_context`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | long_kv16 | context_30k_c1 | **tpot (ms)** | 2 | 34.711 | 34.711 | 32.805–36.617 | 7.76% | 36.426 |
| packed_tiled | long_kv16 | context_30k_c1 | ttft (ms) | 2 | 87970.172 | 87970.172 | 79980.602–95959.742 | 12.84% | 95160.785 |
| packed_tiled | long_kv16 | context_30k_c1 | end_to_end_latency (ms) | 2 | 89216.175 | 89216.175 | 81144.797–97287.553 | 12.79% | 96480.416 |
| packed_tiled | long_kv16 | context_30k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.396 | 0.396 | 0.360–0.431 | 12.79% | — |
| packed_tiled | long_kv16 | context_60k_c1 | **tpot (ms)** | 2 | 41.057 | 41.057 | 36.237–45.877 | 16.60% | 45.395 |
| packed_tiled | long_kv16 | context_60k_c1 | ttft (ms) | 2 | 188467.397 | 188467.397 | 182650.513–194284.280 | 4.36% | 193702.592 |
| packed_tiled | long_kv16 | context_60k_c1 | end_to_end_latency (ms) | 2 | 193694.599 | 193694.599 | 187258.012–200131.185 | 4.70% | 199487.527 |
| packed_tiled | long_kv16 | context_60k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.662 | 0.662 | 0.640–0.684 | 4.70% | — |
| packed_tiled | long_kv16 | decode_128_c1 | **tpot (ms)** | 2 | 28.608 | 28.608 | 27.607–29.609 | 4.95% | 30.259 |
| packed_tiled | long_kv16 | decode_128_c1 | ttft (ms) | 2 | 410.995 | 410.995 | 402.282–419.708 | 3.00% | 432.322 |
| packed_tiled | long_kv16 | decode_128_c1 | end_to_end_latency (ms) | 2 | 3962.257 | 3962.257 | 3854.012–4070.502 | 3.86% | 4199.682 |
| packed_tiled | long_kv16 | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 31.255 | 31.255 | 30.401–32.109 | 3.86% | — |
| packed_tiled | long_kv4 | context_30k_c1 | **tpot (ms)** | 2 | 31.985 | 31.985 | 31.222–32.748 | 3.37% | 32.672 |
| packed_tiled | long_kv4 | context_30k_c1 | ttft (ms) | 2 | 87445.342 | 87445.342 | 86121.020–88769.664 | 2.14% | 88637.232 |
| packed_tiled | long_kv4 | context_30k_c1 | end_to_end_latency (ms) | 2 | 91550.836 | 91550.836 | 90116.512–92985.160 | 2.22% | 92841.728 |
| packed_tiled | long_kv4 | context_30k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 1.398 | 1.398 | 1.377–1.420 | 2.22% | — |
| packed_tiled | long_kv4 | context_60k_c1 | **tpot (ms)** | 2 | 80.289 | 80.289 | 33.666–126.912 | 82.12% | 122.250 |
| packed_tiled | long_kv4 | context_60k_c1 | ttft (ms) | 2 | 187754.171 | 187754.171 | 176661.613–198846.730 | 8.36% | 197737.474 |
| packed_tiled | long_kv4 | context_60k_c1 | end_to_end_latency (ms) | 2 | 197996.407 | 197996.407 | 180969.377–215023.438 | 12.16% | 213320.735 |
| packed_tiled | long_kv4 | context_60k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.651 | 0.651 | 0.595–0.707 | 12.16% | — |
| packed_tiled | long_kv4 | decode_128_c1 | **tpot (ms)** | 2 | 28.931 | 28.931 | 28.585–29.278 | 1.69% | 30.319 |
| packed_tiled | long_kv4 | decode_128_c1 | ttft (ms) | 2 | 422.599 | 422.599 | 414.590–430.607 | 2.68% | 467.585 |
| packed_tiled | long_kv4 | decode_128_c1 | end_to_end_latency (ms) | 2 | 4081.078 | 4081.078 | 4056.547–4105.609 | 0.85% | 4254.102 |
| packed_tiled | long_kv4 | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 30.936 | 30.936 | 30.750–31.121 | 0.85% | — |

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
