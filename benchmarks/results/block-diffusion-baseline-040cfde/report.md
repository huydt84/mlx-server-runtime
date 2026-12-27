# MLX Air Benchmark Report

- Run: `block-diffusion-baseline-040cfde`
- Status: `succeeded`
- Suite: `block_diffusion`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 33.329 | 33.261 | 33.173–33.620 | 0.60% | — |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | ttft (ms) | 4 | 1638.019 | 1639.406 | 1626.174–1647.091 | 0.55% | 2400.888 |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | tpot (ms) | 4 | 104.246 | 104.462 | 103.327–104.734 | 0.60% | 183.691 |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | end_to_end_latency (ms) | 4 | 14878.103 | 14906.885 | 14749.473–14949.170 | 0.59% | 24779.066 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | **end_to_end_latency (ms)** | 4 | 8285.650 | 8291.206 | 8231.276–8328.911 | 0.56% | 12245.540 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | ttft (ms) | 4 | 320.789 | 320.732 | 318.991–322.702 | 0.47% | 508.242 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | tpot (ms) | 4 | 31.232 | 31.254 | 31.026–31.394 | 0.57% | 46.581 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 30.897 | 30.876 | 30.736–31.100 | 0.56% | — |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 37.988 | 37.995 | 37.734–38.231 | 0.65% | — |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | ttft (ms) | 4 | 1451.360 | 1451.309 | 1442.534–1460.288 | 0.62% | 2138.034 |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | tpot (ms) | 4 | 91.668 | 91.652 | 91.079–92.288 | 0.65% | 158.200 |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | end_to_end_latency (ms) | 4 | 13094.121 | 13092.108 | 13010.490–13181.778 | 0.65% | 21348.040 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | **end_to_end_latency (ms)** | 4 | 7696.966 | 7719.728 | 7574.748–7773.658 | 1.14% | 11862.167 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | ttft (ms) | 4 | 247.465 | 247.941 | 244.261–249.716 | 0.96% | 367.704 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | tpot (ms) | 4 | 29.211 | 29.298 | 28.745–29.503 | 1.15% | 45.076 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 33.263 | 33.162 | 32.931–33.796 | 1.15% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
