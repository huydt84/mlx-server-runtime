# MLX Air Benchmark Report

- Run: `mla-baseline-535b90a`
- Status: `succeeded`
- Suite: `mla`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| mla_coder | mla_native | mla_long_context_16k_c1 | **tpot (ms)** | 4 | 30.128 | 30.327 | 29.495–30.361 | 1.40% | 30.360 |
| mla_coder | mla_native | mla_long_context_16k_c1 | ttft (ms) | 4 | 33085.449 | 32810.573 | 32792.451–33928.201 | 1.70% | 33762.638 |
| mla_coder | mla_native | mla_long_context_16k_c1 | end_to_end_latency (ms) | 4 | 35583.204 | 35850.903 | 33950.213–36680.799 | 3.73% | 36676.103 |
| mla_coder | mla_native | mla_long_context_16k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 2.296 | 2.304 | 1.084–3.493 | 60.08% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 22.711 | 22.783 | 21.443–23.835 | 5.34% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | ttft (ms) | 4 | 10711.475 | 10799.723 | 10232.915–11013.537 | 3.43% | 16621.461 |
| mla_coder | mla_native | mla_long_context_32k_c4 | tpot (ms) | 4 | 86.734 | 86.856 | 83.686–89.537 | 2.84% | 121.420 |
| mla_coder | mla_native | mla_long_context_32k_c4 | end_to_end_latency (ms) | 4 | 21313.662 | 21300.173 | 21114.307–21539.995 | 0.85% | 21866.169 |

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
