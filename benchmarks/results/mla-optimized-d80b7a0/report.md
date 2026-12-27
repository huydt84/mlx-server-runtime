# MLX Air Benchmark Report

- Run: `mla-optimized-d80b7a0`
- Status: `succeeded`
- Suite: `mla`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| mla_coder | mla_native | mla_long_context_16k_c1 | **tpot (ms)** | 4 | 15.325 | 15.266 | 14.923–15.844 | 3.01% | 15.805 |
| mla_coder | mla_native | mla_long_context_16k_c1 | ttft (ms) | 4 | 30975.831 | 30900.832 | 30780.956–31320.705 | 0.77% | 31260.587 |
| mla_coder | mla_native | mla_long_context_16k_c1 | end_to_end_latency (ms) | 4 | 32458.005 | 32379.613 | 31856.237–33216.555 | 2.06% | 33156.949 |
| mla_coder | mla_native | mla_long_context_16k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 3.004 | 2.994 | 2.129–3.900 | 33.54% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 26.217 | 26.206 | 25.864–26.591 | 1.43% | — |
| mla_coder | mla_native | mla_long_context_32k_c4 | ttft (ms) | 4 | 9652.127 | 9643.481 | 9505.649–9815.899 | 1.64% | 15821.517 |
| mla_coder | mla_native | mla_long_context_32k_c4 | tpot (ms) | 4 | 74.859 | 74.220 | 74.032–76.964 | 1.88% | 120.921 |
| mla_coder | mla_native | mla_long_context_32k_c4 | end_to_end_latency (ms) | 4 | 18982.889 | 18971.520 | 18743.568–19244.946 | 1.36% | 19304.094 |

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
