# MLX Air Benchmark Report

- Run: `c0_pack`
- Status: `succeeded`
- Suite: `packed_prefill`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_small | packed | cold_prefill_2k_c1 | **ttft (ms)** | 6 | 8014.900 | 8006.222 | 7987.574–8045.051 | 0.29% | 8093.454 |
| packed_small | packed | cold_prefill_2k_c1 | tpot (ms) | 6 | 29.012 | 28.957 | 28.889–29.284 | 0.50% | 29.245 |
| packed_small | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 6 | 8484.714 | 8476.201 | 8447.282–8520.956 | 0.34% | 8566.359 |
| packed_small | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 1.886 | 1.888 | 1.878–1.894 | 0.34% | — |
| packed_small | packed | decode_128_c1 | **tpot (ms)** | 6 | 27.502 | 27.494 | 27.408–27.644 | 0.29% | 27.694 |
| packed_small | packed | decode_128_c1 | ttft (ms) | 6 | 280.966 | 280.331 | 277.683–284.198 | 0.96% | 306.205 |
| packed_small | packed | decode_128_c1 | end_to_end_latency (ms) | 6 | 3805.412 | 3797.816 | 3790.462–3835.030 | 0.44% | 3857.006 |
| packed_small | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 33.636 | 33.703 | 33.376–33.768 | 0.44% | — |
| packed_small | packed | interactive_stream_c1 | **ttft (ms)** | 6 | 259.016 | 258.217 | 254.359–267.186 | 1.66% | 279.413 |
| packed_small | packed | interactive_stream_c1 | tpot (ms) | 6 | 27.532 | 27.463 | 27.410–27.748 | 0.50% | 27.984 |
| packed_small | packed | interactive_stream_c1 | end_to_end_latency (ms) | 6 | 1146.705 | 1144.963 | 1133.626–1163.905 | 1.10% | 1168.157 |
| packed_small | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 27.907 | 27.948 | 27.491–28.226 | 1.09% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | packed_small | packed | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed | cold_prefill_2k_c1 | 2 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed | interactive_stream_c1 | 2 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed | decode_128_c1 | 2 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | cold_prefill_2k_c1 | 2 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed | interactive_stream_c1 | 2 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | decode_128_c1 | 2 | sequential | 1 | 4 | 0 |
