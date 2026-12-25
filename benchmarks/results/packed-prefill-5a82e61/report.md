# MLX Air Benchmark Report

- Run: `c1_pack`
- Status: `succeeded`
- Suite: `packed_prefill`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_small | packed | cold_prefill_2k_c1 | **ttft (ms)** | 6 | 7407.653 | 7411.366 | 7385.387–7427.952 | 0.23% | 7470.201 |
| packed_small | packed | cold_prefill_2k_c1 | tpot (ms) | 6 | 29.782 | 29.862 | 29.504–29.983 | 0.67% | 30.513 |
| packed_small | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 6 | 7891.547 | 7891.214 | 7877.983–7906.772 | 0.13% | 7955.245 |
| packed_small | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 2.027 | 2.028 | 2.024–2.031 | 0.13% | — |
| packed_small | packed | decode_128_c1 | **tpot (ms)** | 6 | 27.488 | 27.480 | 27.471–27.512 | 0.07% | 27.545 |
| packed_small | packed | decode_128_c1 | ttft (ms) | 6 | 284.367 | 284.312 | 274.525–292.276 | 2.06% | 304.442 |
| packed_small | packed | decode_128_c1 | end_to_end_latency (ms) | 6 | 3807.878 | 3808.708 | 3789.777–3823.867 | 0.31% | 3855.347 |
| packed_small | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 33.614 | 33.606 | 33.473–33.774 | 0.31% | — |
| packed_small | packed | interactive_stream_c1 | **ttft (ms)** | 6 | 266.806 | 266.812 | 263.637–269.072 | 0.73% | 286.869 |
| packed_small | packed | interactive_stream_c1 | tpot (ms) | 6 | 27.455 | 27.455 | 27.428–27.486 | 0.08% | 27.529 |
| packed_small | packed | interactive_stream_c1 | end_to_end_latency (ms) | 6 | 1159.420 | 1159.631 | 1156.112–1162.508 | 0.22% | 1172.038 |
| packed_small | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 27.598 | 27.593 | 27.524–27.677 | 0.22% | — |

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
