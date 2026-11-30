# MLX Air Benchmark Report

- Run: `bench-packed-prefill`
- Status: `succeeded`
- Suite: `packed_prefill`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_small | packed | cold_prefill_2k_c1 | **ttft (ms)** | 6 | 8103.257 | 8099.287 | 8050.941–8168.155 | 0.63% | 8181.419 |
| packed_small | packed | cold_prefill_2k_c1 | tpot (ms) | 6 | 31.532 | 31.522 | 31.457–31.648 | 0.24% | 31.685 |
| packed_small | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 6 | 8615.350 | 8609.217 | 8564.197–8674.556 | 0.58% | 8696.003 |
| packed_small | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 1.857 | 1.858 | 1.844–1.868 | 0.58% | — |
| packed_small | packed | decode_128_c1 | **tpot (ms)** | 6 | 30.062 | 30.059 | 30.004–30.117 | 0.15% | 30.140 |
| packed_small | packed | decode_128_c1 | ttft (ms) | 6 | 280.324 | 280.638 | 273.926–284.291 | 1.33% | 291.642 |
| packed_small | packed | decode_128_c1 | end_to_end_latency (ms) | 6 | 4142.950 | 4142.934 | 4121.442–4159.877 | 0.30% | 4165.143 |
| packed_small | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 30.895 | 30.895 | 30.769–31.056 | 0.30% | — |
| packed_small | packed | interactive_stream_c1 | **ttft (ms)** | 6 | 254.233 | 253.913 | 249.480–258.374 | 1.37% | 270.181 |
| packed_small | packed | interactive_stream_c1 | tpot (ms) | 6 | 29.998 | 29.975 | 29.955–30.062 | 0.15% | 30.129 |
| packed_small | packed | interactive_stream_c1 | end_to_end_latency (ms) | 6 | 1206.872 | 1204.232 | 1201.275–1220.029 | 0.60% | 1228.253 |
| packed_small | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 6 | 26.514 | 26.571 | 26.227–26.636 | 0.59% | — |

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
