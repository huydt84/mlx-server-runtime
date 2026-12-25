# MLX Air Benchmark Report

- Run: `ac_base`
- Status: `succeeded`
- Suite: `tiled_weights`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | packed | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 10097.787 | 10029.439 | 9994.416–10337.856 | 1.60% | 10519.270 |
| packed_tiled | packed | cold_prefill_2k_c1 | tpot (ms) | 4 | 33.295 | 33.151 | 32.844–34.034 | 1.65% | 34.150 |
| packed_tiled | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 10627.152 | 10565.532 | 10510.793–10866.751 | 1.52% | 11049.031 |
| packed_tiled | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.506 | 1.514 | 1.472–1.522 | 1.50% | — |
| packed_tiled | packed | decode_128_c1 | **tpot (ms)** | 4 | 32.388 | 32.354 | 31.919–32.925 | 1.64% | 33.007 |
| packed_tiled | packed | decode_128_c1 | ttft (ms) | 4 | 460.368 | 460.284 | 457.060–463.845 | 0.61% | 481.504 |
| packed_tiled | packed | decode_128_c1 | end_to_end_latency (ms) | 4 | 4542.764 | 4535.537 | 4415.860–4684.124 | 2.45% | 4685.234 |
| packed_tiled | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 27.713 | 27.719 | 27.326–28.088 | 1.44% | — |
| packed_tiled | packed | interactive_stream_c1 | **ttft (ms)** | 4 | 418.387 | 414.327 | 411.824–433.071 | 2.36% | 447.202 |
| packed_tiled | packed | interactive_stream_c1 | tpot (ms) | 4 | 32.472 | 32.411 | 31.890–33.174 | 1.66% | 33.632 |
| packed_tiled | packed | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1450.792 | 1453.958 | 1421.773–1473.478 | 1.63% | 1494.912 |
| packed_tiled | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 22.060 | 22.009 | 21.716–22.506 | 1.64% | — |
| packed_tiled | packed | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 42.409 | 42.457 | 41.358–43.364 | 1.99% | — |
| packed_tiled | packed | steady_short_c4 | ttft (ms) | 4 | 1038.132 | 1039.786 | 1003.768–1069.190 | 2.91% | 1079.028 |
| packed_tiled | packed | steady_short_c4 | tpot (ms) | 4 | 62.970 | 62.872 | 61.900–64.237 | 1.53% | 65.103 |
| packed_tiled | packed | steady_short_c4 | end_to_end_latency (ms) | 4 | 3017.037 | 3014.508 | 2951.024–3088.107 | 1.92% | 3116.343 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 10286.058 | 10202.102 | 10161.132–10578.898 | 1.92% | 10599.549 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | tpot (ms) | 4 | 34.211 | 34.164 | 33.612–34.904 | 1.91% | 36.058 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 10830.609 | 10750.378 | 10698.253–11123.426 | 1.84% | 11147.273 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.478 | 1.488 | 1.438–1.496 | 1.81% | — |
| packed_tiled | packed_drafter | decode_128_c1 | **tpot (ms)** | 4 | 27.935 | 27.972 | 27.414–28.381 | 1.62% | 29.280 |
| packed_tiled | packed_drafter | decode_128_c1 | ttft (ms) | 4 | 465.055 | 464.387 | 463.978–467.465 | 0.35% | 489.622 |
| packed_tiled | packed_drafter | decode_128_c1 | end_to_end_latency (ms) | 4 | 3990.139 | 3983.723 | 3963.248–4029.863 | 0.71% | 4204.522 |
| packed_tiled | packed_drafter | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 31.544 | 31.493 | 31.097–32.095 | 1.48% | — |
| packed_tiled | packed_drafter | interactive_stream_c1 | **ttft (ms)** | 4 | 426.825 | 427.025 | 421.426–431.824 | 1.00% | 453.138 |
| packed_tiled | packed_drafter | interactive_stream_c1 | tpot (ms) | 4 | 29.120 | 29.089 | 28.550–29.753 | 1.93% | 35.554 |
| packed_tiled | packed_drafter | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1364.398 | 1364.306 | 1348.185–1380.795 | 1.15% | 1520.776 |
| packed_tiled | packed_drafter | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 23.454 | 23.455 | 23.173–23.734 | 1.15% | — |
| packed_tiled | packed_drafter | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 39.028 | 39.436 | 36.411–40.830 | 5.04% | — |
| packed_tiled | packed_drafter | steady_short_c4 | ttft (ms) | 4 | 1026.179 | 1026.090 | 996.604–1055.929 | 2.56% | 1718.848 |
| packed_tiled | packed_drafter | steady_short_c4 | tpot (ms) | 4 | 71.699 | 70.426 | 67.842–78.101 | 6.80% | 99.356 |
| packed_tiled | packed_drafter | steady_short_c4 | end_to_end_latency (ms) | 4 | 3279.168 | 3240.864 | 3128.690–3506.253 | 5.15% | 3680.536 |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | packed_tiled | packed | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_tiled | packed | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_tiled | packed | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 1 | packed_tiled | packed | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 1 | packed_tiled | packed_drafter | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_drafter | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_drafter | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_tiled | packed_drafter | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_tiled | packed_drafter | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_drafter | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_drafter | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 1 | packed_tiled | packed_drafter | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 2 | packed_tiled | packed_drafter | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_drafter | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_drafter | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_tiled | packed_drafter | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_tiled | packed_drafter | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_drafter | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_drafter | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 2 | packed_tiled | packed_drafter | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 2 | packed_tiled | packed | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_tiled | packed | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_tiled | packed | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 2 | packed_tiled | packed | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
