# MLX Air Benchmark Report

- Run: `ac_final`
- Status: `succeeded`
- Suite: `tiled_weights`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | packed | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 9524.686 | 9526.499 | 9484.355–9561.393 | 0.34% | 9579.111 |
| packed_tiled | packed | cold_prefill_2k_c1 | tpot (ms) | 4 | 28.217 | 28.163 | 27.983–28.558 | 0.86% | 28.823 |
| packed_tiled | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 9985.420 | 9985.474 | 9936.272–10034.461 | 0.44% | 10058.393 |
| packed_tiled | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.602 | 1.602 | 1.594–1.610 | 0.44% | — |
| packed_tiled | packed | decode_128_c1 | **tpot (ms)** | 4 | 27.121 | 27.031 | 26.944–27.476 | 0.89% | 27.842 |
| packed_tiled | packed | decode_128_c1 | ttft (ms) | 4 | 402.964 | 405.199 | 395.519–405.938 | 1.24% | 425.946 |
| packed_tiled | packed | decode_128_c1 | end_to_end_latency (ms) | 4 | 3825.637 | 3817.965 | 3739.986–3926.634 | 2.35% | 3957.997 |
| packed_tiled | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 32.905 | 32.968 | 32.597–33.088 | 0.66% | — |
| packed_tiled | packed | interactive_stream_c1 | **ttft (ms)** | 4 | 372.281 | 370.627 | 366.975–380.892 | 1.68% | 389.118 |
| packed_tiled | packed | interactive_stream_c1 | tpot (ms) | 4 | 27.131 | 27.054 | 26.909–27.507 | 0.97% | 28.444 |
| packed_tiled | packed | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1248.102 | 1244.134 | 1238.678–1265.460 | 1.00% | 1280.844 |
| packed_tiled | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 25.639 | 25.719 | 25.286–25.832 | 1.00% | — |
| packed_tiled | packed | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 46.069 | 45.642 | 43.671–49.322 | 5.37% | — |
| packed_tiled | packed | steady_short_c4 | ttft (ms) | 4 | 913.865 | 918.177 | 881.098–938.008 | 2.85% | 1300.737 |
| packed_tiled | packed | steady_short_c4 | tpot (ms) | 4 | 59.169 | 59.867 | 52.454–64.490 | 8.94% | 85.030 |
| packed_tiled | packed | steady_short_c4 | end_to_end_latency (ms) | 4 | 2779.464 | 2800.124 | 2594.501–2923.110 | 5.17% | 3163.993 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 9594.845 | 9596.092 | 9573.454–9613.740 | 0.22% | 9662.271 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | tpot (ms) | 4 | 29.078 | 29.153 | 28.035–29.974 | 3.02% | 30.872 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 10070.854 | 10072.784 | 10033.857–10103.991 | 0.33% | 10159.644 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.589 | 1.588 | 1.584–1.595 | 0.33% | — |
| packed_tiled | packed_drafter | decode_128_c1 | **tpot (ms)** | 4 | 23.583 | 23.564 | 23.298–23.907 | 1.27% | 24.841 |
| packed_tiled | packed_drafter | decode_128_c1 | ttft (ms) | 4 | 409.028 | 408.262 | 405.022–414.568 | 0.98% | 434.455 |
| packed_tiled | packed_drafter | decode_128_c1 | end_to_end_latency (ms) | 4 | 3384.405 | 3389.438 | 3364.352–3394.393 | 0.40% | 3570.369 |
| packed_tiled | packed_drafter | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 37.191 | 37.245 | 36.489–37.785 | 1.76% | — |
| packed_tiled | packed_drafter | interactive_stream_c1 | **ttft (ms)** | 4 | 373.538 | 373.446 | 370.212–377.046 | 0.97% | 396.267 |
| packed_tiled | packed_drafter | interactive_stream_c1 | tpot (ms) | 4 | 24.166 | 24.226 | 23.577–24.637 | 2.25% | 28.847 |
| packed_tiled | packed_drafter | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1150.948 | 1149.384 | 1135.730–1169.293 | 1.41% | 1281.943 |
| packed_tiled | packed_drafter | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 27.805 | 27.841 | 27.365–28.173 | 1.40% | — |
| packed_tiled | packed_drafter | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 45.519 | 45.438 | 42.720–48.478 | 5.17% | — |
| packed_tiled | packed_drafter | steady_short_c4 | ttft (ms) | 4 | 904.681 | 900.671 | 865.533–951.852 | 4.50% | 1294.993 |
| packed_tiled | packed_drafter | steady_short_c4 | tpot (ms) | 4 | 60.569 | 61.617 | 53.443–65.598 | 8.47% | 76.417 |
| packed_tiled | packed_drafter | steady_short_c4 | end_to_end_latency (ms) | 4 | 2813.438 | 2811.538 | 2639.831–2990.844 | 5.10% | 3163.726 |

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
