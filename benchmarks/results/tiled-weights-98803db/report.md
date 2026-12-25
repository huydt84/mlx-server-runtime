# MLX Air Benchmark Report

- Run: `c0_tiled`
- Status: `succeeded`
- Suite: `tiled_weights`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | packed | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 9663.419 | 9654.463 | 9557.793–9786.957 | 1.26% | 9808.716 |
| packed_tiled | packed | cold_prefill_2k_c1 | tpot (ms) | 4 | 28.796 | 28.849 | 28.513–28.972 | 0.72% | 29.205 |
| packed_tiled | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 10126.116 | 10117.183 | 10022.387–10247.710 | 1.18% | 10269.521 |
| packed_tiled | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.580 | 1.582 | 1.561–1.596 | 1.18% | — |
| packed_tiled | packed | decode_128_c1 | **tpot (ms)** | 4 | 27.567 | 27.580 | 27.387–27.721 | 0.51% | 28.457 |
| packed_tiled | packed | decode_128_c1 | ttft (ms) | 4 | 407.366 | 408.993 | 402.358–409.119 | 0.82% | 429.882 |
| packed_tiled | packed | decode_128_c1 | end_to_end_latency (ms) | 4 | 3886.427 | 3881.975 | 3835.572–3946.186 | 1.36% | 4055.825 |
| packed_tiled | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 32.386 | 32.349 | 32.149–32.696 | 0.73% | — |
| packed_tiled | packed | interactive_stream_c1 | **ttft (ms)** | 4 | 369.207 | 370.513 | 364.581–371.222 | 0.84% | 381.568 |
| packed_tiled | packed | interactive_stream_c1 | tpot (ms) | 4 | 27.354 | 27.360 | 27.147–27.551 | 0.72% | 27.810 |
| packed_tiled | packed | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1250.664 | 1250.771 | 1243.922–1257.194 | 0.44% | 1269.857 |
| packed_tiled | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 25.585 | 25.582 | 25.452–25.723 | 0.44% | — |
| packed_tiled | packed | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 45.911 | 46.267 | 42.372–48.736 | 7.22% | — |
| packed_tiled | packed | steady_short_c4 | ttft (ms) | 4 | 921.274 | 928.116 | 876.994–951.871 | 3.84% | 1327.662 |
| packed_tiled | packed | steady_short_c4 | tpot (ms) | 4 | 59.513 | 58.971 | 53.106–67.005 | 12.28% | 77.709 |
| packed_tiled | packed | steady_short_c4 | end_to_end_latency (ms) | 4 | 2794.193 | 2767.909 | 2625.810–3015.142 | 7.13% | 3126.700 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 9849.762 | 9850.673 | 9828.544–9869.158 | 0.21% | 9920.784 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | tpot (ms) | 4 | 29.721 | 29.906 | 28.587–30.485 | 2.71% | 30.855 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 10331.654 | 10331.319 | 10300.961–10363.015 | 0.30% | 10440.884 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.549 | 1.549 | 1.544–1.553 | 0.30% | — |
| packed_tiled | packed_drafter | decode_128_c1 | **tpot (ms)** | 4 | 24.898 | 24.912 | 23.737–26.030 | 4.19% | 26.418 |
| packed_tiled | packed_drafter | decode_128_c1 | ttft (ms) | 4 | 409.818 | 409.264 | 406.995–413.748 | 0.80% | 422.203 |
| packed_tiled | packed_drafter | decode_128_c1 | end_to_end_latency (ms) | 4 | 3557.495 | 3555.700 | 3451.361–3667.218 | 3.44% | 3799.608 |
| packed_tiled | packed_drafter | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 35.413 | 35.377 | 33.814–37.086 | 3.93% | — |
| packed_tiled | packed_drafter | interactive_stream_c1 | **ttft (ms)** | 4 | 373.777 | 374.097 | 371.435–375.479 | 0.48% | 386.862 |
| packed_tiled | packed_drafter | interactive_stream_c1 | tpot (ms) | 4 | 25.726 | 25.850 | 24.321–26.883 | 4.53% | 29.406 |
| packed_tiled | packed_drafter | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1206.076 | 1211.318 | 1165.968–1235.698 | 2.68% | 1320.880 |
| packed_tiled | packed_drafter | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 26.545 | 26.421 | 25.894–27.443 | 2.70% | — |
| packed_tiled | packed_drafter | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 43.854 | 43.808 | 41.333–46.466 | 6.12% | — |
| packed_tiled | packed_drafter | steady_short_c4 | ttft (ms) | 4 | 931.479 | 930.093 | 913.266–952.463 | 2.16% | 1202.575 |
| packed_tiled | packed_drafter | steady_short_c4 | tpot (ms) | 4 | 62.982 | 63.422 | 57.015–68.070 | 9.06% | 88.405 |
| packed_tiled | packed_drafter | steady_short_c4 | end_to_end_latency (ms) | 4 | 2922.017 | 2924.211 | 2753.705–3085.940 | 6.01% | 3228.922 |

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
