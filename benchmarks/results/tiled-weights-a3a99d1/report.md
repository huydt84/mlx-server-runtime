# MLX Air Benchmark Report

- Run: `bench_out`
- Status: `succeeded`
- Suite: `tiled_weights`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | packed | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 9476.993 | 9478.209 | 9455.310–9496.244 | 0.23% | 9544.766 |
| packed_tiled | packed | cold_prefill_2k_c1 | tpot (ms) | 4 | 27.775 | 27.718 | 27.696–27.967 | 0.46% | 28.019 |
| packed_tiled | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 9923.397 | 9925.466 | 9889.291–9953.366 | 0.31% | 9989.906 |
| packed_tiled | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.612 | 1.612 | 1.607–1.618 | 0.31% | — |
| packed_tiled | packed | decode_128_c1 | **tpot (ms)** | 4 | 26.679 | 26.693 | 26.617–26.712 | 0.16% | 26.777 |
| packed_tiled | packed | decode_128_c1 | ttft (ms) | 4 | 409.170 | 408.832 | 399.023–419.992 | 2.53% | 429.750 |
| packed_tiled | packed | decode_128_c1 | end_to_end_latency (ms) | 4 | 3777.170 | 3777.328 | 3707.960–3846.064 | 1.68% | 3865.388 |
| packed_tiled | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 33.324 | 33.327 | 33.070–33.571 | 0.62% | — |
| packed_tiled | packed | interactive_stream_c1 | **ttft (ms)** | 4 | 375.617 | 375.813 | 368.716–382.127 | 1.46% | 392.530 |
| packed_tiled | packed | interactive_stream_c1 | tpot (ms) | 4 | 26.617 | 26.665 | 26.411–26.726 | 0.54% | 26.892 |
| packed_tiled | packed | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1232.595 | 1231.826 | 1217.170–1249.558 | 1.15% | 1274.276 |
| packed_tiled | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 25.962 | 25.976 | 25.606–26.289 | 1.15% | — |
| packed_tiled | packed | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 46.005 | 45.584 | 44.477–48.376 | 3.66% | — |
| packed_tiled | packed | steady_short_c4 | ttft (ms) | 4 | 899.306 | 895.474 | 876.167–930.109 | 2.50% | 1315.952 |
| packed_tiled | packed | steady_short_c4 | tpot (ms) | 4 | 59.419 | 60.447 | 54.303–62.478 | 6.14% | 74.339 |
| packed_tiled | packed | steady_short_c4 | end_to_end_latency (ms) | 4 | 2780.758 | 2805.125 | 2645.820–2866.962 | 3.45% | 3035.312 |
| packed_tiled | packed_draft_head | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 9593.088 | 9592.097 | 9572.591–9615.564 | 0.22% | 9657.548 |
| packed_tiled | packed_draft_head | cold_prefill_2k_c1 | tpot (ms) | 4 | 27.510 | 27.526 | 26.906–28.084 | 2.38% | 29.085 |
| packed_tiled | packed_draft_head | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 10048.228 | 10047.012 | 10021.281–10077.609 | 0.30% | 10106.488 |
| packed_tiled | packed_draft_head | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.592 | 1.593 | 1.588–1.597 | 0.29% | — |
| packed_tiled | packed_draft_head | decode_128_c1 | **tpot (ms)** | 4 | 22.423 | 22.444 | 21.967–22.838 | 2.02% | 23.247 |
| packed_tiled | packed_draft_head | decode_128_c1 | ttft (ms) | 4 | 419.621 | 421.275 | 410.990–424.943 | 1.57% | 442.904 |
| packed_tiled | packed_draft_head | decode_128_c1 | end_to_end_latency (ms) | 4 | 3257.070 | 3258.992 | 3238.543–3271.754 | 0.52% | 3447.999 |
| packed_tiled | packed_draft_head | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 38.649 | 38.626 | 37.823–39.523 | 2.46% | — |
| packed_tiled | packed_draft_head | interactive_stream_c1 | **ttft (ms)** | 4 | 384.908 | 387.195 | 373.141–392.099 | 2.33% | 404.178 |
| packed_tiled | packed_draft_head | interactive_stream_c1 | tpot (ms) | 4 | 23.245 | 23.197 | 23.047–23.541 | 1.02% | 25.840 |
| packed_tiled | packed_draft_head | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1135.631 | 1143.164 | 1103.300–1152.896 | 1.94% | 1219.153 |
| packed_tiled | packed_draft_head | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 28.184 | 27.990 | 27.754–29.002 | 1.97% | — |
| packed_tiled | packed_draft_head | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 44.845 | 44.123 | 43.349–47.784 | 4.50% | — |
| packed_tiled | packed_draft_head | steady_short_c4 | ttft (ms) | 4 | 923.081 | 922.945 | 910.082–936.350 | 1.17% | 1464.555 |
| packed_tiled | packed_draft_head | steady_short_c4 | tpot (ms) | 4 | 61.083 | 62.600 | 54.935–64.195 | 6.93% | 85.672 |
| packed_tiled | packed_draft_head | steady_short_c4 | end_to_end_latency (ms) | 4 | 2851.635 | 2890.394 | 2678.608–2947.143 | 4.21% | 3128.131 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 9570.470 | 9567.684 | 9551.032–9595.478 | 0.19% | 9639.005 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | tpot (ms) | 4 | 28.414 | 28.324 | 27.642–29.365 | 2.76% | 30.123 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 10035.206 | 10040.598 | 10001.010–10058.618 | 0.25% | 10121.405 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.594 | 1.594 | 1.591–1.600 | 0.25% | — |
| packed_tiled | packed_drafter | decode_128_c1 | **tpot (ms)** | 4 | 23.493 | 23.485 | 23.200–23.803 | 1.42% | 24.721 |
| packed_tiled | packed_drafter | decode_128_c1 | ttft (ms) | 4 | 418.566 | 418.140 | 413.001–424.984 | 1.19% | 437.558 |
| packed_tiled | packed_drafter | decode_128_c1 | end_to_end_latency (ms) | 4 | 3388.772 | 3390.044 | 3374.158–3400.843 | 0.35% | 3590.669 |
| packed_tiled | packed_drafter | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 37.142 | 37.156 | 36.560–37.698 | 1.64% | — |
| packed_tiled | packed_drafter | interactive_stream_c1 | **ttft (ms)** | 4 | 387.273 | 388.048 | 382.707–390.288 | 0.94% | 406.735 |
| packed_tiled | packed_drafter | interactive_stream_c1 | tpot (ms) | 4 | 24.074 | 24.169 | 23.336–24.622 | 2.62% | 28.616 |
| packed_tiled | packed_drafter | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1170.396 | 1169.466 | 1158.323–1184.326 | 1.12% | 1297.843 |
| packed_tiled | packed_drafter | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 27.341 | 27.362 | 27.017–27.624 | 1.12% | — |
| packed_tiled | packed_drafter | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 45.828 | 45.166 | 44.451–48.529 | 4.12% | — |
| packed_tiled | packed_drafter | steady_short_c4 | ttft (ms) | 4 | 935.948 | 940.195 | 915.070–948.330 | 1.56% | 1474.809 |
| packed_tiled | packed_drafter | steady_short_c4 | tpot (ms) | 4 | 58.648 | 60.084 | 53.351–61.074 | 6.18% | 85.155 |
| packed_tiled | packed_drafter | steady_short_c4 | end_to_end_latency (ms) | 4 | 2789.521 | 2826.481 | 2636.709–2868.412 | 3.89% | 3091.951 |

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
| 1 | packed_tiled | packed_draft_head | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_draft_head | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_draft_head | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_tiled | packed_draft_head | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_tiled | packed_draft_head | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_draft_head | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | packed_draft_head | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 1 | packed_tiled | packed_draft_head | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 2 | packed_tiled | packed_draft_head | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_draft_head | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_draft_head | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_tiled | packed_draft_head | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_tiled | packed_draft_head | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_draft_head | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | packed_draft_head | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 2 | packed_tiled | packed_draft_head | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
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
