# MLX Air Benchmark Report

- Run: `c1_tiled`
- Status: `succeeded`
- Suite: `tiled_weights`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | packed | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 8581.641 | 8560.175 | 8536.525–8669.689 | 0.70% | 8775.014 |
| packed_tiled | packed | cold_prefill_2k_c1 | tpot (ms) | 4 | 29.337 | 29.396 | 28.956–29.600 | 1.00% | 30.462 |
| packed_tiled | packed | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 9059.697 | 9039.386 | 9016.006–9144.011 | 0.65% | 9252.215 |
| packed_tiled | packed | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.766 | 1.770 | 1.750–1.775 | 0.64% | — |
| packed_tiled | packed | decode_128_c1 | **tpot (ms)** | 4 | 27.136 | 27.146 | 26.980–27.271 | 0.45% | 27.545 |
| packed_tiled | packed | decode_128_c1 | ttft (ms) | 4 | 406.023 | 406.335 | 397.372–414.048 | 1.88% | 424.930 |
| packed_tiled | packed | decode_128_c1 | end_to_end_latency (ms) | 4 | 3840.880 | 3845.876 | 3782.090–3889.678 | 1.37% | 3955.858 |
| packed_tiled | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 32.770 | 32.813 | 32.472–32.981 | 0.69% | — |
| packed_tiled | packed | interactive_stream_c1 | **ttft (ms)** | 4 | 368.625 | 367.961 | 365.437–373.140 | 0.88% | 386.665 |
| packed_tiled | packed | interactive_stream_c1 | tpot (ms) | 4 | 26.989 | 26.972 | 26.920–27.090 | 0.29% | 27.222 |
| packed_tiled | packed | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1237.014 | 1237.206 | 1235.305–1238.341 | 0.10% | 1247.446 |
| packed_tiled | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 25.867 | 25.863 | 25.839–25.903 | 0.10% | — |
| packed_tiled | packed | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 44.658 | 44.621 | 43.280–46.110 | 2.59% | — |
| packed_tiled | packed | steady_short_c4 | ttft (ms) | 4 | 888.109 | 885.566 | 856.203–925.101 | 3.21% | 1407.484 |
| packed_tiled | packed | steady_short_c4 | tpot (ms) | 4 | 62.594 | 62.676 | 59.884–65.140 | 3.79% | 84.553 |
| packed_tiled | packed | steady_short_c4 | end_to_end_latency (ms) | 4 | 2863.040 | 2865.521 | 2775.141–2945.975 | 2.44% | 3116.463 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | **ttft (ms)** | 4 | 8617.579 | 8598.943 | 8579.259–8693.171 | 0.62% | 8725.191 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | tpot (ms) | 4 | 30.170 | 30.138 | 30.006–30.399 | 0.55% | 31.458 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | end_to_end_latency (ms) | 4 | 9102.371 | 9082.413 | 9059.677–9184.981 | 0.64% | 9215.970 |
| packed_tiled | packed_drafter | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 1.758 | 1.762 | 1.742–1.766 | 0.63% | — |
| packed_tiled | packed_drafter | decode_128_c1 | **tpot (ms)** | 4 | 23.470 | 23.515 | 23.043–23.806 | 1.54% | 24.540 |
| packed_tiled | packed_drafter | decode_128_c1 | ttft (ms) | 4 | 409.715 | 408.503 | 403.327–418.525 | 1.65% | 431.042 |
| packed_tiled | packed_drafter | decode_128_c1 | end_to_end_latency (ms) | 4 | 3374.770 | 3381.002 | 3352.958–3384.116 | 0.44% | 3540.568 |
| packed_tiled | packed_drafter | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 37.297 | 37.365 | 36.623–37.834 | 1.67% | — |
| packed_tiled | packed_drafter | interactive_stream_c1 | **ttft (ms)** | 4 | 373.625 | 374.202 | 370.314–375.780 | 0.63% | 396.540 |
| packed_tiled | packed_drafter | interactive_stream_c1 | tpot (ms) | 4 | 24.087 | 24.124 | 23.433–24.666 | 2.68% | 28.503 |
| packed_tiled | packed_drafter | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1152.864 | 1153.471 | 1135.387–1169.128 | 1.56% | 1274.654 |
| packed_tiled | packed_drafter | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 27.760 | 27.744 | 27.369–28.182 | 1.56% | — |
| packed_tiled | packed_drafter | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 47.397 | 47.726 | 45.598–48.539 | 2.84% | — |
| packed_tiled | packed_drafter | steady_short_c4 | ttft (ms) | 4 | 952.605 | 945.262 | 941.074–978.822 | 1.85% | 1008.142 |
| packed_tiled | packed_drafter | steady_short_c4 | tpot (ms) | 4 | 55.335 | 54.430 | 53.618–58.862 | 4.32% | 57.364 |
| packed_tiled | packed_drafter | steady_short_c4 | end_to_end_latency (ms) | 4 | 2700.128 | 2681.941 | 2636.427–2800.202 | 2.78% | 2938.190 |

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
