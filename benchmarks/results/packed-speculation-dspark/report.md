# MLX Air Benchmark Report

- Run: `packed-speculation-dspark`
- Status: `succeeded`
- Suite: `speculation`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_small | packed | decode_128_c1 | **tpot (ms)** | 4 | 29.646 | 29.637 | 29.447–29.862 | 0.76% | 29.877 |
| packed_small | packed | decode_128_c1 | ttft (ms) | 4 | 281.575 | 281.077 | 278.140–286.007 | 1.16% | 294.561 |
| packed_small | packed | decode_128_c1 | end_to_end_latency (ms) | 4 | 4081.929 | 4080.529 | 4054.310–4112.348 | 0.77% | 4122.628 |
| packed_small | packed | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 31.358 | 31.369 | 31.125–31.571 | 0.77% | — |
| packed_small | packed | interactive_stream_c1 | **ttft (ms)** | 4 | 259.460 | 259.908 | 251.830–266.193 | 2.27% | 272.829 |
| packed_small | packed | interactive_stream_c1 | tpot (ms) | 4 | 29.552 | 29.563 | 29.309–29.773 | 0.86% | 29.996 |
| packed_small | packed | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 1210.325 | 1211.255 | 1201.758–1217.031 | 0.55% | 1225.292 |
| packed_small | packed | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 26.438 | 26.417 | 26.292–26.625 | 0.55% | — |
| packed_small | packed | mail_assistant_c1 | **end_to_end_latency (ms)** | 4 | 15373.918 | 15336.464 | 15207.301–15615.445 | 1.15% | 17848.004 |
| packed_small | packed | mail_assistant_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 25.246 | 25.302 | 24.079–26.303 | 4.55% | — |
| packed_small | packed | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 60.934 | 61.395 | 55.255–65.692 | 7.20% | — |
| packed_small | packed | steady_short_c4 | ttft (ms) | 4 | 628.854 | 623.282 | 608.358–660.493 | 3.54% | 879.504 |
| packed_small | packed | steady_short_c4 | tpot (ms) | 4 | 46.478 | 46.206 | 40.357–53.144 | 11.53% | 62.090 |
| packed_small | packed | steady_short_c4 | end_to_end_latency (ms) | 4 | 2104.228 | 2080.887 | 1948.144–2306.992 | 7.20% | 2477.831 |
| packed_small | packed_drafter | decode_128_c1 | **tpot (ms)** | 4 | 18.785 | 18.848 | 18.515–18.930 | 0.99% | 19.529 |
| packed_small | packed_drafter | decode_128_c1 | ttft (ms) | 4 | 290.475 | 291.778 | 283.692–294.652 | 1.65% | 300.885 |
| packed_small | packed_drafter | decode_128_c1 | end_to_end_latency (ms) | 4 | 2712.457 | 2718.639 | 2680.192–2732.358 | 0.87% | 2826.085 |
| packed_small | packed_drafter | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 47.191 | 47.081 | 46.844–47.756 | 0.87% | — |
| packed_small | packed_drafter | interactive_stream_c1 | **ttft (ms)** | 4 | 265.638 | 266.065 | 259.813–270.610 | 1.81% | 282.017 |
| packed_small | packed_drafter | interactive_stream_c1 | tpot (ms) | 4 | 16.029 | 15.955 | 15.505–16.702 | 3.15% | 17.396 |
| packed_small | packed_drafter | interactive_stream_c1 | end_to_end_latency (ms) | 4 | 798.874 | 791.881 | 781.296–830.437 | 2.82% | 840.452 |
| packed_small | packed_drafter | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 40.075 | 40.409 | 38.529–40.953 | 2.76% | — |
| packed_small | packed_drafter | mail_assistant_c1 | **end_to_end_latency (ms)** | 4 | 11193.847 | 11235.341 | 10674.429–11630.275 | 4.26% | 15351.397 |
| packed_small | packed_drafter | mail_assistant_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 34.748 | 34.595 | 32.329–37.472 | 7.79% | — |
| packed_small | packed_drafter | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 64.378 | 65.603 | 60.698–65.609 | 3.81% | — |
| packed_small | packed_drafter | steady_short_c4 | ttft (ms) | 4 | 658.585 | 659.036 | 652.997–663.271 | 0.68% | 674.749 |
| packed_small | packed_drafter | steady_short_c4 | tpot (ms) | 4 | 41.981 | 40.883 | 40.675–45.484 | 5.58% | 45.237 |
| packed_small | packed_drafter | steady_short_c4 | end_to_end_latency (ms) | 4 | 1987.235 | 1950.633 | 1950.363–2097.310 | 3.69% | 2411.639 |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | packed_small | packed | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed | mail_assistant_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed | mail_assistant_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 1 | packed_small | packed | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 1 | packed_small | packed_drafter | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed_drafter | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed_drafter | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed_drafter | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | packed_small | packed_drafter | mail_assistant_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed_drafter | mail_assistant_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | packed_small | packed_drafter | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 1 | packed_small | packed_drafter | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 2 | packed_small | packed_drafter | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed_drafter | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed_drafter | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed_drafter | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed_drafter | mail_assistant_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed_drafter | mail_assistant_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed_drafter | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 2 | packed_small | packed_drafter | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 2 | packed_small | packed | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | packed_small | packed | mail_assistant_c1 | 0 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed | mail_assistant_c1 | 1 | sequential | 1 | 6 | 0 |
| 2 | packed_small | packed | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 2 | packed_small | packed | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
