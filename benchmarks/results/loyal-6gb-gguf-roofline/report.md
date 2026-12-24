# MLX Air Benchmark Report

- Run: `loyal-6gb-gguf-roofline`
- Status: `succeeded`
- Suite: `loyal_gguf`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s is better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| hybrid_loyal_gguf | overlap | cold_prefill_2k_c1 | **ttft (ms)** | 2 | 34453.719 | 34453.719 | 33442.274–35465.163 | 4.15% | 37555.227 |
| hybrid_loyal_gguf | overlap | cold_prefill_2k_c1 | tpot (ms) | 2 | 44.568 | 44.568 | 42.664–46.473 | 6.04% | 48.772 |
| hybrid_loyal_gguf | overlap | cold_prefill_2k_c1 | end_to_end_latency (ms) | 2 | 35148.527 | 35148.527 | 34105.076–36191.979 | 4.20% | 38235.801 |
| hybrid_loyal_gguf | overlap | cold_prefill_2k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.456 | 0.456 | 0.442–0.469 | 4.20% | — |
| hybrid_loyal_gguf | overlap | decode_128_c1 | **tpot (ms)** | 2 | 39.077 | 39.077 | 38.736–39.418 | 1.23% | 39.557 |
| hybrid_loyal_gguf | overlap | decode_128_c1 | ttft (ms) | 2 | 1336.968 | 1336.968 | 1335.508–1338.427 | 0.15% | 1364.131 |
| hybrid_loyal_gguf | overlap | decode_128_c1 | end_to_end_latency (ms) | 2 | 6338.261 | 6338.261 | 6295.165–6381.357 | 0.96% | 6417.433 |
| hybrid_loyal_gguf | overlap | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 20.195 | 20.195 | 20.058–20.333 | 0.96% | — |
| hybrid_loyal_gguf | overlap | interactive_stream_c1 | **ttft (ms)** | 2 | 1216.781 | 1216.781 | 1192.040–1241.522 | 2.88% | 1375.418 |
| hybrid_loyal_gguf | overlap | interactive_stream_c1 | tpot (ms) | 2 | 40.026 | 40.026 | 40.022–40.029 | 0.01% | 41.327 |
| hybrid_loyal_gguf | overlap | interactive_stream_c1 | end_to_end_latency (ms) | 2 | 2493.557 | 2493.557 | 2465.725–2521.389 | 1.58% | 2692.600 |
| hybrid_loyal_gguf | overlap | interactive_stream_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 12.834 | 12.834 | 12.691–12.977 | 1.58% | — |
| hybrid_loyal_gguf | overlap | steady_short_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 2 | 14.055 | 14.055 | 13.535–14.575 | 5.23% | — |
| hybrid_loyal_gguf | overlap | steady_short_c4 | ttft (ms) | 2 | 4067.401 | 4067.401 | 3923.187–4211.615 | 5.01% | 5572.613 |
| hybrid_loyal_gguf | overlap | steady_short_c4 | tpot (ms) | 2 | 161.538 | 161.538 | 145.969–177.107 | 13.63% | 255.350 |
| hybrid_loyal_gguf | overlap | steady_short_c4 | end_to_end_latency (ms) | 2 | 9108.811 | 9108.811 | 8771.238–9446.383 | 5.24% | 11964.470 |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | hybrid_loyal_gguf | overlap | interactive_stream_c1 | 0 | sequential | 1 | 6 | 0 |
| 1 | hybrid_loyal_gguf | overlap | interactive_stream_c1 | 1 | sequential | 1 | 6 | 0 |
| 1 | hybrid_loyal_gguf | overlap | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | hybrid_loyal_gguf | overlap | decode_128_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | hybrid_loyal_gguf | overlap | steady_short_c4 | 0 | closed-loop | 4 | 16 | 0 |
| 1 | hybrid_loyal_gguf | overlap | steady_short_c4 | 1 | closed-loop | 4 | 16 | 0 |
| 1 | hybrid_loyal_gguf | overlap | cold_prefill_2k_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | hybrid_loyal_gguf | overlap | cold_prefill_2k_c1 | 1 | sequential | 1 | 4 | 0 |
