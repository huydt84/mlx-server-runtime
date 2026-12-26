# MLX Air Benchmark Report

- Run: `long-context-hybrid-kv4`
- Status: `succeeded`
- Suite: `long_context`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| packed_tiled | long_kv16 | context_30k_c1 | **tpot (ms)** | 2 | 31.929 | 31.929 | 31.901–31.957 | 0.12% | 31.954 |
| packed_tiled | long_kv16 | context_30k_c1 | ttft (ms) | 2 | 84953.739 | 84953.739 | 83775.637–86131.841 | 1.96% | 86014.031 |
| packed_tiled | long_kv16 | context_30k_c1 | end_to_end_latency (ms) | 2 | 86115.935 | 86115.935 | 84936.300–87295.570 | 1.94% | 87177.606 |
| packed_tiled | long_kv16 | context_30k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.407 | 0.407 | 0.401–0.412 | 1.94% | — |
| packed_tiled | long_kv16 | context_60k_c1 | **tpot (ms)** | 2 | 37.738 | 37.738 | 37.500–37.975 | 0.89% | 37.951 |
| packed_tiled | long_kv16 | context_60k_c1 | ttft (ms) | 2 | 184841.662 | 184841.662 | 176630.732–193052.591 | 6.28% | 192231.498 |
| packed_tiled | long_kv16 | context_60k_c1 | end_to_end_latency (ms) | 2 | 189672.514 | 189672.514 | 181498.272–197846.756 | 6.09% | 197029.332 |
| packed_tiled | long_kv16 | context_60k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.676 | 0.676 | 0.647–0.705 | 6.09% | — |
| packed_tiled | long_kv16 | decode_128_c1 | **tpot (ms)** | 2 | 27.564 | 27.564 | 27.348–27.781 | 1.11% | 28.010 |
| packed_tiled | long_kv16 | decode_128_c1 | ttft (ms) | 2 | 407.524 | 407.524 | 406.856–408.191 | 0.23% | 421.556 |
| packed_tiled | long_kv16 | decode_128_c1 | end_to_end_latency (ms) | 2 | 3832.787 | 3832.787 | 3801.920–3863.654 | 1.14% | 4013.666 |
| packed_tiled | long_kv16 | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 32.289 | 32.289 | 32.029–32.549 | 1.14% | — |
| packed_tiled | long_kv4 | context_30k_c1 | **tpot (ms)** | 2 | 31.513 | 31.513 | 31.341–31.684 | 0.77% | 31.667 |
| packed_tiled | long_kv4 | context_30k_c1 | ttft (ms) | 2 | 81983.396 | 81983.396 | 81135.027–82831.765 | 1.46% | 82746.928 |
| packed_tiled | long_kv4 | context_30k_c1 | end_to_end_latency (ms) | 2 | 86023.601 | 86023.601 | 85198.503–86848.700 | 1.36% | 86766.190 |
| packed_tiled | long_kv4 | context_30k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 1.488 | 1.488 | 1.474–1.502 | 1.36% | — |
| packed_tiled | long_kv4 | context_60k_c1 | **tpot (ms)** | 2 | 32.844 | 32.844 | 32.756–32.931 | 0.38% | 32.923 |
| packed_tiled | long_kv4 | context_60k_c1 | ttft (ms) | 2 | 182942.945 | 182942.945 | 180892.216–184993.675 | 1.59% | 184788.602 |
| packed_tiled | long_kv4 | context_60k_c1 | end_to_end_latency (ms) | 2 | 187155.372 | 187155.372 | 185080.531–189230.214 | 1.57% | 189022.730 |
| packed_tiled | long_kv4 | context_60k_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 0.684 | 0.684 | 0.676–0.692 | 1.57% | — |
| packed_tiled | long_kv4 | decode_128_c1 | **tpot (ms)** | 2 | 28.125 | 28.125 | 28.028–28.222 | 0.49% | 28.324 |
| packed_tiled | long_kv4 | decode_128_c1 | ttft (ms) | 2 | 407.050 | 407.050 | 405.981–408.118 | 0.37% | 420.405 |
| packed_tiled | long_kv4 | decode_128_c1 | end_to_end_latency (ms) | 2 | 3874.491 | 3874.491 | 3872.967–3876.015 | 0.06% | 4041.534 |
| packed_tiled | long_kv4 | decode_128_c1 | aggregate_output_tokens_per_second (tokens/s) | 2 | 31.681 | 31.681 | 31.668–31.693 | 0.06% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | packed_tiled | long_kv16 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | long_kv16 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 1 | packed_tiled | long_kv16 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
| 1 | packed_tiled | long_kv4 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | long_kv4 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 1 | packed_tiled | long_kv4 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv4 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | long_kv4 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv4 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv16 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | packed_tiled | long_kv16 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |
| 2 | packed_tiled | long_kv16 | context_60k_c1 | 0 | sequential | 1 | 1 | 0 |
