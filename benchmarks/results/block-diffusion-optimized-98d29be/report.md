# MLX Air Benchmark Report

- Run: `block-diffusion-optimized-98d29be`
- Status: `succeeded`
- Suite: `block_diffusion`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 147.694 | 146.651 | 146.197–151.278 | 1.63% | — |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | ttft (ms) | 4 | 490.738 | 485.451 | 480.908–511.141 | 2.90% | 848.913 |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | tpot (ms) | 4 | 22.822 | 22.972 | 22.217–23.127 | 1.84% | 37.256 |
| diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | end_to_end_latency (ms) | 4 | 3390.119 | 3414.480 | 3312.420–3419.097 | 1.53% | 5311.737 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | **end_to_end_latency (ms)** | 4 | 2142.740 | 2142.946 | 2138.448–2146.621 | 0.17% | 3235.779 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | ttft (ms) | 4 | 168.979 | 168.941 | 168.549–169.484 | 0.25% | 292.019 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | tpot (ms) | 4 | 7.737 | 7.738 | 7.722–7.752 | 0.16% | 11.909 |
| diffusion_llada2 | diffusion_quality | diffusion_code_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 119.466 | 119.454 | 119.250–119.707 | 0.17% | — |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | **aggregate_output_tokens_per_second (tokens/s)** | 4 | 164.385 | 163.302 | 159.422–171.515 | 3.12% | — |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | ttft (ms) | 4 | 416.200 | 416.493 | 405.911–425.906 | 2.01% | 659.752 |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | tpot (ms) | 4 | 20.706 | 20.655 | 19.981–21.533 | 3.10% | 33.018 |
| diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | end_to_end_latency (ms) | 4 | 3046.918 | 3040.654 | 2964.413–3141.952 | 2.42% | 4718.469 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | **end_to_end_latency (ms)** | 4 | 1968.919 | 1967.894 | 1962.452–1977.436 | 0.37% | 2577.727 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | ttft (ms) | 4 | 211.292 | 211.092 | 210.280–212.704 | 0.52% | 636.538 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | tpot (ms) | 4 | 6.890 | 6.887 | 6.868–6.918 | 0.35% | 9.459 |
| diffusion_llada2 | diffusion_speed | diffusion_code_c1 | aggregate_output_tokens_per_second (tokens/s) | 4 | 130.014 | 130.082 | 129.452–130.442 | 0.37% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 1 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 1 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_quality | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 0 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_code_c1 | 1 | sequential | 1 | 8 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 0 | closed-loop | 4 | 24 | 0 |
| 2 | diffusion_llada2 | diffusion_speed | diffusion_batch_c4 | 1 | closed-loop | 4 | 24 | 0 |
