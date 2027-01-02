# MLX Air Benchmark Report

- Run: `world-model-baseline-f1f6ffb`
- Status: `succeeded`
- Suite: `world_model`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| world_vjepa21 | world_default | world_v21_encode_video_c1 | **end_to_end_latency (ms)** | 4 | 1693.717 | 1692.325 | 1688.765–1701.453 | 0.36% | 1716.237 |
| world_vjepa21 | world_default | world_v21_encode_video_c1 | requests_per_second (requests/s) | 4 | 0.582 | 0.582 | 0.579–0.583 | 0.34% | — |
| world_vjepa21 | world_default | world_v21_masked_predict_c1 | **end_to_end_latency (ms)** | 4 | 75.299 | 75.796 | 72.815–76.791 | 2.29% | 84.479 |
| world_vjepa21 | world_default | world_v21_masked_predict_c1 | requests_per_second (requests/s) | 4 | 13.174 | 13.085 | 12.910–13.616 | 2.32% | — |
| world_vjepa2_ac | world_default | world_ac_encode_c1 | **end_to_end_latency (ms)** | 4 | 233.194 | 233.865 | 230.538–234.509 | 0.77% | 238.326 |
| world_vjepa2_ac | world_default | world_ac_encode_c1 | requests_per_second (requests/s) | 4 | 4.254 | 4.242 | 4.229–4.302 | 0.77% | — |
| world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | **end_to_end_latency (ms)** | 4 | 13701.820 | 13668.476 | 13586.723–13883.607 | 0.94% | 14277.418 |
| world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | requests_per_second (requests/s) | 4 | 0.073 | 0.073 | 0.072–0.074 | 0.94% | — |
| world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | **end_to_end_latency (ms)** | 4 | 636.416 | 635.422 | 634.818–640.000 | 0.38% | 646.045 |
| world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | requests_per_second (requests/s) | 4 | 1.571 | 1.573 | 1.562–1.575 | 0.38% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | world_vjepa2_ac | world_default | world_ac_encode_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | world_vjepa2_ac | world_default | world_ac_encode_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | 0 | sequential | 1 | 3 | 0 |
| 1 | world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | 1 | sequential | 1 | 3 | 0 |
| 1 | world_vjepa21 | world_default | world_v21_encode_video_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | world_vjepa21 | world_default | world_v21_encode_video_c1 | 1 | sequential | 1 | 4 | 0 |
| 1 | world_vjepa21 | world_default | world_v21_masked_predict_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | world_vjepa21 | world_default | world_v21_masked_predict_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa2_ac | world_default | world_ac_encode_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa2_ac | world_default | world_ac_encode_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | 0 | sequential | 1 | 3 | 0 |
| 2 | world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | 1 | sequential | 1 | 3 | 0 |
| 2 | world_vjepa21 | world_default | world_v21_encode_video_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa21 | world_default | world_v21_encode_video_c1 | 1 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa21 | world_default | world_v21_masked_predict_c1 | 0 | sequential | 1 | 4 | 0 |
| 2 | world_vjepa21 | world_default | world_v21_masked_predict_c1 | 1 | sequential | 1 | 4 | 0 |
