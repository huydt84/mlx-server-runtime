# MLX Air Benchmark Report

- Run: `world-model-optimized`
- Status: `succeeded`
- Suite: `world_model`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| world_vjepa21 | world_default | world_v21_encode_video_c1 | **end_to_end_latency (ms)** | 4 | 464.708 | 463.528 | 461.676–470.100 | 0.80% | 475.073 |
| world_vjepa21 | world_default | world_v21_encode_video_c1 | requests_per_second (requests/s) | 4 | 2.052 | 2.056 | 2.024–2.071 | 0.99% | — |
| world_vjepa21 | world_default | world_v21_masked_predict_c1 | **end_to_end_latency (ms)** | 4 | 36.606 | 36.573 | 36.525–36.753 | 0.28% | 37.205 |
| world_vjepa21 | world_default | world_v21_masked_predict_c1 | requests_per_second (requests/s) | 4 | 26.880 | 26.904 | 26.782–26.929 | 0.25% | — |
| world_vjepa2_ac | world_default | world_ac_encode_c1 | **end_to_end_latency (ms)** | 4 | 132.045 | 131.515 | 130.977–134.171 | 1.12% | 135.766 |
| world_vjepa2_ac | world_default | world_ac_encode_c1 | requests_per_second (requests/s) | 4 | 7.462 | 7.492 | 7.334–7.531 | 1.24% | — |
| world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | **end_to_end_latency (ms)** | 4 | 7979.094 | 7962.731 | 7959.583–8031.331 | 0.44% | 8036.160 |
| world_vjepa2_ac | world_default | world_ac_plan_h2_c1 | requests_per_second (requests/s) | 4 | 0.125 | 0.126 | 0.125–0.126 | 0.43% | — |
| world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | **end_to_end_latency (ms)** | 4 | 302.252 | 302.290 | 301.856–302.571 | 0.10% | 383.564 |
| world_vjepa2_ac | world_default | world_ac_rollout_h4_c1 | requests_per_second (requests/s) | 4 | 3.307 | 3.307 | 3.304–3.311 | 0.10% | — |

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
