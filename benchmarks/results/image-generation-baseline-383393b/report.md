# MLX Air Benchmark Report

- Run: `image-generation-baseline-383393b`
- Status: `succeeded`
- Suite: `image_generation`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| image_flux2 | image_default | image_edit_1024_c1 | **end_to_end_latency (ms)** | 4 | 60601.490 | 60907.809 | 59057.633–61532.707 | 1.92% | 61540.964 |
| image_flux2 | image_default | image_edit_1024_c1 | requests_per_second (requests/s) | 4 | 0.017 | 0.016 | 0.016–0.017 | 1.94% | — |
| image_flux2 | image_default | image_flux2_1024_c1 | **end_to_end_latency (ms)** | 4 | 26113.986 | 26097.931 | 25305.877–26954.204 | 3.52% | 26961.296 |
| image_flux2 | image_default | image_flux2_1024_c1 | requests_per_second (requests/s) | 4 | 0.038 | 0.038 | 0.037–0.040 | 3.52% | — |
| image_z | image_default | image_z_1024_c1 | **end_to_end_latency (ms)** | 4 | 93190.381 | 92993.478 | 92797.730–93976.839 | 0.58% | 95282.467 |
| image_z | image_default | image_z_1024_c1 | requests_per_second (requests/s) | 4 | 0.011 | 0.011 | 0.011–0.011 | 0.57% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | image_flux2 | image_default | image_flux2_1024_c1 | 0 | sequential | 1 | 2 | 0 |
| 1 | image_flux2 | image_default | image_flux2_1024_c1 | 1 | sequential | 1 | 2 | 0 |
| 1 | image_flux2 | image_default | image_edit_1024_c1 | 0 | sequential | 1 | 2 | 0 |
| 1 | image_flux2 | image_default | image_edit_1024_c1 | 1 | sequential | 1 | 2 | 0 |
| 1 | image_z | image_default | image_z_1024_c1 | 0 | sequential | 1 | 2 | 0 |
| 1 | image_z | image_default | image_z_1024_c1 | 1 | sequential | 1 | 2 | 0 |
| 2 | image_flux2 | image_default | image_flux2_1024_c1 | 0 | sequential | 1 | 2 | 0 |
| 2 | image_flux2 | image_default | image_flux2_1024_c1 | 1 | sequential | 1 | 2 | 0 |
| 2 | image_flux2 | image_default | image_edit_1024_c1 | 0 | sequential | 1 | 2 | 0 |
| 2 | image_flux2 | image_default | image_edit_1024_c1 | 1 | sequential | 1 | 2 | 0 |
| 2 | image_z | image_default | image_z_1024_c1 | 0 | sequential | 1 | 2 | 0 |
| 2 | image_z | image_default | image_z_1024_c1 | 1 | sequential | 1 | 2 | 0 |
