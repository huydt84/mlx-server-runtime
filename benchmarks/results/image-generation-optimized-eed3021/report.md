# MLX Air Benchmark Report

- Run: `image-generation-optimized-eed3021`
- Status: `succeeded`
- Suite: `image_generation`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| image_flux2 | image_default | image_edit_1024_c1 | **end_to_end_latency (ms)** | 4 | 52753.966 | 52638.888 | 52142.257–53595.833 | 1.16% | 54234.752 |
| image_flux2 | image_default | image_edit_1024_c1 | requests_per_second (requests/s) | 4 | 0.019 | 0.019 | 0.019–0.019 | 1.16% | — |
| image_flux2 | image_default | image_flux2_1024_c1 | **end_to_end_latency (ms)** | 4 | 23118.038 | 23148.939 | 22940.614–23233.658 | 0.58% | 23571.884 |
| image_flux2 | image_default | image_flux2_1024_c1 | requests_per_second (requests/s) | 4 | 0.043 | 0.043 | 0.043–0.044 | 0.58% | — |
| image_z | image_default | image_z_1024_c1 | **end_to_end_latency (ms)** | 4 | 79921.913 | 80041.645 | 78624.557–80979.805 | 1.49% | 81392.914 |
| image_z | image_default | image_z_1024_c1 | requests_per_second (requests/s) | 4 | 0.013 | 0.012 | 0.012–0.013 | 1.49% | — |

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
