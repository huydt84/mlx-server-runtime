# MLX Air Benchmark Report

- Run: `out_kv3`
- Status: `interrupted`
- Suite: `long_context`
- Focus: `None`
- Server mode: `self-launched`

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | packed_tiled | long_kv16 | decode_128_c1 | 0 | sequential | 1 | 4 | 0 |
| 1 | packed_tiled | long_kv16 | context_30k_c1 | 0 | sequential | 1 | 1 | 0 |

## Error

`interrupted by signal 2`
