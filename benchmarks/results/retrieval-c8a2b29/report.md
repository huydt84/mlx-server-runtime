# MLX Air Benchmark Report

- Run: `final-b`
- Status: `succeeded`
- Suite: `retrieval`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| embedding | retrieval_default | embed_codebase_mixed | **input_tokens_per_second (tokens/s)** | 4 | 1583.061 | 1589.169 | 1535.374–1618.532 | 2.36% | — |
| embedding | retrieval_default | embed_codebase_mixed | end_to_end_latency (ms) | 4 | 23843.862 | 23744.866 | 23307.068–24578.646 | 2.40% | 24645.619 |
| embedding | retrieval_default | embed_codebase_mixed | requests_per_second (requests/s) | 4 | 0.042 | 0.042 | 0.041–0.043 | 2.38% | — |
| embedding | retrieval_default | embed_query_c1 | **end_to_end_latency (ms)** | 4 | 69.157 | 69.395 | 68.314–69.525 | 0.82% | 74.131 |
| embedding | retrieval_default | embed_query_c1 | input_tokens_per_second (tokens/s) | 4 | 468.123 | 466.381 | 465.671–474.058 | 0.85% | — |
| embedding | retrieval_default | embed_query_c1 | requests_per_second (requests/s) | 4 | 14.349 | 14.295 | 14.273–14.531 | 0.85% | — |
| embedding | retrieval_default | embed_single_c16 | **requests_per_second (requests/s)** | 4 | 17.537 | 17.533 | 17.353–17.729 | 0.90% | — |
| embedding | retrieval_default | embed_single_c16 | end_to_end_latency (ms) | 4 | 858.957 | 858.270 | 852.716–866.573 | 0.79% | 938.537 |
| embedding | retrieval_default | embed_single_c16 | input_tokens_per_second (tokens/s) | 4 | 4643.532 | 4642.429 | 4594.868–4694.403 | 0.90% | — |
| reranker | retrieval_default | rerank_rag_top64 | **end_to_end_latency (ms)** | 4 | 7851.670 | 7781.709 | 7709.433–8133.827 | 2.44% | 8138.061 |
| reranker | retrieval_default | rerank_rag_top64 | input_tokens_per_second (tokens/s) | 4 | 3926.916 | 3960.354 | 3777.912–4009.043 | 2.63% | — |
| reranker | retrieval_default | rerank_rag_top64 | requests_per_second (requests/s) | 4 | 0.127 | 0.129 | 0.123–0.130 | 2.39% | — |

## Trials

| round | model | runtime | workload | trial | load mode | concurrency | succeeded | errors |
| ---: | --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| 1 | embedding | retrieval_default | embed_codebase_mixed | 0 | sequential | 1 | 2 | 0 |
| 1 | embedding | retrieval_default | embed_codebase_mixed | 1 | sequential | 1 | 2 | 0 |
| 1 | embedding | retrieval_default | embed_query_c1 | 0 | sequential | 1 | 32 | 0 |
| 1 | embedding | retrieval_default | embed_query_c1 | 1 | sequential | 1 | 32 | 0 |
| 1 | embedding | retrieval_default | embed_single_c16 | 0 | closed-loop | 16 | 128 | 0 |
| 1 | embedding | retrieval_default | embed_single_c16 | 1 | closed-loop | 16 | 128 | 0 |
| 1 | reranker | retrieval_default | rerank_rag_top64 | 0 | sequential | 1 | 3 | 0 |
| 1 | reranker | retrieval_default | rerank_rag_top64 | 1 | sequential | 1 | 3 | 0 |
| 2 | embedding | retrieval_default | embed_codebase_mixed | 0 | sequential | 1 | 2 | 0 |
| 2 | embedding | retrieval_default | embed_codebase_mixed | 1 | sequential | 1 | 2 | 0 |
| 2 | embedding | retrieval_default | embed_query_c1 | 0 | sequential | 1 | 32 | 0 |
| 2 | embedding | retrieval_default | embed_query_c1 | 1 | sequential | 1 | 32 | 0 |
| 2 | embedding | retrieval_default | embed_single_c16 | 0 | closed-loop | 16 | 128 | 0 |
| 2 | embedding | retrieval_default | embed_single_c16 | 1 | closed-loop | 16 | 128 | 0 |
| 2 | reranker | retrieval_default | rerank_rag_top64 | 0 | sequential | 1 | 3 | 0 |
| 2 | reranker | retrieval_default | rerank_rag_top64 | 1 | sequential | 1 | 3 | 0 |
