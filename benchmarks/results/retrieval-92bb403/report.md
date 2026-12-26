# MLX Air Benchmark Report

- Run: `final-o`
- Status: `succeeded`
- Suite: `retrieval`
- Focus: `None`
- Server mode: `self-launched`

## Results

Lower ms is better; higher tokens/s, requests/s, and audio s/s are better. Statistics are over trial means; p95 pools individual requests. **Bold** rows are each workload's primary metric.

| model | runtime | workload | metric | trials | mean | median | min–max | CV | request p95 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | ---: | ---: |
| embedding | retrieval_default | embed_codebase_mixed | **input_tokens_per_second (tokens/s)** | 4 | 5437.886 | 5451.129 | 5372.413–5476.873 | 0.85% | — |
| embedding | retrieval_default | embed_codebase_mixed | end_to_end_latency (ms) | 4 | 6938.286 | 6921.136 | 6889.735–7021.135 | 0.85% | 7088.495 |
| embedding | retrieval_default | embed_codebase_mixed | requests_per_second (requests/s) | 4 | 0.144 | 0.144 | 0.142–0.145 | 0.84% | — |
| embedding | retrieval_default | embed_query_c1 | **end_to_end_latency (ms)** | 4 | 14.673 | 14.640 | 14.533–14.877 | 1.02% | 15.649 |
| embedding | retrieval_default | embed_query_c1 | input_tokens_per_second (tokens/s) | 4 | 2208.586 | 2213.819 | 2177.561–2229.146 | 1.01% | — |
| embedding | retrieval_default | embed_query_c1 | requests_per_second (requests/s) | 4 | 67.696 | 67.857 | 66.745–68.326 | 1.01% | — |
| embedding | retrieval_default | embed_single_c16 | **requests_per_second (requests/s)** | 4 | 22.547 | 22.544 | 22.481–22.618 | 0.33% | — |
| embedding | retrieval_default | embed_single_c16 | end_to_end_latency (ms) | 4 | 702.581 | 702.617 | 700.405–704.685 | 0.34% | 718.327 |
| embedding | retrieval_default | embed_single_c16 | input_tokens_per_second (tokens/s) | 4 | 5970.211 | 5969.531 | 5952.671–5989.109 | 0.33% | — |
| reranker | retrieval_default | rerank_rag_top64 | **end_to_end_latency (ms)** | 4 | 4525.148 | 4508.292 | 4462.967–4621.042 | 1.52% | 4679.927 |
| reranker | retrieval_default | rerank_rag_top64 | input_tokens_per_second (tokens/s) | 4 | 6811.743 | 6836.002 | 6649.709–6925.260 | 1.79% | — |
| reranker | retrieval_default | rerank_rag_top64 | requests_per_second (requests/s) | 4 | 0.221 | 0.222 | 0.216–0.224 | 1.51% | — |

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
