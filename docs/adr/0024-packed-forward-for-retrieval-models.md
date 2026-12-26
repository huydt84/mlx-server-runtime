# 0024. Packed forward pass for embedding and reranking models

- Status: Accepted
- Date: 2026-12-26

## Context

Qwen3-Embedding and Qwen3-Reranker share the graph of a Qwen3 chat model, but
they read each text once and keep nothing. The first version padded 16 texts to
the longest one and ran them as a batch. On 20 texts of 64 to 2,048 tokens it
took 8,068 ms on an M4 Pro, because most rows were padding.

An embedding model spends its time in matrix products. For 5,859 tokens one
layer took 42.7 ms: 31.1 ms in linear layers, 9.3 ms in attention, and under
2.5 ms in everything else. The products ran at 5.9 TFLOPS and attention at
5.1 TFLOPS, which are the rates MLX reaches on this GPU with nothing around them.
Only doing less work could make the pass faster.

## Decision

- **A step is a pack of whole texts without padding** (`last_hidden_states` in
  `retrieval/packed_forward.py`). Linear layers see one `(tokens, hidden)` matrix.
  Attention runs per text with MLX's own causal kernel.
- **Texts of a rerank request share their start.** The instruction and query
  are in the pack once, and each document attends to those keys followed by its
  own. Nothing is kept between steps, so there is no cache to size or evict.
- **The last layer computes one query per text.** Only the last token of a text
  is read. For reranking, two rows of the embedding matrix replace the
  output head.
- **Plain weights and activations are `float16`** (`load_retrieval_checkpoint`).
  Against a `float32` run, the lowest cosine was 0.999997, and 0.999858 with the
  checkpoint's `bfloat16`, at the same speed. `float16` can overflow where
  `bfloat16` cannot. The largest activation seen on the 0.6B model was 6,849 of
  65,504, and `_finite` turns an overflow into a failed request instead of a
  wrong vector.
- **Quantized matrices are expanded inside a step of 512 tokens or more**
  (`EXPAND_WEIGHTS_TOKENS`). The plain product is faster than the 4-bit one, and
  the expanded matrix is freed after its product.
- **Steps hold up to 4,096 tokens, shared by all waiting requests**
  (`_share_step` in `retrieval_worker.py`). Requests add one text in turn, and
  the request that goes first rotates. A failed step runs again per request, so
  only the request that caused the failure ends.

Rejected after measurement:

- A custom kernel for attention over texts of different lengths. MLX's kernel
  already reached 5.1 TFLOPS per text, and one batched call over equal lengths was
  at most 4% faster from 256 tokens up, so there was little left to win.
- Batching texts of similar length for attention: 2,513 ms against 2,187 ms for
  one call per text, on the 20 texts above.
- A Metal kernel that fuses the key and query norm with the rotation: 1,121 ms
  against 1,099 ms for MLX's operations, on 16 documents.
- Steps of 8,192 tokens: 1,108 ms against 1,099 ms, and other requests wait twice
  as long. Steps of 2,048 tokens took 1,184 ms.
- Expanding the 4-bit weights once at load. It is as fast as expanding them
  inside a step, and holds about 0.9 GB more.

## Consequences

- A text longer than 4,096 tokens runs alone in one step, and other requests
  wait for it.
- Results do not depend on which texts share a step beyond rounding.
- Checkpoints without `modules.json` or a reranking chat template are served as
  chat models, because their `config.json` is the same.
- Other architectures, and Qwen3 models whose activations exceed the `float16`
  range, need their own support.

## Code

- `python/mlx_worker/retrieval/` — `packed_forward.py`, `tasks.py`,
  `checkpoint.py`.
- `python/mlx_worker/retrieval_worker.py` — `RetrievalLoop`, `_share_step`.
- `rust/crates/gateway/src/embeddings.rs`, `rerank.rs`, and
  `run_retrieval` in `http.rs`.
