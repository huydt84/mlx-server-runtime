# Architecture Decision Records

An Architecture Decision Record (ADR) documents one important, non-obvious
decision about the code: the context that forced it, what was decided, and
what it costs. Code comments are banned in this repository (see
[ADR-0001](0001-ban-code-comments.md)), so an ADR is where a "why" lives.

## Index

| ADR | Title | Status |
|-----|-------|--------|
| [0001](0001-ban-code-comments.md) | Ban code comments; record decisions in ADRs | Accepted |
| [0002](0002-model-first-vlm-routing-and-lazy-lifecycle.md) | Model-first VLM routing and lazy VLM lifecycle | Accepted |
| [0003](0003-gateway-socket-and-sse-writes.md) | Gateway socket mode and SSE write strategy | Accepted |
| [0004](0004-native-scheduler-and-sampling.md) | Native scheduler admission, chaining, and sampling | Accepted |
| [0005](0005-paged-kv-cache-writes-and-buffer-lifetime.md) | Paged KV cache writes and buffer lifetime | Accepted |
| [0006](0006-paged-decode-attention-kernel.md) | Paged decode attention kernel | Accepted |
| [0007](0007-worker-startup-failure-handling.md) | Worker startup failure handling | Accepted |
| [0008](0008-checkpoint-loading-compatibility.md) | Checkpoint loading compatibility | Accepted |
| [0009](0009-benchmark-measurement-integrity.md) | Benchmark measurement integrity | Accepted |
| [0010](0010-pipeline-profile-timing.md) | Pipeline profile timing model | Accepted |
| [0011](0011-packed-weight-kernels.md) | Packed weight kernels | Accepted, partly superseded by 0014 |
| [0012](0012-windowed-kv-and-step-memory.md) | Windowed KV pool, relative attention, and step memory | Accepted |
| [0013](0013-speculative-decoding.md) | Speculative decoding | Accepted |
| [0014](0014-blocked-packed-products.md) | Blocked packed products for long steps | Accepted, partly superseded by 0015 |
| [0015](0015-half-mma-packed-prefill-and-flash-relative-attention.md) | Half-precision MMA tiles, 13-bit trellis pair LUTs, MMA rotations, and tiled FlashAttention for Inkling-2 | Accepted |
| [0016](0016-qwen4-ssd-engram-and-budgeted-moe-residency.md) | Qwen4-MoE SSD Engram, budgeted MoE residency, and paged QSA state | Accepted |
| [0017](0017-loyal-6gb-gguf-ternary-kernels.md) | GGUF Qwen3.5/3.8 ternary Hadamard support and lossless TQ2_0 Metal kernels | Accepted |
| [0018](0018-speech-models-as-standalone-instances.md) | Speech models as standalone instances, model kind reported by the worker, and in-memory audio | Accepted |
| [0019](0019-supertonic-3-text-to-speech.md) | Supertonic 3 for text-to-speech, with numbers written out and per-language pacing | Accepted |
| [0020](0020-neutrino-2-tiled-weights.md) | Tiled level and trellis weights for Neutrino-2 | Accepted |
| [0021](0021-idle-prefill-budget.md) | Prompts share the full prefill step while nothing decodes | Accepted |
| [0022](0022-neutrino-2-draft-head.md) | Graph and serving of the Neutrino-2 draft head | Accepted |
| [0023](0023-four-bit-full-context-kv.md) | Four-bit KV for layers that keep the whole context | Accepted |
| [0024](0024-packed-forward-for-retrieval-models.md) | Packed forward pass for embedding and reranking models | Accepted |
| [0025](0025-native-vlm-and-multimodal-prefix-cache.md) | Native vision-language serving, multimodal prefix caching, and Metal vision kernels | Accepted |
| [0026](0026-mla-weight-absorption-and-latent-kv-cache.md) | MLA weight absorption, latent KV pool, and shared-latent decode kernel | Accepted |
| [0027](0027-block-diffusion-llm-scheduler-and-dual-kv.md) | Block-diffusion scheduler, in-place block KV pages, and grouped experts | Accepted |
| [0028](0028-rectified-flow-image-generation-and-staged-residency.md) | Rectified-flow image generation, staged residency, and bounded decoding | Accepted |
| [0029](0029-jepa-world-models-and-cem-planning.md) | Native JEPA world models and in-worker CEM planning | Accepted |
| [0030](0030-ci-evidence-by-code-key.md) | CI evidence keyed by tested code | Accepted |

The [2026-11-22 comment audit](comment-audit-2026-11-22.md) lists every comment
that ADRs 0002–0010 replaced.

## Write a New ADR

1. Copy [template.md](template.md) to `NNNN-short-title.md` with the next free
   number.
2. Fill in every section. Name the code by file and symbol, never by line
   number, so the record survives edits.
3. Add a row to the index above.
4. Never rewrite an accepted ADR's decision. Supersede it with a new ADR and
   set the old one's status to `Superseded by NNNN`.
