# Native MLX v2 Reference

The native MLX backend is experimental and only supports explicitly implemented
Hugging Face architecture classes. It is never selected automatically.

This reference is for operators validating or running the `native-mlx` backend.
It describes the current support boundary, configuration surface, validation
entrypoints, evidence artifacts, metrics, known limitations, and v1 fallback.

## Support Boundary

`native-mlx` is the default backend. It serves only the architecture classes
below; select `v1` for any other `mlx-lm` checkpoint and for `vlm_model`.

The registered architecture classes and their known-good checkpoints are:

| Architecture class | Known-good checkpoints |
| --- | --- |
| `Qwen2ForCausalLM` | `mlx-community/Qwen2.5-7B-Instruct-4bit` |
| `Qwen3ForCausalLM` | `mlx-community/Qwen3-4B-Instruct-2507-4bit` |
| `Gemma3ForCausalLM` | `mlx-community/gemma-3-270m-it-qat-8bit` |
| `Lfm2MoeForCausalLM` | `mlx-community/LFM2.5-8B-A1B-MLX-4bit` |
| `Qwen3_5ForConditionalGeneration` (dense, text only) | `prism-ml/Bonsai-27B-mlx-1bit`, `prism-ml/Ternary-Bonsai-2-27B-mlx-2bit`, `LoyalAI/loyal-6gb` (GGUF) |
| `Inkling2LoopForConditionalGeneration` (LookAtMyQuant packs, text only) | `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB`, `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-12.8GB` |
| `Neutrino2` (Apple silicon container, text only) | `FermionResearch/Neutrino-2` |
| `Qwen4MoeForConditionalGeneration` (text only, SSD Engram + budgeted MoE residency) | `unsloth/Qwen4-35B-A3B-MLX-4bit` |
| `Qwen3VLForConditionalGeneration` (native VLM: text + images) | `mlx-community/Qwen3-VL-4B-Instruct-4bit` |
| `DeepseekOCR2ForCausalLM` (native document OCR: text + images) | `mlx-community/DeepSeek-OCR-2-4bit` |
| `DeepseekV2ForCausalLM` ([MLA with a latent KV pool](../adr/0026-mla-weight-absorption-and-latent-kv-cache.md)) | `mlx-community/DeepSeek-Coder-V2-Lite-Instruct-4bit-mlx` |
| `DeepseekV3ForCausalLM` (same graph; checked with synthetic weights only) | none validated |
| `LLaDA2MoeModelLM` ([block diffusion](../adr/0027-block-diffusion-llm-scheduler-and-dual-kv.md)) | `mlx-community/LLaDA2.1-mini-4bit` |

A checkpoint without `architectures` is matched by model type only where a
registered class implements its weight format: `prism_hadamard_qwen35` maps to
`Qwen3_5ForConditionalGeneration`, and `deepseekocr_2` maps to
`DeepseekOCR2ForCausalLM`.

Support is architecture-class based, not model-family-name based. A checkpoint
declaring an unsupported architecture must fail before serving. A supported
architecture that fails because of weight layout, artifact, tokenizer,
attention, cache, or runtime incompatibility is treated as a compatibility bug
unless the checkpoint itself is malformed.

`native-mlx` does not claim:

- universal Hugging Face model support;
- automatic replacement of v1;
- sidecar `vlm_model` support (load native VLM checkpoints directly as `worker.model`);
- SGLang or vLLM feature parity;
- FlashAttention or FlashInfer equivalence;
- multi-model serving in one process.

## Ownership Summary

The serving path is:

```text
Client
  -> Rust gateway and worker supervisor
  -> backend-gated IPC
  -> Python worker transport
  -> Python native runtime
  -> Python NativeScheduler
  -> Python model-step executor
  -> architecture model module
  -> MLX / Metal
```

Rust owns HTTP/SSE, outer admission, readiness, health, worker supervision,
cancellation initiation, and gateway telemetry.

Python owns prompt construction, tokenization, request lifecycle,
detokenization, terminal semantics, scheduling, executor batch construction,
cache lifecycle policy, model-step execution, and native MLX tensors.

The core model-step boundary remains:

```text
ExecutionBatch -> StepResult
```

The executor is not a whole-request `generate()` abstraction. The scheduler
chooses token work and cache lifecycle timing; the executor performs one model
step and returns typed per-request results or structured errors.

The executor pads every row of a step to the longest row, so the scheduler never
puts decode rows and prefill chunks in the same step. When both kinds of work
are pending, steps alternate: one step decodes every running request, the next
prefills one chunk for one request (or up to the prompt concurrency when no
request is decoding).

Inkling-2-Mini and Neutrino-2 read faster in larger chunks. While no request is
decoding, their prompts share a full step of prompt concurrency times chunk size
tokens: with the defaults, one prompt reads 1,024 tokens per step and two read
512 each ([ADR-0021](../adr/0021-idle-prefill-budget.md)). DeepSeek
MLA models prefill one prompt per step, in chunks of twice
`MLX_RUNTIME_TEXT_PREFILL_CHUNK_SIZE` while another request decodes and of the
whole step's token budget otherwise
([ADR-0026](../adr/0026-mla-weight-absorption-and-latent-kv-cache.md)). Streams that are
already decoding are not paused for longer, but a request that arrives while a
lone long prompt is read waits for its current chunk, up to about 2.4 s for
Neutrino-2 on an M4 Pro.

Block-diffusion models fill 32 masked tokens at once and rewrite them until a
pass changes nothing. Each step is one pass over the active block of every
running request, or one prefill chunk of one prompt; the two alternate when both
are pending. A stream receives a block when it is final, so tokens arrive in
groups of up to 32, and the prefix cache matches whole blocks only
([ADR-0027](../adr/0027-block-diffusion-llm-scheduler-and-dual-kv.md)).

## Configuration

Select the native backend explicitly:

```toml
[worker]
backend = "native-mlx"
model = "mlx-community/Qwen2.5-7B-Instruct-4bit"
```

Useful native-v2 environment variables:

| Variable | Values | Purpose |
| --- | --- | --- |
| `MLX_RUNTIME_BACKEND` | `v1`, `native-mlx` | Worker backend selector |
| `MLX_RUNTIME_NATIVE_EXECUTION_BACKEND` | `native-metal-paged-sdpa` | Compatible native cache-and-attention bundle; defaults to the existing production path |
| `MLX_RUNTIME_NATIVE_EXECUTION_MODE` | `overlap`, `serial` | Startup execution coordinator; `overlap` (the default) pipelines decode on the owner thread, `serial` resolves every step before building the next |
| `MLX_RUNTIME_DRAFTER` | model ID or local directory | Drafter for [speculative decoding](#speculative-decoding); off when unset. Set from `[worker] drafter` / `--drafter` |
| `MLX_RUNTIME_NATIVE_KV_PAGE_SIZE` | `8`, `16`, `32` | Native paged-KV page size |
| `MLX_RUNTIME_NATIVE_KV_BITS` | `16`, `4`, `3` | Bits per stored key and value element of [layers that keep the whole context](#quantized-kv); `16` is the default. Setting `4` or `3` on `head_dim == 128` windowed models also stores sliding-window KV in 8-bit |
| `MLX_RUNTIME_MAX_ACTIVE_REQUESTS` | positive integer | Maximum concurrent active requests forwarded from `[limits] max_active_requests` (default `16`); bounds windowed KV pool reservation so single-user long contexts keep more of the budget for global pages |
| `MLX_RUNTIME_NATIVE_PREFIX_CACHE_STRATEGY` | `radix`, `block-hash` | Prefix-cache strategy; `radix` is the native-v2 default |
| `MLX_RUNTIME_NATIVE_SCHEDULING_POLICY` | `fcfs`, `lpm`, `lof`, `priority` | Python scheduler waiting-queue policy |
| `MLX_RUNTIME_NATIVE_GRAPH_PROFILE` | `0`, `1` | Enables diagnostic graph-profile metrics; keep off for fair benchmarks |
| `MLX_RUNTIME_NATIVE_PIPELINE_PROFILE` | `0`, `1` | Enables bounded whole-pipeline diagnostic events; disabled by default |
| `MLX_RUNTIME_NATIVE_PIPELINE_PROFILE_DIR` | directory path | Required output directory when pipeline profiling is enabled |
| `MLX_RUNTIME_NATIVE_PIPELINE_PROFILE_RUN_ID` | string | Optional run ID shared by gateway-side and worker-side events |
| `MLX_RUNTIME_NATIVE_METAL_CAPTURE` | `0`, `1` | Requests optional heavy Metal capture preflight; requires process-start `MTL_CAPTURE_ENABLED=1` |
| `MLX_RUNTIME_TOOL_CALL_PARSER` | `auto`, `none`, `json_tools`, `qwen3_coder`, `pythonic`, `inkling2` | Tool-call format of the model; set from `[worker] tool_call_parser` / `--tool-call-parser` |
| `MLX_RUNTIME_TEXT_PROMPT_CONCURRENCY` | positive integer | Text prompt/prefill admission width |
| `MLX_RUNTIME_TEXT_PREFILL_CHUNK_SIZE` | positive integer | Prompt tokens one request reads per step |
| `MLX_RUNTIME_MEMORY_UTILIZATION` | float in (0, 1] | Share of the Metal recommended working set for weights, activations, and the KV pool; the pool gets the remainder after the weights load. Set from `[memory] utilization` / `--memory-utilization` |
| `MLX_RUNTIME_KV_CACHE_BYTES` | positive integer | Absolute KV page-pool size; overrides the utilization. Set from `[memory] kv_cache_bytes` / `--kv-cache-memory` |
| `MLX_RUNTIME_TEXT_CACHE_BUDGET_BYTES` | positive integer | Legacy name for `MLX_RUNTIME_KV_CACHE_BYTES`, used when that is unset. The pool is allocated at startup and shared by in-flight requests and the prefix cache; new requests wait until their prompt plus `max_tokens` fits |
| `MLX_RUNTIME_TEXT_CACHE_MAX_ENTRIES` | positive integer | Prefix-cache entry bound; each cached KV page (`MLX_RUNTIME_NATIVE_KV_PAGE_SIZE` tokens) is one entry. Unset, the prefix cache may hold every page of the KV pool: when admitting a request needs pages, the scheduler first evicts least recently used prefix entries that no running request uses |
| `MLX_RUNTIME_NATIVE_MLX_CACHE_LIMIT_BYTES` | non-negative integer | Freed MLX device buffers kept for reuse; defaults to 1 GiB so changing batch shapes cannot fill device memory and push the host into swap. A model family can lower it: Inkling-2-Mini keeps at most 256 MiB |
| `MLX_RUNTIME_VLM_ALLOW_LOCAL_PATHS` | `0`, `1` | Allow bare local filesystem image paths in native VLM requests; off by default (set from `[limits] allow_local_image_paths`) |
| `MLX_RUNTIME_VLM_VISION_CACHE_BYTES` | non-negative integer | Bounded LRU cache size for projected vision features (default `268435456`, 256 MiB; `0` disables) |
| `MLX_RUNTIME_VLM_METAL_RESIZE` | `0`, `1` | PIL-exact fixed-point Metal bicubic resize and fused patchify/view preprocessing (`1` by default) |
| `MLX_RUNTIME_VLM_PACKED_VIT_ATTENTION` | `0`, `1` | Opt-in packed `varlen` ViT FlashAttention and fused SAM relative-position attention (`0` by default; `varlen` auto-engages for 16+ packed images) |
| `MLX_RUNTIME_VLM_FAST_PATCH_GEMM` | `0`, `1` | Opt-in Qwen3-VL `PatchEmbed` Conv3d-to-GEMM path (`0` by default to preserve bit-exact greedy parity) |
| `MLX_RUNTIME_MLA_ABSORB_CROSSOVER` | non-negative integer | DeepSeek MLA models: steps with fewer tokens per row than this attend to the cached latents directly, longer steps expand them into per-head keys and values (default `128`; `0` always expands) |
| `MLX_RUNTIME_DIFFUSION_MODE` | `speed`, `quality` | Block-diffusion models: confidence thresholds. `speed` accepts a masked token above 0.5 and rewrites a token at any confidence; `quality` needs 0.7 and 0.5 (default `speed`) |
| `MLX_RUNTIME_DIFFUSION_BLOCK_SIZE` | `8`, `16`, `32` | Block-diffusion models: tokens denoised together (default `32`, the size LLaDA2.1 was trained with) |
| `MLX_RUNTIME_DIFFUSION_THRESHOLD` | number in `[0, 1)` | Block-diffusion models: overrides the mode's threshold for masked tokens |
| `MLX_RUNTIME_DIFFUSION_T2T_STEPS` | non-negative integer | Block-diffusion models: most passes that may rewrite tokens after a block has no masks left (default `16`) |

Invalid native execution-backend, execution-mode, page-size, KV-bits, prefix-cache
strategy, or scheduler-policy values must fail startup. They must not silently
select dense attention, another prefix strategy, v1, `mlx-lm`, or `mlx-vlm`.
The default `overlap` mode never silently falls back to serial. It
builds every step, prefill included, before the previous step's tokens are
read on the CPU: a decode step is fed the previous step's device-resident
tokens, and a prefill step does not depend on the previous step. Use
`mlx-host-validation/scripts/native_overlap.sh` to require exact serial/overlap
output parity, a 2% performance confidence-bound gate, CPU overlap evidence,
an MLX `.gputrace`, and matched serial/overlap Metal System Traces from the
Python worker. The Metal gate uses the same sustained four-request concurrent
decode workload in both modes and rejects a p95 GPU interval-gap regression
beyond 2% or 50 microseconds, whichever allowance is larger.

## Hybrid Models

`Lfm2MoeForCausalLM`, `Qwen3_5ForConditionalGeneration`, and
`Qwen4MoeForConditionalGeneration` use hybrid caches: attention layers store
paged KV, and the other layers keep request-local state committed with each
step.

- LFM2 short-convolution layers keep the last `conv_L_cache - 1` inputs.
- Qwen3.5 Gated DeltaNet layers keep the last `linear_conv_kernel_dim - 1`
  convolution inputs and a float32 recurrent state of
  `linear_num_value_heads x linear_value_head_dim x linear_key_head_dim` per
  layer. On a 27B Qwen3.5 checkpoint that is about 150 MiB per in-flight
  request, outside `MLX_RUNTIME_TEXT_CACHE_BUDGET_BYTES`.
- Qwen3.5 allocates KV pages only for its full-attention layers, so the
  budget is not spent on Gated DeltaNet layers. The KV dtype is the dtype the
  loaded weights produce, which can be float32.
- Recurrent state cannot be truncated to a prefix, so hybrid models run
  without a prefix cache; requests never reuse cached tokens.
- Padded prefill rows mask padding out of both the convolution state and the
  recurrence, so batching does not change a request's output.

The Gated DeltaNet recurrence uses the `mlx-lm` Metal kernel
(`mlx_lm.models.gated_delta`), so native and `mlx-lm` runs execute the same
recurrence code.

### Qwen4-MoE (`Qwen4MoeForConditionalGeneration`)

`Qwen4MoeForConditionalGeneration` serves text-only `unsloth/Qwen4-35B-A3B-MLX-4bit`
checkpoints using the isolated `qwen4` cache/attention bundle (`paged-mlx-qwen4`):

- **Architecture:** 30 Gated DeltaNet linear-attention layers (`sigmoid` output
  gate) interleaved with 10 Qwen Sparse Attention (QSA) layers (2 KV heads,
  256 head dim, 20 KiB/token KV footprint, 2,048-token sparse indexer budget),
  four-branch gated hyper-connection residuals, 256-expert MoE (8 routed + 1
  shared), and an n-gram Per-Layer Embedding (PLE / Engram) at layer 1.
- **Vision & MTP shards:** Text-only serving ignores `vision_tower.` and `mtp.`
  entries; `model-vision.safetensors` does not need to be downloaded.
- **SSD Engram and budgeted MoE residency:** Engram tables larger than 256 MiB
  (10.73 GiB on Qwen4-35B-A3B-MLX-4bit) are read directly from safetensors
  shards via `F_NOCACHE` parallel `os.pread` overlapped with Layer 0 GPU
  compute. On Macs whose Metal working set holds all non-Engram weights
  (≥32 GiB RAM), all 40 MoE layers stay 100% GPU-resident. On a 24 GiB Mac
  (`17.76 GiB` working set), `plan_qwen4_residency` offloads `embed_tokens` and
  tail MoE layers behind a 64-expert per-layer GPU LRU cache (23 resident + 17
  offloaded ≈ 14.32 GiB weights) and wires resident weights with
  `mx.set_wired_limit` (see [ADR-0016](../adr/0016-qwen4-ssd-engram-and-budgeted-moe-residency.md)).
- **Tuning variables:** `MLX_RUNTIME_QWEN4_GPU_WEIGHT_FRACTION` (default `0.82`),
  `MLX_RUNTIME_QWEN4_RESIDENT_MOE_LAYERS`, `MLX_RUNTIME_QWEN4_MOE_CACHE_EXPERTS`,
  `MLX_RUNTIME_QWEN4_OFFLOAD_EMBED`, and `MLX_RUNTIME_QWEN4_OFFLOAD_ENGRAM`.
- **Host validation:** `bash mlx-host-validation/scripts/native_qwen4.sh`.

### Hadamard-Rotated Packs and GGUF Ternary Checkpoints

`prism_hadamard_qwen35` packs store projection weights folded with a
blockwise sign-and-Hadamard rotation. The native model, and the v1 backend
when it loads such a pack, apply the activation rotation before each packed
matmul and rotate looked-up embedding rows back. Plain `mlx_lm.load` cannot
load these packs. Their norms and other unquantized tensors are float32, so
the residual stream and the KV cache are float32.

`LoyalAI/loyal-6gb` (single-file GGUF `qwen35` with `TQ1_0` decoder weights,
`Q3_K` output head, `Q2_K` token embeddings, and `prism.hadamard.sign_mode =
"explicit-post"`) is served directly by `native-mlx` from either its Hugging
Face repo ID or a local `.gguf` file without conversion:

- The embedded GGUF BPE tokenizer, `tokenizer.chat_template`, and auto-inferred
  `qwen3_coder` tool parser are loaded directly from the GGUF header.
- At load time, `TQ1_0` weights are losslessly unpacked on GPU into
  bit-interleaved `TQ2_0` (2.0625 bpw) and concatenated into fused banks
  (`in_proj_qkvz`, `in_proj_ab`, `qkv_proj`, `gate_up_proj`), Gated DeltaNet
  V heads are un-tiled back to grouped order so `gated_delta_update` runs
  without runtime permutation, and activations/KV run in `float16`
  ([ADR-0017](../adr/0017-loyal-6gb-gguf-ternary-kernels.md)).
- Custom Metal kernels run four dispatch regimes for `TQ2_0` (`M=1` bit-trick
  matvec, `M=2..4` streaming matvec, `M=5..8` `8x64` MMA, `M>8` `32x32` MMA),
  a `half2` bit-trick `Q3_K` `lm_head` kernel, a `Q2_K` embedding lookup, and
  fused block-1024 Walsh-Hadamard transforms.
- **Host validation:** `bash mlx-host-validation/scripts/native_loyal_6gb.sh`.

## Packed Inkling-2-Mini Checkpoints

`Inkling2LoopForConditionalGeneration` is served from the LookAtMyQuant packs
published as `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-<size>`, with sizes
12.8GB, 11.2GB, 8.9GB, 5.4GB, 4.7GB, and 3.9GB. Any other layout of the model
fails at startup with `INVALID_WEIGHT_ARTIFACTS`.

The packs keep their weights in `.npz` archives, so download the whole
repository first:

```bash
hf download shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-5.4GB
```

On a 24 GB Mac the 8.9 GB pack and larger need more than the default
`--memory-utilization 0.5`, which is 8.9 GiB there. The 12.8 GB pack leaves
about 1.5 GiB for KV at 0.85; stop other GPU work and large applications before
serving it on that machine.

- **Weights** stay packed in memory. `packed_matmul` decodes rows inside the
  kernel (hash-trellis, trellis, NVFP4, and Lloyd-Max formats). A step with
  more than 8 tokens multiplies decoded 32-row by 16-column half-precision
  tiles (or 16-row by 32-column tiles for Lloyd-Max formats) with up to 32
  tokens as 8x8 SIMD-group matrix products, so weights are never expanded in
  device memory ([ADR-0014](../adr/0014-blocked-packed-products.md),
  [ADR-0015](../adr/0015-half-mma-packed-prefill-and-flash-relative-attention.md)).
  A step with at most 8 tokens computes exactly what one-token steps compute, so
  verified proposals reproduce plain decoding.
- **Model graph**: 24 layers run as 48 visits, because layers 6 to 17 run three
  times. Every visit has its own KV and convolution history. Attention adds a
  relative-position bias, and 40 of the 48 visits see only the last 1,024
  tokens.
- **KV memory**: the windowed execution bundle splits the KV budget into two
  page pools at startup. Global visits use one; sliding-window visits use the
  other, and their pages return to the pool once they fall behind the window.
  A request is admitted when both pools can hold it. The windowed pool gets at
  most half the budget and at most `max_active_requests` full windows (up to 16
  by default). The global pool can store [3-bit or 4-bit values](#quantized-kv).
- **Other memory**: the worker keeps 1 GiB plus 0.5 MiB per prefill token for
  step activations, and at most 256 MiB of freed buffers. It keeps no freed
  buffers while loading, so loading peaks about 1 GiB above the weights.
- **Output** is the raw generated text: the model's message and reasoning
  markers appear in `content`. The chat template's own default thinking effort
  applies.

Only the 5.4 GB and 12.8 GB packs have been served end to end. Run
`mlx-host-validation/scripts/native_packed_checkpoints.sh --checkpoint MODEL`
before relying on another size.

The bit layouts and decode kernels follow the reference runtime
[lookatmyquant](https://github.com/ShinMegamiBoson/lookatmyquant) (MIT; its
license is in `python/mlx_worker/native_mlx/kernels/LICENSE.lookatmyquant`).

## Neutrino-2

`Neutrino2` is Fermion Research's recompression of Inkling-2-Mini to 4.84 GB.
It runs the same graph, windowed KV cache, chat format, and `inkling2` tool-call
parser as the packs above; only the stored matrices differ. Download the whole
repository, because the weights are in `neutrino-2-mac.weights` and not in
safetensors files:

```bash
hf download FermionResearch/Neutrino-2
mlx-air serve --model FermionResearch/Neutrino-2
```

- **Configuration** comes from the header of the container. The repository's
  `config.json` names only the architecture and the end-of-turn token. A
  repository without the container fails startup with `INVALID_MODEL_CONFIG`.
- **Tokenizer**: the repository has no `tokenizer_config.json`. The worker then
  builds the tokenizer from `tokenizer.json`, `chat_template.jinja`, and the
  `eos_token_id` of `config.json`; without all three, startup fails with
  `MISSING_TOKENIZER_ASSET` as for other models.
- **Weights** stay packed in memory. `tiled_matmul` decodes 32-row tiles of 3 to
  5-bit Gaussian levels (attention, frequent tokens) and of 1 to 2-bit trellis
  codes (experts, rare tokens) while it multiplies
  ([ADR-0020](../adr/0020-neutrino-2-tiled-weights.md)). Steps of more than 8
  tokens use dual-stream 2-simdgroup `BM=64` tiles with fused low-rank
  corrections when `width % 1152 == 0`; steps of at most 8 tokens compute
  exactly what one-token steps compute.
- **Speculation** uses Fermion Research's draft head or the Inkling-2-Mini drafter
  ([below](#speculative-decoding)).

Neutrino-2 is distributed under the Fermion Community License. Powered by
Neutrino, Fermion Research.

## Quantized KV

Inkling-2-Mini and Neutrino-2 can store the keys and values of the 8 visits that
keep the whole context in 4 bits (RHT-128 uniform) or 3 bits (RHT-128 Gaussian
Lloyd-Max), paired with 8-bit sliding-window KV on the 40 local visits:

```bash
MLX_RUNTIME_NATIVE_KV_BITS=4 mlx-air serve --model FermionResearch/Neutrino-2
MLX_RUNTIME_NATIVE_KV_BITS=3 mlx-air serve --model FermionResearch/Neutrino-2
```

| Mode | Global KV / token | Sliding KV (1,040 tok) | Active KV at 131K | Direct 120K decode (M4 Pro, diagnostic) |
| --- | ---: | ---: | ---: | ---: |
| `16` (default) | 32.00 KiB | 162.5 MiB | 4.465 GB | 47.92 ms/tok (20.87 tok/s) |
| `4` (RHT-128 4-bit + INT8 window) | 8.25 KiB | 82.5 MiB | 1.194 GB | 37.66 ms/tok (26.55 tok/s) |
| `3` (RHT-128 3-bit Lloyd-Max + INT8 window) | 6.25 KiB | 82.5 MiB | 0.925 GB | 37.77 ms/tok (26.47 tok/s) |

The windowed pool reserves at most `limits.max_active_requests` full windows
(forwarded via `MLX_RUNTIME_MAX_ACTIVE_REQUESTS`), so setting
`max_active_requests = 1` lets a 131K 3-bit context fit in roughly 1.1 GiB of
total KV pool memory instead of reserving half the budget for 16 concurrent
windows.

- **Long-context recall holds at 60,000 tokens for both 4-bit and 3-bit.**
  Across four 60,236-token prompts with ten hidden 6-digit codes each, both
  RHT-128 4-bit (`0.0003` raw / `0.0002` formatted mean NLL, `567.9 MiB` active
  KV) and RHT-128 3-bit (`0.0006` raw / `0.0002` formatted mean NLL, `450.2 MiB`
  active KV) achieved 40/40 exact forced recall. Greedy generation trajectories
  still diverge from 16 bits and any format can enter repetition loops on
  fragile prompts.
- **Outputs change.** On 2,048-token Neutrino-2 checks, KL against float16 is
  `0.0105` (96.7% top-1) for 4-bit and `0.0201` (92.2% top-1) for 3-bit
  ([ADR-0023](../adr/0023-four-bit-full-context-kv.md)). Host validation
  (`native_packed_checkpoints.sh --kv-bits 3|4`) allows mean KL ≤ 0.03 for
  4-bit and ≤ 0.05 for 3-bit.
- **Official serving results (`mlx-air bench run --suite long_context`, M4 Pro):**
  In `benchmarks/results/long-context-rht-kv/` (all 24 rows CV ≤ 2.02%), 4-bit
  cuts active KV from `1,979.0 MiB` to `550.8 MiB` (`-72.2%`) at 58,081 tokens
  and from `1,094.0 MiB` to `323.4 MiB` (`-70.4%`) at 29,763 tokens, cuts decode
  TPOT vs 16-bit from `32.70 ms` to `31.08 ms` (`-4.95%`) at 30K and from
  `36.98 ms` to `33.87 ms` (`-8.40%`) at 60K, and combines with dual-stream
  prefill tiles to cut 58K prefill TTFT from `182.94 s` to `158.88 s` (`-13.2%`,
  `365.6 tok/s`).
- **Speculative decoding** still returns the exact tokens of plain 4-bit or
  3-bit decoding.
- **Other model families** fail startup with `KV_BITS_UNSUPPORTED`.

## Speculative Decoding

`mlx-air serve --drafter MODEL` (or `[worker] drafter`) loads a drafter that
proposes tokens from the target's hidden states. The target checks the
proposals in one step. The drafter's own files decide how it is loaded:

| Drafter | Targets | Loaded file |
| --- | --- | --- |
| `shinmegamiboson/Inkling-2-Mini-LookAtMyQuant-drafter` | `Inkling2LoopForConditionalGeneration`, `Neutrino2` | The file distilled for the served pack if there is one, otherwise the stock file |
| `FermionResearch/Neutrino-2-Draft` | `Neutrino2` | The Apple silicon container with the highest `-vN` suffix |

A drafter for any other model, a directory that is not a drafter, or a draft head
with another graph or matrix layout fails startup with `DRAFTER_UNSUPPORTED`, and
the v1 backend rejects the setting.

The server file of the draft head is not used, so the download can skip it:

```bash
hf download FermionResearch/Neutrino-2-Draft --exclude "*server*"
mlx-air serve --model FermionResearch/Neutrino-2 --drafter FermionResearch/Neutrino-2-Draft
```

The draft head keeps its matrices packed and scores tokens with the target's own
output rows, so it adds about 130 MiB
([ADR-0022](../adr/0022-neutrino-2-draft-head.md)). It proposes only the target's
32,826 most frequent tokens; the target still produces every token.

- A proposed token is kept only when it equals the target's own draw for that
  position, for greedy and sampled requests alike. The drafter never changes
  which distribution a token is drawn from.
- Steps propose tokens only while exactly one request is decoding and no
  request waits for prefill. Otherwise they are ordinary batched steps.
- The drafter reports its probability of each proposed token. The step verifies
  the leading proposals that yield the most tokens per second, given how often
  proposals of that probability were kept and what steps of each length cost.
  It can verify none, and a request stops drafting while plain steps are
  faster. The Neutrino-2 draft head proposes one token after another, so it
  computes three at a time and stops after a group that ends in a token not worth
  verifying.
- A step proposes at most seven tokens, because steps of at most eight tokens
  compute exactly what one-token steps compute.
- A drafted step needs the previous step's token before it can be built, so it
  starts one scheduler tick later than a plain overlapped step. The previous
  token is sent first; the first token is not delayed.
- The drafter's weights and request contexts come out of the KV budget.

Decisions behind the packed-checkpoint and speculation design:

| Decision | Choice | Reason |
| --- | --- | --- |
| Checkpoints | All six LookAtMyQuant sizes | One packed format; other layouts need a different loader and more memory |
| Kernels | Own batch-safe kernels, plain upstream ones as reference | Upstream kernels run one request at a time |
| Sliding-window KV | Second page pool that frees pages behind the window | Keeping the whole history would spend most of the budget on unreachable keys |
| Output text | Raw, markers included | No protocol change |
| Enabling the drafter | Explicit setting, off by default | No hidden memory use |
| When to speculate | One decoding request only | Batched steps are faster when several requests decode |
| Which tokens to keep | Exact match with the target's draw, all requests | Works for sampled requests without a second distribution |

## Attention Backend Contract

The native executor selects attention through a registered execution-backend
bundle. A bundle pairs one KV-cache backend with one compatible attention
backend and validates that pairing before serving. Architecture models continue
to depend only on `LayerAttentionContext`; they do not select kernels or inspect
page tables.

Each attention backend declares a stable identifier, compatible cache and
reservation types, supported masks and forward modes, Metal requirements, and
whether it consumes page tables directly. Adding another causal backend with
the existing model-facing operation requires a new identifier, factory entry,
and backend contract tests, but no Qwen2 or executor changes. New attention
semantics such as sinks or sliding windows still require an explicit model
interface extension.

The current `native-metal-paged-sdpa` bundle stores KV in fixed-size pages and
uses two attention paths:

- **Decode steps** (every row adds one token) run a Metal kernel that follows
  each row's block table while it attends, so rows of different lengths need
  neither a dense copy nor padding. One threadgroup serves one row and KV head
  together with all query heads that share it. When a step has few rows, each
  row's keys are split into ranges of at least 32 keys on separate
  threadgroups and merged by a second kernel. Head dimensions that are not a multiple of 32 fall back to
  the gather path below. The query and the KV pool may use different
  dtypes (float16, bfloat16, or float32); the output keeps the query dtype.
  The kernel source is
  `python/mlx_worker/native_mlx/kernels/paged_decode.metal`.
- **Prefill and mixed steps** gather each row's pages into padded dense K/V
  and call `mx.fast.scaled_dot_product_attention`.

Each layer writes the step's new K/V into the pool before attending: one
slice copy when the step's cache slots are consecutive (a single row, for
one), otherwise one indexed scatter.

Its capability metadata therefore reports that it consumes page tables
directly.

Attention backend identity and dispatch telemetry are owned by the attention
adapter. Cache metrics remain owned by the KV backend. Because MLX evaluation
is lazy, `attention_time_ms` measures attention graph construction/dispatch;
`executor_eval_ms` contains the synchronized MLX execution boundary.

## Startup Warmup

MLX compiles each Metal kernel variant the first time a step uses it. Before
the worker reports ready, warmup runs to completion every variant a typical
request reaches, so the first public request does not pay for compilation:

- one greedy request per paged-decode split count, each decoding 4 tokens
  from a prompt sized to select that split count (48, 96, 192, ... tokens;
  the list ends at the largest split count the model's KV head count allows,
  for example 192 tokens at 8 KV heads and 1,536 at 1);
- two requests at once with different prompt lengths, one sampled with
  `temperature` 0.7 and `top_p` 0.9, which covers padded multi-row prefill,
  multi-row decode, and top-p sampling.

The prompts share a prefix, so the prefix cache spares later ones most of
their prefill; hybrid models, which run without a prefix cache, prefill each
in full. Lengths the KV pool cannot hold are skipped. Warmup duration is
reported as `last_warmup_latency_ms`. On an M4 Pro it took 0.6 s for
`Qwen3-4B-Instruct-2507-4bit`, 1.2 s for `gemma-3-270m-it-qat-8bit`, and
1.7 s for `LFM2.5-8B-A1B-MLX-4bit`.

## Profiling

Whole-pipeline profiling is an opt-in diagnostic mode. It writes
request-correlated events across the gateway, worker transport, runtime,
scheduler, executor, cache, model, MLX synchronization, detokenization, and
streaming boundaries.

See [Profile inference](../how-to/profiling.md) for the runnable workflow,
artifact formats, optional Metal capture, and interpretation guidance.

## Benchmark and Trace Artifacts

Benchmarks and traces are separate artifacts.

Benchmark rows must keep tracing off and label backend, mode, checkpoint,
tokenizer/template, workload, prompt/completion token counts, TTFT, ITL,
latency, throughput, cache/KV metrics, and scheduler/executor metrics.

Semantic traces are diagnostic. They compare finalized token IDs through
bounded checkpoints such as embeddings, attention, MLP, logits, and KV append
state. Trace output must not be mixed into benchmark leaderboards.

Pipeline profiles are also diagnostic, but cover gateway, worker transport,
runtime, scheduler, executor/cache/model, MLX synchronization, detokenization,
and streaming stages. They complement rather than replace semantic traces or
paged-attention kernel captures.

Native-v2 does not need to beat v1 to be correct. Performance regressions must
be reported honestly and routed to follow-up optimization work.

## Metrics

Operators should inspect at least these metric families during validation:

- `mlx_latency_by_backend_ms`
- `mlx_scheduler_tick_latency_by_backend_ms`
- `mlx_scheduler_stage_latency_by_backend_ms`
- `mlx_scheduler_requests_by_backend`
- `mlx_scheduler_policy_by_backend`
- `mlx_scheduled_tokens_by_backend`
- `mlx_executor_physical_batch_size_by_backend`
- `mlx_executor_model_forward_count_by_backend`
- `mlx_executor_stage_latency_by_backend_ms`
- `mlx_kv_cache_pages_by_backend`
- `mlx_kv_cache_active_bytes_by_backend`
- `mlx_kv_cache_fragmentation_tokens_by_backend`
- `mlx_attention_time_by_backend_ms`
- `mlx_prefix_cache_hits_by_backend`
- `mlx_prefix_cache_reused_tokens_by_backend`
- `mlx_radix_cache_by_backend`

Metrics are owned by the layer that produces them. Rust projects typed worker
metrics to Prometheus; it does not reconstruct scheduler or executor state from
request totals.

## Known Limitations

- The only registered production execution backend is currently `native-metal-paged-sdpa`.
- Only explicitly implemented architecture classes are supported.
- Hybrid models (LFM2-MoE, Qwen3.5, Qwen4-MoE), Inkling-2-Mini, and Neutrino-2 run without a prefix cache.
- Inkling-2-Mini rounds its packed inputs to float16 and its message gates to
  bfloat16, like the reference runtime. Expert routing can flip on near-ties,
  so logits depend slightly on step shape and greedy text can differ with
  batching or prompt chunking. Speculation does not change greedy text.
- Inkling-2-Mini and Neutrino-2 serve text only, and `ModelDiagnostics.forward_token_ids` is
  not available for it.
- Qwen3.5 mixture-of-experts checkpoints and the Qwen3.5 vision tower are not
  implemented.
- Native decoding supports `temperature` and `top_p`. `temperature: 0` is greedy and bit-identical to `argmax`; a positive temperature scales the logits, keeps the smallest set of tokens whose probability reaches `top_p`, and draws on the device with the Gumbel-max trick. Each request gets a random seed, and every draw is keyed by that seed and the token position, so the random draw does not depend on serial or overlap execution, batch composition, or prompt chunking. The logits themselves can differ in the last bits with batch composition and with how much of the prompt came from the prefix cache, so two runs of the same prompt are not guaranteed to produce identical text. A per-request `seed` field is not exposed yet. `top_k`, penalties, and logprobs are not supported.
- Sidecar `vlm_model` requests remain outside `native-mlx`; setting `worker.vlm_model` with the native backend fails at startup with `VLM_UNSUPPORTED`. Load supported VLM checkpoints (`Qwen3VLForConditionalGeneration`, `DeepseekOCR2ForCausalLM`) directly via `worker.model` ([ADR-0025](../adr/0025-native-vlm-and-multimodal-prefix-cache.md)).
- `overlap` is the default execution mode; set
  `MLX_RUNTIME_NATIVE_EXECUTION_MODE=serial` for the synchronous coordinator.

## v1 Backend

Select v1 for checkpoints native-mlx does not implement and for VLMs:

```toml
[worker]
backend = "v1"
```

or by setting:

```bash
MLX_RUNTIME_BACKEND=v1
```

or with `mlx-air serve --backend v1`. `native-mlx` startup failures tell the
operator to start with `--backend v1`. Native startup never silently falls
back to v1.
