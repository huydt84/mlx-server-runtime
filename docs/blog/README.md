# Blog

Deep dives into inference optimization: how LLM serving engines work in
general, and how MLX Air does it on Apple Silicon with MLX and Metal.

Each post explains a general technique first, then shows MLX Air's
implementation, the code that implements it, and the benchmark results
checked into [`benchmarks/results/`](../../benchmarks/results/). Read them in
order as a course, or jump to a topic.

---

**Nov 22, 2026 · 7 min read** · Featured

### [Introducing MLX Air: A Serving Engine for Apple Silicon, Not a Proxy](2026-11-22-introducing-mlx-air.md)

Why serving is split into a Rust control plane and a Python MLX worker, what
the `native-mlx` backend owns, and a map of the series. Single-stream decode
on a 4-bit LFM2.5-8B-A1B went from 18.95 ms to 5.80 ms per token.

---

**Nov 22, 2026 · 8 min read**

### [Inference 101: Prefill, Decode, and Why Your Mac Is Memory-Bound](2026-11-22-inference-101-prefill-decode.md)

A first-principles cost model: TTFT, TPOT, arithmetic intensity, and KV
cache size. Why a 4-bit Qwen3-4B decodes at about 11 ms per token, and why an
8B MoE decodes twice as fast.

---

**Nov 22, 2026 · 9 min read**

### [Paged KV Cache on Unified Memory](2026-11-22-paged-kv-cache-unified-memory.md)

One preallocated page pool sized from Metal's recommended working set,
admission that never runs a request out of pages, copy-on-write sharing, and
the MLX buffer-donation rule that keeps writes in place.

---

**Nov 22, 2026 · 11 min read**

### [Writing a Paged Decode Attention Kernel in Metal](2026-11-22-paged-decode-attention-metal.md)

A line-by-line walk through the kernel: block-table indexing, GQA sharing,
simdgroup online softmax, and split-K. Lowering the split minimum from 256 to
32 keys took a 64-token step from 0.48 ms of attention toward SDPA's 0.20 ms.

---

**Nov 22, 2026 · 8 min read**

### [Continuous Batching and Chunked Prefill on One GPU](2026-11-22-continuous-batching-chunked-prefill.md)

Iteration-level scheduling told through three bugs: an unenforced limit, a
missing decode priority, and padding that made an eight-request step take
3.6 s instead of 0.1 s.

---

**Nov 22, 2026 · 9 min read**

### [Zero-Overhead Scheduling with MLX Lazy Evaluation](2026-11-22-overlap-scheduling-mlx-async-eval.md)

Building step N+1 while the GPU runs step N, feeding it tokens that never
left the device. Decode chaining cut 1.7 ms from every token on both models;
a Metal command-queue detail cost 7 ms of TTFT until it was fixed.

---

**Nov 22, 2026 · 5 min read**

### [On-Device Sampling That Survives Batching](2026-11-22-on-device-reproducible-sampling.md)

Temperature, top-p, and the Gumbel-max trick in MLX, with random keys derived
from request seed and token position so batch composition and overlap mode
cannot change the draw.

---

**Nov 22, 2026 · 8 min read**

### [Prefix Caching: Radix Trees vs. Block Hashes](2026-11-22-prefix-caching-radix-vs-block-hash.md)

vLLM-style hash chains and SGLang-style radix trees over the same paged
pool. Exact-hit latency of 139 ms vs. 516 ms without reuse, and how equal hit
rates still produced unequal latency.

---

**Nov 22, 2026 · 8 min read**

### [Serving Hybrid Models: Gated DeltaNet, Short Convolutions, and 1-Bit Weights](2026-11-22-serving-hybrid-models.md)

What recurrent state does to a paged cache, to batching, and to prefix
reuse, and how a 27B Qwen3.5 runs from a 1-bit or Hadamard-rotated ternary
pack.

---

**Nov 22, 2026 · 7 min read**

### [The Boring Milliseconds: HTTP, SSE, and Cancellation](2026-11-22-gateway-sse-cancellation.md)

Nagle's algorithm, a non-blocking flag that macOS sockets inherit, admission
control that says no early, cancellation that frees KV pages, and failing
fast at startup.

---

**Nov 22, 2026 · 9 min read**

### [Measuring Inference Honestly](2026-11-22-measuring-inference-honestly.md)

Primary metrics, trial-level statistics, calibration, order alternation,
cold-cache validation, no retries, and profiling that never becomes a
benchmark row.

---

**Nov 22, 2026 · 10 min read**

### [Decode Performance Retrospective: From 18.9 ms to 5.8 ms per Token](2026-11-22-decode-performance-retrospective.md)

Four commits, four benchmark runs, two models: which change bought which
millisecond, plus the unstable rows and null results.

---

**Nov 26, 2026 · 10 min read**

### [Prefill on Packed Weights: Decode Once, Multiply in 8x8 Blocks](2026-11-26-packed-prefill-simdgroup-matrices.md)

Why a decode-tuned packed-weight kernel stalls on prompts, a register cliff in
`simdgroup_matrix` products, and the kernel that cut a 3,725-token prompt's
time to first token on Inkling-2-Mini from 17.8 s to 9.7 s.

---

**Nov 30, 2026 · 9 min read**

### [Pushing Whisper Toward the M4 Pro Roofline: Redundant Encoders, Static KV, and Metal Kernels](2026-11-30-whisper-roofline-metal-kernels.md)

Measuring the M4 Pro compute and bandwidth ceilings for Whisper Large V3 Turbo,
eliminating redundant 32-layer encoder passes and per-token host syncs, fusing
M=1 decoder GEMVs and DTW word alignment in Metal, batching Silero VAD long-audio
chunks with optional 8-bit/4-bit quantization under `mlx-air bench --suite transcription`,
and why truncating short-audio windows breaks parity.

---

**Nov 30, 2026 · 12 min read**

### [Pushing Inkling-2-Mini Toward the M4 Pro Roofline: Half-MMA Tiles, Trellis Pair LUTs, Flash Attention, and DSpark Speculation](2026-11-30-inkling2-roofline-half-mma-flash-attention.md)

Why 1-token trellis decode hits Apple M4's threadgroup-SRAM gather wall instead
of DRAM bandwidth, switching blocked packed prefill to `32×16` half-precision
MMA tiles, 16-simdgroup 13-bit `rtr1` pair LUTs, MMA Paley-72 rotations without
shader recompiles, GQA-shared tiled FlashAttention, and tuned DSpark
speculative decoding — cutting 3,725-token TTFT from 9.72 s to 8.10 s, plain
decode TPOT to 29.65 ms/tok, and DSpark speculative decode to 18.79 ms/tok
(53.2 tok/s) on `decode_128_c1` and 16.03 ms/tok (62.4 tok/s) on
`interactive_stream_c1` with 100% SHA-256 parity.

---

**Dec 6, 2026 · 9 min read**

### [Running Qwen4-35B-A3B-MLX-4bit on a 24 GB Mac: From 673 ms Compressor Thrashing to 52.5 ms/tok](2026-12-06-serving-qwen4-35b-on-24gb-apple-silicon.md)

Why offloading Qwen4's 10.73 GiB Engram still leaves 20.94 GiB against a
17.76 GiB Metal working set, diagnosing 14.4 GiB/token macOS VM compressor
thrashing, rejected `mmap` and `F_NOCACHE` MoE experiments, and how Metal
wiring, GIL-releasing parallel `os.pread`, direct decode `quantized_matmul`,
and an overlapped GPU LRU expert cache reached 17.6–19.0 tok/s direct decode
and 14.39 tok/s end-to-end HTTP/SSE serving.

---

**Dec 24, 2026 · 10 min read**

### [Serving Loyal-6GB (27B Ternary GGUF) at 39.1 ms/tok on Apple M4 Pro: Bit-Trick TQ2_0, MMA Prefill, and Fused Hadamard Kernels](2026-12-24-loyal-6gb-gguf-ternary-roofline.md)

Implementing single-file GGUF v3 loading, embedded BPE tokenization, Gated
DeltaNet V-head un-tiling, and `explicit-post` Walsh-Hadamard transforms for
`LoyalAI/loyal-6gb`, why base-3 `TQ1_0` stalls at 45–130 GB/s, and how
lossless GPU-unpacked `TQ2_0` FP16 bit-trick kernels (195–201 GB/s), four-regime
MMA dispatch (4.88 TFLOPS prefill), and a 228.8 GB/s `Q3_K` output head took
c=1 decode from 131.04 ms/tok (7.63 tok/s) to 39.08 ms/tok (25.59 tok/s)
end-to-end over HTTP/SSE.

---

**Dec 25, 2026 · 10 min read**

### [How to Profile Any MLX Model on Apple Silicon: A Step-by-Step Field Guide for LLMs, STT, and TTS](2026-12-25-how-to-profile-llm-stt-tts-on-apple-silicon.md)

The five-step profiling funnel we use before touching any model or kernel code:
checking for GPU contention, measuring silicon bandwidth and TFLOPS ceilings,
inventorying checkpoint weights, zooming from end-to-end to stages to individual
ops across LLMs, Whisper STT, and Supertonic 3 TTS, and validating changes with
interleaved A/B runs and parity checks.

---

**Dec 25, 2026 · 8 min read**

### [Accelerating Supertonic 3 Text-to-Speech on Apple M4 Pro: Fused Metal Kernels, Ragged Multi-Chunk Batching, FP16, and Fast Opus](2026-12-25-supertonic-3-tts-metal-kernels-batching.md)

Why a 4,096-character Supertonic 3 request took 6.72 s end-to-end (`4.22 s` MLX + `2.50 s` Opus), why `bfloat16`, `gelu_fast_approx`, and `INT8` MLPs were rejected, and how fused Metal `edge_dwconv_layernorm` and `split_rope` kernels, length-sorted ragged multi-chunk batching, FP16 compute with FP32 reductions, and Opus `-compression_level 0` cut total latency by `1.83×`–`2.36×` (`105×`–`140×` real-time ML) while halving resident weights from `397.6 MB` to `207.6 MB`.

---

**Dec 25, 2026 · 6 min read**

### [Serving Neutrino-2 on Apple M4 Pro: Smaller Tables, Split Routing, and Two Optimizations That Changed the Output](2026-12-25-neutrino-2-tiled-trellis-kernels.md)

Why a 4.84 GB trellis-coded MoE first decoded slower than a larger pack, how an
8 KB codebook, routing split over GPU cores, and a fused low-rank correction cut
decode from 32.39 to 27.12 ms per token, why a faster kernel was rejected after
it changed greedy outputs, and how lone prompts borrow the idle part of a
prefill step.

---

**Dec 25, 2026 · 4 min read**

### [Drafting for Neutrino-2 with Its Own Head: Recovering the Graph and Knowing When to Stop](2026-12-25-neutrino-2-draft-head.md)

Neutrino-2's draft head is published without its graph. How prediction loss on
recorded states recovered it, and why drafting three tokens at a time took decode
to 22.42 ms per token, against 23.49 ms with a third-party drafter and 26.68 ms
without one.

---

**Dec 26, 2026 · 9 min read**

### [Four-Bit Full-Context KV Cache for Neutrino-2: Breaking the 2-Byte Load Wall, Settling 60K Recall, and Comparing to Fermion-KV](2026-12-26-four-bit-kv-cache-long-context-neutrino-2.md)

Why shrinking Neutrino-2's 8 full-context visits from 32 to 9 KiB per token
first stalled at 91–97 GB/s (2-byte scalar value loads), how a hybrid
single-buffer page layout with 128-bit `uint4` value loads and zero-copy MLX
buffer donation cut 58K-token decode TPOT from 37.74 ms to 32.84 ms (-13.0%) and
active KV memory from 1,979 MiB to 672 MiB (-66.1%), how four-seed forced recall
settled the 60K retrieval question (40/40 at 0.0001–0.0010 nats), and how the
result compares to Fermion-KV.

---

**Dec 26, 2026 · 4 min read**

### [Embeddings and Reranking on a Mac: Removing Padding, Repeated Prompts, and Hidden Waits](2026-12-26-packed-embeddings-and-reranking.md)

Why the matrix products of a small embedder were already at the GPU's limit, and
how computing less took 64 code chunks from 23.8 to 6.9 seconds, a search query
from 69 to 14.7 ms, and reranking 64 passages from 7.9 to 4.5 seconds.

---

**Dec 27, 2026 · 11 min read**

### [Closing the Gap to Fermion-KV: RHT-128 3-Bit & 4-Bit KV, Non-Blocked INT8 Windows, and the M4 Pro Prefill Roofline](2026-12-27-neutrino-2-rht-3bit-kv-and-prefill-roofline.md)

Measuring the M4 Pro's 5.88 TFLOP/s GEMM and 4.88 TFLOP/s SDPA ceilings to prove
why dense prefill cannot match an M5's 1.85× KV speedup, shrinking Neutrino-2's
131K active KV from 1.378 GB to 1.194 GB (RHT-128 4-bit + INT8 window) and
0.925 GB (RHT-128 3-bit Lloyd-Max + INT8 window) with 40/40 60K forced recall,
fixing a 1.2 ms/tok sequential INT8 attention regression, bounding windowed-pool
reservation by `max_active_requests`, adding a live host-contention guard to
`mlx-air bench`, and cutting official 58K prefill TTFT from 182.9 s to 158.9 s
(-13.2%, CV 0.07%) while slashing 58K active KV from 1,979 MiB to 551 MiB (-72.2%).

---

**Dec 27, 2026 · 9 min read**

### [Native Vision-Language & Document OCR on Apple Silicon: PIL-Exact Metal Resize, Bit-Exact Vision RoPE, Batched DeepEncoder V2, and Multimodal Prefix Caching](2026-12-27-native-vlm-ocr-metal-navit-and-multimodal-prefix-caching.md)

Why a 1440×900 Qwen3-VL screenshot took 3,310 ms to first token, a 1024×1448
DeepSeek-OCR-2 PDF page took 2,142 ms, and even warm multi-turn cache hits paid
87 ms; building a zero-pixel-error fixed-point Metal bicubic resizer (6.6×–12.2×
faster), fixing Metal `-ffast-math` RoPE drift, batching DeepEncoder V2 crops,
making preprocessing lazy behind collision-free negative radix keys and a
bounded `VisionFeatureCache`, rejecting three kernels that lost to Steel or
drifted by 1 ULP, and cutting DeepSeek-OCR-2 E2E latency to 1,852 ms (-13.5%)
and warm Qwen3-VL TTFT to 67.3 ms (-22.7%, 46.7× faster than cold).

---

**Dec 27, 2026 · 9 min read**

### [FlashMLA on Apple Silicon: Weight Absorption, a Latent KV Pool, and a Pool Copied on Every Step](2026-12-27-flashmla-on-apple-silicon-weight-absorption-and-latent-kv.md)

Why DeepSeek-Coder-V2-Lite took 30.1 ms per token at 16K context while its KV
pool filled a 24 GB Mac; storing the model's compressed vectors instead of
16 heads of keys and values (10.67× less memory per token); one Metal kernel that
reads each page once for all heads; finding that the first correct version copied
its 5.2 GiB pool on every step; and a Flash MLA prefill kernel (`d_qk=192, d_v=128`)
with 4,096-token sliced FP16 expansion that removed MLX's unfused score-matrix
spike. Time per output token at 16K fell to 15.3–15.8 ms (-48%), 16K TTFT fell
from 33.1 s to 28.3 s (-14%), 4 × 8K throughput rose from 22.7 to 27.2 tokens/s
(+20%), and all trials passed under the default 20% free-memory guard.

---

**Dec 27, 2026 · 9 min read**

### [Block-Diffusion LLMs on Apple Silicon: Caching a Block That Keeps Changing](2026-12-27-block-diffusion-llms-on-apple-silicon-llada2-metal.md)

LLaDA2.1-mini writes 32 tokens at a time but ran the whole sequence through the
model on every pass, about 135 ms each. Pages that the active block overwrites in
place, a Metal kernel that reads each distinct expert once instead of once per
token, and a pass queued before the last one is read brought that to about 31 ms.
Also why tokens per second misleads for a model whose text changes with batch
shape.

---

**Dec 27, 2026 · 9 min read**

### [Drawing Images on a Mac: Where 26 Seconds and 12.7 GiB Go](2026-12-27-accelerating-flux2-klein-and-zimage-on-apple-silicon-metal.md)

FLUX.2-klein's weights take 3.75 GiB, but a 1024×1024 image needed 12.7 GiB. The
extra memory was the Winograd copy inside the decoder's convolutions; running them
in bands of rows cut the peak to 5.5 GiB without changing quality. Also why the
transformer has little speed left to gain, why parity has to be judged in
`float32`, and the numbers behind rejecting tiling and 8-bit attention.

---

**Jan 2, 2027 · 9 min read**

### [Accelerating JEPA World Models on Apple Silicon: Zero-Decode Wire Paths, Fused 3D-RoPE Metal Kernels, and Frame-Causal KV Caching](2027-01-02-accelerating-jepa-world-models-on-apple-silicon-metal.md)

Why a 4-frame V-JEPA 2.1 encode took 1,692 ms when Metal only needed 165 ms,
and why horizon-2 CEM planning on V-JEPA 2-AC took 13.67 seconds; how
zero-decode base64 passthrough, dropping an unused target encoder pass, a fused
`vjepa_rope_qkv.metal` kernel, frame-causal KV caching with shared step-0
precompute, `mx.fast.layer_norm`, and a bounded LRU frame cache cut end-to-end
latencies by 1.72× to 3.65× and pushed `VjepaACPredictor` to 98.2% of M4 Pro
FP16 peak, plus the numbers behind rejecting `mx.compile`, `gelu_approx`,
`mx.async_eval`, and `microbatch=32`.

---

## Reading paths

- **New to LLM inference:** 2, 5, 3, 6, 8, 11, 18.
- **Apple Silicon and MLX specifics:** 3, 4, 6, 9, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29.
- **Running or operating MLX Air:** 1, 10, 11, 18, 23, 24, 25, 26, 27, 28, 29.

## Writing a post

Posts live in this directory as `YYYY-MM-DD-slug.md` with front matter
(`layout`, `title`, `author`, `date`, `tags`, `excerpt`). Every performance
number must come from a `mlx-air bench run` result that is checked in or
linked, stated as an absolute value with its unit and direction (see
[Measuring Inference Honestly](2026-11-22-measuring-inference-honestly.md)).
