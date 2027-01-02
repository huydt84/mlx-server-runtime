# Changelog

All notable changes to MLX Server Runtime and the `mlx-air` distribution are
recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/).

## [0.9.0] - 2027-01-02

### Added

- Native Apple Silicon MLX serving support for Yann LeCun's JEPA world models
  (V-JEPA 2, V-JEPA 2-AC, and V-JEPA 2.1, including `mlx-community/V-JEPA2-AC-vitg`,
  `mnmly/vjepa2.1-vit-large-384`, `apiantonio/vjepa2.1-vit-base-384`, and
  official `facebook/vjepa2-*` checkpoints) as standalone `world-model`
  instances exposing `POST /v1/world/encode`, `POST /v1/world/predict`, and
  `POST /v1/world/plan` (in-worker microbatched CEM/MPC planning).
- Declarative `world_model` benchmark suite in `benchmarks/config/default.toml`
  and repeatable host-validation script `mlx-host-validation/scripts/native_world_model.sh`.

### Performance

- Zero-decode base64 latent passthrough and typed JSON response rendering in
  the Rust gateway, worker-side finiteness validation, skipping unused
  full-encoder passes in V-JEPA 2.1 masked prediction, fused Metal 3D-RoPE/QKV
  kernel (`vjepa_rope_qkv.metal`), frame-causal predictor KV caching
  (`VjepaACKVCache`) with shared step-0 precompute, `mx.fast.layer_norm`, and a
  bounded LRU `FrameLatentCache` cleared on `BenchmarkResetRequest` — cutting
  `world_model` end-to-end latencies by 1.72× to 3.65× and pushing
  `VjepaACPredictor` to 98.2% of M4 Pro FP16 peak.

## [0.8.2](https://github.com/huydt84/mlx-server-runtime/compare/v0.8.1...v0.8.2) (2027-01-02)


### Miscellaneous Chores

* release 0.8.2 ([37f770b](https://github.com/huydt84/mlx-server-runtime/commit/37f770ba298495ecc31470095e41b26cecfce05a))

## [0.8.1] - 2027-01-02

### Fixed

- Replaced `chunks_exact(4)` with `as_chunks::<4>()` in `decode_vector`
  (`rust/crates/gateway/src/embeddings.rs`) so Rust clippy checks pass under
  `-D warnings` during release builds.
- Disabled Nagle's algorithm (`disable_nagle_algorithm = True`) in the fake
  benchmark gateway test fixture so delegated benchmark statistics tests do not
  shift decode delay into prefill timing on delayed ACKs.

## [0.8.0] - 2026-12-28

### Added

- `native-mlx` serves native vision-language and document OCR models directly as
  `--model` on `/v1/chat/completions`, including Qwen3-VL (`Qwen3VLForConditionalGeneration`)
  and DeepSeek-OCR-2 (`DeepseekOCR2ForCausalLM`), with inline data-URI image
  bounds, opt-in local image paths, PIL-exact Metal bicubic resize, packed vision
  attention, fused 2D/3D vision RoPE, batched DeepEncoder V2 crops, and a bounded
  `VisionFeatureCache` with collision-free multimodal radix prefix keys.
- `native-mlx` serves DeepSeek-V2 and DeepSeek-V3 Multi-Head Latent Attention
  (MLA) checkpoints (`DeepseekV2ForCausalLM`, `DeepseekV3ForCausalLM`), storing
  576-wide compressed latent KV pages (10.67× smaller per token than expanded
  keys/values) with load-time FP16 `W_UK`/`W_UV` weight absorption, a shared-latent
  Metal paged decode kernel (`paged_mla_decode.metal`), and a Flash MLA prefill
  Metal kernel (`flash_mla_prefill.metal`) with 4,096-token sliced FP16 expansion.
  The `mla` benchmark suite covers it.
- `native-mlx` serves the block-diffusion model LLaDA2.1-mini, such as
  `mlx-air serve --model mlx-community/LLaDA2.1-mini-4bit`. It denoises 32 tokens
  at a time against in-place active-block KV pages with paged block attention
  (`block_diffusion_attention.metal`), grouped expert reads (`grouped_experts.metal`),
  and streams each block when it is final.
  `MLX_RUNTIME_DIFFUSION_MODE=speed|quality` selects the published thresholds. The
  `block_diffusion` benchmark suite covers it.
- `POST /v1/images/generations` and `POST /v1/images/edits` (OpenAI-compatible) on
  instances that serve FLUX.2-klein-4B or Z-Image-Turbo in mflux format, such as
  `mlx-air serve --model mflux-community/flux2-klein-4b-mflux-q4`. Z-Image-Turbo
  generates images but does not edit them. The `image_generation` benchmark suite
  covers both.
- `POST /v1/embeddings` (OpenAI-compatible) and `POST /v1/rerank` (Cohere- and
  Jina-compatible) on instances that serve a Qwen3 embedder or reranker, such as
  `mlx-air serve --model mlx-community/Qwen3-Embedding-0.6B-bf16`. The `retrieval`
  benchmark suite covers both.
- `mlx-air bench run --resume` continues a failed or interrupted run in its output
  directory and measures only the missing trials.
- `mlx-air bench run` monitors host CPU load, free memory, active swap I/O, and
  macOS thermal throttling before, during (live 2 s polling), and after each
  warmup and trial; on contention it stops immediately, preserves all prior
  clean trials in `results.json`, and prints the exact `--resume` command
  (`--no-host-guard` or `MLX_AIR_BENCH_HOST_GUARD=0` disables the check).
- `MLX_RUNTIME_NATIVE_KV_BITS=4` and `MLX_RUNTIME_NATIVE_KV_BITS=3` store the
  full-context keys and values of Inkling-2-Mini and Neutrino-2 using zero-memory
  RHT-128 Walsh-Hadamard rotation (`8.25 KiB/token` uniform 4-bit or
  `6.25 KiB/token` Gaussian Lloyd-Max 3-bit with a 64-entry `half2` pair LUT)
  in a hybrid page layout (row-major keys, transposed values for 128-bit
  coalesced loads), paired with head-first INT8 sliding windows (`81.25 KiB/token`)
  dispatched through the non-blocked `relative_paged_attention` kernel. At
  131,072 tokens, active KV shrinks from 4.465 GB (FP16) to 1.194 GB (4-bit) and
  0.925 GB (3-bit), with 40/40 exact forced recall across four 60,236-token
  prompts for both formats. Both remain opt-in because they change outputs.
- The Rust gateway forwards `limits.max_active_requests` via
  `MLX_RUNTIME_MAX_ACTIVE_REQUESTS`, bounding `WindowedPagedKVCacheBackend`
  sliding-window pool reservation by configured concurrency rather than always
  reserving up to 16 full windows.
- Neutrino-2 prefill (`tokens > 8`) uses dual-stream 2-simdgroup `BM=64`
  `tiled_matmul` tiles with fused blocked low-rank corrections and split
  `MessageGates` projections, keeping short steps (`tokens <= 8`) bit-identical
  for speculative decoding. In `mlx-air bench run --suite long_context` on an
  M4 Pro (`benchmarks/results/long-context-rht-kv/`, max CV 2.02%), 4-bit
  58,081-token prefill TTFT dropped from 182.94 s to 158.88 s (-13.2%), 30K
  prefill TTFT dropped from 81.98 s to 71.88 s (-12.3%; 16-bit 84.95 s to
  71.73 s, -15.6%), and 58K active KV dropped from 1,979.0 MiB (16-bit) and
  671.6 MiB (prior 4-bit) to 550.8 MiB (-72.2% vs 16-bit) with decode TPOT at
  31.08 ms vs 32.70 ms (30K) and 33.87 ms vs 36.98 ms (60K).

### Changed

- New connections are accepted without a delay of up to 20 ms, and responses that
  are not streamed no longer wait up to 50 ms for the client-disconnect check.

### Fixed

- Preserved `bfloat16` MMA tiles in `grouped_experts.metal`,
  `block_diffusion_attention.metal`, and `paged_mla_decode.metal`, avoiding
  silent `float16` overflow above 65,504 on `bfloat16` checkpoints and cutting
  `bfloat16` block-attention overhead.
- Prevented `DiffusionExecutor` from queuing a wasted follow-up pass when
  `refinement_steps == 0` and cleared queued pass state on prefill, close, and
  benchmark reset.
- Guarded `TeaCache` against division by zero on all-zero signals and rejected
  unsupported `batch != 1` inputs in `group_statistics`.
- Capped `packed_matmul` pair-LUT launches to 8 simdgroups (256 threads) on
  pre-Apple9 GPUs (M1/M2) so threadgroup size stays within hardware limits.

## [0.7.0] - 2026-12-26

### Added

- `FermionResearch/Neutrino-2` on native-mlx: its Apple silicon container, tiled
  level and trellis weights, and speculative decoding with the Inkling-2-Mini
  drafter.
- `--drafter FermionResearch/Neutrino-2-Draft`: Fermion Research's draft head for
  Neutrino-2, chosen by the drafter repository's own format. On an M4 Pro it
  decodes in 22.42 ms per token, against 23.49 ms with the Inkling-2-Mini drafter
  and 26.68 ms without one, with identical single-stream outputs.
- Checkpoints without `tokenizer_config.json` load when they have a
  `chat_template.jinja` and an `eos_token_id` in `config.json`.
- Whisper Silero VAD long-audio chunking (`transcription_vad = "auto"` / `"off"`),
  batched multi-window decoding in `FastWhisperModel`, opt-in 8-bit/4-bit weight
  quantization (`transcription_quantization`), and the `transcription` benchmark
  suite in `mlx-air bench` (`audio_seconds_per_second` and WER reporting against
  a standalone Whisper instance).

### Changed

- Inkling-2 family routing runs as two launches spread over the GPU cores and
  keeps router weights in float16, with identical experts and weights.
- Neutrino-2 decodes in 27.12 ms per token instead of 32.39 ms on an M4 Pro, with
  identical single-stream outputs, through a smaller trellis table and a fused
  low-rank correction.
- While no request is decoding, Inkling-2-Mini and Neutrino-2 prompts share the
  full prefill step instead of reading one chunk each. Time to first token of a
  prompt of about 3,750 tokens fell from 9.66 to 8.58 s on Neutrino-2 and from
  8.01 to 7.41 s on the 5.4 GB Inkling-2-Mini pack (M4 Pro). Greedy text can
  differ from earlier versions on prompts longer than one chunk, a request
  arriving during such a step waits longer, and the smallest KV budget of these
  models grows by 120 MiB.
- Long-audio (~235 s) Whisper transcription with Silero VAD batched chunks cuts
  mean latency from 7,878.9 ms (29.88 audio s/s, 4.63% WER) to 5,188.0 ms
  (45.39 audio s/s, 2.59% WER, deterministic) on an M4 Pro.

### Fixed

- Whisper timestamp-rule masking runs before the forced-timestamp check,
  matching OpenAI Whisper and preventing all-`-inf` rows during temperature
  fallback sampling.

## [0.6.0] - 2026-12-25

### Added

- Standalone speech-to-text instances: `mlx-air serve --model <whisper>` loads
  only Whisper, reports it on `/ready`, and returns 404 on the chat endpoint.
- Text-to-speech: `mlx-air serve --model ambassadia/supertonic-3-mlx` serves
  `POST /v1/audio/speech` in 31 languages with ten voices, as OGG/Opus or WAV.
- `language` (ISO 639-1) and `duration` in the `json` transcription response.
- `type` in every JSON error body.
- Apple Silicon profiling how-to guide and field guide, plus Supertonic 3 TTS
  optimization blog post and ADRs (ADR-0018 and ADR-0019).

### Changed

- Accelerated Supertonic 3 text-to-speech with fused Metal
  `edge_dwconv_layernorm` and `split_rope` kernels, FP16 compute with FP32
  kernel reductions, static weight/voice/time precomputation, length-sorted
  ragged multi-chunk batching with bounded Vocoder sub-batching, and
  `libopus` `-compression_level 0`, cutting total latency by 1.83×–2.36× and
  halving resident weights from 397.6 MB to 207.6 MB.
- Audio endpoints of a chat instance without a transcription model return 404
  instead of 400. The error code is still `TRANSCRIPTION_NOT_CONFIGURED`.
- ogg and webm uploads are decoded in memory instead of through a temporary
  file.

### Fixed

- A corrupt WAV, MP3, or FLAC upload returns 400 instead of 500.
- A client that is still uploading when its request is rejected with 413
  receives the response instead of a connection reset.

## [0.5.0] - 2026-12-24

### Added

- Native single-file GGUF v3 serving for `LoyalAI/loyal-6gb` (Qwen3.8-27B
  hybrid Gated DeltaNet + full attention) with embedded BPE tokenization,
  `qwen3_coder` tool calling, load-time GDN V-head un-tiling, lossless GPU
  `TQ1_0`-to-`TQ2_0` unpacking, IEEE-754 FP16 bit-trick `TQ2_0` and `Q3_K`
  Metal kernels, four-regime MMA dispatch, and single-barrier fused `FWHT1024`
  kernels (`loyal_gguf` benchmark suite and `native_loyal_6gb.sh` host
  validation).
- Native `Qwen4-35B-A3B` (`Qwen4MoeForConditionalGeneration`) serving on
  24 GiB Apple Silicon with GIL-releasing parallel `os.pread` SSD Engram
  offloading, Metal working-set wiring, budget-aware MoE residency, overlapped
  GPU LRU expert caching, and compact QSA sparse attention.
- Dedicated `M=8` 4-bit MMA Metal kernel (`dspark.metal`), async overlap
  prefetch, and calibrated draft-length controller for Inkling-2 DSpark
  speculative decoding.
- Roofline optimization blog posts and ADRs (ADR-0015 to ADR-0017) for
  Inkling-2, Whisper, Qwen4-35B-A3B, and Loyal-6GB.

### Changed

- Accelerated Inkling-2-Mini packed prefill and decode with `32×16`
  half-precision MMA tiles, 16-simdgroup 13-bit `rtr1` pair LUTs, MMA
  Paley-72 rotations without prompt-length shader recompiles, and GQA-shared
  tiled FlashAttention for relative paged attention.
- Accelerated Whisper speech-to-text with single-pass 30 s encoder/cross-KV
  caching, static per-layer self-KV caches, GPU-resident `@mx.compile`
  timestamp rules, fused `half4` Metal GEMV/GELU kernels, and GPU Metal median
  filter and anti-diagonal DTW word alignment.

### Fixed

- Filtered non-finite Whisper segment values (`NaN`/`Infinity`) out of
  transcription JSON responses.

## [0.4.0] - 2026-11-26

### Added

- `scripts/check_comments.py`: a lint that bans code comments in tracked
  Rust, Metal, Python, and shell files, enforced as a per-file ratchet against
  `scripts/comment-baseline.json`. Release CI runs it.
- Architecture Decision Records in `docs/adr/` (ADR-0001 to ADR-0010), plus
  the 2026-11-22 comment audit ledger.
- `/delete-comment` agent skill in `.claude/skills/` and `.agents/skills/` for
  repeating the comment audit.
- This changelog.
- OpenAI-compatible Whisper audio transcription endpoints.
- OpenAI-compatible tool calling on `/v1/chat/completions` for text models
  (`docs/explanation/tool-calling.md`).
- Native kernel warmup at startup. Metal kernels moved to `.metal` files.

### Changed

- Removed all 374 banned comment lines found by the audit: 186 Tautology,
  6 Stale, and 12 Excuse lines were deleted, and 170 Decision Record lines
  moved into ADRs 0002–0009. Runtime behavior is unchanged. The silent-WAV
  warmup header now uses named constants instead of field comments.
- Applied the same audit to the 13 comment lines added by the `mlx-air
  profile` command: 4 Tautology lines deleted, 9 Decision Record lines moved
  into ADR-0010.
- Filed issues for the hacks that the deleted Excuse comments justified:
  [#4](https://github.com/huydt84/mlx-server-runtime/issues/4)–[#10](https://github.com/huydt84/mlx-server-runtime/issues/10).
- `AGENTS.md` and `CONTRIBUTING.md` document the comment ban and the ratchet
  check.
- Packed Inkling-2-Mini steps of more than eight tokens multiply decoded weight
  tiles with up to 32 tokens as SIMD-group matrix products, and no longer
  expand dense weight banks in device memory. The soft-gated rotation computes
  each gated value once. Steps of at most eight tokens are unchanged.
- `packed_prefill` benchmark suite for long-prompt prefill on the 5.4 GB pack.

### Fixed

- Paged decode binds the KV dtype separately from the query dtype.
- The native pipeline profiler flushes incrementally.

## [0.3.0] - 2026-11-18

### Added

- Qwen3.5 architecture support.
- Command-line options for every host-validation script.

### Changed

- `native-mlx` is the default backend.
- Short-context decode closes the gap to `mlx_lm`.

### Fixed

- LFM2-MoE uses sigmoid expert routing.

## [0.2.0] - 2026-11-17

### Added

- `mlx-air` command interface: managed runtime, foreground serving, managed
  launchd instances, and isolated benchmark delegation.
- Declarative, bounded, cache-state benchmark execution with statistical
  reporting, calibration, and isolated profiling diagnostics.
- Automated distribution with a direct installer (replacing the Homebrew tap).

### Changed

- Overlap is the default native execution mode. Prefill overlaps decode, and
  consecutive decode steps are pipelined.
- Decode attention reads straight from KV pages, and logits are computed only
  for each row's sampled token.
- Python 3.12 or 3.13 is required.

### Fixed

- Gateway reads requests on a blocking socket.
- Paged KV is written into the page pool in place, and the MLX buffer cache is
  bounded.
- Decode rows are never padded to a prefill chunk.

[0.8.1]: https://github.com/huydt84/mlx-server-runtime/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/huydt84/mlx-server-runtime/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/huydt84/mlx-server-runtime/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/huydt84/mlx-server-runtime/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/huydt84/mlx-server-runtime/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/huydt84/mlx-server-runtime/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/huydt84/mlx-server-runtime/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/huydt84/mlx-server-runtime/releases/tag/v0.2.0
