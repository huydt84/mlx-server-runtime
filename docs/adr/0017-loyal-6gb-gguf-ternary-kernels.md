# 0017. GGUF Qwen3.5/3.8 Ternary Hadamard Support and Lossless TQ2_0 Metal Kernels

- Status: Accepted
- Date: 2026-12-24

## Context

`LoyalAI/loyal-6gb` distributes a 26.90B-parameter Qwen3.8-27B checkpoint (GGUF
architecture `qwen35`, 48 Gated DeltaNet layers and 16 full-attention layers)
as a single 6.16 GB `.gguf` file with no `config.json` or Hugging Face
tokenizer files. Its 400 decoder linear weights use GGML `TQ1_0` (5 trits per
byte, 54 bytes per 256 weights = 1.6875 bpw) folded under a block-1024 Walsh-
Hadamard rotation with `prism.hadamard.sign_mode = "explicit-post"`
(`W_f = W * H * D`, requiring `D * (H * x)` on activations) and
`prism.hadamard.gdn_v_grouped = true`; its output head uses `Q3_K` (546 MB)
and its token embedding table uses `Q2_K` (417 MB).

Serving `TQ1_0` directly with a scalar base-3 Metal kernel hits only 26–45 GB/s
on an Apple M4 Pro (208.4 GB/s measured copy bandwidth), and running one-token
matvec per prefill token yields 8.6 tok/s prefill and 7.63 tok/s c=1 decode.
Even with a threadgroup `half4` LUT and contiguous planes, base-3 unpacking
tops out around 130 GB/s (`0.289 ms` on a fused `34816x5120` projection) due to
threadgroup LUT contention, while Apple's built-in 2-bit `mx.quantized_matmul`
requires 2.25 bpw (`+1.71 GB`) and achieves `0.323 ms` (`155.1 GB/s`) at `M=1`.

## Decision

1. **Direct GGUF v3 loading and embedded tokenizer:** `native-mlx` detects
   single-file GGUF checkpoints (direct `.gguf` path or directory containing
   one `.gguf` and no `config.json`), synthesizes a `Qwen3_5ForConditionalGeneration`
   config (dropping `nextn_predict_layers`), and constructs an `mlx_lm`-compatible
   `TokenizerWrapper` (with `BPEStreamingDetokenizer` and `qwen3_coder` tool
   parser) directly from GGUF `tokenizer.ggml.*` metadata and
   `tokenizer.chat_template`.
2. **Load-time GDN V-head un-tiling and `ssm_a` conversion:** `llama.cpp`'s
   Qwen3.5 GGUF converter reorders Gated DeltaNet V heads from grouped
   `(nk, rep, hd)` to tiled `(rep, nk, hd)` on every GDN tensor except
   Hadamard-folded `ssm_out.weight` (`gdn_v_grouped = true`). The loader
   un-tiles `attn_qkv` V rows, `attn_gate` rows, `ssm_alpha`, `ssm_beta`,
   `ssm_a`, `ssm_dt.bias`, and `ssm_conv1d` V channels once at load time and
   converts `ssm_a = -exp(A_log)` into `A_log = log(-ssm_a)` so
   `mlx_lm.models.gated_delta.gated_delta_update` runs with zero runtime
   permutation.
3. **Lossless GPU unpack from `TQ1_0` to bit-interleaved `TQ2_0` (2.0625 bpw):**
   At load time, a Metal kernel reads raw 54-byte `TQ1_0` blocks directly on
   GPU and unpacks each 256-weight block losslessly into 16 `uint32` words plus
   one `float16` scale (66 bytes/block, `+1.14 GB` over `TQ1_0`). Each `uint32`
   places 8 even trits in bits `0..15` and 8 odd trits in bits `16..31`, so
   `((v >> 2k) & 0x00030003u) | 0x64006400u` reinterpreted as `half2` minus
   `1025.0h` decodes 2 consecutive trits in pure FP16 ALU with zero LUTs and
   zero `int -> half` casts.
4. **Four-regime `TQ2_0` kernel dispatch:**
   - `M == 1`: register-cached `half2` matvec (`195–201 GB/s`, 93.7–96.6% of
     measured M4 Pro copy bandwidth).
   - `2 <= M <= 4`: streaming low-register multi-token matvec (eliminating the
     `xv[TOKENS][32]` register spill that caused `c=4` to stall at `270 ms/step`).
   - `5 <= M <= 8`: `8x64` `simdgroup_matrix` MMA GEMM (`3.65 TFLOPS` at `M=8`).
   - `M > 8`: `32x32` `simdgroup_matrix` MMA prefill GEMM (`4.88 TFLOPS`, 80.8%
     of measured M4 Pro FP16 GEMM peak).
5. **Pre-decoded `Q3_K` `lm_head` and `Q2_K` embeddings:** `output.weight`
   pre-decodes its 16 6-bit scales per 256-element block into `float16`
   (`+89 MB`, `635.7 MB` total) and uses the same `0x64006400u` `half2`
   bit-trick (`- 1028.0h`), reaching `228.8 GB/s` (`2.78 ms` vs `10.83 ms`
   baseline). `token_embd.weight` stays in compact `Q2_K` (`417 MB`).
6. **`float16` activations/KV, fused projection banks, and fused FWHT-1024:**
   Norms and conv1d weights are cast to `float16` (verified `48/48` greedy
   token parity and `<= 4.4e-3` max logit diff vs `float32` on real prompts,
   halving KV cache memory). Parallel projections sharing an input width are
   concatenated at load time (`in_proj_qkvz`, `in_proj_ab`, `qkv_proj`,
   `gate_up_proj`), reducing decoder ternary launches from `400` to `256`, and
   every block-1024 `explicit-post` Walsh-Hadamard transform is fused into its
   producer (`RMSNorm`, `SwiGLU`, `sigmoid` gate, or `RMSNorm128 * SiLU`).

## Consequences

- Weight residency on Apple Silicon rises from `5.73 GiB` (raw `TQ1_0`) to
  `6.87 GiB` (`+1.14 GiB` for lossless `TQ2_0` + pre-decoded `Q3_K` scales),
  which still fits comfortably within a 24 GiB Mac's `17.76 GiB` working set
  and default `--memory-utilization 0.5` (`8.88 GiB` budget).
- Cold load time increases from `~5 s` to `~13 s` due to GPU unpacking and
  bank concatenation. If tighter RAM ceilings (<16 GiB hosts) or faster cold
  starts become a priority, a direct `TQ1_0` mode can be exposed as a config
  switch without changing the GGUF loader or model graph.
- Only single-file GGUF v2/v3 `qwen35` checkpoints with `gpt2` BPE tokenizers
  are supported; other GGUF architectures fail cleanly at startup with
  `INVALID_MODEL_CONFIG`.

## Code

- `python/mlx_worker/native_mlx/gguf.py` — `find_gguf_file`, `read_gguf_header`, `gguf_to_raw_config`, `load_gguf_tokenizer`
- `python/mlx_worker/native_mlx/kernels/ggml_quants.metal` — `ggml_tq1_0_raw_to_tq2_0`, `ggml_tq2_0_matvec`, `ggml_tq2_0_matvec_multi`, `ggml_tq2_0_mma_m8`, `ggml_tq2_0_mma`, `ggml_q3_k_matvec_fast`, `ggml_q2_k_embed_lookup`, `ggml_rmsnorm_fwht1024_post_signs`, `ggml_swiglu_fwht1024_post_signs`, `ggml_sigmoid_gate_fwht1024_post_signs`, `ggml_rmsnorm128_silu_fwht1024_post_signs`
- `python/mlx_worker/native_mlx/ggml_quants.py` — `unpack_tq1_0_to_tq2_0`, `tq2_0_matmul`, `split_q3_k_bytes`, `q3_k_matmul`, `q2_k_embed`, `GgmlTq2Linear`, `GgmlQ3KLinear`, `GgmlQ2KEmbedding`
- `python/mlx_worker/native_mlx/models/qwen3_5_gguf.py` — `load_gguf_weight_index`, `build_gguf_mapping_plan`, `load_gguf_qwen3_5_weights`, `install_gguf_modules`
- `python/mlx_worker/native_mlx/models/qwen3_5.py` — `load_qwen3_5_weight_index`, `load_qwen3_5_weights`, `Qwen3_5ForCausalLM`
- `python/mlx_worker/native_mlx/bootstrap.py` — `detect_native_architecture`, `_load_tokenizer`, `resolve_model_path`
- `python/mlx_worker/native_mlx/registry.py` — `Qwen3_5ForConditionalGeneration`
