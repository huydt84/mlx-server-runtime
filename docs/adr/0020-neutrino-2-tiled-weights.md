# 0020. Tiled level and trellis weights for Neutrino-2

- Status: Accepted
- Date: 2026-12-25

## Context

`FermionResearch/Neutrino-2` is Inkling-2-Mini recompressed to 4.84 GB. Its graph
is the one `models/inkling2.py` already runs; its matrices are stored in new
encodings inside one container file, and the repository documents neither. The
layouts were derived from the published data by decoding matrices and comparing
them with the same matrices of the 12.8 GB LookAtMyQuant pack of the base model.

What the data shows:

- Codes are interleaved in tiles of 32 rows, one row per SIMD lane. That does
  not fit `PackedBank`, whose rows are contiguous and split between lanes.
- Attention and frequent-token matrices hold indices into the 8, 16 or 32-level
  Gaussian Lloyd-Max tables, with a scale per 128 columns (64 for 5-bit codes).
  Decoded 4-bit and 5-bit matrices correlate 0.984 to 0.993 with the reference.
- Experts and rare tokens hold tail-biting trellis streams: 576 columns are 144
  symbols of 4 to 8 bits, each symbol names four weights through a hashed 16-bit
  window. Correlation with the reference grows from 0.77 at 1 bit per weight to
  0.95 at 2 bits, for every bit count.
- Rotations are `(Q kron H)(signs * x)` with a stored orthogonal `Q`, one per
  layer and input, instead of one Hadamard sign vector per matrix.
- The query and output projections of looped layers add a rank-32 correction in
  the unrotated basis.

The trellis codebook is stored as int8 and its unit is not. Mean negative
log-likelihood over five 512-token texts was 1.426 nats with a divisor of 36 and
1.427 to 1.437 with 34, 35, 37 or 38 on either expert side; over three 768-token
texts a divisor of 32 gave 1.326 against 1.220 at 36.5. The output head and the
embedding were flat within 0.01 between 34 and 38.

## Decision

- **`models/neutrino2.py` reuses the Inkling-2 graph.** A `Weights` subclass
  builds the modules whose storage differs (`projections`, `output`,
  `expert_sides`, `embedding`, `head`); `Inkling2Layer` does not know which
  format it runs.
- **One SIMD group owns one 32-row tile** (`tiled_rows`, `tiled_rows_blocked` in
  `kernels/tiled_matmul.metal`). Lane `i` reads row `i`, so decoding needs no
  gather. Sharing a tile's columns between SIMD groups was 0.9 ms per token
  faster (26.1 against 27.0 ms), but adds partial sums in another order and so
  changed greedy outputs. It was rejected.
- **The trellis table has two sections** (`expand_book`). Short steps read the
  1024-row codebook and rotate in the shader, because its 8 KB cost less than a
  larger table that saves the rotation. Longer steps read 4096 rotated rows,
  where the saved instructions matter more.
- **Steps of at most eight tokens use per-row dot products**, whose arithmetic
  does not depend on the token count. Verified proposals therefore reproduce
  plain decoding exactly. The low-rank correction is added inside the same launch
  (`TiledCorrection`) with the summation order of `row_products`, so fusing it
  changes no output. Longer steps multiply decoded tiles as 8x8 blocks.
- **Trellis codebooks use the divisor 36** (`TILED_BOOK_SCALE`) for experts, the
  embedding, and the head.
- **`ArchitectureSpec.config_loader_name`** lets a family read its configuration
  from the checkpoint itself, because `config.json` names only the class.

## Consequences

- Neutrino-2 shares caching, scheduling, tool calling, and the DSpark drafter
  with Inkling-2-Mini.
- The codebook divisor is a measured value. A container that states one should
  replace the constant.
- Any other container revision fails at startup, because the loader checks the
  magic, the format name, and every record against the file.
