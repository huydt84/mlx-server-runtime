# Handoff: 4-bit KV cache for Neutrino-2 / Inkling-2-Mini

State at 2026-12-26 21:22 JST. All runs are stopped and nothing is running.
Squashed onto `main` as one commit. Not pushed. The separate commits below remain
on the branch `feat/quantized-kv-cache`.

## Where it stands

The 4-bit cache works, saves memory and decodes long contexts faster. **One 60K
recall test went badly in 4-bit, and it is not known whether 4-bit caused it.**
It is off by default (`MLX_RUNTIME_NATIVE_KV_BITS=4` turns it on).

## Open problem: recall at 60K tokens

One 60,237-token prompt with ten hidden codes, greedy, 2,000 output tokens:

| | 16-bit | 4-bit |
| --- | ---: | ---: |
| Codes found | 9 of 10 | 1 of 10 |

- The 4-bit run looped on one document's header. The 16-bit run also started
  oddly (ten lines of "Name: code") and then recovered.
- At 32K, both formats found 9 of 10.
- This is one prompt per length. A loop can start from a small numerical
  difference, so it does not prove a defect.
- The earlier loss checks (4-bit 0.004 to 0.006 nats higher) used only
  2,048-token texts and could not show a long-context problem.
- `scripts/recall2.py` is written but has **never been run**. It scores the codes
  directly and then generates an answer, for three new prompts in both formats
  (`scripts/jobs3.json`, about 28 minutes).

## Benchmark (`mlx-air bench run --suite long_context`, M4 Pro)

Run 1 completed: 2 trials per row, resumed twice, no failed requests. Decode ms
per token, lower is better:

| Context | 16-bit trials | 4-bit trials | Variation, 16 / 4-bit |
| --- | --- | --- | --- |
| Short prompt | 29.6, 27.6 | 29.3, 28.6 | 4.95% / 1.69% |
| 30K | 36.6, 32.8 | 32.7, 31.2 | 7.76% / 3.37% |
| 60K | 45.9, 36.2 | 33.7, **126.9** | 16.6% / 82.1% |

Rows above 5% variation support no conclusion, so **there is no official speed
result for 30K or 60K**. The 126.9 ms trial produced the same tokens as the
33.7 ms one. Its cause is unknown.

Run 2 was stopped after 2 of 12 trials: 16-bit short prompt 29.2 ms, 16-bit 30K
32.6 ms.

Direct measurements outside the benchmark suite, 16-bit to 4-bit: 2K 31.3 to 31.3,
32K 35.9 to 34.3, 65K 40.7 to 37.5, 120K 50.3 to 43.5 ms. Prefill did not change.
Memory per token of context: 32 KiB to 9 KiB.

## Commits

| Commit | Content |
| --- | --- |
| `4af794a` | The 4-bit cache and its attention kernel |
| `e95ec3d` | `long_context` benchmark suite |
| `6eea7f7` | Separate host-validation limit for 4-bit (mean KL 0.03; 16-bit stays 0.01) |
| `4fdfa6d` | `mlx-air bench run --resume` |
| `83790ca` | ADR-0023, reference, changelog |

## Checks

- Passed on the squashed result: 1,244 Python tests, 292 Rust tests, clippy, ruff,
  comment check.
- Passed on real weights before the squash (host-only): Neutrino-2 at 4 and 16
  bits, and the 5.4 GB Inkling-2-Mini pack at 4 bits, both with speculative decoding.
- Not run: real-weight validation after the squash, and the 12.8 GB pack at 4 bits.

## Left to do

1. Settle the 60K recall question before recommending 4-bit or making it the
   default. Start with `scripts/recall2.py`.
2. Update the 60K warnings in `docs/reference/native-mlx-v2.md` ("Four-bit KV"),
   ADR-0023 and `CHANGELOG.md` with the outcome.
3. Get a stable benchmark, or state that there is none.
4. Write the blog post the repository requires for optimizations. Not started.
5. Delete this file and `handoff-4bit-kv/` when done.

## Files

- `handoff-4bit-kv/benchmark-run1`, `benchmark-run2-partial`: raw results.
- `handoff-4bit-kv/logs`: queue and recall logs. `samples.jsonl` has GPU, load and
  memory every 10 seconds; load and memory only from 21:01.
- `handoff-4bit-kv/scripts`: test and queue scripts. They contain absolute paths to
  `/private/tmp/claude-501/s/424900480811/scratchpad`, which a reboot can clear.
  Run 2 can only be resumed while that folder exists.
