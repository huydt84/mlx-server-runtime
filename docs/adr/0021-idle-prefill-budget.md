# 0021. Prompts share the full prefill step while nothing decodes

- Status: Accepted
- Date: 2026-12-25

## Context

A prefill chunk delays every decoding request for its whole duration, so prompts
are read in chunks of `text_prefill_chunk_size` tokens, 256 by default. Mixture
of experts weights that are decoded while they multiply pay for that: each
expert is decoded once per step, and a 256-token step gives an expert only about
16 tokens to spread the cost over.

The activation reserve is sized for a full step of `text_prompt_concurrency`
prompts, 4 x 256 tokens by default. A lone prompt used a quarter of it.

## Decision

- **While no request decodes, the selected prompts split the full step**
  (`NativeContinuousScheduler._select_prefill`, `idle_prefill_tokens`). One
  prompt reads 1,024 tokens per step, two read 512 each, four read 256. While a
  request decodes, chunks keep their configured size.
- **Families opt in** through `ArchitectureSpec.shares_idle_prefill`. Only
  Inkling-2-Mini and Neutrino-2 do, because only they were measured.
- **No new setting.** The step size and prompt concurrency already bound the
  step, and the reserve already covers it.

## Consequences

- Pauses of streams that are already decoding do not change. The longest was
  0.80 s with and without the change while a 2,048-token prompt was read.
- A request that arrives while a lone prompt is read waits for the current
  chunk: up to about 2.4 s instead of 0.7 s for Neutrino-2 on an M4 Pro.
- The windowed KV pool keeps room for the largest append, so one long request
  holds up to 48 more pages (120 MiB), and the smallest usable KV budget grows
  by the same amount.
- Chunk boundaries change rounding, so greedy text can differ from earlier
  versions on prompts longer than one chunk. Mean negative log-likelihood over
  three 1,024-token texts stayed within 0.003 nats for chunks of 128 to 1,024
  tokens on both families. A given prompt can also be chunked differently
  depending on what else is running.
