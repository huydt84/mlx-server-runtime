# 0022. Graph and serving of the Neutrino-2 draft head

- Status: Accepted
- Date: 2026-12-25

## Context

`FermionResearch/Neutrino-2-Draft` is a 131 MiB speculative decoding head for
Neutrino-2. It publishes three containers and no description of the graph. The
header of the Apple silicon container names the tensors, their shapes, the taps,
and the attention windows, but not how the tensors are combined.

The matrix layout was settled by comparing containers. The v3 Mac file and the
server file hold the same weights; read as the 4-bit level tiles of
[ADR-0020](0020-neutrino-2-tiled-weights.md), every code and scale of the Mac
matrices checked equals the server file's.

The graph was settled by prediction. Hidden states and greedy tokens of eight
Neutrino-2 replies were recorded, and candidate graphs were scored by the mean
negative log-likelihood of the tokens Neutrino-2 chose (nats, lower is better).
Each row changes one choice:

| Graph | 1st token | 2nd | 3rd | 4th |
| --- | ---: | ---: | ---: | ---: |
| Chosen | 0.754 | 0.959 | 1.005 | 1.102 |
| Target state added at every step | 0.754 | 0.965 | 1.018 | 1.131 |
| Step bias only after the first step | 1.720 | 1.110 | 1.056 | 1.134 |
| Step bias only at the first step | 0.754 | 1.707 | 2.252 | 2.675 |
| Previous state not normalized | 0.754 | 4.060 | 4.890 | 5.296 |
| Softmax over the fusion weights | 0.831 | 1.039 | 1.111 | 1.165 |
| Fusion axes swapped | 1.019 | 1.169 | 1.251 | 1.319 |
| Positions one lower | 0.768 | 1.062 | 1.063 | 1.136 |

Rows other than "Chosen" keep the target state at every step. The chosen graph
predicted 73% of first tokens. Drafting eight tokens freely from it would keep
3.95 tokens per step, counting the target's own; the publisher reports 3.27 in
its live runs.

## Decision

- **The graph is `Neutrino2Drafter` in `models/neutrino2_drafter.py`.** Every
  proposed token enters as its target embedding plus `step_bias`, plus the gated
  target state at the first step or the head's gated previous state later.
- **Taps are visit outputs** (`visit_output` in `models/inkling2.py`). The head
  reads the state leaving each loop pass. The state entering the next visit is a
  different one, because each pass restarts from the loop's entry state.
- **The target's output rows score proposals** (`FrequentTokens`). The head's
  vocabulary is exactly the 4-bit and unpacked tiers of the target's output head,
  so `TiledBank.first_matrix` reuses those arrays. A head whose `vocab_ids` differ
  is rejected.
- **The stored confidence network is ignored.** Three of its inputs are unnamed.
  Over ordered choices of three from 17 candidate statistics, its best log loss
  for "this proposal is kept" was 0.322 on 700 proposals, against 0.268 for the
  proposed token's own probability, which `DraftLengthController` already uses.
- **Proposals are launched three at a time** (`launch_tokens`). The head needs
  about 1.4 ms per token. Over four prompts, mean TPOT was 19.30 ms when all
  seven were always computed, and 19.14, 18.36, and 17.73 ms with groups of one,
  two, and three. `StagedTokens` keeps proposed keys out of the committed
  buffers, so tokens that are not computed cost nothing.
- **At most seven tokens are proposed**, although the publisher allows sixteen.
  Longer steps leave the arithmetic that matches one-token steps exactly.
- **`load_drafter` chooses the drafter by the container's magic**, so the
  Inkling-2-Mini drafter keeps working for Neutrino-2.

## Consequences

- The graph is inferred. A wrong detail would lower acceptance but could not
  change output, because the target verifies every token.
- Another graph, layout, or format name in the header fails startup.
- The head's target hash names Neutrino-2's server file, so it cannot be checked
  against the Apple silicon container. Hidden size, taps, and vocabulary are.
