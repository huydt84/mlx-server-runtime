# Coding Standards (Review Reference)

Mechanical rules (formatting, lint, workflow syntax, comment ban, lockstep
release versions, stdlib-only `mlx_benchmark` imports) are enforced automatically by
`scripts/check.sh` and `.github/workflows/validate.yml`. This file lists
judgment standards applied during code review.

## Toolchain & Verification Honesty

- **Use the exact repository toolchain.** When a required command (`uv run
  pytest`, `cargo test --locked`, etc.) fails because of local environment drift
  (such as a moved `.venv`), diagnose and fix the environment rather than
  substituting a workaround command.
- **Verify external capabilities before proposing them.** Before offering a
  workflow input, CLI flag, or third-party action option in a design proposal,
  confirm it exists in the target's schema or source.
- **Report validation accurately.** State exact commands run, results, skipped
  checks and why, and any Apple Silicon host-only checks still required. Never
  mark a task complete when required validation failed or was replaced.

## Tests

- **Behavioral.** A test fails when behavior breaks and survives a refactor that
  preserves it. Run or parse the real artifact: a substring assertion on
  `ci.yml` stayed green while GitHub could not parse the file.
- **Source-reading tests are the exception.** Accept one only when it is the
  cheapest guard of a named contract, such as the stdlib-only import check in
  `python/tests/test_benchmark_compare.py`.
- **Off-the-shelf linters own config syntax.** Workflow files belong to
  `actionlint` in `scripts/check.sh`, not to pytest.

## Architecture & Runtime Boundaries

- **Non-blocking Rust serving path.** Gateway request-handling code must not
  introduce blocking I/O or lock stalls into async execution.
- **Model/registry seams.** Keep architecture-specific logic inside
  `python/mlx_worker/native_mlx/models/` or standalone modality workers; avoid
  architecture-name branches in the shared scheduler, executor, or cache path.
- **Public Python docstrings.** Write Google-style docstrings for public Python
  modules, classes, and functions.
- **Minimal dependencies.** Avoid adding third-party crates or Python packages
  when the standard library or an existing dependency suffices.
- **ADRs over code comments.** Non-obvious design choices belong in `docs/adr/`
  naming files and symbols (never line numbers); hacks require a fix or an issue.

## New Model / Modality Completion Bar

Before considering support for a new model architecture or modality complete:

1. Deterministic unit tests covering lifecycle, cancellation, timeout/error
   boundaries, protocol parsing, and configuration loading.
2. Numerical parity proof against a reference implementation (or float32
   reference when no PyTorch reference is available).
3. Repeatable host-validation script under `mlx-host-validation/scripts/`
   (following `mlx-host-validation/README.md`).
4. Declarative workload in `benchmarks/config/default.toml` plus baseline and
   roofline hill-climbing using the `inference-optimisation` skill and
   `scripts/dev-bench.sh` (release gateway binary).
5. Updated docs (`docs/reference/`, `docs/how-to/`, `CONTRIBUTING.md`) and an
   evidence-backed post in `docs/blog/` when optimizations land.

## Performance Evaluation Fairness

- Keep profiling disabled during timed workloads; collect diagnostics via
  `mlx-air bench diagnose` in separate processes.
- Keep suite, focus, and `benchmarks/config/default.toml` unchanged between
  baseline and candidate runs, and verify input/output parity with
  `mlx-air bench compare`.
- Judge each workload by its `primary_metric`; run `mlx-air bench calibrate`
  when run-to-run variation is unknown and never draw conclusions from unstable
  rows.
- Report absolute latency (lower is better) and absolute throughput (higher is
  better) with units before signed percentages, naming baseline, candidate,
  metric, unit, and direction. Keep correctness, latency, TTFT, TPOT,
  throughput, CPU overhead, graph profiles, and Metal idle gaps separate.

## Clarification Questions

When clarifying a plan, design, or conflicting document:

- Ask only about decisions the repository cannot answer.
- Name the exact command, file, process, interface, or ownership boundary, and
  state the concrete runtime or workflow consequence of each option.
- Define specialized terms before using them; keep each question to one
  decision with a recommended option and technical reason.
