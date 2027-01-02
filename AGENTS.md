# AGENTS.md

## Repository Layout

- `rust/crates/gateway`, `rust/crates/protocol` — Rust control plane, `mlx-air` CLI, and IPC protocol
- `python/mlx_worker` — Python MLX inference worker and native model implementations
- `python/mlx_benchmark` — Benchmark runner, comparison CLI, and profiler (stdlib-only top-level imports)
- `scripts/` — Local checks (`check.sh`), comment ratchet (`check_comments.py`), release tooling (`release_tool.py`), tested-code lookup for CI and releases (`ci_evidence.py`), dev benchmarking (`dev-bench.sh`)
- `mlx-host-validation/scripts/` — Apple Silicon integration tests
- `docs/` — Diátaxis documentation, ADRs (`docs/adr/`), and optimization blog (`docs/blog/`)

## Required Checks

Run `scripts/check.sh` (mirrors `.github/workflows/validate.yml`) before finishing
code changes; use `scripts/check.sh --fast` during iteration or via
`.githooks/pre-commit`. Use the repository toolchain (`cargo`, `uv`, `ruff`,
`pytest`) exactly; if a tool or `.venv` is broken, fix it or stop and report
the exact error.

Code comments are banned (`docs/adr/0001-ban-code-comments.md`). Rust doc
comments, Python docstrings, shell script leading header blocks, and tool
directives (`// SAFETY:`, `# noqa`, `# shellcheck`) are allowed. Keep
`python3 scripts/check_comments.py` green and never raise
`scripts/comment-baseline.json` without explicit user approval.

## Navigation Pointers

- **Releasing or bumping versions**: read `docs/how-to/release.md`. Release
  Please owns version bumps, lockfiles, `CHANGELOG.md`, tags, and GitHub
  Releases; never hand-bump versions or push release tags on `main`.
- **Adding a model architecture or modality**: read `CONTRIBUTING.md`. Support
  includes deterministic tests, host validation, a `benchmarks/config/default.toml`
  workload, and roofline hill-climbing (`inference-optimisation` skill).
- **Benchmarking and comparing two runs**: read `docs/how-to/run-benchmarks.md`.
  Use `scripts/dev-bench.sh` from a source checkout (builds release gateway) and
  `mlx-air bench compare` for latency/throughput deltas and parity checks. Do
  not add pytest tests for benchmark workloads or `benchmarks/config/default.toml`.
- **Performance optimizations**: follow `.agents/skills/optimization-blog/SKILL.md`
  and update `docs/blog/` plus `docs/blog/README.md` with `mlx-air bench run`
  results under `benchmarks/results/`.
- **Host-only Apple Silicon scripts**: follow `mlx-host-validation/README.md`.
- **Code review and judgment standards**: read `CODING_STANDARDS.md`.

## Git & Operational Boundaries

- Commit each validated unit of work atomically using conventional prefixes
  (`feat:`, `fix:`, `perf:`, `refactor:`, `test:`, `docs:`, `chore:`), staging
  only files for that unit and omitting plan/phase labels.
- Never push to a remote, amend commits, or rewrite history unless asked.
- After a push, query the CI run it started and report that run's state; a
  workflow file GitHub cannot parse fails within seconds.
- When merging a branch into `main`: use `git merge --ff-only <branch>` when
  possible, otherwise `git merge --squash <branch>` tested first in a temporary
  worktree (`git worktree add --detach <dir> main`, never `git archive` because
  `scripts/check_comments.py` uses `git ls-files`). Avoid `--no-ff` merge commits.
- Never read, print, or modify secrets unless explicitly asked and safe.

## Local Tooling Notes

- Refresh `Cargo.lock` offline with `cargo check --workspace --offline`, never
  `cargo metadata --offline` (which fails on uncached Windows crates).
- Query GitHub Actions with `gh run view <id> --json status,conclusion,jobs`
  rather than streaming `gh run watch` / `gh pr checks --watch` screen refreshes.
- Offload large upstream repo surveys and cross-conversation transcript reads to
  `research` subagents to keep main context compact.
