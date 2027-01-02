# How to Release MLX Air

Release Please owns every release version bump, lockfile update, changelog
section, tag, and GitHub Release. Do not hand-bump package versions, edit
lockfiles for a release, or push manual `v*` tags on `main`.

## Ownership

Files managed by Release Please (configured in
[`release-please-config.json`](../../release-please-config.json) and
[`.release-please-manifest.json`](../../.release-please-manifest.json)):

- `Cargo.toml` (`[workspace.package].version`, inherited by both Rust crates)
- `Cargo.lock` (`mlx_runtime_gateway`, `mlx_runtime_protocol`)
- `python/pyproject.toml` and `python/uv.lock` (`mlx-worker`)
- `CHANGELOG.md`
- `.release-please-manifest.json`

`scripts/release_tool.py version --repo-root .` enforces that all of these
stay in lockstep on every CI and release run.

## Standard Release Flow

1. Land changes on `main` with conventional commits (`feat:`, `fix:`, `perf:`).
2. Trigger the Release Please workflow manually to open or update the rolling
   Release PR:

   ```bash
   gh workflow run release-please.yml --ref main
   ```

3. Wait for the `CI result` check on the Release PR to pass. It runs
   `.github/workflows/validate.yml` (Rust, three Python shards, and packaging
   on `macos-15`) and records which code passed.
4. Squash-merge the Release PR (`chore(main): release X.Y.Z`).
5. Merging the Release PR triggers `.github/workflows/release-please.yml` on
   `push: [main]`, which:
   - creates the draft GitHub Release and `vX.Y.Z` tag;
   - verifies that a successful `CI` run tested exactly this code;
   - runs `.github/workflows/package.yml` on Apple Silicon `macos-15`
     (packaging, clean install, `mlx-air doctor`) without repeating the tests;
   - generates SLSA build provenance attestation; and
   - uploads assets and publishes the release.

## How a Release Proves It Was Tested

`scripts/ci_evidence.py` hashes every tracked file except Markdown outside
`python/` and `rust/` into a code key. When validation passes, `ci.yml` uploads
an artifact named `tested-code-<key>` and keeps it for 90 days. The release
builds only if a successful `ci.yml` run from this repository (never a fork)
holds the artifact for its own key. See
[ADR-0030](../adr/0030-ci-evidence-by-code-key.md).

- **`main` did not change since the Release PR's CI run**, or only Markdown
  changed: the key matches, the `main` push skips the macOS jobs, and the
  release builds immediately.
- **Code landed on `main` after the Release PR's CI run**: the merged code was
  never tested as a whole, so the `main` push runs the full validation and the
  release waits for it, for up to 30 minutes.
- **No run passes**: the release stops before building and stays a draft.

## Forcing an Explicit Version

`release-please-action` ignores the `release-as` workflow input in manifest
mode. To override the next semantic version (for example, `0.9.0`), push a
commit carrying a `Release-As:` trailer before dispatching `release-please.yml`:

```bash
git commit --allow-empty -m "chore: release 0.9.0" -m "Release-As: 0.9.0"
```

## Troubleshooting

- **`Verify tests passed for this code` failed**: nothing was built or
  published. Run the full validation on the tag, wait for it to pass, then
  rerun the failed release jobs:

  ```bash
  gh workflow run ci.yml --ref vX.Y.Z
  gh run rerun <release-run-id> --failed
  ```

  If the tests themselves fail, fix `main` and release a new patch version.
- **A macOS job is cancelled after 15 minutes without starting**: GitHub had no
  free macOS runner. `CI result` fails and records no proof. Rerun only the
  jobs that did not pass with `gh run rerun <run-id> --failed`; waiting a few
  minutes first works better than retrying at once.
- **Workflow hangs for 2+ minutes without opening a PR**: Octokit is likely
  retrying an HTTP 422 or 403 API error (such as an invalid `package-name` git
  ref or a missing/expired `RELEASE_PLEASE_TOKEN` fine-grained PAT with
  `Contents: Read and write` and `Pull requests: Read and write`). Live job
  logs are unavailable via `gh run view --job=<id> --log` until the job
  completes.
- **Polling CI runs cleanly**: Avoid raw `gh run watch` / `gh pr checks
  --watch` screen refreshes in agent sessions; query `gh run view <id> --json
  status,conclusion,jobs` instead.
- **Offline `Cargo.lock` refresh**: Never run `cargo metadata --offline` (it
  resolves Windows target crates such as `anstyle-wincon` that may not be
  cached locally). Use `cargo check --workspace --offline`.
- **Emergency tag fallback**: `.github/workflows/release.yml` builds and
  publishes from a pushed `v*.*.*` tag only when Release Please cannot be used.
  It requires the same proof that the code was tested.
