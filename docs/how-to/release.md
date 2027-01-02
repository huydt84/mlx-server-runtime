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

3. Wait for the `CI` workflow (`.github/workflows/validate.yml` on `macos-15`)
   on the Release PR to pass.
4. Squash-merge the Release PR (`chore(main): release X.Y.Z`).
5. Merging the Release PR triggers `.github/workflows/release-please.yml` on
   `push: [main]`, which:
   - creates the draft GitHub Release and `vX.Y.Z` tag;
   - runs `.github/workflows/validate.yml` on Apple Silicon `macos-15` (tests,
     packaging, clean install, `mlx-air doctor`);
   - generates SLSA build provenance attestation; and
   - uploads assets and publishes the release.

`.github/workflows/ci.yml` skips `push` runs whose head commit starts with
`chore(main): release ` so merging a Release PR does not duplicate the
`macos-15` validation build.

## Forcing an Explicit Version

`release-please-action` ignores the `release-as` workflow input in manifest
mode. To override the next semantic version (for example, `0.9.0`), push a
commit carrying a `Release-As:` trailer before dispatching `release-please.yml`:

```bash
git commit --allow-empty -m "chore: release 0.9.0" -m "Release-As: 0.9.0"
```

## Troubleshooting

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
