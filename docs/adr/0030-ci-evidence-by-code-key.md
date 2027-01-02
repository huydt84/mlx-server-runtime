# 0030. CI evidence keyed by tested code

- Status: Accepted
- Date: 2027-01-03

## Context

Publishing a release repeated the whole test suite, and documentation changes
ran it too. Skipping either needs proof that the code was already tested, and
the obvious signals do not give it:

- A Release PR's CI run tests a merge with `main` as it was at that moment. If
  `main` moves before the merge, the released code was never tested as a whole.
- A commit message such as `chore(main): release ` says nothing about tests.
- Comparing a push with the previous commit is not enough, because CI cancels
  the running validation when a newer commit arrives. A documentation commit
  pushed right after a code commit would leave that code untested.

## Decision

- **Tested code is identified by content.** The code key is a SHA-256 over the
  mode, blob, and path of every tracked file except documentation.
  Documentation is Markdown outside `python/` and `rust/`, because the archive
  copies the Python packages whole. Workflows are part of the key, so evidence
  from a weaker workflow never matches.
- **Evidence is an artifact named after the key.** CI uploads it only after
  every validation job passed. It counts only when the run that holds it
  succeeded, ran `ci.yml`, and came from this repository. Forks control their
  own workflow and could upload any name.
- **CI skips the macOS jobs when the key has evidence.** This covers
  documentation changes and merges whose exact code already passed. Otherwise
  it runs everything. A manual run always runs everything.
- **Releases fail closed.** They wait while CI for the release commit can still
  produce evidence, and stop before building when none appears. The build
  checks out the verified commit, not the tag.
- **Release commits get their own concurrency group**, so a later push cannot
  cancel the validation a release is waiting for.

## Consequences

- A change to a script or configuration file always runs everything, even when
  no test reads it.
- Evidence expires after 90 days. Expired evidence only costs another run.
- Code is not tested again on an unchanged key when the runner image changes.
- Anyone who can push a branch here can forge evidence. They can also push a
  tag or edit the release workflow, so this adds no new access.

## Code

- `scripts/ci_evidence.py` — `code_key`, `find_evidence`, `wait_for_evidence`.
- `.github/workflows/ci.yml` — jobs `scope` and `result`.
- `.github/workflows/release-please.yml`, `.github/workflows/release.yml` — job
  `verify`.
- `python/tests/test_ci_evidence.py` — key, trust, and waiting behavior.
