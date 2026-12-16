# Upstream sync triage (2026-12-16)

Upstream: `M0nkeyFl0wer/multipass-structural-memory-eval`, `main`. This fork's `main` before this triage: `2b306bd`, the
squash sync #263 of upstream as of 2026-11-12.

## Drift, measured

- GitHub's compare (upstream `main` ... fork `main`) on 2026-12-16 says **102 behind, 239 ahead** (diverged).
- 90 of the 102 are already in the fork's tree through the squash sync #263. A squash keeps the content but not the
  commits, so compare still counts them as behind.
- **12 upstream commits are newer than #263** (committed 2026-11-13 to 2026-11-14). Upstream's `main` has not moved since
  2026-11-15.

Syncing stays a cherry-pick per commit, never a whole merge: the fork carries its own adapters, judge lanes and bench
work (239 commits) that upstream does not have.

## Verdict per upstream commit

| Upstream commit | Subject | Verdict |
|---|---|---|
| `c48c294` | test: make the suite unable to reach paid APIs or the network | **picked here.** The fork has the same keyring-first `load_api_key`, so a plain local `pytest` could make billed API calls. Conflicts resolved by hand: upstream's `addopts = "-m 'not slow'"` went into the fork's existing `[tool.pytest.ini_options]` (which keeps its `live` marker), and the conftest imports were merged next to the fork's `rlm` stub. The fork then hardened the guard (cross-model review, PR #267 round 1): it now also blocks `connect_ex` and `sendto`, gives child processes a `secret-tool` stub first on PATH, and states its limits in the conftest comment. |
| `1de6221` | fix(cat8): an edge type that differs only in case is not also "undeclared" | **picked here**: a small correctness fix that applies cleanly. |
| `110e2f0` | fix(judge): grade LongMemEval with the verbatim upstream prompts; never score empty context | **later.** It touches the judge files the fork changed after the split (its own port of the type-specific judge prompts, #146, and its reader/judge lanes). Take it at the next judge run, scoring old and new on the same corpus so the change in grades is measured, not assumed. |
| `a91c48a` | feat(check): compare against the previous reading and fail on regression | **later**, as part of the nightly-check block below. |
| `189e8a2` | feat(check): carry the regression verdict in the reading; add digest-check | **later** (nightly-check block) |
| `1115e47` | feat(check): findings say where; per-type isolated share; --history | **later** (nightly-check block) |
| `42f51c3` | feat(check): Cat 8 vocabulary drift in the nightly reading | **later** (nightly-check block) |
| `cd5db7f` | refactor(check): one score_reading() for the nightly and the harness | **later** (nightly-check block) |
| `8bb9559` | feat(inject): defect-injection harness, and the first gap it found | **later** (nightly-check block) |
| `8142e10` | feat(check): calibrate regression tolerances against 30 real nightlies | **later** (nightly-check block) |
| `bb8e7e0` | feat(cat8): judge entity types only on the tables the schema describes | **later** (nightly-check block) |
| `237802a` | feat(compile-wiki): --json report and a --dry-run that cannot spend | **later**, with the nightly-check block: it edits the same `sme/cli.py`, and no job of this fork runs `compile-wiki`. |

**The nightly-check block** is eight commits that build on one another in `sme/check_regression.py`, `sme/reading.py` and
`sme/cli.py`. The fork's `sme/cli.py` has 38 commits of its own since the split. This fork runs no nightly reading, so
nothing here is missing in use. When one is set up, take the eight in upstream order as a single PR.

## Next triage

Due by 2027-01-15 (30 days), or sooner if upstream's `main` moves. Append a new dated file and leave this one as it is.
