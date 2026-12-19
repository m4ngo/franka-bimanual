---
slug: run-manifests
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# Dated, reproducible output folders

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here, so they don't
get buried as this file grows.

## Open Questions

Ordered by leverage; discussed one at a time. A settled question moves to the Decision
Log and is deleted from here.

### Q5: Which writers are in scope
- **Context:** MAP.md lists main writers plus side outputs: observation dumps, calibration checks, analysis comparisons, sysid sub-tools, cluster-side (Tillicum) runs.
- **Recommendation:** every writer into `~/franka_data` on the workstation; not cluster-side runs or the multi-fast submodule.

## Watch List

Things noticed that need looking into — not yet decisions for the user. Written down the
moment they're spotted so they can't be forgotten, surfaced to the user one line at a
time as they appear, and emptied before Stage 1 exits.

Each item ends up settled by the agent (noted in the Log), promoted to an Open Question,
promoted to a Constraint or Accepted Risk, or waved off by the user.

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|
| 1 | `sysid/outputs/20260716_211100_sim_rotation_only/run.json` is tracked in git | Remove from repo as part of the sysid root move | no | |
| 2 | `policy/training/*.sh` write to a relative `../franka_data/policy/train/` | Fold into the training layout once Q1 settles | no | |

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode: thorough | Chosen on the mode card | user |
| 2 | Sysid moves from `~/sysid/outputs` to the shared root | IDEA.md asks for one root | defaulted |
| 3 | The data root is one `config/` key read through `franka_config` | Repo rule: constants live in `config/` | defaulted |
| 4 | Build on `rollouts/baselines/run_record.py`; manifest stays stdlib-only | Only existing manifest; baseline venvs import it | defaulted |
| 5 | Layout is one folder per kind: `<root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`, kinds `recordings`, `training`, `rollouts`, `sysid`, `eval`; readers change in the same change | Only layout where a path can be guessed | user |
| 6 | Old folders are moved once by a command: dry run by default, moves on confirm, writes a manifest from what it can recover | Keeps old runs in summaries without readers carrying two layouts | user |
| 7 | Each recording gets its own dated folder; resume continues the newest folder for that dataset and appends a session to its manifest; lookup by name picks the newest | Keeps recordings dated and resume working | user |
| 8 | Rerun lists every difference from the original and asks before running with today's code; arm runs always ask | User sees what differs and decides | user |
| 9 | Each run folder keeps a copy of the `config/` files in force, plus their hashes in the manifest | Needed to show what changed on rerun; the files are small | defaulted |

## Spec

A plan with visible work lists its agreed mockups under “Mockups” (path, screen/state, size) instead of describing the look in prose.

The settled design, grown as decisions land. Bar: a fresh agent with no conversation
history can implement from this section alone — behavior, boundaries, edge cases,
non-goals, and concrete validation commands.

A Mermaid diagram of the flow belongs here, added by Stage 2 at approval — not while the
Spec is still churning. See `protocol/diagrams.md`.

### S1. Layout

Every run folder is `<root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`.

- `<root>` is the data root from `config/` (default `~/franka_data`).
- `<kind>` is one of `recordings`, `training`, `rollouts`, `sysid`, `eval`.
- `<dataset>` is the safe form of the dataset the run is about (the training dataset for training, rollouts and eval; the recorded repo id for recordings), using the existing `_safe_segment`.
- `<label>` names what ran (for rollouts the method, as today).
- Today's `outputs/`, `pipeline/`, `policies/`, `analysis/`, `real_reach/`, `real_traj/`, `reach_residual/`, `calib_check/` and `~/sysid/outputs` stop being written. Every reader listed in MAP.md is updated in the same change.

### S2. Moving existing folders

A one-time move command finds run folders in the old locations (S1's list) and moves each to its new path.

- Without a confirm flag it only prints old path -> new path for each folder and what manifest fields it could recover; it moves nothing.
- With the confirm flag it moves the folders and writes a manifest marked as migrated, filled from what exists (an existing `manifest.json`, `pipeline.json`, sysid `run.json`, HDF5 `meta` attrs, folder timestamps). Fields it cannot recover are recorded as unknown, never guessed.
- Training-pipeline symlinks that pointed into a moved folder are rewritten to the new path.
- It never overwrites an existing folder at the target path; such a folder is reported and skipped.

### S3. Recordings

- A new recording writes `<root>/recordings/<dataset>/<YYYYmmdd_HHMMSS>-record/`. The record wrappers (`operate/record_data.sh`, `ee_record_data.sh`, `rollout_policy.sh`, the `*_homed*` scripts and `lerobot_record_homed*.py`) compute this path instead of taking a folder from the user.
- With resume on, the recording continues into the newest folder for that dataset (newest by the timestamp in its name); it fails with a clear message if there is none. The manifest gains one entry in a `sessions` list per recording session (start and end time, command, git state, episodes added).
- `lerobot_source.resolve_root`, given a repo id or its last segment, also searches `<root>/recordings/<dataset>/` and returns the newest folder. An explicit path still wins.

### S4. Rerun

`rerun <run folder>` reads the manifest and repeats its command into a new dated folder of the same kind.

- Before running it compares the recorded state with now and lists every difference: the current commit differs from the recorded one; the recorded run or today's tree had uncommitted changes; a `config/` file differs from the copy kept in the run folder (with a short diff); an input dataset or checkpoint is missing or its hash differs.
- It then asks for confirmation and runs with today's code and config. It never swaps in the old config silently.
- If the run moved the arm (recorded in the manifest), it always asks, even with no differences.
- A `--yes` flag skips the question only for runs that did not move the arm.
- The new run's manifest records `rerun_of` with the original folder.

## Deferred

Optional; present only in the lighter modes.

| # | Item | Why it can wait | Source | Notes for the follow-up |
|---|------|-----------------|--------|-------------------------|

## Accepted Risks

Real issues consciously not fixed, each with the reason. Part of the spec, not review
scaffolding — an implementer should read these, and later review rounds must not
re-raise them. Rare paths per `protocol/app/realism.md` land here in every mode, with round
`review-round-N`, `verification-N` or `lead-check`.

| Risk | Why accepted | Round |
|------|--------------|-------|

## Check Once Built

Review findings only the built code can settle, per `protocol/app/realism.md`. Verifiers
check each row against the build; a listed row is settled for later review rounds and
stays as review history.

| # | What to check | Round |
|---|---------------|-------|

## Review Rounds

### Round 1 — <date>

**Lanes:** <family / model>; <family / model>; cross-family: <yes|no>.

Written for every round, including one where the table below stays empty. The table gets a row
per finding, so a clean round would otherwise leave no record of which gate ran — which is the
round where knowing it matters most.

<!-- Round 2+: list what changed since the previous round; that list scopes the reviewers. -->

**Changed since Round N-1:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|

Reported severity is the reviewer's opinion; the lead verdict
(`upheld`/`downgraded`/`declined`/`accepted-risk`/`check-once-built`/`user-decision`) is what gates the
exit. Downgrades and declines cite evidence.

## Prior Work

Parts of the Spec already built before this plan reached Stage 3 — adopted from outside
with work already done, or left behind by an implementation run that died partway.

Stage 3 does not re-implement `pre-existing` items and does not touch their code. Stage 4
verifies them exactly as rigorously as everything else: this code has never been through
the gate, so skipping it would leave the least-trustworthy part of the change as the only
part nobody checked.

Ambiguous evidence means **not done**. A wrong "done" is a silent hole; a wrong "not done"
costs a worker one look.

| Spec item | State | Evidence (file:line) | Confidence |
|-----------|-------|----------------------|------------|
|           | pre-existing / partial | | high / low |

`partial` items are implemented by Stage 3 — the brief names what exists so the worker
completes it instead of restarting it.

## Implementation Tasks

Filled by Stage 3. One row per worker brief.

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|

Session id = the `thread_id` of a `codex exec` lane, so remediation can resume it.

## Log

Free-form running notes: deviations discovered mid-implementation, scope events,
anything a future session needs that fits nowhere above.
