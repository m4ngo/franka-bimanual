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

### Q1: Folder layout under the root
- **Context:** Today: `outputs/<train-dataset>/<ts>-<method>/` (rollouts), `pipeline/<dataset>/<ts>-<name>/`, `policies/<dataset>/<method>/...`, `analysis/<name>_real_eval_<date>/`, `real_reach/<ts>/`, `real_traj/...`, `reach_residual/<ts>/`, `calib_check/`, and sysid under `~/sysid/outputs/<ts>_<tag>/`. MAP.md.
- **Options:** (A) one folder per kind: `~/franka_data/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`, kinds `recordings`, `training`, `rollouts`, `sysid`, `eval`; (B) keep today's top-level names, only make names dated and uniform and add manifests.
- **Recommendation:** A. Readers updated in the same change.

### Q2: Folders already on disk
- **Context:** This machine has three rollout runs; the workstation has many more of every kind. Readers will look in the new place.
- **Options:** one-time move command (dry run by default, rewrites pipeline symlinks); leave old folders and have readers read both; leave them and new runs only.
- **Recommendation:** one-time move command.

### Q3: Recordings and `--resume`
- **Context:** Recordings are datasets found by repo id (`lerobot_source.resolve_root`), and `record_data.sh` takes a resume flag that appends to an existing dataset. A dated folder per run conflicts with appending.
- **Options:** dated folder per recording session, resume continues into the newest one and appends a session to its manifest; or recordings keep a repo-id folder and only gain a manifest listing each session.
- **Recommendation:** first option.

### Q4: What rerun does when things changed
- **Context:** Rerun replays the recorded command into a new dated folder. The code may have moved on, config may differ, inputs may be missing, and real-robot runs move the arm.
- **Options:** warn and ask before running; refuse unless forced; run the recorded commit in a temporary checkout.
- **Recommendation:** show every difference and ask before running; never silently swap config.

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

## Spec

A plan with visible work lists its agreed mockups under “Mockups” (path, screen/state, size) instead of describing the look in prose.

The settled design, grown as decisions land. Bar: a fresh agent with no conversation
history can implement from this section alone — behavior, boundaries, edge cases,
non-goals, and concrete validation commands.

A Mermaid diagram of the flow belongs here, added by Stage 2 at approval — not while the
Spec is still churning. See `protocol/diagrams.md`.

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
