---
slug: test-suite
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# One test suite for every layer

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here, so they don't
get buried as this file grows.

## Open Questions

Ordered by leverage; discussed one at a time. A settled question moves to the Decision
Log and is deleted from here.

### Q1: How should the run-everything command work?
- **Context:** pytest is not installed or declared anywhere. Today every check is a standalone script with its own `main()`, PASS/FAIL print and exit code; some take flags, `check_osc_parity.py` runs at import, and `check_reach_compare_offline` needs another check's output folder. pytest would collect the three `test_*.py` files but not the scripts without wrapping them.
- **Options:** (a) a small runner, `python tests/run_all.py`, that runs each check as its own process from a list naming what it needs, and skips with a reason when a need is missing; no new dependency. (b) pytest: add it as a dependency, wrap each script check in a test function, use pytest's skip markers.
- **Recommendation:** (a).

### Q2: Overlap with 61c92d39f78a (One-command workstation setup): it adds tests/check_setup_workstation.py and removes operate/local_module_check.sh
- **Context:** Its lead says: if our regrouping lands first it puts the file where our layout says; if theirs lands first, we move it with the rest. Nothing else of theirs touches tests/. Their setup runs no tests, adds no pytest and touches no requirements; they also edit CLAUDE.md lines 20, 172, 497 and README lines 65, 193 (venv path, setup command), not test paths, so a merge may need a small text conflict resolved. Their new check is stdlib only and runs the setup script's --dry-run.
- **Options:** keep the plan as it is (whoever merges second places the file in the layout); or change it: if theirs is merged first, also add its check to the runner under `config_tests`/a setup layer.
- **Recommendation:** keep the plan as it is.

## Watch List

Things noticed that need looking into — not yet decisions for the user. Written down the
moment they're spotted so they can't be forgotten, surfaced to the user one line at a
time as they appear, and emptied before Stage 1 exits.

Each item ends up settled by the agent (noted in the Log), promoted to an Open Question,
promoted to a Constraint or Accepted Risk, or waved off by the user.

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Plan mode is two-part | User picked it | user |
| 2 | Layer folders are named `<layer>_tests` (`control_tests`, `config_tests`, `calibration_tests`, `policy_tests`, `rollouts_tests`, `sysid_tests`, `viz_tests`); shared helpers (`_panda_plant.py`) stay where their users can import them | `check_layout.py` rejects any path part named `policy`, `rollouts`, `sysid`, `viz`, `calibration`; a suffix keeps the rule intact and the names plain | defaulted |
| 3 | The sysid `--selftest` functions get thin test files under `sysid_tests/` that call them; the `--selftest` flags stay | Keeps existing usage working, brings them into the suite | defaulted |
| 4 | Checks needing hardware, a running policy server or a GPU checkpoint (`calibration/check_camera_calibration.py`, `operate/check_*`, `rollouts/residual/check_ee_vel.py`, `policy/check_policy_server.py`, `policy/check_rtc_sampler.py`) stay where they are and are not in the suite | They are bring-up tools; IDEA.md Not doing | defaulted |
| 5 | This first part adds at least one small test per layer that has none (config, calibration, sysid, visualization; policy and rollouts get one each for pure functions if they have none); more per-layer coverage goes to Deferred | Two-part mode: the first part makes every layer covered, the follow-up deepens it | defaulted |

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
