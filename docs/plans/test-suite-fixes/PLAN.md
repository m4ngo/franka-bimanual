---
slug: test-suite-fixes
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# Fix the failing checks and finish the test suite

**Idea:** `IDEA.md`. **Map:** `MAP.md` (detail in `docs/maps/tests-and-checks.md`).

## Open Questions

### Q1: SpaceMouse scale: keep 0.03 m / 0.1 rad per step, or restore 0.05 / 0.5?
- **Context:** commit 6bc2186 (2026-10-02) lowered `config/teleop.yaml` `translation_scale`
  0.05 -> 0.03 and `rotation_scale` 0.5 -> 0.1. The yaml comment, CLAUDE.md, `spacemouse.py`
  and three tests in `tests/control_tests/test_spacemouse_action.py` still say full deflection
  equals one normalized policy action (`control.yaml` delta max 0.05 / 0.5).
- **Options:** keep the lower values and make tests/docs read the scale from config and
  require it to be at most the delta max; or restore 0.05 / 0.5 (arm moves faster under teleop).
- **Recommendation:** keep, since operators have used the lower values for months.

### Q2: Where do the checks run for build verification?
- **Context:** this machine has no project venv and empty submodules, so the control,
  rollouts and sysid checks all skip here. The torque-check fix (`initial_joint` on the
  robosuite side) is unconfirmed until robosuite runs.
- **Options:** the build sets up a venv and submodules on this machine
  (`operate/setup_workstation.sh --no-baselines`, `git submodule update --init sysid/multi-fast`);
  or the build verifies what it can here and you run the full suite on the workstation.
- **Recommendation:** set up here.

### Q3: Overlap with a368325c7f97 (Dated, reproducible output folders): shared test files
- **Context:** that thread is building now (wc/a368325c7f97). It edits
  `check_libero_sim_rollout.py` (its `~/franka_data` path moves to `runs.data_root()`),
  `sysid/lerobot_to_hdf5.py` (default output folder), maybe `check_baseline_rollout_offline.py`
  and `check_layout.py`, and adds `tests/check_runs_offline.py` that `run_all.py` must register.
  It was written against the old `tests/` layout. `FRANKA_DATA_ROOT` lets a check send all
  output to a temp dir.
- **Options:** keep the plan, whichever merges second reconciles; or leave the LIBERO check
  edit out of this plan.
- **Recommendation:** keep; the edits are in different parts of those files.

## Watch List

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode is thorough. | User picked it. | user |
| 2 | stable_baselines3 need becomes a path need into `sysid/multi-fast/stable-baselines3/`; nothing is pip-installed. | It is a submodule folder; upstream's pip package lacks `FAST` (`reach_residual.py:45`). | defaulted |
| 3 | `test_osc_stack.py` signals skipped tests with a dedicated exit code that `run_all.py` maps to SKIP (with the reasons); its own `main()` counts them as skips. | The runner reads only exit codes; parsing output is fragile. | defaulted |
| 4 | The LIBERO check gets a need that reads LIBERO's config (path from `LIBERO_CONFIG_PATH`, else `~/.libero/config.yaml`) by hand and skips naming the stale path and the fix when it points outside `sysid/multi-fast`. | Runner is stdlib only; fail early with a clear reason instead of late in `sim_env.py`. | defaulted |
| 5 | Coverage tests for `leading_trim` and `policy/common` are added with full-venv + submodule needs, so they skip elsewhere and run on the workstation. | They import the robot package and multi-fast at module top. | defaulted |
| 6 | Parallel runs keep the `after` ordering and one shared tmp dir; checks with fixed ports run one at a time. Default worker count is the CPU count; `--jobs 1` gives the old serial run. | Same results as serial; avoids the ZMQ port clash. | defaulted |
| 7 | Register `tests/check_setup_workstation.py` in `run_all.py`. | An unregistered check file is meant to fail the run. | defaulted |

## Spec

To be written once the open questions are settled.

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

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
