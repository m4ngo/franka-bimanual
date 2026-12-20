---
slug: standard-viz
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-19
---

# Standardized visualizations

**Idea:** `IDEA.md` — what this is for and why, in plain language. Read it first; it is
the north star this plan serves. Goal and Constraints live there, not here, so they don't
get buried as this file grows. **Map:** `MAP.md`.

## Open Questions

### Q6: Agree the mockups
- Episode page and summary sheet, from the designer.

## Watch List

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|
| 1 | Old residual runs kept only HTML | IDEA constraint "runs on disk stay viewable": those keep their old HTML; confirm that satisfies it | no | Decision 11 |

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode is thorough | Chosen on the mode card | user |
| 2 | Pages stay self-contained Plotly HTML, as today | All three page builders already use it; opens offline with no server | defaulted |
| 3 | Sim vs real is recorded in the manifest as a new `run.domain` (`sim` / `real`); older runs fall back to today's rule (`environment.physical_arm` real, `environment.suite`/`task` LIBERO sim) | MAP.md item 4: tools guess today | defaulted |
| 4 | Run listing ("find every run manifest under a root or task") moves into `runs/` as one function the viz tools share | MAP.md item 3: five copies | defaulted |
| 5 | New viz outputs written into a fresh folder go through `viz/_eval_out.out_folder` | MAP.md item 5: provenance already solved there | defaulted |
| 6 | Every rollout writes one shared per-episode file (today's `episodes.hdf5` layout, extended with optional fields); the episode page reads only that file. A converter brings existing real runs stored as LeRobot datasets into it | Picked on the card: one file, plus convert old runs | user |
| 7 | LIBERO sim rollouts (`rollouts/libero_sim/rollout.py`) also write the shared per-episode file, so sim and real pages match and overlay. Sim runs recorded before this get a reduced page (video, force, outcome) | Picked on the card: record it | user |
| 8 | Sim-vs-real comparison pages are built by this repo's viz command from the `sim_replay.hdf5` beside a run's episode file; the multi-fast submodule is not changed or re-pinned, and its replay scripts keep printing "plot skipped" | Picked on the card: build them from this repo | user |
| 9 | One `viz` command with subcommands replaces the plot scripts; every old script is deleted and every caller, test and doc is switched to the new command or library | Picked on the card: one command, delete the old | user |
| 10 | Sysid fit pages use the shared episode page with the sim overlay, plus fit-specific sections (per-gain error, sweep scores); `sysid_plot_common.py` is deleted | Picked on the card: shared page plus fit panels | user |
| 11 | Old residual runs that kept per-step data only inside their HTML keep that HTML; nothing rebuilds them (no data to read). This satisfies "runs on disk stay viewable" | No data to convert; Watch List 1 | defaulted |

## Spec

To be written in full as decisions land. Settled so far:

- **Episode data.** One per-episode file format for every rollout path, sim and real:
  the `episodes.hdf5` / `sim_replay.hdf5` layout in `EPISODE_HDF5.md`, extended with
  optional fields for what the diffusion paths have (gains, chunks, forecasts). Every
  rollout writer (reach, `run_residual.py`, real SAIL / B-Spline) writes it. The episode
  page reads only this format. A converter turns an existing run that kept its per-step
  data in a LeRobot dataset (`dataset/*.parquet`) into this file so it gets the same page.
- **LIBERO sim.** `rollouts/libero_sim/rollout.py` writes the same per-episode file
  (EE path, gripper, goals, force each step). Sim runs recorded before this change, which
  have no per-step arm data, get a reduced episode page: video, force and outcome only.
- **Sim-vs-real comparison.** The viz command builds the comparison pages and the
  per-step error file (today's `compare_*.html`, `errors.json`) for a run folder whose
  episode file has a `sim_replay.hdf5` beside it. Nothing in `sysid/multi-fast` is edited
  and its pin does not move; docs tell the user to run the viz command after a sim replay.
- **Entry point.** One `python -m viz <subcommand>` command (episode, summary, compare,
  coverage, package, and any others the old scripts covered). The old scripts in `viz/`
  are deleted, not wrapped. Every code caller (MAP.md item 6), every test under
  `tests/viz_tests/` and the other layers, `tests/run_all.py`'s registry, and every doc
  that names an old script is switched over in this change.
- **Sysid.** `sysid/run_sysid.py` and the sysid plots build the shared episode page with
  sim drawn over real, plus fit-specific sections (per-gain error, sweep scores).
  `viz/sysid_plot_common.py`, `sysid_viz.py` and `sysid_aggregate.py` are folded in and deleted.
- **Old runs.** Runs whose per-step data lives only inside an old HTML page keep that page.

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

## Review Rounds

## Implementation Tasks

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|

## Log

- 2026-12-20: `.gitignore:9` (`*.html`) blocks committing the mockups under
  `artifacts/`. They stay uncommitted in the worktree during planning; the Spec must
  include adding `!docs/plans/*/artifacts/*.html` to `.gitignore` and committing the agreed
  mockups as the build's first step.
