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

### Q1: One step-by-step file for every rollout
- **Context:** Only the reach task writes `episodes.hdf5` (sim twin `sim_replay.hdf5`).
  Base-policy / residual runs and real SAIL / B-Spline keep per-step data only in a
  LeRobot dataset or inside the HTML; LIBERO sim keeps none (MAP.md item 2).
- **Options:** (a) every rollout writes `episodes.hdf5`, the layout extended with optional
  fields (gains, chunks, forecasts); the page reads only that. (b) the page reads each
  path's native files through per-path readers. (c) (a) for new runs plus readers that
  convert old LeRobot-dataset runs.
- **Recommendation:** (c).

### Q2: LIBERO sim episode pages
- **Context:** LIBERO sim runs record no arm path, only videos, force and outcome.
- **Options:** record the arm path in the sim rollout so the page matches real; or a reduced
  page (video, force, outcome) for those runs.
- **Recommendation:** record it.

### Q3: Fix the multi-fast comparison-page bug here
- **Context:** MAP.md item 7: two path errors in the submodule's `episode_hdf5.py`; fixing
  needs a commit in the multi-fast repo and a pin bump here.
- **Recommendation:** fix it here, since the new library changes that call anyway.

### Q4: What happens to the old scripts
- **Context:** Many callers and docs name them (MAP.md item 6).
- **Recommendation:** one `viz` command with subcommands; old documented script names stay
  as thin wrappers for one release, the rest are deleted.

### Q5: Sysid pages
- **Context:** `sysid_plot_common.py` draws sim-vs-real fit pages, close to an episode page
  with an overlay.
- **Recommendation:** sysid uses the shared episode page with its overlay; fit-specific
  panels stay as extra sections.

### Q6: Agree the mockups
- Episode page and summary sheet, from the designer.

## Watch List

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|
| 1 | Old residual runs kept only HTML | IDEA constraint "runs on disk stay viewable": those keep their old HTML; confirm that satisfies it | no | |

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode is thorough | Chosen on the mode card | user |
| 2 | Pages stay self-contained Plotly HTML, as today | All three page builders already use it; opens offline with no server | defaulted |
| 3 | Sim vs real is recorded in the manifest as a new `run.domain` (`sim` / `real`); older runs fall back to today's rule (`environment.physical_arm` real, `environment.suite`/`task` LIBERO sim) | MAP.md item 4: tools guess today | defaulted |
| 4 | Run listing ("find every run manifest under a root or task") moves into `runs/` as one function the viz tools share | MAP.md item 3: five copies | defaulted |
| 5 | New viz outputs written into a fresh folder go through `viz/_eval_out.out_folder` | MAP.md item 5: provenance already solved there | defaulted |

## Spec

To be written as decisions land.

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
