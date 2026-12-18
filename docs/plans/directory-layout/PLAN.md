---
slug: directory-layout
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-18
---

# Move franka-bimanual into a clear directory layout

**Idea:** `IDEA.md`. Map: `MAP.md` and `docs/maps/{scripts-inventory,path-coupling,packaging-and-config}.md`.

## Open Questions

### Q1: Folder names, and where the hardware-operation scripts go
- **Context:** The brief names eight parts. Teleop, record, replay, homing, NUC deploy, bring-up
  and device checks (about 30 scripts) fit none of them. Proposed tree: `artifacts/layout.json`.
- **Options:** (a) their own top-level `operate/`; (b) inside `robot/` next to the packages.
- **Recommendation:** (a).

### Q2: How code finds other code once moved
- **Context:** 79 `sys.path` lines in 63 files. Four interpreters (`.venv`, `multi-fast/.venv`,
  `.venv-sail`, `.venv-bspline`); only `.venv` has lerobot. Policy servers are launched by file path.
- **Options:** (a) install the repo root editable into `.venv` as one workspace project whose
  top-level folders are packages, so qualified imports work from any CWD; the three other
  interpreters run `python -m` with the repo root as CWD (launchers `cd` there); (b) no install,
  everything run as `python -m <part>.<module>` from the repo root.
- **Recommendation:** (a).

## Watch List

| # | Noticed | What needs looking into | Raised to user? | Outcome |
|---|---------|-------------------------|-----------------|---------|

## Decision Log

Append-only. A reversal is a new entry superseding the old, never an edit.

| # | Decision | Rationale | Source |
|---|----------|-----------|--------|
| 1 | Mode is thorough | User picked it | user |
| 2 | Each baseline bridge splits by part: training code and policy server go to the policy folder, the rollout loop to rollouts | The brief puts baseline rollouts with rollouts; the policy server serves the trained model | defaulted |
| 3 | Scripts no doc names are moved like the rest, not deleted | Part 1 already removed dead weight; these are CLIs a person types | defaulted |
| 4 | No shims or symlinks at old paths | Shims keep the old layout alive and hide missed references; every in-repo reference is updated instead | defaulted |
| 5 | The `check_*_offline.py` scripts, `osc_check/check_osc_{parity,e2e}.py` and `check_doc_refs.py` move into `tests/` unchanged; grouping them by layer and one runner is package part 3 | Splitting scripts/ needs a home for them now; regrouping is part 3's job | defaulted |
| 6 | Cross-part imports stay where the code needs them (as qualified imports); no new shared module is invented to break a cycle | Python handles cross-package cycles that are not import-time; inventing a shared layer changes code beyond paths | defaulted |
| 7 | Every plotting module (including `residual_wrapper/viz.py`, `sysid/{viz,_viz,aggregate_viz}.py`, `baselines/rollout_viz.py`) moves into the visualization folder under distinct names | One home for part 5 to build on; distinct names end the `viz` name clash | defaulted |
| 8 | The three submodules move with their part (`multi-fast` under sysid, `sail` and `bspline_policy` under the policy folder) by `git mv`, editing only `.gitmodules` | The brief places multi-fast with sysid; nothing inside a submodule is edited | defaulted |
| 9 | NUC-deployed modules keep their relative-or-flat import fallback | IDEA constraint | defaulted |

## Spec

(Written once the open questions are settled.)

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

## Review Rounds

## Implementation Tasks

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|

## Log
