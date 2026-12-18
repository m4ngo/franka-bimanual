---
slug: directory-layout
status: planning   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-18
---

# Move franka-bimanual into a clear directory layout

**Idea:** `IDEA.md`. Map: `MAP.md` and `docs/maps/{scripts-inventory,path-coupling,packaging-and-config}.md`.

## Open Questions

### Q3: Move the three submodules, or leave them where they are
- **Context:** multi-fast, SAIL and B-Spline are git submodules with venvs built against their
  current paths (`multi-fast/.venv`; `.venv-sail` and `.venv-bspline` hold editable installs of
  `baselines/sail` and `baselines/bspline_policy`). Moving a submodule means, on deepblue after
  updating: move or re-clone the submodule folder, and rebuild those three venvs.
- **Options:** (a) move them with their part (`sysid/multi-fast`, `policy/sail`,
  `policy/bspline_policy`), one-time rebuild; (b) leave all three at their current paths
  (`multi-fast/` stays top-level, SAIL and B-Spline stay under a small `baselines/` folder).
- **Recommendation:** (a): it is what the brief asks, and the rebuild is a one-time step.

### Q4: Overlap with c87027a04b29 (Quick setup script): one-command setup script
- **Context:** That thread is adding a one-command setup script (likely `scripts/setup.sh`) folding in
  `scripts/local_module_check.sh`, maybe calling `setup_baseline_envs.sh`, plus a README pointer. This
  plan moves and edits both scripts.
- **Options:** keep the plan (whichever lands second adapts); give setup its own home in this layout;
  leave the install scripts out of this plan.
- **Recommendation:** keep the plan, with `operate/` as the home for install scripts.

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
| 11 | How code finds code: the repo root becomes an installable project (root `pyproject.toml` gains a `[build-system]` and a `packages.find` for `operate`, `calibration`, `policy`, `rollouts`, `sysid`, `viz`); it and `franka_config` are installed `--no-deps -e` into `.venv` and also into `.venv-sail`, `.venv-bspline` and `multi-fast/.venv`, so every script runs by path from any folder in every interpreter | User picked install; installing into the other three venvs too is one mechanism instead of launcher PYTHONPATH tricks | user (Q2) / defaulted (other venvs) |
| 12 | The only sys.path edit left in the repo is one helper that puts multi-fast on the path (multi-fast cannot be a package: hyphenated, and its `utils` is imported top-level) | multi-fast's own code cannot be edited | defaulted |
| 13 | A module may not share its name with a workspace package (`sysid/sysid.py` is renamed `sysid/run_sysid.py`), because running a file by path puts its folder first on sys.path | Otherwise `import sysid.x` from that script finds the file, not the package | defaulted |
| 14 | A new stdlib-only checker, `tests/check_layout.py`, proves the move statically (imports resolve, no stray sys.path edits, no old paths) | This machine has no lerobot, so the real tests cannot run here | defaulted |
| 10 | Hardware-operation scripts (teleop, record, replay, homing, NUC deploy, bring-up, device checks) get their own top-level `operate/`; `robot/` holds only the lerobot packages | Commands typed most often should be easiest to find | user |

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
