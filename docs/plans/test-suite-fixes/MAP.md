# MAP: test-suite fixes

Checked against `668501c` (origin/main, 2026-12-19). Detail, tables and line numbers are in `docs/maps/tests-and-checks.md`; this is the short version. Nothing was run: this machine has no venv, Python 3.10, and the submodules are empty. Repo law: no `CONTRIBUTING.md` exists at the three allowed paths, so none applies.

## How a run goes today

```
python tests/run_all.py
  -> read REGISTRY (layer, file, needs)         run_all.py:71-103
  -> probe modules in a child, check paths/submodule   :124-183
  -> need missing        -> SKIP (reason), run continues
  -> else run the file as its own process       :207-236
       exit 0 -> PASS      other -> FAIL (+ last 40 lines)
  -> unregistered test_*/check_* file -> FAIL   :194-204
  -> "N passed, M failed, K skipped"; exit 1 only if FAIL   :326
```

The runner reads only the exit code. Skips never change the exit code.

## What matters for each item

1. **Runner (`--strict`, parallel).** `--strict` is a one-line change at `run_all.py:326` plus a flag. Parallel needs a pool in place of the loop at `:303-310`, a lock around `results/counts/skips`, and the `after` rule kept (`viz/check_reach_compare_offline` reads what `rollouts/check_real_reach_offline` wrote in the shared `{tmp}`, `:84,100`). Collision: `check_baseline_rollout_offline.py` binds ZMQ ports 5702-5704, 5711-5715, 5721-5723 (`:1309,1338-1342`). Inside one run only it uses them; two runs at once would clash. `test_grippers` uses port 0 (safe). Also: `tests/check_setup_workstation.py` is not registered and not run by `run_all`.
2. **SpaceMouse tests.** Commit `6bc2186` (2026-10-02) lowered `config/teleop.yaml` `translation_scale` 0.05 -> 0.03 and `rotation_scale` 0.5 -> 0.1 and left the "scale == output_max" claim in the yaml comment (`:19-22`), `CLAUDE.md:399-401`, `spacemouse.py:13-17,180`, and the tests. `control.yaml:208-209` still has 0.05 / 0.5. Failing (by reading): `test_full_deflection_equals_one_normalized_policy_action`, `test_absolute_mode_integrates_the_same_deltas`, and the last assert of `test_ee_pos_target_cannot_run_away_from_the_arm`. Rotation is off 5x, so fixing only translation is not enough. Choice needed: restore the old values (changes the rig's feel) or make the tests and docs use `<=` and compute from the config.
3. **check_osc_e2e.** It builds our controller directly (`:121`), so rig tuning cannot reach it and `_SIM_PARITY_KNOBS` is not needed. It does not pin `lambda_rcond` (default 0.005), and, more likely the cause, never sets `initial_joint` on the robosuite side while `test_osc_stack` does (`:420`). Cheap test on the workstation: `rs.initial_joint = state["q"]`. Unverified: robosuite's source is not here.
4. **"skipped" passes.** `test_osc_stack.py:509,536` return a string; `main()` prints it after PASS and counts a pass (`:2394,2401`). The runner cannot see it. Surfacing it needs a distinct exit code the runner maps to SKIP, or the runner parsing output.
5. **LIBERO config.** Nothing in this repo mentions `~/.libero/config.yaml`; LIBERO itself reads it (from memory of upstream, unverified here). The check's needs (`run_all.py:90-93`) cover the interpreter and two data folders only. A stale path would fail late, at `sim_env.py:188`. A new need would be added at `:164-183`, `:189` and the comment at `:38`; the runner is stdlib only (no yaml), so parse by hand or probe in the multi-fast interpreter.
6. **stable_baselines3.** It is not a pip dependency; it lives at `sysid/multi-fast/stable-baselines3/` and is added to the path at run time (`sysid/multifast.py`, `reach_residual.py:33`). The registered need `("module","stable_baselines3")` (`run_all.py:88`) therefore skips on any `setup_workstation.sh` machine. Fix is a path need into the submodule, not an install: `requirements.txt` would give upstream's package, which has no `FAST` (`reach_residual.py:45`).
7. **Coverage candidates.** Easy: `force_log.force_stats/note/force_attrs`, `sail_schedule.ScheduledPlan` (numpy, scipy), `viz/sysid_plot_common.compute_trajectory_errors` (plus plotly). Not cheap: `leading_trim` and `policy/common` helpers; both modules import the robot package and multi-fast at top (`lerobot_to_hdf5.py:79-103`, `common.py:9-24`), so they need the full venv and the submodule.

## Not checked

Running any of this; robosuite's `osc.py`; LIBERO's loader; the workstation's venv contents; whether any check writes to `~/` or the repo; `ForceLog`/`WrenchTrace` internals; whether `check_doc_refs`/`check_layout` still pass.
