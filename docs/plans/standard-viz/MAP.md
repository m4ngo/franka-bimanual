# MAP: standard-viz — how viz and the rollout data work today

Checked against: `85b9098` (origin/main, 2026-12-19). Detail and line pointers are in `docs/maps/viz.md` (every script) and `docs/maps/episode-data.md` (data layouts, `runs/` API, the multi-fast gap). This file is only what matters for the change. Nothing was run: this machine has no plotly, h5py, matplotlib or lerobot, and the submodules are empty.

No repo law applies: no `CONTRIBUTING.md`, `.github/CONTRIBUTING.md` or `docs/CONTRIBUTING.md` at this commit.

## The flow today

A rollout is run. It writes files into one run folder. Then one of several viz scripts, each written for one rollout path, reads those files.

```
reach rollouts ----------> episodes.hdf5 (+ sim_replay.hdf5) ---> plot_episodes.py ---> episode_NNN.html, compare_*.html, errors.json
run_residual (best.pt) --> in-memory EpisodeRecorder ----------> residual_viz.py -----> episode_NNN.html   (nothing else kept)
real SAIL / B-Spline ----> dataset/ parquet + chunks.npz ------> rollout_viz.py ------> episode_NNN.html   (uses residual_viz)
all RunRecord rollouts --> manifest + episodes.jsonl + force --> rollout_summary.py --> text table
                           (real and LIBERO sim)             --> rollout_report.py  --> PNG sheets
real, 6 conditions ------> the above ------------------------> package_real_eval.py -> folder + zip
LIBERO sim --------------> manifest + episodes.jsonl + force + videos only (no per-step arm data)
```

## What matters for this change

1. **There is no shared page code, and three page builders do the same job.** `plot_episodes.py` (reach, 950 lines), `residual_viz.py` (arm skeleton and forecasts, 1824 lines) and `sysid_plot_common.py` (sysid, 1191 lines) each build their own animated 3D-plus-panels Plotly page, with their own frame handling. `_pose_axis_segments` is byte-identical in two of them, three other helpers exist twice, and the EE triad colours are copied with a "matches" comment (`docs/maps/viz.md`, "What is shared, and what is copied"). `plot_episodes` imports neither of the others.

2. **Sim and real share a file layout only for the reach task.** `episodes.hdf5` and `sim_replay.hdf5` use identical dataset names and attrs, paired by episode name (`EPISODE_HDF5.md`; `plot_episodes.py:86`). The other paths do not:
   - The rollouts of the base policy and the residual (`run_residual.py`, method `multifast`), and real SAIL / B-Spline, keep per-step data only in a LeRobot dataset (`dataset/*.parquet`) or inside the HTML. None writes `episodes.hdf5`.
   - LIBERO sim runs (SAIL, B-Spline, dp, ZAP) write no per-step arm data at all: only `manifest.json`, `episodes.jsonl`, `force_profiles.npz` and videos (`rollouts/libero_sim/rollout.py:596-694`). An episode page for them needs new data written first, or must draw something other than the arm path.
   - So "the same episode page for sim and real" needs a decision on one per-step format and on who writes it. The existing HDF5 layout is the nearest candidate, but it is shaped around the reach task (7-wide goal pose, `cursor`, `curve`) and has no `kp`/`kd`/forecast/chunk fields for the diffusion paths beyond optional `gain_action`, `kp`, `kd`.

3. **The summary side is already mostly uniform, with one hole.** `rollout_summary.py` and `rollout_report.py` read the schema-2 manifest (`run.method`, `run.sweep`, `summary.*`, `environment.*`) plus `episodes.jsonl` and `force_profiles.npz`; real and sim runs written through `RunRecord` fit. The reach rollouts (A in `episode-data.md`) have a manifest with `status` and `command` but no `run`, `summary` or `episodes.jsonl`, so they would show `?` and `-`. They carry their success in the HDF5 attrs (`success`, `ee_force_*_n`), not the manifest. Five tools each re-implement "glob `*/*/manifest.json`, read it, load episodes" (`docs/maps/viz.md`); `runs/` has `read_manifest` but no run-listing function the viz tools could share.

4. **Sim versus real is not recorded in the manifest.** The tools guess: `environment.physical_arm` means real, `environment.suite`/`task` means LIBERO (`rollout_viz.py:149`, `rollout_report.py:137,949`). A uniform summary will need a field or a rule.

5. **Output provenance is already solved.** `viz/_eval_out.out_folder` makes `eval/<dataset>/<ts>-<tool>/` runs with a manifest and inputs listed. A shared library can reuse it. Only `rollout_report`, `package_real_eval`, `compare_*` use it; the page tools (`plot_episodes`, `rollout_viz`, `plot_joint_saturation`, `stitch_videos`) write into the run folder with no manifest.

6. **Callers and docs that a rewrite will touch.** Code callers: `real_reach_rollout.py:153` (`load_run`, `save_run_html`), `run_residual.py:70`, `run_reach.py:21-22` (imports the private `_propagate_pose_traj`), `reach_residual.py:49`, `run_residual_openpi.py:225,258`, `sail_rollout.py:63`, `bspline_rollout.py:59` (`render_after_run`), `rollout_common.py:43` (`ChunkLog`, `CHUNKS_FILE`), `sysid/run_sysid.py:103` (`sysid_plot_common`), `collect_rollout_report.sh`. Tests importing viz internals: `check_reach_compare_offline.py:23` (`_episode_arrays`, `_sim_arrays`, `build_reach_figure`, `compute_reach_errors`, `load_run`), `check_residual_executor_offline.py:36` (`EpisodeRecorder`), `check_baseline_rollout_offline.py:952`, `test_rollout_summary.py:14`. Docs naming viz scripts: `CLAUDE.md:468-469,494-495,636`, `ENTRYPOINTS.md:22,90-95,113`, `README.md:142`, `EPISODE_HDF5.md:130`, `REACH_PORT.md:153`, `TRAIN_AND_EVAL.md:228`, `NEW_DIFFUSION_POLICY_ARCH.md:457`, `policy/README.md`, `ROLLOUT.md`, `LIBERO_SIM.md` (with `#L` anchors into `rollout_summary.py` and `rollout_report.py` at `:951,977,1023,1026` that will go stale), `SYSID.md:241`. `tests/run_all.py` has a hand-kept `REGISTRY` (`:73-104`); any new `test_*`/`check_*` file must be added or the run fails. `viz/` and `tests/viz_tests/` are already registered packages (`pyproject.toml` include, `check_layout.py`).

7. **The multi-fast gap is confirmed and lives only in the submodule** (`utils/sysid/episode_hdf5.py:394-397`, at the pin `ea594f2`). It is two defects, not one: the repo root is found with three `..` (gives `<repo>/sysid`; needs four), and the script is `scripts/plot_episodes.py` (needs `viz/plot_episodes.py`). The function then finds neither `.venv/bin/python` nor the script, prints "plot skipped", and returns 1; both callers (`replay_goals_in_sim.py:505`, `rerun_policy_in_sim.py:350`) ignore that and pass no `workstation=`, so nothing in this repo can fix it. Fix is a few lines in the multi-fast repo plus a gitlink bump here. If the new library renames or moves `plot_episodes.py`, that submodule call must be changed to match, and old submodule pins will keep printing "plot skipped". The user already chose to ship this gap once (`docs/plans/directory-layout/COMPLETION.md:74`); this change decides whether to fix it now.

## Things that will break or are wrong today

- `docs/maps/run-outputs.md` and `scripts-inventory.md` describe pre-restructure paths; marked superseded or stale. `LIBERO_SIM.md` `#L` anchors are line-number links into files that are about to change.
- `run_reach.py:22` imports `_propagate_pose_traj`, a private name in `residual_viz.py`; a rewrite that renames helpers breaks it.
- `rollout_summary.py` and `rollout_report.py` print `?`/`-` for reach-path runs rather than failing; nothing flags that those runs are not summarisable.

## Not checked

Function bodies of most of `rollout_report.py`, `residual_viz.py`, `compare_*`, `plot_joint_saturation.py`, `stitch_videos.py`; no script or test was run (no plotly, h5py, matplotlib, lerobot here); real `~/franka_data` run folders (none on this machine), so the exact files in a real run were read from the writing code and docs only; `import_eval_distill.py` and the sim `check_libero_sim_rollout.py` bodies; `runs/__init__.py` exports; multi-fast was read from a scratch clone at its pin, not from the empty submodule in this tree; whether the Plotly pages from the three builders look consistent.
