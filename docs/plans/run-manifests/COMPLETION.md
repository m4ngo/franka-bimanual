---
slug: run-manifests
date: 2026-12-19
implemented-by: sonnet (claude-sonnet-5-5), standard tier, 11 worker tasks (T1-T11), sub-lead sonnet; code at ccebee8
verified-by: []
---

# Completion Report - Dated, reproducible output folders

Written for a hostile reader. Machine caveat: this machine has no robot, no cameras and empty submodules (sysid/multi-fast, policy/sail, policy/bspline_policy), so every check that imports them cannot run here (listed under Validation evidence). A scratch venv (python 3.12, numpy, h5py, yaml, zmq, scipy, lerobot v0.5.1) was used.

## Spec coverage

| Spec item | Origin | Implemented at (file:line) | Validated by |
|---|---|---|---|
| S1 layout, kinds, dataset_segment, label | this run | runs/layout.py:35 (dataset_segment), :60 (make_folder), :12 (data_root); runs/run.py:220 (new_run) | tests/_runs_check_core.py via tests/check_runs_offline.py |
| S2 migrate (dry run, --confirm, --add, symlink rewrite, never overwrite) | this run | runs/migrate.py:316 (plan), :507 (execute), :367 (_build_manifest); runs/cmd_migrate.py:12 | tests/_runs_check_migrate.py |
| S3 recordings (wrappers, begin/end, sessions, resume, resolve_root) | this run | operate/record_data.sh:33, ee_record_data.sh:29, rollout_policy.sh:24 (begin); operate/lerobot_record_homed_run.py:18, lerobot_record_homed.py:199, lerobot_record_homed_single_arm.py:303; runs/cmd_begin.py:12,33; runs/run.py:248 (resume_run); robot/.../lerobot_source.py:152 (DatasetRun) and resolve_root | tests/_runs_check_recordings.py, _runs_check_cli.py |
| S4 rerun | this run | runs/rerun_plan.py:74,147,176; runs/cmd_rerun.py:6 | tests/_runs_check_rerun.py |
| S5 writers: recordings, replay/filter/strip | this run | rollouts/replay_dataset.py:356, operate/filter_noop_actions.py:216, operate/strip_depth.py:71 | check_runs_offline (DatasetRun path), compile only for the scripts |
| S5 writers: training | this run | policy/train_pipeline.py:603, policy/train_common.py:58, policy/sail_bridge/train.py:321, policy/bspline_bridge/train.py:254, rollouts/libero_sim/dataset.py:412, policy/prepare_baseline_datasets.py:60, policy/training/*.sh, policy/tillicum/sync.sh:95 | compileall, bash -n, worker temp-root exercises (reports/T6.md); not run end to end |
| S5 writers: rollouts, obs dumps | this run | rollouts/baselines/rollout_common.py:1113, sail_rollout.py:289, bspline_rollout.py:258, rollouts/residual/run_residual.py:1440, rollouts/real_reach_rollout.py:129, rollouts/libero_sim/* | compileall; stub exercises (reports/T7.md); check_baseline_rollout_offline could not run |
| S5 writers: sysid, calibration | this run | sysid/run_folder.py:56-62 (shared helper), sysid/run_sysid.py:1120, excite_panda.py:1003, delta_sweep.py:505, joint_id.py:644, identify_bias.py:274, identify_payload.py:198, tune.py:275, lerobot_to_hdf5.py:354, merge_episodes.py:66, calibration/check_camera_calibration.py:130, capture_framos.py:61 | compileall; open_run exercise (reports/T9.md) |
| S5 writers: eval | this run | viz/package_real_eval.py:338, viz/_eval_out.py:30 | compileall; temp-root selection exercise (reports/T8.md) |
| S6 runs package, lazy roots, read_manifest, run_record re-exports | this run | runs/__init__.py, runs/run.py:114 (Run), runs/manifest.py:59 (read_manifest), rollouts/baselines/run_record.py:117; pyproject.toml include | tests/_runs_check_core.py; isolated import command |
| S7 manifest fields | this run | runs/run.py:184 (_base_manifest), runs/run.py:50 (command_block), runs/provenance.py:124,185,95 | tests/_runs_check_core.py |
| S8 CLI list/show/rerun/migrate/begin/end, --root | this run | runs/__main__.py, runs/cmd_list.py:103, cmd_show.py:29, cmd_begin.py, cmd_rerun.py, cmd_migrate.py | tests/_runs_check_cli.py |
| S9 readers | this run | viz/rollout_summary.py, rollout_report.py, rollout_viz.py, collect_rollout_report.sh, package_real_eval.py, compare_residual_rollouts.py; policy/train_pipeline.py (find_earlier); robot/.../lerobot_source.py | compileall; temp-root exercises |
| S13 nested runs | this run | runs/run.py:274 (attach_run), runs/run.py:98 (take_rerun_of) | tests/_runs_check_core.py, _runs_check_cli.py |
| S10 docs | this run | CLAUDE.md, README.md, ENTRYPOINTS.md, TRAIN_AND_EVAL.md, EPISODE_HDF5.md, policy/README.md, rollouts/baselines/ROLLOUT.md, sysid/SYSID.md, config/README.md, runs/README.md (new), plus path fixes in LIBERO_SIM.md, NEW_DIFFUSION_POLICY_ARCH.md, REACH_PORT.md, BSPLINE_POLICY.md | S12 md grep |
| Decision 15 tracked run.json removed | this run | git rm sysid/outputs/20260716_211100_sim_rotation_only/run.json | git ls-files sysid/outputs |
| Config root | this run | config/paths.yaml, config/franka_config/franka_config/schema.py, __init__.py | python -m franka_config |

## Deviations from plan

- tests/check_runs_offline.py loads sibling tests/_runs_check_*.py modules (one per task) instead of holding every check in one file; avoids merge conflicts across parallel tasks. Entry point is unchanged.
- runs/rerun.py is named runs/rerun_plan.py: tests/check_layout.py treats a sibling module named rerun as clashing with the rerun SDK import in viz.
- Cluster (Tillicum) jobs keep their old cluster layout through FRANKA_POLICIES_ROOT (slurm scripts) so S11 holds; fetch writes training/<ds>/<ts>-tillicum/.
- Explicit output FILES (lerobot_to_hdf5 --out, merge_episodes output, check_camera_calibration --out) get no manifest (a file, not a folder; the verifier did not count it as a gap).
- policy/tillicum/Dockerfile and Dockerfile.eval gain COPY runs/ runs/ (outside any writer list; needed because images import runs).
- merge_episodes: "no output path" is the flag --new-run (its output was a required positional).

## Routers

None - no ownership moved; CLAUDE.md was updated for paths per S10, no router named a file this change moved.

## Validation evidence

Run from the repo root with the scratch venv. Outputs:
- check_runs_offline: ok (5 modules)  (core, cli, recordings, rerun, migrate)
- check_layout: ok (322 tracked files)
- compileall of runs rollouts policy sysid viz operate calibration robot: ok; bash -n on every changed .sh: ok
- isolated import (franka_config blocked) of run_record.read_source_repo_id and runs: ok
- python -m runs list from /tmp with a temp FRANKA_DATA_ROOT: exit 0
- git ls-files sysid/outputs: empty
- S12 code grep: only runs/cmd_migrate.py (migration default --sysid-root), allowed. S12 md grep: only runs/README.md (migrate note), allowed.
- check_doc_refs: 34 problems, identical to the baseline on main (empty submodules).

Could not run here (empty submodule or lerobot-only stack; same failure on unchanged main): check_baseline_rollout_offline (policy/sail/robomimic/SAIL/utils/dev_utils.py missing), check_residual_executor_offline, check_real_reach_offline, check_reach_compare_offline (sysid/multi-fast/utils/envs/reach_sampling.py missing), check_libero_sim_rollout (needs --task and the sim submodule). Edits to tests/check_baseline_rollout_offline.py and check_libero_sim_rollout.py to schema 2 are therefore unexecuted.

## Known gaps / residual risks

- Unexecuted writers (need submodules, plotly, hardware): run_sysid, excite_panda, lerobot_to_hdf5, merge_episodes, check_camera_calibration, the rollout mains, the training mains, the record wrappers against the real lerobot-record (tested against a stub).
- A process killed by a signal (SIGKILL/SIGTERM) leaves status running; list shows interrupted? (S6).
- T3's check does not cover the sessions[0] branch, fingerprint/sha mismatch or recorded-dirty; T2's pid/entry assertions are weak (scout notes).
- Bare --dump-obs-dir is recorded in output_args, so a rerun does not dump.
- evaluate.py --resume moves unfinished runs to <rollouts root>_unfinished, outside the S1 layout.

## Remediation rounds

### Remediation 1 (after verification attempt 1)
- Gap 1 (sail/bspline/libero rollouts left status running on setup failure): rollouts/baselines/rollout_common.py `setup_guard` used in sail_rollout.py and bspline_rollout.py after `open_run`; libero_sim/rollout.py wraps its setup in a try that finishes the run failed. Check: tests/_runs_check_rollouts.py.
- Gap 2 (explicit --out-dir of rollout_report, compare_residual_rollouts, compare_real_libero_demos had no manifest): viz/_eval_out.py `out_folder` now calls `runs.attach_run` for an explicit folder (output_args is the flag and value). Check: tests/_runs_check_viz.py.
- `check_runs_offline: ok (7 modules)` on the tip.
