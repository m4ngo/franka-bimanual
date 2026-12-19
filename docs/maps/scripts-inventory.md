# Map: scripts/ inventory

> **Stale paths (noted 2026-12-19, plan test-suite):** this map was checked against `37f9fb0`, before the directory-layout restructure. It says `scripts/`, `baselines/`, `residual_wrapper/`, `frames/`, `multi-fast/` where the code now has `operate/`, `calibration/`, `policy/`, `rollouts/`, `viz/`, `sysid/`, `sysid/multi-fast/`. Treat file names as history; for tests and offline checks use `docs/maps/tests-and-checks.md`, for the new layout `docs/plans/directory-layout/COMPLETION.md`. Not re-verified.

Checked against: `37f9fb0` (origin/main, 2026-12-18). Covers: `scripts/**` (75 tracked files: 67 directly in `scripts/`, 3 in `osc_check/`, 5 in `training/`).

How "live" was decided: a grep (whole repo, minus the `multi-fast`, `baselines/sail`, `baselines/bspline_policy` submodules) for the file name or an import/`-m` of it, from any file other than itself. **Unreferenced** means no other tracked file names it. It does not mean dead: many are user-run CLIs documented only in their own docstring. The submodules are empty gitlinks in this worktree, so nothing inside them was checked (see "Not checked").

Part names follow the brief. Two groups the brief does not name are marked `ops` (hardware operation: teleop, record, replay, NUC deploy, bring-up) and `train-ctr` (the Docker/Tillicum training container). Decide where those go; the rest of the plan can follow either way.

## Hardware operation (`ops`)

| File | What it is | Live? |
|---|---|---|
| `_config.sh` | Shell accessors (`cfg`, `cfg_arm`, `cfg_rig`, `cfg_cameras`) over `python -m franka_config` (`_config.sh:12-15`). Named by 20 shell scripts (most `source` it) via `$(dirname "$0")/_config.sh` | live, 21 refs |
| `teleop.sh`, `gello_ee_teleop.sh`, `spacemouse_teleop.sh` | Bimanual teleop wrappers over `lerobot-teleoperate` | live (CLAUDE.md, ENTRYPOINTS.md) |
| `single_arm_teleop.sh` -> `teleop_single_arm.py` | Single-arm teleop; `MODES` table is the one leader/mode pairing (`teleop_single_arm.py`). `.sh` runs `$(dirname "$0")/teleop_single_arm.py` (`single_arm_teleop.sh:57`) | live. `teleop_single_arm.py` is imported bare by `baselines/rollout_common.py:55` and `scripts/lerobot_record_homed_single_arm.py:59` |
| `record_data.sh`, `ee_record_data.sh` | Bimanual GELLO recording (joint / EE) | live |
| `record_data_homed.sh`, `rollout_policy_homed.sh` -> `lerobot_record_homed.py` | Bimanual homed record / rollout | referenced only by each other; no doc names them. Looks unused beside the single-arm versions |
| `single_arm_record_data_homed.sh`, `single_arm_rollout_policy_homed.sh` -> `lerobot_record_homed_single_arm.py` | Single-arm homed record / rollout | live (README, RIGHT_ARM_RIG_HANDOFF.md, TRAIN_AND_EVAL.md, config/control.yaml) |
| `rollout_policy.sh`, `replay.sh` | Bimanual policy rollout, replay one episode | live (README, ENTRYPOINTS.md, `bringup.sh`) |
| `single_arm_replay.sh` | Single-arm replay | unreferenced |
| `replay_dataset.py` | Re-record a dataset on the arm. Imported bare by `real_trajectory_rollout.py:71` and cited by `run_residual.py`, `sysid/excite_panda.py`, `sysid/lerobot_to_hdf5.py`, `lerobot_source.py` | live |
| `filter_noop_actions.py` | Copy a dataset without no-op frames | live (CLAUDE.md, TRAIN_AND_EVAL.md) |
| `strip_depth.py` | Remove depth columns from a dataset; finds `lerobot_edit_dataset.py` at `Path(__file__).parent.parent.parent / "lerobot" / ...` (`strip_depth.py:106`), i.e. a sibling clone of lerobot outside this repo | unreferenced |
| `home_pose.py` | Save/apply `home_poses/<name>.json`, `POSES_DIR = fc.home_poses_dir()` (`home_pose.py:61`) | live (CLAUDE.md, `baselines/rollout_common.py`, `sysid/joint_id.py`) |
| `bringup.sh` | Preflight network, open Desk, start NUC servers, then calls `record_data.sh` etc. | unreferenced (README does not name it) |
| `deploy_nuc_server.sh` | Resolves `torque:` config, copies the server and controller to a NUC. Source dir is `$(dirname ...)/../lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka` (`deploy_nuc_server.sh:38`) | live, 15 refs, **depth-sensitive path** |
| `kill_nuc_server.sh`, `kill_open_fci.sh`, `open_fci.sh` | NUC / FCI port helpers | `open_fci.sh` one doc ref; the two kill scripts unreferenced |
| `local_module_check.sh` | The editable-install recipe (see `packaging-and-config.md`). Not a check despite the name | live (CLAUDE.md, config/README.md) |
| `check_franka_gripper.py` | Time Franka Hand open/close | live (CLAUDE.md) |
| `check_spacemouse.py` | Print raw SpaceMouse channels | live (CLAUDE.md, spacemouse.py) |
| `measure_joint_friction.py` | Per-joint friction measurement; sets `torque.friction.coulomb_nm` | live, 9 refs. ENTRYPOINTS.md lists it under `sysid/` (wrong path today) |
| `calibrate_joint_friction.py` | Equalise `friction_kc_joint` | unreferenced; cites `measure_joint_friction.py` |
| `ee_speed_test.py` | EE_POS parabola speed sweep | unreferenced |
| `openpi_client_franka.py` | OpenPI websocket client; puts `WORKSPACE_ROOT` and the hard-coded `/home/franka/lerobot_ur5e_gello` on `sys.path` (`openpi_client_franka.py:34-38`) | live (CLAUDE.md, config/control.yaml, config/rig.yaml) |
| `osc_check/check_osc_axes.py` | Drive one OSC axis, report commanded vs measured | live |
| `osc_check/check_osc_parity.py`, `check_osc_e2e.py` | Diff `osc_torque_controller` against robosuite's osc (loads robosuite out of `multi-fast/`) | live (CLAUDE.md, OSC_TORQUE_STACK.md). Offline, so they fit `tests` as well as `ops` |

## Camera calibration (`calibration`)

| File | What | Live? |
|---|---|---|
| `check_camera_calibration.py` | Live FRAMOS point clouds in world frame as Plotly HTML | unreferenced |
| `capture_framos.py` | Manual FRAMOS RGB capture, standalone | unreferenced |

(`frames/camera/*.py` is the other half; see `MAP.md`.)

## Shared diffusion recipe (`recipe`)

| File | What | Live? |
|---|---|---|
| `train_pipeline.py` | One recording -> three policies from `pipelines/*.yaml`. `_REPO_ROOT = Path(__file__).resolve().parent.parent` (`train_pipeline.py:67`); hardcodes `scripts/training/lerobot_train_recipe.py` (`:74`) and `scripts/prepare_baseline_datasets.py` (`:232`); re-launches itself with `Path(__file__)` (`:440`) | live (pipelines yaml, README, ENTRYPOINTS) |
| `prepare_baseline_datasets.py` | One recording -> sysid / SAIL / B-Spline HDF5 | live, 14 refs |
| `training/lerobot_train_recipe.py` | `lerobot-train` on the shared recipe. `parents[2]` (`:41`); path to `baselines/bspline_policy/diffusion_policy/...ema_model.py` (`:57`) | live, 13 refs incl. 4 tillicum files and `train_pipeline.py` |
| `training/lerobot_train_chunkrel.py` | Same, with chunk-relative actions; does `import lerobot_train_recipe` bare (`:30`) so it needs its own directory on `sys.path` | live (cited by `residual_wrapper/policy_wrapper.py`) |
| `training/train_diffusion.sh` | Wrapper over the recipe | live (README, tillicum) |
| `training/train_diffusion_chunkrel.sh` | Wrapper over chunkrel | unreferenced |
| `training/train_act.sh` | ACT training wrapper; differs from `scripts/train.sh` | unreferenced |
| `train.sh` | Generic `lerobot-train` wrapper. Differs from the top-level `train.sh` that the Dockerfile copies | named in CLAUDE.md; the Dockerfile and `train_multigpu.sh` mention the name `train.sh`, but the Dockerfile copies the top-level `train.sh` (`Dockerfile:91`), not this one |
| `setup_baseline_envs.sh` | Builds `.venv-sail`, `.venv-bspline` under the repo root (`:26,66,93`) | live, 11 refs; the tillicum Dockerfile COPYs and runs it by path (`Dockerfile:28,34`) |
| `check_policy_server.py`, `_wait_policy_server.py` | Preflight and wait for a baseline policy server | live; `_wait_policy_server.py` is run by path from `bspline_rollout.sh:70`, `sail_rollout.sh:76`, `libero_rollout.sh:115`, `tillicum/dp_server.sh:43`, and copied by `tillicum/sync.sh:48` |
| `check_rtc_sampler.py` | RTC sampler on a real checkpoint | live |

## Rollouts (`rollouts`)

| File | What | Live? |
|---|---|---|
| `sail_rollout.sh`, `bspline_rollout.sh` | Launch policy server in the baseline venv, then `python -m baselines.{sail,bspline}_bridge.rollout`. Compute `REPO_ROOT=$(dirname $0)/..` (`sail_rollout.sh:26`) | live |
| `libero_rollout.sh` | LIBERO sim rollout; `REPO_ROOT` (`:24`), `SIM_PYTHON` under `multi-fast/.venv` (`:25`) | live (also called by `baselines/libero_bridge/evaluate.py:40`) |
| `real_reach_rollout.py` | Analytic reach policy on the real arm. Imported bare by `residual_wrapper/reach_residual.py:43`, `scripts/real_trajectory_rollout.py:70`, `check_real_reach_offline.py:36` | live |
| `real_trajectory_rollout.py` | Dataset episode as real-side trajectory records | live |
| `results_json_to_hdf5.py` | Legacy `results.json` -> episode HDF5 | live (docs only) |
| `package_real_eval.py` | Bundle a task's real eval into a zip. Imports `rollout_report`, `rollout_summary` bare (`:49-50`) | live |
| `collect_rollout_report.sh` | Gather report PNGs and videos; calls `rollout_report.py` and `rollout_summary.py` by `$REPO_ROOT/scripts/...` (`:19,21`) | live (docs) |
| `rollout_summary.py` | Compare runs filed under one task | live, 12 refs (called from `baselines/libero_bridge/evaluate.py:70`) |
| `compare_residual_rollouts.py` | Real rollouts vs demonstrations; imports `compare_real_libero_demos` bare (`:54`) | unreferenced |
| `compare_real_libero_demos.py` | Overlay real dataset on LIBERO demos | referenced only by the one above |

## Visualization (`viz`)

| File | What | Live? |
|---|---|---|
| `plot_episodes.py` | Animated Plotly HTML for a run, optionally with sim overlay. Imported bare by `real_reach_rollout.py:128` and `check_reach_compare_offline.py:27` | live, 8 refs |
| `plot_dataset_coverage.py` | Coverage figure for an episode HDF5 | live |
| `plot_joint_saturation.py` | Reads `joint_saturation.npz` that `run_residual.py:988-990` writes | unreferenced |
| `rollout_report.py` | PNG summary sheets for sweeps (1278 lines) | live |
| `combine_aggregates.py` | Merge sysid aggregate HDF5s (sysid output) | unreferenced; belongs near `sysid/aggregate_viz.py` |
| `visualize_episode.py` / `.sh` | Rerun viewer for a LeRobot episode | `.py` called by `.sh`; `.sh` unreferenced |

## Tests / offline checks (`tests`)

These run with no hardware (they are the `check_*_offline` family plus the doc check). They are in `scripts/`, not `tests/`, today.

| File | What | Live? |
|---|---|---|
| `check_baseline_rollout_offline.py` | Both baseline rollout loops with fakes (1359 lines) | live |
| `check_residual_executor_offline.py` | `run_residual.py`'s executor against a fake arm; imports `env_wrapper`, `reach_residual`, `run_residual`, `policy_wrapper`, `viz` bare (`:30-35`) | live (CLAUDE.md) |
| `check_reach_compare_offline.py`, `check_real_reach_offline.py`, `check_reach_workspace.py` | Reach path, no hardware | live (REACH_PORT.md etc.) |
| `check_libero_sim_rollout.py` | Replay LIBERO demos through the sim rollout; needs `multi-fast/.venv` | live |
| `check_doc_refs.py` | Resolves `file#L<n>` markdown links; `DEFAULT_DOCS = ("baselines/LIBERO_SIM.md", "baselines/README.md", "ENTRYPOINTS.md")` and `_REPO_ROOT` from `parent.parent` (`check_doc_refs.py:21-22`) | live; fails 34 today only because `multi-fast` is empty here |

## Counts

75 files. Unreferenced by any other file: `bringup.sh`, `calibrate_joint_friction.py`, `capture_framos.py`, `check_camera_calibration.py`, `combine_aggregates.py`, `compare_residual_rollouts.py`, `ee_speed_test.py`, `kill_nuc_server.sh`, `kill_open_fci.sh`, `plot_joint_saturation.py`, `single_arm_replay.sh`, `strip_depth.py`, `visualize_episode.sh`, `training/train_act.sh`, `training/train_diffusion_chunkrel.sh`. Referenced only by their sibling: `lerobot_record_homed.py`, `record_data_homed.sh`, `rollout_policy_homed.sh`, `compare_real_libero_demos.py`, `visualize_episode.py`. Do not delete any of these on this evidence alone; they are CLIs a person types.

## Not checked

Whether any unreferenced script is used from the user's shell history, other machines (NUCs, Tillicum), or the three submodules. Script behaviour was read from docstrings and the first lines, not run.
