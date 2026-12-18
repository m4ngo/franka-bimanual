# Map: how code finds other code (sys.path, path arithmetic, bare imports)

Checked against: `37f9fb0` (origin/main, 2026-12-18). Covers: every `*.py`, `*.sh`, `*.slurm` outside `multi-fast/`, `baselines/sail/`, `baselines/bspline_policy/` (those are empty gitlinks in this worktree).

## The one idea

Nothing here is a package except the six `lerobot_*` / `franka_config` projects (editable installs). Everything else (`scripts/`, `residual_wrapper/`, `sysid/`, `tests/`, `baselines/`) is found by putting a directory on `sys.path` from the file's own location. Two styles:

1. **Repo root on the path**, then `from baselines.x import y`, `from sysid.lerobot_to_hdf5 import ...`. Works because `baselines/` has `__init__.py` (and its four `*_bridge/` too) and `sysid/` is an implicit namespace package (no `__init__.py`).
2. **A sibling directory on the path**, then a bare `import env_wrapper`, `from viz import ...`, `import teleop_single_arm`. This is how `scripts/`, `residual_wrapper/`, `sysid/` and `tests/` import each other. None of them has `__init__.py`.

Flow of a typical entry point, e.g. `python scripts/plot_episodes.py <run>`:

```
script starts
  -> _ROOT = Path(__file__).parent.parent            (plot_episodes.py:33)
  -> sys.path.insert(0, _ROOT) and (0, _ROOT/"multi-fast")   (:34-36)
  -> import franka_config            (installed package)
  -> from utils.sysid import episode_hdf5      (resolved through multi-fast/ on the path, :39)
  -> run
```

Moving a file one level deeper or shallower silently changes what `.parent.parent` or `parents[n]` points at. Nothing fails until the import runs.

## A. sys.path edits (79 lines in 63 files; a few are docstring or comment lines)

Grouped by what they put on the path. `R` = repo root, `MF` = `R/multi-fast`.

| Group | Files (first site) | Puts on path |
|---|---|---|
| `baselines/` bridges and helpers (30) | `common.py:15`; `bspline_bridge/{dataset:17,policy_server:36,rollout:56,train:41}`; `sail_bridge/{dataset:18,gripper_labels:32,policy_server:50,robomimic_train:31,rollout:60,train:46}`; `dp_bridge/policy_server:44`; `libero_bridge/{collect_pi05:42,dataset:39,evaluate:30,train:35,import_eval_distill:28,rollout:51}`; `rollout_common.py:35` (R and `R/scripts`); `rollout_viz.py:27` and `:63` (R, and `R/residual_wrapper` inside `render_run`) | R, plus `R/franka_config` in 3 files (`import_eval_distill:27`, `libero_bridge/rollout:50`, `scripts/check_libero_sim_rollout:37`), plus MF in `libero_bridge/{pi05:57,72, sim_env:72,110}` |
| `baselines/bspline_bridge/dataset_len.py:20` | `baselines/bspline_policy/bspline_policy` and its `diffusion_policy` sibling | upstream submodule dirs |
| `residual_wrapper/` (4) | `check_ee_vel:19` (own dir), `policy_wrapper:35` (R) and `:179` (MF), `reach_residual:33` (loops over `scripts`, `multi-fast`, `multi-fast/stable-baselines3`, `.` from R, `:30-33`), `run_residual:73` (R) | own dir, R, MF, SB3 |
| `scripts/` (24) | R only: `check_baseline_rollout_offline:38`, `check_policy_server:33`, `check_reach_workspace:17`, `check_rtc_sampler:30`, `filter_noop_actions:48`, `prepare_baseline_datasets:21`, `replay_dataset:62`, `rollout_report:55`, `rollout_summary:30`, `teleop_single_arm:30`, `train_pipeline:68`, `training/lerobot_train_recipe:42`, `real_trajectory_rollout:60`. R and MF: `check_real_reach_offline:24-25`, `plot_dataset_coverage:40-41`, `plot_episodes:34,36`, `real_reach_rollout:26-27`, `results_json_to_hdf5:26-27`. R and `R/scripts`: `check_reach_compare_offline:21-22`, `package_real_eval:46-47`. `R/residual_wrapper` + R: `check_residual_executor_offline:27-28`. Other: `plot_joint_saturation:25` (puts the robot project root `R/lerobot_robot_bimanual_franka` on the path so `lerobot_robot_bimanual_franka.franka_jacobian` imports; redundant with the editable install, but it names the folder), `openpi_client_franka:37` (R and a hard-coded `/home/franka/lerobot_ur5e_gello`), `check_libero_sim_rollout:39`, `collect_rollout_report.sh:27` (embedded python) | see left |
| `sysid/` (11) | `aggregate_viz:21`, `viz:23` (own dir); `collect_to_episodes:42`, `merge_episodes:25` (MF); `excite_panda:94-95`, `lerobot_to_hdf5:80-81` (R and MF); `tune:34` (R); `sysid.py:101` (`R/residual_wrapper`) | own dir, R, MF, residual_wrapper |
| `tests/` (3) | `test_grippers:25`, `test_osc_stack:39` (R), `test_spacemouse_action:22-23` (R and own dir) | R, own dir |
| Shell | `PYTHONPATH=franka_config` only in docstring usage lines of `sysid/delta_sweep.py:5` and `sysid/joint_id.py:5`; `baselines/tillicum/Dockerfile.eval:92` sets `PYTHONPATH=/opt/franka_ws/franka_config` | no other shell script exports `PYTHONPATH` |

So `franka_config` itself is put on a path by hand in 4 places (those above, plus Dockerfile.eval): that is the `multi-fast/.venv` case, where the project is not installed. See `packaging-and-config.md`.

## B. Path arithmetic outside `sys.path` lines

Files that compute a sibling's location from `__file__` or `$0`, and what depth they assume.

| Where | Assumes | Finds |
|---|---|---|
| `baselines/interpreters.py:23-30` | file in `baselines/` | `R/.venv-sail`, `R/.venv-bspline`, `R/.venv` |
| `baselines/bspline_bridge/train.py:40,51,53-54` | file in `baselines/bspline_bridge/` | `R/baselines/bspline_policy/bspline_policy`, `bspline_train.py`, `dataset_len.py` |
| `baselines/bspline_bridge/bspline_train.py:29-30` | file in `baselines/bspline_bridge/` | `baselines/bspline_policy/bspline_policy`, loaded with `spec_from_file_location` (`:35`) |
| `baselines/bspline_bridge/policy_server.py:40-41` | same | upstream project dir, loaded by `spec_from_file_location` (`:57`) |
| `baselines/sail_bridge/train.py:45,56,62` | file in `baselines/sail_bridge/` | `R/baselines/sail`, `robomimic_train.py` |
| `baselines/libero_bridge/{pi05:33, sim_env:36, collect_pi05:40,65}` | depth 3 | `R/multi-fast`, `multi-fast/scripts/libero/regenerate_libero_dataset.py` (loaded by path because "both repos have a `scripts/`", `collect_pi05.py:63`) |
| `baselines/libero_bridge/evaluate.py:40,70,72,194` | depth 3 | runs `R/scripts/libero_rollout.sh` and `R/scripts/rollout_summary.py` as subprocesses |
| `baselines/libero_bridge/train.py:241` | depth 3 | `cwd=R` for subprocess |
| `baselines/run_record.py:51,139` | `baselines/` | `R` for `git_state` |
| `baselines/rollout_viz.py:26` | `baselines/` | `R/residual_wrapper` |
| `residual_wrapper/policy_wrapper.py:33,44` | `residual_wrapper/` | `R`, `R/multi-fast` |
| `residual_wrapper/run_residual.py:73,86,1008` ; `run_reach.py:659`; `run_residual_openpi.py:99` | `residual_wrapper/` | `R`, `R/multi-fast/cfg/plant`, default `R/best.pt` |
| `residual_wrapper/reach_residual.py:31` | `residual_wrapper/` | `R` |
| `sysid/_viz.py:18,21` | `sysid/` | `R/lerobot_teleoperator_gello/lerobot_teleoperator_gello/franka_fk.py`, loaded by path (hard-wires the package folder layout) |
| `sysid/excite_panda.py:115` | `sysid/` | `sysid/specs/` |
| `sysid/sysid.py:100-101,903-905` | `sysid/` | `R/residual_wrapper`; finds the OSC module's own directory from `osc_mod.__file__` |
| `lerobot_robot_bimanual_franka/.../real_reach_geometry.py:31-32` | `parents[2]` from a file at depth 3 in the project | `R/multi-fast/utils/envs/reach_sampling.py` (loaded by path). **Breaks if the package moves down or up one level** |
| `lerobot_robot_bimanual_franka/.../pylibfranka_server.py:180` | sibling file in the same folder | `pylibfranka_control.py` |
| `tests/test_osc_stack.py:37,1667` | `tests/` | `R`, and a file under `R` via `.parent.parent` |
| `tests/test_spacemouse_action.py:21` | `tests/` | `R` |
| every `scripts/*.py` in the list at section A | `scripts/` | `R` via `.parent.parent` |
| `scripts/training/lerobot_train_recipe.py:41,57`; `lerobot_train_chunkrel.py` | `parents[2]` (depth 2 from root) | `R`, `R/baselines/bspline_policy/diffusion_policy/.../ema_model.py` |
| `scripts/train_pipeline.py:67,74,232,412,440` | `scripts/` | `R`; hard-codes the strings `scripts/training/lerobot_train_recipe.py` and `scripts/prepare_baseline_datasets.py` |
| `scripts/openpi_client_franka.py:34` | `parents[1]` | `R` |
| `scripts/check_doc_refs.py:21,59-61` | `scripts/` | `R`, and the three default docs |
| `scripts/strip_depth.py:106` | `scripts/` | a sibling clone `R/../lerobot/src/lerobot/scripts/lerobot_edit_dataset.py` |
| Shell: `REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"` | `scripts/` | `bspline_rollout.sh:28`, `collect_rollout_report.sh:14`, `libero_rollout.sh:24`, `sail_rollout.sh:26`, `setup_baseline_envs.sh:26`; `deploy_nuc_server.sh:38` uses the same `..` plus a path into the robot project folder |
| Shell: `$(dirname "$0")/_config.sh` | same directory | 20 scripts in `scripts/` |
| Shell: `$(dirname "$0")/<script>.py` | same directory | `record_data_homed.sh:23`, `rollout_policy_homed.sh:21`, `single_arm_record_data_homed.sh:39`, `single_arm_rollout_policy_homed.sh:26`, `single_arm_teleop.sh:57`, `visualize_episode.sh:12`, `training/train_diffusion.sh:16`, `training/train_diffusion_chunkrel.sh:15`; `_wait_policy_server.py` by `$(dirname "$0")` in the 3 rollout scripts |
| `baselines/tillicum/sync.sh:22` | `$(dirname "$0")/../..` = R | copies named files from R into a staging dir (`:42-56`), see section D |
| `franka_config/franka_config/_loader.py:25-30,66-70` | see below | finds `config/` |

## C. Bare imports between directories (the real dependency graph)

Arrows mean "imports". Only cross-directory edges; the file and line are the first site.

```
scripts/*  ---------------------------------------------> baselines/*  (run_record, rollout_common, force_log, rollout_viz, bridges, diffusion_recipe, zmq_client, policy_math, common, train_common, lerobot_inference)
residual_wrapper/*  ------------------------------------> baselines/{force_log, lerobot_inference, rollout_common, run_record}   (`reach_residual:44`, `run_residual`, `policy_wrapper`)
baselines/rollout_common.py:55  ---> scripts/teleop_single_arm       (bare)
baselines/rollout_viz.py:67     ---> residual_wrapper/viz            (bare `from viz import`)
baselines/common.py:28          ---> sysid/lerobot_to_hdf5           (`from sysid.lerobot_to_hdf5 import leading_trim`)
residual_wrapper/reach_residual.py:43 ---> scripts/real_reach_rollout  (bare)
scripts/check_residual_executor_offline.py:30-35 ---> residual_wrapper/{env_wrapper, reach_residual, run_residual, policy_wrapper, viz}
sysid/sysid.py:126              ---> residual_wrapper/env_wrapper
scripts/{prepare_baseline_datasets, replay_dataset}.py ---> sysid/lerobot_to_hdf5
scripts/real_trajectory_rollout.py:70-71 ---> scripts/real_reach_rollout, scripts/replay_dataset
scripts/lerobot_record_homed_single_arm.py:59 ---> scripts/teleop_single_arm
scripts/{package_real_eval, check_reach_compare_offline, compare_residual_rollouts}.py ---> scripts/{rollout_report, rollout_summary, plot_episodes, compare_real_libero_demos}
tests/test_spacemouse_action.py:26 ---> tests/test_osc_stack
everything with `multi-fast` on the path ---> multi-fast/{utils.base_policy_utils, utils.sysid.episode_hdf5, utils.sysid.gains, utils.envs.*, utils.distill.policy}
```

Cycles that a naive "one folder per part" split will hit:

- `scripts` <-> `baselines`: `baselines/rollout_common.py:55` needs `scripts/teleop_single_arm`; `scripts/*` import `baselines.*` everywhere.
- `residual_wrapper` <-> `scripts`: `reach_residual.py:43` needs `real_reach_rollout`; `check_residual_executor_offline.py` needs the wrapper modules.
- `residual_wrapper` <-> `baselines`: `rollout_viz.py:67` needs `residual_wrapper/viz`; `run_residual.py` needs `baselines.force_log`, `rollout_common`, `run_record`.
- `baselines` -> `sysid` (`common.py:28`) and `sysid` -> `residual_wrapper` (`sysid.py:126`).

**Name collision:** `viz` is a bare module name in two places: `residual_wrapper/viz.py` (imported as `from viz import ...` by 6 files: `baselines/rollout_viz:67`, `residual_wrapper/{plot_policy_pcd:18,reach_residual:47,run_reach:21,run_residual:70,run_residual_openpi:218}`, and `scripts/check_residual_executor_offline:35`) and `sysid/viz.py` (imported by nobody bare; it imports `_viz`). Which one a `from viz import` gets depends on what is first on `sys.path`. `sysid/_viz.py` is a third, different module. Any rename or move must keep these three apart.

Also: `multi-fast` has its own top-level `scripts/` and `utils/` and `cfg/`; `collect_pi05.py:63` already loads by path to avoid `scripts` clashing. If a new top-level folder is named `scripts`, `utils` or `cfg`, it will clash on a path that has `multi-fast` ahead of it.

## D. Staged / copied by name (breaks on move, silently)

- `baselines/tillicum/sync.sh:42-56` copies, by explicit path, `baselines/{__init__,diffusion_recipe,train_common,run_record,lerobot_inference}.py`, `baselines/dp_bridge/{__init__,policy_server}.py`, `baselines/libero_bridge/{__init__,sim_env}.py`, `scripts/training/lerobot_train_recipe.py`, `scripts/_wait_policy_server.py`, `config/*.yaml`, four files from `lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/` (`ee_state`, `ee_kinematics`, `franka_fk`, `lerobot_source`), and `franka_config/franka_config/*.py`. It then builds a flat stage dir.
- `baselines/tillicum/submit_diffusion_train.sh:56-59` checks that `scripts/training/lerobot_train_recipe.py`, `baselines/diffusion_recipe.py`, the upstream `ema_model.py`, `lerobot_robot_bimanual_franka/ee_state.py`, `franka_config/__init__.py`, `config/control.yaml` exist under `$FRANKA_SRC`. The last three use the flat staged layout, not the repo layout.
- `baselines/tillicum/dp_server.sh:36-43` runs `/opt/franka_ws/baselines/dp_bridge/policy_server.py` and `/opt/franka_ws/scripts/_wait_policy_server.py`; `train_diffusion.slurm:88` runs `/opt/franka_ws/scripts/training/lerobot_train_recipe.py`; `eval_libero.slurm:65` and `train_libero.slurm:64` run `python -m baselines.libero_bridge.{evaluate,train}`.
- `baselines/tillicum/Dockerfile.eval:84-87` `COPY config/`, `franka_config/`, `scripts/`, `baselines/`; `:80-83` copies four `multi-fast` subdirs; `Dockerfile.eval.dockerignore:4-6` allow-lists `franka_config`, `multi-fast`; `:12` ignores `scripts/old` (a dir that does not exist in the repo).

## E. How `franka_config` finds `config/` and `home_poses/`

`franka_config/franka_config/_loader.py`:

1. `$FRANKA_CONFIG_DIR`, if set and it holds `world.yaml` (`:35-44`).
2. Else walk up from `_loader.py`'s own location, looking for a `config/world.yaml` in each parent (`:25-27,46-54`); then `~/franka_ws/config`; then the CWD and its parents.
3. `repo_root()` is `config_dir().parent` (`:68-70`).

Consumers of `repo_root()`: `schema.py:171` (`home_poses_dir() = repo_root() / arms.home_poses.dir`, config value `home_poses`, `config/arms.yaml:46-49`) and `frames/camera/camera_calibration.py:84` (`repo_root() / calibration.paths.root`, value `frames/camera`, `config/calibration.yaml:65`). `config/cameras.yaml:64,109,133` also hold `source: frames/camera/cam_N_matrices.txt`, resolved relative to the repo root.

Consequences:

- Moving `franka_config/` to a deeper folder still finds `config/` as long as `config/` stays on one of its ancestors' direct children (it walks every ancestor). Moving `config/` anywhere other than a direct child of an ancestor of `franka_config/`, or of `~/franka_ws`, breaks it unless `FRANKA_CONFIG_DIR` is set.
- `repo_root()` means "parent of config/". If `config/` moves into a subfolder, `home_poses/` and `frames/camera` are looked up under that subfolder, not the repo root. The two config values (`home_poses`, `frames/camera`) and `repo_root()` must move together.
- `~/franka_ws` is hard-wired (`_loader.py:29`) as a fallback, and appears in `Dockerfile`/docs as the deployment path.
- The NUC does not use this loader; it reads a generated `nuc_control_config.py` (CLAUDE.md "Getting config onto the NUC"; `deploy_nuc_server.sh`).

## Not checked

Submodule code (`multi-fast`, `baselines/sail`, `baselines/bspline_policy`): they were not present to read, so imports they make back into this repo (for example `import franka_config` or `from baselines...` in `multi-fast`) are unknown. Each count above came from `grep -n`, not from running the code. Line numbers are right as of `37f9fb0`.
