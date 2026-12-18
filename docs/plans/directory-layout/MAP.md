# MAP: directory-layout

Checked against `37f9fb0` (origin/main, 2026-12-18), worktree branch `wc/5a7bb31fa919`. Detail lives in four area maps; this file is the short version plus what is specific to this change.

- [`docs/maps/scripts-inventory.md`](../../maps/scripts-inventory.md): all 75 files under `scripts/`, part and liveness.
- [`docs/maps/path-coupling.md`](../../maps/path-coupling.md): every `sys.path` edit, path-arithmetic site, the cross-directory import graph, how `config/` is found.
- [`docs/maps/packaging-and-config.md`](../../maps/packaging-and-config.md): installs, interpreters, Dockerfiles, `.vscode`, submodules, `pipelines/`, docs and `check_doc_refs.py`.

## How the code is held together today

Nothing outside six small projects is a package. Everything else is a folder of scripts that finds its neighbours at run time:

```
python scripts/X.py                          (CWD usually repo root)
  -> sys.path.insert(<file>.parent.parent)       repo root, so `baselines.*`, `sysid.*` import
  -> sys.path.insert(<root>/multi-fast)          so `utils.*` (from the submodule) imports
  -> bare `import env_wrapper` / `from viz import` / `import teleop_single_arm`
        (works only if that sibling's folder is also on sys.path)
  -> import franka_config                        installed editable; finds <ancestor>/config/*.yaml
  -> import lerobot_robot_bimanual_franka ...    installed editable
```

The six installed projects (`franka_config`, `lerobot_camera_arv`, `lerobot_camera_framos`, `lerobot_robot_bimanual_franka`, `lerobot_teleoperator_gello`, `lerobot_teleoperator_spacemouse`) are installed by name from `scripts/local_module_check.sh`. `scripts/`, `baselines/`, `residual_wrapper/`, `sysid/`, `tests/`, `frames/` are not installed. 79 `sys.path` lines in 63 files, plus dozens of `Path(__file__).parent...` and `$(dirname "$0")/..` sites (listed in `path-coupling.md` section B), hold that together (details in `path-coupling.md`).

## Top-level inventory and the part each belongs to

`ops` and `train-ctr` are my labels for groups the brief does not name; see `scripts-inventory.md`.

| Top-level entry | Part | Note |
|---|---|---|
| `franka_config/`, `lerobot_robot_bimanual_franka/`, `lerobot_teleoperator_gello/`, `lerobot_teleoperator_spacemouse/`, `lerobot_camera_arv/`, `lerobot_camera_framos/` | robot interfaces | six installable projects, each `<project>/<project>/` nested; gello and spacemouse also have a root-level `__init__.py` shim |
| `config/` (10 files), `home_poses/` (4 JSON) | config | `home_poses` is named by `config/arms.yaml:46-49` and resolved by `repo_root()` |
| `frames/camera/` (3 .py, 2 matrices .txt) | camera calibration | `config/cameras.yaml:64,109,133` and `calibration.yaml:65` point into it |
| `baselines/{diffusion_recipe,train_common,common,interpreters,lerobot_inference}.py`, `baselines/{sail,bspline,dp}_bridge/` (train + policy server parts), `baselines/{sail,bspline_policy}` (submodules), `pipelines/`, `scripts/training/`, `train_pipeline.py`, `prepare_baseline_datasets.py`, `setup_baseline_envs.sh` | diffusion recipe | |
| `baselines/tillicum/`, `Dockerfile`, `train.sh`, `train_multigpu.sh`, `train_diffusion_multigpu.sh`, `train_act_4gpu.slurm`, `requirements.txt`, `docker_instruct.md` | `train-ctr` | cluster and container; root Dockerfile COPYs the three top-level `.sh` by name |
| `residual_wrapper/` (14 files), `baselines/{rollout_common,run_record,force_log,policy_math,zmq_client}.py`, `baselines/*_bridge/{rollout,...}.py`, `baselines/libero_bridge/`, `scripts/*rollout*`, `real_*`, `replay_dataset.py` | rollouts | |
| `sysid/` (24 files incl. `outputs/20260716_211100_sim_rotation_only/run.json`, `specs/*.json`), `multi-fast` (submodule) | sysid | `scripts/measure_joint_friction.py`, `calibrate_joint_friction.py` belong here too |
| `residual_wrapper/viz.py`, `sysid/{_viz,viz,aggregate_viz}.py`, `baselines/rollout_viz.py`, `scripts/plot_*`, `rollout_report.py`, `rollout_summary.py`, `visualize_episode.*` | visualization | |
| `tests/` (4 files), `scripts/check_*_offline.py`, `scripts/osc_check/`, `scripts/check_doc_refs.py` | tests | |
| `scripts/` teleop, record, replay, NUC deploy, bring-up | `ops` | not in the brief's list (robot interfaces is the nearest) |
| `README.md`, `CLAUDE.md`, `ENTRYPOINTS.md`, `EPISODE_HDF5.md`, `NEW_DIFFUSION_POLICY_ARCH.md`, `OSC_TORQUE_STACK.md`, `REACH_PORT.md`, `RIGHT_ARM_RIG_HANDOFF.md`, `STUDENT_INPUT_PARITY.md`, `TRAIN_AND_EVAL.md`, `baselines/*.md` | docs | all name paths; `CLAUDE.md` has a package-layout tree and a scripts table |
| `.gitmodules`, `.gitignore`, `.python-version`, `pyproject.toml`, `.vscode/settings.json` | repo infra | root `pyproject.toml` is a pinned dependency list, not a package |

## Three things that matter for this change

**1. The parts are not independent; they form cycles.** The folder a file moves to decides which direction the import goes.
- `baselines/rollout_common.py:55` imports `scripts/teleop_single_arm`; `scripts/*` import `baselines.*`.
- `baselines/rollout_viz.py:67` imports `residual_wrapper/viz`; `residual_wrapper/run_residual.py` imports `baselines.{force_log,rollout_common,run_record,lerobot_inference}`.
- `residual_wrapper/reach_residual.py:43` imports `scripts/real_reach_rollout`.
- `baselines/common.py:28` imports `sysid/lerobot_to_hdf5`; `sysid/sysid.py:126` imports `residual_wrapper/env_wrapper`.
- `baselines/{sail,bspline}_bridge/` each hold training, policy server and rollout together, so a split by part cuts through each bridge. `baselines/libero_bridge/` spans sim rollout, dataset conversion and training.
Some of these need a shared home (force logging and run bookkeeping are used by both the rollouts and the real-arm scripts), or the plan must accept a cross-part import. This is a design decision for the plan, not something the code settles.

**2. Depth-sensitive paths break silently on a move** (nothing raises until that line runs). The ones that cross a part boundary or go into a submodule:
- `lerobot_robot_bimanual_franka/.../real_reach_geometry.py:31` `parents[2] / "multi-fast"`.
- `baselines/**` `parent.parent.parent` / `parent.parent` to find the repo root (about 30 files), `baselines/interpreters.py:23` for the `.venv*` dirs, `baselines/bspline_bridge/train.py:51`, `sail_bridge/train.py:56`, `libero_bridge/{pi05:33, sim_env:36, collect_pi05:65, evaluate:40,70}`.
- `scripts/training/lerobot_train_recipe.py:41,57` (`parents[2]`, path into the bspline submodule).
- `scripts/train_pipeline.py:74,232`: strings naming two other scripts.
- `scripts/deploy_nuc_server.sh:38`: `$(dirname ...)/../lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka`.
- `sysid/_viz.py:21`: the gello package's `franka_fk.py` by path.
- `residual_wrapper/run_residual.py:86`: `multi-fast/cfg/plant`.
- Five shell scripts with `REPO_ROOT=$(dirname $0)/..` and the `$(dirname "$0")/_config.sh` source line in 20 scripts.
- `baselines/tillicum/sync.sh:42-56`, `submit_diffusion_train.sh:56-59`, `dp_server.sh:36-43`, `train_diffusion.slurm:88` and both Dockerfiles name repo paths explicitly. Those run on another machine, so a test on the workstation will not catch a break there.

**3. `config/` is found by walking up from `franka_config`'s own location, and `repo_root()` means "parent of `config/`".** `home_poses/` and `frames/camera/` are resolved against that, as strings in YAML. Keeping `config/` as a direct child of a directory that is an ancestor of `franka_config/` keeps it working; moving `config/` deeper, or moving only one of `config/`, `home_poses/`, `frames/camera/`, breaks the other two silently (`_loader.py:25-70`, `schema.py:171`, `camera_calibration.py:84`). `FRANKA_CONFIG_DIR` overrides. The NUC does not use this loader.

## Live entry points to keep working

Taken from `CLAUDE.md`'s scripts table and `ENTRYPOINTS.md`. Referenced by two or more other files, so they are the ones to test after a move:

teleop and record: `teleop.sh`, `gello_ee_teleop.sh`, `spacemouse_teleop.sh`, `single_arm_teleop.sh` (-> `teleop_single_arm.py`), `record_data.sh`, `ee_record_data.sh`, `single_arm_record_data_homed.sh` (-> `lerobot_record_homed_single_arm.py`), `replay.sh`, `replay_dataset.py`, `home_pose.py`, `deploy_nuc_server.sh`.
training: `train_pipeline.py start`, `prepare_baseline_datasets.py`, `training/lerobot_train_recipe.py`, `setup_baseline_envs.sh`, `python -m baselines.{sail,bspline}_bridge.{train,rollout}`.
rollouts: `sail_rollout.sh`, `bspline_rollout.sh`, `libero_rollout.sh`, `residual_wrapper/run_residual.py`, `real_reach_rollout.py`, `real_trajectory_rollout.py`, `rollout_summary.py`.
viz: `plot_episodes.py`, `plot_dataset_coverage.py`, `python -m baselines.rollout_viz`.
sysid: `sysid/{sysid,tune,excite_panda,lerobot_to_hdf5,merge_episodes}.py`.
checks: `python tests/test_osc_stack.py`, `tests/test_spacemouse_action.py`, `tests/test_grippers.py`, `scripts/check_*_offline.py`, `osc_check/check_osc_parity.py`, `scripts/check_doc_refs.py`.

`tests/` has no runner config: no pytest settings, no `conftest.py` (none tracked); each file is run as `python tests/<file>.py` (`CLAUDE.md` "Tests"). `tests/test_spacemouse_action.py:26` imports from `tests/test_osc_stack.py` bare.

## Things that are wrong or will not work as stated

- **Submodules are empty in this worktree.** `multi-fast/`, `baselines/sail/`, `baselines/bspline_policy/` have no files (`ls multi-fast` is empty). `scripts/check_doc_refs.py` reports 34 problems here and `osc_check/check_osc_parity.py`, `tests/test_osc_stack.py:74`, every `utils.*` import and the whole `libero_bridge` cannot run until `git submodule update --init`. A verifier on this worktree will see failures that are not from the move; the baseline run must be taken first.
- **No way to run the checks that need the sim from this checkout.** The sim half (`multi-fast/.venv`) is not built here (not checked, but `Dockerfile.eval:56-58` builds it only in the Tillicum image).
- `ENTRYPOINTS.md` lists `measure_joint_friction.py` among `sysid/` scripts; it is in `scripts/`. `baselines/tillicum/Dockerfile.eval.dockerignore:12` ignores `scripts/old`, which does not exist. `submit_diffusion_train.sh:58` checks `lerobot_robot_bimanual_franka/ee_state.py`, which exists only in the flat layout `sync.sh:51-56` stages, not in the repo tree.
- Repo law: no `CONTRIBUTING.md`, `.github/CONTRIBUTING.md` or `docs/CONTRIBUTING.md` is tracked and the brief names no configured file, so repo law does nothing here. `CLAUDE.md` still asks for sparse files, no emojis and no extra docs; new docs under `docs/` are wheelchair's own.
- `scripts/plot_joint_saturation.py:25`, `openpi_client_franka.py:37`, `strip_depth.py:106` use hard-coded paths outside the repo (`/home/franka/lerobot_ur5e_gello`, `../lerobot` clone); a move does not make these worse, but they will not become proper imports.
- The `viz` name is shared by `residual_wrapper/viz.py` and `sysid/viz.py` (and `sysid/_viz.py` is a third module); whichever is first on `sys.path` wins a bare `from viz import`. Any new layout that adds both folders to one `sys.path` will pick wrongly.
- `README.md` contains plaintext machine passwords. Not part of this change; do not copy it into new docs.

## Installing scripts as packages: what it needs (short; see `packaging-and-config.md`)

`__init__.py` or a pyproject `packages.find` for each moved folder (today only `baselines/` and its four bridges have `__init__.py`); package names that are valid Python and do not clash with `multi-fast`'s top-level `scripts/`, `utils/`, `cfg/`; replacing ~40 bare sibling imports with qualified ones; and a decision for the three interpreters that cannot import lerobot or franka_config (`multi-fast/.venv`, `.venv-sail`, `.venv-bspline`): install the workspace into each with `--no-deps -e`, or keep their server entry points launched by `python -m` from the repo root. The NUC copies (`pylibfranka_*.py`, `osc_torque_controller.py`) must keep their flat-or-relative import try/except.

## Not checked

Contents of the three submodules (empty here). Any behaviour at run time: nothing was run, installed or imported. Whether the 15 unreferenced scripts are used outside the repo. Which external machines (NUCs, Tillicum, other laptops) have copies of scripts at the old paths. The module-level contents of the 31 robot-package files beyond their imports and path lines. Other worktrees or branches (`git fetch` shows the worktree HEAD equals `origin/main`).
