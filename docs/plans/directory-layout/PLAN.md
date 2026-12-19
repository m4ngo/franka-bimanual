---
slug: directory-layout
status: verifying   # planning | ready-for-review | approved | implementing | verifying | done
created: 2026-12-18
---

# Move franka-bimanual into a clear directory layout

**Idea:** `IDEA.md`. Map: `MAP.md` and `docs/maps/{scripts-inventory,path-coupling,packaging-and-config}.md`.

## Open Questions

(none)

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
| 15 | The three submodules move with their part: `multi-fast` to `sysid/multi-fast`, SAIL to `policy/sail`, B-Spline to `policy/bspline_policy`; the user rebuilds the three venvs once after updating | Matches the brief; one-time cost accepted | user |
| 16 | Overlap with c87027a04b29: keep the plan as it is. Shared work: the install recipe (`local_module_check.sh`) and `setup_baseline_envs.sh`, which that thread was folding into a new one-command setup script in `scripts/` at the time; they move to `operate/` and `policy/` here and whichever thread merges second updates its paths (overlap card a23fb2de-3d82-4341-bb9c-fa221e79decb) | User picked it | user |
| 17 | The three Python 3.11 venvs reach the workspace through a `franka_ws.pth` file (repo root + `config/franka_config`) instead of an install; the main venv installs the root project without compat mode | Root project requires 3.12; compat mode leaks `tests` as a package | review-round-1 |
| 10 | Hardware-operation scripts (teleop, record, replay, homing, NUC deploy, bring-up, device checks) get their own top-level `operate/`; `robot/` holds only the lerobot packages | Commands typed most often should be easiest to find | user |

## Spec

Read `MAP.md` and the three area maps first; they list every path-sensitive line by file and
line. Everything here is a move plus the edits the move forces. No behaviour change: a moved
script takes the same arguments, reads the same inputs and writes the same outputs.

How a script finds the rest of the code after the move (S2), per interpreter:

```mermaid
flowchart LR
  run["python <part>/<file>.py<br/>from any folder"] --> which{which venv}
  which -->|".venv (3.12)"| inst["repo root installed editable<br/>(only operate, calibration, policy,<br/>rollouts, sysid, viz)"]
  which -->|".venv-sail, .venv-bspline,<br/>multi-fast/.venv (3.11)"| pth["franka_ws.pth:<br/>repo root + config/franka_config"]
  inst --> imp["qualified imports<br/>rollouts.baselines.run_record, ..."]
  pth --> imp
  imp --> cfg["franka_config finds config/<br/>by walking up; repo_root() = repo root"]
  imp -->|"needs multi-fast utils"| mf["sysid.multifast.add_to_path()<br/>(the only sys.path edit)"]
```

### S1. Target layout

Top level after the change (nothing else at the top level except the files listed in S1.10):
`robot/`, `operate/`, `config/`, `calibration/`, `policy/`, `rollouts/`, `sysid/`, `viz/`, `tests/`,
`docs/`. Every move is a `git mv` so history follows. Afterwards these no longer exist:
`scripts/`, `baselines/`, `residual_wrapper/`, `frames/`, `home_poses/`, `pipelines/`,
`multi-fast` (top level), `franka_config/` (top level), the five top-level `lerobot_*` folders,
top-level `train.sh`, `train_multigpu.sh`, `train_diffusion_multigpu.sh`, `train_act_4gpu.slurm`.

**S1.1 `robot/`**: `lerobot_robot_bimanual_franka/`, `lerobot_teleoperator_gello/`,
`lerobot_teleoperator_spacemouse/`, `lerobot_camera_arv/`, `lerobot_camera_framos/`, each moved
whole (`robot/<project>/<project>/...`, own `pyproject.toml` kept). `robot/` itself is not a
Python package (no `__init__.py`).

**S1.2 `config/`**: the YAML files stay; `home_poses/` -> `config/home_poses/`;
`franka_config/` -> `config/franka_config/` (project folder, own pyproject kept).

**S1.3 `calibration/`**: `frames/camera/{camera_calibration.py,frames.py,live_feed.py,cam_2_matrices.txt,cam_6_matrices.txt}`
-> `calibration/`; `scripts/check_camera_calibration.py`, `scripts/capture_framos.py` -> `calibration/`.

**S1.4 `operate/`** (rig operation, from `scripts/`): `_config.sh`, `teleop.sh`, `gello_ee_teleop.sh`,
`spacemouse_teleop.sh`, `single_arm_teleop.sh`, `teleop_single_arm.py`, `record_data.sh`,
`ee_record_data.sh`, `record_data_homed.sh`, `rollout_policy.sh`, `rollout_policy_homed.sh`,
`lerobot_record_homed.py`, `single_arm_record_data_homed.sh`, `single_arm_rollout_policy_homed.sh`,
`lerobot_record_homed_single_arm.py`, `replay.sh`, `single_arm_replay.sh`, `filter_noop_actions.py`,
`strip_depth.py`, `home_pose.py`, `bringup.sh`, `deploy_nuc_server.sh`, `kill_nuc_server.sh`,
`kill_open_fci.sh`, `open_fci.sh`, `local_module_check.sh`, `check_franka_gripper.py`,
`check_spacemouse.py`, `measure_joint_friction.py`, `calibrate_joint_friction.py`, `ee_speed_test.py`,
and `osc_check/check_osc_axes.py` -> `operate/check_osc_axes.py`.

**S1.5 `policy/`** (shared diffusion recipe and the baselines' training and serving):
- From `baselines/`: `diffusion_recipe.py`, `train_common.py`, `interpreters.py`, `common.py`,
  `lerobot_inference.py`, `README.md`, `SAIL.md`, `BSPLINE_POLICY.md`; submodules `sail` ->
  `policy/sail`, `bspline_policy` -> `policy/bspline_policy`.
- `baselines/sail_bridge/` -> `policy/sail_bridge/` except `rollout.py` and `schedule.py` (S1.6).
- `baselines/bspline_bridge/` -> `policy/bspline_bridge/` except `rollout.py` and `spline_plan.py` (S1.6).
- `baselines/dp_bridge/` -> `policy/dp_bridge/`.
- From `scripts/`: `train_pipeline.py`, `prepare_baseline_datasets.py`, `setup_baseline_envs.sh`,
  `check_policy_server.py`, `_wait_policy_server.py`, `check_rtc_sampler.py`, `training/` ->
  `policy/training/`, and `scripts/train.sh` -> `policy/training/train.sh`.
- `pipelines/` -> `policy/pipelines/`.
- `baselines/tillicum/` -> `policy/tillicum/`.
- Top-level `train.sh`, `train_multigpu.sh`, `train_diffusion_multigpu.sh`, `train_act_4gpu.slurm`
  -> `policy/cluster/` (what the root `Dockerfile` copies).

**S1.6 `rollouts/`**:
- `residual_wrapper/` -> `rollouts/residual/`, except `viz.py`, `plot_policy_pcd.py`,
  `stitch_videos.py` (S1.8).
- `rollouts/baselines/`: from `baselines/`: `rollout_common.py`, `run_record.py`, `force_log.py`,
  `policy_math.py`, `zmq_client.py`, `ROLLOUT.md`; `sail_bridge/rollout.py` -> `sail_rollout.py`,
  `sail_bridge/schedule.py` -> `sail_schedule.py`, `bspline_bridge/rollout.py` -> `bspline_rollout.py`,
  `bspline_bridge/spline_plan.py` -> `bspline_spline_plan.py`; from `scripts/`: `sail_rollout.sh`,
  `bspline_rollout.sh`.
- `baselines/libero_bridge/` -> `rollouts/libero_sim/` whole (including its training, which is
  LIBERO-specific), plus `baselines/LIBERO_SIM.md` and `scripts/libero_rollout.sh`.
- From `scripts/`: `real_reach_rollout.py`, `real_trajectory_rollout.py`, `replay_dataset.py`,
  `results_json_to_hdf5.py`, `openpi_client_franka.py` -> `rollouts/`.

**S1.7 `sysid/`**: current files stay, except `viz.py`, `_viz.py`, `aggregate_viz.py` (S1.8);
`sysid/sysid.py` -> `sysid/run_sysid.py` (Decision 13); `multi-fast` -> `sysid/multi-fast`;
`scripts/combine_aggregates.py` -> `sysid/`. New `sysid/multifast.py` (S2.4).

**S1.8 `viz/`**: from `scripts/`: `plot_episodes.py`, `plot_dataset_coverage.py`,
`plot_joint_saturation.py`, `rollout_report.py`, `rollout_summary.py`, `package_real_eval.py`,
`collect_rollout_report.sh`, `compare_residual_rollouts.py`, `compare_real_libero_demos.py`,
`visualize_episode.py`, `visualize_episode.sh`; `baselines/rollout_viz.py` -> `viz/rollout_viz.py`;
`residual_wrapper/viz.py` -> `viz/residual_viz.py`; `residual_wrapper/plot_policy_pcd.py`,
`residual_wrapper/stitch_videos.py` -> `viz/`; `sysid/viz.py` -> `viz/sysid_viz.py`;
`sysid/_viz.py` -> `viz/sysid_plot_common.py`; `sysid/aggregate_viz.py` -> `viz/sysid_aggregate.py`.

**S1.9 `tests/`**: current files stay; from `scripts/`: `check_baseline_rollout_offline.py`,
`check_residual_executor_offline.py`, `check_reach_compare_offline.py`, `check_real_reach_offline.py`,
`check_reach_workspace.py`, `check_libero_sim_rollout.py`, `check_doc_refs.py`,
`osc_check/check_osc_parity.py`, `osc_check/check_osc_e2e.py`. New `tests/check_layout.py` (S4).
`tests/` is not installed and has no `__init__.py`.

**S1.10 Stays at the top level**: `README.md`, `CLAUDE.md`, the other top-level `*.md` notes,
`docker_instruct.md`, `Dockerfile`, `pyproject.toml`, `requirements.txt`, `.gitignore`,
`.gitmodules`, `.python-version`, `.vscode/`, `docs/`.

Any tracked file this list misses goes to the part its map row (`scripts-inventory.md`, `MAP.md`)
names; the worker records it in the plan's Log.

### S2. How code finds code

**S2.1 Workspace install.** The root `pyproject.toml` keeps its `[project]` table and dependency
list unchanged, and gains a setuptools `[build-system]` and
`[tool.setuptools.packages.find]` with `namespaces = false`, `include = ["operate*",
"calibration*", "policy*", "rollouts*", "sysid*", "viz*"]` and `exclude = ["policy.sail*",
"policy.bspline_policy*", "sysid.multi-fast*"]`. `tests`, `robot`, `config`, `docs` are not
packages of it. `requires-python` is not changed.
Every folder in those six parts that holds Python gets an empty `__init__.py` (empty so that
import-light interpreters can import a deep module without pulling anything in).

**S2.2 Install recipe.** `operate/local_module_check.sh` installs, in order, `config/franka_config`,
the five `robot/<project>`, then the repo root, each `uv pip install --no-deps -e <path> -C
editable_mode=compat`, all paths under `~/franka_ws`, except the repo root, which is installed
`uv pip install --no-deps -e ~/franka_ws` **without** compat mode: setuptools' default editable
install exposes only the six listed packages, whereas compat mode puts the whole root on
`sys.path` and makes `tests`, `robot`, `config` importable as namespace packages. Its uninstall
comment lists the workspace project (`franka-ws`) too.

The three other interpreters (`.venv-sail`, `.venv-bspline`, `sysid/multi-fast/.venv`) are Python
3.11 and cannot install the root project (`requires-python >= 3.12`). Each instead gets a
`franka_ws.pth` file in its `site-packages` with two lines: the absolute repo root and the absolute
`config/franka_config`. This is how an editable install works underneath; no Python file edits
`sys.path`. In these venvs `tests`, `robot`, `config` are therefore importable as namespace
packages; nothing imports them, so that is accepted. `policy/setup_baseline_envs.sh` writes the
file for `.venv-sail` and `.venv-bspline` after their existing installs (site-packages found with
`"$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])'`), and its submodule paths
become `policy/sail`, `policy/bspline_policy`. `operate/local_module_check.sh` gains a commented
block that writes the same file into `sysid/multi-fast/.venv`.

**S2.3 Imports.** Every import of in-repo code outside the NUC modules is a qualified import
(`from rollouts.baselines import run_record as rr`, `from operate.teleop_single_arm import ...`,
`from viz.residual_viz import ...`). No bare sibling imports between files (the one exception:
files in `tests/` importing another file in `tests/`, which works because Python puts a script's
own folder first). Every `sys.path.insert/append` and `sys.path[...] = ` in tracked Python is
removed, except inside `sysid/multifast.py` and inside the three submodules (never edited). The
NUC modules (`pylibfranka_server.py`, `pylibfranka_control.py`, `pylibfranka_shm.py`,
`osc_torque_controller.py`, `torque_config.py`, `franka_jacobian.py`) keep their
relative-then-flat try/except exactly as is.

**S2.4 multi-fast.** `sysid/multifast.py` (stdlib only) defines `MULTIFAST_DIR =
Path(__file__).resolve().parent / "multi-fast"` and `add_to_path()`, which inserts it at the
front of `sys.path` once. Every file that imports multi-fast's `utils.*`, `cfg`, or robosuite
from it calls `add_to_path()` first. Files that only need a path into multi-fast use
`MULTIFAST_DIR` (for example `rollouts/residual/run_residual.py`'s `cfg/plant`).
`robot/lerobot_robot_bimanual_franka/.../real_reach_geometry.py` uses
`franka_config.repo_root() / "sysid" / "multi-fast"` (a robot package must not import a
workspace package). Existing loads of multi-fast files by explicit path (`importlib` from a file)
stay loads by path, with the new location.

**S2.5 Locating files.** Code that needs the repo root uses `franka_config.repo_root()` where it
already imports franka_config; elsewhere `Path(__file__).resolve().parents[n]` with `n` correct
for the new depth. Shell scripts compute `REPO_ROOT="$(cd "$(dirname "$0")/<..>" && pwd)"` with the
right depth and source `"$REPO_ROOT/operate/_config.sh"` when outside `operate/`. Hard-coded
strings naming other scripts (`train_pipeline.py`, `collect_rollout_report.sh`, the rollout
launchers' `_wait_policy_server.py`, `libero_bridge/evaluate.py`'s calls) use the new paths.
`baselines/interpreters.py`'s venvs stay at the repo root (`.venv`, `.venv-sail`,
`.venv-bspline`); `multi-fast/.venv` becomes `sysid/multi-fast/.venv` everywhere.

**S2.6 Name clashes.** No module or package in the six packages is named after a workspace
package (`operate`, `calibration`, `policy`, `rollouts`, `sysid`, `viz`), `tests`, or a
third-party or multi-fast top-level name the repo imports (at least `libero`, `robosuite`,
`lerobot`, `utils`, `cfg`, `scripts`, `robomimic`, `diffusion_policy`; the submodule folders
`policy/sail` and `policy/bspline_policy` are excluded from this rule), because running a file by
path puts its own folder first on `sys.path`. The three viz modules
get the distinct names in S1.8.

### S3. Config, containers, editor, docs

- `config/arms.yaml` `home_poses.dir: config/home_poses`; `config/calibration.yaml`
  `paths.root: calibration`; `config/cameras.yaml` `source:` paths `calibration/cam_N_matrices.txt`
  (cam_7's file is already missing today; only its path changes). `franka_config`'s loader is not
  changed: walking up from `config/franka_config/franka_config/` still finds `<root>/config/world.yaml`,
  and `repo_root()` stays the repo root.
- `operate/deploy_nuc_server.sh` copies from `robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka`.
- Root `Dockerfile`: every COPY/RUN path follows the move (`policy/cluster/train.sh` etc.).
- `policy/tillicum/sync.sh` (training image stage): the workspace Python files it copies
  (from `baselines/` and `scripts/` today) are staged at their **new repo-relative paths**, so the
  qualified imports resolve with the stage root on the path. The flat part of the stage is kept
  exactly: the `lerobot_robot_bimanual_franka/` stub with its four files and `franka_config/` stay
  at their current stage-root destinations (only their sources change to
  `robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/` and
  `config/franka_config/franka_config/`), and `config/*.yaml` stays at `config/`. So
  `submit_diffusion_train.sh`'s flat-layout checks for the stub and `franka_config` keep their
  paths; its checks for the recipe, `diffusion_recipe.py` and the bspline `ema_model.py` take the
  new paths. `dp_server.sh`, `train_diffusion.slurm`, `eval_libero.slurm`, `train_libero.slurm`
  name the new paths and module names (`/opt/franka_ws/policy/training/lerobot_train_recipe.py`,
  `python -m rollouts.libero_sim.evaluate`, etc.), and the stage root `/opt/franka_ws` is on
  `PYTHONPATH` or is the working directory wherever they run Python.
- `policy/tillicum/Dockerfile.eval` copies whole folders: it COPYs the new top-level folders it
  needs to the same relative paths under `/opt/franka_ws` (multi-fast parts from
  `sysid/multi-fast/`), its `PATH` names `/opt/franka_ws/sysid/multi-fast/.venv/bin`, and
  `PYTHONPATH` becomes `/opt/franka_ws:/opt/franka_ws/config/franka_config`. Its dockerignore
  allow-list follows, and the dead `scripts/old` line is dropped. The other Dockerfiles and
  dockerignores follow the same way.
- `.gitmodules`: paths `sysid/multi-fast`, `policy/sail`, `policy/bspline_policy` (via `git mv`,
  which rewrites `path =`); section names (`[submodule "multi-fast"]` etc.) and URLs unchanged, so
  existing clones keep their `.git/modules` entries. `.gitmodules` is on the S4 item 6 allowlist
  for those names.
- `.vscode/settings.json` `python.analysis.extraPaths`: `config/franka_config` and the five
  `robot/<project>` (drop `residual_wrapper`; the workspace is the root).
- `.gitignore`: any path entry follows its folder.
- Docs: every path, `python ...` command and `python -m baselines...` module name in `README.md`,
  `CLAUDE.md` (its package-layout tree and scripts table included), the other top-level notes,
  `config/README.md`, YAML comments, `policy/*.md`, `rollouts/**/*.md`, `sysid/SYSID.md`, and
  docstrings/usage strings in moved files, names the new location. Content is otherwise not
  rewritten (package part 6). `tests/check_doc_refs.py`'s `DEFAULT_DOCS` and repo-root lookup follow
  the move. `README.md`'s plaintext passwords are not copied anywhere.
- A short "After updating deepblue" section in `README.md`: `git submodule sync && git submodule
  update --init`, remove the old empty `multi-fast/` and `baselines/` folders if git left them,
  re-run the install recipe, rebuild `.venv-sail`/`.venv-bspline` with
  `policy/setup_baseline_envs.sh`, rebuild `sysid/multi-fast/.venv` the way multi-fast builds it,
  and re-run `operate/deploy_nuc_server.sh` for each NUC.

### S4. `tests/check_layout.py`

Stdlib only, runs with `python3 tests/check_layout.py` from any folder, exits non-zero listing every
problem. Scope: tracked files (`git ls-files`), excluding `sysid/multi-fast/`, `policy/sail/`,
`policy/bspline_policy/`, `docs/plans/`, `docs/maps/`. It checks:
1. No `sys.path` edit (`sys.path.insert`, `.append`, `.extend`, slice or item assignment, found
   with `ast`) outside `sysid/multifast.py`.
2. Every absolute import whose first name is a workspace package, `franka_config`, or one of the
   five robot packages resolves to an existing module or package file in the repo (using the
   layout in S1/S2, not an import).
3. No import whose first name is `baselines`, `residual_wrapper`, `scripts`, or the stem of
   another tracked `.py` file anywhere in the repo, its own folder included (bare sibling imports),
   unless that first name is a workspace or robot package or `franka_config`. The
   NUC modules' flat fallbacks inside `except ImportError` and imports between files in `tests/`
   are allowed.
4. No module named after a workspace package (S2.6).
5. Every repo-relative path literal in tracked `.py`, `.sh`, `.slurm`, `.yaml`, `Dockerfile*` and
   `.md` files that starts with a top-level folder name from S1 (`robot/`, `operate/`, `config/`,
   `calibration/`, `policy/`, `rollouts/`, `sysid/`, `viz/`, `tests/`) and ends in a file extension
   exists, except paths inside the submodules (empty in some checkouts) and paths containing a
   placeholder (`<`, `{`, `*`, `$`).
6. No tracked file outside the exclusions names an old location: `scripts/`, `baselines/`,
   `residual_wrapper`, `frames/camera`, a top-level `home_poses/` or `pipelines/`, or `multi-fast/`
   not preceded by `sysid/` (word-boundary matches; `~/franka_data/...` paths and other outside paths
   that merely contain these words are allowed by an explicit, commented allowlist in the checker).
   Paths inside a submodule (`sysid/multi-fast/scripts/reach/...`, `policy/sail/...`,
   `policy/bspline_policy/...`) are not old locations and are allowed.

### S5. Validation (run on this machine; record results at the comparison commit first)

Some suites need lerobot, robosuite and the submodules, which this machine lacks. Before
changing anything, run V5 and V6 at the comparison commit and save their output; afterwards they
may fail only where they failed before, for the same reason.
- V1 `python3 tests/check_layout.py` exits 0.
- V2 `python3 -m compileall -q -x '(policy/sail|policy/bspline_policy|sysid/multi-fast)/' operate calibration policy rollouts sysid viz tests robot config/franka_config` exits 0.
- V3 `for f in $(git ls-files '*.sh'); do bash -n "$f" || echo BAD $f; done` prints nothing.
- V4 `PYTHONPATH=config/franka_config python3 -c "import franka_config as fc; assert fc.repo_root().resolve() == __import__('pathlib').Path('.').resolve(); assert fc.home_poses_dir().is_dir(); print(fc.control_fps(), fc.home_q(key='r'))"` prints `20` and a 7-joint vector, and `PYTHONPATH=config/franka_config python3 -m franka_config dump world` succeeds.
- V5 `python3 tests/check_doc_refs.py`: every problem left is a missing file inside `sysid/multi-fast/`, `policy/sail/` or `policy/bspline_policy/` (empty submodules here).
- V6 the existing suites `python3 tests/test_osc_stack.py`, `tests/test_spacemouse_action.py`, `tests/test_grippers.py`: same result as at the comparison commit (expected: import failures for missing lerobot/robosuite here).
- V7 install: `uv venv -p 3.12 "$T/v" && uv pip install --python "$T/v/bin/python" --no-deps -e .` (no compat mode, as S2.2), then from `/tmp`: `"$T/v/bin/python" -c "import operate, calibration, policy, rollouts, sysid, viz, policy.sail_bridge, policy.training, rollouts.baselines.run_record, rollouts.libero_sim, sysid.multifast; import importlib.util as u; assert u.find_spec('tests') is None"` succeeds. If `uv` cannot fetch Python 3.12, report V7 as not run. Also: `uv venv -p 3.11 "$T/w"`, write the `franka_ws.pth` exactly as S2.2 does, install `pyyaml` and `numpy` into it, and from `/tmp` `"$T/w/bin/python" -c "import policy.sail_bridge, rollouts.baselines.run_record, sysid.multifast, franka_config"` succeeds.
- V9 submodules: in the verifier's own copy, try `git submodule update --init`. If it works,
  run V5 again (now with no exceptions) and grep the three submodules for imports or paths naming
  this repo's moved code (`franka_config`, `baselines`, `residual_wrapper`, `scripts/`,
  `lerobot_robot_bimanual_franka`); report every hit and whether it still resolves. Also list
  multi-fast's top-level entries and report any named `operate`, `calibration`, `policy`,
  `rollouts`, `sysid`, `viz` or `tests` (each would shadow a workspace package after
  `add_to_path()`). If it cannot fetch, report it as not run.
- V8 `git status --porcelain` is clean and `git ls-files scripts baselines residual_wrapper frames home_poses pipelines franka_config lerobot_robot_bimanual_franka train.sh` prints nothing.

### Non-goals

No regrouping of tests or a runner (part 3), no output-folder or manifest changes (part 4), no
merging of plotting code (part 5), no doc rewrites beyond paths (part 6), no deletions of scripts,
no shims at old paths, no edits inside submodules, no change to what any script does.

## Accepted Risks

| Risk | Why accepted | Round |
|------|--------------|-------|

## Check Once Built

| # | What to check | Round |
|---|---------------|-------|
| 1 | Code inside multi-fast, SAIL or B-Spline that imports or names this repo's moved code still resolves (V9) | review-round-1 |
| 2 | No top-level name inside multi-fast shadows a workspace package once `add_to_path()` runs (V9) | review-round-2 |

## Review Rounds

### Round 1 — 2026-12-18

**Lanes:** claude (both lenses, one reviewer); cross-family: no.

**Changed since Round 0:** n/a (first round — whole Spec in scope)

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| claude | blocking | Root project needs Python 3.12; the three other venvs are 3.11, so `-e .` into them fails | upheld | S2.2: those venvs get a `franka_ws.pth`; Decision 17 |
| claude | major | Compat editable mode exposes `tests`/`robot`/`config` as namespace packages; multi-fast exclude needs a pattern | upheld | S2.1 `namespaces = false` + explicit excludes; S2.2 root without compat; V7 |
| claude | minor | `rollouts/libero` shadows third-party `libero` | upheld | renamed `rollouts/libero_sim`; S2.6 covers third-party names |
| claude | minor | Tillicum stage layout for the robot stub and franka_config unspecified | upheld | S3 split into sync.sh (flat parts kept) and Dockerfile.eval |
| claude | minor | Check 6 would flag submodule-internal `scripts/` paths | upheld | S4 item 6 exception |
| claude | minor | Submodule code importing moved names is unverified | check-once-built | Check Once Built 1; V9 |

### Round 2 — 2026-12-18

**Lanes:** claude (both lenses, one reviewer); cross-family: no.

**Changed since Round 1 (scope of round 2):** S2.1 (packages.find: `namespaces = false`, explicit excludes,
`requires-python` unchanged); S2.2 (root installed without compat mode; `franka_ws.pth` for the three
3.11 venvs); S1.6 and S3 (`rollouts/libero_sim`); S2.6 (third-party names); S3 Tillicum split into
`sync.sh` and `Dockerfile.eval`; S4 item 6 submodule exception; V7 rewritten; V9 added; Decision 17;
Check Once Built 1.

| Lane | Reported | Finding | Lead verdict | Resolution |
|------|----------|---------|--------------|------------|
| claude | minor | V7 3.11 check lacks numpy for franka_config | upheld | V7 installs numpy too |
| claude | minor | `.gitmodules` keeps old section names, which check 6 would flag | upheld | S3: names kept, `.gitmodules` allowlisted |
| claude | minor | S4 item 3 lets same-folder bare imports pass, contradicting S2.3 | upheld | item 3 covers its own folder too |
| claude | minor | V2 compileall descends into initialised submodules | upheld | V2 `-x` pattern |
| claude | minor | multi-fast top-level names could shadow workspace packages | check-once-built | Check Once Built 2; V9 |

Clean round: no blocking or major finding upheld.

## Implementation Tasks

| # | Objective | Ownership boundary | Lane | Session id | Validation | Status |
|---|-----------|--------------------|------|-----------|------------|--------|
| T1 | robot, config, calibration, operate paths, imports, install recipe, editor settings (S2, S3) | `robot/**`, `config/**`, `calibration/**`, `operate/**`, `.vscode/`, `.gitignore` | standard (claude-sonnet-5-5) | wc-5a7bb31fa919-worker-7 (T1b) | py_compile, bash -n, V4 | done |
| T2 | policy, tillicum, containers (S2, S3) | `policy/**` except the two submodules, root `Dockerfile`, `requirements.txt`, `docker_instruct.md` | standard (claude-sonnet-5-5) | wc-5a7bb31fa919-worker-8 (T2b) | py_compile, bash -n, leftover grep | done |
| T3 | rollouts (S2, S3) | `rollouts/**` | standard (claude-sonnet-5-5) | wc-5a7bb31fa919-worker-9 (T3b) | py_compile, bash -n, leftover grep | done |
| T4 | viz and sysid, new `sysid/multifast.py` (S2.4) | `viz/**`, `sysid/**` except `multi-fast` | standard (claude-sonnet-5-5) | wc-5a7bb31fa919-worker-4 | py_compile, bash -n, add_to_path check | done |
| T5 | tests fix-up and new `tests/check_layout.py` (S4) | `tests/**` | standard (claude-sonnet-5-5) | wc-5a7bb31fa919-worker-10 (T5b) | py_compile, check_layout, check_doc_refs | in_progress |
| T6 | top-level docs and "After updating deepblue" (S3) | top-level `*.md` | standard (claude-sonnet-5-5) | wc-5a7bb31fa919-worker-6 (done); T6b wc-5a7bb31fa919-worker-11 | path-exists script, leftover grep | done |

## Log

- Ready check 2026-12-18: hub and machine service answer; Claude CLI installed and signed in; Codex not used. Ready.
- 2026-12-18 - Baseline taken at comparison commit d5321e9 before any move: V5 (`scripts/check_doc_refs.py`, submodules empty) 34 problems; V6 all three suites fail at import (missing lerobot/robosuite sources under empty `multi-fast/`). Saved in /tmp/wc-1000/dl-base/.
- 2026-12-18 - Serial move batch done as `git mv` (commits f38ce43, 9665bb2): `scripts/osc_check/check_osc_{parity,e2e}.py` went flat to `tests/check_osc_{parity,e2e}.py` (S1.9 does not give a sub-folder). The three submodules were checked out (`git submodule update --init`) after the move so the gitlink commit could be made; they stay checked out locally. `__init__.py` markers and root `pyproject.toml` build config committed by the sub-lead (S2.1).
- 2026-12-18 - Sub-lead restarted (usage limit ended the first sub-lead and all workers). T4 accepted (band: bigger-scout, scout read clean) and T6 accepted (band: bigger-scout, scout read clean). Partial T1, T2, T3, T5 commits merged as a base (areas are disjoint; trial merge compiled, bash -n clean, V4 passed); each area is finished by a follow-up task on a fresh branch from the merged tip: T1b (T1), T2b (T2), T3b (T3), T5b (T5), T6b (T6 leftovers plus sysid/viz leftovers).
- 2026-12-18 - Choice: T4, `sysid/multifast.py` add_to_path takes optional sub-folder names, each inserted once after MULTIFAST_DIR; no-argument behaviour unchanged (lead decision).
- 2026-12-18 - Choice: T4, add_to_path() also called before robosuite imports in sysid/joint_id.py and sysid/delta_sweep.py (inside SimBackend.__init__); franka_fk.py in viz/sysid_plot_common.py found via fc.repo_root(); usage strings stay `python viz/<name>.py`.
- 2026-12-18 - Choice: T6, CLAUDE.md scripts table first column holds full repo-relative paths (dropped `../`); README lists `operate/deploy_nuc_server.sh mario` and `luigi` separately; README still names policy/pipelines/example.yaml (file absent before and after); cluster-side `/gpfs/.../multi-fast` paths left.
- 2026-12-18 - T1b, T2b, T3b, T5b, T6b accepted (bands: scout for T1b/T2b/T5b/T6b, bigger-scout for T3b; scouts read all five). Merged; docker_instruct.md conflict between T2b and T6b resolved to T2b's version (destination under /workspace/policy/cluster/). T7 (final checker and doc cleanup, owns tests/, ENTRYPOINTS.md, policy/README.md) started; T5 row stays in_progress until it lands.
- 2026-12-18 - Choice: T1b, deploy_nuc_server.sh SRC path updated to robot/... (stale path not in the brief); unused sys/Path imports removed in operate/teleop_single_arm.py and filter_noop_actions.py.
- 2026-12-18 - Choice: T2b, root Dockerfile puts the cluster scripts at /workspace/policy/cluster/ (mirrors the repo path), slurm file and docker_instruct.md follow; sync.sh keeps the remote $DEST/multi-fast/ layout; dangling policy/pipelines/example.yaml and pickup-bowl.yaml references left (never tracked).
- 2026-12-18 - Choice: T3b, sim_env.py `add_to_path("LIBERO")` and reach_residual.py `add_to_path("stable-baselines3")`; sys.path order differs slightly from the old code (LIBERO and stable-baselines3 now sit after multi-fast; same entries, no same-named modules known); `#L` line anchors in LIBERO_SIM.md/ROLLOUT.md not re-verified; baselines.* config keys and logger names unchanged; ROLLOUT.md also edited.
- 2026-12-18 - Choice: T5b, check_layout.py gained a commented line-level allowlist and skips paths containing `...`; V6 same failures as at the base (missing lerobot/robosuite sources). T6b: multi-fast commands rewritten to ~/franka_ws/sysid/multi-fast/scripts/... with the cd kept; README now names libero-90-9.yaml.
- 2026-12-18 - Verification attempt 1: FAIL on one gap (sync.sh staged sim_env.py without sysid/multifast.py). Fixed by the sub-lead at policy/tillicum/sync.sh:48-49 (two-line edit, REMEDIATION-1.md); attempt 2 follows. V9 ran and passed; Check Once Built rows 1-2 clear.
- 2026-12-18 - Verification attempt 2: only gap left is in the multi-fast submodule (sysid/multi-fast/utils/sysid/episode_hdf5.py:394-397 finds the repo root three folders up, now sysid/, so replay_goals_in_sim.py and rerun_policy_in_sim.py write no compare_*.html or errors.json). User decision: ship with this gap; the fix belongs in the multi-fast repo (repo root four folders up, script viz/plot_episodes.py) followed by a pin bump. No pin bump here. Sync.sh staging gap fixed in remediation 1.

