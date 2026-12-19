# Map: packaging, installs, config loading, containers, docs that name paths

> **Stale paths (noted 2026-12-19, plan test-suite):** this map was checked against `37f9fb0`, before the directory-layout restructure. It says `scripts/`, `baselines/`, `residual_wrapper/`, `frames/`, `multi-fast/` where the code now has `operate/`, `calibration/`, `policy/`, `rollouts/`, `viz/`, `sysid/`, `sysid/multi-fast/`. Treat file names as history; for tests and offline checks use `docs/maps/tests-and-checks.md`, for the new layout `docs/plans/directory-layout/COMPLETION.md`. Not re-verified.

Checked against: `37f9fb0` (origin/main, 2026-12-18). Covers: `pyproject.toml`, `requirements.txt`, `franka_config/`, the five `lerobot_*/pyproject.toml`, `config/`, `scripts/local_module_check.sh`, `Dockerfile`, `baselines/tillicum/`, `.vscode/settings.json`, `.gitmodules`, `pipelines/`, the top-level `*.md`, `baselines/*.md`, `scripts/check_doc_refs.py`.

## What is installed, and how

Flow of a fresh workstation setup (`scripts/local_module_check.sh`):

```
uv venv + lerobot v0.5.1  ->  pip install FRAMOS pyrealsense2 (local SDK build)
   -> pip install net_franky, PyGObject<3.52, pyspacemouse, dynamixel-sdk
   -> uv pip install --no-deps -e ~/franka_ws/<project> -C editable_mode=compat   x6
        order: franka_config, lerobot_camera_arv, lerobot_camera_framos,
               lerobot_robot_bimanual_franka, lerobot_teleoperator_gello, lerobot_teleoperator_spacemouse
   -> python -m franka_config get control.rates.control_fps   (check)
```
(`local_module_check.sh`, lines for the six installs.) The paths are hard-coded `~/franka_ws/...` and name each of the six folders at the repo root. Every folder move changes six lines here, plus the commented uninstall.

Per-project packaging: each of the six has its own `pyproject.toml` (setuptools, `packages.find include=[...]`), and the code lives one level deeper (`<project>/<project>/__init__.py`). `franka_config/pyproject.toml` has `where = ["."]`, `include = ["franka_config*"]`. `lerobot_teleoperator_gello/__init__.py` and `lerobot_teleoperator_spacemouse/__init__.py` at the project root are "flat-layout shims" (`from .lerobot_teleoperator_gello import *`), so that putting the project folder on `sys.path` makes the folder itself importable. `.vscode/settings.json` `python.analysis.extraPaths` lists exactly the six project folders plus `residual_wrapper` (editor only, not runtime).

The repo root `pyproject.toml` is **not a package**: no `[build-system]`, no `packages` table (grep found none). It is a pinned dependency list for `uv` (name `franka-ws`), with `[tool.uv.sources]` pointing `openpi-client` at `../openpi/packages/openpi-client` (a path outside this repo) and `lerobot` at `git+https://github.com/huggingface/lerobot.git@v0.5.1`. `requirements.txt` is a `uv pip freeze` used by the Dockerfile.

So `scripts/`, `baselines/`, `residual_wrapper/`, `sysid/`, `tests/`, `frames/` are **never installed**. They run as scripts from the repo root, and find each other by `sys.path` edits (see `path-coupling.md`). `baselines` is the exception in intent: it has `__init__.py` files and is run as `python -m baselines.x.y` from the repo root, which works only because the CWD (or the sys.path edit) is the repo root.

## Four interpreters, and why path hacks exist

| Interpreter | Has | Runs |
|---|---|---|
| workstation `.venv` (`~/franka_ws/.venv`) | lerobot, the six editable projects | most of `scripts/`, `residual_wrapper/`, `sysid/`, `tests/`, `train_pipeline.py`, `dp_bridge` |
| `multi-fast/.venv` | robosuite, libero, openpi; **no lerobot, no franka_config** (`baselines/policy_math.py:4`, `baselines/force_log.py:8`) | `libero_bridge/{rollout,sim_env,collect_pi05}`, `check_libero_sim_rollout.py`, `libero_rollout.sh` (`SIM_PYTHON`, `:25`), `sysid/{delta_sweep,joint_id}` sim backend |
| `.venv-sail` | robomimic, SAIL (`pip -e baselines/sail`, `setup_baseline_envs.sh:76`) | `sail_bridge/{policy_server,train,robomimic_train}` |
| `.venv-bspline` | bspline_policy, diffusion_policy, `robodiff` env (`setup_baseline_envs.sh:104`) | `bspline_bridge/{policy_server,bspline_train}` |
| NUC env | numpy + pylibfranka only | `pylibfranka_server.py`, `pylibfranka_control.py`, `osc_torque_controller.py`, flat copies under `~/` |

`baselines/interpreters.py:23-30` is the one place that resolves the venv paths (`R/.venv-sail`, `R/.venv-bspline`, `R/.venv`). The bridge entry points are started as `<venv>/bin/python baselines/<x>_bridge/policy_server.py` **by file path** (`sail_rollout.sh:67`, `libero_rollout.sh:106`, docstrings in each `policy_server.py`), so each starts without its package on the path and fixes that with its own `sys.path.insert` (e.g. `sail_bridge/policy_server.py:50`). Replacing those inserts means either (a) launching all of them as `python -m baselines....` with the repo root as CWD or `PYTHONPATH`, or (b) installing the workspace packages into each venv (`--no-deps -e`). Option (b) is a six-line change for the workstation but would be new work for `multi-fast/.venv`, `.venv-sail` and `.venv-bspline`, which `setup_baseline_envs.sh` creates and the Tillicum image recreates (`tillicum/Dockerfile:28-36`). `multi-fast/.venv` is built by `multi-fast` itself (`Dockerfile.eval:56-58`), outside this repo's control.

What turning the scripts into importable packages needs (observations, not a decision):

1. A real package root for each folder: `__init__.py` files (today only `baselines/` and its four bridges have them), or one root `pyproject.toml` that declares a build backend and `packages.find`. The existing root `pyproject.toml` has neither; adding a `[build-system]` to it changes what `uv sync`/`uv pip install .` does with it. Per-folder `pyproject.toml` files, as the six projects have, avoid touching it.
2. Valid module names. `multi-fast` (hyphen) can never be a package; it stays path-loaded. `utils/`, `scripts/`, `cfg/` exist inside `multi-fast` and are imported as top-level names with `multi-fast` on the path (`from utils.base_policy_utils import ...`). A new top-level package called `utils`, `scripts` or `cfg` would shadow or be shadowed.
3. Names that no longer clash: three `viz` modules (see `path-coupling.md`), and bare `import env_wrapper`, `real_reach_rollout`, `plot_episodes` etc. must become qualified imports. Bare modules also need no `__init__` today, so a package conversion touches ~40 import lines (see the graph in `path-coupling.md` section C).
4. Interpreters that cannot install it. `baselines/policy_math.py`, `force_log.py` are deliberately stdlib/numpy-only so they import in `multi-fast/.venv` (`policy_math.py:4`, `force_log.py:8`). Anything those import must stay import-light, or the venv must be given the packages.
5. `-C editable_mode=compat` is used because the six projects use a nested layout; a new editable package should use the same flag so it is importable by static tools.
6. The NUC copies stay flat (`pylibfranka_*.py` use a try/except relative-vs-flat import for `torque_config`, `franka_jacobian`, `pylibfranka_shm`; `osc_torque_controller.py` imports `torque_config`). Do not convert those modules to absolute package imports.

## Config loading (`franka_config` + `config/`)

See `path-coupling.md` section E for the lookup order. Files and who reads them:

| File | Read by |
|---|---|
| `config/{world,arms,cameras,control,rig,teleop,policy,calibration,reach}.yaml` | `franka_config` only (`_loader.py:14-17` lists nine sections). Consumers elsewhere call `fc.*` |
| `config/arms.yaml:46-49` `home_poses.dir: home_poses` | `schema.py:170-171` -> `home_poses/*.json` (four files); also globbed directly at `baselines/rollout_common.py:657` and `home_pose.py:61` through `fc.home_poses_dir()` |
| `config/calibration.yaml:63-70` `paths.root: frames/camera` | `frames/camera/camera_calibration.py:84` through `fc.repo_root()` |
| `config/cameras.yaml:64,109,133` `source: frames/camera/cam_N_matrices.txt` | `franka_config` camera loader, relative to repo root |
| `config/control.yaml` `torque:` block | workstation through `franka_config`; NUC through generated `nuc_control_config.py` (deploy script). Comments in `control.yaml` name scripts (`lerobot_record_homed_single_arm.py`, `measure_joint_friction.py`, `plot_dataset_coverage.py`, `openpi_client_franka.py`, `deploy_nuc_server.sh`) and `config/README.md` names `scripts/local_module_check.sh`, `scripts/single_arm_teleop.sh`, `scripts/deploy_nuc_server.sh`, `frames/camera/camera_calibration.py`, `_config.sh` |

Ways config can break on a move: `franka_config` found only through an ancestor walk (fine if `config/` stays a sibling of the project folders); the two values above (`home_poses`, `frames/camera`) are repo-root-relative strings; `Dockerfile.eval:84-85` copies `config/` and `franka_config/` to `/opt/franka_ws/` and sets `PYTHONPATH=/opt/franka_ws/franka_config` (`:92`) because the project is not pip-installed in that image. If `franka_config`'s package folder moves, that `PYTHONPATH` and the three `sys.path` inserts that add `R/franka_config` (`import_eval_distill.py:27`, `libero_bridge/rollout.py:50`, `check_libero_sim_rollout.py:37`) must follow, and `sync.sh:51-56` copies `franka_config/franka_config/*.py`.

## Containers

- Root `Dockerfile` (training image on `nvidia/cuda`): installs `requirements.txt`, lerobot v0.5.1, wandb; then **only** `COPY train.sh`, `train_multigpu.sh`, `train_diffusion_multigpu.sh` from the repo root into `/workspace/scripts/` (`Dockerfile:91-96`). Used with `train_act_4gpu.slurm` (`:32` calls `/workspace/scripts/train_multigpu.sh`). These three top-level files are what the root Dockerfile needs; moving them breaks the build. `docker_instruct.md` talks about this image and names `scripts/` twice, as the container path.
- `baselines/tillicum/Dockerfile` (baseline venvs): `COPY scripts/setup_baseline_envs.sh scripts/` (`:28`), the two constraint files and the two submodule dirs (`:29-31`), runs `scripts/setup_baseline_envs.sh` (`:34-36`), then `COPY baselines/ baselines/` (`:40`). `Dockerfile.dockerignore:1-3` allow-lists `!scripts/setup_baseline_envs.sh` and `!baselines`.
- `baselines/tillicum/Dockerfile.eval`: copies `config/`, `franka_config/`, `scripts/`, `baselines/` whole (`:84-87`) and four `multi-fast` subtrees (`:49-55,80-83`); its `.dockerignore` allow-lists `franka_config`, `multi-fast` and (`:12`) ignores `scripts/old`, which does not exist here.
- `baselines/tillicum/Dockerfile.dp`: no repo paths, only `pip install pyzmq`.
- Slurm/shell under `baselines/tillicum/`: see `path-coupling.md` section D for the exact paths they run.

If `scripts/` is split, these image builds change: `setup_baseline_envs.sh` (needs its new path in three places: `Dockerfile:28,34-36` and `Dockerfile.dockerignore:2`), `_wait_policy_server.py` (`dp_server.sh:43`, `sync.sh:48`), `lerobot_train_recipe.py` (`train_diffusion.slurm:88`, `sync.sh:45`, `submit_diffusion_train.sh:56`), and the `COPY scripts/ scripts/` in `Dockerfile.eval:86` (which would need the new folders).

## Git submodules and `pipelines/`

`.gitmodules`: `multi-fast` (path `multi-fast`), `baselines/sail`, `baselines/bspline_policy`. Moving a submodule needs `git mv` plus a `.gitmodules` edit, and every hard-coded `multi-fast/...`, `baselines/sail/...`, `baselines/bspline_policy/...` string: for `multi-fast` the string appears in 66 tracked files outside the submodules (code, docs, Dockerfiles; includes prose mentions), for the two baseline submodules in `baselines/*_bridge/*.py`, `scripts/libero_rollout.sh:31`, `sail_rollout.sh:32`, `setup_baseline_envs.sh:76,104,122`, the two Tillicum Dockerfiles, `sync.sh:44`, `submit_diffusion_train.sh:57`, `lerobot_train_recipe.py:57`. `multi-fast`'s own docs (outside the repo) refer to this repo's `scripts/plot_episodes.py` and `sysid/` (ENTRYPOINTS.md says `replay_goals_in_sim.py` renders through `scripts/plot_episodes.py`); I could not read them (see below).

`pipelines/libero-90-9.yaml` has no code paths; its comments name `scripts/prepare_baseline_datasets.py`, `scripts/training/lerobot_train_recipe.py`, `python -m baselines.bspline_bridge.train`, and the header says `python scripts/train_pipeline.py start pipelines/example.yaml`. `train_pipeline.py` takes the yaml path as an argument; no code hard-codes `pipelines/`. The checked-in yaml sets `root: ~/franka_data/pipeline`.

## Docs that name paths

Path mention counts (`scripts/` / `baselines/` / `residual_wrapper/` / `sysid/` / `tests/` / `frames/`; "links" = relative markdown links):

| Doc | scripts | baselines | residual | sysid | tests | links |
|---|---|---|---|---|---|---|
| CLAUDE.md | 19 | 10 | 1 | 5 | 6 | 24 |
| README.md | 22 | 4 | 1 | 0 | 0 | 1 |
| ENTRYPOINTS.md | 46 | 8 | 4 | 32 | 1 | 2 |
| baselines/LIBERO_SIM.md | 66 | 29 | 0 | 3 | 0 | 153 |
| baselines/README.md | 24 | 8 | 1 | 0 | 0 | 9 |
| baselines/ROLLOUT.md | 16 | 3 | 2 | 1 | 0 | 20 |
| baselines/{SAIL,BSPLINE_POLICY}.md | 6 / 4 | 1 / 1 | 0 | 0 | 1 / 2 | 9 / 13 |
| NEW_DIFFUSION_POLICY_ARCH.md | 15 | 17 | 0 | 0 | 0 | 5 |
| REACH_PORT.md | 22 | 3 | 1 | 6 | 0 | 0 |
| EPISODE_HDF5.md | 12 | 0 | 0 | 9 | 0 | 0 |
| sysid/SYSID.md | 8 | 0 | 0 | 32 | 0 | 0 |
| OSC_TORQUE_STACK.md | 6 | 0 | 0 | 0 | 1 | 16 |
| TRAIN_AND_EVAL.md | 9 | 6 | 2 | 0 | 0 | 3 |
| RIGHT_ARM_RIG_HANDOFF.md | 7 | 0 | 0 | 0 | 4 | 0 |
| STUDENT_INPUT_PARITY.md, docker_instruct.md, config/README.md | 1, 2, 5 | 0 | 3, 0, 0 | 2, 0, 0 | 0 | 0 |

Link-heavy docs (LIBERO_SIM, ROLLOUT, OSC_TORQUE_STACK, CLAUDE, SAIL, BSPLINE_POLICY, baselines/README, NEW_DIFFUSION) use relative markdown links like `[x](../scripts/foo.py#L12)`; a file move turns each into a dead link, and a folder move breaks the `../` depth.

**`scripts/check_doc_refs.py`** checks only `file#L<n>` links: for each relative markdown link in `DEFAULT_DOCS = ("baselines/LIBERO_SIM.md", "baselines/README.md", "ENTRYPOINTS.md")` (`:22`), it resolves `(doc.parent / rel)`, reports a missing file, and, for `#L<n>`, checks the line has the named `def`/`class`/assignment. It has no list of file paths; it reads them from the docs. What it needs after a move: its own `_REPO_ROOT` (`:21`, `parent.parent` of `scripts/`), `DEFAULT_DOCS` if those docs move, and the docs' links updated. It already reports 34 problems in this worktree, all `multi-fast/...` links, because the submodule is empty here; with the submodule checked out it presumably reports fewer (not verified).

Other mentions worth knowing: `README.md` documents `~/franka_ws/scripts/<name>.sh` run lines (`README.md:62-90,143`), so splitting `scripts/` changes the operator instructions. `README.md` also contains plaintext workstation and NUC passwords; that is outside this task, but do not copy those lines into new docs.

`ENTRYPOINTS.md` has stale paths today: its sysid-ladder row lists `measure_joint_friction.py` next to `sysid/` scripts (it is in `scripts/`), and `scripts/reach/...`, `scripts/sysid/...` entries are in `multi-fast`, not here.

## Not checked

`multi-fast`, `baselines/sail`, `baselines/bspline_policy` contents (empty gitlinks here; their docs, their own scripts, imports back into this repo, and how `multi-fast/.venv` gets built beyond `Dockerfile.eval`). Whether `uv sync` at the repo root works today. The 66-file `multi-fast` count is a plain-text grep and includes prose. I did not run any script or any install.
