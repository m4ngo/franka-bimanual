# Map: Python environments, installs and venv paths

Checked against: `668501c` (origin/main, 2026-12-19). Updated for the workstation-setup merge: `operate/local_module_check.sh` is gone, `operate/setup_workstation.sh` replaced it; the sections below that still name `local_module_check.sh` (pins, venv-path table, existing checks) were not re-verified and describe `a31905e`. Covers: `operate/local_module_check.sh`, `pyproject.toml`, `requirements.txt`, `Dockerfile`, the six sub-`pyproject.toml`s, `policy/setup_baseline_envs.sh`, `policy/interpreters.py`, `.vscode/settings.json`, `operate/_config.sh`, `.gitmodules`, venv mentions in docs and scripts (grep). Supersedes the install paragraph of `packaging-and-config.md` (that map predates the directory move; its `scripts/` paths are now `operate/`).

## How a workstation is set up today

`operate/setup_workstation.sh [--no-baselines] [--dry-run]` (252 lines) builds `<repo>/.venv` (Python 3.12, uv). Steps, in order (`setup_workstation.sh:96-251`): preflight, venv (reused if 3.12, `:112-127`), `uv pip install -r requirements.txt` (`:133`), robot extras `net_franky pyspacemouse dynamixel-sdk` (`:141`), FRAMOS pyrealsense2 (skipped with a warning if `~/librealsense2` or `LIBREALSENSE_DIR` is missing, `:147-168`), the six packages with `--no-deps -e -C editable_mode=compat` (`:175`) then the repo root `--no-deps -e` without compat (`:179`), `PyGObject<3.52` (never fatal, `:188`), config check (`:206`), the two baseline venvs via `git submodule update --init policy/sail policy/bspline_policy` and `policy/setup_baseline_envs.sh` (`:226-247`), summary. Offline check of it: `tests/check_setup_workstation.py` (runs `--dry-run`; not registered in `tests/run_all.py`).

Not installed by it: `stable_baselines3` (neither in `requirements.txt` nor installed; it is a folder in the multi-fast submodule, put on `sys.path` at run time by `sysid/multifast.py:add_to_path("stable-baselines3")`), LIBERO (also a multi-fast folder), and `sysid/multi-fast/.venv` (only a comment recipe for its `.pth`, `:26-30`). The script never inits the `sysid/multi-fast` submodule (only `policy/sail`, `policy/bspline_policy`). `requirements.txt` has no `pytest`.

## What the pins say

- `pyproject.toml`: name `franka-ws`, `requires-python = ">=3.12"` (line 9); ~150 exact `==` pins in `dependencies`, plus bare `lerobot` (line 67) and bare `openpi-client` (line 116). `[tool.uv.sources]` (lines 184-186): `openpi-client` is a path `../openpi/packages/openpi-client`, `lerobot` is git rev `v0.5.1`. Setuptools finds only `operate*, calibration*, policy*, rollouts*, sysid*, viz*` (excluding sail/bspline/multi-fast).
- `requirements.txt`: the same pins as a freeze; line 57 `lerobot @ git+...@v0.5.1`. It has NO `openpi-client`, `net_franky`, `PyGObject`, `pyspacemouse`, `dynamixel-sdk`, or `pyrealsense2` (grep, no matches). Torch is `2.10.0`/`torchcodec 0.10.0`/`torchvision 0.25.0` with no index URL (line 146-148).
- So lerobot v0.5.1 is pinned consistently (pyproject, requirements, Dockerfile:86, tillicum Docker tags). The pinned install does not include robot extras; those come only from `local_module_check.sh` lines 7 and the sub-packages' own deps (`net_franky` in the bimanual robot pyproject, `PyGObject<3.52` in camera_arv, `dynamixel-sdk>=3.8` in gello, `pyspacemouse>=2.0` in spacemouse). Sub-packages are installed `--no-deps`, so those deps are never resolved from them.
- Problem for `uv pip install -e .` / `uv sync` at the root: `openpi-client` has a source path `../openpi/...` that does not exist in this repo or in the clean-clone layout (not checked on deepblue). Installing the root with deps would fail or need that sibling checkout. Today it is avoided by `--no-deps`.
- Python: root needs >=3.12; `franka_config` >=3.10; camera/robot sub-packages >=3.10; gello and spacemouse >=3.11. Dockerfile uses `uv venv --python 3.12` (line 63). Baselines use 3.11 (`setup_baseline_envs.sh:27`); `sysid/multi-fast/.venv` is 3.11 per the comment in `local_module_check.sh:23`.
- lerobot is a git dependency: install needs network and git.

## Where the venv path is assumed (they disagree)

| Path | Where |
|---|---|
| `~/.venv` | `CLAUDE.md:20`, `README.md:65`, `operate/bringup.sh:158` (printed hint), `operate/local_module_check.sh:1,35-36` (`/home/franka/.venv`) |
| `~/franka_ws/.venv` (repo-root `.venv`) | `policy/interpreters.py:30` (`dp` backend, `_REPO_ROOT/.venv`), `policy/README.md:26`, `ENTRYPOINTS.md:4`, `TRAIN_AND_EVAL.md:24`, `NEW_DIFFUSION_POLICY_ARCH.md:70,83,86`, `rollouts/libero_sim/LIBERO_SIM.md:28,68,181`, `policy/tillicum/send_datasets.sh:30` and `sync.sh:77` (`$REPO/.venv/bin/python`), `policy/dp_bridge/policy_server.py:4` |
| `RIGHT_ARM_RIG_HANDOFF.md:170-171` | says the real venv is `~/franka_ws/.venv` and `source ~/.venv/bin/activate` "fails silently" |
| `/workspace/.venv` | Dockerfile only (container) |

So the code that actually resolves a venv by path (`interpreters.py`, tillicum scripts) already uses repo-root `.venv`; the `~/.venv` wording is only in docs and one printed hint. Shell scripts under `operate/` do not activate anything: `_config.sh:12-14` calls bare `python -m franka_config`, so they use whichever python is on PATH. `.vscode/settings.json` has no interpreter path (only `extraPaths` for the six project folders, which lists nothing about a venv).

## Other environments

- `policy/setup_baseline_envs.sh`: creates `$REPO_ROOT/.venv-sail` and `.venv-bspline` with `uv venv --python 3.11` (lines 26-37), torch from `https://download.pytorch.org/whl/cu128` (line 28), editable submodule installs, a `franka_ws.pth` pointing at the repo root and `config/franka_config` (lines 45-52), a GPU check (skipped with `BASELINE_GPU_CHECK=0`, lines 54-57). Needs `policy/sail` and `policy/bspline_policy` submodules; they are empty in a fresh checkout (`ls policy/sail` empty). Idempotent; takes `sail` or `bspline` as argument. `policy/interpreters.py:27-28` finds them.
- `sysid/multi-fast/.venv`: built "the way multi-fast builds it" (`README.md:195`); no script here. The submodule is empty in this worktree, so its own README/lockfile was not read. `pylibfranka` is on the NUCs only (`~/pylibfranka_env`, `deploy_nuc_server.sh:87`), not part of this setup.
- `Dockerfile` (training image): uv + Python 3.12, `uv pip install -r requirements.txt`, then lerobot `--no-deps` (lines 63-86). It does not install the local packages.

## Existing checks that could mention the script

- `tests/check_doc_refs.py`: only resolves markdown links in `DEFAULT_DOCS` (`LIBERO_SIM.md`, `policy/README.md`, `ENTRYPOINTS.md`, line 21); it does not know about `local_module_check.sh`. A new link in those docs must resolve.
- `tests/check_layout.py` (line 341) knows `sysid/multi-fast/.venv/bin/python` as a command form; its other rules were not read in full.
- Mentions of `local_module_check.sh` to update if it is replaced: `CLAUDE.md:172,497`, `README.md:193`, `config/README.md:27`, and the past plan docs under `docs/plans/directory-layout/` (history, leave).

## Not checked

Whether deepblue actually has `~/franka_ws` at `~/franka_ws/.venv` (this machine has no `~/franka_ws`, `~/.venv`, or `~/librealsense2`); `sysid/multi-fast` and `policy/sail` contents (empty submodules); apt/system packages PyGObject and Aravis need (the Dockerfile apt list was not read); the pylibfranka setup; whether `requirements.txt` and `pyproject.toml` pins are identical line for line; the `check_layout.py` rules beyond line 341.
