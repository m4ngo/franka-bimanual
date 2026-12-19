# MAP: workstation-setup

Full detail with evidence: `docs/maps/python-environments.md` (checked against `a31905e`). Short version:

## What exists
Nothing creates the venv. `operate/local_module_check.sh` is a list of commands to paste, run inside a venv someone already made with lerobot. It installs FRAMOS pyrealsense2 from `~/librealsense2` (line 4), the extras `net_franky "PyGObject<3.52" pyspacemouse dynamixel-sdk` (line 7), the five `robot/*` packages and `config/franka_config` `--no-deps -e ... -C editable_mode=compat` (lines 11-16), then the repo root `--no-deps -e` WITHOUT compat (line 21; comment 17-20), and a `franka_config` check (line 39).

```
uv venv (py3.12) -> uv pip install -r requirements.txt (lerobot v0.5.1 is line 57)
  -> extras -> FRAMOS pyrealsense2 (skip+warn if missing) -> 6 editable pkgs (compat) -> root editable
  -> python -m franka_config get control.rates.control_fps
```

## Things that matter for this change
1. **Python is 3.12.** Root `pyproject.toml:9` needs >=3.12; the Dockerfile uses 3.12. gello/spacemouse need >=3.11. Baselines are 3.11 and multi-fast is 3.11 (separate venvs).
2. **Use `requirements.txt`, not `pip install .` with deps.** `pyproject.toml:185` points `openpi-client` at `../openpi/...`, which is not in this repo; today that is hidden by `--no-deps`. `requirements.txt` has no `openpi-client` and none of the robot extras, so the script must install the extras itself (they are not in the pin file). lerobot v0.5.1 is already pinned consistently (`requirements.txt:57`, `pyproject.toml:186`, Dockerfile:86); needs network + git.
3. **Venv location docs disagree, code does not.** `policy/interpreters.py:30`, tillicum scripts and most docs use repo-root `.venv` (`~/franka_ws/.venv`); `CLAUDE.md:20`, `README.md:65`, `operate/bringup.sh:158` say `~/.venv`; `RIGHT_ARM_RIG_HANDOFF.md:170` says `~/.venv` is wrong. Choosing `<repo>/.venv` means no code change, only fixing those three hints (plus CLAUDE.md line 20). Choosing `~/.venv` would break `interpreters.py` `dp` and the tillicum scripts. Baselines sit beside it as `<repo>/.venv-sail`, `.venv-bspline`.
4. **Baselines are separate and heavy.** `policy/setup_baseline_envs.sh` builds them (3.11, cu128 torch, GPU check, needs empty submodules `policy/sail`, `policy/bspline_policy` initialised, builds pytorch3d). Safer as an opt-in flag than default.
5. **No FRAMOS handling exists**; `~/librealsense2` absent just fails line 4. `camera_framos` imports with a try/except guard (CLAUDE.md), so skipping it is workable.
6. Shell scripts use whatever `python` is on PATH (`operate/_config.sh:12`); nothing activates a venv, so "the venv" is a convention the user must follow.

## Docs to update if the script replaces the recipe
`CLAUDE.md:172,497`, `README.md:65,193`, `config/README.md:27`, `operate/bringup.sh:158`. The doc-ref check (`tests/check_doc_refs.py`) only covers three docs' links and does not name the script.

## Not looked at
multi-fast's build (submodule empty here), the apt/system libs PyGObject and Aravis need, any deepblue machine state, line-by-line equality of `requirements.txt` vs `pyproject.toml` pins.
