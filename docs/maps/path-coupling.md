# Map: how code finds other code (imports, sys.path, path arithmetic)

Checked against: `668501c` (origin/main, 2026-12-19, after directory-layout and test-suite). Re-checked only for the tests/ part; the `operate/ policy/ rollouts/ viz/ sysid/` claims are as at `a31905e` (`git diff --stat a31905e 668501c` touches no non-test code besides `operate/setup_workstation.sh`/`local_module_check.sh`). Covers: how `tests/`, `operate/`, `policy/`, `rollouts/`, `sysid/`, `viz/`, `calibration/` import each other. Replaces the pre-restructure version (checked against `37f9fb0`, which described `scripts/`, `baselines/`, `residual_wrapper/` and many `sys.path` edits that no longer exist).

## Now

- The repo root and the six projects are editable installs, so these import as packages from anywhere: `operate`, `calibration`, `policy`, `rollouts`, `sysid`, `viz` (`pyproject.toml:188-190`, `include = [...]`), and `lerobot_*`, `franka_config`.
- `tests/` is **not** in that list and has no `__init__.py`. Files in it run as scripts (`python tests/<layer>_tests/x.py`, as `tests/run_all.py` does, `run_all.py:208`), so Python puts that file's own folder first on `sys.path`; that is the only reason `control_tests/test_spacemouse_action.py:20` (`from test_osc_stack import`) and `test_osc_stack.py:111` (`import _panda_plant`) work, and why those three files must stay in one folder. `run_all.py` sets `PYTHONPATH` to repo root + `config/franka_config` + each `robot/*` (`:106-113`), so tests also work without an install.
- The only `sys.path` edit in the repo is `sysid/multifast.py:11-29` (`add_to_path`); `tests/check_layout.py:58` (`SYS_PATH_OK`) fails the check on any other. `check_layout` passes at this commit (run, 2.1 s).
- multi-fast code is reached by `MULTIFAST_DIR` (file loads) or `add_to_path()` (imports of its `utils`, `cfg`). The submodule is empty in this worktree, so those paths were not exercised.
- Depth-dependent path arithmetic in `tests/`: `parents[N]` in `tests/` files (re-grep before moving any). multi-fast folders other than `multi-fast` itself (`stable-baselines3`, `LIBERO`) are reached only through `add_to_path(<name>)` (`sysid/multifast.py:14-29`), so they are never importable by a plain probe. See `docs/maps/tests-and-checks.md`.

## Not checked

Path arithmetic outside `tests/` (I did not re-scan `operate/`, `policy/`, `rollouts/`, `viz/`, `sysid/` for `__file__`-relative paths; the directory-layout plan reports it fixed them and `check_layout` passes).
