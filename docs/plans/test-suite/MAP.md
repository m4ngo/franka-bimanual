# MAP: test-suite

Checked against `a31905e` (origin/main). Detail and file:line evidence: [`docs/maps/tests-and-checks.md`](../../maps/tests-and-checks.md) (new) and [`docs/maps/path-coupling.md`](../../maps/path-coupling.md) (rewritten for the current layout). `packaging-and-config.md` and `scripts-inventory.md` predate the directory-layout move and now carry a "stale paths" banner; they were not re-verified.

## How tests run today

Each file is its own script. Nothing runs "everything".

```
python tests/<file>.py -> imports repo packages (editable installs, no sys.path edits)
                       -> some load robosuite source out of the sysid/multi-fast submodule
                       -> print PASS/FAIL -> exit code 0/1
```

There is no pytest config, no `conftest.py`, no CI (`.github/`), no Makefile; `pytest` is not in `pyproject.toml` or `requirements.txt`.

## What matters for this change

1. **Almost every offline check needs the full workstation venv, not "no robot" alone.** `import lerobot_robot_bimanual_franka` runs a package `__init__` that imports `lerobot`. So the control, rollouts, sysid and policy checks all need lerobot (and torch, zmq, h5py or plotly for some), and the robosuite ones need the `sysid/multi-fast` submodule checked out. On this worktree machine (Python 3.10, none of these installed, submodules empty) only `check_layout.py` (passes, 2.1 s) and `check_doc_refs.py` (34 problems, all missing files in the empty submodule) ran. The one-command runner must say which checks it skipped and why, not silently pass.
2. **Inventory.** Offline, no robot: `tests/test_osc_stack`, `test_spacemouse_action`, `test_grippers`, `check_osc_parity`, `check_osc_e2e` (without `--live`), `check_reach_workspace`, `check_real_reach_offline`, `check_reach_compare_offline` (needs the previous one's output dir), `check_baseline_rollout_offline`, `check_residual_executor_offline`, `check_layout`, `check_doc_refs`, plus `sysid/identify_bias.py --selftest`, `identify_payload.py --selftest`, `excite_panda.py --selftest`. Needing sim or services, not hardware: `tests/check_libero_sim_rollout.py` (mujoco, multi-fast venv, `~/libero_data`), `policy/check_policy_server.py` (a running server), `policy/check_rtc_sampler.py` (GPU, checkpoint, dataset). Hardware only: `calibration/check_camera_calibration.py`, `operate/check_franka_gripper.py`, `operate/check_osc_axes.py`, `operate/check_spacemouse.py`, `rollouts/residual/check_ee_vel.py`. Full table with layer, needs, command and result per file is in the map.
3. **Moving into `tests/<layer>/` will trip our own checker and a few paths.**
   - `check_layout.py` check 4 (`:65`, `:281-296`) rejects any path part named `operate`, `calibration`, `policy`, `rollouts`, `sysid` or `viz`, so `tests/policy/` etc. fail. Name the folders differently or edit `CLASH_NAMES`.
   - Check 3 (`:274`) forgives bare sibling imports only in exactly `tests/`. `test_spacemouse_action -> test_osc_stack -> _panda_plant` are bare imports; keep them together and widen the rule, or add a `conftest.py`.
   - Depth-dependent: `test_osc_stack.py:39` (`parents[1]`, used at `:1667`), `check_doc_refs.py:21`, `check_layout.py:38`, `check_layout.py:142` (allowlist key `tests/check_layout.py`), `check_layout.py:274`.
   - `check_osc_parity.py` runs its checks at import time with no `main()` (`:55-182`); it needs wrapping before pytest or a runner can call it.
   - `check_layout` checks 5/6 verify every `tests/...` path in `.py/.sh/.yaml/.md`, so a missed doc edit fails it (good safety net). Files naming test paths: `CLAUDE.md` (`:162,231,233,471-495,644-651`), `ENTRYPOINTS.md`, `EPISODE_HDF5.md`, `OSC_TORQUE_STACK.md`, `REACH_PORT.md`, `RIGHT_ARM_RIG_HANDOFF.md`, `README.md:138`, `policy/README.md`, `rollouts/baselines/ROLLOUT.md`, `rollouts/libero_sim/LIBERO_SIM.md`, `sysid/SYSID.md`, and comments in six source files (list in the map). `Dockerfile`, `docker_instruct.md`, `.vscode/settings.json`, `pyproject.toml` do not name any test.
4. **pytest fit.** The three `test_*.py` files use plain `def test_*()` with no fixtures, and their `main()` collects them from `globals()`, so pytest can collect them. Catches: several tests *return* a "skipped: ..." string (`test_osc_stack.py:509,536`), which pytest counts as a pass with a warning, and `test_osc_stack` raises at import (`:74`) when the submodule is empty, so the whole file errors instead of skipping. Not known: whether pytest is installed in the workstation `~/.venv`.
5. **Layers with no offline test**, and cheap pure-function candidates (all imported here with numpy/scipy only, Python 3.10, except where noted):
   - config: `franka_config/transforms.py` quaternion round trips and `Pose`; every `config/*.yaml` loads; each `config/home_poses/*.json` has 7 in-limit joints; `rig.yaml` profiles point at real arms and cameras. These need no lerobot, so they are the only tests that would run on a bare machine.
   - calibration: `camera_calibration.py` `axis_remap_matrix`, `average_rotations`, `rotmat_to_quaternion`/`quaternion_to_rotmat` (needs cv2).
   - policy: `rollouts/baselines/policy_math.py`, `policy/train_common.crop_size`, `policy/diffusion_recipe.py`, `policy/interpreters.python_for`.
   - rollouts: `sail_schedule.ScheduledPlan`, `force_log`, `viz/rollout_summary.find_runs`.
   - sysid: `panda_traj.build_chirp_trajectory`, `ramp_out_envelope`, `lerobot_to_hdf5.leading_trim` (needs the robot package).
   - visualization: `viz/sysid_plot_common.py` error math (needs plotly).

## Wrong or inconsistent today

- `CLAUDE.md:646` says "No pytest needed", and `ENTRYPOINTS.md:143` says the control tests run "against robosuite", but `test_grippers.py` needs no robosuite and `check_osc_e2e` needs no hardware by default; the docs do not say which checks need the submodule or lerobot.
- `RIGHT_ARM_RIG_HANDOFF.md:275-277` records 56/56, 15/15, 8/8; the files now have 62, 16 and 10 `def test_*` (counted by `grep -c`; I did not run them).
- `config/control.yaml:38` says the friction invariant is enforced by `tests/test_osc_stack.py`; I did not check that such a test exists.

## Not checked

Everything that needs lerobot, torch, zmq, h5py, plotly or the empty submodules was not run; pass/fail for those is unknown. Workstation Python version and whether pytest is in its venv. `sysid/excite_panda.py --selftest` internals. The behaviour of `check_layout.py` against a real `tests/<layer>/` tree (read, not run). What each test asserts.
