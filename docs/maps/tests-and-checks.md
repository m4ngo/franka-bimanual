# Map: every test and offline check, what each needs, how it is run

Checked against: `a31905e` (origin/main, 2026-12-19, after the directory-layout merge). Covers: `tests/*`, `calibration/check_*`, `operate/check_*`, `policy/check_*`, `rollouts/residual/check_ee_vel.py`, the `--selftest` flags in `sysid/`, and every doc that names them.

## What this machine could and could not run

The worktree machine is not the workstation: system Python 3.10.12 (the repo wants >= 3.12, `pyproject.toml:9`), numpy 1.21, no `~/.venv`, no `lerobot`, `torch`, `zmq`, `h5py`, `plotly`, `rpyc`, `pytest`; the three submodules (`sysid/multi-fast`, `policy/sail`, `policy/bspline_policy`) are empty. So only two checks ran to a result; the rest failed at import for the reason in the "Blocked by" column. Nothing here touched a robot.

Run results (with `PYTHONPATH` = repo root + `config/franka_config` + the five `robot/*` folders):

| Command | Result | Time |
|---|---|---|
| `python3 tests/check_layout.py` | `check_layout: ok (299 tracked files)`, exit 0 | 2.1 s |
| `python3 tests/check_doc_refs.py` | 72 refs checked, 34 problems, exit 1. All 34 are "missing file" inside `sysid/multi-fast/` (empty submodule); none are in this repo's own files | 0.05 s |
| `python3 -c "import franka_config"` and `fc.control_fps()` | works, 20 | n/a |
| everything else | import error (table below) | under 1 s each |

## The one fact that shapes the suite

`import lerobot_robot_bimanual_franka` (even for a pure module like `franka_fk`) runs the package `__init__`, which imports `lerobot` (`from lerobot.cameras.camera import Camera` fails first). So every check that touches the robot package needs the full workstation venv with lerobot (and so torch), even when it never touches hardware. Pure code that does **not** go through that package import works with only numpy/scipy/yaml: `franka_config`, `rollouts/baselines/policy_math.py`, `sail_schedule.py`, `force_log.py`, `viz/rollout_summary.py`, `policy/interpreters.py`, `policy/train_common.py`, `policy/diffusion_recipe.py`, `sysid/panda_traj.py`, `calibration/camera_calibration.py` (needs cv2). I imported each of these here without error (Python 3.10).

## Inventory

"Offline" = needs no arm, NUC, camera or device. How each is run: plain `python <file>` (none uses pytest). Exit code is nonzero on failure unless noted.

| File | Layer | What it does | Offline? | Needs | Run as | Passes today? |
|---|---|---|---|---|---|---|
| `tests/test_osc_stack.py` (2407 lines, 62 `def test_*`) | control | send_action -> goal -> tau vs robosuite's real OSC; limits, friction, gain remap; structural "only `_enforce_limits` scales tau" test (`:2387` `main` collects `test_*` from `globals()`) | yes | lerobot, scipy, `sysid/multi-fast/robosuite` source (loaded without mujoco, `:47-75` fails at import if the submodule is empty), `tests/_panda_plant.py` | `python tests/test_osc_stack.py` | not run: `FileNotFoundError ...multi-fast/robosuite/robosuite/utils/numba.py` (matches the recorded base failure in the directory-layout report). Last recorded pass: 56/56 (`RIGHT_ARM_RIG_HANDOFF.md:275`); the file now has 62 tests |
| `tests/test_spacemouse_action.py` (459, 16 tests) | control | stick deflection -> torque equals sim policy | yes | same as above, plus `from test_osc_stack import` (`:20`) | `python tests/test_spacemouse_action.py` | not run, same failure. Last recorded 15/15 |
| `tests/test_grippers.py` (437, 10 tests) | control | WSG move coalescing and fault recovery against a loopback fake socket | yes | lerobot only (`:23`); no robosuite | `python tests/test_grippers.py` | not run: no `lerobot`. Last recorded 8/8 |
| `tests/check_osc_parity.py` (182) | control | element-wise diff of `osc_torque_controller` vs robosuite `osc.py`/`control_utils.py` | yes | multi-fast submodule source, lerobot package | `python tests/check_osc_parity.py` | not run. **Runs at import time, no `main()`** (`:55-182`), ends `sys.exit(1 if FAILS else 0)`, so it cannot be collected by pytest as is |
| `tests/check_osc_e2e.py` (212) | control | same, through `send_action` -> server path | default yes; `--live` reads one state over RPyC from `192.168.3.10:18812` (NUC, hardware) | multi-fast source, lerobot | `python tests/check_osc_e2e.py [--live] [--trials N]` | not run. Loads robosuite at import (`:60`) |
| `tests/_panda_plant.py` (241) | control | fixture, not a test: robosuite Panda mass matrix and bias in numpy; only `test_osc_stack` imports it by bare name | n/a | numpy | imported | n/a |
| `tests/check_reach_workspace.py` (141) | rollouts | offline sampler validation for the reach task | yes | lerobot (via `ee_kinematics`), `franka_config` | `python tests/check_reach_workspace.py --arm right -n 20000` | not run: no lerobot |
| `tests/check_real_reach_offline.py` (242) | rollouts | real base policy vs fake arm; writes `episodes.hdf5` | yes | lerobot, multi-fast `utils.*` via `add_to_path` (`:24-38`), torch, h5py | `python tests/check_real_reach_offline.py -n 20 [--out DIR]` | not run |
| `tests/check_reach_compare_offline.py` (210) | rollouts + viz | real-vs-sim comparison on a synthesised sim record | yes, but needs a run dir argument (`run` positional) normally produced by the check above | lerobot, plotly (via `viz.plot_episodes`) | `python tests/check_reach_compare_offline.py <run>` | not run. Not standalone: docstring (`:9-10`) chains it after `check_real_reach_offline --out /tmp/fake_run` |
| `tests/check_baseline_rollout_offline.py` (1357) | rollouts / policy | both baseline loops against a fake arm and a real ZMQ REP server on a thread; `--only pure,outputs,dispatch,schedule,home,timing`, `--base-port 5701` (`:1307-1310`) | yes (localhost sockets, ports from 5701) | lerobot, zmq, scipy, franka_config; stubs robomimic (`:1193`) | `python tests/check_baseline_rollout_offline.py [--only X]` | not run: `No module named 'zmq'` |
| `tests/check_residual_executor_offline.py` (476) | rollouts | residual executor vs `reach_residual.py` and a fake arm | yes | torch (`policy.lerobot_inference`), multi-fast `add_to_path` (`:26`), lerobot | `python tests/check_residual_executor_offline.py` | not run: no torch |
| `tests/check_libero_sim_rollout.py` (181) | rollouts | replays recorded LIBERO demos through the sim executor | no (sim): mujoco + libero | `sysid/multi-fast/.venv`, `~/libero_data` (`:42`), `~/franka_data/baseline_prep` (`:43`) | `sysid/multi-fast/.venv/bin/python tests/check_libero_sim_rollout.py --task 9` (`--task` required) | not run, cannot run here |
| `tests/check_layout.py` (393) | repo | AST and text checks of the layout: no `sys.path` edits outside `sysid/multifast.py`, imports resolve, no old paths, path literals in `.py/.sh/.yaml/.md/Dockerfile` exist | yes | stdlib + `git ls-files` | `python3 tests/check_layout.py` (any cwd) | **passes, 2.1 s** |
| `tests/check_doc_refs.py` (76) | repo / docs | `file.py#L<n>` links in three docs land on the symbol they name; `DEFAULT_DOCS` at `:22` | yes | stdlib | `python3 tests/check_doc_refs.py [doc...]` | **34 problems, all inside the empty multi-fast submodule**; would likely pass with the submodule checked out (not verified) |
| `sysid/identify_bias.py --selftest` (`:226`) | sysid | known bias through the real fit path | yes | lerobot package (via `identify_payload`, `:60`), franka_config | `python sysid/identify_bias.py --selftest` | not run: no lerobot |
| `sysid/identify_payload.py --selftest` (`:105`) | sysid | recovers a synthetic payload | yes | lerobot package (`:37`) | `python sysid/identify_payload.py --selftest` | not run |
| `sysid/excite_panda.py --selftest` (`:682`, flag `:915`) | sysid | port fidelity of the Panda excitation trajectory | yes (said "no hardware" in its docstring `:6`; deps not read) | not checked | `python sysid/excite_panda.py --selftest` | not run |
| `operate/filter_noop_actions.py --dry-run` | operate | counts no-op frames from parquet only | yes, but needs a dataset on disk | lerobot dataset | n/a | not a test; listed because it reads no video |
| `policy/check_policy_server.py` (191) | policy | handshake + one synthetic inference against a **running** SAIL/B-Spline server | no: needs a server on `localhost` (ZMQ, ports from `policy.yaml`) and a checkpoint | `.venv-sail`/`.venv-bspline` server, zmq | `python policy/check_policy_server.py sail\|bspline [--port N] [--eag]` | not run |
| `policy/check_rtc_sampler.py` (154) | policy | RTC sampler on a real checkpoint: parity, guidance, timing | no: GPU torch, a checkpoint and a LeRobot dataset | torch, lerobot, `--ckpt`, `--dataset` (both required) | `python policy/check_rtc_sampler.py --ckpt ... --dataset ...` | not run |
| `calibration/check_camera_calibration.py` (177) | calibration | live FRAMOS point clouds into a Plotly HTML | no: cameras | FRAMOS cameras, plotly, writes `~/franka_data/calib_check/` (`:119`) | `python calibration/check_camera_calibration.py [--cameras ...] [--arm]` | hardware |
| `operate/check_franka_gripper.py` (600) | operate | open/close the Franka Hand and time it | no: NUC, pylibfranka, RPyC | arm hardware | `python operate/check_franka_gripper.py --arm left [--stack\|--bench\|--watch]` | hardware |
| `operate/check_osc_axes.py` (431) | operate | moves the arm one OSC axis at a time | no: hardware (`--server-ip 192.168.3.11` default `:261`) | arm | `python operate/check_osc_axes.py [--yes]` | hardware |
| `operate/check_spacemouse.py` (88) | operate | prints raw SpaceMouse channels | no: HID device (`--hidraw /dev/hidraw3`) | SpaceMouse | `python operate/check_spacemouse.py` | hardware |
| `rollouts/residual/check_ee_vel.py` (115) | rollouts | moves a joint, compares J@dq to pose differences | no: hardware (homes the arm) | arm | `python rollouts/residual/check_ee_vel.py` | hardware |

Not checks, ignored on purpose: `policy/_wait_policy_server.py` (a wait helper), `calibration/frames.py`, `calibration/live_feed.py` (camera tools), `sysid/measure_vibration.py` and friends (hardware drivers). Submodules hold their own tests (`policy/bspline_policy/.../tests/test_cuda_graph_ddim.py` is named at `policy/BSPLINE_POLICY.md:196`); they are empty here and not part of this repo's suite.

## Path references and imports (what a move to `tests/<layer>/` touches)

How a test finds code today. There are **no `sys.path` edits** in any test (only `sysid/multifast.py:11-29` may edit it; `tests/check_layout.py:58` enforces that). Imports work because:

- the repo root is an editable install, so `operate`, `calibration`, `policy`, `rollouts`, `sysid`, `viz` import as packages (`pyproject.toml:188-191`: `include` has no `tests*`, so `tests` is never a package and has no `__init__.py`);
- `lerobot_*` and `franka_config` are separate editable installs;
- **tests import each other by bare name**, which works only because Python puts the script's own folder first on `sys.path`: `test_spacemouse_action.py:20` does `from test_osc_stack import ...`, and `test_osc_stack.py:111` does `import _panda_plant`.
- multi-fast code (`utils.*`, robosuite) is reached through `sysid.multifast.add_to_path()` (`check_real_reach_offline.py:24`, `check_residual_executor_offline.py:26`) or `MULTIFAST_DIR` (`check_osc_parity.py:18`, `check_osc_e2e.py:27`, `test_osc_stack.py:37,471`).

Path arithmetic that depends on the file's depth under the repo:

| Where | What | Breaks if the file moves down one folder |
|---|---|---|
| `tests/test_osc_stack.py:39` | `_REPO = Path(__file__).resolve().parents[1]`, used at `:1667` for `operate/measure_joint_friction.py` | yes: needs `parents[2]` |
| `tests/check_doc_refs.py:21` | `_REPO_ROOT = ...parents[1]`, and `DEFAULT_DOCS` `:22` | yes |
| `tests/check_layout.py:38` | `ROOT = ...parents[1]`; allowlist key `"tests/check_layout.py"` (`:142`); `own_folder == "tests"` (`:274`) | yes (all three) |
| `check_*.py` docstrings | usage lines with `python tests/<file>.py` | text only |

What `check_layout.py` will do to a `tests/<layer>/` tree (checked by reading it; not run against a trial tree):

- **Check 4 (`check_names`, `:281-296`) flags any path segment named like a workspace package.** `CLASH_NAMES` (`:65`) includes `operate`, `calibration`, `policy`, `rollouts`, `sysid`, `viz`. So `tests/policy/`, `tests/rollouts/`, `tests/sysid/`, `tests/viz/`, `tests/calibration/` fail the layout check even with no `__init__.py`. `tests/config/` and `tests/control/` are fine. Either rename the folders (e.g. `tests/test_policy/`) or change `CLASH_NAMES` for the `tests/` prefix.
- **Check 3 (`:274`) only forgives bare sibling imports when the file is exactly in `tests/`.** `test_spacemouse_action -> test_osc_stack` and `test_osc_stack -> _panda_plant` would be flagged from `tests/control/`. Fix by keeping those three in one folder and widening the rule to `tests/*`, or a `conftest.py`.
- **Checks 5/6 verify every `tests/...` path written in any `.py/.sh/.yaml/.md`.** So moving a file without updating its doc mentions makes `check_layout` fail: a safety net, and the list below is what to update.

Files that name these paths (all must change with a move):

- `CLAUDE.md:162` (tree comment), `:231,233` (`check_osc_parity`, `test_osc_stack`), `:471-476`, `:488-495` (script table), `:644-651` (the "Tests" section with the three `python tests/...` commands).
- `ENTRYPOINTS.md:42-49,95,134-143` (test table rows).
- `EPISODE_HDF5.md:113,158`; `OSC_TORQUE_STACK.md:259,349-351`; `REACH_PORT.md:57-58,150-151,161,420-421`; `RIGHT_ARM_RIG_HANDOFF.md:118,275-277`.
- `README.md:138` (`policy/check_policy_server.py`).
- `policy/README.md:213,338-347`; `rollouts/baselines/ROLLOUT.md:84,117,453,524-574`; `rollouts/libero_sim/LIBERO_SIM.md:1128,1132,1586,1661`; `sysid/SYSID.md:11,255`.
- Source comments and strings: `robot/.../reach_record.py:4`, `rollouts/real_reach_rollout.py:5` (and `tests/check_real_reach_offline.py:232`, which writes its own path into run metadata), `robot/.../spacemouse.py:71-72`, `config/control.yaml:38`, `operate/measure_joint_friction.py:833`, `robot/.../config_single_arm_franka.py:71`, `sysid/lerobot_to_hdf5.py:29`, `rollouts/residual/run_residual.py:1064,1070`.
- `tests/check_doc_refs.py:22` (`DEFAULT_DOCS`) names `rollouts/libero_sim/LIBERO_SIM.md`, `policy/README.md`, `ENTRYPOINTS.md`; line-number links in those docs must still resolve.
- **Not referencing any of them:** `Dockerfile` (no `tests`/`check_` match), `docker_instruct.md`, `.vscode/settings.json` (only `python.analysis.extraPaths`, the six package folders), `.gitmodules`, `pyproject.toml`, `requirements.txt`.

## Runner, pytest, CI

- No `.github/`, no `Makefile`, no `pytest.ini`/`tox.ini`/`setup.cfg`/`conftest.py`, no `[tool.pytest]` in `pyproject.toml` (checked: `git ls-files` for those names returns only `.vscode/settings.json`).
- `pytest` is in neither `pyproject.toml` nor `requirements.txt` (grep), and not installed on this machine. `CLAUDE.md:646` says "No pytest needed". Whether it is in the workstation `~/.venv` could not be checked (the venv is not on this machine).
- Each `tests/test_*.py` has its own `main()` that collects `test_*` from `globals()` and prints PASS/FAIL (`test_osc_stack.py:2387`, `test_grippers.py:421`). Pytest could collect these three files, with two catches: many tests **return a note string** (`"skipped: multi-fast not checked out"`, `test_osc_stack.py:509,536`), which pytest reports as a warning and counts as a pass, not a skip; and `test_osc_stack` fails at import without the submodule (`:74`), so the whole file errors at collection instead of skipping.
- `check_*` files are scripts, not pytest tests; `check_osc_parity.py` has no function to call. Wrapping them needs either a subprocess runner (each as `python tests/...`, exit code = result) or small `test_*` wrappers.
- A common runner would be new: nothing today runs "everything offline".

## Layers with no offline test today, and cheap pure-function candidates

Verified importable here with numpy/scipy only unless noted. Inputs are small arrays; none needs a robot.

- **config** (no test; only `check_layout` reads config paths): `franka_config/transforms.py` (`quat_wxyz_to_matrix`/`matrix_to_quat_wxyz` round trip, `quat_wxyz_to_xyzw` vs scipy, `Pose` compose/inverse, the wxyz rule in `CLAUDE.md`); load every `config/*.yaml` through `franka_config` and check required keys exist; `fc.home_q()` returns 7 numbers inside FR3 limits for each `config/home_poses/*.json`; `control_fps() == 20`; `friction_kc * kc_joint <= 1` (the invariant `config/control.yaml:38` says `test_osc_stack` enforces, check it is not only there); `rig.yaml` profiles resolve to arms/cameras that exist in `arms.yaml`/`cameras.yaml`. `python3 -c "import franka_config; fc.control_fps()"` ran here, so these need no lerobot.
- **calibration** (only a live camera check): `camera_calibration.py` has pure helpers: `axis_remap_matrix` (`:125`), `average_rotations` (`:418`), `rotmat_to_quaternion` / `quaternion_to_rotmat` (`:443`, `:472`) round trip, `normalize_charuco` (`:279`). Needs cv2 (present here).
- **policy** (only server/GPU checks): `rollouts/baselines/policy_math.py` (`slowdown_mode`, `rot6d_to_quat_xyzw`, `propagate_pose`, `apply_lead`, `lead_goal`) is already exercised inside `check_baseline_rollout_offline` but needs zmq there; `policy/train_common.crop_size` (`:21`), `policy/diffusion_recipe.py` (`sail_mismatches`, `fingerprint`, `lerobot_args`, `bspline_overrides`), `policy/interpreters.python_for` (`:34`), `policy/common.canonical_rotvec`/`parse_image_size` (needs h5py).
- **rollouts**: `sail_schedule.ScheduledPlan` (spline fit on a synthetic chunk), `force_log.force_stats`/`WrenchTrace`; `viz/rollout_summary.py` `find_runs`/`sweep_of` on a temp folder (all imported fine here).
- **sysid**: `panda_traj.build_chirp_trajectory`/`ramp_out_envelope` (shape, bounded joint limits), `lerobot_to_hdf5.leading_trim`/`steps_over_qvel_limit` (`:122,135`, but the module imports the robot package), the two `--selftest`s (already offline once lerobot is present), `merge_episodes` (imports multi-fast `utils`, so not cheap).
- **visualization**: `viz/sysid_plot_common.py` (`compute_trajectory_errors` `:369`, `resolve_world_frame_offset` `:36`) needs plotly; a smoke test "render one figure from a synthetic episode to a temp HTML" is covered in part by `check_reach_compare_offline`.
- **operate** (hardware scripts, no test): `operate/filter_noop_actions.py` mask logic and `operate/home_pose.py` file handling are pure but not separated from I/O; not checked beyond their `--dry-run` flag.

## Not checked

- I could not run any robosuite-based, lerobot-based, zmq, torch or h5py check; "passes today" for those rows is unknown, and the last recorded counts in `RIGHT_ARM_RIG_HANDOFF.md` are old (the file now has more tests).
- Whether `pytest` is installed in the workstation `~/.venv`, and the workstation's Python version.
- `sysid/excite_panda.py --selftest` imports and runtime needs, and every `sysid/*` and `viz/*` module's import needs beyond the ones listed.
- The contents of the three submodules (empty here), including any tests they carry and whether `check_doc_refs` passes with them present.
- A trial run of `check_layout.py` against a real `tests/<layer>/` tree; the findings above come from reading its code.
- Line-by-line behaviour of individual tests; I mapped what they need and how they run, not what each asserts.
