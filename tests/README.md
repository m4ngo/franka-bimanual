# tests

Every check that needs no arm, NUC, camera, HID device, running policy server or
GPU checkpoint lives here, one folder per layer:

| folder | covers |
|---|---|
| `repo_tests/` | the repo's own layout, the doc links and the setup script's dry run |
| `config_tests/` | `franka_config` and `config/*.yaml` |
| `control_tests/` | the OSC controller, robot stack and grippers against robosuite |
| `calibration_tests/` | camera calibration math |
| `policy_tests/` | shared policy helpers |
| `rollouts_tests/` | rollout loops against fake arms and servers |
| `sysid_tests/` | identification and excitation code |
| `viz_tests/` | plots and rollout summaries |
| `runs_tests/` | the `runs` package: dated run folders, manifests, `python -m runs` |

Hardware bring-up tools (`operate/check_*`, `calibration/check_camera_calibration.py`,
`rollouts/residual/check_ee_vel.py`, `policy/check_policy_server.py`,
`policy/check_rtc_sampler.py`) stay next to their code and are not part of the suite.

## Run

    python tests/run_all.py                  # everything, from any directory
    python tests/run_all.py --layer config   # one layer; repeat --layer for more
    python tests/run_all.py --list           # each check's needs and whether they are met
    python tests/run_all.py -v               # print every check's output when it finishes
    python tests/run_all.py --jobs 1         # one check at a time
    python tests/run_all.py --strict         # a skip also exits 1

Each check runs as its own process; exit code 0 is a pass and 77 is a skip (below).
The run ends with `N passed, N failed, N skipped` and the skipped checks grouped by
reason, and exits 1 if anything failed. With `--strict` it also exits 1 when
anything skipped, and the summary says so.

`--jobs N` runs up to N checks at once (default: the CPU count, at most 4). With more
than one job each check gets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
`MKL_NUM_THREADS` set to 1 unless you already set them. A check starts once the check
named in its `after` has passed. Each check's output is printed whole when it
finishes, so lines from two checks never mix; the summary is in layer order whatever
order they finished in. A registry entry with `serial=True` (fixed ports or
wall-clock timing asserts) runs alone, after every other check. Children get `PYTHONPATH` set to the repo root,
`config/franka_config` and each `robot/*` folder, so checks import the repo's code
with or without the editable installs.

## Skips

A check lists what it needs: Python modules, the `sysid/multi-fast` submodule, another
interpreter, a path (under `$HOME`, or repo-relative such as the
`stable-baselines3` submodule folder), or `libero_config`: LIBERO's own
`config.yaml` (`$LIBERO_CONFIG_PATH/config.yaml`, else `~/.libero/config.yaml`) must
exist and its `benchmark_root`, `bddl_files`, `init_states` and `assets` paths must
exist. If any is missing the check is skipped and the first missing need is printed. A check can also skip itself: it exits with code 77 after printing one line per
reason, each starting `SKIP: `. The runner reports it as skipped with the first three
of those lines as the reason. Skipped is never counted as passed. On the
workstation (venv active, submodules checked out) nothing should skip.

## Add a check

1. Put `test_<name>.py` (functions named `test_*`, a `main()` that exits 1 on failure, 77 on skip) or
   `check_<name>.py` in the layer's folder. Do not add `__init__.py` files or edit `sys.path`.
2. Register it in `REGISTRY` in `run_all.py` with its layer, arguments and needs
   (`serial=True` if it binds a fixed port or asserts wall-clock timing). Read the
   file's module-top imports through the repo modules it pulls in to list every third-party
   module; importing `lerobot_robot_bimanual_franka` needs `lerobot` and `rpyc`.
3. Run `python tests/run_all.py --list`. A `test_*` or `check_*` file that is not registered
   fails the run.

## Unit coverage checks

Plain functions with known inputs and hand-worked answers (no robot, no sim):

- `rollouts_tests/test_force_log.py`: `force_stats`, `note`, `force_attrs`.
- `rollouts_tests/test_sail_schedule.py`: `ScheduledPlan` row times, `pose`, `velocity`, `index_at`, `entry`.
- `viz_tests/test_sysid_errors.py`: trajectory errors, world-frame offset, aggregate HTML.
- `sysid_tests/test_leading_trim.py`: `leading_trim`, `steps_over_qvel_limit`.
- `policy_tests/test_policy_common.py`: `canonical_rotvec`, `pos_rotvec_gripper`, `parse_image_size`.

## Control tests

`control_tests/` run against robosuite's **actual** `OperationalSpaceController` class: mujoco and
pylibfranka are stubbed, while the real controller and the real `_ArmSession._compute_tau` run. They
need the `sysid/multi-fast` submodule's robosuite source, and anything importing
`lerobot_robot_bimanual_franka` needs `lerobot` and `rpyc`. Each runs alone too:

    python tests/control_tests/test_osc_stack.py          # send_action -> goal -> tau vs robosuite
    python tests/control_tests/test_spacemouse_action.py  # stick deflection -> tau vs the sim policy
    python tests/control_tests/test_grippers.py           # WSG MOVE coalescing + fault recovery (loopback fake)

Run them after touching `osc_torque_controller.py`, `bimanual_franka.py`, `pylibfranka_control.py`,
`safety.py`, `wsg.py` or the SpaceMouse. They cover the gain remap, the delta envelope, the
goal-orientation hold rule, both `uncouple_pos_ori` settings, the nullspace reference, the torque
clamp and rate limiter, and that every hardware-bridging knob is a no-op at its default.

Coverage worth knowing about:

- **Per axis**, both signs and several magnitudes: translation matches to about 1e-14, rotation to
  about 1e-8 (robosuite's `quat2mat` rounds through float32).
- **Trajectories over all 3^6 = 729 combinations** of translation and rotation axis signs, with the
  arm state evolving between steps. Single-step tests cannot catch a `goal_ori` divergence, because
  the disagreement only compounds once it is carried across steps.
- **Device axis to base axis** for the SpaceMouse, asserted rather than assumed:
  `x -> lin Y-, y -> lin X+, z -> lin Z+, roll -> ang X+, pitch -> ang Y+, yaw -> ang Z-`.

What not to "fix":

- `test_torque_limits_are_the_only_thing_that_rescales_tau` is a **structural** test, not a numerical
  one. It reads `ControlLoop.run`'s source and rejects any second scaling of tau, any `guard` or
  `brake` shaped name, and any `set_tuning` parameter beyond `friction_kc`; inside the law it allows
  only the two counted `_cap_norm` calls on the wrench. It is written that way because a
  reintroduced velocity guard passes every numerical test in the file; it only fires outside their
  range. If it fails, a limit layer came back. Remove that, not the assertion.
- **A tuning knob must be pinned in the parity harness, or it silently disables the suite.**
  `make_robot` builds the robot from `SingleArmFrankaConfig`, so any field it does not override is
  inherited from the rig and fed to *both* sides of the comparison, and the test then asserts that
  the rig agrees with itself. This happened: `ee_rotation_fudge=0.35` turned 8 tests red with the
  control stack untouched. `_SIM_PARITY_KNOBS` lists what is pinned, and
  `test_every_hardware_knob_is_pinned` fails on any config field not classified as pinned,
  session-side or inert, including one newly added to a robot config. Read it that way when it
  starts failing after a merge.
- `lambda_rcond` is pinned at 0.0 in `check_osc_parity.py` and in `test_osc_stack.py`'s
  `make_session`, because robosuite has no conditioning term and a nonzero default would report as
  a controller regression on every case.
- `orientation_error` is robosuite's sin-based `0.5*sum(rc_i x rd_i)`, so a t-radian error reports
  `sin(t)`: a 4% shortfall at the 0.5 rad envelope bound. A test pins it. Do not turn it into a true
  axis-angle error, or the controller stops matching the policies' training dynamics.
- `ActionSafetyScreen` is bypassed in the parity tests (robosuite has no equivalent) and tested
  separately. If a parity test starts failing on a downward-z action, suspect the worktable floor
  before the controller.
