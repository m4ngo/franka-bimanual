# CLAUDE.md

## Writing style

Write in plain, clear English. Do not stack adjectives or acronyms, and define technical terms.
Avoid bloated phrasing. Be concise and consistent. No emojis. Do not add new documents: extend the
README or note that already sits next to the code. Existing files are sparse and direct; match them.

## What this is

Real-world control stack for a bimanual Franka FR3 setup at TRI. It is a set of LeRobot plugin
packages plus shell scripts that drive `lerobot-teleoperate`, `lerobot-record`, `lerobot-replay` and
`lerobot-train` on this hardware. `README.md` has the bring-up steps (FCI, control boxes, NUC
server, calibration). This file holds the rules. The reasons for each rule sit in the document
linked beside it.

## Machines and hardware

- **`franka@deepblue`** is the workstation. All scripts run here, in the venv at `<repo>/.venv`
  (activate it first). `~/franka_data/` holds datasets, rollouts and trained policies:
  **never commit data into the repo.**
- **`mario`** (NUC) runs the right arm. **`luigi`** (NUC) runs the left arm. Each NUC runs one server
  for its arm. The gripper of each arm is set by `gripper.kind` in `config/arms.yaml`: `wsg`
  (Schunk, over GCL) or `franka_hand` (the native hand, over its own RPyC port).
- Seven GigE cameras are configured, `cam_1` to `cam_7` (Basler ARV and FRAMOS D415e).
  `config/rig.yaml` says which of them a rig profile uses.
- IPs, ports and hosts live in `config/arms.yaml` and `config/cameras.yaml`, not here. Run
  `python -m franka_config arm right` to see what the stack will actually use.

## Folders

```
franka_ws/
├── config/       YAML, the single source of truth; config/franka_config is its loader
├── robot/        five LeRobot plugin packages: follower, two leaders, two camera drivers
├── operate/      rig operation: teleop, record, replay, bring-up, NUC deploy
├── calibration/  camera calibration code and per-camera matrices
├── policy/       diffusion recipe, SAIL and B-Spline bridges, training, policy/pipelines/ recipes
├── rollouts/     real rollouts: rollouts/baselines/, rollouts/residual/, rollouts/libero_sim/
├── sysid/        gain and friction identification (sysid/SYSID.md); sysid/multi-fast is the sim
├── viz/          plots, reports, episode and rollout viewers
├── runs/         the dated run folders and their manifests (python -m runs)
├── tests/        every no-robot check, one folder per layer; run_all.py runs them
└── docs/         guides that span folders, and maps and plans
```

Read next: [config/README.md](config/README.md) (config files), [robot/README.md](robot/README.md)
(plugins, leaders, cameras),
[OSC_TORQUE_STACK.md](robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md)
(the follower and torque path), [docs/ENTRYPOINTS.md](docs/ENTRYPOINTS.md) (every script),
[runs/README.md](runs/README.md) (run folders), [tests/README.md](tests/README.md),
[docs/EPISODE_HDF5.md](docs/EPISODE_HDF5.md), [docs/TRAIN_AND_EVAL.md](docs/TRAIN_AND_EVAL.md),
[policy/README.md](policy/README.md), [rollouts/REACH.md](rollouts/REACH.md).
`sysid/multi-fast`, `policy/sail` and `policy/bspline_policy` are submodules; edit nothing in them.
The repo is six editable packages (`franka_config` and the five under `robot/`) plus the repo root,
whose `operate`, `calibration`, `policy`, `rollouts`, `sysid`, `viz` and `runs` import as packages.
Each plugin registers with LeRobot's config registries, which is how `--robot.type=bimanual_franka`
resolves to a class here.

## Hard rules

### Config

- **`config/*.yaml` is the single source for every environment constant**: world origin, base poses,
  IPs, ports, cameras, gains, torque-loop values, limits, rates, device paths. Nothing else may
  hardcode one. [config/README.md](config/README.md) lists the files.
- Read config through `franka_config` (Python) or `operate/_config.sh` (shell), never by parsing
  YAML yourself. `fc.control_fps()`, `fc.arm("right")`, `fc.robot_base_in_world("left")`,
  `fc.control("torque.osc.default_kp")`, `fc.home_q(key="r")` are the usual calls.
- Robot, teleop and camera dataclass fields take their defaults from YAML through `default_factory`,
  so every `--robot.*` and `--teleop.*` override still works. A literal default is a bug.
- **A constant defined twice is a bug, even if the values agree.** If code reads a config value and then
  assigns a literal to the same name, the literal wins. Delete it.
- Home configurations live only in `config/home_poses/*.json`. No home `q` vector belongs in Python.
- Name config keys in docs and comments, not tuned values. Where docs and config disagree, config
  wins.

### Frames and quaternions

- **Quaternions in `config/` are wxyz (scalar first).** scipy is scalar-last.
  `fc.quat_wxyz_to_xyzw` is the only conversion point. Mixing them once caused a silent 180 degree
  world rotation.
- **Poses are `<child>_in_<parent>`**: `p_parent = R @ p_child + t`. `robot_base_in_world` maps base
  to world and consumers never invert it.
- **The world is floor-origin** (z = 0 is the floor). `world.worktable.surface_m` is the real table
  top. `world.worktable.height_m` is the plane the safety floor compares against, set above the
  table on purpose. Arm bases are at the height in `world.robot_base_in_world`. Camera
  extrinsics are stored in the calibration frame (origin at the board centre) and lifted by
  `world.calib_origin_in_world`, the single place the board-to-world offset lives. Never bake an
  offset into an extrinsic.

### Tuning versus the control law

- **`control.yaml`'s `tuning:` block is where you tune.** It holds every per-rig trim: the two
  delta fudges, `friction_kc` with its `friction_kc_joint_pos` / `_neg` pair, and the four
  `kp_` / `kd_` `pos` / `ori` scales. Each is a no-op at its sim-parity value.
- The friction assist is directional: breakaway differs by direction, so each joint has two gains,
  chosen by the sign of the **commanded torque**, not of `dq` (that would cancel the friction
  holding a still arm). Measure with `operate/measure_joint_friction.py --directional
  --gravity-flip-joint 3`.
- **Everything under `torque:` is the control law, defined by the sim. Do not tune it to fix the
  rig.** There are no exceptions. `default_kp` once ran at 125.0 on the rig, and tuning `torque:` is
  how thirteen parity tests went red with the controller untouched. `default_kp` is 150.0, the sim's.
- The gain action base is `torque.osc.gain_exp_base`, pinned at 10.0. **Never derive it from
  `kp_limits` and `default_kp`**, or a plant fit that moves `default_kp` also moves what a gain
  action means. Reasons and the remap:
  [OSC_TORQUE_STACK.md](robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md).

### NUC real-time placement and deployment

- Each NUC runs `./run_server.sh`: `pylibfranka_server.py` (an RPyC to shared-memory proxy) pinned to
  CPUs 0-1. It starts one `pylibfranka_control.py` per arm under `chrt -f 80`. That child owns the
  1 kHz libfranka loop and the OSC law. The workstation pushes goals at policy rate.
- **Three placement rules keep the loop real-time.** Breaking one brings back
  `communication_constraints_violation` aborts, which read as a jerk mid-trajectory:
  1. Nothing else shares the loop's core. The RPyC and gripper servers stay on CPUs 0-1.
  2. The core is chosen at spawn from `/proc/interrupts` (`torque.loop.rt_cpu_candidates`).
  3. The loop writes before it computes. Read the docstring of `pylibfranka_control.py` first.
- The law runs at 500 Hz, not 1 kHz, to match robosuite's substep rate. Libfranka matrices are
  column-major (`order="F"`). `Model.zero_jacobian` returns zeros on this build, so
  `franka_jacobian` is used. The torque rate limit against `state.tau_J_d` is mandatory. After a
  recoverable error the loop re-arms holding the pose the arm ended up in.
- `RobotDriver.set_tuning` **raises** on failure instead of warning, unlike the best-effort goal
  pushes: it is session configuration and server sessions outlive their client. Do not swallow it.
- Keep the `SlaveService` base on the server class, or `FrankaGripper`'s `rpyc.classic.connect`
  breaks. Over RPyC send **tuples, not lists** (lists cross as netrefs, one round-trip per element).
- Only the creator may unlink the shared-memory block (`pylibfranka_shm.py`), or a restarting
  child takes the server's channel down.
- NUC modules (`osc_torque_controller.py`, `torque_config.py` and the rest of the NUC set) stay
  numpy-only, with no unguarded package-relative imports.
- **The NUC has no `franka_config`.** `operate/deploy_nuc_server.sh <mario|luigi>` resolves
  `torque:` into a generated `nuc_control_config.py`, and `torque_config.py` reads it, and raises if
  neither exists: no baked-in default. **A gain change reaches the arm only after you re-run the
  deploy script.** To stop a server: `operate/kill_nuc_server.sh`. `operate/bringup.sh` still starts the older
  `start_control.sh`; this stack cannot use that (franky has no torque interface).

### Goal and torque split, and the three limit layers

- The law runs on the NUC; the goal is set here. Anything faster than a policy period (damping,
  Coriolis, torque limiting) goes in `pylibfranka_control.py`. Policy-rate work (goal composition,
  safety shaping, gains) goes in `bimanual_franka.py`. Redeploy after touching the NUC side or `torque:`.
- **There are exactly three limit layers, and adding a fourth is a regression.**
  1. `safety`: `clamp_lead` (EE_POS lead, `ee_pos_lead`), then the world-frame floor under the EE
     sphere (`worktable_brake`).
  2. The OSC wrench caps (`torque.limits.ee_force_max_n`, `ee_moment_max_nm`), applied by norm.
  3. `_enforce_limits` in `pylibfranka_control.py`: torque rate limit, then a clamp below the FR3
     rating (`limits.joint_torque_nm`) on the command plus gravity.
  Nothing else may rescale a goal, a delta or a torque. Bound the command or bound the torque; do not
  scale things silently in between. `_enforce_limits` is the only place tau is rescaled.
- `safety.py` holds pure `(goal, pose) -> goal` clamps. Add no side effects to
  `ActionSafetyScreen`. It works in world frame, treats the EE as a sphere
  (`worktable_brake.ee_sphere`), and does not screen `JOINT_POS` or `home()`. Bimanual arm-repel
  is not implemented.
- One thread pool per subsystem: `BimanualFranka._camera_pool` and `MultiRobotWrapper._pool`. Do not
  share or replace them without thinking about teardown order.
- **`torque.osc.uncouple_pos_ori` is `true`** (two 3x3 inverses). **Do not set it `false`** to cure
  a pure rotation that walks the flange: it inverts the 6x6 near singularities (4974 Nm demanded,
  joint speed 4.7x the datasheet limit, every joint reflexing). Use the compensation below.
- **`torque.osc.cross_coupling_compensation` is `false` in `control.yaml` today.** Turned on, it adds
  a one-sided term that cancels the rotation-to-translation leak (up to 60.8 m/s^2 of linear
  acceleration over 301 poses, to zero), at the price of rotation speed: median 0.88 of commanded,
  0.18 worst. It is a deviation from sim, not a step toward it. Use it for teleop feel. **Keep it
  off when evaluating a sim-trained policy or scoring against a sim reference.** Raise
  `tuning.kp_ori_scale` to about 1.15 to recover speed; do not chase the worst case. Figures:
  [OSC_TORQUE_STACK.md](robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md).
- `torque.osc.lambda_rcond` is not a limit layer; do not delete it as one. It conditions the pinv the
  law already takes and is counted (`RobotDriver.lambda_trunc_ticks`). It matters only with
  `uncouple_pos_ori: false`. Parity tests pin it at 0.0 (`test_osc_stack.py`'s `make_session`)
  because robosuite has no such term. Measured effect:
  [OSC_TORQUE_STACK.md](robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md).
- Read-only diagnostics, not limits: `BimanualFranka._last_osc_goal`, `_last_osc_anchor`,
  `last_ee_wrench`. Nothing in the control path reads them back.

### Action modes, leaders and seeding

- `BimanualFranka` has three modes, all landing on torque: `JOINT_POS` (`l_joint_1..7`, `l_gripper`,
  `r_*`), `EE_POS` (absolute pose `l_{x,y,z,qx,qy,qz,qw,gripper}`, held within `ee_pos_lead` of
  the measured pose), `EE_DELTA` (`goal = ee_pos + delta`, rebuilt from the current pose every
  step, never accumulated; **clip, then fudge**, never the other order). `goal_ori` is latched and
  rewritten only when the commanded rotation delta is nonzero. Details:
  [OSC_TORQUE_STACK.md](robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md).
- `EE_DELTA` anchors on the measured pose. The observation cache never keeps `send_action` fresh
  (`observation.kin_cache_max_age_s` always trips). `torque.loop.publish_decimation` does. A caller
  that computes a delta from its own read passes it back:
  `send_action(action, anchor=robot.read_kinematic_state())`, as `run_residual.py` does.
- `{arm}_gripper` is an absolute normalised position in `[0, 1]` against `gripper.wsg.true_max_mm`,
  or `gripper.franka_hand.open_width_mm` for a Franka Hand, whose observation is the measured width.
  `send_action` clips it and commands it directly; it never integrates. A momentary leader latches
  its own target.
- **A leader and a control mode are one decision.** `operate/teleop_single_arm.py`'s `MODES` table
  is the only place they are paired; `single_arm_teleop.sh` and the homed recorder import it.
- `EE_POS` has no delta envelope in osc.py, so `safety.clamp_lead` is this stack's only bound. The
  leader still owns the working bound: the SpaceMouse holds its target within
  `teleop.spacemouse.max_lead_*` of the arm (`bind_pose_source`).
- **Seed an integrating leader before its first `get_action()`** (`seed_leader`,
  `seed_from_robot`), and again after anything else moves the arm. In `EE_POS` the emitted pose is
  the goal, so an unseeded leader makes the arm jump to `teleop.initial_pos`. **Known gap:**
  `operate/spacemouse_teleop.sh` (bimanual EE_POS) never calls `BimanualSpaceMouse.seed_from_robot`.
- The SpaceMouse device mounting lives in `LINEAR_DEVICE_TO_BASE` and `ANGULAR_DEVICE_TO_BASE`.
  `translation_signs` is identity; a `-1` on top swaps X and Y. Full deflection is one per-step
  delta of `translation_scale` / `rotation_scale`, which must not exceed `torque.delta.pos_max_m` /
  `rot_max_rad` (osc_pose.json's `output_max`).
- Bimanual teleop is a thin shell over two single-arm instances with per-arm calibrations
  (`{id}_left.json`, `{id}_right.json`). Keep `l_` / `r_` prefixes on every bimanual key. Leader
  configs use the per-arm `*LeaderFields` plain dataclass, so draccus does not recurse. See
  [robot/README.md](robot/README.md).

### Cameras and rig profiles

- Camera keys are `cam_1` to `cam_7` everywhere; `role` and `mount` in `cameras.yaml` are metadata
  and never part of a key. A failed read degrades to `blank_frame()` (last image), not an exception.
- `config/rig.yaml` maps each robot config to its arms and cameras. The default single-arm profile
  is `single_arm_right` (the physical right arm). **`single_arm_franka` is the left arm under the
  `r_` key prefix**, on purpose, so old `r_*` datasets stay readable. The key prefix is not the
  physical arm: always resolve through the profile. Code that runs after the robot exists reads
  `robot.config.rig_profile`, never a module constant. `--rig` is the one switch.
- **Which leader device a rig uses is a separate setting** (`teleop_device` in `rig.yaml`). Both
  SpaceMice look identical to the OS, so the wrong one connects and does nothing.
- ARV captures at 8x the output size and downsamples, and drains stale buffers. FRAMOS snaps to a
  supported fps. The point-cloud voxel filter is O(N) numpy, not a KD-tree (the other returned
  different keep-sets run to run), and is off by default. The table filters key on
  `world.worktable.surface_m`, **not** `height_m`. A syntax error in `framos.py` can hide behind
  the guarded import: run `python -m compileall robot/lerobot_camera_framos`. See
  [robot/README.md](robot/README.md).

### Data and run folders

- Data, rollouts and policies stay under `~/franka_data/` (`paths.data_root`). The repo tracks code,
  reference frames and config only.
- **Every run is one dated folder with a manifest:**
  `<data root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`, three levels below the root.
  Create it through the `runs` package, never by joining paths.
  [runs/README.md](runs/README.md) has kinds, the manifest and `python -m runs`.
- **A rollout is filed under the dataset its policy was trained on**, with `<method>` one of `sail`,
  `bspline`, `multifast`; trained policies go under `training/`. See
  [runs/README.md](runs/README.md) and [rollouts/baselines/ROLLOUT.md](rollouts/baselines/ROLLOUT.md).

### Baselines' interpreters

- SAIL and B-Spline run in `.venv-sail` and `.venv-bspline`, **never in `.venv`**. Build them with
  `policy/setup_baseline_envs.sh`; `policy/interpreters.py` is the one place that resolves them.
  Nothing is edited inside either submodule; generated training configs go under `~/franka_data`.

## Commands

- Activate: `source <repo>/.venv/bin/activate`. Setup (venv, packages, config check, baseline venvs;
  safe to re-run, `--no-baselines`, `--dry-run`): `operate/setup_workstation.sh`.
- Every script and its mode: [docs/ENTRYPOINTS.md](docs/ENTRYPOINTS.md).
- Tests: `python tests/run_all.py`.
- Deploy a NUC: `operate/deploy_nuc_server.sh <mario|luigi>`. Check config as the stack sees it:
  `python -m franka_config dump control`.

## Tests

`python tests/run_all.py` runs every offline check as its own process (no arm, NUC, camera or GPU)
and ends with passed, failed and skipped counts. A check with a missing need is skipped, never
passed. A `test_*.py` or `check_*.py` file not registered in `run_all.py` fails the run. Flags:
`--layer <name>`, `--list`, `-v`, `--jobs N`, `--strict`. Layers: `repo_tests`, `config_tests`,
`control_tests`, `calibration_tests`, `policy_tests`, `rollouts_tests`, `sysid_tests`, `viz_tests`,
`runs_tests`. Needs and add-a-check steps: [tests/README.md](tests/README.md).

- **Run `control_tests` after touching** `osc_torque_controller.py`, `bimanual_franka.py`,
  `pylibfranka_control.py`, `safety.py`, `wsg.py` or the SpaceMouse. They compare against robosuite's
  real `OperationalSpaceController` (mujoco and pylibfranka stubbed).
- **Do not "fix" these**:
  - `test_torque_limits_are_the_only_thing_that_rescales_tau` is structural. It reads
    `ControlLoop.run` and rejects a second scaling of tau, any `guard` / `brake` name, and any
    `set_tuning` parameter beyond `friction_kc`. If it fails, a limit layer came back; remove that.
  - **A tuning knob must be pinned in the parity harness.** `make_robot` inherits rig values into both
    sides, so an unpinned knob makes the suite compare the rig to itself.
    `test_every_hardware_knob_is_pinned` fails on a config field not in `_SIM_PARITY_KNOBS`,
    session-side or inert, including one newly added after a merge.
  - `orientation_error` is robosuite's sin-based `0.5*sum(rc_i x rd_i)`. A t-radian error reads
    `sin(t)`. Do not turn it into an axis-angle error: it stops matching the policies' dynamics.
  - `ActionSafetyScreen` is bypassed in parity tests. A parity failure on a downward-z action
    means suspect the worktable floor first.

## When something breaks

[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) holds the symptoms and fixes: arm modes and FCI,
timeouts, gripper faults, stale input, gain changes with no effect, `set_tuning` errors, and the
rest. Three that save the most time:

- A gain change had no effect: you did not re-run `operate/deploy_nuc_server.sh`.
- `communication_constraints_violation`: the loop missed its deadline. Check the placement rules above.
- Frame or point-cloud geometry looks wrong: check the frame convention before the math
  (`python -m franka_config dump world`).
