# CLAUDE.md

## Preferred writing style.
Always write in plain, clear English. Avoid cramming too many adjectives and acronyms together, and make sure to define more technical language. Avoid overcomplicated and bloated speech. Speach in a concise, consistent manner.

Real-world control stack for a **bimanual Franka FR3** setup at TRI. The
workspace is a collection of LeRobot plugin packages plus shell scripts that
drive the standard `lerobot-teleoperate` / `lerobot-record` / `lerobot-replay`
/ `lerobot-train` CLIs against this hardware.

See `README.md` for hardware-specific bring-up procedures (FCI enablement,
control-box power, NUC server, calibration). This file is the codebase-level
orientation.

## Hardware topology

Three machines, two arms, two grippers, six cameras:

- **`franka@deepblue`** workstation (Tailscale). All scripts run here.
  - venv at `~/franka_ws/.venv` — activate before any script.
  - `~/franka_data/` holds rollouts, datasets, trained policies. **Never
    commit data into the repo.**
  - `~/franka_ws/` is this workspace.
- **`mario@192.168.3.10`** NUC controls the **right** arm
  (`192.168.201.10`, Schunk WSG at `192.168.2.20`, RPyC port `18812`).
- **`luigi@192.168.3.11`** NUC controls the **left** arm
  (`192.168.200.2`, native Franka Hand, RPyC port `18813`).
- Six GigE cameras (4× Basler ARV, 2× FRAMOS D415e).

These values are stated here for orientation only — `config/arms.yaml` and
`config/cameras.yaml` are authoritative, and `python -m franka_config arm right`
prints what the stack will actually use.

Each NUC runs `./run_server.sh`, which launches `pylibfranka_server.py` pinned
to **CPUs 0-1**. The server is only an RPyC → shared-memory proxy; it spawns one
`pylibfranka_control.py` child per arm under `chrt -f 80`, pinned to whichever
core takes the fewest device interrupts. That child owns the **1 kHz torque
control loop** (libfranka `readOnce`/`writeOnce`) and the OSC law; the
workstation pushes goals at policy rate over RPyC. Deploy with
`operate/deploy_nuc_server.sh <mario|luigi>`. The franky/net_franky
`start_control.sh` is superseded — franky has no torque interface.

**Three placement rules keep the loop real-time**, all found the hard way by
watching `control_command_success_rate`. Breaking any one of them brings back
`communication_constraints_violation` aborts, which latch a stiff joint hold
mid-trajectory and read as a jerk:

- Nothing else may share the loop's core. The RPyC server and the gripper server
  are pinned to 0-1 for this reason — `SCHED_FIFO` wins the CPU but does not
  stop their socket work from landing NET_RX softirqs on the loop's core.
- The loop's core is chosen at spawn from `/proc/interrupts`
  (`torque.loop.rt_cpu_candidates`). Both the arm's UDP and the workstation's
  RPyC ride one NIC here whose MSI-X queues sit on most of 2-7; steering the
  IRQs away instead would need root.
- The loop writes before it computes. See `pylibfranka_control.py`'s docstring —
  the robot grades response latency, not tick duration.

## Central configuration — read this first

**`config/*.yaml` is the single source of truth for every environment constant**:
world origin, per-arm base poses, arm IPs/ports, camera intrinsics/extrinsics,
control gains, **every torque-loop constant**, limits, per-rig trims, and the
control rate. Nothing outside `config/` should hardcode any of them. See
[config/README.md](config/README.md) for the file-by-file breakdown.

**`control.yaml`'s `tuning:` block is where you tune.** Every per-rig hardware
trim lives there and nowhere else — the delta fudges, `friction_kc` with its
`friction_kc_joint_pos`/`_neg` pair, and the four `kp_`/`kd_` `pos`/`ori` gain
scales. **The friction assist is directional**: breakaway on this arm differs by
which way a joint turns, so each joint carries two gains (14 numbers) selected by
the sign of the *commanded torque* — not of `dq`, which would cancel the friction
holding a still arm. Both vectors equal is exactly the old symmetric behaviour;
measure the split with
`operate/measure_joint_friction.py --directional --gravity-flip-joint 3`. Each is a
no-op at its sim-parity value, and both robot configs read them through
`default_factory`, so the yaml is the only place any of them is written down.
Everything under `torque:` is the *control law*, defined by the sim; do not
tune it to fix the rig. There are **no** declared exceptions — the rig ran
`torque.osc.default_kp` at 125.0 for a while and no longer does, because all plant
identification happens in sim now and this side is the reference. Tuning anything
there is how thirteen parity tests went red with the controller untouched.

Read it through the `franka_config` package (never by parsing YAML yourself):

```python
import franka_config as fc
fc.control_fps()                    # 20 — one rate for teleop/record/rollout/sysid
fc.arm("right").robot_ip
fc.robot_base_in_world("left")      # Pose: p_world = R @ p_base + t
fc.camera("cam_2").calibration.cam_in_world
fc.control("torque.osc.default_kp")
fc.home_q(key="r")                  # from config/home_poses/<default>.json
```

Shell scripts use the same loader via `operate/_config.sh` (`cfg`, `cfg_arm`,
`cfg_rig`, `cfg_cameras`) so the two can never drift.

Hard rules:

- **Quaternions in `config/` are wxyz (scalar first).** scipy is scalar-last;
  `fc.quat_wxyz_to_xyzw` is the only conversion point. Confusing the two once
  produced a silent 180° world rotation.
- **Poses are `<child>_in_<parent>`**, meaning `p_parent = R @ p_child + t`.
  `robot_base_in_world` maps base → world and is **never inverted** by consumers.
- **World is floor-origin**: z=0 floor, real table top `world.worktable.surface_m`
  (0.905), brake plane `world.worktable.height_m` (what the safety brake compares
  against, set above the table on purpose), arm bases 0.912. Camera extrinsics
  are stored in the calibration frame — origin at the board **centre** — and
  lifted by `world.calib_origin_in_world`, which is the single place the
  board-to-world offset lives. Never bake an offset into an extrinsic.
- **Home configurations live only in `config/home_poses/*.json`.** No home `q` vector
  belongs in Python.
- Robot/teleop/camera dataclass fields get their defaults from YAML via
  `default_factory`, so every existing `--robot.*` / `--teleop.*` CLI override
  still works unchanged.
- **A constant defined twice is a bug, even when the values agree.** The
  osc→main merge left both sides' definitions in several modules and the second
  one silently won, so `config/control.yaml` was being read and then discarded.
  If you see a config read followed by a literal assignment to the same name,
  delete the literal.

### Getting config onto the NUC

The NUC env is numpy + pylibfranka only — `franka_config` is not installed
there, and a YAML parse plus a directory search has no business in the process
that owns the 1 kHz loop. So `operate/deploy_nuc_server.sh` resolves
`control.yaml`'s `torque:` block on the workstation and writes it next to the
server as `nuc_control_config.py`.
[torque_config.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/torque_config.py)
is what both sides read it through: `franka_config` when importable, that
generated file otherwise, and a hard error if neither — never a baked-in
default, because a silently stale gain is the failure this indirection exists
to prevent.

**A gain change therefore only reaches the arm once you re-run the deploy
script.** The workstation copy is not what runs the loop.

## Package layout

The repo is **six editable packages** (`franka_config` plus the five `lerobot_*`
projects under `robot/`) and the repo root, which is installed too so
`rollouts`, `policy`, `viz`, `sysid` and the rest import as packages. Everything
else is grouped by purpose:

```
franka_ws/
├── config/                           # YAML: the environment's single source of truth
│   ├── franka_config/                # loader + typed accessors for config/ (import this)
│   └── home_poses                    # config/home_poses/*.json: named home configurations
├── robot/
│   ├── lerobot_robot_bimanual_franka/    # follower: two FR3 arms + grippers + 6 cameras
│   ├── lerobot_teleoperator_gello/       # leader: joint-mode and EE-mode GELLOs
│   ├── lerobot_teleoperator_spacemouse/  # leader: 3Dconnexion SpaceMice (EE only)
│   ├── lerobot_camera_arv/               # Aravis GigE cameras (Basler BFS)
│   └── lerobot_camera_framos/            # FRAMOS D415e via FRAMOS librealsense2
├── operate/                          # rig operation: teleop, record, replay, bring-up, NUC deploy
├── calibration/                      # camera calibration code and per-camera matrices
├── policy/                           # shared diffusion recipe, SAIL / B-Spline training and serving, and policy/pipelines/*.yaml run recipes
├── rollouts/                         # real rollouts: rollouts/baselines/, rollouts/residual/, rollouts/libero_sim/, replay
├── sysid/                            # gain/friction identification; sysid/multi-fast is the sim (submodule)
├── viz/                              # plots, reports, episode and rollout viewers
├── tests/                            # every no-robot check, one <layer>_tests/ folder per layer; run_all.py runs them all
└── docs/
```

Each package self-registers with LeRobot's config registries via
`@RobotConfig.register_subclass`, `@TeleoperatorConfig.register_subclass`, and
`@CameraConfig.register_subclass` decorators — that is how the
`--robot.type=bimanual_franka` / `--teleop.type=bimanual_gello` strings on the
CLI resolve to classes here.

`operate/setup_workstation.sh` is the one-command setup: it builds `<repo>/.venv`
(Python 3.12, uv), installs `requirements.txt` (lerobot v0.5.1), the robot extras,
FRAMOS `pyrealsense2` (skipped with a warning if `~/librealsense2` is not built), the
six packages with `--no-deps -e ... -C editable_mode=compat` and the repo root, checks
that `franka_config` loads, then builds the SAIL and B-Spline venvs (`--no-baselines`
skips those). It is safe to re-run; its header holds the uninstall list.

## Robot stack — `lerobot_robot_bimanual_franka`

- [bimanual_franka.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/bimanual_franka.py)
  — the `Robot` subclass. Holds a `MultiRobotWrapper`, two grippers, six
  cameras, and an `ActionSafetyScreen`. `get_observation()` reads cameras in a
  thread pool while batch-querying both arms' kinematic state in parallel;
  it caches that snapshot for the immediate `send_action()`, bounded by
  `observation.kin_cache_max_age_s`. **In practice that bound always trips and
  `send_action` always re-reads**: the snapshot is taken before six camera
  reads, so it is tens of ms old by the time `send_action` sees it. The cache is
  therefore not what keeps the EE_DELTA anchor fresh — `torque.loop.publish_decimation`
  is, because the anchor can never be newer than the last published state.
  EE_DELTA anchors on the measured pose, so a stale anchor silently eats part of
  the commanded delta. A caller that computes its delta from its own read passes
  that read back, `send_action(action, anchor=robot.read_kinematic_state())`, and
  the goal is composed on exactly that pose. `run_residual.py` does this every
  step: a delta computed against one pose and applied to a re-read one moves the
  goal by however far the arm travelled in between, cutting effective damping to
  `kd - kp·Δt`.
- [franka_process.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/franka_process.py)
  — the RPyC client. Ships *goals*, not per-tick commands: `send_osc_goal`,
  `send_joint_goal` and `send_joint_velocity` are non-blocking pushes, and
  `get_kinematic_state` is a non-blocking read of whatever the server last
  published. **Tuples, not lists** on the wire — brine encodes immutable values;
  lists cross as netrefs that cost a round-trip per element and spam
  `AttributeError` when numpy probes `__array__`.
- [pylibfranka_server.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/pylibfranka_server.py)
  — runs **on the NUC**, not here. The RPyC face of the stack: it owns no robot
  connection, only the shm channel and the control child's lifetime. The service
  **must** keep its `SlaveService` base or `FrankaGripper`'s
  `rpyc.classic.connect` breaks.
- [pylibfranka_control.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/pylibfranka_control.py)
  — runs **on the NUC**, one process per arm. **Read the docstring before
  editing.** Owns the `ActiveControlBase` and the RT loop, recomputing tau from
  the held goal. Constraints encoded there: libfranka matrices are column-major
  (`order="F"`); `Model.zero_jacobian` returns all zeros on this build (re-checked
  under pylibfranka, still zero) so the analytic `franka_jacobian` is used
  instead; torque rate limiting against `state.tau_J_d` is mandatory; the law runs
  at **500 Hz, not 1 kHz**, because that is robosuite's substep rate; the write
  precedes the compute; `_enforce_limits` is the **only** thing that rescales tau
  anywhere in the stack, so nothing else may be added to that path; and
  recoverable errors (reflex, `communication_constraints_violation`, UDP timeout)
  re-arm torque control holding the pose the arm actually ended up in.
- [pylibfranka_shm.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/pylibfranka_shm.py)
  — the goal/state block the two share, with a seqlock so neither ever blocks the
  other. Only the creator may unlink it: Python's `resource_tracker` otherwise
  destroys the segment when *any* attached process exits, so a restarting control
  child would take the server's channel down with it.
- [osc_torque_controller.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/osc_torque_controller.py)
  — robosuite's `OperationalSpaceController` ported 1:1 in
  `impedance_mode="variable"`. Deployed to the NUC alongside the server, so it
  stays numpy-only with no *unguarded* package-relative imports — the one import
  it has (`torque_config`) uses the same relative/flat try-except the other NUC
  modules use. Verify changes with `tests/control_tests/check_osc_parity.py`, which diffs it
  against robosuite's real modules. `lambda_rcond` is pinned at 0.0 there and in
  `tests/control_tests/test_osc_stack.py`'s `make_session`, for the same reason
  `_SIM_PARITY_KNOBS` exists — robosuite has no conditioning term, so a nonzero
  default would report it as a controller regression on every case.
- [ee_goals.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/ee_goals.py)
  — the **workstation** half of osc.py: `set_goal`. `OSCGoalBuilder` composes each
  arm's goal pose and holds the latched `goal_ori`; `osc_torque_controller` is the
  NUC half. Split out so the port can be diffed against osc.py in one sitting
  rather than read out of the middle of `bimanual_franka`.
- [homing.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/homing.py)
  — `home()`'s per-joint speed budget and the ramp that respects it. The budget is
  a closed-form result about the joint-impedance gains
  (`tau_fraction · tau_limit / (kd · (1 + lead_margin))`), and it is **read**, not
  re-derived, by the test that asserts it. Joints 5–7 bind at 0.35 rad/s.
- [torque_config.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/torque_config.py)
  — resolves `control.yaml`'s `torque:` block on either side of the RPyC link.
  See "Getting config onto the NUC" above.
- [rig_config.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/rig_config.py)
  — the bridge from `config/rig.yaml` profiles to concrete camera configs and
  per-arm connection fields. Keeps `franka_config` free of LeRobot imports.
- `BimanualFranka._last_osc_goal` / `_last_osc_anchor` are **read-only
  diagnostics**, not a limit layer: the goal actually dispatched (post
  `clip_delta`, post fudge, post `shape_goal`) and the measured pose it was
  composed on. They exist so a rollout can record what the arm was commanded
  rather than an estimate of it, which is what makes a sim replay exact. Nothing
  in the control path reads them back. `last_ee_wrench` is the same kind of
  diagnostic: libfranka's `O_F_ext_hat_K` per arm from the latest state read,
  which the real rollouts record as the end-effector force
  (`rollouts/baselines/ROLLOUT.md`, "End-effector force").
- [safety.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/safety.py)
  — `ActionSafetyScreen.clamp_lead` (EE_POS only) pulls an absolute goal back to
  within `ee_pos_lead` of the measured pose; then `shape_goal`
  raises an OSC goal along world-up until the EE collision sphere's lowest point
  clears `world.worktable.height_m + worktable_brake.distance_min_m`, so the floor
  wins. That is the whole layer: pure `(goal, pose) → goal` clamps with no dependence on gains,
  measured velocity, or the previous step, so a gain sweep cannot move the floor
  and the floor cannot eat part of a commanded delta.
  - It reasons in **world frame**: constructed with each arm's
    `robot_base_in_world`, so one table plane covers arms whose bases differ in
    height or yaw. The EE is a **sphere**, not a point
    (`worktable_brake.ee_sphere`, per-arm overridable in `arms.yaml`): its centre
    is a TOOL-frame offset that rotates with the gripper and clearance is
    measured from the sphere's bottom, so a tilted gripper can't graze the table
    while the TCP still reads clear. `goal_z_floor` is a **world-frame plane
    compared against `sphere_bottom_world_z`**, not a base-frame goal-z bound.
  - **`JOINT_POS` and `home()` are not screened.** The floor bounds an EE goal
    pose and a joint-position command has none; both drive saved configurations
    with an operator present.
  - Bimanual arm-repel is **not yet implemented** (noted in the module
    docstring).
- [wsg.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/wsg.py)
  — Schunk WSG (GCL protocol) gripper driver. One socket, two threads
  (reader + sender) coordinated by a `Condition`. Designed so `move()` only
  hits the wire when the target actually changes (coalesced by
  `target_change_thresh_mm`, capped at `min_move_interval_s`) — this keeps
  motion plans from carpet-bombing the gripper, which is what makes it feel
  laggy. Blocking ops (`HOME`/`GRIP`/`RELEASE`) use a token-matched
  `_Waiter` queue. `bye()` is called on `close()` to avoid latching FAST STOP.
- [franka_gripper.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/franka_gripper.py)
  — the native Franka Hand, over its own RPyC port. Selected automatically when
  an arm's gripper IP equals its robot IP.

### Robot action schema

`BimanualFranka` has three modes selected by `control_mode`. All land on torque;
`send_action` is robosuite's `set_goal` half, the NUC runs `run_controller`.

- **`JOINT_POS`**: keys `l_joint_1…l_joint_7, l_gripper, r_joint_1…`. Dispatched
  as a joint-impedance goal at `torque.joint_impedance.kp`.
- **`EE_POS`**: keys `l_{x,y,z,qx,qy,qz,qw,gripper}` and `r_*`, an absolute pose
  used as the OSC goal, held within `ee_pos_lead` of the measured pose
  (`safety.clamp_lead`).
- **`EE_DELTA`**: same keys as a delta. `goal = ee_pos + delta`, rebuilt from the
  *current* pose every policy step (never accumulated onto the previous goal),
  delta clipped to `torque.delta.*` (osc_pose.json's ±0.05 m / ±0.5 rad).
  Clip **then** fudge: the other order lets `clip_delta` eat the fudge.

Goal composition — the whole of the `set_goal` half — is in
[ee_goals.py](robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/ee_goals.py),
so it can be read against osc.py without the camera plumbing in between.
`OSCGoalBuilder` holds the one piece of state osc.py is also stateful about:
`goal_ori`, latched across steps and rewritten **only** when the commanded
rotation delta is nonzero. That asymmetry with `goal_pos` (rebuilt every step) is
what holds the EE's orientation while it translates.

The `kp`/`kd` action entries use the sim's exponential remap, matching
`sysid/multi-fast/utils/envs/libero.py`: `kp = default_kp·base^a_kp` clipped to
`kp_limits`, `damping_ratio = default·base^a_kd` clipped to
`damping_ratio_limits`, `kd = 2√kp·ratio`.

**The base is `torque.osc.gain_exp_base`, pinned at 10.0, and must NOT be derived
from `kp_limits[1]/default_kp`.** It used to be, and the sim has since pinned it
too (`cfg/fast_default.yaml: gain_exp_base`, `libero.py:132`) for the reason that
derivation is unsafe: a plant fit is allowed to move `default_kp` off 150, and a
gain action must keep meaning "log10 multiplier on the default". Deriving it
couples the two, which is exactly how it drifted — `default_kp` 150 → 125 silently
took the base 10 → 12, so a full-scale gain action asked 1500 here against the
sim's 1250.

`default_kp` is 150.0, osc_pose.json's own default and the sim plant's, checked by
`test_default_kp_matches_the_sim_plant`. Everything under `torque:` is sim-defined
and none of it is a rig trim; rig trims live under `tuning:`.

`{arm}_gripper` is an **absolute** normalised position in `[0, 1]` against
`gripper.wsg.true_max_mm` (110.0 mm) — the same units the observation reports, so
a recorded episode replays as itself. `send_action` clips it and commands it
directly; it does **not** integrate. A momentary leader latches its own target
(see `SpaceMouse`): the integration used to live in `send_action` and applied to
every leader, which pinned GELLO — already emitting an absolute position — at
whichever end the accumulator saturated against.

Camera frames are `observation.image_width` × `observation.image_height` RGB
and exposed in the observation under `cam_1` … `cam_6` — those are the
canonical keys everywhere; `role`/`mount` in `config/cameras.yaml` are metadata
and never part of the key. Camera failures degrade to `blank_frame()` (last
known image) rather than raising.

**Rig profiles.** `config/rig.yaml` maps each robot config to its arms and
cameras. `single_arm_franka` exposes the **left** FR3 under the `r_` key prefix
(deliberate: it keeps previously recorded `r_*` datasets readable), so the key
prefix is not the physical arm — always resolve through the profile.
`SingleArmFrankaConfig` reads its arm, cameras and control mode from its
`rig_profile` field at construction, so `--rig` (or `--robot.rig_profile`) is the
one switch; every single-arm entry point passes it through. Code that runs after
the robot exists reads `robot.config.rig_profile`, never a module constant — that
is how the episode HTML once drew `cam_2` over a cloud read from `cam_7`.

## Teleop stack

Three leaders, all emitting the **same `l_` / `r_` key prefixes** the follower
expects. The convention: every bimanual teleop is a thin shell over two
single-arm instances; per-arm calibrations live in `{id}_left.json` /
`{id}_right.json` under the `calibration_dir`.

- **Joint-mode GELLO** ([gello.py](robot/lerobot_teleoperator_gello/lerobot_teleoperator_gello/gello.py))
  reads 8 Dynamixel motors per arm (7 joints + gripper) over `DynamixelMotorsBus`
  at 57.6 kbps. `_process_action` normalises raw counts to radians using the
  calibration offsets, then to `[0, 1]` for the gripper. An async reader
  thread keeps `latest_action` fresh with EMA smoothing (alpha defaults 0.99).
  Joint signs and `calibration_position` live in `GelloLeaderFields` —
  hardware-specific defaults from `config/teleop.yaml`.
- **EE-mode GELLO** ([gello_ee.py](robot/lerobot_teleoperator_gello/lerobot_teleoperator_gello/gello_ee.py))
  subclasses `Gello` and runs the joint reading through
  [franka_fk.py](robot/lerobot_teleoperator_gello/lerobot_teleoperator_gello/franka_fk.py)
  (modified-DH Craig convention) to emit absolute EE poses. Output keys are
  `{x, y, z, qx, qy, qz, qw, gripper}`. `BimanualGelloEE.seed_from_robot()`
  is a bring-up helper that logs the FK output against the robot's actual EE
  state for sanity-checking before teleop starts.
- **SpaceMouse** ([spacemouse.py](robot/lerobot_teleoperator_spacemouse/lerobot_teleoperator_spacemouse/spacemouse.py))
  integrates twist into an absolute EE pose; the device output is read in a
  drain-loop because pyspacemouse processes one HID report per `read()` and
  the device emits separate reports per channel at ~100 Hz — without draining,
  the queue builds up and the robot keeps tracking the "old" twist after the
  joystick is released. Buttons latch the gripper target (left=close,
  right=open). Always call `seed_state()` (or `BimanualSpaceMouse.seed_from_robot()`)
  before the first `get_action()` so the integrated pose starts at the actual
  arm pose — and again after anything else moves the arm, since `bind_pose_source`
  only clamps the carried target to `max_lead` of the arm. The homed record
  script re-seeds after every `home()` for this reason; unseeded, step one of each
  episode was a `max_lead_m` jump toward wherever the previous episode ended.
  - **The device mounting lives in `LINEAR_DEVICE_TO_BASE` /
    `ANGULAR_DEVICE_TO_BASE`, not in the sign trims.** `teleop.yaml`'s
    `translation_signs` is identity because that matrix already encodes this
    rig; a `-1` on top of it swaps X and Y rather than mirroring one axis.
    `_validate_device_map()` rejects a reflection at import so a channel can
    never end up mirror-imaged.
  - Full deflection is one per-step delta of `translation_scale` / `rotation_scale`,
    which must not exceed osc_pose.json's `output_max` (`torque.delta.pos_max_m` /
    `rot_max_rad`); the rig runs below it for a gentler feel.

## Camera stack

- **ARV** ([arv.py](robot/lerobot_camera_arv/lerobot_camera_arv/arv.py)) — Aravis GigE
  for Basler BFS. Captures at 8× the configured output resolution
  (`DOWNSCALE_FACTOR = 8`) and software-downsamples with `INTER_AREA` to avoid
  on-camera ROI cropping. **Frame-drain pattern**: Aravis buffers form a FIFO,
  so `_fetch_frame` blocks for one frame then drains any newer ready buffers
  (recycling the older one back to the camera) so we always decode the freshest
  image. The same pattern is needed for FRAMOS — RealSense's
  `wait_for_frames()` does the equivalent internally.
- **FRAMOS** ([framos.py](robot/lerobot_camera_framos/lerobot_camera_framos/framos.py))
  — D415e (RealSense over GigE) via the FRAMOS-built `pyrealsense2`. RGB+depth
  share one IP on different GVSP channels. The D415e only supports stream
  FPS in `{6, 15, 30, 60, 90}`; `_snap_stream_fps` rounds whatever LeRobot
  asks for (often 20) to the nearest supported value.
  - `get_cropped_point_cloud` crops to a world-axis-aligned **box** (matching
    the sim collect crop, `STUDENT_INPUT_PARITY.md` F8), then drops isolated
    points via `_filter_lone_points`. That filter is an **O(N) numpy voxel
    bucket count**, not a KD-tree radius query and not open3d's
    `remove_radius_outlier` — the latter returned a different keep-set
    run-to-run on identical input, which is irreproducible policy input.
    Off by default (`cameras.yaml` `defaults.framos.blob_filter`) because it
    changes what the policy sees.
  - Before that, points more than `table_margin_m` (1 cm) under
    `world.worktable.surface_m` are dropped (`below_table_filter`, on); after it,
    points within `table_margin_m` of the table top are kept at
    `table_band_keep_fraction` (0.25) before the random subsample, so the table
    takes fewer of the policy's points. Sim's table hides everything beneath it,
    but sim does keep the table surface at full density. Both are keyed
    to the real table top, **not** the brake plane `height_m`, which would drop
    ~89% of a recorded cloud, table and object bottoms included.

Both camera modules guard the heavy import with `try/except` in `__init__.py`
so config-only consumers can import the configs without pulling in Aravis or
librealsense2. **That guard also swallows a genuine syntax error in
`framos.py`** and leaves a stale `.pyc` importable — if the FRAMOS camera
silently stops existing, run `python -m compileall robot/lerobot_camera_framos`
before believing the import.

## Scripts

Bash wrappers around the LeRobot CLIs. All scripts assume the venv is active and
read hosts/ports/rates from `config/` via `operate/_config.sh`. `ENTRYPOINTS.md`
groups every real/sim record, replay and compare entry point by purpose.

| Script | What it does | Mode |
|---|---|---|
| `operate/teleop.sh` | Bimanual GELLO joint-mode teleop | `JOINT_POS` |
| `operate/gello_ee_teleop.sh` | Bimanual GELLO EE-mode teleop (FR3 FK on leader) | `EE_POS` |
| `operate/spacemouse_teleop.sh` | Bimanual SpaceMouse EE-mode teleop | `EE_POS` |
| `operate/single_arm_teleop.sh <mode>` | Single-arm teleop, all four leader/mode pairings | per mode |
| `operate/teleop_single_arm.py <mode>` | The driver behind it; owns the `MODES` table | per mode |
| `operate/record_data.sh <repo_id> <n_eps> <task> <resume>` | Record GELLO joint teleop dataset into `recordings/<ds>/<ts>-record/dataset/` → HuggingFace | joint |
| `operate/ee_record_data.sh <repo_id> <n_eps> <task> <resume>` | Record GELLO EE teleop dataset, filed the same way | EE |
| `operate/replay.sh <repo_id> <episode>` | Replay one episode of a recorded dataset | joint |
| `rollouts/replay_dataset.py --mode delta\|ee_pose` | Re-record a whole dataset on the arm; `ee_pose` relabels EE_DELTA actions to the absolute OSC goals they produce (an EE_POS source is screened and replayed as is), `delta` replays deltas as recorded (optionally magnitude-bounded) and refuses an EE_POS source | EE |
| `operate/filter_noop_actions.py --source-repo-id <ds> --target-repo-id <id>` | Copy a recording without its no-op frames; `delta` drops a frame whose delta is below threshold, `ee_pose` one whose target pose did not change from the previous frame (mode classified by reach, `--dry-run` reports counts without decoding video) | — |
| `policy/training/train.sh <repo_id> <policy_repo> <bs> <steps> <policy_type> <resume> <config>` | Train a policy with wandb logging, upload to HF | — |
| `policy/training/lerobot_train_recipe.py <lerobot-train flags>` | lerobot-train for the diffusion base policy on the recipe SAIL and B-Spline share (`policy/diffusion_recipe.py`): the recipe's flags ahead of the caller's, the crop from the image size, B-Spline's EMA, whose weights are what `pretrained_model/` holds, and the baselines' robot state: `observation.state` becomes EE pose + gripper through a saved preprocessor step (`ee_state.JointStateToEEPose`), so rollouts convert the same way. `training/train_diffusion*.sh`, `train_pipeline.py` and the tillicum job all run it | — |
| `operate/rollout_policy.sh <repo_id> <n_eps> <policy_repo>` | Roll out a policy and log trajectories, filed under `recordings/` | EE |
| `operate/home_pose.py` | Save / drive named home configurations (`config/home_poses/*.json`) | joint |
| `rollouts/openpi_client_franka.py` | Single-arm OpenPI inference client; DROID-style joint-velocity observations to a remote websocket policy | joint |
| `operate/deploy_nuc_server.sh <mario\|luigi>` | Resolve `torque:` config, copy the torque server + controller to a NUC, restart under `chrt -f 80` | — |
| `rollouts/real_reach_rollout.py` | Run the reach task on one arm under the analytic base policy; writes `rollouts/<rig>/<ts>-real_reach/episodes.hdf5` (see `EPISODE_HDF5.md`) + per-episode HTML | EE_DELTA |
| `rollouts/real_trajectory_rollout.py --repo-id <ds> --episode N\|--all` | One LeRobot episode, or every episode into one `episodes.hdf5`, as the real side of a sim diff or a fit input; EE_DELTA and EE_POS recordings alike (classified by reach); `--source dataset` (no arm, the recording itself) or `--source arm` (re-run today, EE_POS) | EE_POS |
| `viz/plot_episodes.py` | Animated HTML for a reach run or a dataset trajectory; a `sim_replay.hdf5` beside it is overlaid and `errors.json` written | — |
| `viz/plot_dataset_coverage.py <file.hdf5>` | Coverage figure for one episode file: every EE path and orientation overlaid, each joint's span against the FR3 range, and joint angles over time | — |
| `rollouts/results_json_to_hdf5.py` | Translate a legacy `results.json` / `sim_episode_*.json` run into `episodes.hdf5` / `sim_replay.hdf5` | — |
| `sysid/multi-fast/utils/sysid/episode_hdf5.py <file>` | Describe and validate an episode HDF5 (the one layout every trajectory is stored in) | — |
| `tests/run_all.py [--layer <name>] [--list] [-v]` | Run every offline check under `tests/*_tests/`, one process each; skips with the reason when a need (lerobot, the multi-fast submodule, ...) is missing; exit 1 on any failure | — |
| `tests/viz_tests/check_reach_compare_offline.py` | The sim/real comparison against a synthesised sim record; no robot, no robosuite | — |
| `sysid/multi-fast/scripts/reach/replay_goals_in_sim.py` | Replay a recorded real episode in robosuite into `sim_replay.hdf5`: the real goals re-issued open loop (runs in `sysid/multi-fast/.venv`) | — |
| `sysid/multi-fast/scripts/reach/rerun_policy_in_sim.py` | Re-run a `run_residual.py` reach episode in sim with the same FAST checkpoint, start joints and curve, closed loop, into `sim_replay.hdf5`; `plot_episodes.py` then compares | — |
| `tests/control_tests/check_osc_parity.py` | Diff `osc_torque_controller` against robosuite's real `osc.py` / `control_utils.py` | — |
| `tests/control_tests/check_osc_e2e.py` | Same, but through the whole `send_action` → server path | — |
| `operate/check_osc_axes.py` | Move the arm one OSC axis at a time; reports commanded-vs-measured | EE |
| `sysid/tune.py` | Match real to a sim reference: sweep gains/fudges/`friction_kc`, scored on per-step task response | EE |
| `sysid/lerobot_to_hdf5.py` | Convert a recorded EE_POS LeRobot dataset into the `ee_pose` HDF5 multi-fast's `fit_sim_controller` fits against | — |
| `sysid/merge_episodes.py <out> <files...>` | Join episode files into one fit dataset, with renames and the `_train` / `_validate` split | — |
| `policy/setup_baseline_envs.sh` | Build `.venv-sail` / `.venv-bspline`, the baselines' own interpreters | — |
| `policy/prepare_baseline_datasets.py` | One EE_POS recording → sysid / SAIL / B-Spline HDF5s | — |
| `policy/train_pipeline.py start <policy/pipelines/*.yaml>` | Convert a recording and train all three policies (diffusion base, B-Spline, SAIL) on one shared recipe (`policy/diffusion_recipe.py`) from one yaml, detached, into one run directory; each stage reuses, or resumes from the checkpoint of, an earlier run's same training unless `--retrain <stage>`; `status` (shows a failed stage's error line) / `summary` / `stop` / `retry <stage>` (resumes from the stage's last checkpoint; an OOM beside the other trainings is retried on its own automatically) | — |
| `policy/{sail,bspline}_bridge/train.py` | Train a baseline on its HDF5 in its own venv (`python -m policy.sail_bridge.train`) | — |
| `policy/tillicum/send_datasets.sh <user> <task_* folder>` | Send one task to Tillicum's scrubbed space: `sail.hdf5`, `bspline.hdf5`, the filtered recording stamped in them, and the diffusion job's code, on one password + Duo. `TRAIN_AND_EVAL.md` is the whole record → train → evaluate loop | — |
| `policy/tillicum/fetch_policies.sh <user> <repo_id>` | Bring the trained ZAP base, SAIL and B-Spline policies and their logs back; prints the newest checkpoint of each | — |
| `rollouts/baselines/sail_rollout.sh` | Roll a trained SAIL policy out at `--speed N` with the paper's hardware executor (rows due in time, a fitted spline tracked in pose and velocity, EAG); starts its policy server in `.venv-sail`. Both rollouts home to where the training demonstrations started | EE_POS |
| `rollouts/baselines/bspline_rollout.sh` | Roll a trained B-Spline policy out with upstream's spline loop at `--speed N`; starts its server in `.venv-bspline` | EE_POS |
| `policy/check_policy_server.py <sail\|bspline>` | Handshake + one synthetic inference against a running policy server; the preflight for a new checkpoint | — |
| `tests/rollouts_tests/check_baseline_rollout_offline.py` | Both baseline loops against a fake arm and fake policy servers, plus the servers' request handling under a stubbed robomimic | — |
| `tests/rollouts_tests/check_residual_executor_offline.py` | `run_residual.py`'s EE_POS-base executor against `reach_residual.py`'s own functions and a fake arm: chunk-relative targets, FAST's composition, one-step deltas, the delta-checkpoint refusal, `--rtc`'s timing | — |
| `policy/check_rtc_sampler.py --ckpt <pretrained_model> --dataset <run>/dataset` | A diffusion base's real-time-chunking sampler on its real checkpoint, without the arm: parity with the stock sampler, whether guidance (`--rtc-beta`) pulls a chunk toward the previous one, and the timing that sets `--rtc-delay` | — |
| `viz/rollout_summary.py <task>` | Compare every method's rollouts recorded under one task | — |
| `viz/package_real_eval.py <repo_id>` | The real comparison as one folder and zip: the newest 20-episode run of SAIL 5x, B-Spline 1x/2x/4x, base dp and base dp + ZAP (any checkpoints), their charts, stats, per-episode 3D pages and labelled clips | — |
| `operate/check_spacemouse.py` | Print raw SpaceMouse channels and the base-frame delta they become | — |
| `operate/check_franka_gripper.py --arm <left\|right>` | Open/close one Franka Hand from the terminal and time each command; `--stack` goes through `FrankaGripper.move()` as `send_action` does, `--bench` runs a fixed timing sequence, `--watch` adds when the fingers actually moved | — |
| `operate/measure_joint_friction.py` | Per-joint Coulomb/viscous friction; sets `torque.friction.coulomb_nm` | joint |
| `operate/setup_workstation.sh` | One-command workstation setup: venv, pinned packages, extras, six editable packages, config check, baseline venvs (`--no-baselines`, `--dry-run`) | — |

**The leader and the control mode are one decision, not two.**
`operate/teleop_single_arm.py`'s `MODES` table is the only place they are paired:

| mode | leader | robot | action units |
|---|---|---|---|
| `spacemouse_delta` | SpaceMouse | `EE_DELTA` | per-step delta, the policy's own action |
| `spacemouse_ee` | SpaceMouse | `EE_POS` | integrated absolute target pose |
| `gello_ee` | GELLO | `EE_POS` | absolute pose via FR3 FK |
| `gello` | GELLO | `JOINT_POS` | joint setpoints |

`single_arm_teleop.sh` and `lerobot_record_homed_single_arm.py` both import that
table rather than re-deriving it — the record script used to take `--teleop-mode`
and `--control-mode` independently, which let a 5 cm per-tick delta be recorded as
an absolute goal pose.

**`EE_POS` has no delta envelope in osc.py** — `scale_action` is only reached on
the `control_delta=True` branch, and `position_limits` / `orientation_limits` are
null. This stack adds one deviation: `safety.clamp_lead` holds every EE_POS goal
within `ee_pos_lead` of the measured pose, recorded per step in
`BimanualFranka._last_lead_clip`. It bounds the worst case only; the *leader* still
owns the working bound. An
integrating leader has none by construction: the SpaceMouse advances its target
`translation_scale` per tick whether or not the arm follows, so a held stick ran
the goal away at `translation_scale × fps` and `kp·error` grew without limit. `SpaceMouse.bind_pose_source`
is the anti-windup — it holds the target within `teleop.spacemouse.max_lead_*` of
the measured pose. `EE_DELTA` needs none of this: the goal is rebuilt from the
measured pose every step, so the lead is structurally one clipped delta.

**An integrating leader must be seeded before its first `get_action()`.** In
`EE_POS` the SpaceMouse's emitted pose IS the OSC goal, so unseeded it commands
`teleop.initial_pos` on step one and the arm jumps there. `lerobot-teleoperate`
has no hook between `connect()` and the loop, which is why the single-arm path
goes through `teleop_single_arm.py` (which still imports LeRobot's own
`teleop_loop`) and calls `seed_leader` there. **`spacemouse_teleop.sh` — the
bimanual `EE_POS` path — still has this gap**: `BimanualSpaceMouse.seed_from_robot`
exists and nothing calls it. GELLO needs no seeding; it re-derives an absolute
pose from the operator's own joints every tick.

Device paths (GELLO USB ports, SpaceMouse hidraw nodes) and motion scales come
from `config/teleop.yaml`. **Which** device a single-arm rig uses is a separate
setting — `teleop_device` on the rig profile in `config/rig.yaml` — because the
leader the operator holds is independent of which follower arm it drives. Both
SpaceMice enumerate as identical HID devices, so grabbing the wrong one
connects cleanly and then does nothing.

## Conventions worth following

- **Never hardcode an environment constant.** IPs, ports, gains, limits,
  transforms, rates, device paths, torque-loop constants — `config/*.yaml`, read
  via `franka_config` (or `torque_config` on the NUC side).
- **Tuples over lists at the RPyC boundary.** See `franka_process.py`.
- **The control law runs on the NUC; the goal is set here.** Anything that must
  respond faster than a policy period (damping, Coriolis, torque limiting) belongs
  in `pylibfranka_control.py`; anything at policy rate (goal composition, safety
  shaping, gains) belongs in `bimanual_franka.py`. Re-deploy the NUC side after
  touching it or after editing `torque:` — the workstation copy is not what runs.
- **There are exactly three limit layers, each counted, and adding a fourth is a
  regression.** `safety` bounds *where* the workstation may command the EE
  (`clamp_lead`'s EE_POS lead, then a world-frame floor under the collision sphere);
  the OSC law caps the hand wrench before Jᵀ (`torque.limits.ee_force_max_n` /
  `ee_moment_max_nm`, scaled by norm so the direction is kept, "wrench caps" in the
  NUC health line); `pylibfranka_control`'s `_enforce_limits` bounds *what reaches
  the joints* (torque rate limit, then a clamp set under the FR3 rating —
  `limits.joint_torque_nm` under `joint_rating_nm` — on τ_cmd + gravity, since
  the measured τ_J overshoots what we send, the robot adds gravity after us, and
  `tau_j_range_violation` checks the sum). Nothing else may rescale a goal, a
  delta, or a torque. The wrench cap is not in osc.py, so the parity harness pins
  it at infinity.
  This stack previously had six overlapping envelopes — a velocity guard with
  a two-stage brake, a `sqrt(2·a·d)` descent envelope coupled to `kp/kd`,
  L2 velocity clamps, DLS regularisation, per-joint torque factors, and a
  torque safety factor — and the cost was that a gain change stopped mattering
  somewhere with nothing in the log to say where. Bound the command or bound
  the torque; do not silently scale things in between.
  `torque.osc.cross_coupling_compensation` is likewise not a layer — it *adds* a
  term rather than bounding one. Uncoupling discards `B = Jv M⁻¹ Jwᵀ`, so a pure
  rotation walks the flange (up to 60.8 m/s² of linear acceleration); the
  compensation puts `−B Λ_ori t` back into the force channel, which cancels it
  exactly because `A Λ_pos = I`. It is **one-sided** on purpose: cancelling both
  directions is the 6×6 inverse, since the symmetric form needs the Schur
  complement `A − Bᵀ A⁻¹ B`, which is the thing that goes singular. The asymmetry
  is the right one — `goal_ori` is latched across steps and resists with real
  stiffness, `goal_pos` is re-anchored on the measured pose every step and cannot.
  **It is a deviation FROM sim, not a convergence toward it.** osc.py under
  `uncouple_pos_ori: true` has the identical leak — same code, same term dropped —
  and at the sysid anchor sim's is *larger*: the effective pivot offset from the
  flange under a pure rotation is 0.216/0.280/0.089 m (roll/pitch/yaw) on sim's
  armature-inflated plant against 0.185/0.185/0.056 m on the FR3, i.e. sim's flange
  walks 1.2–1.6× further. So sim's EE does not hold position through a rotation
  either, and a policy trained there learned to correct the walk. Leave it on for
  teleop feel; turn it **off** when evaluating a sim-trained policy or scoring
  against a sim reference. Its cost is also plant-dependent and worse on real: retained angular
  authority `(I − Bᵀ Λ_pos B Λ_ori)` at that pose is 0.26/0.73/1.00 in sim against
  0.065/0.15/1.00 on the FR3.
  `torque.osc.lambda_rcond` is **not** a third layer and must not be deleted as
  one: it conditions the pinv the law already takes — `control_utils` says "zero
  out small singular values for stability" while `np.linalg.pinv`'s default rcond
  never zeroes anything — and it is counted, not silent
  (`RobotDriver.lambda_trunc_ticks`). It matters only with
  `uncouple_pos_ori: false`, where `lambda_full` inverts a 6x6 built from a 6x7
  Jacobian (one DOF of redundancy, cond up to ~950) instead of two 3x3s (four DOF,
  cond 3-17). At a σ_min(J)=0.03 pose a full-scale wrist rotation asked 4974 Nm
  unconditioned and 125 Nm at rcond 0.005, and peak |dq| went 4.7x → 1.4x the
  datasheet joint-velocity limit. At home_pose the two are bit-identical.
- **Pure (action, state) → action transforms in `safety.py`.** Don't push
  side effects into `ActionSafetyScreen`; it is intended to be a pre-dispatch
  shaping layer.
- **One thread pool per subsystem.** `BimanualFranka` keeps a `_camera_pool`;
  `MultiRobotWrapper` keeps a `_pool`. Don't share or replace these without
  thinking about teardown order.
- **`l_` / `r_` prefixes everywhere** for bimanual action/observation keys.
  Leader configs use the per-arm `*LeaderFields` dataclass (a plain dataclass,
  not a `TeleoperatorConfig` subclass) to keep draccus from recursing through
  the choice registry when building the bimanual CLI.
- **No emojis, no extra docs.** Existing files are sparse and direct — match
  that style.
- **Data outside the repo.** Datasets, eval rollouts, and trained policies
  live under `~/franka_data/`. The only thing the repo tracks is code +
  reference frames + config.
- **Every run is one dated folder with a manifest.**
  `<data root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`, always three levels
  below the root. `<kind>` is `recordings`, `training`, `rollouts`, `sysid`,
  `eval` or `calibration`; `<dataset>` is the dataset id with `/` written `__`
  (the rig profile for runs about no dataset). The data root is `paths.data_root`
  in `config/` (`runs.data_root()`; `FRANKA_DATA_ROOT` overrides it for tests).
  Each folder holds `manifest.json`: the command, git commit and diff, a copy and
  hashes of `config/`, input fingerprints and status. `python -m runs list|show|rerun|migrate`
  reads them; see [runs/README.md](runs/README.md). Writers create folders through
  the `runs` package, never by joining paths by hand.
- **A rollout is filed under the dataset its policy was TRAINED on.**
  `~/franka_data/rollouts/<train-dataset>/<timestamp>-<method>/` holds the
  manifest, the episode log, the recorded LeRobotDataset (`dataset/`) and the
  videos for that run, and `<method>` is one of `sail`, `bspline`, `multifast`.
  Grouping by the training dataset rather than by method is what makes the
  comparison readable: every method that learned from one task's demonstrations
  lands side by side, and `viz/rollout_summary.py <task>` prints them as a
  table. The id is carried end-to-end -- the converters stamp it onto the HDF5
  (`--source-repo-id`), the policy servers report it in the `meta` handshake,
  and the rollout files itself under it -- because LeRobot's own `meta/info.json`
  does not record a repo id and the resolved path drops the org prefix. Trained
  policies are runs too: `~/franka_data/training/<train-dataset>/<timestamp>-<method>/`.
  See [rollouts/baselines/ROLLOUT.md](rollouts/baselines/ROLLOUT.md). A `policy/train_pipeline.py`
  run keeps its converted datasets, all three policies, logs and wandb
  links together under `~/franka_data/training/<train-dataset>/<timestamp>-<name>/`,
  driven by a `policy/pipelines/*.yaml`; the rollout scripts take `--ckpt` paths, so
  either layout rolls out the same way. Recordings live under
  `~/franka_data/recordings/<dataset>/<timestamp>-record/dataset/`, and the
  record wrappers take no output folder.
- **The baselines run in their own interpreters, never in `.venv`.** SAIL and
  B-Spline conflict with each other and with lerobot; `policy/setup_baseline_envs.sh`
  builds `.venv-sail` / `.venv-bspline` and `policy/interpreters.py` is the
  one place anything resolves them. The upstream conda recipes are not used:
  both pin a torch with no kernels for the RTX 5090. Nothing is edited inside
  either submodule -- generated training configs live under `~/franka_data`.

## Tests

`python tests/run_all.py` runs every offline check (no arm, NUC, camera or GPU
checkpoint) as its own process and ends with passed / failed / skipped. A check
whose needs are missing is skipped with the reason, never passed; a
`test_*.py` / `check_*.py` file not registered in `run_all.py` fails the run.
Flags: `--layer <name>` (repeatable), `--list` (each check's needs and whether
they are met), `-v`, `--jobs N` (checks at once; default min(CPUs, 4), 1 is serial),
`--strict` (a skip exits 1 too). No pytest needed. See [tests/README.md](tests/README.md).

The checks sit one folder per layer: `repo_tests` (layout and doc links),
`config_tests`, `control_tests`, `calibration_tests`, `policy_tests`,
`rollouts_tests`, `sysid_tests`, `viz_tests`. Needs: the control parity checks
and `test_osc_stack.py` load the `sysid/multi-fast` submodule's robosuite source;
anything that imports `lerobot_robot_bimanual_franka` needs `lerobot` and `rpyc`
(its `__init__` imports them, even for pure code); `config_tests`,
`calibration_tests`, `policy_tests`, `sysid_tests/test_panda_traj.py`,
`viz_tests/test_rollout_summary.py` and `repo_tests/check_layout.py` need only
numpy, scipy, yaml and cv2.

The equivalence tests in `tests/control_tests/` run against robosuite's
**actual** `OperationalSpaceController` class (mujoco and pylibfranka are
stubbed; the real controller and the real `_ArmSession._compute_tau` run). Each
runs alone too:

```
python tests/control_tests/test_osc_stack.py         # send_action → goal → tau vs robosuite
python tests/control_tests/test_spacemouse_action.py # stick deflection → tau vs the sim policy
python tests/control_tests/test_grippers.py          # WSG MOVE coalescing + fault recovery (loopback fake)
```

Run `control_tests` after touching `osc_torque_controller.py`, `bimanual_franka.py`,
`pylibfranka_control.py`, `safety.py`, `wsg.py` or the SpaceMouse. They cover the
gain remap, the delta envelope, the goal-orientation hold rule, both
`uncouple_pos_ori` settings, the nullspace reference, the torque clamp/rate
limiter, and that every hardware-bridging knob is a no-op at its default.

`test_torque_limits_are_the_only_thing_that_rescales_tau` is a **structural**
test, not a numerical one: it reads `ControlLoop.run`'s source and rejects any
second scaling of tau, any `guard`/`brake`-shaped name, and any `set_tuning`
parameter beyond `friction_kc`; inside the law it allows only the two counted
`_cap_norm` calls on the wrench. It is written that way because a reintroduced
velocity guard passes every numerical test in the file — it only fires outside
their range. If it fails, a limit layer came back; that is the thing to remove,
not the assertion.

**A tuning knob must be pinned in the parity harness or it silently disables the
suite.** `make_robot` builds the robot from `SingleArmFrankaConfig`, so any field
it does not override is inherited from the rig and fed to *both* sides of the
comparison — the test then asserts the rig agrees with itself and passes. This
happened: `ee_rotation_fudge=0.35` turned 8 tests red with the control stack
untouched. `_SIM_PARITY_KNOBS` lists what is pinned, and
`test_every_hardware_knob_is_pinned` fails on any config field not classified as
pinned, session-side or inert — **including one newly added to a robot config**,
which is how it should be read when it starts failing after a merge.

Coverage worth knowing about:
- **Per axis**, both signs and several magnitudes: translation matches to ~1e-14,
  rotation to ~1e-8 (robosuite's `quat2mat` rounds through float32).
- **Trajectories over all 3^6 = 729 combinations** of translation/rotation axis
  signs, stepped with the arm state evolving between steps. Single-step tests
  cannot catch a `goal_ori` divergence, because the disagreement only compounds
  once it is carried across steps.
- **Device axis → base axis** for the SpaceMouse, asserted rather than assumed:
  `x→lin Y-  y→lin X+  z→lin Z+  roll→ang X+  pitch→ang Y+  yaw→ang Z-`.

`orientation_error` is robosuite's sin-based `0.5*sum(rc_i x rd_i)`, so a
t-radian error reports `sin(t)` — a 4% shortfall at the 0.5 rad envelope bound.
That is pinned by a test; do not "fix" it into a true axis-angle error or the
controller stops matching the policies' training dynamics.

`ActionSafetyScreen` is bypassed in the parity tests (robosuite has no
equivalent) and tested separately — if a parity test starts failing on a
downward-z action, suspect the worktable floor before the controller.

## When something breaks

The README's "Common errors" section covers the operator-facing failure
modes: UDP timeouts (check NUC SSH logs), rough-collision faults (Franka UI),
arms in a dangerous pose (switch to Program mode and guide-by-hand from the
EE buttons), unresponsive grippers (open question).

For code-level debugging:

- Bad/laggy camera frames → check the drain loop is recycling buffers
  (`logger.debug` in `_fetch_frame` reports how many it drained per call).
- Stale teleop input → SpaceMouse: check the HID drain loop; GELLO async:
  check the read thread is alive.
- Arm limp or not tracking → the server holds the current pose if no goal
  arrives for `torque.loop.stale_goal_timeout_s` (0.5 s). Check the policy loop
  rate and `~/pylibfranka_server.log` on the NUC.
- `communication_constraints_violation` → the RT loop missed its 1 kHz deadline.
  Check the server is running under `chrt -f 80` and that nothing else is
  saturating the cores in `torque.loop.rt_cpu_candidates`.
- A pure roll/pitch/yaw walks the flange off its position → that is what
  `uncouple_pos_ori: true` does on its own, and `cross_coupling_compensation`
  is the fix. Do **not** reach for `uncouple_pos_ori: false`; it fixes the same
  leak by inverting the 6×6 and brings back the fault below.
- Rotation feels sluggish since enabling `cross_coupling_compensation` → expected,
  and bounded: realised angular acceleration is `(I − Bᵀ Λ_pos B Λ_ori) t`, whose
  eigenvalues are provably in [0, 1] (measured 0.044–1.0 over 200 poses). Median
  retention is 0.88; raise `tuning.kp_ori_scale` to ~1.15. Do not chase the worst
  case — a low eigenvalue means that pose genuinely cannot hold the flange through
  that rotation, and forcing it is what `uncouple_pos_ori: false` did.
- Wrist rotation is violent and every joint reflexes, but only at some poses →
  `uncouple_pos_ori: false` near a singularity. Read
  `RobotDriver.lambda_trunc_ticks`: nonzero means `torque.osc.lambda_rcond` is
  holding `lambda_full` together and the pose has little rotation authority;
  zero while the arm still faults means the gains, not the conditioning. The
  fault is usually `joint_reflex` rather than a torque clamp, because the
  unmodelled `rotor_inertia_kg_m2 * qddot` lands in libfranka's external-torque
  estimate — which is why it fires on the proximal joints, not the wrist.
- A gain change had no effect → you did not re-run `deploy_nuc_server.sh`. The
  NUC runs its own copy of `control.yaml`'s `torque:` block.
- `EE force not recorded` at the start of a real rollout → that NUC's server
  predates the published wrench (it sends a 49-float state bundle, not 55).
  Re-run `operate/deploy_nuc_server.sh` for it.
- `RuntimeError: Cannot resolve the torque block` on the NUC → the deploy did
  not write `nuc_control_config.py`. Re-run the deploy script; it fails the
  import check rather than letting the arm run on a stale gain.
- **`set_tuning` fails with a numpy broadcast error naming (14,) and (7,)** →
  the NUC predates the directional friction assist. Re-run
  `operate/deploy_nuc_server.sh <mario|luigi>`. `set_tuning` **raises** rather
  than warning, unlike every other call in `RobotDriver`: goal pushes are
  per-tick and best-effort, but this one is session configuration, and server
  sessions outlive their client — a swallowed failure leaves the arm on an
  earlier script's assist and the run measures a controller nobody configured.
- Point cloud / EE geometry in the wrong place → check the frame convention
  before touching math: `robot_base_in_world` maps base → world directly.
  `python -m franka_config dump world` shows what the stack actually sees.
- `ModuleNotFoundError: franka_config` → run
  `uv pip install --no-deps -e ~/franka_ws/config/franka_config -C editable_mode=compat`,
  or set `FRANKA_CONFIG_DIR`.
- Gripper closes then refuses to open → a MOVE that ends with the axis blocked
  (i.e. any grasp) faults the WSG, which then rejects the next MOVE. `move()` is
  fire-and-forget, so the reader thread is the only place that error is visible;
  it logs at warning level and the sender emits `STOP()` ahead of the next
  MOVE to clear the axis. Grep the run log for `[WSG] ERR`.
- Gripper FAST STOP latched after a crash → re-`connect()` clears it via
  `ack_fast_stop()` in `WSG.__init__`.
- Franka Hand stops responding and the NUC shows `[rpyc_classic] <defunct>` →
  something opened a second hand connection. The hand allows one, a new one cuts
  off the old, and the next command on the old one kills the gripper server with
  SIGPIPE and nothing in `~/gripper_server.log`. Re-run `deploy_nuc_server.sh`.
  `operate/check_franka_gripper.py` opens its own connection, so stop robot scripts first.
