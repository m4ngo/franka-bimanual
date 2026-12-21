# config/

The single source of truth for every environment constant in this workspace:
where the world origin is, where each robot base sits, camera intrinsics and
extrinsics, control gains, safety limits, and the control rate.

Nothing in this repo (outside `sysid/multi-fast/`, which is a reference submodule)
should hardcode any of these values. If you find a duplicate, delete it and
read from here instead.

## Files

| File | Contents |
|---|---|
| `world.yaml` | World frame definition, calibration-frame origin, per-arm `robot_base_in_world`, worktable height (world frame), sim alignment |
| `arms.yaml` | Per-arm NUC hosts, robot/gripper IPs, RPyC ports, gripper kind; home-pose directory |
| `cameras.yaml` | `cam_1` … `cam_7`: type, name, IP, serial, role/mount, resolution, intrinsics + extrinsics |
| `control.yaml` | Every control constant: rates, the `tuning:` trims, the whole `torque:` block (OSC schedule, delta envelope, joint impedance, torque limits, friction, RT loop), worktable floor, RPyC timeouts, homing budget, observation, WSG and Franka Hand params |
| `rig.yaml` | Robot profiles — which arms and cameras each robot config exposes, under which key prefixes, and which leader device drives it |
| `teleop.yaml` | GELLO and SpaceMouse device ports, scales, sign flips, calibration positions |
| `policy.yaml` | Residual/policy normalization contract shared by sysid, rollouts/residual and trained checkpoints |
| `paths.yaml` | `data_root`: where every run folder is written (default `~/franka_data`); see [Data root](#data-root) |
| `calibration.yaml` | ChArUco board specs (one for the intrinsics images, one for the extrinsics images) and IO layout for `calibration/camera_calibration.py` |

## Reading it

Python — via the `franka_config` package (installed editable, see
`operate/setup_workstation.sh`):

```python
import franka_config as fc

fc.control_fps()                     # 20
fc.arm("right").robot_ip             # 192.168.201.10
fc.camera("cam_2").calibration.cam_in_world   # Pose, camera -> world
fc.robot_base_in_world("left")       # Pose, robot base -> world
fc.control("torque.osc.default_kp")  # 150.0
fc.home_q(key="r")                   # from config/home_poses/<default>.json
```

Shell — via the same loader, so the two can't drift:

```bash
source operate/_config.sh
FPS=$(cfg control.rates.control_fps)
eval "$(cfg_arm right)"        # R_SERVER_IP, R_ROBOT_IP, R_PORT, R_SSH, …
eval "$(cfg_rig bimanual_franka)"
```

`FRANKA_CONFIG_DIR` overrides which directory is read, for running against an
alternate rig without editing tracked files.

## Data root

`paths.yaml` holds one key, `data_root`. Run folders are
`<data_root>/<kind>/<dataset>/<timestamp>-<label>/` (see `runs/README.md`).
Read it with `runs.data_root()`, never by joining `~/franka_data` by hand.
`FRANKA_DATA_ROOT` in the environment overrides it, for tests.

## Conventions

- **Quaternions are wxyz (scalar first) everywhere in this directory.** scipy is
  scalar-last; `franka_config.quat_wxyz_to_xyzw` is the only place to convert.
  Mixing the two silently produced a 180-degree world rotation in the past.
- **Poses are named `<child>_in_<parent>`** and mean
  `p_parent = R @ p_child + t`. `robot_base_in_world` maps base coordinates
  into world — it is *not* inverted by consumers.
- **World is floor-origin.** z = 0 is the floor. `world.worktable.surface_m` is the
  real table top; `world.worktable.height_m` is the brake plane the safety floor
  compares against, set above the table on purpose. The arm bases sit at the
  heights in `world.robot_base_in_world`. Read the values with
  `python -m franka_config dump world`; some comments in `world.yaml` still quote
  older numbers, so trust the keys, not the comments. Camera extrinsics are stored in the calibration frame
  — origin at the ChArUco board **centre**, on the table — and lifted by
  `world.calib_origin_in_world`. That single transform is the *only* place the
  board-to-world offset is expressed; the calibration script has no origin knob,
  so moving the world origin never invalidates a calibration.
- **There are exactly three limit layers.** `ee_pos_lead` and `worktable_brake`
  bound *where* the workstation may command the EE; `torque.limits.ee_force_max_n`
  / `ee_moment_max_nm` cap the OSC's hand wrench; `torque.limits` joint clamp and
  rate bound *what reaches the joints*. Nothing else in this directory rescales a
  goal, a delta, or a torque, and a fourth envelope is a regression — the previous six overlapping
  ones are why a gain change could stop mattering with nothing in the log to
  say where.
- **The worktable floor is world-frame.** `world.worktable.height_m` is a single
  plane; `ActionSafetyScreen` lifts each arm's goal through that arm's
  `robot_base_in_world` before comparing, so no per-arm threshold exists. It is
  a pure position clamp — no velocity envelope, no dependence on `kp`/`kd`, so
  a tuning sweep cannot move it.
- **The EE is a sphere, not a point.** `control.yaml`'s
  `worktable_brake.ee_sphere` gives a TOOL-frame centre (rotates with the
  gripper) and a radius; clearance is measured from the sphere's lowest point.
  An arm with a different gripper can override it with its own `ee_sphere`
  under `arms.yaml`. The default radius is a conservative 0.10 m — measure the
  real jaw extent and shrink it to recover workspace near the table.
- **`tuning:` is the tuning surface; `torque:` is the control law.** The `tuning:`
  block holds the two delta fudges, `friction_kc` with its `friction_kc_joint_pos`
  and `_neg` pair, and the four `kp_` / `kd_` `pos` / `ori` scales.
  The friction assist is directional: breakaway differs by which way a joint turns, so
  each joint carries two gains (14 numbers) chosen by the sign of the *commanded
  torque*, not of `dq`, which would cancel the friction holding a still arm. Equal
  vectors are the symmetric behaviour. Measure the split with
  `operate/measure_joint_friction.py --directional --gravity-flip-joint 3`. Everything
  under `tuning:` is a per-rig hardware trim that is a no-op at its sim-parity
  value, and both robot configs read every one of them through
  `default_factory` — so a literal default in a dataclass would win over the
  yaml and is a bug. Everything under `torque:` is defined by the sim the
  policies were trained in; changing it there without changing the sim breaks
  parity rather than fixing the rig.
- **`single_arm_franka` is the left arm under the `r` key prefix**, on purpose, so
  datasets recorded earlier stay readable. `single_arm_right` is the physical
  right arm, and is the value of `default_single_arm_profile` today.
- **The default single-arm rig is `rig.yaml`'s `default_single_arm_profile`.**
  It is only the default: `SingleArmFrankaConfig` resolves everything from its
  `rig_profile` field, which every single-arm entry point sets from `--rig`.
  `operate/single_arm_teleop.sh` reads it for its banner and passes it on as
  `--rig`, and both single-arm drivers use it as their argparse default, so the
  rig a script names is always the rig that connects. It used to be restated in
  the wrapper, which printed `single_arm_right` while the left arm's server was
  the one being dialled.
- **The leader device is not derived from the arm.** `rig.yaml`'s
  `teleop_device` names which physical GELLO/SpaceMouse the operator holds; it
  is independent of which follower arm the profile drives. Both SpaceMice
  enumerate as identical HID devices, so an inferred device connects
  successfully and then silently does nothing.
- **Home configurations live only in `config/home_poses/*.json`**, named in
  `arms.yaml` (`home_poses.default`). No home `q` vector belongs in Python;
  read one with `fc.home_q(key="r")`.
- **`cross_coupling_compensation` is off.** `torque.osc.cross_coupling_compensation`
  is `false` in `control.yaml` today; its comment and
  [OSC_TORQUE_STACK.md](../robot/lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md)
  say what turning it on does.
- **`config/` holds data only.** The loader lives in `franka_config/`.
- **A constant defined twice is a bug, even when the values agree.** If a module
  reads a value from here and then assigns a literal to the same name, the
  literal wins and this file is decoration. Delete the literal.
- **`torque:` is read on both machines.** The NUC has no `franka_config`, so
  `operate/deploy_nuc_server.sh` resolves that block here and ships it as
  `nuc_control_config.py`; `torque_config.py` is what both sides read it
  through. Derived quantities (the action→gain exponential bases) are computed
  from `torque.osc.*`, never configured separately.

## After editing

Values are cached per process, so restart anything running. To check what the
stack will actually see:

```bash
python -m franka_config dump control
python -m franka_config dump control.torque   # dotted paths work too
python -m franka_config cameras
```

**Editing `torque:` is not enough on its own** — re-run
`operate/deploy_nuc_server.sh <mario|luigi>` or the arm keeps running the gains
from the last deploy.

Recalibrating a camera: run `python calibration/camera_calibration.py --cam cam_2`;
it prints a ready-to-paste `cameras.yaml` calibration block in the calibration
frame (board-centre origin — no world offset baked in, in any axis).
