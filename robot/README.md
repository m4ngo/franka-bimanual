# robot/

Five LeRobot plugin packages. Each registers its configs with LeRobot's registries
(`@RobotConfig.register_subclass`, `@TeleoperatorConfig.register_subclass`,
`@CameraConfig.register_subclass`), which is how `--robot.type=bimanual_franka` or
`--teleop.type=bimanual_gello` on a command line resolves to a class here.

| Package | What it is |
|---|---|
| `lerobot_robot_bimanual_franka/` | The follower: two FR3 arms, grippers and cameras. See [OSC_TORQUE_STACK.md](lerobot_robot_bimanual_franka/OSC_TORQUE_STACK.md) |
| `lerobot_teleoperator_gello/` | Leader: joint-mode and EE-mode GELLOs ([README](lerobot_teleoperator_gello/README.md)) |
| `lerobot_teleoperator_spacemouse/` | Leader: 3Dconnexion SpaceMice, EE only ([README](lerobot_teleoperator_spacemouse/README.md)) |
| `lerobot_camera_arv/` | Aravis GigE cameras (Basler BFS) |
| `lerobot_camera_framos/` | FRAMOS D415e through FRAMOS's librealsense2 |

Hardware addresses, device paths and scales are in `config/` ([config/README.md](../config/README.md)).
Install the packages with `operate/setup_workstation.sh`.

## Naming a new robot config

LeRobot's `make_device_from_device_class` strips `Config` from the config class name and searches
the config's parent module, then `<parent>.<lowercased name>`, then the `config_x` to `x` form of
the module. So `SingleArmRightConfig` in `config_single_arm_right.py` needs a class `SingleArmRight`
in `single_arm_right.py`. Rename either side and the plugin loads but the robot cannot be built.

`SingleArmFrankaConfig` fills its arm, camera and control-mode fields from its `rig_profile` in
`__post_init__`. `SingleArmRightConfig` only pins `rig_profile`. A profile name belongs in
`config/rig.yaml`, never in a module constant: code that runs after the robot exists reads
`robot.config.rig_profile`.

## Rig profiles

`config/rig.yaml` maps each robot config to its arms and cameras.

- `default_single_arm_profile` is `single_arm_right`, the physical right arm. The single-arm entry
  points use it when `--rig` is not given.
- `single_arm_franka` exposes the **left** arm under the `r_` key prefix. That is deliberate: it keeps
  datasets recorded earlier readable. The key prefix is therefore not the physical arm; always
  resolve through the profile. Before this was fixed, the episode HTML drew `cam_2` over a cloud read
  from `cam_7`.
- `teleop_device` names which physical leader the operator holds. It does not follow the arm.
  Both SpaceMice enumerate as identical HID devices, so a guessed device connects and then does
  nothing.
- Seven cameras are configured, `cam_1` to `cam_7`. `role` and `mount` in `cameras.yaml` are
  metadata, never part of a key. The profile's `cameras` and `depth_cameras` choose which are read.
  Frames are `observation.image_width` by `observation.image_height` RGB. A failed read degrades
  to `blank_frame()` (the last image) instead of raising.

## Teleop stack

Three leaders. All emit the same `l_` and `r_` key prefixes the follower expects. Every bimanual
teleop is a thin shell over two single-arm instances, and per-arm calibrations live in
`{id}_left.json` and `{id}_right.json` under `calibration_dir`. Leader configs use the per-arm
`*LeaderFields` plain dataclass, not a `TeleoperatorConfig` subclass, so draccus does not recurse
through the choice registry when it builds the bimanual command line.

- **Joint-mode GELLO** (`lerobot_teleoperator_gello/gello.py`) reads eight Dynamixel motors per
  arm (seven joints and the gripper) at 57.6 kbps. `_process_action` turns raw counts into radians
  with the calibration offsets, and the gripper into `[0, 1]`. A reader thread keeps `latest_action`
  fresh with EMA smoothing. Joint signs and `calibration_position` live in `GelloLeaderFields`
  (defaults from `config/teleop.yaml`).
- **EE-mode GELLO** (`gello_ee.py`) subclasses `Gello` and runs the joints through `franka_fk.py`
  (modified DH, Craig convention) to emit absolute poses: `{x, y, z, qx, qy, qz, qw, gripper}`.
  `BimanualGelloEE.seed_from_robot()` logs the FK output against the robot's real EE state, a
  sanity check before teleop. GELLO re-derives an absolute pose from the operator's joints every
  tick, so it needs no seeding.
- **SpaceMouse** (`lerobot_teleoperator_spacemouse/spacemouse.py`) integrates twist into an
  absolute EE pose. It reads in a drain loop: pyspacemouse handles one HID report per `read()` and
  the device sends a report per channel at about 100 Hz, so without draining the queue grows and the
  arm keeps following old twist after release. Buttons latch the gripper target (left closes, right
  opens).
  - **Seed it** with `seed_state()` or `BimanualSpaceMouse.seed_from_robot()` before the first
    `get_action()`, and again after anything else moves the arm: `bind_pose_source` only clamps the
    carried target to `max_lead` of the arm. The homed record script re-seeds after every `home()`;
    unseeded, step one of each episode was a `max_lead_m` jump toward where the last one ended.
    `operate/spacemouse_teleop.sh` (bimanual EE_POS) still does not call `seed_from_robot`.
  - **Device mounting** is in `LINEAR_DEVICE_TO_BASE` and `ANGULAR_DEVICE_TO_BASE`.
    `translation_signs` in `teleop.yaml` is identity because that matrix already encodes this rig; a
    `-1` on top swaps X and Y instead of mirroring one axis. `_validate_device_map()` rejects a
    reflection at import. Asserted mapping: `x` to linear Y-, `y` to linear X+, `z` to linear Z+,
    `roll` to angular X+, `pitch` to angular Y+, `yaw` to angular Z-.
  - Full deflection is one per-step delta of `translation_scale` or `rotation_scale`. Neither may
    exceed `torque.delta.pos_max_m` / `rot_max_rad`; the rig runs below them for a gentler feel.
  - An integrating leader has no working bound by itself: a held stick advanced the goal
    `translation_scale x fps` per second and `kp * error` grew without limit. `bind_pose_source` is
    the anti-windup, holding the target within `teleop.spacemouse.max_lead_*` of the measured pose.
    `EE_DELTA` needs none, because the goal is rebuilt from the measured pose every step.

Which leader pairs with which control mode is one table, `MODES` in `operate/teleop_single_arm.py`:

| mode | leader | robot | action units |
|---|---|---|---|
| `spacemouse_delta` | SpaceMouse | `EE_DELTA` | per-step delta, the policy's own action |
| `spacemouse_ee` | SpaceMouse | `EE_POS` | integrated absolute target pose |
| `gello_ee` | GELLO | `EE_POS` | absolute pose through FR3 forward kinematics |
| `gello` | GELLO | `JOINT_POS` | joint setpoints |

`single_arm_teleop.sh` and `lerobot_record_homed_single_arm.py` import it. The recorder once took
`--teleop-mode` and `--control-mode` separately, which let a 5 cm per-tick delta be recorded as an
absolute goal pose.

`lerobot-teleoperate` has no hook between `connect()` and its loop, which is why the single-arm path
goes through `teleop_single_arm.py` (it still imports LeRobot's own `teleop_loop`) and calls
`seed_leader` there.

## Camera stack

- **ARV** (`lerobot_camera_arv/arv.py`), Aravis GigE for Basler BFS. It captures at 8x the
  configured output size (`DOWNSCALE_FACTOR = 8`) and downsamples in software with `INTER_AREA`, to
  avoid cropping on the camera. **Frame drain:** Aravis buffers form a FIFO, so `_fetch_frame` blocks
  for one frame, then drains any newer ready buffers (recycling the older ones) so it decodes the
  freshest image. FRAMOS needs the same, and RealSense's `wait_for_frames()` does it internally.
- **FRAMOS** (`lerobot_camera_framos/framos.py`), D415e (RealSense over GigE) through FRAMOS's
  `pyrealsense2`. RGB and depth share one IP on different GVSP channels. The D415e supports stream
  fps in `{6, 15, 30, 60, 90}`, so `_snap_stream_fps` rounds what LeRobot asks for (often 20) to the
  nearest one.
  - `get_cropped_point_cloud` crops to a world-axis-aligned **box** (the sim collect crop;
    [STUDENT_INPUT_PARITY.md](../rollouts/residual/STUDENT_INPUT_PARITY.md), F8), then drops
    isolated points with `_filter_lone_points`.
  - That filter is an **O(N) numpy voxel bucket count**, not a KD-tree radius query and not
    open3d's `remove_radius_outlier`. The latter kept a different set run to run on identical
    input, which is irreproducible policy input. It is off by default
    (`defaults.framos.blob_filter` in `cameras.yaml`) because it changes what the policy sees.
  - Before it, points more than `table_margin_m` under `world.worktable.surface_m` are dropped
    (`below_table_filter`, on). After it, points within `table_margin_m` of the table top are kept at
    `table_band_keep_fraction` before the random subsample, so the table takes fewer of the
    policy's points. Sim's table hides everything beneath it but keeps its surface at full density.
    Both are keyed to the real table top, **not** the brake plane `height_m`, which would drop most
    of a recorded cloud, table and object bottoms included.
- Both camera modules guard the heavy import with `try/except` in `__init__.py`, so config-only
  consumers can import the configs without Aravis or librealsense2. **The guard also swallows a
  genuine syntax error in `framos.py`** and a stale `.pyc` stays importable. If the FRAMOS camera
  silently stops existing, run `python -m compileall robot/lerobot_camera_framos`.
