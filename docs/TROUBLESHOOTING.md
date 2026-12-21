# Troubleshooting

Symptoms, causes and fixes for the bimanual stack. Operator steps for bring-up are in
[README.md](../README.md). Rules and their reasons are in [CLAUDE.md](../CLAUDE.md).
Findings dated 2026-09 come from a hands-on session; nothing here was re-run for this page.

## The arm will not move: robot mode

Read the mode and errors from the NUC before anything else. Preflight, run on the workstation
(`<nuc>` is `mario` or `luigi`, `<robot_ip>` is that arm's `robot_ip` in `config/arms.yaml`;
`python -m franka_config arm right` prints it):

```bash
ssh <nuc>@<server_ip> 'source ~/pylibfranka_env/bin/activate && python -c "
import pylibfranka
s = pylibfranka.Robot(\"<robot_ip>\").read_once()
print(s.robot_mode, s.current_errors)"'
```

You want `RobotMode.Idle []`. The three modes that look alike from the arm:

| Mode | Meaning | Fix |
|---|---|---|
| `UserStopped` | E-stop or external activation device engaged. Motion is rejected with `command not possible in the current mode ("User stopped")` | Release the button |
| `Other` | Brakes locked, or a latched reflex | Unlock the joints in Desk; clear a reflex with `automatic_error_recovery()` (no motion) |
| `Idle` | Ready to arm | None |

`current_errors` stays empty for the first two. It reports only motion and control errors.

**Unlocking and FCI are independent.** FCI can be enabled (port 1337 open, libfranka reads state
fine) while the joints are locked. "Enable FCI" is not the fix for `Other`.

**FCI takes one client at a time.** While this stack holds the control token, any other program that
drives the same arm (for example another user's `panda_control` daemon) cannot connect, and the
reverse. If the server cannot arm, check that nobody else is running a stack against that arm.

Reach Desk with `operate/open_fci.sh <mario|luigi|left|right>`. It forwards port 443 (needs `sudo`,
asks you), then browse `https://localhost`. It must be port 443: Desk redirects to
`https://localhost/desk/` and drops any other port.

## pylibfranka fails on a NUC

`ImportError: libfranka.so.0.18: cannot open shared object file` (seen on mario, 2026-09-05).
The extension's RUNPATH pointed at a build folder that had been reused, and had no `$ORIGIN`, so the
bundled `libfranka.so.0.18` next to it was never found. The fix, run on the NUC:

```bash
patchelf --set-rpath '$ORIGIN:/opt/openrobots/lib' \
  ~/pylibfranka_env/lib/python3.12/site-packages/pylibfranka/_pylibfranka.cpython-312-x86_64-linux-gnu.so
```

(A backup with the suffix `.bak-20260905` was kept.) luigi's extension already had that RUNPATH.
**The fix reverts if anyone reinstalls or upgrades the pylibfranka wheel on that NUC.**
`operate/deploy_nuc_server.sh` copies server sources, not the venv, so it does not undo or redo it.
If the error comes back, this is why. `patchelf` may not be installed on mario.

## Server, deploy and gains

- **A gain change had no effect.** The NUC runs its own copy of `control.yaml`'s `torque:` block.
  Re-run `operate/deploy_nuc_server.sh <mario|luigi>`.
- **`RuntimeError: Cannot resolve the torque block` on the NUC.** The deploy did not write
  `nuc_control_config.py`. Re-run the deploy script; it fails its import check rather than let the
  arm run on a stale gain.
- **`set_tuning` fails with a numpy broadcast error naming (14,) and (7,).** The NUC predates the
  directional friction assist. Re-run the deploy script. `set_tuning` raises on purpose: a swallowed
  failure leaves the arm on an earlier script's assist.
- **`EE force not recorded` at the start of a real rollout.** That NUC's server predates the
  published wrench (it sends a 49-float state bundle, not 55). Re-run the deploy script for it.
- **Arm limp or not tracking.** The server holds the current pose when no goal arrives for
  `torque.loop.stale_goal_timeout_s`. Check the policy loop rate and `~/pylibfranka_server.log` on
  the NUC (the previous run is `~/pylibfranka_server.log.prev`). Stop a server with
  `operate/kill_nuc_server.sh [mario|luigi]`.
- **`communication_constraints_violation`.** The 1 kHz loop missed its deadline. Check the server
  runs under `chrt -f 80` and nothing else loads the cores in `torque.loop.rt_cpu_candidates`. Busy
  kernel threads on CPU 0 were seen on mario (2026-09); the placement rules in
  [CLAUDE.md](../CLAUDE.md) allow that, but watch for violations.
- **UDP timeout kills teleop.** Usually an arm error that did not reach teleop. Read the NUC's
  server log for the real cause.
- **Teleop dies after a rough collision.** Tolerances are set high, so this is rare. Check Desk. If
  nothing is wrong, run teleop again; otherwise Desk may ask for a recalibration.
- **Arms left in a dangerous pose.** In Desk, switch the arm from Execution to Program mode, then
  squeeze the two black buttons on the end effector and guide it by hand.

## Torque and wrist behaviour

- **A pure roll, pitch or yaw walks the flange off its position.** That is what
  `torque.osc.uncouple_pos_ori: true` does without help. Turn on
  `torque.osc.cross_coupling_compensation` (off in `config/control.yaml` today). Do **not** set
  `uncouple_pos_ori: false`; it fixes the same leak by inverting the 6x6 and brings back the fault
  below.
- **Rotation feels sluggish with `cross_coupling_compensation` on.** Expected and bounded: realised
  angular acceleration is `(I - B^T Lp B Lo) t`, with eigenvalues in [0, 1] (measured 0.044 to 1.0
  over 200 poses; median 0.88). Raise `tuning.kp_ori_scale` to about 1.15. A low eigenvalue means that
  pose cannot hold the flange through that rotation; do not chase it.
- **Wrist rotation is violent and every joint reflexes, only at some poses.** Likely
  `uncouple_pos_ori: false` near a singularity. Read `RobotDriver.lambda_trunc_ticks`: nonzero means
  `torque.osc.lambda_rcond` is holding `lambda_full` together and the pose has little rotation
  authority. Zero with the arm still faulting means the gains, not the conditioning. The fault is
  usually `joint_reflex` rather than a torque clamp: the unmodelled `rotor_inertia_kg_m2 * qddot`
  lands in libfranka's external-torque estimate, which is why it fires on the proximal joints.
- **Left arm latched `cartesian_reflex` with nothing touching it** (2026-09-05: translational Z,
  18.86 N, `m_load` 0.0). 18.86 N is about 1.92 kg, close to a WSG-class gripper.
  **Payload is not modelled on either arm.** This stack never sets the load:
  `pylibfranka_server.py`'s `exposed_set_load` raises on purpose, and `config/` has no payload key.
  An unmodelled mass inflates the external-force estimate the reflex compares against, so a modest
  bump can trip it, and the trims already absorb it as a systematic gravity error. Check what is
  physically on the flange (`config/arms.yaml` says `franka_hand` for both arms, with a note that
  a WSG was driven there once). `automatic_error_recovery()` clears the latch safely. Do not set a
  load without re-tuning: it changes the plant the gains and friction trims were identified on.

## Grippers

- **Gripper closes then refuses to open (WSG).** A MOVE that ends with the axis blocked, which is any
  grasp, faults the WSG, and it rejects the next MOVE. `move()` is fire-and-forget, so the reader
  thread is the only place that error shows. It logs at warning level, and the sender sends `STOP()`
  ahead of the next MOVE. Grep the run log for `[WSG] ERR`.
- **FAST STOP latched after a crash.** Reconnecting clears it (`ack_fast_stop()` in `WSG.__init__`).
- **An open Franka Hand reports about half, not 1.0.** The observation is the measured width, and
  "open" commands `gripper.franka_hand.open_width_mm`, narrower than `true_max_mm`. For a base policy
  trained on older recordings, which hold a timed guess instead, run with
  `--robot.gripper_position_source=estimated` (`run_residual.py --estimated-gripper`), or set
  `gripper.franka_hand.position_source`.
- **`no new width for ...` from the gripper.** The width readings stopped and the last one is being
  reported. If they do not come back, reconnect; if that fails, re-run
  `operate/deploy_nuc_server.sh`.
- **Franka Hand stops responding, NUC shows `[rpyc_classic] <defunct>`.** Something opened a second
  hand connection. The hand allows one; a new one cuts off the old, and the next command on the old
  one kills the gripper server with SIGPIPE, with nothing in `~/gripper_server.log`. Re-run
  `operate/deploy_nuc_server.sh`. `operate/check_franka_gripper.py` opens its own connection, so stop
  robot scripts first.

## Cameras and input devices

- **Bad or laggy camera frames.** Check that the drain loop recycles buffers: `logger.debug` in
  ARV's `_fetch_frame` reports how many it drained per call.
- **The FRAMOS camera silently stops existing.** The import guard in
  `robot/lerobot_camera_framos` swallows a syntax error in `framos.py` and a stale `.pyc` can stay
  importable. Run `python -m compileall robot/lerobot_camera_framos` before believing the import.
- **Stale teleop input.** SpaceMouse: check the HID drain loop. Async GELLO: check the read thread is
  alive. `operate/check_spacemouse.py` prints the raw channels.
- **A SpaceMouse connects and does nothing.** The wrong device. Both look identical to the OS; the
  rig's `teleop_device` in `config/rig.yaml` picks one.
- **Arm jumps at the first step of teleop.** An integrating leader was not seeded. See
  [CLAUDE.md](../CLAUDE.md), "Action modes, leaders and seeding".

## Config and frames

- **Geometry in the wrong place.** Check the frame convention before the math.
  `robot_base_in_world` maps base to world directly. `python -m franka_config dump world` shows what
  the stack sees.
- **`ModuleNotFoundError: franka_config`.** Run
  `uv pip install --no-deps -e <repo>/config/franka_config -C editable_mode=compat`, or set
  `FRANKA_CONFIG_DIR`.
- **A venv command fails silently.** The venv is `<repo>/.venv` (for the workstation, under
  `~/franka_ws`), not `~/.venv`.
- **A single-arm script drives the wrong arm.** Check the rig profile. `single_arm_franka` is the
  left arm under the `r_` prefix; `single_arm_right` is the physical right arm, and is the default.
  Both print the profile in their banner.
- **The model class does not load for a new robot config.** LeRobot strips `Config` from the config
  class name and searches the same module. See [robot/README.md](../robot/README.md).
