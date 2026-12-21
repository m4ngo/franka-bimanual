# OSC Torque Control Stack

This document traces the full path from a policy action to the torques written to libfranka. It covers the robot-side dispatch, the RPyC/shared-memory transport, the NUC-side realtime loop, the OSC math itself, and the safety and recovery logic that sits around it.

The core design choice is simple: the workstation sets goals at policy rate, while the NUC recomputes torques continuously from those goals. The robot never receives a precomputed torque trajectory from the workstation.

## Topology

```mermaid
flowchart TD
    A["Policy action dict"] --> B["BimanualFranka.send_action"]
    B --> C["ActionSafetyScreen"]
    C --> D["RobotDriver / RPyC client"]
    D --> E["FrankaTorqueService on the NUC"]
    E --> F["pylibfranka_control.py realtime loop"]
    F --> G["OSCTorqueController or JointImpedanceController"]
    G --> H["Torque rate limit + clamp"]
    H --> I["libfranka writeOnce / Torques"]

    J["RobotState readOnce"] --> F
    F --> K["shared-memory state publish"]
    K --> D
    D --> L["BimanualFranka.get_observation cache"]
```

The important split is between goal setting and torque computation:

- `BimanualFranka` decides which control mode to use and turns the action into a goal.
- `pylibfranka_server.py` owns the robot session and the shared-memory channel.
- `pylibfranka_control.py` owns the realtime loop and computes the actual torques.

## The Action That Comes In

The robot wrapper exposes three action modes through `BimanualFranka`:

- `EE_DELTA`: action is a per-step Cartesian delta pose.
- `EE_POS`: action is an absolute end-effector pose.
- `JOINT_POS`: action is a 7-joint position target.

Every action also carries `kp` and `kd` gain channels. Those are not direct gains; they are exponentiated into the sim-parity gain range before being sent to the NUC.

The robot-side entry point is [BimanualFranka.send_action](lerobot_robot_bimanual_franka/bimanual_franka.py). It does four things in order:

1. Takes the kinematic snapshot `get_observation()` cached, if it is younger than
   `observation.kin_cache_max_age_s`; otherwise re-reads it (see "Cached state first").
2. Converts the action gains into OSC gain vectors with `resolve_gains()` or joint impedance scalars.
3. Runs the action through `ActionSafetyScreen`.
4. Sends the resulting goal to the NUC through `RobotDriver`.

## Robot-Side Dispatch

### Cached state first

`get_observation()` reads the latest kinematic state from the NUC and caches it. `send_action()` reuses that snapshot only if it is younger than `_KIN_CACHE_MAX_AGE_S` (`observation.kin_cache_max_age_s`, `config/control.yaml`).

For `EE_DELTA`, the anchor matters because the new goal is rebuilt from the measured pose every step. A stale anchor silently eats part of the commanded delta.

**In practice that bound always trips and `send_action` always re-reads.** The snapshot is taken before six camera reads, so it is tens of milliseconds old when `send_action` sees it. That is the right outcome, but it means the cache is not what keeps the anchor fresh. `torque.loop.publish_decimation` is, because the anchor can never be newer than the last state the NUC published. A caller that computes its delta from its own read passes that read back, `send_action(action, anchor=robot.read_kinematic_state())`, and the goal is composed on exactly that pose. `rollouts/residual/run_residual.py` does this every step: a delta computed against one pose and applied to a re-read one moves the goal by however far the arm travelled in between, which cuts effective damping to `kd - kp*dt`.

### Gain remapping

The `kp` and `kd` channels are mapped with the same exponential schedule used by the sim wrapper:

- `kp` becomes a stiffness multiplier over the baseline OSC gain.
- `kd` becomes a damping-ratio multiplier.

In formula form (the same remap as `sysid/multi-fast/utils/envs/libero.py`): `kp = default_kp * base**a_kp`, clipped to `kp_limits`; `damping_ratio = default_damping_ratio * base**a_kd`, clipped to `damping_ratio_limits`; `kd = 2*sqrt(kp)*ratio`.

**The base is `torque.osc.gain_exp_base`, pinned at 10.0, and is never derived from `kp_limits[1] / default_kp`.** It used to be derived, and the sim has since pinned its own (`gain_exp_base` in `cfg/fast_default.yaml`) for the reason that the derivation is unsafe: a plant fit may move `default_kp` off 150, and a gain action must keep meaning "log10 multiplier on the default". Deriving it couples the two, which is how it drifted: `default_kp` 150 to 125 silently took the base from 10 to 12, so a full-scale gain action asked 1500 here against the sim's 1250. `default_kp` is 150.0, osc_pose.json's own default and the sim plant's, checked by `test_default_kp_matches_the_sim_plant`. Everything under `torque:` is sim-defined and none of it is a rig trim; rig trims live under `tuning:`.

In OSC mode, `resolve_gains()` expands those scalars into 6-vectors so the position and orientation blocks can be tuned separately. Optional per-axis scales from the config can further trim position or orientation stiffness/damping.

### The three control modes

The goal itself is composed in `ee_goals.py`: `OSCGoalBuilder` is the workstation half of osc.py's `set_goal`, kept apart from the camera plumbing so it can be read against osc.py in one sitting. `osc_torque_controller.py` is the NUC half.

#### `EE_DELTA`

This is the path used by the delta-action policies. The action already contains a Cartesian delta in workspace units, so `BimanualFranka._osc_goal_delta()` does not accumulate onto a previous goal. Instead, it:

- extracts the position delta from the action,
- converts the delta quaternion to an axis-angle rotation vector,
- adds any cached residual offset from `cache_delta()`,
- clips to the policy envelope with `clip_delta()`,
- applies any configured translation/rotation fudge, and
- updates the persistent orientation goal only when the rotation delta is nonzero.

That last point is load-bearing: pure translation commands must keep the current orientation alive, otherwise the arm tumbles while moving. `goal_ori` is latched across steps and rewritten only when the commanded rotation delta is nonzero; `goal_pos` is rebuilt every step. That asymmetry is what holds orientation while the EE translates.

The delta is clipped to `torque.delta.*` (osc_pose.json's +/-0.05 m and +/-0.5 rad), then the fudge is applied. **Clip, then fudge**: the other order lets `clip_delta` eat the fudge.

#### `EE_POS`

osc.py has no delta envelope for this mode: `scale_action` is only reached on the `control_delta=True` branch, and `position_limits` / `orientation_limits` are null. This stack adds one deviation, `safety.clamp_lead`, which holds every EE_POS goal within `ee_pos_lead` of the measured pose (recorded per step in `BimanualFranka._last_lead_clip`). It bounds the worst case only; the leader owns the working bound.

This mode interprets the action as an absolute pose. `BimanualFranka._osc_goal_absolute()` converts the pose directly into an OSC goal, optionally ignoring the action and parking on the current pose when `ignore_action=True`.

The same cached residual delta offsets from `cache_delta()` are applied here too.

#### Action noise

`action_noise.ActionNoise` adds Gaussian noise to the goal in every mode, just before it is dispatched: to the composed OSC goal (after `clip_delta`, the fudges and the residual, before the worktable screen) and to the `JOINT_POS` joint goal. The latched `goal_ori` is never perturbed. The scales are the robot config's `noise_pos_scale`, `noise_rot_scale` and `noise_joint_scale`, all 0.0 (off) by default; `control.yaml`'s `noise:` block holds the values a run turns on (`lerobot_record_homed_single_arm.py` for teleop recording, `--noise` elsewhere). The action the recording stores is the leader's, without noise. Leaders never add noise of their own.

The action keys are `l_{x,y,z,qx,qy,qz,qw,gripper}` and `r_*` for both EE modes, and `l_joint_1` to `l_joint_7`, `l_gripper`, `r_joint_1` and so on for `JOINT_POS`. `{arm}_gripper` is an absolute normalised position in `[0, 1]` against `gripper.wsg.true_max_mm`, the same units the observation reports, so a recorded episode replays as itself. `send_action` clips it and commands it directly; it does not integrate. The integration used to live in `send_action` and applied to every leader, which pinned GELLO (already absolute) at whichever end the accumulator saturated against. A momentary leader (the SpaceMouse) latches its own target.

#### `JOINT_POS`

This mode sends a joint position target to the server, unscreened: the worktable floor bounds an EE goal pose and a joint-position command has none. The NUC then runs a joint impedance controller instead of OSC.

### Safety before dispatch

All three modes are screened by `ActionSafetyScreen` before being sent.

- `shape_goal()` is the only screen, and applies to the OSC modes. It raises the goal along world-up until the EE collision sphere clears the worktable floor. There is no descent envelope, no joint-space form, and no velocity-domain form: it is a pure position clamp, independent of `kp`/`kd`.

The screen is pure: it transforms `(action, kin_state)` into a safer action without side effects. Keep it that way; it is a pre-dispatch shaping layer, not a place for state.

Details of `safety.py`:

- `clamp_lead` (EE_POS only) pulls an absolute goal back to within `ee_pos_lead` of the measured pose. Then `shape_goal` raises an OSC goal along world-up until the EE collision sphere's lowest point clears `world.worktable.height_m + worktable_brake.distance_min_m`, so the floor wins over the lead clamp. Both are pure clamps with no dependence on gains, measured velocity or the previous step, so a gain sweep cannot move the floor and the floor cannot eat part of a commanded delta.
- It works in **world frame**. It is built with each arm's `robot_base_in_world`, so one table plane covers arms whose bases differ in height or yaw. `goal_z_floor` is a world-frame plane compared against `sphere_bottom_world_z`, not a base-frame bound on goal z.
- The EE is a **sphere**, not a point (`worktable_brake.ee_sphere`, per-arm overridable in `arms.yaml`). Its centre is a TOOL-frame offset that rotates with the gripper, and clearance is measured from the sphere's bottom, so a tilted gripper cannot graze the table while the TCP still reads clear.
- `JOINT_POS` and `home()` are not screened. The floor bounds an EE goal pose and a joint-position command has none; both drive saved configurations with an operator present.
- Bimanual arm-repel is not implemented (see the module docstring and `rollouts/REACH.md` for the clearance warning).

`BimanualFranka._last_osc_goal` and `_last_osc_anchor` are read-only diagnostics, not a limit layer: the goal actually dispatched (post `clip_delta`, post fudge, post `shape_goal`) and the measured pose it was composed on. They let a rollout record what the arm was commanded rather than an estimate of it, which is what makes a sim replay exact. `last_ee_wrench` is the same kind of diagnostic: libfranka's `O_F_ext_hat_K` per arm from the latest state read, recorded by real rollouts as the end-effector force (`rollouts/baselines/ROLLOUT.md`, "End-effector force"). Nothing in the control path reads any of them back.

## Transport Layer

The workstation and the NUC do not share a process. They communicate in two steps:

1. `RobotDriver` opens an RPyC connection to the server and asks it to start the control process for a given robot IP.
2. The server and the control loop exchange goals and state through a single shared-memory block.

The client-side wrapper is [franka_process.py](lerobot_robot_bimanual_franka/franka_process.py).

### Why the split exists

The torque loop cannot live in the same Python process as the RPyC server. Protocol handling is too slow and too GIL-heavy for a 1 kHz tick budget. The shared-memory split avoids that starvation.

### Shared-memory layout

The layout is defined in [pylibfranka_shm.py](lerobot_robot_bimanual_franka/pylibfranka_shm.py).

- The goal block is written by the server and read by the control loop.
- The state block is written by the control loop and read by the server.
- Each block has a seqlock counter, so torn reads are detected instead of blocking.

The goal block holds:

- control mode,
- a monotonically increasing command sequence,
- OSC goal position and quaternion,
- OSC `kp` and `kd` vectors,
- nullspace reference,
- joint targets and joint gains,
- friction and damping tuning knobs,
- uncoupling flag, and
- a running flag.

The state block holds:

- joint position and velocity,
- end-effector position, orientation, and twist,
- recovery count,
- commanded / measured / external-estimate torques,
- control-command success rate,
- guard trip count,
- alive flag, and
- a state sequence number.

### RPyC client behavior

`RobotDriver` only ships goals and reads the latest published state. It does not own any realtime robot handle. Its methods are intentionally non-blocking from the robot's point of view:

- `send_osc_goal()` packs a single flat tuple for the OSC goal.
- `send_joint_goal()` and `send_joint_velocity()` write the joint targets.
- `get_kinematic_state()` reads the latest state bundle and reconstructs the Jacobian locally from the measured pose.

That reconstruction is important because the Jacobian is not sent over the wire.

## Placement rules and what runs where

Three rules keep the loop real-time. They were found by watching `control_command_success_rate`, and breaking one brings back `communication_constraints_violation` aborts, which latch a stiff joint hold mid-trajectory and read as a jerk:

- Nothing else may share the loop's core. The RPyC server and the gripper server are pinned to CPUs 0-1 (`taskset` in `run_server.sh`). `SCHED_FIFO` wins the CPU but does not stop their socket work from landing NET_RX softirqs on the loop's core.
- The loop's core is chosen at spawn from `/proc/interrupts` (`torque.loop.rt_cpu_candidates`). The arm's UDP and the workstation's RPyC both ride one NIC whose MSI-X queues sit on most of CPUs 2-7; steering the IRQs away would need root.
- The loop writes before it computes. The robot grades response latency, not tick duration. See the `pylibfranka_control.py` docstring.

Anything that must respond faster than a policy period (damping, Coriolis, torque limiting) belongs in `pylibfranka_control.py`. Anything at policy rate (goal composition, safety shaping, gains) belongs in `bimanual_franka.py`.

Code facts to keep in mind when editing `pylibfranka_control.py`: libfranka matrices are column-major (`order="F"`); `Model.zero_jacobian` returns all zeros on this build (re-checked under pylibfranka), so the analytic `franka_jacobian` is used; the torque rate limit against `state.tau_J_d` is mandatory; the law runs at 500 Hz because that is robosuite's substep rate; and recoverable errors (reflex, `communication_constraints_violation`, UDP timeout) re-arm torque control holding the pose the arm actually ended up in. `osc_torque_controller.py` and the other NUC modules are deployed to the NUC, so they stay numpy-only with no unguarded package-relative imports; the one import `osc_torque_controller.py` has (`torque_config`) uses the same relative-then-flat try/except as the other NUC modules.

## Getting config onto the NUC

The NUC environment is numpy and pylibfranka only. `franka_config` is not installed there, and a YAML parse plus a directory search has no business in the process that owns the 1 kHz loop. So `operate/deploy_nuc_server.sh <mario|luigi>` resolves `control.yaml`'s `torque:` block on the workstation and writes it next to the server as `nuc_control_config.py`. `torque_config.py` reads it through `franka_config` when that imports, the generated file otherwise, and raises if neither exists. It never falls back to a baked-in default, because a silently stale gain is the failure this indirection exists to prevent. **A gain change therefore reaches the arm only after the deploy script is re-run.** The franky `start_control.sh` is superseded: franky has no torque interface (`operate/bringup.sh` still starts it, so do not use that path for this stack).

## NUC-Side Server

The server is [pylibfranka_server.py](lerobot_robot_bimanual_franka/pylibfranka_server.py). It runs on the NUC and owns only the shared-memory channel and the control process lifecycle.

Each robot IP gets one `_ArmSession`. That session:

- creates the shared-memory block,
- spawns `pylibfranka_control.py` under `taskset` and `chrt -f 80`,
- waits for the control process to publish `S_ALIVE = 1`, and
- exposes the goal setters and state getters over RPyC.

The server also keeps the `SlaveService` base class, because the gripper client expects classic RPyC behavior on the same port. Only the creator of the shared-memory block may unlink it: Python's `resource_tracker` otherwise destroys the segment when any attached process exits, so a restarting control child would take the server's channel down with it. Over RPyC, send **tuples, not lists**: brine encodes immutable values, while lists cross as netrefs that cost a round trip per element and spam `AttributeError` when numpy probes `__array__`.

## Realtime Control Loop

The control loop is [pylibfranka_control.py](lerobot_robot_bimanual_franka/pylibfranka_control.py).

This is the code that actually talks to libfranka. It runs the realtime `readOnce()` / `writeOnce()` cycle and computes torques from the latest goal and state.

### Timing model

The loop is pipelined:

1. Read the robot state.
2. Write the torque prepared on the previous tick.
3. Compute the next torque in the slack that remains before the next state.

That ordering is intentional. Writing first keeps the response path short enough to stay within the realtime budget.

The control law itself is recomputed every other tick (`_CONTROL_DECIMATION = 2`). That matches the sim’s 500 Hz controller cadence more closely than recomputing at the full 1 kHz loop rate. `_enforce_limits` and the write still run every tick.

### Process setup

The loop also does a few things up front to reduce latency jitter:

- pins BLAS thread pools to one thread,
- tries to run under `SCHED_FIFO 80`,
- disables the GC, and
- freezes cyclic GC state so it does not wake up inside the realtime loop.

### Arming and recovery

The loop calls `start_torque_control()` on the robot and retries arming a few times if the robot is still recovering from a previous session or throws a recoverable fault.

If a recoverable error occurs during the loop, it calls `automatic_error_recovery()`, drops back to the unarmed state, and tries again. The control loop also marks the session stale if no new goal arrives for too long and falls back to a hold mode.

### The per-tick flow

At each tick the loop does:

1. Read the robot state.
2. If there is no cached raw torque yet, compute one from the current goal.
3. Apply `_enforce_limits` to the torque prepared on the previous tick.
4. Apply the torque-rate limiter against `state.tau_J_d`.
5. Write the resulting torques.
6. Compute the next raw torque during slack time if this is a control-law tick.
7. Publish state to shared memory every few ticks.

## OSC Torque Computation

The OSC implementation lives in [osc_torque_controller.py](lerobot_robot_bimanual_franka/osc_torque_controller.py).

It is a torque-domain port of robosuite’s `OperationalSpaceController` in `impedance_mode="variable"`.

### Goal setting

The workstation pushes a goal pose and gain vector with `set_osc_goal`. The controller stores:

- the goal position,
- the goal orientation matrix,
- the 6-axis `kp` vector,
- the 6-axis `kd` vector, and
- the initial joint configuration used for nullspace attraction.

`reset_goal()` simply parks the goal on the current EE pose.

### Error terms

On each control tick, `run_controller()` computes:

- Cartesian position error,
- Cartesian velocity error,
- orientation error using robosuite’s cross-product formulation,
- orientation velocity error.

Those are combined into a desired force and a desired torque.

### Operational-space mapping

`opspace_matrices()` builds the operational-space inertia matrices and the nullspace projector from the mass matrix and Jacobian.

Two details matter here:

How the wrench is formed is set by the `uncouple_pos_ori` flag (`torque.osc.uncouple_pos_ori` in `config/control.yaml`, read as `DEFAULT_UNCOUPLE_POS_ORI`; it is also sent to the NUC with each goal). It is `true` in config today. The two settings:

- `false` is osc.py exactly: the wrench is `lambda_full @ [force, torque]`, where `lambda_full` inverts the 6x6 operational-space inertia. The realised acceleration is the commanded one on every axis, with no cross terms. The cost is that the 6x6 can be near singular. Measured values for this are in the comments of `torque.osc.uncouple_pos_ori` and `torque.osc.cross_coupling_compensation` in `control.yaml`; they include 4974 Nm demanded at a near-singular pose and joint speed at 4.7x the datasheet limit.
- `true` forms the two halves separately: `[lambda_pos @ force, lambda_ori @ torque]`, each from a 3x3 inverse. Nothing 6x6 is inverted. The cross terms are not cancelled, so a pure rotation leaks linear acceleration into the flange (up to 60.8 m/s^2 over the 301 poses measured), and a pure rotation walks the flange off its position.

`torque.osc.cross_coupling_compensation` (off in `control.yaml` today) is read only when uncoupling is `true`. It adds the term `-coupling @ (lambda_ori @ desired_torque)` to the force before `lambda_pos` is applied, which cancels the rotation-to-translation leak exactly, because `lambda_pos` is the inverse of the position block. It is one-sided on purpose: cancelling both directions is the 6x6 inverse. Its price is rotation speed, since the compensating force has a moment about the EE: realised angular acceleration is `(I - B^T Lp B Lo) t`, with a median of 0.88 of the command and a worst case of 0.18 over the measured envelope. It is a deviation from sim, not a step toward it: osc.py under `uncouple_pos_ori: true` has the identical leak, same code and same term dropped, and at the sysid anchor sim's is larger. The effective pivot offset from the flange under a pure rotation is 0.216 / 0.280 / 0.089 m (roll / pitch / yaw) on sim's armature-inflated plant against 0.185 / 0.185 / 0.056 m on the FR3, so sim's flange walks 1.2 to 1.6 times further. Sim's EE does not hold position through a rotation either, and a policy trained there learned to correct the walk. So: leave it on for teleop feel, and turn it **off** when scoring against a sim reference or running a sim-trained policy. Its cost is also plant-dependent and worse on the real arm: retained angular authority `(I - B^T Lp B Lo)` at that pose is 0.26 / 0.73 / 1.00 in sim against 0.065 / 0.15 / 1.00 on the FR3. The compensation is one-sided because `goal_ori` is latched across steps and resists with real stiffness, while `goal_pos` is re-anchored on the measured pose every step and cannot; the symmetric form needs the Schur complement `A - B^T A^-1 B`, which is the thing that goes singular. Measured eigenvalues of the retained authority: 0.044 to 1.0 over 200 poses.

`torque.osc.lambda_rcond` (0.005 in `control.yaml`) zeroes small singular values when `lambda_full` is inverted. It is **not** a limit layer and must not be deleted as one: it conditions the pinv the law already takes. `control_utils` says "zero out small singular values for stability", while `np.linalg.pinv`'s default rcond never zeroes anything. It is counted, not silent (`RobotDriver.lambda_trunc_ticks`). It matters only with `uncouple_pos_ori: false`, where `lambda_full` inverts a 6x6 built from a 6x7 Jacobian (one DOF of redundancy, condition number up to about 950) instead of two 3x3 blocks (four DOF, condition number 3 to 17). At a sigma_min(J) = 0.030 pose, a full-scale wrist rotation asked 622 Nm with rcond 0 and 126 Nm with 0.01, and peak joint speed went from 2.3x to 1.0x the datasheet limit (the `lambda_rcond` comment in `config/control.yaml`; the 4974 Nm and 4.7x figures belong to `uncouple_pos_ori: false`, below). At `home_pose` the two are bit-identical. The parity harness pins it at 0.0, which is robosuite's behaviour (robosuite has no conditioning term, so a nonzero value would report as a controller regression on every case); `test_osc_stack.py`'s `make_session` pins it too.

Why `uncouple_pos_ori: false` is not the fix for a flange that walks in a pure rotation: it fixes the same leak by inverting the 6x6 near singularities, which demanded 4974 Nm, put joint speed at 4.7x the datasheet limit, made every joint reflex, and left the arm drifting after the stick was released. The compensation above buys the same position hold from the two 3x3 blocks.

The flag and both modifications are exercised in `tests/control_tests/test_osc_stack.py` (`test_uncouple_flag_matches_robosuite_both_ways`, `test_cross_coupling_compensation_cancels_the_rotation_to_translation_leak`, `test_cross_coupling_compensation_is_one_sided_by_construction`, `test_lambda_conditioning_bounds_the_near_singular_torque`, `test_uncoupling_is_plumbed_to_the_control_loop`).

`orientation_error` is robosuite's sin-based `0.5 * sum(rc_i x rd_i)`, so an error of t radians reads `sin(t)`: a 4% shortfall at the 0.5 rad envelope bound. A test pins this. Do not "fix" it into a true axis-angle error, or the controller stops matching the dynamics the policies were trained on.

The wrench is then capped by norm (`torque.limits.ee_force_max_n` and `ee_moment_max_nm`, counted in `wrench_cap_ticks`) before `J^T`. The parity harness pins the caps at infinity.

Watch `clamp_trips` in the NUC health log: it is the signal that a gain is out of range for the pose.

### Gravity and coriolis

The hardware path adds coriolis compensation only. libfranka already handles gravity internally, so adding full bias compensation would be wrong on this stack.

### Nullspace control

The OSC controller adds nullspace torques so the arm is gently attracted toward its initial joint configuration while executing the task. That reference is seeded on connect and refreshed after homing.

### Friction assist

An optional Coulomb friction feedforward term is added only in OSC mode. It is meant to help break static friction on the real arm; it is not part of sim parity.

## Joint Impedance Path

`JOINT_POS` and homing do not use OSC. They use [JointImpedanceController](lerobot_robot_bimanual_franka/osc_torque_controller.py).

There are two subcases:

- Position hold uses joint-space PD with the mass-matrix-independent stiffness vector and damping capped against the live inertia.
- Joint-velocity mode weights the velocity error through the mass matrix instead.

This path exists because OSC is not the right tool for directly converging to a joint configuration. Homing uses this controller specifically so the arm can approach a saved configuration safely and repeatably.

## Safety and Limits in the NUC Loop

The control loop has a second layer of protection beyond the robot-side safety screen.

### The three limit layers

There are exactly three, each counted, and a fourth is a regression:

1. `safety` bounds where the workstation may command the EE: `clamp_lead`'s EE_POS lead, then the world-frame floor under the collision sphere.
2. The OSC law caps the hand wrench before `J^T` (`torque.limits.ee_force_max_n`, `ee_moment_max_nm`), scaled by norm so the direction is kept ("wrench caps" in the NUC health line). The wrench cap is not in osc.py, so the parity harness pins it at infinity.
3. `_enforce_limits` in `pylibfranka_control.py` bounds what reaches the joints: the torque rate limit, then a clamp set under the FR3 rating (`limits.joint_torque_nm` under `joint_rating_nm`) on the command plus gravity. The measured `tau_J` overshoots what is sent and the robot adds gravity after us, and `tau_j_range_violation` checks the sum.

Nothing else may rescale a goal, a delta or a torque. This stack previously had six overlapping envelopes: a velocity guard with a two-stage brake, a `sqrt(2*a*d)` descent envelope coupled to `kp/kd`, L2 velocity clamps, DLS regularisation, per-joint torque factors and a torque safety factor. The cost was that a gain change stopped mattering somewhere with nothing in the log to say where. Bound the command or bound the torque; do not silently scale things in between.

`torque.osc.cross_coupling_compensation` is likewise not a layer: it adds a term, it does not bound one. `test_torque_limits_are_the_only_thing_that_rescales_tau` is a structural test, not a numerical one. It reads `ControlLoop.run`'s source and rejects any second scaling of tau, any `guard` or `brake` name, and any `set_tuning` parameter beyond `friction_kc`; inside the law it allows only the two counted `_cap_norm` calls on the wrench. It is written that way because a reintroduced velocity guard passes every numerical test in the file; it only fires outside their range.

### Torque limits

`_enforce_limits` is the only bound on what reaches the joints: rate-limit against `state.tau_J_d` at `max_torque_rate_nm_s`, then clamp to the datasheet `joint_torque_nm`. There is no velocity guard. A law that asks past the clamp reads as a saturated joint (`clamp_trips` in the health log), not as a silently rescaled control law.

This guard is intentionally inside the realtime loop because it bounds what actually reaches the joints.

### Torque-rate limit

The torque rate limiter caps the step in commanded torque between ticks. This is mandatory because libfranka rejects abrupt jumps beyond its allowed rate.

### Stale goal handling

If the goal goes stale for long enough, the loop switches to a hold state so the arm stays where it is instead of continuing to act on an outdated command.

## State Flow Back to the Workstation

The control loop publishes state into shared memory. `RobotDriver.get_kinematic_state()` reads that block and returns a tuple containing:

- joint positions,
- joint velocities,
- Jacobian,
- end-effector position,
- end-effector quaternion, and
- end-effector twist.

`BimanualFranka.get_observation()` uses that to build the observation dict, cache the kin snapshot, and expose the latest torques and recovery metadata.

## How the Main Paths Turn Actions Into Torques

### `EE_DELTA`

1. Policy emits delta pose and gains.
2. `BimanualFranka` rebuilds an absolute goal from the current pose plus the delta.
3. Safety clamps the goal against the table and the delta envelope.
4. The server stores the goal in shared memory.
5. The control loop converts goal error and velocity into wrench.
6. OSC maps wrench to joint torques.
7. `_enforce_limits` rate-limits and clamps the final torque.
8. `writeOnce(Torques)` sends the torques to libfranka.

### `EE_POS`

Same as above, except the action already carries the absolute pose instead of a delta. The rest of the chain is identical.

### `JOINT_POS`

1. Policy emits joint targets and gains.
2. `BimanualFranka` shapes the target for table safety.
3. The server stores a joint-goal block.
4. The control loop runs joint impedance instead of OSC.
5. The same `_enforce_limits` still applies.
6. Torques are written to libfranka.

## Other Modules in the Package

- `homing.py`: `home()`'s per-joint speed budget and the ramp that respects it. The budget is a closed-form result about the joint-impedance gains, `tau_fraction * tau_limit / (kd * (1 + lead_margin))`, and the test that asserts it reads it rather than re-deriving it. Joints 5 to 7 bind (the 11 Nm clamp against kd 10, per the `homing:` note in `control.yaml`).
- `torque_config.py`: resolves `control.yaml`'s `torque:` block on either side of the RPyC link (see "Getting config onto the NUC").
- `rig_config.py`: the bridge from `config/rig.yaml` profiles to concrete camera configs and per-arm connection fields. It keeps `franka_config` free of LeRobot imports.
- `wsg.py`: the Schunk WSG (GCL protocol) driver. One socket, two threads (reader and sender) coordinated by a `Condition`. `move()` only reaches the wire when the target actually changes (coalesced by `target_change_thresh_mm`, capped at `min_move_interval_s`), which keeps motion plans from carpet-bombing the gripper, the cause of it feeling laggy. Blocking operations (`HOME`, `GRIP`, `RELEASE`) use a token-matched `_Waiter` queue. `bye()` runs on `close()` to avoid latching FAST STOP.
- `franka_gripper.py`: the native Franka Hand over its own RPyC port, selected automatically when an arm's gripper IP equals its robot IP.

## Validation Scripts

The most relevant sanity checks are:

- [tests/control_tests/check_osc_parity.py](../../tests/control_tests/check_osc_parity.py) for numeric parity against robosuite’s controller.
- [tests/control_tests/check_osc_e2e.py](../../tests/control_tests/check_osc_e2e.py) for the end-to-end goal-to-torque path.
- [operate/check_osc_axes.py](../../operate/check_osc_axes.py) for per-axis physical response.

## Reading Order

If you want to inspect the stack in source order, start here:

1. [bimanual_franka.py](lerobot_robot_bimanual_franka/bimanual_franka.py)
2. [safety.py](lerobot_robot_bimanual_franka/safety.py)
3. [franka_process.py](lerobot_robot_bimanual_franka/franka_process.py)
4. [pylibfranka_server.py](lerobot_robot_bimanual_franka/pylibfranka_server.py)
5. [pylibfranka_control.py](lerobot_robot_bimanual_franka/pylibfranka_control.py)
6. [osc_torque_controller.py](lerobot_robot_bimanual_franka/osc_torque_controller.py)

That order follows the actual command path from policy code to torques.