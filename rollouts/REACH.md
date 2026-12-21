# The real-robot reach task

The reach task: the EE follows a sampled curve to a goal under an analytic base policy, with
no manipulation. The sim version is `sysid/multi-fast/utils/envs/reach.py`. This is its port
to the real FR3, made so a real run and a sim replay of the same run can be compared.

Statements about `sysid/multi-fast` are as of 2026-09 and were not re-checked. Nothing here
was run on the rig for this note.

## Files

- `config/reach.yaml`: this rig's numbers only: `workspace`, `curve`, `orientation`,
  `task`, `base_policy`. Read it as the `reach` section through `franka_config`.
- `robot/lerobot_robot_bimanual_franka/lerobot_robot_bimanual_franka/real_reach_geometry.py`:
  bounds, the derived floor, `sample_episode`.
- `.../real_reach.py`: `RealReach` and `_RobotView`.
- `.../reach_record.py`: the episode record, shared by the rollout and the offline check.
  Format: [docs/EPISODE_HDF5.md](../docs/EPISODE_HDF5.md).
- `rollouts/real_reach_rollout.py`: the hardware driver (`--episodes N`, `--dry-run` sends
  nothing). Runs are filed under `<data root>/rollouts/<rig>/<ts>-real_reach/`.
- `rollouts/real_trajectory_rollout.py`: any LeRobot episode as the "real" side.
  `rollouts/results_json_to_hdf5.py` converts old `results.json` runs.
- `python -m viz episode <run>`: one HTML page per episode, with a `sim_replay.hdf5` overlaid.
- `sysid/multi-fast/scripts/reach/replay_goals_in_sim.py`: the sim side (in the
  submodule, as of 2026-09).
- Offline checks, no robot: `tests/rollouts_tests/check_reach_workspace.py`,
  `check_real_reach_offline.py`, and `tests/viz_tests/check_reach_compare_offline.py`.

## Design choices
- **Sampling is in base frame, not world.** The sim samples in a world where its arm sits
  unrotated; the rig's arm base is rotated, so the same world box would cover a different
  volume. `workspace.bounds_base_m` holds the box relative to the arm, and
  `robot_base_in_world` maps goals out. It is never inverted.
- **The floor is derived, not typed in.** It is `world.worktable.height_m` plus
  `worktable_brake.distance_min_m` plus the EE sphere's worst-case reach (`|center_tool|` plus
  radius), plus `workspace.floor_margin_m`. The sphere term makes it independent of
  orientation, on purpose. If `ActionSafetyScreen` ever fires it rescales the goal and the
  executed trace stops being the commanded curve, so the sampler stays inside the region where
  the screen never fires. `workspace.z_floor_base_m` may only raise the floor (the resolver
  takes the max).
- **A curve is checked whole and redrawn, not clipped.** Bounded endpoints do not bound the
  curve, and clipping would kink the path.
- **The shim only forwards.** `_RobotView` lets sim's `ReachObservationWrapper` run
  unmodified; computing a value there could report one the arm is not running.
- **Segments: `curve.n_segments`.** One segment is a smooth arc; more chain segments
  through a random node with a kink at the junction. `curve.node_velocities` needs
  `n_segments + 1` entries. An early plan chose one segment; the config is the truth now.
  Both sides must sample alike before a trace diff.
- **Reward is dropped.** Sim rewinds state to build rejection and DTW references; a real arm
  cannot, so `RealReach.step` returns 0.0.
- **Orientation is off first.** `orientation.delta_max_deg` 0 and `base_policy.goal_mode:
  delta` give the position-only task; sim uses orientation and `target`.

## Traps still true
- **Gripper slot.** The policy writes 0 for "no manipulation"; `send_action` reads
  `{arm}_gripper` as absolute, so it would close on step one. `task.gripper_norm` holds it open.
- **Units.** `ReachBaseWrapper` emits normalised units; `EE_DELTA` takes metres and a delta
  quaternion. `RealReach._action_to_delta` converts. A mistake is silent: 1.0 reads as 1 m,
  clips to `torque.delta`, and looks like a tracking problem.
- **The delta envelope has no headroom.** `base_policy.max_step * osc_output_max` equals
  `torque.delta.pos_max_m`. `RealReach._assert_delta_envelope` fails at construction.
  Do not raise `torque.delta` to fix it; that is the sim's envelope.
- **An out-of-box start cannot be fixed by resampling** (the curve begins at it); it raises.
- **Sampler defaults use the sim's base position.** In base frame pass the origin, or
  reachability is measured from a point about a metre away.
- **`reach.py` derives `stiffness_exp_scale` from `kp_limits[1]/kp`**, not the pinned
  `torque.osc.gain_exp_base` (as of 2026-09; submodule). A no-op at stock gains, so latent.
- **Plant presets in `sysid/multi-fast/cfg/plant/` replace, they do not inherit.** A preset
  missing a key `fast_default` interpolates fails with `InterpolationKeyError`
  (`sysid_2026_08_17` and `sysid_2026_08_20` already did in 2026-09).
- **Turn `torque.osc.cross_coupling_compensation` off when comparing with sim.** It is a
  deviation from sim, and `control.yaml` has it off today.

## How the real and sim sides pair
A seed cannot pin the same episode on both sides. Sim draws from the global `np.random`,
the real side uses `default_rng`, sim's bounds have no safety floor, and `sample_goal` is a
rejection sampler whose test reads the measured start, so one extra rejection shifts every
later draw. So **the real run samples and the sim replays it.** `episodes.hdf5` holds, per
episode, the post-home start joints, the curve, and per step the OSC goal that was actually
dispatched (after `clip_delta`, the fudge and `ActionSafetyScreen`) plus the raw policy action.

```
python rollouts/real_reach_rollout.py --episodes 5
sysid/multi-fast/scripts/reach/replay_goals_in_sim.sh <run> --episode 0 [--plant <preset>]
```

A residual run's closed-loop twin is `sysid/multi-fast/scripts/reach/rerun_policy_in_sim.py`.
The replay re-issues the absolute goal pose, not the delta, so the controller input is
identical each step and errors do not compound. The figure prints `REPLAY NOT FAITHFUL`
if goal transport is not exact (`viz/page_figure.py`).
Comparison is in base frame, index for index: sim step i consumes real's goal i.

Traps found in the replay (script in the submodule, as of 2026-09):

- `initialization_noise` defaults to a gaussian of 0.02 rad per joint; setting `init_qpos`
  then resetting lands off the start. The replay zeroes it.
- `update_initial_joints` is also needed, or the nullspace bias points at the Panda's `init_qpos`.
- **EE convention.** Sim's controller drives the grip site; the real side drives `O_T_EE`.
  The site is offset along the tool axis and rotated about it. That is not
  `sim_alignment.ee_convention`, which describes the hand body. The replay measures the
  offset at the start pose and maps every goal through it
  (`real_reach_geometry.py`, `reach_record.py`).
- **Read state at the end of the control period.** `RealReach.step` sends, waits out the
  period, then reads; records carry `obs_timing: post_period`. Reading right after
  `send_action` makes real look one step behind sim.
- **The injected curve must be in sim world**, or the cursor never clears the last waypoint.
  The replay refuses to run if the site does not start on waypoint 0.

Any LeRobot episode can be the real side: `real_trajectory_rollout.py --source dataset`
(no arm) or `--source arm` (re-run the goals now). A recording made before a controller
change is not a fair match for a plant fitted after it; `--source arm` is. Sweep `plant=` on
identical commands: fits can differ from stock by more than the success threshold.

## Clearance warning
`ActionSafetyScreen` has no bimanual arm-repel. `workspace.keep_out` is the only
separation, and it is disabled (`keep_out.arm: null`) because the right arm's base pose in
`config/world.yaml` is not trusted. The operator parks the other arm clear and owns that
clearance before every run. In 2026-09 the sampling box came within about 0.17 m of the left
arm's homed EE. Settle this, or shrink the `y` bounds, before any motion.
