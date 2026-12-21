# The residual's gripper adds up every frame

How the sim side ([multi-fast](https://github.com/ecai-uw/multi-fast), `sysid-testing`) and the arm
side (`GripperSum` in `rollouts/residual/env_wrapper.py`) sum the residual's gripper. Both must do
the same arithmetic. The arm does it for checkpoints stamped `gripper_running_sum`; multi-fast writes
the stamp when `policy.gripper_running_sum=True`.

## Why

The base commands the gripper at -1 (open) or +1 (close), and both robosuite and the arm act on
which side of 0 the command falls. The residual adds at most `residual_mag` (0.2), or up to 1.0 on
the last step of a chunk with `cumulative_residual`. Neither gets past 0, so the residual has no say
over when the gripper opens or closes.

## The rule

Every executed frame:

    offset  = clip(offset + residual, -1 - base, 1 - base)
    command = base + offset

- `base` is exactly -1, 0 or +1. robosuite's `PandaGripper` reads only the sign, so taking the
  sign of the base changes nothing for the base alone.
- At 0.2 a frame the residual overrules the base on the 6th frame, 0.3 s at 20 Hz.
- The offset carries across chunks and resets with the episode. Only executed frames count.
- The clip stops wind-up. When the base switches to what the residual already forced, the offset
  returns to 0.
- The residual sees the offset as a new observation, `gripper_offset` (1 value, -2 to 2). The next
  command depends on it, so the critic needs it too.
- Position, rotation and gains combine as before.

## How it works in the code

`ResidualPolicyWrapper.step` runs once per executed frame, so the sum lives there. It receives only
`base + residual`, and gets the two back by rounding: the base is a whole number and the residual is
under 0.5. For that to work, the composed gripper slot must hold one frame's residual (no cumsum
along the chunk) and must not be clipped. `GripperSumPolicy` (`utils/fast.py`) and
`StudentPredictor` do this only when the setting is on. multi-fast scripts must import `FAST` from
`utils/fast.py`: the one in stable-baselines3 ignores the setting.

multi-fast's `scripts/distill/test_gripper_running_sum.py` checks the rule without a simulator.

## Train with it

Off by default. Checkpoints trained without it keep working and cannot be resumed with it on, since
the observation and the action's meaning both change. Train the teacher and the student again:

    # teacher: FAST adds gripper_offset to the residual's observations itself
    python train_fast.py ... policy.gripper_running_sum=True

    # student data and student: record and feed the offset too
    python collect_distill_data.py ... 'distill.proprio_keys=[robot0_eef_pos,robot0_eef_quat,robot0_gripper_qpos,controller_state,robot0_eef_vel,gripper_offset]'
    python train_distill.py ... 'data.proprio_keys=[robot0_eef_pos,robot0_eef_quat,robot0_gripper_qpos,controller_state,robot0_eef_vel,gripper_offset]'

Without `gripper_offset` in both lists the student cannot see how far it has pushed, and nothing
warns about it. `eval_distill.py` takes the setting from the student's checkpoint. Leave it off for
reach, which has nothing to grasp. `compare_base_vs_student.py` builds its own `StudentPredictor` without the
teacher's settings, so it does not support these students yet.

Two things to look at in training:

- The gripper residual now has real effect, so exploration noise can open or close the hand. If early
  training drops objects, lower `residual_mag` before anything else.
- The real hand opens to 40 mm and sim to 80 mm. The arm reports open as fully open
  (`robot0_gripper_qpos` 0.04), as sim does, so a held object reads twice as wide as the same object
  in sim: 25 mm gives 0.025 on the arm and 0.0125 in sim.

## What was tested

With robosuite and mujoco stubbed out: numpy and torch composition agree; sim and arm send the same
commands over random bases and residuals, for both `cumulative_residual` settings, both clip bounds
and chunks cut short; `FAST` builds, trains, saves and reloads with the setting on and off. Not
tested: a real simulator run, or training to a result.
