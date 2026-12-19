# Remediation 1

Gap (verbatim, verifier, commit 4f22893): S2 registry needs — `rollouts/check_baseline_rollout_offline.py` and `rollouts/check_residual_executor_offline.py` leave out `pyspacemouse`. `rollouts/baselines/rollout_common.py:50` imports `operate.teleop_single_arm` at module top, which imports `lerobot_teleoperator_spacemouse` (`operate/teleop_single_arm.py:41`), whose `spacemouse.py:46` does `import pyspacemouse`. Both checks reach `rollout_common`. A `dynamixel_sdk` need through the gello package could not be ruled out.

## R1 (one task)
Trace the module-top third-party imports of every `rollouts_tests` entry (and, to be safe, every other registry entry that reaches `operate.teleop_single_arm`, `lerobot_teleoperator_*`, or `rollout_common`) transitively through repo modules, including the teleop packages, and add every missing third-party module to its `needs` in `tests/run_all.py`. Lead decision: this is a Spec item (S2: needs come from reading imports).
