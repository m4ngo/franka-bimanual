#!/usr/bin/env python3
"""sysid/lerobot_to_hdf5 leading_trim and steps_over_qvel_limit on joint paths with known jumps.

The limits come from config (control.yaml franka.max_joint_velocity_rad_s), not a literal.

Run: python tests/sysid_tests/test_leading_trim.py
"""

from __future__ import annotations

import sys

import numpy as np

import franka_config as fc
from sysid.lerobot_to_hdf5 import leading_trim, steps_over_qvel_limit

DT = 0.05
LIMIT = np.asarray(fc.control("franka.max_joint_velocity_rad_s"), dtype=np.float64)


def _path(n: int, jumps: dict[int, float]) -> np.ndarray:
    """(n, 7) joint path. Quiet steps move every joint at 0.1 x its limit; step i (rows i -> i+1)
    in `jumps` moves joint 0 at jumps[i] x joint 0's limit."""
    steps = np.tile(0.1 * LIMIT * DT, (n - 1, 1))
    for i, factor in jumps.items():
        steps[i, 0] = factor * LIMIT[0] * DT
    return np.vstack([np.zeros(7), np.cumsum(steps, axis=0)])


def test_trim_zero_when_every_step_is_physical():
    assert leading_trim(_path(20, {}), DT, 10) == 0


def test_trim_ends_after_the_last_bad_step_in_the_window():
    # Bad steps 0 -> 1 and 2 -> 3: rows 0..2 are dropped, so the trim is 3.
    # Stopping at the first physical step would give 1.
    assert leading_trim(_path(20, {0: 3.0, 2: 3.0}), DT, 10) == 3
    assert leading_trim(_path(20, {0: 3.0}), DT, 10) == 1


def test_trim_ignores_bad_steps_beyond_max_trim():
    assert leading_trim(_path(20, {8: 3.0}), DT, 4) == 0
    assert leading_trim(_path(20, {8: 3.0}), DT, 10) == 9


def test_trim_window_shrinks_on_a_short_path():
    # A 3-row path leaves a window of 1 step, so only step 0 is examined (pins current behaviour).
    assert leading_trim(_path(3, {0: 3.0}), DT, 10) == 1
    assert leading_trim(_path(3, {1: 3.0}), DT, 10) == 0


def test_steps_over_limit_counts_rows_not_joints():
    q = _path(10, {2: 3.0, 5: 3.0})
    q[6:, 1] += 3.0 * LIMIT[1] * DT  # joint 1 also jumps in step 5: the same row, counted once
    assert steps_over_qvel_limit(q, DT) == 2


def test_steps_over_limit_uses_each_joints_own_limit():
    # A step of 1.1 x joint 0's limit is over joint 0 but, if joint 4's limit is higher,
    # under joint 4's.
    assert LIMIT[4] > LIMIT[0]
    step = 1.1 * LIMIT[0] * DT
    on_joint0 = np.zeros((2, 7)); on_joint0[1, 0] = step
    on_joint4 = np.zeros((2, 7)); on_joint4[1, 4] = step
    assert steps_over_qvel_limit(on_joint0, DT) == 1
    assert steps_over_qvel_limit(on_joint4, DT) == 0


def test_steps_over_limit_zero_for_a_quiet_path():
    assert steps_over_qvel_limit(_path(10, {}), DT) == 0

def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
