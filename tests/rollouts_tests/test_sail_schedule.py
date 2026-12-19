#!/usr/bin/env python3
"""rollouts/baselines/sail_schedule.ScheduledPlan on a plan whose answer is known by hand.

Run: python tests/rollouts_tests/test_sail_schedule.py
"""

from __future__ import annotations

import sys

import numpy as np

from rollouts.baselines.sail_schedule import ScheduledPlan

FAST_HZ = 10.0
SLOW_HZ = 5.0
T_OBS = 2.0


def _plan(n: int = 8, **kw) -> ScheduledPlan:
    # Row k: x = 0.5 k (m), y = 0.1 k^2, z = 1, a rotation about z of 0.05 k rad, gripper 0.1 k.
    # A cubic least-squares fit reproduces a quadratic exactly, so the fit hits every row.
    k = np.arange(n, dtype=float)
    rows = np.zeros((n, 7))
    rows[:, 0] = 0.5 * k
    rows[:, 1] = 0.1 * k ** 2
    rows[:, 2] = 1.0
    rows[:, 5] = 0.05 * k
    rows[:, 6] = 0.1 * k
    return ScheduledPlan(rows, T_OBS, FAST_HZ, SLOW_HZ, precision=False, window=3,
                         knot_rows=4, **kw)


def test_raises_below_four_rows():
    for n in (0, 1, 2, 3):
        try:
            ScheduledPlan(np.zeros((n, 7)), 0.0, FAST_HZ, SLOW_HZ, precision=False,
                          window=3, knot_rows=4)
        except ValueError:
            continue
        raise AssertionError(f"{n} rows did not raise")
    ScheduledPlan(np.zeros((4, 7)), 0.0, FAST_HZ, SLOW_HZ, precision=False,
                  window=3, knot_rows=4)


def test_times_step_at_the_fast_rate():
    p = _plan()
    assert len(p) == 8
    # Without precision every step lasts 1/10 s from t_obs: 2.0, 2.1, ... 2.7.
    assert np.allclose(p.times, T_OBS + 0.1 * np.arange(8)), p.times
    assert p.start == T_OBS and abs(p.end - 2.7) < 1e-12


def test_pose_hits_each_row_at_its_time():
    p = _plan()
    for k in range(8):
        pos, rot = p.pose(T_OBS + 0.1 * k)
        assert np.allclose(pos, [0.5 * k, 0.1 * k * k, 1.0], atol=1e-6), (k, pos)
        assert np.allclose(rot.as_rotvec(), [0, 0, 0.05 * k], atol=1e-6), (k, rot.as_rotvec())


def test_pose_clamps_outside_the_plan():
    p = _plan()
    assert np.allclose(p.pose(0.0)[0], p.pose(p.start)[0])
    assert np.allclose(p.pose(99.0)[0], p.pose(p.end)[0])


def test_velocity_matches_a_finite_difference_of_pose():
    p = _plan()
    h = 1e-4
    for t in (2.15, 2.35, 2.55):
        lin, ang = p.velocity(t)
        fd = (p.pose(t + h)[0] - p.pose(t - h)[0]) / (2 * h)
        assert np.allclose(lin, fd, atol=1e-4), (t, lin, fd)
        # Yaw rate is 0.05 rad per 0.1 s = 0.5 rad/s about z.
        assert np.allclose(ang, [0, 0, 0.5], atol=1e-4), (t, ang)
        # d/dt of x = 0.5 k with k = 10 (t - 2) is 5 m/s.
        assert abs(lin[0] - 5.0) < 1e-4, lin


def test_velocity_is_zero_outside_the_plan():
    p = _plan()
    for t in (p.start - 0.1, p.end, p.end + 1.0):
        lin, ang = p.velocity(t)
        assert not lin.any() and not ang.any()


def test_index_at_and_entry():
    p = _plan()
    assert p.index_at(T_OBS) == 0.0
    assert abs(p.index_at(2.35) - 3.5) < 1e-9
    assert abs(p.index_at(2.7) - 7.0) < 1e-9
    assert p.index_at(0.0) == 0.0 and p.index_at(9.0) == 7.0  # clamped
    # entry: first row not yet due. At a row's own time that row is still taken (side="left").
    assert p.entry(T_OBS) == 0
    assert p.entry(2.3) == 3
    assert p.entry(2.35) == 4
    assert p.entry(0.0) == 0
    assert p.entry(9.0) == 8  # past the end: one past the last row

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
