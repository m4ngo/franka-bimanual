#!/usr/bin/env python3
"""Panda reference trajectories: chirp shape and the ramp-out envelope. numpy only.

Run: python tests/sysid_tests/test_panda_traj.py
"""

from __future__ import annotations

import sys

import numpy as np

from sysid import panda_traj

X_ANCHOR = np.array([0.4, 0.0, 0.4])
Q_ANCHOR = np.array([0.0, 1.0, 0.0, 0.0])  # xyzw, unit


def test_chirp_trajectory_shape_finite_unit_quat():
    t = np.linspace(0.0, 8.0, 161)
    x, dx, quat, rot = panda_traj.build_chirp_trajectory(
        t, X_ANCHOR, Q_ANCHOR, amp_x=0.02, amp_y=0.02, amp_z=0.02,
        amp_rx=0.05, amp_ry=0.05, amp_rz=0.05)
    n = len(t)
    assert x.shape == (n, 3) and dx.shape == (n, 3) and quat.shape == (n, 4)
    for name, a in (("x_des", x), ("dx_des", dx), ("quat_des", quat)):
        assert np.all(np.isfinite(a)), f"{name} has non-finite values"
    assert np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-9)


def test_chirp_starts_at_the_anchor():
    # The linear ramp-up envelope is 0 at t=0, so the offset there is zero.
    t = np.linspace(0.0, 8.0, 161)
    x, _, _, _ = panda_traj.build_chirp_trajectory(t, X_ANCHOR, Q_ANCHOR)
    assert np.allclose(x[0], X_ANCHOR, atol=1e-9)


def test_ramp_out_envelope_endpoints_and_range():
    t = np.linspace(0.0, 10.0, 201)
    for r in (1.0, 3.0, 9.5):
        env = panda_traj.ramp_out_envelope(t, r)
        assert env.shape == t.shape
        assert abs(env[0] - 1.0) < 1e-12, f"r={r}: start {env[0]}"
        assert abs(env[-1]) < 1e-12, f"r={r}: end {env[-1]}"
        assert env.min() >= 0.0 and env.max() <= 1.0


def test_ramp_out_envelope_off_is_all_ones():
    t = np.linspace(0.0, 10.0, 201)
    for r in (0.0, -1.0):
        assert np.all(panda_traj.ramp_out_envelope(t, r) == 1.0)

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
