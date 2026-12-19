#!/usr/bin/env python3
"""Camera-calibration math: quaternion round trip, rotation averaging, axis remap.

Needs cv2, numpy, scipy, yaml (the module reads franka_config at import).
Run: python tests/calibration_tests/test_camera_calibration_math.py
"""

from __future__ import annotations

import itertools
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from calibration import camera_calibration as cc


def _random_rotations(n=20, seed=0):
    return [r.as_matrix() for r in Rotation.random(n, random_state=seed)]


def test_rotmat_quaternion_round_trip():
    for R in _random_rotations():
        q = cc.rotmat_to_quaternion(R)
        assert abs(np.linalg.norm(q) - 1.0) < 1e-9, f"not unit: {q}"
        back = cc.quaternion_to_rotmat(q)
        assert np.allclose(back, R, atol=1e-9)


def test_rotmat_to_quaternion_is_xyzw_like_scipy():
    for R in _random_rotations():
        q = cc.rotmat_to_quaternion(R)
        ref = Rotation.from_matrix(R).as_quat()
        assert np.allclose(q, ref, atol=1e-9) or np.allclose(q, -ref, atol=1e-9)


def test_average_rotations_of_copies_returns_it():
    for R in _random_rotations(5):
        rvec, _ = cv2.Rodrigues(R)
        avg = cc.average_rotations([rvec, rvec.copy(), rvec.copy()])
        R_avg, _ = cv2.Rodrigues(avg)
        assert np.allclose(R_avg, R, atol=1e-9)


def test_axis_remap_results_are_proper_rotations():
    axes = ["X", "Y", "Z", "-X", "-Y", "-Z"]
    valid = 0
    for spec in itertools.product(axes, repeat=3):
        try:
            R = cc.axis_remap_matrix(*spec)
        except ValueError:
            continue  # repeated axis or mirror: rejected, which is the point
        valid += 1
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9), spec
        assert abs(np.linalg.det(R) - 1.0) < 1e-9, spec
    assert valid == 24, f"expected 24 proper rotations out of 216 specs, got {valid}"


def test_configured_board_to_world_is_a_rotation():
    R = cc.BOARD_TO_WORLD_R
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
    assert abs(np.linalg.det(R) - 1.0) < 1e-9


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
