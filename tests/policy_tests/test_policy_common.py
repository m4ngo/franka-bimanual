#!/usr/bin/env python3
"""policy/common: canonical_rotvec, pos_rotvec_gripper and parse_image_size on known inputs.

Run: python tests/policy_tests/test_policy_common.py
"""

from __future__ import annotations

import sys

import numpy as np
from scipy.spatial.transform import Rotation

from policy.common import canonical_rotvec, parse_image_size, pos_rotvec_gripper

Z = np.array([0.0, 0.0, 1.0])


def test_canonical_keeps_a_vector_on_the_reference_side():
    r = np.array([0.0, 0.0, 3.0])
    assert np.allclose(canonical_rotvec(r, Z), r)


def test_canonical_flips_a_vector_on_the_far_side():
    # 3.0 rad about -z is the same rotation as 2 pi - 3.0 about +z.
    out = canonical_rotvec(np.array([0.0, 0.0, -3.0]), Z)
    assert np.allclose(out, [0, 0, 2 * np.pi - 3.0]), out
    assert abs(np.linalg.norm(out) - (2 * np.pi - 3.0)) < 1e-12


def test_canonical_is_the_same_rotation_and_removes_the_jump_at_pi():
    # Just under and just over pi about z, as as_rotvec returns them: +pi-eps*z and -(pi-eps)*z.
    eps = 0.05
    a = Rotation.from_rotvec([0, 0, np.pi - eps])
    b = Rotation.from_rotvec([0, 0, np.pi + eps])  # as_rotvec gives about -z, norm pi - eps
    raw = np.array([a.as_rotvec(), b.as_rotvec()])
    assert raw[1, 2] < 0  # the discontinuity this function exists for
    out = canonical_rotvec(raw, Z)
    assert np.allclose(out[:, 2], [np.pi - eps, np.pi + eps]), out
    assert np.allclose(Rotation.from_rotvec(out).as_matrix(),
                       Rotation.from_rotvec(raw).as_matrix())


def test_canonical_handles_a_batch_and_zero():
    out = canonical_rotvec(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]), Z)
    assert np.allclose(out[0], 0.0) and np.allclose(out[1], [0, 0, 1.0])
    assert np.allclose(out[2], [0, 0, 2 * np.pi - 1.0])


def test_pos_rotvec_gripper_layout():
    pos = np.array([[0.1, 0.2, 0.3]])
    quat = Rotation.from_rotvec([0, 0, 0.5]).as_quat()[None]  # xyzw
    out = pos_rotvec_gripper(pos, quat, np.array([0.75]))
    assert out.shape == (1, 7) and out.dtype == np.float32
    assert np.allclose(out[0], [0.1, 0.2, 0.3, 0, 0, 0.5, 0.75], atol=1e-6), out


def test_pos_rotvec_gripper_axis_ref_picks_the_branch():
    pos, grip = np.zeros((1, 3)), np.zeros(1)
    quat = Rotation.from_rotvec([0, 0, -3.0]).as_quat()[None]
    plain = pos_rotvec_gripper(pos, quat, grip)
    canon = pos_rotvec_gripper(pos, quat, grip, axis_ref=Z)
    assert np.allclose(plain[0, 3:6], [0, 0, -3.0], atol=1e-6)
    assert np.allclose(canon[0, 3:6], [0, 0, 2 * np.pi - 3.0], atol=1e-5)


def test_parse_image_size():
    assert parse_image_size(None) is None
    assert parse_image_size("640x480") == (640, 480)
    assert parse_image_size("96X64") == (96, 64)  # case-insensitive (pins current behaviour)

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
