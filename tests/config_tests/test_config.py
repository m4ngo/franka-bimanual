#!/usr/bin/env python3
"""Config checks: quaternion order, Pose mapping, every yaml loads, home poses, rig profiles.

Needs yaml, numpy, scipy. No lerobot. Run: python tests/config_tests/test_config.py
"""

from __future__ import annotations

import json
import sys

import franka_config as fc
import numpy as np
from scipy.spatial.transform import Rotation

SECTIONS = ("world", "arms", "cameras", "control", "rig", "teleop", "policy", "calibration", "reach")


def _rotations():
    rng = np.random.default_rng(0)
    rots = [Rotation.identity(), Rotation.from_euler("xyz", [0.3, -0.5, 1.1]),
            Rotation.from_rotvec([np.pi, 0.0, 0.0]), Rotation.from_rotvec([0.0, 0.0, np.pi / 2])]
    rots += [Rotation.random(random_state=int(s)) for s in rng.integers(0, 1000, 5)]
    return rots


def test_quat_wxyz_to_xyzw_matches_scipy():
    for rot in _rotations():
        x, y, z, w = rot.as_quat()  # scipy: scalar last
        got = fc.quat_wxyz_to_xyzw((w, x, y, z))
        assert np.allclose(got, (x, y, z, w), atol=1e-12), f"{got} vs {(x, y, z, w)}"


def test_quat_round_trip_through_scipy_is_identity():
    for rot in _rotations():
        w, x, y, z = fc.quat_xyzw_to_wxyz(tuple(rot.as_quat()))
        back = Rotation.from_quat(fc.quat_wxyz_to_xyzw((w, x, y, z)))
        assert np.allclose(back.as_matrix(), rot.as_matrix(), atol=1e-12)
        q = (0.5, -0.5, 0.5, 0.5)
        assert fc.quat_xyzw_to_wxyz(fc.quat_wxyz_to_xyzw(q)) == q


def test_quat_wxyz_to_matrix_agrees_with_scipy():
    for rot in _rotations():
        x, y, z, w = rot.as_quat()
        m = fc.quat_wxyz_to_matrix((w, x, y, z))
        assert np.allclose(m, rot.as_matrix(), atol=1e-12)
        q2 = fc.matrix_to_quat_wxyz(m)
        assert np.allclose(fc.quat_wxyz_to_matrix(q2), m, atol=1e-12)


def test_pose_maps_child_to_parent():
    # 90 degrees about z, then shift: p_parent = R @ p_child + t
    pose = fc.Pose.from_quat_wxyz((np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)), (1.0, 2.0, 3.0))
    p_child = np.array([1.0, 0.0, 0.5])
    expected = np.array([0.0, 1.0, 0.5]) + np.array([1.0, 2.0, 3.0])  # (1,0)->(0,1) by hand
    assert np.allclose(pose.apply(p_child), expected, atol=1e-12)
    assert np.allclose(pose.inverse().apply(expected), p_child, atol=1e-12)


def test_robot_base_in_world_follows_p_parent_formula():
    for name in fc.arm_names():
        pose = fc.robot_base_in_world(name)
        node = fc.get("world.robot_base_in_world")[name]
        q = node["quat_wxyz"]
        w, x, y, z = (float(v) for v in q)
        r = Rotation.from_quat([x, y, z, w]).as_matrix()  # independent of franka_config
        t = np.asarray(node["translation_m"], dtype=float)
        p_base = np.array([0.3, -0.2, 0.1])
        assert np.allclose(pose.apply(p_base), r @ p_base + t, atol=1e-9), name
        assert np.allclose(pose.translation, t)


def test_every_yaml_loads():
    fc.reload()
    for name in SECTIONS:
        data = fc.section(name)
        assert isinstance(data, dict) and data, f"{name}.yaml is empty"
    assert set(fc.all_sections()) == set(SECTIONS)


def test_home_poses_are_7_joints_within_fr3_limits():
    lo = np.asarray(fc.control("franka.joint_position_min_rad"), dtype=float)
    hi = np.asarray(fc.control("franka.joint_position_max_rad"), dtype=float)
    assert lo.shape == (7,) and hi.shape == (7,)
    files = sorted(fc.home_poses_dir().glob("*.json"))
    assert files, "no home poses found"
    for path in files:
        doc = json.loads(path.read_text())
        keys = [k for k in doc if k.endswith("_q")]
        assert keys, f"{path.name} has no *_q entry"
        for k in keys:
            q = np.asarray(doc[k], dtype=float)
            assert q.shape == (7,), f"{path.name}:{k} has {q.shape}"
            assert np.all(q >= lo) and np.all(q <= hi), f"{path.name}:{k} outside FR3 limits"


def test_control_fps_is_20():
    assert fc.control_fps() == 20


def test_rig_profiles_name_known_arms_and_cameras():
    arms = set(fc.arm_names())
    cams = set(fc.camera_keys())
    names = fc.profile_names()
    assert names, "no rig profiles"
    for name in names:
        p = fc.profile(name)
        for key, arm_name in p.arms.items():
            assert arm_name in arms, f"{name}: arm {arm_name!r} not in arms.yaml"
        for cam in tuple(p.cameras) + tuple(p.depth_cameras):
            assert cam in cams, f"{name}: camera {cam!r} not in cameras.yaml"
        assert p.depth_center_arm in p.arms, f"{name}: depth_center_arm {p.depth_center_arm!r}"
    assert fc.default_single_arm_profile() in names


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
