#!/usr/bin/env python3
"""viz/geometry: FK on the home pose, world-frame maps, pose-axis shapes.

Run: python tests/viz_tests/test_viz_geometry.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "config" / "franka_config"))

import numpy as np
from scipy.spatial.transform import Rotation

from viz import geometry as g

HOME_Q = np.array([0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.22675220, 0.7853981634])


def test_fk_pose_matches_chain_and_package_fk():
    chain = g.franka_fk_chain(HOME_Q)
    assert chain.shape == (8, 4, 4)
    pose = g.fk_pose(HOME_Q)
    assert pose.shape == (7,)
    np.testing.assert_allclose(pose[:3], chain[7, :3, 3], atol=1e-6)
    np.testing.assert_allclose(Rotation.from_quat(pose[3:]).as_matrix(), chain[7, :3, :3], atol=1e-6)
    pos, quat = g._fk().franka_fk(HOME_Q)
    np.testing.assert_allclose(pose[:3], pos, atol=1e-6)
    assert abs(abs(float(np.dot(pose[3:], quat))) - 1.0) < 1e-6
    # Home pose reaches forward of the base and above the base origin.
    assert pose[0] > 0.3 and abs(pose[1]) < 1e-6 and pose[2] > 0.2


def test_poses_and_skeleton():
    qs = [HOME_Q, HOME_Q + 0.1]
    poses = g.poses_from_qs(qs)
    assert poses.shape == (2, 7)
    sk = g.skeleton_points(HOME_Q)
    assert sk.shape == (9, 3) and np.allclose(sk[0], 0)
    np.testing.assert_allclose(sk[-1], g.fk_pose(HOME_Q)[:3], atol=1e-6)
    assert g.poses_from_qs([]).shape == (0, 7)


def test_world_maps():
    import franka_config as fc
    pts = np.array([[0.1, 0.2, 0.3], [0.0, 0.0, 0.0]])
    for arm in ("left", "right"):
        pose = fc.robot_base_in_world(arm)
        want = np.asarray(pose.rotation) @ pts.T + np.asarray(pose.translation)[:, None]
        np.testing.assert_allclose(g.to_world_real(pts, arm), want.T, atol=1e-12)
        np.testing.assert_allclose(g.to_world_real(pts[0], arm), want[:, 0], atol=1e-12)
        assert np.allclose(g.to_world_real(pts[1], arm), pose.translation)
    arm = g.default_sim_arm()
    np.testing.assert_allclose(g.to_world_sim(pts), g.to_world_real(pts, arm))
    np.testing.assert_allclose(g.to_world_sim(pts, "left"), g.to_world_real(pts, "left"))
    # Orientation: the identity base-frame quaternion becomes the base pose's own rotation.
    q = g.quat_to_world_real(np.array([0.0, 0.0, 0.0, 1.0]), "right")
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(),
                               fc.robot_base_in_world("right").rotation, atol=1e-12)


def test_pose_axes_shapes():
    poses = np.array([[0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 1]], dtype=float)
    xs, ys, zs = g.pose_axis_segments(poses, 0, 0.1)
    assert len(xs) == len(ys) == len(zs) == 6
    assert xs[:3] == [0.0, 0.1, None] and xs[3:] == [1.0, 1.1, None]
    assert g.pose_axis_segments(np.zeros((0, 7)), 0, 0.1) == ([], [], [])
    try:
        import plotly  # noqa: F401
    except ImportError:
        print("note: plotly missing, pose_axes_traces not checked")
        return
    traces = g.pose_axes_traces(poses, "ee", 0.05, legendgroup="ee")
    assert len(traces) == 3
    assert [t.showlegend for t in traces] == [True, False, False]
    assert traces[0].line.color == g.AXIS_COLORS[0]


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"ok {t.__name__}")
    print(f"{len(tests)} passed")
