"""The one place for FK, EE-pose axes, the triad colours and the world-frame maps.

Every page draws in the WORLD frame (z = 0 floor). Real data goes in through
`franka_config.robot_base_in_world` (p_world = R @ p_base + t, never inverted). Sim
base-frame data (`frame = base_sim`) goes through the same map for the arm that the
replay mirrors: the sim replay comparison today converts the grip site to O_T_EE and
then applies `base_to_world(arm, .)`, and `to_world_sim` is that second step.

numpy and scipy at import; plotly and franka_config only inside the functions using them.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

# EE triad colours (x, y, z): the current / recorded triad, and the base-forecast / sim one.
AXIS_COLORS = (
    "rgba(220, 40, 40, 0.92)",
    "rgba(40, 170, 80, 0.92)",
    "rgba(50, 90, 235, 0.92)",
)
SIM_AXIS_COLORS = (
    "rgba(235, 95, 35, 0.82)",
    "rgba(95, 180, 70, 0.82)",
    "rgba(55, 120, 220, 0.82)",
)
AXIS_LENGTH = 0.05
SIM_PROFILE = "single_arm_franka"

_FK_FILE = (Path(__file__).resolve().parents[1] / "robot" / "lerobot_robot_bimanual_franka"
            / "lerobot_robot_bimanual_franka" / "franka_fk.py")
_fk_module = None


def _fk():
    """The franka_fk module: the package import when it works, else the file by path."""
    global _fk_module
    if _fk_module is None:
        try:
            from lerobot_robot_bimanual_franka import franka_fk as mod
        except Exception:
            spec = importlib.util.spec_from_file_location("franka_fk", _FK_FILE)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        _fk_module = mod
    return _fk_module


def franka_fk_chain(q) -> np.ndarray:
    """(8, 4, 4) cumulative base -> joint 1..7 -> EE transforms, robot base frame."""
    return _fk().franka_fk_chain(np.asarray(q, dtype=np.float64))


def fk_pose(q) -> np.ndarray:
    """[x, y, z, qx, qy, qz, qw] of the EE for joints q, robot base frame."""
    chain = franka_fk_chain(q)
    pose = np.empty(7, dtype=np.float32)
    pose[:3] = chain[7, :3, 3]
    pose[3:] = Rotation.from_matrix(chain[7, :3, :3]).as_quat().astype(np.float32)
    return pose


def poses_from_qs(qs) -> np.ndarray:
    """(T, 7) EE poses for a list of joint vectors, robot base frame."""
    return np.array([fk_pose(q) for q in qs], dtype=np.float32).reshape(-1, 7)


def skeleton_points(q) -> np.ndarray:
    """(9, 3) arm polyline in the robot base frame: base origin, 7 joint frames, EE."""
    chain = franka_fk_chain(q)
    return np.vstack([np.zeros((1, 3)), chain[:, :3, 3]])


def pose_axis_segments(poses, axis_idx: int, length: float):
    """Line-segment coordinates (xs, ys, zs, None-separated) of one local axis over poses."""
    poses = np.asarray(poses, dtype=np.float64)
    if len(poses) == 0:
        return [], [], []
    xs, ys, zs = [], [], []
    for pose in poses:
        origin = pose[:3]
        rot = Rotation.from_quat(pose[3:7]).as_matrix()
        tip = origin + rot[:, axis_idx] * length
        xs.extend([float(origin[0]), float(tip[0]), None])
        ys.extend([float(origin[1]), float(tip[1]), None])
        zs.extend([float(origin[2]), float(tip[2]), None])
    return xs, ys, zs


def pose_axes_traces(poses, name_prefix: str, length: float = AXIS_LENGTH,
                     colors: tuple = AXIS_COLORS, width: int = 4, opacity: float = 1.0,
                     dash: str = "solid", legendgroup: str | None = None) -> list:
    """Three plotly Scatter3d traces (local x, y, z axes) for a pose list. With
    `legendgroup`, the first trace carries one legend entry that toggles the triad."""
    import plotly.graph_objects as go

    traces = []
    for axis_idx, color in enumerate(colors):
        xs, ys, zs = pose_axis_segments(poses, axis_idx, length)
        traces.append(go.Scatter3d(
            x=xs, y=ys, z=zs, mode="lines",
            line=dict(color=color, width=width, dash=dash), opacity=opacity,
            name=name_prefix if (legendgroup and axis_idx == 0) else f"{name_prefix} axis {axis_idx}",
            legendgroup=legendgroup, showlegend=bool(legendgroup) and axis_idx == 0,
            hoverinfo="skip"))
    return traces


def to_world_real(points, arm: str) -> np.ndarray:
    """(..., 3) base-frame points of a real arm -> world: p_world = R @ p_base + t."""
    import franka_config as fc

    pose = fc.robot_base_in_world(arm)
    return (np.asarray(points, dtype=np.float64) @ np.asarray(pose.rotation).T
            + np.asarray(pose.translation))


def quat_to_world_real(quats_xyzw, arm: str) -> np.ndarray:
    """(..., 4) base-frame xyzw orientations -> world: R_world = R_base_in_world @ R."""
    import franka_config as fc

    pose = fc.robot_base_in_world(arm)
    base = Rotation.from_matrix(np.asarray(pose.rotation))
    return (base * Rotation.from_quat(np.asarray(quats_xyzw, dtype=np.float64))).as_quat()


def default_sim_arm() -> str:
    """The arm a sim replay mirrors when none is given: the single-arm rig's arm."""
    import franka_config as fc

    prof = fc.profile(SIM_PROFILE)
    return prof.arms[prof.depth_center_arm]


def to_world_sim(points, arm: str | None = None) -> np.ndarray:
    """(..., 3) sim base-frame points (already in the FR3 O_T_EE convention) -> world.

    The sim's base frame is the robot base frame, so this is the same map as the real
    one for the arm replayed; `arm` defaults to the single-arm rig's arm. The grip-site
    to O_T_EE conversion (`sim_ee_to_robot_ee`) comes before this, as the old episode script did.
    """
    return to_world_real(points, arm or default_sim_arm())
