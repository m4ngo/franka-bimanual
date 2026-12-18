"""Residual-policy episode visualizer — interactive Plotly HTML.

Call ``EpisodeRecorder.record()`` at each control step and
``EpisodeRecorder.record_chunk()`` each time inference runs a new action chunk,
then ``save_episode_html(recorder, path, **rig_frames(robot.config.rig_profile))``
after the loop to write a
self-contained animated HTML containing:

    - 3D arm skeleton animated over the episode (FK chain)
    - Actual EE trail — where the arm physically was (thin gray, cumulative)
    - Base chunk forecast — full projected trajectory from the base policy at
      the most recent inference (dashed orange); updated each time a new chunk
      is inferred, stays fixed within a chunk execution window.
    - Total chunk forecast — base + residual projected trajectory (solid blue);
      shows what the residual-modified plan looks like over the whole chunk.
    - World origin and depth-camera pose, each drawn as a static RGB axis triad
      with an origin marker (legend-toggleable).
    - Time-series panels (right column): kp, kd, commanded gripper

Terminology
-----------
actual EE position : FK(joint_angles from obs) — where the arm physically is.
base forecast      : ee_pos_at_inference + cumsum(commanded_delta × EE_PD_KP × kp_gain × dt)
                     over the first _RESIDUAL_HORIZON steps — the expected actual EE
                     trajectory scaled to match arm movement (not raw commanded deltas,
                     which are ~10× larger due to the PD velocity scaling).
total forecast     : same, but residual position corrections are included for the
                     first _CHUNK_EXEC steps, using the residual policy's kp_gain.

All geometry rendered by this module — skeleton, EE poses, and chunk
forecasts — is expressed in WORLD frame. FK produces robot-frame geometry,
which is transformed into world frame via the robot's base pose in world, which
the caller passes in (``rig_frames`` reads it, and the depth camera's pose, from
the rig profile the robot was built with): the robot base (skeleton joint 0)
is placed at that translation, oriented per that quaternion. Point clouds
recorded by EpisodeRecorder are assumed to already be in world frame and are
used as-is.

The HTML is self-contained via ``include_plotlyjs="cdn"`` and mirrors the
animated-slider pattern from sysid/multi-fast/utils/distill/pcd_viz.py.
"""

import os

import franka_config as fc
import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots
from scipy.spatial.transform import Rotation

from lerobot_robot_bimanual_franka.franka_fk import franka_fk_chain
from lerobot_robot_bimanual_franka.gain_schedule import remap_constants
from lerobot_robot_bimanual_franka.osc_torque_controller import resolve_gains

_AXIS_COLORS = (
    "rgba(220, 40, 40, 0.92)",
    "rgba(40, 170, 80, 0.92)",
    "rgba(50, 90, 235, 0.92)",
)
_FORECAST_AXIS_LENGTH = 0.038
_CURRENT_AXIS_COLORS = _AXIS_COLORS
_BASE_AXIS_COLORS = (
    "rgba(235, 95, 35, 0.82)",
    "rgba(95, 180, 70, 0.82)",
    "rgba(55, 120, 220, 0.82)",
)
_STATIC_AXIS_LENGTH = 0.12


def rig_frames(rig_profile: str) -> dict:
    """The save_*_html frame kwargs for one rig profile: its arm's base pose and
    its first depth camera's pose (omitted when it has none, which hides it).

    Pass the profile the robot was BUILT with, `robot.config.rig_profile`, so the
    page draws the camera the cloud was actually read from.
    """
    profile = fc.profile(rig_profile)
    base = fc.robot_base_in_world(profile.arms[profile.depth_center_arm])
    frames = dict(
        robot_base_in_world_translation=tuple(float(v) for v in base.translation),
        robot_base_in_world_quat_wxyz=base.quat_wxyz,
    )
    calibration = fc.camera(profile.depth_cameras[0]).calibration if profile.depth_cameras else None
    if calibration is not None:
        cam = calibration.cam_in_world
        frames.update(
            cam_in_world_rotation=tuple(tuple(float(v) for v in row) for row in cam.rotation),
            cam_in_world_translation=tuple(float(v) for v in cam.translation),
        )
    return frames


# ---------------------------------------------------------------------------
# Data recorder
# ---------------------------------------------------------------------------

class EpisodeRecorder:
    """Accumulates per-step state and per-inference chunk forecasts for visualization.

    Designed to be created by the caller before entering _run_episode and
    accessed afterwards (even if the episode was interrupted early).

    Two recording methods:
        record()       — called every control step (joint angles, gains, gripper …).
        record_chunk() — called once per inference event with the full projected
                         chunk trajectory (base forecast and base+residual forecast).
    """

    def __init__(self) -> None:
        self.joint_angles: list[np.ndarray] = []       # (7,) per step
        self.actual_ee_pos: list[np.ndarray] = []      # (3,) actual EE via FK
        self.base_desired_pos: list[np.ndarray] = []   # (3,) kept for compat; not used by viz
        self.total_desired_pos: list[np.ndarray] = []  # (3,) kept for compat; not used by viz
        self.kp: list[float] = []
        self.kd: list[float] = []
        self.gripper: list[float] = []
        self.res_gripper: list[float] = []
        self.res_rotvecs: list[np.ndarray] = []       # (3,) executed residual rotvec (rad) per step
        self.point_clouds: list[np.ndarray | None] = []  # (N, 3) world-space, or None
        # Per-inference chunk forecast events, sorted by ascending step index.
        self.chunk_events: list[dict] = []
        self.floor_rise: list[float] = []
        # Per-inference network-input clouds (post crop/downsample/re-centering).
        self.policy_pcd_events: list[dict] = []
        # --viz-latency-debug: per chunk, inference timing and robot-frame positions.
        self.latency_events: list[dict] = []
        # Reach-task target, world frame; None for every other base policy.
        self.reach_waypoints: np.ndarray | None = None   # (N, 3)
        self.reach_goal: np.ndarray | None = None        # (3,)

    def record(
        self,
        q: np.ndarray,
        actual_ee_pos: np.ndarray,
        base_desired_pos: np.ndarray,
        total_desired_pos: np.ndarray,
        kp: float,
        kd: float,
        gripper: float,
        res_gripper: float,
        floor_rise: float = 0.0,
        point_cloud: np.ndarray | None = None,
        res_rotvec: np.ndarray | None = None,
    ) -> None:
        """Record one control step.

        Args:
            q:                 (7,) joint angles in rad (from obs).
            actual_ee_pos:     Actual EE position [x, y, z] (m) — FK(q).
            base_desired_pos:  Base-policy absolute EE target [x, y, z] (m).
            total_desired_pos: Effective PD target [x, y, z] (m) = base + residual dpos.
            kp:                Proportional gain (normalised, range [-1, 1]).
            kd:                Derivative gain   (normalised, range [-1, 1]).
            gripper:           Commanded gripper normalised to [0, 1].
            point_cloud:       (N, 3) point cloud in world space, or None.
            res_rotvec:        (3,) residual rotation correction executed this
                               step, as a rotvec in radians; None records zeros.
        """
        self.joint_angles.append(np.asarray(q, dtype=np.float64).copy())
        self.actual_ee_pos.append(np.asarray(actual_ee_pos[:3], dtype=np.float32).copy())
        self.base_desired_pos.append(np.asarray(base_desired_pos[:3], dtype=np.float32).copy())
        self.total_desired_pos.append(np.asarray(total_desired_pos[:3], dtype=np.float32).copy())
        self.kp.append(float(kp))
        self.kd.append(float(kd))
        self.gripper.append(float(gripper))
        self.res_gripper.append(float(res_gripper))
        self.floor_rise.append(float(floor_rise))
        self.point_clouds.append(
            np.asarray(point_cloud, dtype=np.float32).copy() if point_cloud is not None else None
        )
        self.res_rotvecs.append(
            np.asarray(res_rotvec, dtype=np.float32).copy() if res_rotvec is not None
            else np.zeros(3, dtype=np.float32)
        )

    def record_chunk(
        self,
        step: int,
        ee_pos: np.ndarray,
        base_traj: np.ndarray,
        total_traj: np.ndarray,
        base_traj_pose: np.ndarray | None = None,
        total_traj_pose: np.ndarray | None = None,
    ) -> None:
        """Record one inference event with the full projected chunk trajectory.

        Should be called immediately after inference runs (chunk_used == 0) and
        before the corresponding record() call for that step.

        Args:
            step:       Episode step index (== len(recorder) at call time).
            ee_pos:     (3,) EE position [x, y, z] (m) at inference time.
            base_traj:  (_RESIDUAL_HORIZON+1, 3) expected actual EE positions in
                        metres — ee_pos prepended, then cumulative sum of
                        (commanded_delta × EE_PD_KP × kp_gain × dt) per step.
                        Scaled to match the actual EE trail, not raw deltas.
            total_traj: (_RESIDUAL_HORIZON+1, 3) same as base_traj but with the
                        residual position correction added (using residual kp_gain)
                        for the first _CHUNK_EXEC steps.
            base_traj_pose:
                        Optional (_RESIDUAL_HORIZON+1, 7) [xyz + xyzw] pose
                        trajectory for the base forecast.
            total_traj_pose:
                        Optional (_RESIDUAL_HORIZON+1, 7) [xyz + xyzw] pose
                        trajectory for the total forecast.
        """
        base_traj_pose_arr = None if base_traj_pose is None else np.asarray(base_traj_pose, dtype=np.float32).copy()
        total_traj_pose_arr = None if total_traj_pose is None else np.asarray(total_traj_pose, dtype=np.float32).copy()
        self.chunk_events.append({
            "step": int(step),
            "ee_pos": np.asarray(ee_pos[:3], dtype=np.float32).copy(),
            "base_traj": np.asarray(base_traj, dtype=np.float32).copy(),
            "total_traj": np.asarray(total_traj, dtype=np.float32).copy(),
            "base_traj_pose": base_traj_pose_arr,
            "total_traj_pose": total_traj_pose_arr,
        })

    def record_reach_target(
        self,
        waypoints: np.ndarray | None,
        goal: np.ndarray | None,
    ) -> None:
        """Record the reach curve the base policy tracked, in WORLD frame.

        Args:
            waypoints: (N, 3) dense curve the cursor walks, or None.
            goal:      (3,) final target position, or None.
        """
        self.reach_waypoints = (
            None if waypoints is None
            else np.asarray(waypoints, dtype=np.float32).reshape(-1, 3).copy()
        )
        self.reach_goal = (
            None if goal is None
            else np.asarray(goal, dtype=np.float32).reshape(3).copy()
        )

    def record_policy_pcd(self, step: int, pcd: np.ndarray) -> None:
        """Record the exact cloud fed to the residual network at one inference event.

        Args:
            step: Episode step index at inference time.
            pcd:  (N, 3) float array, already cropped/downsampled/re-centered —
                  taken verbatim from ResidualPolicy.last_network_pcd.
        """
        self.policy_pcd_events.append({
            "step": int(step),
            "pcd": np.asarray(pcd, dtype=np.float32).copy(),
        })

    def __len__(self) -> int:
        return len(self.joint_angles)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _physical_gains(kp_action: np.ndarray, kd_action: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The translational kp and kd the arm ran for each step's normalised gain
    action: resolve_gains with the rig's tuning trims, exactly as send_action
    resolves them. The orientation block differs from these by
    kp_ori_scale / kd_ori_scale."""
    t = remap_constants()["tuning_gain_scales"]
    gains = [resolve_gains(a, b, t["kp_ori_scale"], t["kd_ori_scale"],
                           kp_pos_scale=t["kp_pos_scale"], kd_pos_scale=t["kd_pos_scale"])
             for a, b in zip(kp_action, kd_action)]
    return (np.array([kp6[0] for kp6, _ in gains], dtype=np.float64),
            np.array([kd6[0] for _, kd6 in gains], dtype=np.float64))


def _value_range(v: np.ndarray, pad_frac: float = 0.1) -> list[float]:
    """[lo, hi] around a series with padding, never zero-width."""
    lo, hi = float(np.min(v)), float(np.max(v))
    pad = max((hi - lo) * pad_frac, abs(hi) * 0.05, 1e-6)
    return [lo - pad, hi + pad]


def _gain_axes(fig, kp_true: np.ndarray, kd_true: np.ndarray) -> None:
    """Rows 1-2, col 2: the normalised gain action on the left axis at its fixed
    [-1, 1], the physical gain on the right axis over its own range."""
    for row, name, true in ((1, "kp", kp_true), (2, "kd", kd_true)):
        fig.update_yaxes(range=[-1.05, 1.05], title_text=f"{name} gain",
                         row=row, col=2, secondary_y=False)
        fig.update_yaxes(range=_value_range(true), title_text=f"{name} (pos)",
                         row=row, col=2, secondary_y=True, showgrid=False)


def _skeleton_pts(q: np.ndarray) -> np.ndarray:
    """Return (9, 3) skeleton positions in ROBOT frame: robot base origin + 7
    joint frames + EE. Call _apply_robot_to_world on the result to get world
    frame."""
    chain = franka_fk_chain(q)  # (8, 4, 4)
    return np.vstack([np.zeros((1, 3)), chain[:, :3, 3]])  # (9, 3)


def _fk_pose(q: np.ndarray) -> np.ndarray:
    """Return [x, y, z, qx, qy, qz, qw] for the EE pose implied by q, in
    ROBOT frame. Call _apply_robot_to_world_pose to get world frame."""
    chain = franka_fk_chain(q)
    pose = np.empty(7, dtype=np.float32)
    pose[:3] = chain[7, :3, 3]
    pose[3:] = Rotation.from_matrix(chain[7, :3, :3]).as_quat().astype(np.float32)
    return pose


def _poses_from_qs(qs: list[np.ndarray]) -> np.ndarray:
    """Return (T, 7) EE poses (robot frame) for a list of joint-angle vectors."""
    return np.array([_fk_pose(q) for q in qs], dtype=np.float32)


def _propagate_pose_traj(
    start_pose: np.ndarray,
    pos_deltas: np.ndarray,
    rot_deltas: np.ndarray,
) -> np.ndarray:
    """Integrate a local-frame pose trajectory from position and rotvec deltas.

    The rotational delta is composed on the right: R_next = R_current * R_delta.
    That matches the EE-local increment convention used by the controller.
    """
    start_pose = np.asarray(start_pose, dtype=np.float64)
    pos_deltas = np.asarray(pos_deltas, dtype=np.float64)
    rot_deltas = np.asarray(rot_deltas, dtype=np.float64)
    pose_traj = np.empty((len(pos_deltas) + 1, 7), dtype=np.float32)
    pose_traj[0, :3] = start_pose[:3]
    pose_traj[0, 3:] = start_pose[3:7]

    current_pos = start_pose[:3].copy()
    current_rot = Rotation.from_quat(start_pose[3:7])
    for i, (dpos, drot) in enumerate(zip(pos_deltas, rot_deltas), start=1):
        current_pos = current_pos + dpos
        current_rot = current_rot * Rotation.from_rotvec(drot)
        pose_traj[i, :3] = current_pos
        pose_traj[i, 3:] = current_rot.as_quat()
    return pose_traj


def _pose_axis_segments(poses: np.ndarray, axis_idx: int, length: float) -> tuple[list[float | None], list[float | None], list[float | None]]:
    """Return line-segment coordinates for a colored local axis over a pose list."""
    poses = np.asarray(poses, dtype=np.float64)
    if len(poses) == 0:
        return [], [], []

    xs: list[float | None] = []
    ys: list[float | None] = []
    zs: list[float | None] = []
    for pose in poses:
        origin = pose[:3]
        rot = Rotation.from_quat(pose[3:7]).as_matrix()
        tip = origin + rot[:, axis_idx] * length
        xs.extend([float(origin[0]), float(tip[0]), None])
        ys.extend([float(origin[1]), float(tip[1]), None])
        zs.extend([float(origin[2]), float(tip[2]), None])
    return xs, ys, zs


def _pose_axes_traces(
    poses: np.ndarray,
    name_prefix: str,
    length: float,
    colors: tuple[str, str, str] = _AXIS_COLORS,
    width: int = 4,
    opacity: float = 1.0,
    dash: str = "solid",
    legendgroup: str | None = None,
) -> list[go.Scatter3d]:
    """Build three local x/y/z axis traces for a pose trajectory.

    All triads share the same RGB axis colors so x/y/z correspondence holds
    across current/total/base; groups are told apart by dash style and by
    toggling. When legendgroup is set, the first axis trace carries a legend
    entry that toggles the whole triad (plotly's default groupclick).
    """
    traces: list[go.Scatter3d] = []
    for axis_idx, color in enumerate(colors):
        xs, ys, zs = _pose_axis_segments(poses, axis_idx, length)
        traces.append(
            go.Scatter3d(
                x=xs, y=ys, z=zs,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                opacity=opacity,
                name=name_prefix if (legendgroup and axis_idx == 0) else f"{name_prefix} axis {axis_idx}",
                legendgroup=legendgroup,
                showlegend=bool(legendgroup) and axis_idx == 0,
                hoverinfo="skip",
            )
        )
    return traces


def _select_poses(poses: np.ndarray, idxs: tuple[int, ...]) -> np.ndarray:
    """Pick waypoint poses by index, dropping indices past the end.

    Used to draw orientation triads at a sparse set of semantically meaningful
    waypoints (e.g. end of executed chunk, end of horizon) instead of every
    step, which reads as clutter.
    """
    poses = np.asarray(poses)
    if len(poses) == 0:
        return poses.reshape(0, 7)
    sel: list[int] = []
    for i in idxs:
        if i < 0:
            i += len(poses)
        if 0 <= i < len(poses) and i not in sel:
            sel.append(i)
    return poses[sel]


def _static_frame_traces(
    rotation: np.ndarray,
    translation: np.ndarray,
    name: str,
    length: float,
    marker_color: str,
    marker_symbol: str = "diamond",
) -> list[go.Scatter3d]:
    """Origin marker + RGB axis triad for a fixed world-frame pose.

    Static (never included in a go.Frame update), so append these after every
    animated trace. `rotation` is a 3x3 matrix mapping frame-local vectors into
    world frame; `translation` is the frame origin in world frame.
    """
    rotation = np.asarray(rotation, dtype=np.float64)
    translation = np.asarray(translation, dtype=np.float64)
    pose = np.empty((1, 7), dtype=np.float64)
    pose[0, :3] = translation
    pose[0, 3:] = Rotation.from_matrix(rotation).as_quat()
    marker = go.Scatter3d(
        x=[float(translation[0])], y=[float(translation[1])], z=[float(translation[2])],
        mode="markers",
        marker=dict(size=5, color=marker_color, symbol=marker_symbol),
        name=name,
        legendgroup=name,
        showlegend=False,
        hoverinfo="text",
        text=[name],
    )
    return [marker] + _pose_axes_traces(
        pose, name, length, width=5, opacity=0.9, legendgroup=name
    )


def _reference_frame_traces(
    cam_in_world_rotation: np.ndarray | None,
    cam_in_world_translation: np.ndarray | None,
) -> list[go.Scatter3d]:
    """World-origin triad plus the camera pose triad (skipped when unset)."""
    traces = _static_frame_traces(
        np.eye(3), (0.0, 0.0, 0.0), "world origin", _STATIC_AXIS_LENGTH, "black"
    )
    if cam_in_world_rotation is not None and cam_in_world_translation is not None:
        traces += _static_frame_traces(
            cam_in_world_rotation, cam_in_world_translation, "camera",
            _STATIC_AXIS_LENGTH, "gold",
        )
    return traces


def _reach_target_traces(
    waypoints: np.ndarray | None,
    goal: np.ndarray | None,
) -> list[go.Scatter3d]:
    """Reach curve + goal marker for the analytic reach base policy.

    Both are already world frame (ReachBasePolicy does all curve math there),
    so they are plotted as-is. Static — append after every animated trace.
    """
    traces: list[go.Scatter3d] = []
    if waypoints is not None and len(waypoints) > 0:
        wp = np.asarray(waypoints, dtype=np.float32).reshape(-1, 3)
        traces.append(go.Scatter3d(
            x=wp[:, 0], y=wp[:, 1], z=wp[:, 2],
            mode="lines+markers",
            line=dict(color="mediumvioletred", width=3),
            marker=dict(size=3, color="mediumvioletred"),
            name="reach waypoints",
            legendgroup="reach target",
            hovertemplate="wp %{pointNumber}<br>%{x:.3f} %{y:.3f} %{z:.3f}<extra></extra>",
        ))
    if goal is not None:
        g = np.asarray(goal, dtype=np.float32).reshape(3)
        traces.append(go.Scatter3d(
            x=[float(g[0])], y=[float(g[1])], z=[float(g[2])],
            mode="markers",
            marker=dict(size=4.5, color="mediumvioletred", symbol="x"),
            name=f"reach goal ({g[0]:.3f}, {g[1]:.3f}, {g[2]:.3f})",
            legendgroup="reach target",
            hovertemplate="goal<br>%{x:.3f} %{y:.3f} %{z:.3f}<extra></extra>",
        ))
    return traces


def _reach_target_points(
    waypoints: np.ndarray | None,
    goal: np.ndarray | None,
) -> list[np.ndarray]:
    """Reach curve/goal points to fold into the scene bbox so they stay in view."""
    pts: list[np.ndarray] = []
    if waypoints is not None and len(waypoints) > 0:
        pts.append(np.asarray(waypoints, dtype=np.float32).reshape(-1, 3))
    if goal is not None:
        pts.append(np.asarray(goal, dtype=np.float32).reshape(1, 3))
    return pts


def _reference_frame_points(
    cam_in_world_translation: np.ndarray | None,
) -> list[np.ndarray]:
    """Frame origins to fold into the scene bbox so the triads stay in view."""
    pts = [np.zeros((1, 3), dtype=np.float32)]
    if cam_in_world_translation is not None:
        pts.append(np.asarray(cam_in_world_translation, dtype=np.float32).reshape(1, 3))
    return pts


_LATENCY_POINTS = (
    # key, legend name, colour, symbol
    ("anchor_pos", "latency: pose at observation", "gray", "circle"),
    ("start_pos", "latency: pose at inference start", "green", "circle"),
    ("end_pos", "latency: pose when inference returned", "red", "circle"),
    ("send_pos", "latency: pose first goal sent from", "orange", "circle"),
    ("target_pos", "latency: chunk's first target", "royalblue", "x"),
    ("goal_pos", "latency: goal actually commanded", "purple", "diamond"),
)


def _latency_traces(events: list[dict], R_r2w, t_r2w) -> list[go.Scatter3d]:
    """Static WORLD-frame markers for --viz-latency-debug, one point per chunk per
    stage, plus each chunk's path observation -> start -> returned -> sent and the
    jump from the sent-from pose to the goal it was given."""
    if not events:
        return []

    def hover(e):
        f = lambda k: f"{e[k]:.1f}" if e.get(k) is not None else "-"
        return (f"step {e['step']}<br>base {f('base_ms')} ms, residual {f('residual_ms')} ms, "
                f"total {f('total_ms')} ms<br>obs->send {f('obs_to_send_ms')} ms<br>"
                f"drift {f('drift_mm')} mm, backtrack {f('backtrack_mm')} mm")

    traces = []
    for key, name, colour, symbol in _LATENCY_POINTS:
        rows = [(e[key], hover(e)) for e in events if e.get(key) is not None]
        if not rows:
            continue
        pts = _apply_robot_to_world(np.array([r[0] for r in rows], dtype=np.float32), R_r2w, t_r2w)
        traces.append(go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="markers",
            marker=dict(size=5, color=colour, symbol=symbol), name=name,
            text=[r[1] for r in rows], hoverinfo="text+name", legendgroup="latency"))
    for keys, colour, name in ((("anchor_pos", "start_pos", "end_pos", "send_pos"), "dimgray",
                                "latency: arm path during inference"),
                               (("send_pos", "goal_pos"), "purple", "latency: first goal jump")):
        xs, ys, zs = [], [], []
        for e in events:
            seg = [e[k] for k in keys if e.get(k) is not None]
            if len(seg) < 2:
                continue
            seg = _apply_robot_to_world(np.array(seg, dtype=np.float32), R_r2w, t_r2w)
            xs += [*seg[:, 0], None]
            ys += [*seg[:, 1], None]
            zs += [*seg[:, 2], None]
        if xs:
            traces.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines",
                                       line=dict(color=colour, width=4), name=name,
                                       hoverinfo="skip", legendgroup="latency"))
    return traces


def _waypoint_lift_mm(recorder: EpisodeRecorder, j: int, n: int) -> np.ndarray:
    """(n,) worktable-floor lift (mm) at each waypoint of chunk event j; 0 where none.

    Waypoint k >= 1 is the target sent on step `step + k - 1`, up to the step the
    next chunk takes over. Waypoint 0 is the anchor, never sent.
    """
    lift = np.zeros(n, dtype=np.float32)
    rise = getattr(recorder, "floor_rise", [])
    if len(rise) != len(recorder):
        return lift  # recorded before floor_rise existed
    events = recorder.chunk_events
    start = events[j]["step"]
    stop = events[j + 1]["step"] if j + 1 < len(events) else len(recorder)
    k = max(0, min(n - 1, stop - start))
    lift[1:k + 1] = np.asarray(rise[start:start + k], dtype=np.float32) * 1e3
    return lift


def _lift_style(marker: dict, lift_mm: np.ndarray | None) -> dict:
    """Scatter3d marker/text kwargs drawing floor-lifted waypoints bright red.

    Always sets text: an animation frame that omits it keeps the previous frame's.
    """
    hit = None if lift_mm is None else np.asarray(lift_mm) > 1e-3
    if hit is None or not hit.any():
        return dict(marker=marker, text="")
    if "colorscale" in marker:
        colors = sample_colorscale(
            marker["colorscale"],
            np.clip(np.asarray(marker["color"], dtype=np.float64) / max(marker["cmax"], 1), 0.0, 1.0))
    else:
        colors = [marker["color"]] * len(hit)
    size = marker["size"]
    return dict(
        marker=dict(size=[size + 4 if h else size for h in hit],
                    color=[_FLOOR_LIFT_COLOR if h else c for h, c in zip(hit, colors)]),
        text=[f"floor lifted {v:.1f} mm" if h else "" for h, v in zip(hit, lift_mm)],
    )


def _floor_lift_legend(chunk_events: list[dict]) -> list[go.Scatter3d]:
    """Legend-only key for the red waypoints; empty when the floor lifted nothing."""
    lifts = [ev["lift_mm"] for ev in chunk_events if (ev["lift_mm"] > 1e-3).any()]
    if not lifts:
        return []
    n = sum(int((v > 1e-3).sum()) for v in lifts)
    peak = max(float(v.max()) for v in lifts)
    return [go.Scatter3d(x=[None], y=[None], z=[None], mode="markers",
                         marker=dict(size=8, color=_FLOOR_LIFT_COLOR),
                         name=f"floor-lifted waypoint ({n} steps, max {peak:.1f} mm)")]



def save_latency_html(events: list[dict], path: str, title: str = "inference latency") -> None:
    """Per-chunk timing and how far the arm moved while the chunk was inferred."""
    if not events:
        return
    steps = [e["step"] for e in events]
    col = lambda k: [e.get(k) for e in events]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                        subplot_titles=("inference time per chunk (ms)",
                                        "arm motion during inference (mm)"))
    fig.add_trace(go.Bar(x=steps, y=col("base_ms"), name="base"), row=1, col=1)
    fig.add_trace(go.Bar(x=steps, y=col("residual_ms"), name="residual"), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=col("obs_to_send_ms"), mode="lines+markers",
                             name="observation -> first goal sent"), row=1, col=1)
    fig.add_trace(go.Scatter(x=steps, y=col("drift_mm"), mode="lines+markers",
                             name="drift: observation -> first send"), row=2, col=1)
    fig.add_trace(go.Scatter(x=steps, y=col("backtrack_mm"), mode="lines+markers",
                             name="backtrack: first goal behind the arm"), row=2, col=1)
    fig.update_layout(barmode="stack", title=title)
    fig.update_xaxes(title_text="step", row=2, col=1)
    fig.write_html(path, include_plotlyjs="cdn")


def _skeleton_trace(pts: np.ndarray) -> go.Scatter3d:
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="lines+markers",
        line=dict(color="dimgray", width=6),
        marker=dict(size=5, color="dimgray"),
        name="skeleton",
    )


def _trail_trace(
    pos: np.ndarray,
    color: str,
    name: str,
    dash: str = "solid",
    width: int = 5,
    marker_size: int = 3,
) -> go.Scatter3d:
    """3D polyline for an EE trajectory trail."""
    return go.Scatter3d(
        x=pos[:, 0], y=pos[:, 1], z=pos[:, 2],
        mode="lines+markers",
        line=dict(color=color, width=width, dash=dash),
        marker=dict(size=marker_size, color=color),
        name=name,
    )


def _metric_trace(
    x: np.ndarray,
    y: np.ndarray,
    color: str,
    name: str,
) -> go.Scatter:
    return go.Scatter(
        x=x, y=y,
        mode="lines",
        line=dict(color=color, width=2),
        name=name,
    )


def _build_robot_to_world(
    translation: tuple[float, float, float] | None,
    quat_wxyz: tuple[float, float, float, float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (R, t) for p_world = R @ p_robot + t.

    This places the robot base (robot-frame origin) at `translation` in world
    frame, oriented per `quat_wxyz`.

    Args:
        translation:  (tx, ty, tz) in metres — robot base position in world frame.
        quat_wxyz:    Unit quaternion (w, x, y, z) — robot base orientation in
                      world frame.
    """
    if translation is None or quat_wxyz is None:
        raise ValueError("robot base pose required; pass **rig_frames(robot.config.rig_profile)")
    w, x, y, z = quat_wxyz
    R = Rotation.from_quat([x, y, z, w]).as_matrix()  # scipy expects xyzw
    t = np.array(translation, dtype=np.float64)
    return R, t


def _apply_robot_to_world(
    pts: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Apply rigid transform to the xyz columns; pass any extra columns (e.g. RGB) through.

    pts: (N, 3) or (N, 6) — xyz [+ rgb].  Returns same shape, in world frame.
    """
    pts = np.asarray(pts)
    if len(pts) == 0:
        return pts.astype(np.float32)
    xyz_out = (R @ pts[:, :3].T).T + t
    if pts.shape[1] == 3:
        return xyz_out.astype(np.float32)
    return np.concatenate([xyz_out, pts[:, 3:]], axis=1).astype(np.float32)


def _apply_robot_to_world_pose(
    poses: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Transform an array of [x,y,z,qx,qy,qz,qw] poses from robot frame to world frame.

    poses: (N, 7). Returns (N, 7), or the same empty array if poses is empty.
    """
    poses = np.asarray(poses, dtype=np.float64)
    if len(poses) == 0:
        return poses.astype(np.float32)
    R_rot = Rotation.from_matrix(R)
    out = np.empty_like(poses, dtype=np.float64)
    out[:, :3] = (R @ poses[:, :3].T).T + t
    out[:, 3:] = (R_rot * Rotation.from_quat(poses[:, 3:7])).as_quat()
    return out.astype(np.float32)


def _pcd_marker(pts: np.ndarray) -> dict:
    """Build a Plotly marker dict for a point cloud array.

    (N, 6) xyzrgb → per-point hex colors at full opacity (colors are vivid enough
    on their own; blending with the background washes them out).
    (N, 3) xyz    → flat dimgray at 0.65 opacity (ghost-style).
    """
    if pts.shape[1] >= 6:
        rgb = (pts[:, 3:6] * 255.0).clip(0, 255).astype(np.uint8)
        packed = (rgb[:, 0].astype(np.int32) << 16) | (rgb[:, 1].astype(np.int32) << 8) | rgb[:, 2].astype(np.int32)
        colors = [f"#{c:06x}" for c in packed]
        return dict(size=6, color=colors, opacity=1.0)
    return dict(size=6, color="dimgray", opacity=0.65)


def _pcd_trace(pts: np.ndarray) -> go.Scatter3d:
    """Scatter3d for a single point cloud frame."""
    return go.Scatter3d(
        x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
        mode="markers",
        marker=_pcd_marker(pts),
        name="point cloud",
    )


_EMPTY_FORECAST = np.zeros((1, 3), dtype=np.float32)

# Executed steps per chunk (_CHUNK_EXEC in env_wrapper; duplicated to keep viz
# free of robot-stack imports).
_EXEC_STEPS = 5
# Waypoint marker colorscales, matching multi-fast pcd_viz: base yellow→red,
# total (student) cyan→blue. Step-k on both traces shares the same color rank so
# base/total divergence is readable waypoint-by-waypoint.
# rgb, not names: sample_colorscale cannot interpolate named colors.
_BASE_FCAST_COLORSCALE = [[0.0, "rgb(255, 255, 0)"], [1.0, "rgb(255, 0, 0)"]]
_TOTAL_FCAST_COLORSCALE = [[0.0, "rgb(0, 255, 255)"], [1.0, "rgb(0, 0, 255)"]]
# Forecast waypoints whose sent goal the worktable floor lifted.
_FLOOR_LIFT_COLOR = "rgb(255, 0, 60)"


def _forecast_traces(
    fcast: np.ndarray,
    colorscale: list,
    line_color: str,
    name: str,
    cmax: int,
    show_legend: bool = False,
    lift_mm: np.ndarray | None = None,
) -> tuple[go.Scatter3d, go.Scatter3d]:
    """Build (executed, lookahead) Scatter3d pair for one chunk forecast.

    The first _EXEC_STEPS waypoints (plus the current-EE anchor at index 0) are
    drawn solid; the remaining horizon is drawn dashed, sharing its first point
    with the executed segment so the polylines connect. Waypoint markers are
    colored by within-chunk timestep on a fixed [0, cmax] scale, except those
    with a nonzero lift_mm (per waypoint), which are drawn bright red.
    """
    fcast = np.asarray(fcast, dtype=np.float32)
    n = len(fcast)
    exec_end = min(n, _EXEC_STEPS + 1)
    executed = fcast[:exec_end]
    ts_exec = np.arange(exec_end)
    lift = None if lift_mm is None else np.asarray(lift_mm)[:n]
    if n > exec_end:
        lookahead = fcast[exec_end - 1:]
        ts_look = np.arange(exec_end - 1, n)
    else:
        lookahead = np.zeros((0, 3), dtype=np.float32)
        ts_look = np.zeros((0,), dtype=np.int64)
    exec_trace = go.Scatter3d(
        x=executed[:, 0], y=executed[:, 1], z=executed[:, 2],
        mode="lines+markers",
        line=dict(color=line_color, width=5),
        **_lift_style(dict(size=6, color=ts_exec, colorscale=colorscale, cmin=0, cmax=cmax),
                      None if lift is None else lift[:exec_end]),
        name=name,
        showlegend=show_legend,
    )
    look_trace = go.Scatter3d(
        x=lookahead[:, 0], y=lookahead[:, 1], z=lookahead[:, 2],
        mode="lines+markers",
        line=dict(color=line_color, width=3, dash="dash"),
        **_lift_style(dict(size=4, color=ts_look, colorscale=colorscale, cmin=0, cmax=cmax),
                      None if lift is None or n <= exec_end else lift[exec_end - 1:]),
        name=f"{name} (lookahead)",
        showlegend=False,
    )
    return exec_trace, look_trace


def _active_chunk_event(chunk_events: list[dict], step_idx: int) -> "dict | None":
    """Return the most recent chunk event whose step <= step_idx, or None."""
    active = None
    for ev in chunk_events:
        if ev["step"] <= step_idx:
            active = ev
        else:
            break
    return active


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def save_episode_html(
    recorder: EpisodeRecorder,
    path: str,
    title: str = "Residual episode",
    frame_stride: int = 1,
    fps: float = 20.0,
    robot_base_in_world_translation: tuple[float, float, float] | None = None,
    robot_base_in_world_quat_wxyz: tuple[float, float, float, float] | None = None,
    pcd_max_pts: int = 3000,
    cam_in_world_rotation: tuple[tuple[float, float, float], ...] | None = None,
    cam_in_world_translation: tuple[float, float, float] | None = None,
    reference_trail: np.ndarray | None = None,
    reference_name: str = "reference EE",
) -> None:
    """Write a self-contained animated Plotly HTML from recorded episode data.

    Everything is rendered in WORLD frame. The robot base (skeleton joint 0)
    is placed at `robot_base_in_world_translation`, oriented per
    `robot_base_in_world_quat_wxyz`. Point clouds recorded by the EpisodeRecorder
    are assumed to already be in world frame and are plotted as-is.

    Layout:
        Left 65 %  — animated 3D arm skeleton + actual EE trail (thin gray,
                       cumulative) + chunk forecasts updated at each inference:
                       total chunk forecast (solid blue, base + residual) and
                       base chunk forecast (dashed orange, base only).
                       Optional point cloud when recorder.point_clouds has data.
        Right 35 % — stacked time-series: kp (row 1), kd (row 2), gripper (row 3).

    Trace index map (for go.Frame updates):
        0  skeleton            — animated arm FK chain
        1  actual trail        — cumulative actual EE path (FK from obs)
        2  total chunk forecast — executed segment (base + residual), timestep-colored markers
        3  base chunk forecast  — executed segment (base only), timestep-colored markers
        4-6   current EE orientation triad
        7-9   total forecast triad — final executed waypoint only
        10-12 base forecast triads — matching executed waypoint + horizon end
        13-17 kp / kp_true / kd / kd_true / gripper metrics
        18-20 executed residual rotvec components (rad)
        21 total forecast lookahead — dashed remainder of the horizon (empty: no residual past _EXEC_STEPS)
        22 base forecast lookahead  — dashed remainder of the horizon
        23 point cloud        — only present when recorder.point_clouds contains data
        (static zero-lines appended last, not in any frame update)

    Args:
        recorder:                  Populated EpisodeRecorder.
        path:                      Output .html path; parent directories are created.
        title:                     Figure title.
        frame_stride:              Emit every Nth step (default 1 = all).
                                   Use 2–4 to reduce file size for long episodes.
        fps:                       Playback speed in frames per second (default 20).
        robot_base_in_world_translation: (tx, ty, tz) metres — robot base position in
                                   world frame. Required; see rig_frames.
        robot_base_in_world_quat_wxyz:  (w, x, y, z) unit quaternion — robot base
                                   orientation in world frame. Required.
        pcd_max_pts:               Max points to render per frame (uniformly
                                   subsampled).  Reduces HTML size for dense clouds.
        cam_in_world_rotation:     3x3 camera->world rotation; None hides the
                                   camera frame.
        cam_in_world_translation:  (tx, ty, tz) metres — camera position in world
                                   frame; None hides the camera frame.
        reference_trail:           Optional (N, 3) WORLD-frame EE trail from another
                                   episode (e.g. the paired base-only run), drawn
                                   static and dashed for comparison.
        reference_name:            Legend label for that trail.
    """
    T_full = len(recorder)
    if T_full == 0:
        return

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    frame_duration_ms = int(round(1000.0 / max(fps, 1.0)))

    # --- robot -> world rigid transform --------------------------------------
    R_r2w, t_r2w = _build_robot_to_world(robot_base_in_world_translation, robot_base_in_world_quat_wxyz)

    # --- apply stride --------------------------------------------------------
    indices = list(range(0, T_full, max(1, frame_stride)))
    T = len(indices)

    reference = (None if reference_trail is None
                 else np.asarray(reference_trail, dtype=np.float32).reshape(-1, 3))
    joint_angles     = [recorder.joint_angles[i]      for i in indices]
    kp_arr           = np.array([recorder.kp[i]      for i in indices])
    kd_arr           = np.array([recorder.kd[i]      for i in indices])
    kp_true_arr, kd_true_arr = _physical_gains(kp_arr, kd_arr)
    grip_arr         = np.array([recorder.gripper[i] for i in indices])
    res_grip_arr     = np.array([recorder.res_gripper[i] for i in indices])
    # Backward compat: recorders predating res_rotvecs plot a zero panel.
    res_rot_arr      = (np.array([recorder.res_rotvecs[i] for i in indices])
                        if len(recorder.res_rotvecs) == T_full
                        else np.zeros((T, 3), dtype=np.float32))  # (T, 3)
    ts               = np.array(indices, dtype=np.float32)

    # --- point clouds: already world frame; subsample only -------------------
    raw_pcds = [recorder.point_clouds[i] for i in indices]  # (T,) list of (N,3) or None
    has_pcd = any(p is not None and len(p) > 0 for p in raw_pcds)

    pcd_world: list[np.ndarray] = []
    if has_pcd:
        empty = np.zeros((0, 3), dtype=np.float32)
        for pts in raw_pcds:
            if pts is None or len(pts) == 0:
                pcd_world.append(empty)
                continue
            pts = np.asarray(pts, dtype=np.float32)
            # if len(pts) > pcd_max_pts:
            #     idx = np.random.choice(len(pts), pcd_max_pts, replace=False)
            #     pts = pts[idx]
            pcd_world.append(pts)

    # --- forward kinematics (robot frame) -> transform to world frame --------
    fk_frames = [(_skeleton_pts(q), _fk_pose(q)) for q in joint_angles]
    skeletons = [_apply_robot_to_world(item[0], R_r2w, t_r2w) for item in fk_frames]  # T × (9, 3)
    ee_poses = np.array(
        [_apply_robot_to_world_pose(item[1][None, :], R_r2w, t_r2w)[0] for item in fk_frames],
        dtype=np.float32,
    )  # T × (7,)
    actual_pos = np.array([pose[:3] for pose in ee_poses], dtype=np.float32)  # (T, 3), world frame

    # --- chunk forecast events (robot frame) -> transform to world frame -----
    chunk_events = [
        {
            "step": ev["step"],
            "ee_pos": _apply_robot_to_world(ev["ee_pos"][None, :], R_r2w, t_r2w)[0],
            "base_traj": _apply_robot_to_world(ev["base_traj"], R_r2w, t_r2w),
            "total_traj": _apply_robot_to_world(ev["total_traj"], R_r2w, t_r2w),
            "base_traj_pose": (
                _apply_robot_to_world_pose(ev["base_traj_pose"], R_r2w, t_r2w)
                if ev.get("base_traj_pose") is not None else None
            ),
            "total_traj_pose": (
                _apply_robot_to_world_pose(ev["total_traj_pose"], R_r2w, t_r2w)
                if ev.get("total_traj_pose") is not None else None
            ),
            "lift_mm": _waypoint_lift_mm(recorder, j, len(ev["base_traj"])),
        }
        for j, ev in enumerate(recorder.chunk_events)
    ]  # sorted ascending by step (order preserved from recorder)

    # --- global 3D bbox (prevents camera rescaling between animation frames) -
    pcd_for_bbox = [p[:, :3] for p in pcd_world if len(p) > 0] if has_pcd else []
    chunk_pts = []
    for ev in chunk_events:
        chunk_pts.append(ev["base_traj"])
        chunk_pts.append(ev["total_traj"])
    frame_pts = _reference_frame_points(cam_in_world_translation)
    frame_pts += _reach_target_points(recorder.reach_waypoints, recorder.reach_goal)
    if reference is not None and len(reference) > 0:
        frame_pts.append(reference)
    all_xyz = np.concatenate(
        [actual_pos] + skeletons + chunk_pts + pcd_for_bbox + frame_pts if chunk_pts
        else [actual_pos] + skeletons + pcd_for_bbox + frame_pts,
        axis=0,
    )
    mn, mx = all_xyz.min(0), all_xyz.max(0)
    pad = max(float((mx - mn).max()) * 0.05, _FORECAST_AXIS_LENGTH * 1.5)
    x_range = [float(mn[0] - pad), float(mx[0] + pad)]
    y_range = [float(mn[1] - pad), float(mx[1] + pad)]
    z_range = [float(mn[2] - pad), float(mx[2] + pad)]
    extents = np.array(
        [x_range[1] - x_range[0], y_range[1] - y_range[0], z_range[1] - z_range[0]],
        dtype=np.float32,
    )
    ext_max = float(extents.max())
    aspectratio = dict(
        x=float(extents[0] / ext_max),
        y=float(extents[1] / ext_max),
        z=float(extents[2] / ext_max),
    )

    # --- subplot layout ------------------------------------------------------
    # Col 1 (65 %): 3D scene spanning all 3 rows.
    # Col 2 (35 %): three stacked 2D panels — kp, kd, gripper.
    fig = make_subplots(
        rows=4, cols=2,
        specs=[
            [{"type": "scene", "rowspan": 4}, {"type": "xy", "secondary_y": True}],
            [None,                             {"type": "xy", "secondary_y": True}],
            [None,                             {"type": "xy"}],
            [None,                             {"type": "xy"}],
        ],
        column_widths=[0.65, 0.35],
        row_heights=[0.25, 0.25, 0.25, 0.25],
        horizontal_spacing=0.04,
        vertical_spacing=0.06,
    )

    # Initial chunk forecast: use the first event covering step 0.
    _init_ev = _active_chunk_event(chunk_events, indices[0])
    _init_total_fcast = _init_ev["total_traj"] if _init_ev else _EMPTY_FORECAST
    _init_base_fcast  = _init_ev["base_traj"]  if _init_ev else _EMPTY_FORECAST
    _init_total_pose = _init_ev["total_traj_pose"] if (_init_ev and _init_ev.get("total_traj_pose") is not None) else np.zeros((0, 7), dtype=np.float32)
    _init_base_pose = _init_ev["base_traj_pose"] if (_init_ev and _init_ev.get("base_traj_pose") is not None) else np.zeros((0, 7), dtype=np.float32)

    # --- initial traces (step 0) — order must match go.Frame list below ------
    # Trace 0: skeleton
    fig.add_trace(_skeleton_trace(skeletons[0]), row=1, col=1)
    # Trace 1: actual EE trail
    fig.add_trace(
        _trail_trace(actual_pos[:1], color="slategray", name="actual EE",
                     width=3, marker_size=2),
        row=1, col=1,
    )
    # Fixed marker colorscale ceiling: full horizon length across all events.
    fcast_cmax = max((len(ev["total_traj"]) for ev in chunk_events), default=2) - 1
    # Trace 2: total chunk forecast, executed segment only (base + residual).
    # The residual only modifies the first _EXEC_STEPS deltas, so a "total
    # lookahead" would just re-plot base deltas; truncate instead (matches
    # multi-fast pcd_viz, where only the base trajectory gets a lookahead).
    _init_total_exec, _init_total_look = _forecast_traces(
        _init_total_fcast[:_EXEC_STEPS + 1], _TOTAL_FCAST_COLORSCALE, "royalblue",
        "total chunk forecast", fcast_cmax, show_legend=True,
        lift_mm=_init_ev["lift_mm"] if _init_ev else None)
    fig.add_trace(_init_total_exec, row=1, col=1)
    # Trace 3: base chunk forecast, executed segment (base-policy only)
    _init_base_exec, _init_base_look = _forecast_traces(
        _init_base_fcast, _BASE_FCAST_COLORSCALE, "gray",
        "base chunk forecast", fcast_cmax, show_legend=True)
    fig.add_trace(_init_base_exec, row=1, col=1)
    # Trace 4-6: live EE orientation triad (toggleable via legend).
    for axis_trace in _pose_axes_traces(ee_poses[:1], "current ee", _FORECAST_AXIS_LENGTH, width=5, opacity=0.95, legendgroup="current ee"):
        fig.add_trace(axis_trace, row=1, col=1)
    # Trace 7-9: total forecast triad at the final executed waypoint only.
    for axis_trace in _pose_axes_traces(_select_poses(_init_total_pose, (_EXEC_STEPS,)), "total forecast triad", _FORECAST_AXIS_LENGTH, width=4, opacity=0.8, legendgroup="total triad"):
        fig.add_trace(axis_trace, row=1, col=1)
    # Trace 10-12: base forecast triads (dashed) at the matching executed waypoint
    # (direct comparison vs the residual) and at the end of the lookahead horizon.
    for axis_trace in _pose_axes_traces(_select_poses(_init_base_pose, (_EXEC_STEPS, -1)), "base forecast triad", _FORECAST_AXIS_LENGTH, width=4, opacity=0.8, dash="dash", legendgroup="base triad"):
        fig.add_trace(axis_trace, row=1, col=1)
    # Traces 13-14: kp_gain (solid) and kp_true (dotted)
    fig.add_trace(_metric_trace(ts[:1], kp_arr[:1], "crimson", "kp_gain"), row=1, col=2)
    fig.add_trace(go.Scatter(x=ts[:1], y=kp_true_arr[:1], mode="lines",
                             line=dict(color="crimson", width=2, dash="dot"), name="kp_true (pos)"),
                  row=1, col=2, secondary_y=True)
    # Traces 15-16: kd_gain (solid) and kd_true (dotted)
    fig.add_trace(_metric_trace(ts[:1], kd_arr[:1], "seagreen", "kd_gain"), row=2, col=2)
    fig.add_trace(go.Scatter(x=ts[:1], y=kd_true_arr[:1], mode="lines",
                             line=dict(color="seagreen", width=2, dash="dot"), name="kd_true (pos)"),
                  row=2, col=2, secondary_y=True)
    # Trace 17: gripper
    fig.add_trace(
        _metric_trace(ts[:1], grip_arr[:1], "darkorchid", "gripper"),
        row=3, col=2,
    )
    # Traces 18-20: executed residual rotation (rotvec components, rad)
    for c_idx, (c_color, c_name) in enumerate(zip(_AXIS_COLORS, ("res rx", "res ry", "res rz"))):
        fig.add_trace(_metric_trace(ts[:1], res_rot_arr[:1, c_idx], c_color, c_name), row=4, col=2)
    # Traces 21-22: dashed lookahead segments of the two chunk forecasts
    fig.add_trace(_init_total_look, row=1, col=1)
    fig.add_trace(_init_base_look, row=1, col=1)
    # Trace 23 (optional): point cloud at step 0 in world space
    if has_pcd:
        fig.add_trace(_pcd_trace(pcd_world[0] if len(pcd_world[0]) > 0 else np.zeros((1, 3), dtype=np.float32)), row=1, col=1)
    # Trace 23 (or 24 if pcd present): res_gripper, same panel as gripper
    fig.add_trace(_metric_trace(ts[:1], res_grip_arr[:1], "goldenrod", "res_gripper"), row=3, col=2)
    # --- animation frames ----------------------------------------------------
    # Traces 0-22 are always animated; trace 23 (point cloud) is added when present.
    # Index mapping:
    #   0 skeleton  1 actual  2 total executed  3 base executed  4-6 current EE axes
    #   7-9 total forecast triad (final executed waypoint)
    #   10-12 base forecast triads (matching waypoint + horizon end)
    #   13 kp_gain  14 kp_true  15 kd_gain  16 kd_true  17 gripper  18-20 res rotvec
    #   21 total lookahead  22 base lookahead  [23 point cloud]
    animated_traces = list(range(23))
    if has_pcd:
        animated_traces.append(23)
    res_grip_trace_idx = len(fig.data) - 1  # index of the res_gripper trace just added
    animated_traces.append(res_grip_trace_idx)

    frames = []
    for t in range(T):
        skel = skeletons[t]
        ap   = actual_pos[:t + 1]
        kp_t = kp_arr[:t + 1]
        kd_t = kd_arr[:t + 1]
        current_pose = ee_poses[t:t + 1]

        # Chunk forecast: use the most recent inference event at or before this step.
        ev = _active_chunk_event(chunk_events, indices[t])
        total_fcast = ev["total_traj"] if ev else _EMPTY_FORECAST
        base_fcast  = ev["base_traj"]  if ev else _EMPTY_FORECAST
        total_pose = ev["total_traj_pose"] if (ev and ev.get("total_traj_pose") is not None) else np.zeros((0, 7), dtype=np.float32)
        base_pose = ev["base_traj_pose"] if (ev and ev.get("base_traj_pose") is not None) else np.zeros((0, 7), dtype=np.float32)

        frame_data: list[object] = [
            # 0: skeleton
            go.Scatter3d(
                x=skel[:, 0], y=skel[:, 1], z=skel[:, 2],
                mode="lines+markers",
                line=dict(color="dimgray", width=6),
                marker=dict(size=5, color="dimgray"),
            ),
            # 1: actual EE trail 0..t (cumulative history)
            go.Scatter3d(
                x=ap[:, 0], y=ap[:, 1], z=ap[:, 2],
                mode="lines+markers",
                line=dict(color="slategray", width=3),
                marker=dict(size=2, color="slategray"),
            ),
        ]
        # 2-3: executed forecast segments; lookahead pair appended as 18-19 below.
        # Total forecast is truncated to the executed segment — no residual
        # exists past _EXEC_STEPS, so its "lookahead" trace stays empty.
        total_exec_tr, total_look_tr = _forecast_traces(
            total_fcast[:_EXEC_STEPS + 1], _TOTAL_FCAST_COLORSCALE, "royalblue",
            "total chunk forecast", fcast_cmax, lift_mm=ev["lift_mm"] if ev else None)
        base_exec_tr, base_look_tr = _forecast_traces(
            base_fcast, _BASE_FCAST_COLORSCALE, "gray",
            "base chunk forecast", fcast_cmax)
        frame_data.append(total_exec_tr)
        frame_data.append(base_exec_tr)
        frame_data.extend(_pose_axes_traces(current_pose, "current ee", _FORECAST_AXIS_LENGTH, width=5, opacity=0.95))
        # 7-9: total forecast triad at the final executed waypoint only
        frame_data.extend(_pose_axes_traces(_select_poses(total_pose, (_EXEC_STEPS,)), "total forecast", _FORECAST_AXIS_LENGTH, width=4, opacity=0.8))
        # 10-12: base forecast triads (dashed) at the matching executed waypoint + horizon end
        frame_data.extend(_pose_axes_traces(_select_poses(base_pose, (_EXEC_STEPS, -1)), "base forecast", _FORECAST_AXIS_LENGTH, width=4, opacity=0.8, dash="dash"))
        frame_data.extend([
            # 13: kp_gain 0..t
            go.Scatter(x=ts[:t + 1], y=kp_t, mode="lines",
                       line=dict(color="crimson", width=2)),
            # 14: kp_true 0..t
            go.Scatter(x=ts[:t + 1], y=kp_true_arr[:t + 1], mode="lines",
                       line=dict(color="crimson", width=2, dash="dot")),
            # 15: kd_gain 0..t
            go.Scatter(x=ts[:t + 1], y=kd_t, mode="lines",
                       line=dict(color="seagreen", width=2)),
            # 16: kd_true 0..t
            go.Scatter(x=ts[:t + 1], y=kd_true_arr[:t + 1], mode="lines",
                       line=dict(color="seagreen", width=2, dash="dot")),
            # 17: gripper 0..t
            go.Scatter(x=ts[:t + 1], y=grip_arr[:t + 1], mode="lines",
                       line=dict(color="darkorchid", width=2)),
            # 18-20: executed residual rotvec components 0..t
            *[go.Scatter(x=ts[:t + 1], y=res_rot_arr[:t + 1, c_idx], mode="lines",
                         line=dict(color=c_color, width=2))
              for c_idx, c_color in enumerate(_AXIS_COLORS)],
        ])
        # 21-22: dashed lookahead segments of the two chunk forecasts
        frame_data.append(total_look_tr)
        frame_data.append(base_look_tr)
        if has_pcd:
            pts = pcd_world[t]
            if len(pts) == 0:
                pts = np.zeros((1, 3), dtype=np.float32)
            # 23: point cloud at step t
            frame_data.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                marker=_pcd_marker(pts),
            ))
        # res_gripper 0..t
        frame_data.append(go.Scatter(x=ts[:t + 1], y=res_grip_arr[:t + 1], mode="lines",
                                     line=dict(color="goldenrod", width=2)))
        frames.append(
            go.Frame(data=frame_data, traces=animated_traces, name=str(t))
        )
    fig.frames = frames

    # --- layout --------------------------------------------------------------
    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        showlegend=True,
        legend=dict(x=0.0, y=1.0, bgcolor="rgba(255,255,255,0.7)"),
        margin=dict(l=0, r=10, t=50, b=60),
        # 3D scene: fixed ranges + manual aspect so the view is stable.
        scene=dict(
            xaxis=dict(range=x_range, autorange=False, title="x (m)"),
            yaxis=dict(range=y_range, autorange=False, title="y (m)"),
            zaxis=dict(range=z_range, autorange=False, title="z (m)"),
            aspectmode="manual",
            aspectratio=aspectratio,
        ),
        # Play / Pause buttons.
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.0, y=0.0, xanchor="left", yanchor="top",
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=frame_duration_ms, redraw=True),
                        fromcurrent=True,
                        transition=dict(duration=0),
                    )],
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode="immediate",
                    )],
                ),
            ],
        )],
        # Step slider.
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="step: "),
            pad=dict(t=40),
            steps=[dict(
                method="animate",
                args=[[str(t)], dict(
                    mode="immediate",
                    frame=dict(duration=0, redraw=True),
                    transition=dict(duration=0),
                )],
                label=str(indices[t]),
            ) for t in range(T)],
        )],
    )

    # Fixed axis ranges for metric subplots: the normalised gain action on the
    # left axis, the physical gain the arm ran on its own right axis (hover for
    # the value), gripper always [0,1].
    x_end = float(ts[-1]) + 1
    _gain_axes(fig, kp_true_arr, kd_true_arr)
    fig.update_yaxes(range=[-1.05, 1.05], title_text="gripper", row=3, col=2)
    fig.update_yaxes(title_text="res rot (rad)", row=4, col=2)
    fig.update_xaxes(range=[float(ts[0]), x_end], title_text="step", row=1, col=2)
    fig.update_xaxes(range=[float(ts[0]), x_end], title_text="step", row=2, col=2)
    fig.update_xaxes(range=[float(ts[0]), x_end], title_text="step", row=3, col=2)
    fig.update_xaxes(range=[float(ts[0]), x_end], title_text="step", row=4, col=2)

    # Zero-reference lines for kp, kd, and residual rotation (static — appended
    # after the animated traces so go.Frame updates don't touch them).
    _zero_line = dict(color="black", width=1, dash="dot")
    for _zl_row in (1, 2, 4):
        fig.add_trace(
            go.Scatter(x=[float(ts[0]), x_end], y=[0.0, 0.0], mode="lines",
                       line=_zero_line, showlegend=False, hoverinfo="skip"),
            row=_zl_row, col=2,
        )

    # World origin + camera pose triads (static, appended after all animated traces).
    for frame_trace in _reference_frame_traces(cam_in_world_rotation, cam_in_world_translation):
        fig.add_trace(frame_trace, row=1, col=1)

    # Reach curve + goal (static; absent for every other base policy).
    for reach_trace in _reach_target_traces(recorder.reach_waypoints, recorder.reach_goal):
        fig.add_trace(reach_trace, row=1, col=1)

    # Another episode's trail, for comparison (static).
    if reference is not None and len(reference) > 0:
        fig.add_trace(_trail_trace(reference, color="darkorange", name=reference_name,
                                   dash="dash", width=3, marker_size=2), row=1, col=1)

    for trace in _latency_traces(recorder.latency_events, R_r2w, t_r2w):
        fig.add_trace(trace, row=1, col=1)

    for trace in _floor_lift_legend(chunk_events):
        fig.add_trace(trace, row=1, col=1)

    fig.write_html(path, include_plotlyjs="cdn")


def save_rollout_html(
    recorder: EpisodeRecorder,
    path: str,
    title: str = "Base policy rollout",
    frame_stride: int = 1,
    fps: float = 20.0,
    robot_base_in_world_translation: tuple[float, float, float] | None = None,
    robot_base_in_world_quat_wxyz: tuple[float, float, float, float] | None = None,
    pcd_max_pts: int = 3000,
    cam_in_world_rotation: tuple[tuple[float, float, float], ...] | None = None,
    cam_in_world_translation: tuple[float, float, float] | None = None,
    forecast_name: str = "base chunk forecast",
    reference_trail: np.ndarray | None = None,
    reference_name: str = "reference EE",
) -> None:
    """Write a self-contained animated Plotly HTML for a base-policy-only rollout.

    Simpler than save_episode_html: shows the actual EE trail (cumulative, thin
    gray) and the base chunk forecast (royalblue) — the base policy's full projected
    trajectory updated each time a new chunk is inferred.  Use this when there is no
    residual policy.

    Everything is rendered in WORLD frame. The robot base (skeleton joint 0)
    is placed at `robot_base_in_world_translation`, oriented per
    `robot_base_in_world_quat_wxyz`. Point clouds recorded by the EpisodeRecorder
    are assumed to already be in world frame and are plotted as-is.

    Layout:
        Left 65 %  — animated 3D arm skeleton + actual EE trail (thin gray) +
                       base chunk forecast (solid royalblue, updated per inference).
                       Optional point cloud when data is present.
        Right 35 % — stacked time-series: kp (row 1), kd (row 2), gripper (row 3).

    Args:
        recorder:                  Populated EpisodeRecorder.
        path:                      Output .html path; parent directories are created.
        title:                     Figure title.
        frame_stride:              Emit every Nth step (default 1 = all).
        fps:                       Playback speed in frames per second.
        robot_base_in_world_translation: (tx, ty, tz) metres — robot base position in
                                   world frame.
        robot_base_in_world_quat_wxyz:  (w, x, y, z) — robot base orientation in
                                   world frame.
        pcd_max_pts:               Max points to render per frame.
        cam_in_world_rotation:     3x3 camera->world rotation; None hides the
                                   camera frame.
        cam_in_world_translation:  (tx, ty, tz) metres — camera position in world
                                   frame; None hides the camera frame.
        forecast_name:             Legend label for the chunk forecast.
        reference_trail:           Optional (N, 3) WORLD-frame trail drawn static
                                   and dashed, as in save_episode_html.
        reference_name:            Legend label for that trail.
    """
    T_full = len(recorder)
    if T_full == 0:
        return

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    frame_duration_ms = int(round(1000.0 / max(fps, 1.0)))

    R_r2w, t_r2w = _build_robot_to_world(robot_base_in_world_translation, robot_base_in_world_quat_wxyz)

    indices = list(range(0, T_full, max(1, frame_stride)))
    T = len(indices)

    joint_angles   = [recorder.joint_angles[i]     for i in indices]
    kp_arr         = np.array([recorder.kp[i]      for i in indices])
    kd_arr         = np.array([recorder.kd[i]      for i in indices])
    kp_true_arr, kd_true_arr = _physical_gains(kp_arr, kd_arr)
    grip_arr       = np.array([recorder.gripper[i] for i in indices])
    res_grip_arr       = np.array([recorder.res_gripper[i] for i in indices])
    ts             = np.array(indices, dtype=np.float32)

    raw_pcds = [recorder.point_clouds[i] for i in indices]
    has_pcd = any(p is not None and len(p) > 0 for p in raw_pcds)

    pcd_world: list[np.ndarray] = []
    if has_pcd:
        empty = np.zeros((0, 3), dtype=np.float32)
        for pts in raw_pcds:
            if pts is None or len(pts) == 0:
                pcd_world.append(empty)
                continue
            pts = np.asarray(pts, dtype=np.float32)
            if len(pts) > pcd_max_pts:
                idx = np.random.choice(len(pts), pcd_max_pts, replace=False)
                pts = pts[idx]
            pcd_world.append(pts)

    fk_frames = [(_skeleton_pts(q), _fk_pose(q)) for q in joint_angles]
    skeletons = [_apply_robot_to_world(item[0], R_r2w, t_r2w) for item in fk_frames]
    ee_poses = np.array(
        [_apply_robot_to_world_pose(item[1][None, :], R_r2w, t_r2w)[0] for item in fk_frames],
        dtype=np.float32,
    )
    actual_pos = np.array([pose[:3] for pose in ee_poses], dtype=np.float32)  # (T, 3), world frame

    chunk_events = [
        {
            "step": ev["step"],
            "ee_pos": _apply_robot_to_world(ev["ee_pos"][None, :], R_r2w, t_r2w)[0],
            "base_traj": _apply_robot_to_world(ev["base_traj"], R_r2w, t_r2w),
            "total_traj": _apply_robot_to_world(ev["total_traj"], R_r2w, t_r2w),
            "base_traj_pose": (
                _apply_robot_to_world_pose(ev["base_traj_pose"], R_r2w, t_r2w)
                if ev.get("base_traj_pose") is not None else None
            ),
            "total_traj_pose": (
                _apply_robot_to_world_pose(ev["total_traj_pose"], R_r2w, t_r2w)
                if ev.get("total_traj_pose") is not None else None
            ),
            "lift_mm": _waypoint_lift_mm(recorder, j, len(ev["base_traj"])),
        }
        for j, ev in enumerate(recorder.chunk_events)
    ]  # sorted ascending by step (order preserved from recorder)

    pcd_for_bbox = [p[:, :3] for p in pcd_world if len(p) > 0] if has_pcd else []
    chunk_pts = [ev["base_traj"] for ev in chunk_events]
    frame_pts = _reference_frame_points(cam_in_world_translation)
    frame_pts += _reach_target_points(recorder.reach_waypoints, recorder.reach_goal)
    reference = (None if reference_trail is None
                 else np.asarray(reference_trail, dtype=np.float32).reshape(-1, 3))
    if reference is not None and len(reference) > 0:
        frame_pts.append(reference)
    all_xyz = np.concatenate(
        [actual_pos] + skeletons + chunk_pts + pcd_for_bbox + frame_pts if chunk_pts
        else [actual_pos] + skeletons + pcd_for_bbox + frame_pts,
        axis=0,
    )
    mn, mx = all_xyz.min(0), all_xyz.max(0)
    pad = max(float((mx - mn).max()) * 0.05, _FORECAST_AXIS_LENGTH * 1.5)
    x_range = [float(mn[0] - pad), float(mx[0] + pad)]
    y_range = [float(mn[1] - pad), float(mx[1] + pad)]
    z_range = [float(mn[2] - pad), float(mx[2] + pad)]
    extents = np.array(
        [x_range[1] - x_range[0], y_range[1] - y_range[0], z_range[1] - z_range[0]],
        dtype=np.float32,
    )
    ext_max = float(extents.max())
    aspectratio = dict(
        x=float(extents[0] / ext_max),
        y=float(extents[1] / ext_max),
        z=float(extents[2] / ext_max),
    )

    _init_ev = _active_chunk_event(chunk_events, indices[0])
    _init_base_fcast = _init_ev["base_traj"] if _init_ev else _EMPTY_FORECAST
    _init_base_pose = _init_ev["base_traj_pose"] if (_init_ev and _init_ev.get("base_traj_pose") is not None) else np.zeros((0, 7), dtype=np.float32)

    fig = make_subplots(
        rows=3, cols=2,
        specs=[
            [{"type": "scene", "rowspan": 3}, {"type": "xy", "secondary_y": True}],
            [None,                             {"type": "xy", "secondary_y": True}],
            [None,                             {"type": "xy"}],
        ],
        column_widths=[0.65, 0.35],
        row_heights=[0.33, 0.33, 0.34],
        horizontal_spacing=0.04,
        vertical_spacing=0.06,
    )

    # Trace 0: skeleton
    fig.add_trace(_skeleton_trace(skeletons[0]), row=1, col=1)
    # Trace 1: actual EE trail
    fig.add_trace(
        _trail_trace(actual_pos[:1], color="slategray", name="actual EE", width=3, marker_size=2),
        row=1, col=1,
    )
    # Trace 2: base chunk forecast (full projected trajectory from most recent inference)
    fig.add_trace(
        # A base-only run executes the base chunk, so its sent goals are these waypoints.
        _trail_trace(_init_base_fcast, color="royalblue", name=forecast_name).update(
            **_lift_style(dict(size=3, color="royalblue"), _init_ev["lift_mm"] if _init_ev else None)),
        row=1, col=1,
    )
    # Trace 3-5: live EE orientation triad.
    for axis_trace in _pose_axes_traces(ee_poses[:1], "current ee", _FORECAST_AXIS_LENGTH, colors=_CURRENT_AXIS_COLORS, width=5, opacity=0.95):
        fig.add_trace(axis_trace, row=1, col=1)
    # Trace 6-8: base forecast orientation triad trail.
    for axis_trace in _pose_axes_traces(_init_base_pose, "base forecast", _FORECAST_AXIS_LENGTH, colors=_BASE_AXIS_COLORS, width=4, opacity=0.68):
        fig.add_trace(axis_trace, row=1, col=1)
    # Traces 9-10: kp
    fig.add_trace(_metric_trace(ts[:1], kp_arr[:1], "crimson", "kp_gain"), row=1, col=2)
    fig.add_trace(go.Scatter(x=ts[:1], y=kp_true_arr[:1], mode="lines",
                             line=dict(color="crimson", width=2, dash="dot"), name="kp_true (pos)"),
                  row=1, col=2, secondary_y=True)
    # Traces 11-12: kd
    fig.add_trace(_metric_trace(ts[:1], kd_arr[:1], "seagreen", "kd_gain"), row=2, col=2)
    fig.add_trace(go.Scatter(x=ts[:1], y=kd_true_arr[:1], mode="lines",
                             line=dict(color="seagreen", width=2, dash="dot"), name="kd_true (pos)"),
                  row=2, col=2, secondary_y=True)
    # Trace 13: gripper
    fig.add_trace(_metric_trace(ts[:1], grip_arr[:1], "darkorchid", "gripper"), row=3, col=2)
    # Trace 14 (optional): point cloud
    if has_pcd:
        fig.add_trace(_pcd_trace(pcd_world[0] if len(pcd_world[0]) > 0 else np.zeros((1, 3), dtype=np.float32)), row=1, col=1)
    fig.add_trace(_metric_trace(ts[:1], res_grip_arr[:1], "goldenrod", "res_gripper"), row=3, col=2)

    animated_traces = list(range(14))
    if has_pcd:
        animated_traces.append(14)
    animated_traces.append(len(fig.data) - 1)

    frames = []
    for t in range(T):
        skel = skeletons[t]
        ap   = actual_pos[:t + 1]
        kp_t = kp_arr[:t + 1]
        kd_t = kd_arr[:t + 1]
        current_pose = ee_poses[t:t + 1]

        ev = _active_chunk_event(chunk_events, indices[t])
        base_fcast = ev["base_traj"] if ev else _EMPTY_FORECAST
        base_pose = ev["base_traj_pose"] if (ev and ev.get("base_traj_pose") is not None) else np.zeros((0, 7), dtype=np.float32)

        frame_data: list[object] = [
            go.Scatter3d(
                x=skel[:, 0], y=skel[:, 1], z=skel[:, 2],
                mode="lines+markers",
                line=dict(color="dimgray", width=6),
                marker=dict(size=5, color="dimgray"),
            ),
            go.Scatter3d(
                x=ap[:, 0], y=ap[:, 1], z=ap[:, 2],
                mode="lines+markers",
                line=dict(color="slategray", width=3),
                marker=dict(size=2, color="slategray"),
            ),
            go.Scatter3d(
                x=base_fcast[:, 0], y=base_fcast[:, 1], z=base_fcast[:, 2],
                mode="lines+markers",
                line=dict(color="royalblue", width=5),
                **_lift_style(dict(size=3, color="royalblue"), ev["lift_mm"] if ev else None),
            ),
        ]
        frame_data.extend(_pose_axes_traces(current_pose, "current ee", _FORECAST_AXIS_LENGTH, colors=_CURRENT_AXIS_COLORS, width=5, opacity=0.95))
        frame_data.extend(_pose_axes_traces(base_pose, "base forecast", _FORECAST_AXIS_LENGTH, colors=_BASE_AXIS_COLORS, width=4, opacity=0.68))
        frame_data.extend([
            go.Scatter(x=ts[:t + 1], y=kp_t, mode="lines",
                       line=dict(color="crimson", width=2)),
            go.Scatter(x=ts[:t + 1], y=kp_true_arr[:t + 1], mode="lines",
                       line=dict(color="crimson", width=2, dash="dot")),
            go.Scatter(x=ts[:t + 1], y=kd_t, mode="lines",
                       line=dict(color="seagreen", width=2)),
            go.Scatter(x=ts[:t + 1], y=kd_true_arr[:t + 1], mode="lines",
                       line=dict(color="seagreen", width=2, dash="dot")),
            go.Scatter(x=ts[:t + 1], y=grip_arr[:t + 1], mode="lines",
                       line=dict(color="darkorchid", width=2)),
        ])
        if has_pcd:
            pts = pcd_world[t]
            if len(pts) == 0:
                pts = np.zeros((1, 3), dtype=np.float32)
            frame_data.append(go.Scatter3d(
                x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
                mode="markers",
                marker=_pcd_marker(pts),
            ))
        frame_data.append(go.Scatter(x=ts[:t + 1], y=res_grip_arr[:t + 1], mode="lines",
                                     line=dict(color="goldenrod", width=2)))
        frames.append(go.Frame(data=frame_data, traces=animated_traces, name=str(t)))
    fig.frames = frames

    fig.update_layout(
        title=dict(text=title, x=0.5, xanchor="center"),
        showlegend=True,
        legend=dict(x=0.0, y=1.0, bgcolor="rgba(255,255,255,0.7)"),
        margin=dict(l=0, r=10, t=50, b=60),
        scene=dict(
            xaxis=dict(range=x_range, autorange=False, title="x (m)"),
            yaxis=dict(range=y_range, autorange=False, title="y (m)"),
            zaxis=dict(range=z_range, autorange=False, title="z (m)"),
            aspectmode="manual",
            aspectratio=aspectratio,
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.0, y=0.0, xanchor="left", yanchor="top",
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=frame_duration_ms, redraw=True),
                        fromcurrent=True,
                        transition=dict(duration=0),
                    )],
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode="immediate",
                    )],
                ),
            ],
        )],
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="step: "),
            pad=dict(t=40),
            steps=[dict(
                method="animate",
                args=[[str(t)], dict(
                    mode="immediate",
                    frame=dict(duration=0, redraw=True),
                    transition=dict(duration=0),
                )],
                label=str(indices[t]),
            ) for t in range(T)],
        )],
    )

    x_end = float(ts[-1]) + 1
    _gain_axes(fig, kp_true_arr, kd_true_arr)
    fig.update_yaxes(range=[-1.05, 1.05], title_text="gripper", row=3, col=2)
    fig.update_xaxes(range=[float(ts[0]), x_end], title_text="step", row=1, col=2)
    fig.update_xaxes(range=[float(ts[0]), x_end], title_text="step", row=2, col=2)
    fig.update_xaxes(range=[float(ts[0]), x_end], title_text="step", row=3, col=2)

    _zero_line = dict(color="black", width=1, dash="dot")
    fig.add_trace(
        go.Scatter(x=[float(ts[0]), x_end], y=[0.0, 0.0], mode="lines",
                   line=_zero_line, showlegend=False, hoverinfo="skip"),
        row=1, col=2,
    )
    fig.add_trace(
        go.Scatter(x=[float(ts[0]), x_end], y=[0.0, 0.0], mode="lines",
                   line=_zero_line, showlegend=False, hoverinfo="skip"),
        row=2, col=2,
    )

    # World origin + camera pose triads (static, appended after all animated traces).
    for frame_trace in _reference_frame_traces(cam_in_world_rotation, cam_in_world_translation):
        fig.add_trace(frame_trace, row=1, col=1)

    # Reach curve + goal (static; absent for every other base policy).
    for reach_trace in _reach_target_traces(recorder.reach_waypoints, recorder.reach_goal):
        fig.add_trace(reach_trace, row=1, col=1)

    if reference is not None and len(reference) > 0:
        fig.add_trace(_trail_trace(reference, color="darkorange", name=reference_name,
                                   dash="dash", width=3, marker_size=2), row=1, col=1)

    for trace in _latency_traces(recorder.latency_events, R_r2w, t_r2w):
        fig.add_trace(trace, row=1, col=1)

    for trace in _floor_lift_legend(chunk_events):
        fig.add_trace(trace, row=1, col=1)

    fig.write_html(path, include_plotlyjs="cdn")


def save_policy_pcd_npz(
    events: list[dict],
    path: str,
    center_on_eef: bool = False,
    fps: float = 20.0,
) -> None:
    """Save per-inference network-input clouds for offline comparison plotting.

    Companion to plot_policy_pcd.py, which overlays any number of these dumps
    (e.g. real vs sim rollouts) in one animated HTML.

    Args:
        events:        recorder.policy_pcd_events — list of {"step", "pcd"}.
        path:          output .npz path.
        center_on_eef: whether the clouds are EE-centered (from the checkpoint).
        fps:           control-loop fps, stored for animation timing.
    """
    if not events:
        return
    np.savez_compressed(
        path,
        pcds=np.stack([ev["pcd"][:, :3] for ev in events]).astype(np.float32),
        steps=np.array([ev["step"] for ev in events], dtype=np.int64),
        center_on_eef=np.bool_(center_on_eef),
        fps=np.float64(fps),
    )


_SERIES_COLORS = ("dimgray", "crimson", "royalblue", "darkorange", "seagreen", "purple")


def save_policy_pcd_html(
    series: list[tuple[str, list[dict]]],
    path: str,
    title: str = "Network-input point cloud",
    frame_stride: int = 1,
    fps: float = 20.0,
) -> None:
    """Write an animated Plotly HTML overlaying network-input clouds per series.

    One frame per inference event. Each series (e.g. a real rollout and a sim
    rollout) gets a flat color; a series shorter than the longest one holds its
    last cloud for the remaining frames.

    Args:
        series:       list of (label, events) where events is a list of
                      {"step", "pcd"} dicts as recorded by record_policy_pcd.
        path:         output HTML path.
        title:        figure title.
        frame_stride: animate every Nth inference event.
        fps:          control-loop fps; sets frame duration via the chunk period.
    """
    stride = max(1, int(frame_stride))
    series = [(label, events[::stride]) for label, events in series if events]
    if not series:
        return
    n_frames = max(len(events) for _, events in series)
    # Slider labels come from the longest series' step indices.
    label_events = max(series, key=lambda s: len(s[1]))[1]

    # Shared cubic axis range across all frames so the animation doesn't rescale.
    all_pts = np.concatenate(
        [ev["pcd"][:, :3] for _, events in series for ev in events], axis=0
    )
    lo = all_pts.min(axis=0)
    hi = all_pts.max(axis=0)
    center = (lo + hi) / 2.0
    half = max(float((hi - lo).max()) / 2.0, 0.05) * 1.05
    x_range = [float(center[0] - half), float(center[0] + half)]
    y_range = [float(center[1] - half), float(center[1] + half)]
    z_range = [float(center[2] - half), float(center[2] + half)]

    def _series_trace(s_idx: int, label: str, pts: np.ndarray) -> go.Scatter3d:
        return go.Scatter3d(
            x=pts[:, 0], y=pts[:, 1], z=pts[:, 2],
            mode="markers",
            marker=dict(size=4, color=_SERIES_COLORS[s_idx % len(_SERIES_COLORS)], opacity=0.55),
            name=label,
        )

    def _frame_data(i: int) -> list[go.Scatter3d]:
        # Hold the last cloud when a series has fewer events than the longest.
        return [
            _series_trace(s, label, events[min(i, len(events) - 1)]["pcd"])
            for s, (label, events) in enumerate(series)
        ]

    # Traces 0..M-1: animated clouds. Trace M: static origin marker — the EE
    # position for center_on_eef checkpoints, the world origin otherwise.
    fig = go.Figure(
        data=[
            *_frame_data(0),
            go.Scatter3d(
                x=[0.0], y=[0.0], z=[0.0], mode="markers",
                marker=dict(size=8, color="gold", symbol="diamond"),
                name="origin / EE",
            ),
        ],
        frames=[
            go.Frame(data=_frame_data(i), traces=list(range(len(series))), name=str(i))
            for i in range(n_frames)
        ],
    )

    # Real time between inference events (one chunk = _CHUNK_EXEC steps).
    frame_duration_ms = int(1000.0 * 5 * frame_stride / max(fps, 1e-6))
    fig.update_layout(
        title=title,
        scene=dict(
            xaxis=dict(range=x_range, autorange=False, title="x (m)"),
            yaxis=dict(range=y_range, autorange=False, title="y (m)"),
            zaxis=dict(range=z_range, autorange=False, title="z (m)"),
            aspectmode="cube",
        ),
        updatemenus=[dict(
            type="buttons",
            showactive=False,
            x=0.0, y=0.0, xanchor="left", yanchor="top",
            buttons=[
                dict(
                    label="Play",
                    method="animate",
                    args=[None, dict(
                        frame=dict(duration=frame_duration_ms, redraw=True),
                        fromcurrent=True,
                        transition=dict(duration=0),
                    )],
                ),
                dict(
                    label="Pause",
                    method="animate",
                    args=[[None], dict(
                        frame=dict(duration=0, redraw=False),
                        mode="immediate",
                    )],
                ),
            ],
        )],
        sliders=[dict(
            active=0,
            currentvalue=dict(prefix="step: "),
            pad=dict(t=40),
            steps=[dict(
                method="animate",
                args=[[str(i)], dict(
                    mode="immediate",
                    frame=dict(duration=0, redraw=True),
                    transition=dict(duration=0),
                )],
                label=str(label_events[min(i, len(label_events) - 1)]["step"]),
            ) for i in range(n_frames)],
        )],
    )

    fig.write_html(path, include_plotlyjs="cdn")