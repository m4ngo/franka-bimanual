"""Per-step recorder of a residual or base rollout, and its episode files.

`EpisodeRecorder` collects what the rollout loops record each control step and
each inference; `save_episode_files` writes an episode into the run's
`episodes.hdf5` (through multi-fast's `episode_hdf5`) and the companion
`episodes_extra.hdf5` (viz.episode_files), in that order, as the S2 spec has it.
Moved here from residual_viz.py, which stays until the old scripts are deleted.

numpy and scipy at import; h5py and episode_hdf5 are imported inside the functions.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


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
        self.gripper: list[float] = []                # commanded, [0, 1]
        self.gripper_measured: list[float] = []       # observed, [0, 1]; NaN when not given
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
        gripper_measured: float | None = None,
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
            gripper_measured:  Observed gripper position in [0, 1], when the
                               caller has it; the companion's `gripper` falls
                               back to the commanded value without it.
        """
        self.joint_angles.append(np.asarray(q, dtype=np.float64).copy())
        self.actual_ee_pos.append(np.asarray(actual_ee_pos[:3], dtype=np.float32).copy())
        self.base_desired_pos.append(np.asarray(base_desired_pos[:3], dtype=np.float32).copy())
        self.total_desired_pos.append(np.asarray(total_desired_pos[:3], dtype=np.float32).copy())
        self.kp.append(float(kp))
        self.kd.append(float(kd))
        self.gripper.append(float(gripper))
        self.gripper_measured.append(np.nan if gripper_measured is None else float(gripper_measured))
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

    def companion_fields(self, n: int | None = None) -> dict:
        """The episodes_extra.hdf5 fields for the first `n` rows (default all):
        `gripper`, `gripper_goal`, and the chunk forecasts `chunk_base` /
        `chunk_total` (n, H, 3), NaN on rows where no chunk was inferred.

        A forecast is each chunk's positions after its anchor, written on the
        row where it was inferred. Chunks of unequal length are padded with NaN.
        """
        n = len(self) if n is None else min(int(n), len(self))
        out: dict = {}
        if n == 0:
            return out
        goal = np.asarray(self.gripper[:n], dtype=np.float32)
        measured = np.asarray(self.gripper_measured[:n], dtype=np.float32)
        out["gripper_goal"] = goal
        out["gripper"] = np.where(np.isnan(measured), goal, measured).astype(np.float32)  # per row
        events = [e for e in self.chunk_events if e["step"] < n]
        if events:
            horizon = max(len(e["base_traj"]) - 1 for e in events)
            for key, field in (("base_traj", "chunk_base"), ("total_traj", "chunk_total")):
                arr = np.full((n, horizon, 3), np.nan, dtype=np.float32)
                for e in events:
                    fc_ = e[key][1:, :3]
                    arr[e["step"], :len(fc_)] = fc_
                out[field] = arr
        return out


def propagate_pose_traj(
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


class PostPeriodRows:
    """One episode's rows for episodes.hdf5, `obs_timing = post_period`.

    A loop reads its state at the top of a step and sends that step's goal after
    it, so a row's state is the NEXT read: `sent()` holds a step's goal and
    action, and the following `observed()` (or a final read after the loop)
    completes it with the state the arm reached one period later. `qpos` and
    `qvel` come from that same read, so a row is one instant. The first read
    only seeds `init_qpos`, `ee_pos0`, `ee_quat0` and `qvel0`. A step whose
    completing read never came (the loop died) is dropped.

    Poses are base frame, quaternions xyzw. `observed` takes one arm's
    kinematic snapshot `(q, dq, jacobian, ee_pos, ee_quat_xyzw, twist)`.
    The row layout and attrs are those of lerobot_robot_bimanual_franka's
    reach_record.EpisodeRecorder, imported when the first read arrives.
    """

    def __init__(self, episode: int, arm: str, policy_action_format: str, extra: dict | None = None) -> None:
        self.episode, self.arm, self.format, self.extra = int(episode), arm, policy_action_format, extra or {}
        self.rec = None
        self.pending: dict | None = None
        self._warned = False

    def _warn_once(self, why: str) -> None:
        if not self._warned:
            self._warned = True
            print(f"warning: episode {self.episode}: a step was dropped from episodes.hdf5 ({why}); "
                  f"further drops this episode are not reported")

    def observed(self, snap) -> None:
        q, dq, pos, quat = (np.asarray(snap[i], dtype=np.float64) for i in (0, 1, 3, 4))
        if self.rec is None:
            from lerobot_robot_bimanual_franka.reach_record import EpisodeRecorder as RowRecorder

            self.rec = RowRecorder(self.arm, seed=None, source="arm", policy_action_format=self.format)
            self.rec.begin(self.episode, q, quat, extra={"control_mode": "EE_DELTA", **self.extra},
                           ee_pos0=pos, qvel0=dq)
        elif self.pending is not None:
            p, self.pending = self.pending, None
            self.rec.record(p["seen_pos"], pos, quat, q, p["goal"][0], p["goal"][1],
                            p["anchor_pos"], p["policy_action"], gain_action=p["gain_action"], qvel=dq)

    def sent(self, seen_pos, anchor_pos, goal, policy_action, gain_action) -> None:
        """The step just dispatched. `goal` is the (pos, quat) the controller put on the wire
        (`_last_osc_goal`), `seen_pos` the pose the policy acted on, `anchor_pos` the pose the
        goal was composed on, `gain_action` the normalised [kp, kd] sent."""
        if self.rec is None:
            return
        if goal is None:
            self._warn_once("the controller reported no dispatched goal")
            return
        if self.pending is not None:
            self._warn_once("a step was sent before the previous one's completing read")
        self.pending = {
            "seen_pos": seen_pos, "anchor_pos": anchor_pos, "goal": goal,
            "policy_action": np.asarray(policy_action, dtype=np.float64),
            "gain_action": np.clip(np.asarray(gain_action, dtype=np.float64), -1.0, 1.0),
        }

    def episode_record(self, steps: int, success: bool | None) -> tuple | None:
        """(name, arrays, attrs, curve), or None when no row was completed."""
        if self.rec is None or not self.rec.eef_pos:
            return None
        return self.rec.finish(steps, success=success)


def write_companion(run_dir, name: str, recorder: "EpisodeRecorder", n: int,
                    video: str | None = None, warn=print) -> str | None:
    """The recorder's gripper and forecast fields for an episode of `n` main-file rows,
    into episodes_extra.hdf5; None (with a warning when rows disagree) if nothing is written."""
    from viz.episode_files import write_companion_episode

    fields = recorder.companion_fields(n)
    if not fields:
        return None
    if len(fields["gripper"]) != n:
        warn(f"episode {name}: recorder has {len(recorder)} rows, the episode {n}; "
             f"writing it without the companion")
        return None
    return str(write_companion_episode(run_dir, name, fields, video=video))


def save_episode_files(run_dir, episode, root_attrs: dict | None = None,
                       producer: str | None = None, recorder: "EpisodeRecorder | None" = None,
                       video: str | None = None, warn=print) -> list[str]:
    """Upsert one episode into `<run_dir>/episodes.hdf5`, then its companion.

    `episode` is `(name, arrays, attrs, curve)` as the reach recorders emit it.
    The main file is written first and checked with `episode_hdf5.validate_episode`;
    a problem is raised, since a file the readers reject is worse than none.
    The companion carries the recorder's gripper and forecast fields, cut to the
    main file's row count, and is skipped when `recorder` has nothing for it.
    Returns the paths written.
    """
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5

    name, arrays, attrs = episode[0], episode[1], episode[2]
    curve = episode[3] if len(episode) > 3 else None
    problems = episode_hdf5.validate_episode(name, arrays, attrs, curve, legacy_ok=False)
    if problems:
        raise ValueError("episode does not conform to EPISODE_HDF5.md:\n  " + "\n  ".join(problems))
    run_dir = Path(run_dir)
    written = [str(episode_hdf5.upsert_episodes(
        run_dir / episode_hdf5.REAL_FILE, [episode], root_attrs=root_attrs, producer=producer))]
    if recorder is not None:
        path = write_companion(run_dir, name, recorder, int(attrs["num_samples"]), video=video, warn=warn)
        if path:
            written.append(path)
    return written


def render_pages(run_dir, episode: str | None = None, out_dir=None) -> list[str]:
    """viz.render_run_pages for a rollout writer: a missing plotly or a page that
    cannot be built prints a warning and returns [], never aborting the rollout."""
    try:
        import viz

        return [str(p) for p in viz.render_run_pages(run_dir, out_dir=out_dir, episode=episode)]
    except Exception as exc:
        print(f"WARNING: episode page not written ({type(exc).__name__}: {exc}); "
              f"run `python -m viz episode {run_dir}` to build it")
        return []
