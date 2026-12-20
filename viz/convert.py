"""Build `episodes.hdf5` (and the companion file) for a run that only has a LeRobot dataset.

The run folder holds `dataset/` (parquet: `observation.state` joints [+ gripper],
`action` rows `[x y z qx qy qz qw gripper kp kd]`), `manifest.json`, and optionally
`episodes.jsonl`, `force_profiles.npz` and `chunks.npz`. Reading follows
`viz/rollout_viz.py` `render_run`. See PLAN.md S2 "Converter".

    EE_POS      action = the row's absolute pose; eef_goal_* sliced from the same array.
    EE_DELTA    action = the row's 7 delta columns (`metric_quat`); eef_goal_* is the row's
                FK pose plus the delta, flagged `goal_reconstructed = 1`.

The EE pose is the FK `O_T_EE` of `observation.state[:, :7]` (rows are `pre_action`).

numpy and scipy at import; pandas, h5py and multi-fast only inside the functions.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from viz import geometry
from viz.chunklog import read_chunks
from viz.episode_files import EXTRA_FILE, MAIN_FILE, write_companion_episode

FORCE_FILE = "force_profiles.npz"
_POSE_KEYS = ("x", "y", "z", "qx", "qy", "qz", "qw")


class ConvertError(Exception):
    """The run cannot be converted; the message says why."""


def delta_rotvec(dquat_xyzw) -> np.ndarray:
    """Delta quaternion (xyzw) -> axis-angle; all-zero means no rotation.

    Ported from `ee_goals.delta_rotvec` (ee_goals.py:25-31), which cannot be imported
    here: its package imports lerobot.
    """
    dquat = np.asarray(dquat_xyzw, dtype=np.float64)
    norm = float(np.linalg.norm(dquat))
    if norm < 1e-9:
        return np.zeros(3)
    return Rotation.from_quat(dquat / norm).as_rotvec()


def reconstruct_delta_goals(ee_pos, ee_quat, delta_pos, delta_quat) -> tuple:
    """(goal_pos (T, 3), goal_quat (T, 4) xyzw) for one episode of EE_DELTA rows.

    Position: ee_pos + delta, rebuilt from each row's own pose (`OSCGoalBuilder.from_delta`,
    ee_goals.py:92). Orientation: `Rotation.from_rotvec(drot) * Rotation.from_quat(ee_quat)`
    (ee_goals.py:91), latched as the builder latches `goal_ori`: rewritten only when the
    row's rotation delta is nonzero, else the previous goal orientation is held. No clip,
    no fudge.
    """
    ee_pos = np.asarray(ee_pos, dtype=np.float64)
    ee_quat = np.asarray(ee_quat, dtype=np.float64)
    goal_pos = ee_pos + np.asarray(delta_pos, dtype=np.float64)
    goal_quat = np.empty((len(ee_pos), 4))
    held = None
    for i in range(len(ee_pos)):
        drot = delta_rotvec(delta_quat[i])
        if held is None or np.any(drot):
            held = Rotation.from_rotvec(drot) * Rotation.from_quat(ee_quat[i])
        goal_quat[i] = held.as_quat()
    return goal_pos, goal_quat


def _central_difference(q: np.ndarray, fps: float) -> np.ndarray:
    if len(q) < 2:
        return np.zeros_like(q)
    return np.gradient(q, 1.0 / fps, axis=0)


def _read_jsonl(path: Path) -> list:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _chunk_fields(chunks: dict, run_episode: int, T: int) -> dict:
    """Companion fields from chunks.npz: chunk_index (T,) is the latest plan that arrived at
    or before each row (-1 before the first); chunk_base / chunk_total (T, H, 3) hold the
    plan's positions on the row it arrived at and NaN elsewhere. SAIL and B-Spline have no
    residual, so base and total are the same plan."""
    steps = chunks.get(f"chunk_step_{run_episode:03d}")
    poses = chunks.get(f"chunk_pose_{run_episode:03d}")
    if steps is None or poses is None or not len(steps):
        return {}
    arrive = np.clip(np.asarray(steps, dtype=np.int64), 0, T - 1)
    index = np.full(T, -1, dtype=np.int64)
    forecast = np.full((T, poses.shape[1], 3), np.nan, dtype=np.float32)
    for k, row in enumerate(arrive):
        index[row:] = k
        forecast[row] = poses[k, :, :3]
    return {"chunk_index": index, "chunk_base": forecast, "chunk_total": forecast}


def convert_run(run_dir, force: bool = False, warn=print) -> list:
    """Write `<run>/episodes.hdf5` and `episodes_extra.hdf5`; the episode names written."""
    import pandas as pd

    import runs
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5

    run_dir = Path(run_dir)
    main_path = run_dir / MAIN_FILE
    if main_path.exists() and not force:
        raise ConvertError(f"{main_path} already exists; pass --force to rebuild it")
    files = sorted((run_dir / "dataset" / "data").glob("*/*.parquet"))
    if not files:
        raise ConvertError(f"{run_dir} has no dataset/data/*/*.parquet to convert")
    if not (run_dir / "manifest.json").is_file():
        raise ConvertError(f"{run_dir} has no manifest.json (the control mode comes from it)")
    manifest = runs.read_manifest(run_dir / "manifest.json")
    control_mode = (manifest.get("policy") or {}).get("control_mode")
    if control_mode is None:
        raise ConvertError("manifest.json has no policy.control_mode")
    env = manifest.get("environment") or {}
    info = json.loads((run_dir / "dataset" / "meta" / "info.json").read_text())
    fps = float(info["fps"])
    prefix = env.get("key_prefix")
    names = [str(n) for n in np.ravel(info["features"]["action"]["names"])]
    if prefix:
        names = [n.removeprefix(f"{prefix}_") for n in names]
    col = {n: i for i, n in enumerate(names)}
    missing = [k for k in _POSE_KEYS if k not in col]
    if missing:
        raise ConvertError(f"action names lack {missing}: {names}")
    is_pos = control_mode == "EE_POS"

    by_dataset_index = {}
    for e in _read_jsonl(run_dir / "episodes.jsonl"):
        by_dataset_index[int(e.get("dataset_episode_index", e["episode"]))] = e
    force_path = run_dir / FORCE_FILE
    force = dict(np.load(force_path)) if force_path.is_file() else {}
    chunks = read_chunks(run_dir)

    df = pd.concat(pd.read_parquet(f) for f in files)
    episodes, companions = [], []
    for ds_idx, rows in df.groupby("episode_index"):
        if "frame_index" in rows:
            rows = rows.sort_values("frame_index", kind="stable")
        record = by_dataset_index.get(int(ds_idx))
        run_ep = int(record["episode"]) if record else int(ds_idx)
        name = f"episode_{run_ep:03d}"
        state = np.stack(rows["observation.state"].to_numpy()).astype(np.float64)
        act = np.stack(rows["action"].to_numpy()).astype(np.float32)
        q = state[:, :7]
        T = len(q)
        chain = [geometry.franka_fk_chain(qi)[7] for qi in q]
        ee_pos = np.array([c[:3, 3] for c in chain])
        ee_quat = np.array([Rotation.from_matrix(c[:3, :3]).as_quat() for c in chain])
        pose_cols = [col[k] for k in _POSE_KEYS]
        policy_row = act[:, pose_cols]
        attrs = {"episode": run_ep, "num_samples": T, "fps": fps, "frame": "base",
                 "quat_order": "xyzw", "ee_convention": "O_T_EE", "init_qpos": q[0].astype(np.float32),
                 "source": "dataset", "obs_timing": "pre_action", "control_mode": control_mode,
                 "qvel_source": "central_difference", "action_space": control_mode}
        if env.get("physical_arm"):
            attrs["arm"] = env["physical_arm"]
        if is_pos:
            attrs["action_format"] = "absolute_pose_quat"
            attrs["action_space"] = "EE_POS"
            action = policy_row
            goal_pos, goal_quat = action[:, :3], action[:, 3:7]
        else:
            attrs["action_format"] = "metric_quat"
            attrs["action_space"] = "EE_DELTA"
            action = policy_row
            goal_pos, goal_quat = reconstruct_delta_goals(
                ee_pos, ee_quat, action[:, :3], action[:, 3:7])
            attrs["goal_reconstructed"] = 1
        if record is not None:
            attrs["success"] = bool(record["success"] if "success" in record
                                    else record.get("verdict") == "success")
        arrays = {
            "action": action, "qpos": q.astype(np.float32),
            "qvel": _central_difference(q, fps).astype(np.float32),
            "eef_pos": ee_pos.astype(np.float32), "eef_quat": ee_quat.astype(np.float32),
            "eef_goal_pos": np.ascontiguousarray(goal_pos, dtype=np.float32),
            "eef_goal_quat": np.ascontiguousarray(goal_quat, dtype=np.float32),
        }
        if "kp" in col and "kd" in col:
            arrays["kp"] = np.repeat(act[:, [col["kp"]]], 6, axis=1)
            arrays["kd"] = np.repeat(act[:, [col["kd"]]], 6, axis=1)
        for key, src in (("ee_force", f"ee_force_{run_ep:03d}"), ("ee_torque", f"ee_torque_{run_ep:03d}")):
            if src in force:
                if len(force[src]) == T:
                    arrays[key] = force[src].astype(np.float32)
                else:
                    warn(f"{name}: {src} has {len(force[src])} rows, the episode has {T}; left out")
        episodes.append((name, arrays, attrs))

        extra = {}
        if state.shape[1] > 7:
            extra["gripper"] = state[:, 7]
        if "gripper" in col:
            extra["gripper_goal"] = act[:, col["gripper"]]
        extra.update(_chunk_fields(chunks, run_ep, T))
        companions.append((name, extra))

    if not episodes:
        raise ConvertError(f"{run_dir}: the dataset has no rows")
    episodes.sort(key=lambda e: e[0])
    episode_hdf5.write_episodes(main_path, episodes, producer="viz convert")
    problems = episode_hdf5.validate(main_path, legacy_ok=False)
    if problems:
        raise ConvertError("converted file fails validation:\n  " + "\n  ".join(problems))
    extra_path = run_dir / EXTRA_FILE
    if extra_path.exists():
        extra_path.unlink()
    for name, extra in companions:
        if extra:
            write_companion_episode(run_dir, name, extra)
    return [e[0] for e in episodes]
