"""Data side of the episode page: read a run folder, put one episode in the WORLD frame.

An episode here is `{"name", "arrays", "attrs", "curve"}` straight from the file, attrs with
the legacy frame defaults filled in. `episode_arrays` / `sim_arrays` map it into the world
frame (z = 0 floor) through `viz.geometry`; `compute_reach_errors` is the sim-vs-real
summary written to `errors.json`, moved unchanged in value from the old per-run script.

numpy and scipy at import; h5py, franka_config and the multi-fast reader are imported
inside the functions that need them.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from viz import episode_files, geometry

JSONL = "episodes.jsonl"
FORCES = "force_profiles.npz"


def warn(msg: str) -> None:
    print(f"warning: {msg}", file=sys.stderr)


# ------------------------------------------------------------------ run folder

@dataclass
class Run:
    path: Path
    manifest: dict = field(default_factory=dict)
    episodes: list = field(default_factory=list)      # [{"name", "arrays", "attrs", "curve"}]
    sims: dict = field(default_factory=dict)          # name -> episode dict, from sim_replay.hdf5
    companion: dict = field(default_factory=dict)
    jsonl: dict = field(default_factory=dict)         # run episode number -> episodes.jsonl row
    forces: dict = field(default_factory=dict)        # force_profiles.npz arrays
    sim_root_attrs: dict = field(default_factory=dict)


def episode_number(name: str, attrs: dict | None = None) -> int | None:
    """The run's episode number: the `episode` attr, else the digits ending the name."""
    if attrs and attrs.get("episode") is not None:
        try:
            return int(attrs["episode"])
        except (TypeError, ValueError):
            pass
    m = re.search(r"(\d+)$", str(name))
    return int(m.group(1)) if m else None


def read_manifest(run_dir) -> dict:
    """The run's manifest, or {} when it has none or cannot be read."""
    import runs

    try:
        return runs.read_manifest(run_dir)
    except (OSError, ValueError):
        return {}


def read_jsonl(run_dir) -> dict:
    path = Path(run_dir) / JSONL
    out = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("episode") is not None:
                out[int(row["episode"])] = row
    return out


def read_forces(run_dir) -> dict:
    path = Path(run_dir) / FORCES
    return dict(np.load(path)) if path.is_file() else {}


def _as_episode(row) -> dict:
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5

    name, arrays, attrs, curve = row
    return {"name": name, "arrays": arrays, "attrs": episode_hdf5.with_defaults(attrs),
            "curve": curve}


def load_sims(run_dir, sim=None) -> tuple[dict, dict]:
    """({episode name: sim episode}, root attrs) from `<run_dir>/sim_replay.hdf5`; ({}, {})
    without it. `sim` names another sim file, or the folder holding one; it must exist. Refuses a file whose frame is not the sim's: a silently wrong frame renders
    as a plausible-looking divergence."""
    path = Path(run_dir if sim is None else sim).expanduser()
    if sim is None or path.is_dir():
        path = path / episode_files.SIM_FILE
    if not path.is_file():
        if sim is not None:
            raise FileNotFoundError(f"no sim replay at {path}")
        return {}, {}
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5

    out = {}
    for row in episode_hdf5.read_episodes(path):
        ep = _as_episode(row)
        at = ep["attrs"]
        if at.get("frame") != "base_sim" or at.get("ee_convention") != "robosuite_grip_site":
            raise ValueError(f"{path}:{ep['name']} frame/ee_convention is {at.get('frame')!r}/"
                             f"{at.get('ee_convention')!r}, not a sim replay")
        out[ep["name"]] = ep
    return out, episode_hdf5.read_root_attrs(path)


def load_run(run_dir, sim=None) -> Run:
    run_dir = episode_files.find_main_dir(run_dir)
    run = Run(path=run_dir, manifest=read_manifest(run_dir) if (run_dir / "manifest.json").is_file() else {},
              jsonl=read_jsonl(run_dir), forces=read_forces(run_dir))
    if episode_files.has_per_step_data(run_dir):
        run.episodes = [_as_episode(r) for r in episode_files.load_episodes(run_dir, "main")]
        run.sims, run.sim_root_attrs = load_sims(run_dir, sim)
        run.companion = episode_files.read_companion(run_dir)
    return run


def resolve_arm(attrs: dict, manifest: dict) -> str:
    """The arm an episode drove: its `arm` attr, else the manifest's physical arm, else
    (a sim record) the arm the sim replay mirrors, else left."""
    if attrs.get("arm"):
        return str(attrs["arm"])
    env = manifest.get("environment") or {}
    if env.get("physical_arm"):
        return str(env["physical_arm"])
    if attrs.get("frame") == "base_sim":
        return geometry.default_sim_arm()
    return "left"


# ------------------------------------------------------------- real episode arrays

def reach_geometry():
    """`real_reach_geometry`. The robot package's __init__ imports lerobot, which a
    plotting machine may lack, so on ImportError the submodule is loaded through a bare
    package shell (the module itself needs only numpy, scipy and franka_config)."""
    try:
        from lerobot_robot_bimanual_franka import real_reach_geometry
        return real_reach_geometry
    except ImportError:
        import importlib
        import types

        name = "lerobot_robot_bimanual_franka"
        for mod in [m for m in sys.modules if m == name or m.startswith(name + ".")]:
            del sys.modules[mod]
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(Path(geometry._FK_FILE).parent)]
        sys.modules[name] = pkg
        return importlib.import_module(f"{name}.real_reach_geometry")


def _col(arr: dict, key: str, shape: tuple) -> np.ndarray:
    v = arr.get(key)
    return (np.zeros((0,) + shape[1:]) if v is None or len(v) == 0
            else np.asarray(v, dtype=np.float64).reshape(shape))


def _world(points: np.ndarray, arm: str) -> np.ndarray:
    return geometry.to_world_real(points, arm) if len(points) else points


def _world_quat(quats: np.ndarray, arm: str) -> np.ndarray:
    return geometry.quat_to_world_real(quats, arm) if len(quats) else np.zeros((0, 4))


def episode_arrays(ep: dict, arm: str, companion: dict | None = None,
                   forces: dict | None = None) -> dict:
    """One real episode's arrays, mapped from the file's base frame to WORLD, with row t
    of every series meaning the same step.

    Rows are aligned per `obs_timing` as the old per-run script did: a `post_period` file's
    row t is the state after action t; any other file's row t is the state BEFORE action t,
    so measurements shift left one row (the last goal, with no measured response, drops).
    A start pose, when the file has one, becomes row 0 and everything else is held there.
    `companion` is the joined `episodes_extra.hdf5` entry (or None); `forces` the
    force_profiles.npz arrays, used when the file has no `ee_force` of its own.
    """
    arr, at, curve = ep["arrays"], ep["attrs"], ep.get("curve")
    n = int(at.get("num_samples", len(arr["eef_pos"])))

    if curve is not None:
        goal = _world(np.asarray(curve["goal"], dtype=np.float64).reshape(1, 3), arm)[0]
        wp = _world(np.asarray(curve["waypoints"], dtype=np.float64).reshape(-1, 3), arm)
        vel = np.asarray(curve["velocity_scales"], dtype=np.float64).reshape(-1)
    else:
        goal, wp, vel = None, np.zeros((0, 3)), np.zeros(0)
    trace = _col(arr, "eef_pos", (-1, 3))
    cmd = _col(arr, "eef_goal_pos", (-1, 3))
    quat = _col(arr, "eef_quat", (-1, 4))
    gquat = _col(arr, "eef_goal_quat", (-1, 4))
    out = {
        "goal": goal, "waypoints": wp, "velocity_scales": vel,
        "trace": _world(trace, arm), "commanded": _world(cmd, arm),
        "ee_quat": _world_quat(quat, arm), "commanded_quat": _world_quat(gquat, arm),
        "qpos": _col(arr, "qpos", (-1, 7)),
        "cursor_trace": _col(arr, "cursor", (-1,)),
        "stale_anchor_m": _col(arr, "anchor_gap_m", (-1,)),
        "gain_action": _col(arr, "gain_action", (-1, 2)),
        "kp": _col(arr, "kp", (-1, 6)), "kd": _col(arr, "kd", (-1, 6)),
        "timing_shifted": False,
    }
    shifted = bool(n and at.get("obs_timing") != "post_period")
    state_keys = ("trace", "ee_quat", "qpos", "cursor_trace", "stale_anchor_m")
    goal_keys = ("commanded", "commanded_quat", "gain_action", "kp", "kd")
    if shifted:
        if len(quat):
            out["start"] = {"pos": out["trace"][0], "quat": out["ee_quat"][0],
                            "qpos": out["qpos"][0]}
        for k in state_keys:
            out[k] = out[k][1:]
        for k in goal_keys:
            out[k] = out[k][:-1]
        out["timing_shifted"] = True
    pos0 = at.get("ee_pos0")
    if pos0 is None and curve is not None:
        pos0 = curve["waypoints"][0]          # a reach curve starts at the reset EE
    if pos0 is not None and n and "start" not in out:
        quat0 = at.get("ee_quat0")
        if quat0 is None and len(gquat):
            quat0 = gquat[0]                  # zero rotation delta: the latched reset orientation
        if quat0 is not None and at.get("init_qpos") is not None:
            out["start"] = {
                "pos": _world(np.asarray(pos0, dtype=np.float64).reshape(1, 3), arm)[0],
                "quat": _world_quat(np.asarray(quat0, dtype=np.float64).reshape(1, 4), arm)[0],
                "qpos": np.asarray(at["init_qpos"], dtype=np.float64)}
    out["has_start"] = out.get("start") is not None and len(out["trace"]) > 0
    out["shifted"] = shifted
    out["n"] = n
    out["fps"] = float(at.get("fps") or 0.0)
    _add_companion(out, ep, arm, companion, forces, shifted)
    return out


def hold_start(series: np.ndarray, start_row=None):
    """`series` with a row prepended: `start_row`, or its own first row (a hold)."""
    if len(series) == 0:
        return series
    row = series[:1] if start_row is None else np.asarray(start_row)[None]
    return np.concatenate([row, series], axis=0)


def apply_start(d: dict, s: dict | None) -> tuple[dict, dict | None, bool]:
    """Prepend the shared start pose as row 0 on both sides, or on neither (index
    alignment between real and sim is never disturbed). Returns (d, s, drew_start)."""
    drew = bool(d.get("has_start") and (s is None or s.get("start") is not None))
    if not drew:
        return d, s, False
    d = dict(d)
    st = d["start"]
    d["trace"] = np.vstack([st["pos"][None], d["trace"]])
    if len(d["ee_quat"]):
        d["ee_quat"] = np.vstack([st["quat"][None], d["ee_quat"]])
    if len(d["qpos"]):
        d["qpos"] = np.vstack([st["qpos"][None], d["qpos"]])
    d["commanded"] = hold_start(d["commanded"], st["pos"])      # no goal yet: hold
    for k in ("commanded_quat", "gain_action", "kp", "kd"):
        d[k] = hold_start(d[k])
    d["cursor_trace"] = (np.concatenate([[0.0], d["cursor_trace"]])
                         if len(d["cursor_trace"]) else d["cursor_trace"])
    if len(d["stale_anchor_m"]):
        d["stale_anchor_m"] = hold_start(d["stale_anchor_m"])
    if len(d["force"]) and not len(d["force_t"]):      # a force on the episode's own rows
        d["force"] = hold_start(d["force"])
    for k in ("gripper", "gripper_goal", "chunk_base", "chunk_total", "chunk_index"):
        if len(d.get(k, ())):
            d[k] = hold_start(d[k])
    if s is not None:
        ss = s["start"]
        s = dict(s)
        s["trace"] = np.vstack([ss["pos"][None], s["trace"]])
        for k, row in (("ee_quat", ss["quat"]), ("qpos", ss["qpos"])):
            s[k] = np.vstack([row[None], s[k]]) if len(s[k]) else s[k]
        s["commanded"] = hold_start(s["commanded"], ss["pos"])
        s["commanded_quat"] = hold_start(s["commanded_quat"])
        s["cursor_trace"] = (np.concatenate([[0.0], s["cursor_trace"]])
                             if len(s["cursor_trace"]) else s["cursor_trace"])
        for k in ("gain_action", "kp", "kd"):
            s[k] = hold_start(s[k])
    return d, s, True


def _add_companion(out: dict, ep: dict, arm: str, companion: dict | None,
                   forces: dict | None, shifted: bool) -> None:
    """Gripper, forecasts and force, shifted the way the series they belong to were.
    State-like series (gripper, force) follow the measurements, command-like ones (gripper
    goal, forecasts, chunk index) follow the goals."""
    arr = ep["arrays"]
    n = out["n"]

    def shift(v, state: bool):
        v = np.asarray(v)
        if not shifted:
            return v
        return v[1:] if state else v[:-1]

    comp = companion or {}
    for key, state in (("gripper", True), ("gripper_goal", False), ("chunk_index", False)):
        out[key] = shift(comp[key], state) if key in comp else np.zeros(0)
    for key in ("chunk_base", "chunk_total"):
        if key in comp:
            v = shift(comp[key], False).astype(np.float64)
            out[key] = (geometry.to_world_real(v, arm) if v.size else v)
        else:
            out[key] = np.zeros((0, 0, 3))
    out["video"] = comp.get("video")

    out["force"], out["force_t"] = np.zeros((0, 3)), np.zeros(0)
    if "ee_force" in arr and len(arr["ee_force"]) == n:
        out["force"] = shift(np.asarray(arr["ee_force"], dtype=np.float64), True)
    elif forces:
        num = episode_number(ep["name"], ep["attrs"])
        v = None if num is None else forces.get(f"ee_force_{num:03d}")
        if v is not None and len(v):
            v = np.asarray(v, dtype=np.float64).reshape(-1, 3)
            t = forces.get(f"time_{num:03d}")
            if t is not None and len(t) == len(v):
                out["force_t"] = np.asarray(t, dtype=np.float64)
            else:
                rate = float(forces["control_freq"]) if "control_freq" in forces else (out["fps"] or 20.0)
                out["force_t"] = np.arange(len(v)) / rate
            out["force"] = v
    # a state-like force that came from the file shares the episode's time axis (set later)


def sim_arrays(sim: dict, arm: str) -> dict:
    """Sim base-frame grip-site arrays -> WORLD, in the robot's O_T_EE convention.

    Two maps, both in the sanctioned direction: the grip-site -> O_T_EE offset the sim
    replay measured and recorded (a -90 deg tool-z rotation and 7 mm), then base -> world
    for the arm that ran. `robot_base_in_world` is never inverted.
    """
    sim_ee_to_robot_ee = reach_geometry().sim_ee_to_robot_ee
    arr, at = sim["arrays"], sim["attrs"]
    if at.get("site_in_otee_rotvec") is None:
        raise ValueError("sim episode has no site_in_otee attrs -- re-run replay_goals_in_sim.py")
    rv, sp = np.asarray(at["site_in_otee_rotvec"]), np.asarray(at["site_in_otee_pos"])
    pos = np.asarray(arr["eef_pos"], dtype=np.float64).reshape(-1, 3)
    quat = np.asarray(arr["eef_quat"], dtype=np.float64).reshape(-1, 4)
    gpos = np.asarray(arr["eef_goal_pos"], dtype=np.float64).reshape(-1, 3)
    gquat = np.asarray(arr["eef_goal_quat"], dtype=np.float64).reshape(-1, 4)
    conv = [sim_ee_to_robot_ee(p, q, rv, sp) for p, q in zip(pos, quat)]
    tcp = np.asarray([c[0] for c in conv], dtype=np.float64).reshape(-1, 3)
    ee = np.asarray([c[1] for c in conv], dtype=np.float64).reshape(-1, 4)
    gconv = [sim_ee_to_robot_ee(p, q, rv, sp) for p, q in zip(gpos, gquat)]
    gtcp = np.asarray([c[0] for c in gconv], dtype=np.float64).reshape(-1, 3)
    gee = np.asarray([c[1] for c in gconv], dtype=np.float64).reshape(-1, 4)
    start = None
    if at.get("ee_pos0") is not None and at.get("ee_quat0") is not None:
        p0, q0 = sim_ee_to_robot_ee(np.asarray(at["ee_pos0"]), np.asarray(at["ee_quat0"]), rv, sp)
        start = {"pos": _world(np.asarray(p0).reshape(1, 3), arm)[0],
                 "quat": _world_quat(np.asarray(q0).reshape(1, 4), arm)[0],
                 "qpos": np.asarray(at["init_qpos"], dtype=np.float64)}
    cursor = arr.get("cursor")
    return {
        "start": start,
        "gain_action": (np.asarray(arr["gain_action"], dtype=np.float64).reshape(-1, 2)
                        if "gain_action" in arr else np.zeros((0, 2))),
        "kp": np.asarray(arr["kp"], dtype=np.float64).reshape(-1, 6) if "kp" in arr else np.zeros((0, 6)),
        "kd": np.asarray(arr["kd"], dtype=np.float64).reshape(-1, 6) if "kd" in arr else np.zeros((0, 6)),
        "trace": _world(tcp, arm), "trace_base": tcp,
        "commanded": _world(gtcp, arm),
        "ee_quat": _world_quat(ee, arm), "commanded_quat": _world_quat(gee, arm),
        "qpos": np.asarray(arr["qpos"], dtype=np.float64).reshape(-1, 7),
        "cursor_trace": (np.asarray(cursor, dtype=np.float64).reshape(-1)
                         if cursor is not None else np.zeros(0)),
    }


# ----------------------------------------------------------------------- errors

def _stats(v) -> dict:
    v = np.asarray(v, dtype=np.float64).ravel()
    if v.size == 0:
        return {"mean": None, "max": None, "rms": None, "final": None}
    return {"mean": float(v.mean()), "max": float(np.abs(v).max()),
            "rms": float(np.sqrt((v ** 2).mean())), "final": float(v[-1])}


def compute_reach_errors(d: dict, s: dict, ep: dict, sim: dict) -> dict:
    """Sim-vs-real summary for one episode.

    Three families, because they answer different questions and only the third is
    drift-invariant:
      absolute      -- how far apart the two arms are; includes any start offset
      start_aligned -- the t=0 offset removed, so a homing residual is not read as a
                       tracking difference
      delta         -- step to step, invariant to accumulated drift; this is where a
                       friction/stiction signature shows up

    Deliberately NOT sysid's `compute_trajectory_errors`: that one subtracts a world-frame
    offset unconditionally and would shift an already-base-frame sim record.
    """
    n = min(len(d["trace"]), len(s["trace"]))
    real, simt = d["trace"][:n], s["trace"][:n]
    err = simt - real
    sa, ra = sim["attrs"], ep["attrs"]
    out = {
        "n_steps_real": int(len(d["trace"])), "n_steps_sim": int(len(s["trace"])),
        "n_steps_compared": int(n),
        "goal_transport_max_m": sa.get("goal_transport_max_m"),
        "start_qpos_max_err_rad": sa.get("start_qpos_max_err_rad"),
        "position_error_m": _stats(np.linalg.norm(err, axis=1)) if n else _stats([]),
        "position_error_axis_m": {ax: _stats(err[:, i]) for i, ax in enumerate("xyz")} if n else {},
    }
    if n:
        out["start_aligned"] = {
            "position_error_m": _stats(np.linalg.norm(err - err[0], axis=1))}
        out["delta_error"] = {"position_delta_error_m": _stats(
            np.linalg.norm(np.diff(simt, axis=0) - np.diff(real, axis=0), axis=1))}
        if len(d["ee_quat"]) >= n and len(s["ee_quat"]) >= n:
            rr = Rotation.from_quat(d["ee_quat"][:n])
            ss = Rotation.from_quat(s["ee_quat"][:n])
            out["rotation_error_rad"] = _stats((ss * rr.inv()).magnitude())
        if len(d["gain_action"]) >= n and np.any(d["gain_action"][:n] != d["gain_action"][0]):
            # Error by gain tercile: the number that says whether the two arms still
            # agree once the gain action moves (flat = yes).
            from sysid.multifast import add_to_path

            add_to_path()
            from utils.sysid.gains import gain_terciles

            joint_err = (np.sqrt(np.mean((s["qpos"][:n] - d["qpos"][:n]) ** 2, axis=1))
                         if len(d["qpos"]) >= n and len(s["qpos"]) >= n else None)
            out["by_gain"] = gain_terciles(d["gain_action"][:n], np.linalg.norm(err, axis=1), joint_err)
            out["sim_impedance_mode"] = sa.get("impedance_mode")
        cr = d["cursor_trace"][:n]
        cs = s["cursor_trace"][:n]
        if len(cr) == n and len(cs) == n:
            out["cursor_lag"] = _stats(cs - cr)
    if ep.get("curve") is None:
        out.pop("cursor_lag", None)
        return out
    out["task"] = {
        "real_success": bool(ra.get("success", False)),
        "sim_success": bool(sa.get("success", False)),
        "real_cursor": int(ra.get("cursor", 0)),
        "sim_cursor": int(sa.get("cursor", 0)),
        "curve_len": int(ra.get("curve_len", 0)),
    }
    return out


def write_errors_json(path, summaries: list) -> Path:
    """`errors.json`, the format the old per-run script wrote."""
    path = Path(path)
    path.write_text(json.dumps({"schema": "real_reach_errors/1", "alignment": "index",
                                "episodes": summaries}, indent=1))
    return path
