"""Sysid pages: error numbers, the aggregate page, and the sysid-only sections.

Moved from `viz/sysid_plot_common.py` (same code, same numbers): `compute_trajectory_errors`,
`save_errors_json`, `save_aggregate_html`, `ee_path_from_qpos`. New here: the sections the
episode page adds on sysid fit pages (PLAN S4): per-gain error before and after the fit,
sweep scores, and the top-candidates table, drawn from `sweep.json` (format in `load_sweep`).

Heavy imports (plotly) are inside the functions that use them.
"""

from __future__ import annotations

import html
import json
import os
from pathlib import Path

import franka_config as fc
import numpy as np
from scipy.spatial.transform import Rotation

from viz.geometry import franka_fk_chain

# Robot base pose in world (config/world.yaml). Subtracting the translation from a
# world-frame eef_pos recovers the robot base frame.
_PROFILE = "single_arm_franka"
BASE_IN_WORLD = fc.robot_base_in_world(
    fc.profile(_PROFILE).arms[fc.profile(_PROFILE).depth_center_arm]
)
WORLD_FRAME_OFFSET = BASE_IN_WORLD.translation


def resolve_world_frame_offset(ref: dict[str, np.ndarray]) -> np.ndarray:
    """Sim-world -> robot-base translation, measured from the reference itself.

    The sim's base sits at a different world position per suite/task/mount:
    -0.659 on the libero_goal set this constant was read off, but -0.560 on the
    probe sets and -0.600 on sim_rotation_only. Hardcoding it displaces every
    reference position by the difference -- 100 mm on the current probe data --
    which shows up as the reference EE path floating away from the reference
    skeleton, and lands in compute_trajectory_errors as well as the plot.

    eef_pos and qpos are recorded from the same sim step, so their difference is
    the base offset plus a fixed TCP discrepancy; the median over the trajectory
    is robust and exact for any mount.
    """
    qpos, eef = ref.get("qpos"), ref.get("eef_pos")
    if qpos is None or eef is None or len(qpos) == 0 or len(eef) == 0:
        return WORLD_FRAME_OFFSET
    n = min(len(qpos), len(eef))
    fk = np.array([franka_fk_chain(q)[7][:3, 3] for q in np.asarray(qpos)[:n]])
    return np.median(np.asarray(eef)[:n] - fk, axis=0)


# F_T_EE with the hand: the -45 deg z the DH chain's flange step omits.
_FLANGE_TO_EE = Rotation.from_euler("z", -45.0, degrees=True)


def ee_path_from_qpos(qpos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(T, 7) joint angles -> (position (T, 3), quaternion (T, 4) xyzw).

    The pose the robot itself reports for those joints — robot base frame, and
    the same convention as a recorded ``eef_pos``/``eef_quat`` (``O_T_EE``).
    Lets a reference that observes joints only supply the EE path and rotation
    series the comparison plots and ``compute_trajectory_errors`` need.
    """
    chains = np.array([franka_fk_chain(np.asarray(q, dtype=np.float64))[7]
                       for q in np.asarray(qpos)])
    if len(chains) == 0:
        return np.zeros((0, 3)), np.zeros((0, 4))
    pos = chains[:, :3, 3]
    quat = (Rotation.from_matrix(chains[:, :3, :3]) * _FLANGE_TO_EE).as_quat()
    return pos, quat


def _normalized_quats(quats_xyzw: np.ndarray) -> np.ndarray:
    q = np.asarray(quats_xyzw, dtype=np.float64)
    return q / np.linalg.norm(q, axis=1, keepdims=True).clip(1e-9)


def _relative_rotvec_series(quats_xyzw: np.ndarray, quat0_xyzw: np.ndarray | None = None) -> np.ndarray:
    """(T, 4) xyzw quats -> (T, 3) rotation-vectors relative to ``quat0_xyzw``
    (default: the first sample).

    rotvec(t) = as_rotvec(R0^-1 · R(t)) — the rotation accumulated since the
    start, expressed in the start frame. Start-relative series from sim and
    real are directly comparable as long as both trajectories begin at the
    same pose (both are homed to the reference qpos[0]).
    """
    q = _normalized_quats(quats_xyzw)
    q0 = q[0] if quat0_xyzw is None else _normalized_quats(np.asarray(quat0_xyzw)[None, :])[0]
    return (Rotation.from_quat(q0).inv() * Rotation.from_quat(q)).as_rotvec()


def _geodesic_angles(q1_xyzw: np.ndarray, q2_xyzw: np.ndarray) -> np.ndarray:
    """(T,) geodesic angle (rad) between two (T, 4) xyzw quaternion series.

    2·arccos(|q1·q2|) — robust to the quaternion double cover.
    """
    a = _normalized_quats(q1_xyzw)
    b = _normalized_quats(q2_xyzw)
    dot = np.clip(np.abs((a * b).sum(axis=1)), 0.0, 1.0)
    return 2.0 * np.arccos(dot)


def _stats(arr: np.ndarray) -> dict:
    """Shared by absolute and delta error blocks — mean/max/rms/final."""
    return {
        "mean":  float(arr.mean()),
        "max":   float(arr.max()),
        "rms":   float(np.sqrt((arr ** 2).mean())),
        "final": float(arr[-1]),
    }
 
 
def _delta_error_distribution(err: np.ndarray) -> dict:
    """Distribution summary for a 1D signed or unsigned error series.
 
    Used for delta errors specifically (as opposed to `_stats`, which is used
    for absolute/aligned errors and keeps a "final" value that isn't
    meaningful for a per-step delta series).
    """
    return {
        "mean":     float(err.mean()),          # signed: friction/offset bias
        "std":      float(err.std()),
        "rms":      float(np.sqrt((err ** 2).mean())),
        "max":      float(err.max()),
        "min":      float(err.min()),
        "p50":      float(np.percentile(err, 50)),
        "p95":      float(np.percentile(np.abs(err), 95)),
    }
 
 
def _reversal_mask(ref_delta_1d: np.ndarray, lag_steps: int = 1) -> np.ndarray:
    """Boolean mask (len = len(ref_delta_1d)) flagging steps at or within
    `lag_steps` ticks after a sign change in the reference's step-to-step
    motion (a commanded direction reversal).
 
    Steps where ref_delta is ~0 don't count as a reversal by themselves, but
    a reversal flag still propagates onto them via the lag window.
    """
    n = len(ref_delta_1d)
    sign = np.sign(ref_delta_1d)
    reversal_at = np.zeros(n, dtype=bool)
    last_sign = 0.0
    for i in range(n):
        s = sign[i]
        if s != 0.0:
            if last_sign != 0.0 and s != last_sign:
                reversal_at[i] = True
            last_sign = s
    mask = reversal_at.copy()
    for k in range(1, lag_steps + 1):
        mask[k:] |= reversal_at[:-k]
    return mask
 
 
def _vector_delta_error_stats(ref_arr: np.ndarray, rep_arr: np.ndarray) -> dict | None:
    """Distribution stats on ||delta_rep - delta_ref|| for a (T, D) series.
 
    Truncates both to the shorter length before differencing, so ref/rep of
    unequal length still align delta[t] with delta[t] rather than drifting.
    Returns None if fewer than 2 usable steps.
    """
    T_min = min(len(ref_arr), len(rep_arr))
    if T_min < 2:
        return None
    ref_d = np.diff(np.asarray(ref_arr[:T_min], dtype=np.float64), axis=0)  # (T_min-1, D)
    rep_d = np.diff(np.asarray(rep_arr[:T_min], dtype=np.float64), axis=0)
    err = np.linalg.norm(rep_d - ref_d, axis=1)  # unsigned by construction (a norm)
    return _delta_error_distribution(err)
 
 
def _rotation_delta_error_stats(ref_quat: np.ndarray, rep_quat: np.ndarray) -> dict | None:
    """Geodesic angle between ref's and rep's incremental (step-to-step)
    rotation at each tick — how much the two sides disagree on *how far they
    rotated this step*, independent of any constant orientation offset.
 
    incremental_rotation[t] = R(t-1)^-1 * R(t)
    delta error angle[t] = angle(incremental_rep[t]^-1 * incremental_ref[t])
    """
    T_min = min(len(ref_quat), len(rep_quat))
    if T_min < 2:
        return None
    ref_q = _normalized_quats(ref_quat[:T_min])
    rep_q = _normalized_quats(rep_quat[:T_min])
    ref_rot = Rotation.from_quat(ref_q)
    rep_rot = Rotation.from_quat(rep_q)
    ref_inc = ref_rot[:-1].inv() * ref_rot[1:]
    rep_inc = rep_rot[:-1].inv() * rep_rot[1:]
    err_angle = (ref_inc.inv() * rep_inc).magnitude()  # unsigned (a rotation magnitude)
    return _delta_error_distribution(err_angle)
 
 
def _argmax_ignoring_none(vals: list) -> int | None:
    idxs = [i for i, v in enumerate(vals) if v is not None]
    if not idxs:
        return None
    return int(max(idxs, key=lambda i: vals[i]))
 
 
def _per_joint_delta_error_stats(
    ref_qpos: np.ndarray, rep_qpos: np.ndarray, reversal_lag_steps: int = 1,
) -> dict | None:
    """Per-joint delta error (signed, radians) with a reversal-point
    breakdown for friction/stiction diagnosis.
 
    For each joint: signed mean/std/rms/max/min/p50/p95 (see module
    docstring), plus `near_reversal` / `away_from_reversal` sub-stats and
    their RMS ratio. A ratio well above 1.0 means error concentrates at
    direction changes -- the stiction signature. A ratio near 1.0 means the
    error isn't specifically friction-shaped.
 
    n_joints is inferred from the data (not hardcoded) so this works for any
    DOF count.
    """
    T_min = min(len(ref_qpos), len(rep_qpos))
    if T_min < 3:  # need >=2 deltas to detect a reversal
        return None
    ref_q = np.asarray(ref_qpos[:T_min], dtype=np.float64)
    rep_q = np.asarray(rep_qpos[:T_min], dtype=np.float64)
    n_joints = min(ref_q.shape[1], rep_q.shape[1])
    ref_d = np.diff(ref_q[:, :n_joints], axis=0)  # (T_min-1, n_joints)
    rep_d = np.diff(rep_q[:, :n_joints], axis=0)
    err = rep_d - ref_d  # signed, (T_min-1, n_joints)
 
    per_joint = []
    for j in range(n_joints):
        e = err[:, j]
        dist = _delta_error_distribution(e)
 
        mask = _reversal_mask(ref_d[:, j], lag_steps=reversal_lag_steps)
        near = e[mask]
        away = e[~mask]
        near_rms = float(np.sqrt((near ** 2).mean())) if len(near) else None
        away_rms = float(np.sqrt((away ** 2).mean())) if len(away) else None
        ratio = (near_rms / away_rms) if (near_rms is not None and away_rms not in (None, 0.0)) else None
 
        per_joint.append({
            "joint": j,
            **dist,
            "mean_abs": float(np.abs(e).mean()),
            "reversal_breakdown": {
                "n_near_reversal": int(len(near)),
                "n_away_from_reversal": int(len(away)),
                "near_reversal_rms": near_rms,
                "away_from_reversal_rms": away_rms,
                "near_over_away_ratio": ratio,
            },
        })
 
    return {
        "per_joint": per_joint,
        "overall_rms": float(np.sqrt((err ** 2).mean())),
        "worst_joint_by_mean_abs": int(np.argmax([p["mean_abs"] for p in per_joint])),
        "worst_joint_by_reversal_ratio": _argmax_ignoring_none(
            [p["reversal_breakdown"]["near_over_away_ratio"] for p in per_joint]
        ),
    }

def _fault_steps(fault_count: np.ndarray) -> np.ndarray:
    """Step indices where the cumulative recovery counter incremented."""
    fc = np.asarray(fault_count, dtype=np.int64).ravel()
    return np.flatnonzero(np.diff(np.concatenate([[0], fc])) > 0)


def _align_goal_quats(ref_quat: np.ndarray, goal_quat: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove the constant frame offset between eef_goal_quat and eef_quat.

    The sim collector records the OSC goal in the controller's EEF-site frame,
    which on the Panda differs from the recorded eef_quat observable by a
    constant body-frame rotation (measured: 90° about z). Estimated from t=0 —
    valid for probe trajectories whose first commanded delta is ~zero (sines
    start at zero amplitude); for a dataset whose first action carries a real
    rotation delta, up to that one step's delta is absorbed into the estimate.

    Returns (goal_quat corrected into the eef_quat frame family, offset in deg).
    """
    gq = Rotation.from_quat(_normalized_quats(goal_quat))
    C = Rotation.from_quat(_normalized_quats(ref_quat[:1])[0]).inv() * gq[0]
    corrected = (gq * C.inv()).as_quat()
    return corrected, float(np.degrees(C.magnitude()))



def compute_trajectory_errors(
    ref: dict[str, np.ndarray],
    recorded: dict[str, np.ndarray],
    name: str = "",
    joint_vel_l2_max: float = 2.0,   # safety.JOINT_VELOCITY_MAX; literal because this module stays free of robot imports
    saturation_level: float = 0.9,
) -> dict:
    """Position/rotation tracking errors plus run-health diagnostics.
 
    Returns a dict suitable for inclusion in the errors JSON:
        name, n_steps,
        position_error_m / rotation_error_rad — absolute real-vs-sim errors {mean, max, rms, final}
        start_aligned      — same errors with the t=0 offset removed (homing residual excluded)
        delta_error        — step-to-step ("delta-vs-delta") errors, invariant to any constant
                             offset or slow drift between ref and rep (re-zeroed every step, not
                             just at t=0). Useful for friction/stiction diagnosis — see the
                             module docstring in sysid_plot_common.py for what each statistic means:
                               position_delta_error_m   — ||Δrep_pos - Δref_pos|| distribution
                               rotation_delta_error_rad — incremental-rotation disagreement
                               joint_delta_error_rad    — per-joint signed Δqpos error, with a
                                                          near-reversal vs away-from-reversal RMS
                                                          breakdown (stiction signature)
        initial_offset     — the t=0 position/rotation offset itself
        goal_decomposition — real and sim lag vs the sim OSC's internal goal (needs ref eef_goal_quat)
        timing_dt_s        — realized control-period stats from recorded t_sim
        qvel_l2            — peak joint-velocity L2 norm and the fraction of steps within
                             `saturation_level` of the safety clamp (those steps identify the
                             safety screen, not the controller)
    """
    ref_pos = ref["eef_pos"] - resolve_world_frame_offset(ref)  # robot frame
    rep_pos = recorded["eef_pos"]
    T_min = min(len(ref_pos), len(rep_pos))
 
    pos_err_vec  = rep_pos[:T_min] - ref_pos[:T_min]   # (T_min, 3)
    pos_err_norm = np.linalg.norm(pos_err_vec, axis=1)  # (T_min,)
    pos_aligned  = np.linalg.norm(pos_err_vec - pos_err_vec[0], axis=1)
 
    position_delta_error_m = _vector_delta_error_stats(ref_pos, rep_pos)
 
    rot_stats = None
    rot_aligned_stats = None
    initial_rot = None
    goal_decomp = None
    rotation_delta_error_rad = None
    ref_quat = ref.get("eef_quat")
    rep_quat = recorded.get("eef_quat")
    if ref_quat is not None and rep_quat is not None:
        T_q = min(len(ref_quat), len(rep_quat))
        rot_err = _geodesic_angles(ref_quat[:T_q], rep_quat[:T_q])
        rot_stats = _stats(rot_err)
        initial_rot = float(rot_err[0])
 
        def _rel(qs: np.ndarray) -> Rotation:
            q = _normalized_quats(qs[:T_q])
            return Rotation.from_quat(q[0]).inv() * Rotation.from_quat(q)
 
        rot_aligned_stats = _stats((_rel(ref_quat).inv() * _rel(rep_quat)).magnitude())
 
        rotation_delta_error_rad = _rotation_delta_error_stats(ref_quat, rep_quat)
 
        goal_quat = ref.get("eef_goal_quat")
        if goal_quat is not None:
            goal_quat, frame_offset_deg = _align_goal_quats(ref_quat, goal_quat)
            T_g = min(T_q, len(goal_quat))
            goal_decomp = {
                "real_vs_goal_rad": _stats(_geodesic_angles(rep_quat[:T_g], goal_quat[:T_g])),
                "sim_vs_goal_rad":  _stats(_geodesic_angles(ref_quat[:T_g], goal_quat[:T_g])),
                "frame_offset_deg": frame_offset_deg,
            }
 
    joint_delta_error_rad = None
    ref_qpos = ref.get("qpos")
    rep_qpos = recorded.get("qpos")
    if ref_qpos is not None and rep_qpos is not None:
        joint_delta_error_rad = _per_joint_delta_error_stats(ref_qpos, rep_qpos)
 
    timing = None
    t_sim = recorded.get("t_sim")
    if t_sim is not None and len(t_sim) > 1:
        dts = np.diff(np.asarray(t_sim, dtype=np.float64).ravel())
        timing = {
            "mean": float(dts.mean()),
            "p95":  float(np.percentile(dts, 95)),
            "max":  float(dts.max()),
        }
 
    qvel_info = None
    qvel = recorded.get("qvel")
    if qvel is not None and len(qvel):
        qn = np.linalg.norm(np.asarray(qvel, dtype=np.float64), axis=1)
        qvel_info = {
            "max": float(qn.max()),
            "saturated_fraction": float((qn > saturation_level * joint_vel_l2_max).mean()),
        }
 
    faults = None
    if recorded.get("fault_count") is not None and len(recorded["fault_count"]):
        steps = _fault_steps(recorded["fault_count"])
        faults = {"count": len(steps), "step_indices": [int(s) for s in steps]}
 
    return {
        "name":               name,
        "n_steps":            int(T_min),
        "position_error_m":   _stats(pos_err_norm),
        "rotation_error_rad": rot_stats,
        "start_aligned": {
            "position_error_m":   _stats(pos_aligned),
            "rotation_error_rad": rot_aligned_stats,
        },
        "delta_error": {
            "position_delta_error_m":   position_delta_error_m,
            "rotation_delta_error_rad": rotation_delta_error_rad,
            "joint_delta_error_rad":    joint_delta_error_rad,
        },
        "initial_offset": {
            "position_m":   float(pos_err_norm[0]),
            "rotation_rad": initial_rot,
        },
        "goal_decomposition": goal_decomp,
        "timing_dt_s": timing,
        "qvel_l2": qvel_info,
        "faults": faults,
    }


 
def save_errors_json(
    trajectory_errors: list[dict],
    path: str,
) -> None:
    """Write per-trajectory and aggregate error stats to a JSON file.
 
    trajectory_errors: list of dicts returned by compute_trajectory_errors.
    """
    def _agg(key: str, sub: str) -> dict | None:
        vals = [t[key][sub] for t in trajectory_errors if t[key] is not None]
        if not vals:
            return None
        arr = np.array(vals)
        return {
            "mean":  float(arr.mean()),
            "max":   float(arr.max()),
            "total": float(arr.sum()),
        }
 
    pos_agg = {k: _agg("position_error_m", k) for k in ("mean", "max", "rms", "final")}
    rot_vals = [t["rotation_error_rad"] for t in trajectory_errors if t["rotation_error_rad"] is not None]
    rot_agg: dict | None = None
    if rot_vals:
        rot_agg = {k: _agg("rotation_error_rad", k) for k in ("mean", "max", "rms", "final")}
 
    # --- delta-error aggregate: average each episode's already-computed
    # distribution stats across episodes (mean-of-means / mean-of-stds /
    # max-of-maxes), rather than re-pooling raw per-step samples, since raw
    # samples aren't retained per-trajectory once compute_trajectory_errors
    # returns. This is an aggregate of summaries, not a re-derived pooled
    # statistic -- fine for spotting a run-level pattern, but if a single
    # distribution across every step of every episode pooled together is
    # needed, that has to be computed before per-episode summarization
    # discards the raw arrays.
    def _delta_agg(sub_key: str, field: str) -> dict | None:
        vals = [
            t["delta_error"][sub_key][field]
            for t in trajectory_errors
            if t.get("delta_error") and t["delta_error"].get(sub_key) is not None
        ]
        if not vals:
            return None
        arr = np.array(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "max": float(arr.max()), "min": float(arr.min())}
 
    delta_agg = {}
    for sub_key in ("position_delta_error_m", "rotation_delta_error_rad"):
        entry = {f: _delta_agg(sub_key, f) for f in ("mean", "std", "rms", "max", "min", "p50", "p95")}
        if any(v is not None for v in entry.values()):
            delta_agg[sub_key] = entry
 
    # Per-joint delta-error aggregate: average each joint's stats across
    # episodes. Assumes joint indexing is consistent across episodes (true
    # for a fixed-arm run); joints beyond the shortest episode's count are
    # dropped rather than raising, so a mixed-length batch still aggregates.
    joint_delta_entries = [
        t["delta_error"]["joint_delta_error_rad"]
        for t in trajectory_errors
        if t.get("delta_error") and t["delta_error"].get("joint_delta_error_rad") is not None
    ]
    joint_delta_agg = None
    if joint_delta_entries:
        n_joints = min(len(e["per_joint"]) for e in joint_delta_entries)
        per_joint_agg = []
        for j in range(n_joints):
            joint_entries = [e["per_joint"][j] for e in joint_delta_entries]
            agg_fields = {}
            for f in ("mean", "std", "rms", "max", "min", "p50", "p95", "mean_abs"):
                vals = [je[f] for je in joint_entries]
                agg_fields[f] = {
                    "mean_across_episodes": float(np.mean(vals)),
                    "max_across_episodes":  float(np.max(vals)),
                }
            ratios = [
                je["reversal_breakdown"]["near_over_away_ratio"]
                for je in joint_entries
                if je["reversal_breakdown"]["near_over_away_ratio"] is not None
            ]
            agg_fields["reversal_ratio_mean_across_episodes"] = (
                float(np.mean(ratios)) if ratios else None
            )
            per_joint_agg.append({"joint": j, **agg_fields})
        joint_delta_agg = {
            "per_joint": per_joint_agg,
            "worst_joint_by_mean_abs_across_episodes": int(np.argmax(
                [p["mean_abs"]["mean_across_episodes"] for p in per_joint_agg]
            )),
        }
    if joint_delta_agg is not None:
        delta_agg["joint_delta_error_rad"] = joint_delta_agg
 
    # Run-level reflex rollup: which episodes were fault-corrupted, at a glance.
    faulty = {t["name"]: t["faults"]["count"]
              for t in trajectory_errors if t.get("faults") and t["faults"]["count"] > 0}
 
    payload = {
        "trajectories": trajectory_errors,
        "aggregate": {
            "n_trajectories":    len(trajectory_errors),
            "position_error_m":  pos_agg,
            "rotation_error_rad": rot_agg,
            "delta_error": delta_agg if delta_agg else None,
            "faults": {
                "episodes_with_faults": len(faulty),
                "total_recoveries": sum(faulty.values()),
                "by_episode": faulty,
            },
        },
    }
 
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"error stats saved to {path}")



def save_aggregate_html(
    items: list[tuple[str, dict[str, np.ndarray], dict[str, np.ndarray]]],
    path: str,
    title: str = "Sysid aggregate: sim (orange) vs real (blue)",
    fps: float = 20.0,
) -> None:
    """One static overview across all episodes of a run.

    items: list of (episode_name, ref_traj, recorded_traj).

    Layout
    ------
    Left        : 3D overlay of every EE path — sim orange, real blue
                  (Scatter3d has no dash support, so color/opacity carry the coding).
    Right row 1 : start-relative rotation magnitude per episode, sim dashed / real solid.
    Right row 2 : real-vs-sim geodesic rotation error per episode (the drift-curve
                  family), one qualitative color per episode.
    One legend entry per episode toggles all of its traces across panels.
    """
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2, cols=2,
        specs=[
            [{"type": "scene", "rowspan": 2}, {"type": "xy"}],
            [None,                             {"type": "xy"}],
        ],
        column_widths=[0.5, 0.5],
        horizontal_spacing=0.05,
        vertical_spacing=0.1,
        subplot_titles=(None, "start-relative |rotation| (rad)", "rotation error real↔sim (rad)"),
    )
    palette = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00", "#a65628",
               "#f781bf", "#999999", "#66c2a5", "#fc8d62", "#8da0cb", "#e78ac3",
               "#a6d854", "#ffd92f", "#e5c494", "#b3b3b3", "#1b9e77", "#d95f02"]

    for idx, (name, ref, recorded) in enumerate(items):
        ref_pos = ref["eef_pos"] - resolve_world_frame_offset(ref)
        rep_pos = recorded["eef_pos"]
        fig.add_trace(go.Scatter3d(
            x=ref_pos[:, 0], y=ref_pos[:, 1], z=ref_pos[:, 2],
            mode="lines", line=dict(color="darkorange", width=3), opacity=0.45,
            name=name, legendgroup=name, showlegend=True,
        ), row=1, col=1)
        fig.add_trace(go.Scatter3d(
            x=rep_pos[:, 0], y=rep_pos[:, 1], z=rep_pos[:, 2],
            mode="lines", line=dict(color="royalblue", width=3), opacity=0.45,
            name=name, legendgroup=name, showlegend=False,
        ), row=1, col=1)

        ref_quat = ref.get("eef_quat")
        rep_quat = recorded.get("eef_quat")
        if ref_quat is None or rep_quat is None:
            continue
        m_ref = np.linalg.norm(_relative_rotvec_series(ref_quat), axis=1)
        m_rep = np.linalg.norm(_relative_rotvec_series(rep_quat), axis=1)
        fig.add_trace(go.Scatter(
            x=np.arange(len(m_ref), dtype=np.float32) / fps, y=m_ref,
            mode="lines", line=dict(color="darkorange", width=1, dash="dash"),
            opacity=0.6, name=name, legendgroup=name, showlegend=False,
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=np.arange(len(m_rep), dtype=np.float32) / fps, y=m_rep,
            mode="lines", line=dict(color="royalblue", width=1.5),
            opacity=0.7, name=name, legendgroup=name, showlegend=False,
        ), row=1, col=2)

        T_min = min(len(ref_quat), len(rep_quat))
        gap = _geodesic_angles(rep_quat[:T_min], ref_quat[:T_min])
        fig.add_trace(go.Scatter(
            x=np.arange(T_min, dtype=np.float32) / fps, y=gap,
            mode="lines", line=dict(color=palette[idx % len(palette)], width=1.5),
            name=name, legendgroup=name, showlegend=False,
        ), row=2, col=2)

    fig.update_layout(
        title=dict(text=f"{title}<br><sup>{len(items)} episodes</sup>", x=0.5, xanchor="center"),
        legend=dict(font=dict(size=9), itemsizing="constant"),
        margin=dict(l=0, r=10, t=70, b=40),
        scene=dict(xaxis_title="x (m)", yaxis_title="y (m)", zaxis_title="z (m)",
                   aspectmode="data"),
    )
    fig.update_yaxes(title_text="|rotvec| (rad)",  row=1, col=2)
    fig.update_yaxes(title_text="rot error (rad)", row=2, col=2)
    for r in (1, 2):
        fig.update_xaxes(title_text="time (s)", row=r, col=2)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.write_html(path, include_plotlyjs="cdn")
    print(f"aggregate visualization saved to {path}")


# ===================================================================== sysid page

# Fields an episode file may hold (episode_hdf5.REQUIRED + OPTIONAL).
_REQUIRED = {"action": (7,), "qpos": (7,), "qvel": (7,), "eef_pos": (3,), "eef_quat": (4,),
             "eef_goal_pos": (3,), "eef_goal_quat": (4,)}
_OPTIONAL = {"gain_action": (2,), "kp": (6,), "kd": (6,), "tau_cmd": (7,), "tau_measured": (7,),
             "tau_ext": (7,), "ee_force": (3,), "ee_torque": (3,), "eef_lin_vel": (3,),
             "eef_ang_vel": (3,), "eef_goal_lin_vel": (3,), "t_sim": (), "fault_count": (),
             "cursor": (), "anchor_gap_m": ()}
SWEEP_FILE = "sweep.json"


def _clean(arrays: dict, n: int) -> dict:
    """The fields the episode layout allows, cut to n rows; a field of the wrong shape is dropped."""
    out = {}
    for key, trail in {**_REQUIRED, **_OPTIONAL}.items():
        a = arrays.get(key)
        if a is None:
            continue
        a = np.asarray(a)
        if trail == () and a.ndim == 2 and a.shape[1] == 1:
            a = a[:, 0]
        if len(a) < n or a.shape[1:] != trail:
            continue
        out[key] = a[:n].astype(np.int32 if key in ("fault_count", "cursor") else np.float32)
    return out


def _fill_required(out: dict, n: int) -> dict:
    """Required fields a trajectory lacks: a missing eef_quat comes from FK of qpos (else identity),
    goals default to the measured pose, anything else to zeros."""
    if "qpos" not in out:
        out["qpos"] = np.zeros((n, 7), np.float32)
    if "eef_pos" not in out:
        raise ValueError("trajectory has no eef_pos")
    if "eef_quat" not in out:
        if np.any(out["qpos"]):
            out["eef_quat"] = ee_path_from_qpos(out["qpos"])[1].astype(np.float32)
        else:
            out["eef_quat"] = np.tile(np.array([0, 0, 0, 1], np.float32), (n, 1))
    out.setdefault("eef_goal_pos", out["eef_pos"].copy())
    out.setdefault("eef_goal_quat", out["eef_quat"].copy())
    for key, trail in _REQUIRED.items():
        out.setdefault(key, np.zeros((n,) + trail, np.float32))
    return out


def episode_pair_files(items, fps: float, sim_offset_fn=resolve_world_frame_offset):
    """([(name, arrays, attrs)] real, [(name, arrays, attrs)] sim) in the layout the episode page
    reads. The reference is moved to the robot base frame by `resolve_world_frame_offset`, exactly
    as `compute_trajectory_errors` does, and declared `base_sim` with an identity grip-site offset
    so the page compares the same two paths the error numbers compare."""
    real_eps, sim_eps = [], []
    for name, ref, rec in items:
        n_rec = len(rec["eef_pos"])
        rec_arr = _fill_required(_clean(rec, n_rec), n_rec)
        offset = sim_offset_fn(ref)
        n_ref = len(ref["eef_pos"])
        ref_arr = _fill_required(_clean(ref, n_ref), n_ref)
        for key in ("eef_pos", "eef_goal_pos"):
            ref_arr[key] = (ref_arr[key].astype(np.float64) - offset).astype(np.float32)
        common = {"fps": float(fps), "quat_order": "xyzw", "action_format": "metric_quat",
                  "action_space": "EE_DELTA", "obs_timing": "post_period"}
        real_eps.append((name, rec_arr, {
            **common, "num_samples": n_rec, "frame": "base", "ee_convention": "O_T_EE",
            "init_qpos": rec_arr["qpos"][0].astype(np.float64)}))
        sim_eps.append((name, ref_arr, {
            **common, "num_samples": n_ref, "frame": "base_sim",
            "ee_convention": "robosuite_grip_site",
            "init_qpos": ref_arr["qpos"][0].astype(np.float64),
            "site_in_otee_rotvec": np.zeros(3), "site_in_otee_pos": np.zeros(3)}))
    return real_eps, sim_eps


def write_pair_run(items, out_dir, fps: float, argv=None) -> Path:
    """`episodes.hdf5` (the replay, as the real side), `sim_replay.hdf5` (the reference, as the
    sim side) and a small `manifest.json` in out_dir; returns out_dir."""
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    real_eps, sim_eps = episode_pair_files(items, fps)
    episode_hdf5.write_episodes(out_dir / episode_hdf5.REAL_FILE, real_eps, producer="viz sysid")
    episode_hdf5.write_episodes(out_dir / episode_hdf5.SIM_FILE, sim_eps, producer="viz sysid")
    arm = fc.profile(_PROFILE).arms[fc.profile(_PROFILE).depth_center_arm]
    (out_dir / "manifest.json").write_text(json.dumps({
        "schema": 1, "run": {"method": "sysid", "domain": "real"},
        "environment": {"physical_arm": arm, "rig_profile": _PROFILE},
        "command": {"argv": list(argv or [])}}, indent=1))
    return out_dir


# ------------------------------------------------------------------- sweep.json

def load_sweep(path) -> dict | None:
    """`sweep.json` of a sysid fit, or None when the file is absent or unreadable.

        {"n_episodes": 12,                       # episodes in the fit set (optional)
         "knobs": ["kp_pos", "kd_pos"],          # sweep axes: the first is x, the second one line each
         "default": {"kp_pos": 1.0, "kd_pos": 1.0},
         "chosen":  {"kp_pos": 1.05, "kd_pos": 1.0},   # optional; else the lowest score
         "candidates": [{"setting": {"kp_pos": 1.05, "kd_pos": 1.0}, "score": 0.86,
                         "mean_err_m": 0.014}, ...],
         "per_gain": [{"gain": "kp_pos", "before_m": 0.031, "after_m": 0.012}, ...]}

    Every key is optional; a section whose data is missing is not drawn.
    """
    p = Path(path)
    if not p.is_file():
        return None
    try:
        doc = json.loads(p.read_text())
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def _same(a: dict | None, b: dict | None) -> bool:
    return a is not None and b is not None and set(a) == set(b) and all(
        abs(float(a[k]) - float(b[k])) < 1e-9 for k in a)


def _setting_text(setting: dict) -> str:
    return ", ".join(f"{k} {float(v):g}x" for k, v in setting.items())


def _chosen(sweep: dict) -> dict | None:
    if sweep.get("chosen"):
        return sweep["chosen"]
    cands = [c for c in sweep.get("candidates") or [] if c.get("score") is not None]
    return min(cands, key=lambda c: c["score"])["setting"] if cands else None


def _fig_html(fig, div_id: str) -> str:
    return fig.to_html(full_html=False, include_plotlyjs=False, div_id=div_id,
                       config={"responsive": True})


def per_gain_html(sweep: dict) -> str | None:
    import plotly.graph_objects as go

    rows = [r for r in sweep.get("per_gain") or [] if r.get("before_m") is not None
            and r.get("after_m") is not None]
    if not rows:
        return None
    gains = [r["gain"] for r in rows]
    fig = go.Figure([
        go.Bar(name="before fit", x=gains, y=[100 * r["before_m"] for r in rows], marker_color="#bbbbbb"),
        go.Bar(name="after fit", x=gains, y=[100 * r["after_m"] for r in rows], marker_color="#7b2d8b")])
    fig.update_layout(barmode="group", height=260, margin=dict(l=50, r=10, t=10, b=40),
                      yaxis_title="EE position error (cm)")
    return ('<div class="muted">EE position error (cm) with each gain set to its fitted value, '
            f'others at the sim default</div>{_fig_html(fig, "sysid-per-gain")}')


def sweep_scores_html(sweep: dict) -> str | None:
    import plotly.graph_objects as go

    cands = [c for c in sweep.get("candidates") or [] if c.get("score") is not None
             and c.get("setting")]
    if not cands:
        return None
    knobs = sweep.get("knobs") or list(cands[0]["setting"])
    if not knobs:
        return None
    xk, lk = knobs[0], (knobs[1] if len(knobs) > 1 else None)
    chosen = _chosen(sweep)
    fig = go.Figure()
    groups: dict = {}
    for c in cands:
        s = c["setting"]
        if xk not in s:
            continue
        groups.setdefault(None if lk is None else s.get(lk), []).append(c)
    for key, cs in sorted(groups.items(), key=lambda kv: (kv[0] is None, kv[0])):
        cs.sort(key=lambda c: c["setting"][xk])
        fig.add_trace(go.Scatter(
            x=[c["setting"][xk] for c in cs], y=[c["score"] for c in cs], mode="lines+markers",
            name=xk if key is None else f"{lk} {key:g}x"))
    best = [c for c in cands if _same(c["setting"], chosen)]
    if best:
        fig.add_trace(go.Scatter(x=[best[0]["setting"][xk]], y=[best[0]["score"]], mode="markers",
                                 name="best", marker=dict(symbol="diamond", size=14, color="#7b2d8b")))
    fig.update_layout(height=300, margin=dict(l=50, r=10, t=10, b=40), xaxis_title=f"{xk} scale",
                      yaxis_title="score (lower is better)")
    return (f'<div class="muted">score (lower is better) against {html.escape(xk)} scale'
            f'{"" if lk is None else f", one line per {html.escape(lk)} scale"}</div>'
            f'{_fig_html(fig, "sysid-sweep")}')


def candidates_html(sweep: dict, top: int = 5) -> str | None:
    cands = [c for c in sweep.get("candidates") or [] if c.get("score") is not None
             and c.get("setting")]
    if not cands:
        return None
    cands.sort(key=lambda c: c["score"])
    chosen, default = _chosen(sweep), sweep.get("default")
    shown = [(i + 1, c) for i, c in enumerate(cands[:top])]
    if default is not None and not any(_same(c["setting"], default) for _, c in shown):
        for i, c in enumerate(cands):
            if _same(c["setting"], default):
                shown.append((i + 1, c))
    rows = []
    for rank, c in shown:
        hl = ' style="background:#f1e6f4"' if _same(c["setting"], chosen) else ""
        label = _setting_text(c["setting"]) + (" (default)" if _same(c["setting"], default) else "")
        err = c.get("mean_err_m")
        rows.append(f"<tr{hl}><td>{rank}</td><td>{html.escape(label)}</td><td>{c['score']:.2f}</td>"
                    f"<td>{'-' if err is None else f'{100 * err:.1f} cm'}</td></tr>")
    n = sweep.get("n_episodes")
    note = (f'<div class="muted">Score = mean per-step EE error over all episodes in the fit set '
            f'({SWEEP_FILE}). Chosen setting is highlighted.'
            f'{"" if n is None else f" Scored on {n} episodes."}</div>')
    return (f'<b>Top candidates (of {len(cands)})</b><table class="kv"><tr class="muted"><td>rank</td>'
            f'<td>setting</td><td>score</td><td>mean err</td></tr>{"".join(rows)}</table>{note}')


def sweep_sections(sweep: dict | None) -> list:
    """`html_sections` for `viz.page.render_run_pages`: per-gain error, sweep scores, candidates.
    Each is left out when `sweep.json` lacks its data, so an absent file adds nothing."""
    if not sweep:
        return []
    out = []
    for sec_id, title, make in (("per-gain", "Per-gain error", per_gain_html),
                                ("sweep-scores", "Sweep scores", sweep_scores_html),
                                ("candidates", "Top candidates", candidates_html)):
        frag = make(sweep)
        if frag is not None:
            out.append((sec_id, title, frag))
    return [(lambda run, ep, d, s, _s=sec: _s) for sec in out]


def tracking_section(errors_by_name: dict):
    """One `html_sections` entry: the `compute_trajectory_errors` summary of the page's episode."""
    def fn(run, ep, d, s):
        e = errors_by_name.get(ep["name"])
        if e is None:
            return "sysid-errors", "Tracking error", '<div class="muted">no error summary</div>'
        pos, rot = e["position_error_m"], e["rotation_error_rad"]
        rows = [("position error", f"mean {1e3 * pos['mean']:.1f} / max {1e3 * pos['max']:.1f} mm")]
        if rot is not None:
            rows.append(("rotation error", f"mean {np.degrees(rot['mean']):.2f} / "
                                           f"max {np.degrees(rot['max']):.2f} deg"))
        rows.append(("faults", str((e.get("faults") or {}).get("count", 0))))
        body = "".join(f"<tr><td class='muted'>{k}</td><td>{html.escape(v)}</td></tr>" for k, v in rows)
        return "sysid-errors", "Tracking error (errors.json)", f'<table class="kv">{body}</table>'
    return fn


def render_sysid_pages(items, run_dir, fps: float, sweep: dict | None = None,
                       out_dir=None, argv=None, errors=None) -> list:
    """Draw every (name, ref, recorded) pair of a sysid run with the episode page in overlay form.

    Writes `errors.json` (compute_trajectory_errors numbers; pass `errors`, one per item, to reuse
    ones already computed) and `aggregate.html` in `run_dir`, and the pages plus their paired files into `out_dir` (default `run_dir/pages`).
    Returns the page paths."""
    from viz.page import render_run_pages

    run_dir = Path(run_dir)
    out_dir = Path(out_dir) if out_dir else run_dir / "pages"
    if errors is None:
        errors = [compute_trajectory_errors(ref, rec, name=name) for name, ref, rec in items]
    save_errors_json(errors, str(run_dir / "errors.json"))
    save_aggregate_html(items, str(run_dir / "aggregate.html"), fps=fps)
    write_pair_run(items, out_dir, fps, argv=argv)
    by_name = {name: e for (name, _, _), e in zip(items, errors)}
    sections = [tracking_section(by_name)] + sweep_sections(sweep)
    return render_run_pages(out_dir, html_sections=sections)
