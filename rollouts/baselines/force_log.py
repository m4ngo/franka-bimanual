"""End-effector force bookkeeping shared by the sim and real rollouts.

Both record the force and torque at the end effector once per control step and
summarise |F| the way multi-fast's eval_fast.py does. The sim reads robosuite's
wrist sensor (rollouts/libero_sim/sim_env.py); the arm reads libfranka's estimated
external wrench, O_F_ext_hat_K (BimanualFranka.last_ee_wrench).

Numpy only, so it imports in sysid/multi-fast/.venv and the workspace venv alike.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger("baselines.force_log")


def force_stats(force) -> dict | None:
    """eval_fast.py's per-episode |F| statistics; None for an episode with no steps.

    eval_fast masks every step after success. A rollout here ends at success
    (or at the operator's verdict), so the series needs no mask.
    """
    norms = np.linalg.norm(np.asarray(force, dtype=np.float64).reshape(-1, 3), axis=-1)
    if not len(norms):
        return None
    return {"mean": round(float(norms.mean()), 4),
            "median": round(float(np.median(norms)), 4),
            "p95": round(float(np.quantile(norms, 0.95)), 4),
            "max": round(float(norms.max()), 4)}


def note(stats: dict | None) -> str:
    """`, |F| mean/p95/max 3.1/12/40 N` for an end-of-episode line, or nothing."""
    if not stats:
        return ""
    return f", |F| mean/p95/max {stats['mean']:.1f}/{stats['p95']:.0f}/{stats['max']:.0f} N"


def force_attrs(arrays: dict) -> dict:
    """Flat episode-HDF5 attrs for an episode's `ee_force` dataset (ee_force_mean_n,
    ee_force_median_n, ee_force_p95_n, ee_force_max_n); empty when none was recorded."""
    stats = force_stats(arrays["ee_force"]) if "ee_force" in arrays else None
    return {f"ee_force_{k}_n": v for k, v in (stats or {}).items()}


class ForceLog:
    """Every episode's per-step force and torque for one run, as force_profiles.npz.

    Keyed by episode index: ee_force_003 and ee_torque_003 are episode 3's
    (steps, 3) vectors. A sim run also stores `control_freq`; a real run stores
    time_003 instead, each sample's seconds since the episode started, because
    its rate is the wall clock's.
    """

    def __init__(self, path: Path, control_freq: float | None = None) -> None:
        self.path = Path(path)
        self.arrays: dict[str, np.ndarray] = {}
        if control_freq is not None:
            self.arrays["control_freq"] = np.float64(control_freq)
        self._warned = False

    def add(self, episode: int, force, torque, t=None) -> dict | None:
        """Store one episode and return its `ee_force_n`; None if it has no samples.

        The file is rewritten whole each time, so an interrupted run keeps every
        episode that finished.
        """
        force = np.asarray(force, dtype=np.float64).reshape(-1, 3)
        if not len(force):
            return None
        self.arrays[f"ee_force_{episode:03d}"] = force.astype(np.float32)
        self.arrays[f"ee_torque_{episode:03d}"] = (
            np.asarray(torque, dtype=np.float32).reshape(-1, 3))
        if t is not None:
            self.arrays[f"time_{episode:03d}"] = np.asarray(t, dtype=np.float64).reshape(-1)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **self.arrays)
        tmp.replace(self.path)
        return force_stats(force)

    def add_trace(self, episode: int, trace: "WrenchTrace") -> dict | None:
        if trace.missing and not trace.force and not self._warned:
            self._warned = True
            logger.warning(
                "EE force not recorded: arm %r's NUC server does not publish the "
                "wrench yet. Re-run operate/deploy_nuc_server.sh for that NUC.",
                trace.arm)
        return self.add(episode, trace.force, trace.torque, trace.t)


class WrenchTrace:
    """One real episode's wrench samples, one per goal sent to the arm.

    Sampled after send_action, whose state read is the one that goal was
    anchored on -- the arm's counterpart of eval_fast reading the sensor after
    each env step.
    """

    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.t0 = time.perf_counter()
        self.force: list[np.ndarray] = []
        self.torque: list[np.ndarray] = []
        self.t: list[float] = []
        self.missing = 0

    def sample(self, controller) -> None:
        w = controller.last_ee_wrench.get(self.arm)
        if w is None:
            self.missing += 1
            return
        w = np.asarray(w, dtype=np.float64)
        self.force.append(w[:3].copy())
        self.torque.append(w[3:6].copy())
        self.t.append(time.perf_counter() - self.t0)


class SaturationTrace:
    """One real episode's joint-saturation samples, one per goal sent, like WrenchTrace.

    Each sample is the NUC's profile (pylibfranka_shm.P_*) and the q of the same state
    read. Counters arrive cumulative and are stored per step, so a step's row says how
    many of the law ticks since the previous sample were over, near or wrench-capped.
    """

    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.t0 = time.perf_counter()
        self.q: list[np.ndarray] = []
        self.prof: list[np.ndarray] = []
        self.t: list[float] = []
        self.missing = 0

    def sample(self, controller) -> None:
        got = controller.last_saturation_profile.get(self.arm)
        if got is None:
            self.missing += 1
            return
        q, prof = got
        self.q.append(np.array(q, dtype=np.float64))
        self.prof.append(np.array(prof, dtype=np.float64))
        self.t.append(time.perf_counter() - self.t0)


class SaturationLog:
    """Every episode's SaturationTrace for one run, as joint_saturation.npz.

    Per episode NNN: q_NNN (T,7); peak_NNN (T,9) = clamp utilisation u of joints 1-7
    over the last policy step, then |F|/force cap and |M|/moment cap; law_ticks_NNN
    (T,); over_NNN / near_NNN / cap_joint_NNN (T,7) per-step tick counts; cap_force_NNN /
    cap_moment_NNN (T,); time_NNN (T,). Also the limits the ratios are taken against.
    """

    def __init__(self, path: Path, limits: dict) -> None:
        self.path = Path(path)
        self.arrays: dict[str, np.ndarray] = {k: np.asarray(v) for k, v in limits.items()}
        self._warned = False

    def add_trace(self, episode: int, trace: SaturationTrace) -> None:
        if not trace.prof:
            if trace.missing and not self._warned:
                self._warned = True
                logger.warning(
                    "joint saturation not recorded: arm %r's NUC server does not publish "
                    "the profile yet. Re-run operate/deploy_nuc_server.sh for that NUC.",
                    trace.arm)
            return
        p = np.stack(trace.prof)
        # Per-step counts: the first sample has no predecessor, so it counts nothing.
        d = np.diff(p, axis=0, prepend=p[:1])
        k = f"{episode:03d}"
        self.arrays.update({
            f"q_{k}": np.stack(trace.q).astype(np.float32),
            f"peak_{k}": p[:, 0:9].astype(np.float32),
            f"law_ticks_{k}": d[:, 9].astype(np.int32),
            f"over_{k}": d[:, 10:17].astype(np.int32),
            f"near_{k}": d[:, 17:24].astype(np.int32),
            f"cap_force_{k}": d[:, 24].astype(np.int32),
            f"cap_moment_{k}": d[:, 25].astype(np.int32),
            f"cap_joint_{k}": d[:, 26:33].astype(np.int32),
            f"time_{k}": np.asarray(trace.t, dtype=np.float64),
        })
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + ".tmp.npz")
        np.savez_compressed(tmp, **self.arrays)
        tmp.replace(self.path)
