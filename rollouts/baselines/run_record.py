"""Rollout bookkeeping: one self-contained directory per run, fully described.

A rollout is only useful later if you can tell what produced it. This module
owns that record, and nothing else: it imports no lerobot, no robot driver and
no policy, so the residual runner can use it as cheaply as the baseline bridges.

Layout, rooted at `<data root>/rollouts` (data never lives in the repo):

    rollouts/<train-dataset>/<timestamp>-<method>/
        manifest.json       everything known about the run (schema 2, see `runs`)
        episodes.jsonl      one line per episode, appended as it finishes
        dataset/            the LeRobotDataset recorded during the run
        videos/             one time-aligned mp4 per camera per episode
        force_profiles.npz  per-step end-effector force/torque per episode

Grouping by the TRAINING dataset rather than by method is what makes the
comparison readable: every method trained on one task's demonstrations lands in
one directory. `<train-dataset>` is `runs.dataset_segment(repo_id)`, one folder.

The generic helpers (git, machine, hashes, the run folder) live in `runs`; they
are re-exported here so existing imports keep working. Status, times, git and
machine sit at the manifest's top level; read them with `runs.read_manifest`.

`episodes.jsonl` is written line by line rather than folded into the manifest so
a run interrupted at the robot still leaves every episode that finished.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import runs
from runs.layout import _safe_segment, stamp  # noqa: F401  (re-exported)
from runs.manifest import jsonable as _jsonable, write_manifest
from runs.provenance import (  # noqa: F401  (re-exported)
    describe_lerobot_dataset, file_provenance, git_state, machine_state, sha256,
)

logger = logging.getLogger("baselines.run_record")

SCHEMA_VERSION = 2

# Directory-name suffix per method. `multifast` rather than `multi-fast` so the
# run id stays one token either side of the timestamp separator.
# pi05 and dp are base policies on their own -- multi-fast's pi0.5 and our
# diffusion base -- and multifast is a base plus a trained residual (ZAP). Kept
# apart so a base-only run cannot be read as the whole method
# (rollouts/libero_sim/pi05.py, policy/dp_bridge/policy_server.py).
METHODS = ("sail", "bspline", "multifast", "pi05", "dp")


def default_root() -> Path:
    """`<data root>/rollouts`, worked out when asked so importing this module
    never needs `franka_config`."""
    return runs.data_root() / "rollouts"


def __getattr__(name: str):
    # Old callers read `run_record.DEFAULT_ROOT`; compute it on access.
    if name == "DEFAULT_ROOT":
        return default_root()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def read_source_repo_id(hdf5_path: str | Path | None) -> str | None:
    """The training dataset id `policy/common.py` stamped on a converted HDF5.

    Read by the policy servers, which run in the upstream conda envs -- this
    module is stdlib-only precisely so they can import it. Returns None for a
    file converted before the stamp existed; the rollout then asks for
    --train-dataset instead of guessing.
    """
    if not hdf5_path:
        return None
    p = Path(hdf5_path).expanduser()
    if not p.is_file():
        return None
    try:
        import h5py
        with h5py.File(p, "r") as f:
            value = f.attrs.get("source_repo_id")
    except Exception as exc:
        logger.warning("could not read source_repo_id from %s: %r", p, exc)
        return None
    if value is None:
        return None
    return value.decode() if isinstance(value, bytes) else str(value)


# ---------------------------------------------------------------------------
# Run directory
# ---------------------------------------------------------------------------

@dataclass
class RunDir:
    """`<root>/<dataset segment>/<timestamp>-<method>/`, created on construction.

    `root` is the rollouts folder (default `<data root>/rollouts`). The folder is
    made by `runs.new_run`, so it starts with a manifest and a same-second
    collision takes the next second. `moves_arm` is true for a run on the real arm.
    """

    train_dataset: str
    method: str
    root: Path | None = None
    when: float | None = None
    moves_arm: bool = False

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        self.root = Path(self.root).expanduser() if self.root else default_root()
        self.run = runs.new_run("rollouts", self.train_dataset, self.method,
                                moves_arm=self.moves_arm, kind_dir=self.root, when=self.when)
        self.path = self.run.path
        self.run_id = self.path.name

    @property
    def dataset_dir(self) -> Path:
        return self.path / "dataset"

    @property
    def video_dir(self) -> Path:
        return self.path / "videos"

    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    @property
    def episodes_path(self) -> Path:
        return self.path / "episodes.jsonl"

    @property
    def force_profiles_path(self) -> Path:
        return self.path / "force_profiles.npz"


# ---------------------------------------------------------------------------
# The record
# ---------------------------------------------------------------------------

@dataclass
class RunRecord:
    """Accumulates the manifest and streams episodes to disk.

    Sections are filled in as they become known -- the environment before the
    arm connects, the policy after the handshake, the summary at the end -- and
    the whole manifest is rewritten after every episode so an interrupted run is
    still described. Status, times, git and machine are the `runs` common fields
    at the top level; this class adds `run: {method, sweep}` and the rollout
    sections.
    """

    run_dir: RunDir
    method: str
    train_dataset: dict
    # "sim" or "real", written as `run.domain`.
    domain: str = field(kw_only=True)
    sections: dict = field(default_factory=dict)
    episodes: list[dict] = field(default_factory=list)
    # Set when this run is one rollout of a multi-task sweep, so the sweep can be
    # summarised as a unit afterwards.
    sweep: str | None = None

    def __post_init__(self) -> None:
        self.sections.setdefault("environment", {})

    # -- filling in -------------------------------------------------------
    def set(self, section: str, **values) -> None:
        self.sections.setdefault(section, {}).update(_jsonable(values))

    def add_episode(self, episode) -> None:
        """Record one finished episode and append it to episodes.jsonl."""
        row = _jsonable(episode if isinstance(episode, dict) else asdict(episode))
        self.episodes.append(row)
        with open(self.run_dir.episodes_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        self.write()

    def finish(self, status: str = "done", reason: str | None = None) -> None:
        """`completed` (the old spelling) is stored as `done`."""
        self.run_dir.run._apply_finish("done" if status == "completed" else status, reason)
        self.write()

    # -- summary ----------------------------------------------------------
    def summary(self) -> dict:
        eps = self.episodes
        ok = [e for e in eps if e.get("success")]
        times = sorted(e.get("wall_time_s", 0.0) for e in ok)
        verdicts: dict[str, int] = {}
        for e in eps:
            verdicts[e.get("verdict") or "unknown"] = verdicts.get(e.get("verdict") or "unknown", 0) + 1
        return {
            "episodes": len(eps),
            "successes": len(ok),
            "success_rate": (len(ok) / len(eps)) if eps else None,
            "verdicts": verdicts,
            # Time-to-success over SUCCESSES only: a failure's duration is the
            # timeout, which says nothing about how fast the method is.
            "mean_time_to_success_s": (sum(times) / len(times)) if times else None,
            "median_time_to_success_s": times[len(times) // 2] if times else None,
            "min_time_to_success_s": times[0] if times else None,
            "max_time_to_success_s": times[-1] if times else None,
            "total_episode_time_s": sum(e.get("wall_time_s", 0.0) for e in eps),
            "total_steps": sum(e.get("steps", 0) for e in eps),
            "total_inferences": sum(e.get("inferences", 0) for e in eps),
            "total_slow_steps": sum(e.get("slow_steps", 0) for e in eps),
            "total_guided_inferences": sum(e.get("guided_inferences", 0) for e in eps),
            "aborted_episodes": sum(1 for e in eps if e.get("aborted")),
            "ee_force_n": force_summary(eps),
        }

    # -- output -----------------------------------------------------------
    def write(self) -> Path:
        run = self.run_dir.run
        run.manifest["updated_at"] = stamp()
        doc = {
            **run.manifest,
            "run": {"method": self.method, "sweep": self.sweep, "domain": self.domain},
            "train_dataset": _jsonable(self.train_dataset),
            **{k: v for k, v in self.sections.items()},
            "outputs": {
                "run_dir": str(self.run_dir.path),
                "manifest": str(self.run_dir.manifest_path),
                "episodes": str(self.run_dir.episodes_path),
                **_jsonable(self.sections.get("outputs", {})),
            },
            "summary": self.summary(),
        }
        return write_manifest(self.run_dir.path, doc)


def force_summary(episodes: list[dict]) -> dict | None:
    """A run's wrist |F| in newtons, from each episode's `ee_force_n`.

    mean/median/p95/max are each the mean over episodes of that episode's
    statistic, as multi-fast's eval_fast.py reports them; `peak` is the largest
    single reading. None when no episode recorded force: a run from before it
    was recorded, or an arm whose NUC server does not publish it yet.
    """
    rows = [e["ee_force_n"] for e in episodes if e.get("ee_force_n")]
    if not rows:
        return None
    out = {k: round(sum(r[k] for r in rows) / len(rows), 4)
           for k in ("mean", "median", "p95", "max")}
    out["peak"] = max(r["max"] for r in rows)
    out["episodes"] = len(rows)
    return out


# ---------------------------------------------------------------------------
# Training-dataset resolution
# ---------------------------------------------------------------------------

def resolve_train_dataset(flag: str | None, from_checkpoint: str | None,
                          checkpoint_hdf5: str | None = None) -> dict:
    """Which task's demonstrations this policy learned from.

    Resolution order is explicit flag, then the id stamped onto the converted
    HDF5 at conversion time and reported back through the policy server's `meta`.
    When both exist and disagree, the flag wins and the disagreement is recorded
    -- that is usually a checkpoint pointed at the wrong output directory, and
    silently filing the run under the wrong task is the failure this is here to
    prevent.
    """
    repo_id = flag or from_checkpoint
    if not repo_id:
        raise ValueError(
            "cannot tell which dataset this policy trained on. Pass "
            "--train-dataset <repo-id>, or re-run the converter with "
            "--source-repo-id so the checkpoint's HDF5 carries it "
            "(rollouts/baselines/ROLLOUT.md, 'Provenance')."
        )
    agrees = None
    if flag and from_checkpoint:
        agrees = flag == from_checkpoint
        if not agrees:
            logger.warning(
                "--train-dataset %r disagrees with the checkpoint's own %r; "
                "filing under the flag. Check you are rolling out the policy you "
                "think you are.", flag, from_checkpoint)
    out = {
        "repo_id": repo_id,
        "resolved_from": "flag" if flag else "checkpoint",
        "flag": flag,
        "checkpoint_says": from_checkpoint,
        "agrees": agrees,
        "training_hdf5": file_provenance(checkpoint_hdf5) if checkpoint_hdf5 else None,
    }
    try:
        from lerobot_robot_bimanual_franka.lerobot_source import resolve_root
        out["local"] = describe_lerobot_dataset(resolve_root(repo_id))
    except Exception as exc:
        # The recording need not still be on this machine to roll a policy out.
        out["local"] = {"resolved": False, "reason": repr(exc)}
    return out


# ---------------------------------------------------------------------------
# Reading a run back
# ---------------------------------------------------------------------------

def osc_settings(environment: dict | None) -> dict | None:
    """The OSC a sim run ran: kp, damping ratio, and the largest position step one
    env step may command, in cm.

    From `environment.osc`, which rollouts/libero_sim/rollout.py reads off the live
    controller. None when the manifest predates that record; those runs used
    robosuite's stock OSC (rollouts/libero_sim/LIBERO_SIM.md, "Traps").
    """
    osc = (environment or {}).get("osc")
    if not osc:
        return None

    def one(values) -> str:
        # Position and rotation gains are equal unless someone set them apart.
        vals = [float(v) for v in values]
        return f"{vals[0]:g}" if len(set(vals)) == 1 else "/".join(f"{v:g}" for v in vals)

    return {"kp": one(osc["kp"]), "damping_ratio": one(osc["damping_ratio"]),
            "step_limit_cm": round(100.0 * float(osc["output_max"][0]), 3)}


def osc_text(environment: dict | None) -> str | None:
    """`kp 300, damping 0.5, step limit 100 cm`, or None when not recorded."""
    s = osc_settings(environment)
    if s is None:
        return None
    return (f"kp {s['kp']}, damping {s['damping_ratio']}, "
            f"step limit {s['step_limit_cm']:g} cm")
