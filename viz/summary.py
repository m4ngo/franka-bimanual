"""The data side of the summary sheet (S5): which runs, which row, which numbers.

`python -m viz summary` loads runs with `load_run`, groups them into `Entry`s (one
configuration in one domain, newest run first) and hands them to `viz.summary_html`
(the page) and `viz.summary_text` (the stdout table). Numpy and the standard library
only; h5py is imported inside the function that reads a reach run's `episodes.hdf5`.

Where a run's numbers come from, first match wins:
  1. the manifest's `summary` (every rollout that writes `episodes.jsonl`),
  2. `episodes.jsonl` itself,
  3. the `success` and `ee_force_max_n` attrs of each episode in `episodes.hdf5`
     (reach runs, which have neither of the above).
A run with none of them is `RunInfo.note` = the reason, never a row of dashes.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import runs
from viz.labels import config_label

DOMAINS = ("sim", "real", "unknown")
# Row order on the sheet; anything else follows alphabetically.
_ORDER = ("base dp", "base dp + ZAP", "B-Spline", "SAIL")


@dataclass
class RunInfo:
    path: Path
    manifest: dict
    domain: str
    label: str
    episodes: int | None = None
    successes: int | None = None
    mean_s: float | None = None          # mean over successful episodes
    median_s: float | None = None
    peak_force_n: float | None = None    # largest EE force in any episode
    force: dict | None = None            # force_summary(): mean/p95/max averaged over episodes
    success_times: list[float] = field(default_factory=list)   # one per successful episode
    episode_peaks: list[float] = field(default_factory=list)   # largest EE force of each episode
    verdicts: dict = field(default_factory=dict)               # how episodes ended: {verdict: count}
    total_s: float | None = None         # time of all episodes together, failed ones included
    episode_names: list[str] = field(default_factory=list)   # pages: episode_<name>.html
    note: str | None = None              # why the run cannot be summarised

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def sweep(self) -> str | None:
        return (self.manifest.get("run") or {}).get("sweep")

    @property
    def rate(self) -> float | None:
        return self.successes / self.episodes if self.episodes else None

    @property
    def summarisable(self) -> bool:
        return self.note is None


@dataclass
class Entry:
    """One configuration in one domain. `runs` is oldest first; the newest is shown.
    A sweep's runs (one per task) are pooled into one entry per sweep id."""
    label: str
    domain: str
    runs: list[RunInfo]
    sweep: str | None = None

    @property
    def newest(self) -> RunInfo:
        return self.runs[-1]

    @property
    def pooled(self) -> bool:
        return self.sweep is not None

    def _ok(self) -> list[RunInfo]:
        return [r for r in self.runs if r.summarisable]

    @property
    def episodes(self) -> int | None:
        ok = self._ok()
        return sum(r.episodes or 0 for r in ok) if ok else None

    @property
    def successes(self) -> int | None:
        ok = self._ok()
        return sum(r.successes or 0 for r in ok) if ok else None

    @property
    def rate(self) -> float | None:
        return self.successes / self.episodes if self.episodes else None

    @property
    def mean_s(self) -> float | None:
        """Mean duration over successful episodes, pooled over the entry's runs."""
        pairs = [(r.mean_s, r.successes or 0) for r in self._ok() if r.mean_s is not None]
        total = sum(n for _, n in pairs)
        return sum(m * n for m, n in pairs) / total if total else (pairs[0][0] if pairs else None)

    @property
    def peak_force_n(self) -> float | None:
        peaks = [r.peak_force_n for r in self._ok() if r.peak_force_n is not None]
        return max(peaks) if peaks else None

    @property
    def success_times(self) -> list[float]:
        return [t for r in self._ok() for t in r.success_times]

    @property
    def episode_peaks(self) -> list[float]:
        return [f for r in self._ok() for f in r.episode_peaks]

    @property
    def total_s(self) -> float | None:
        """Time of all episodes; None unless every run recorded it."""
        times = [r.total_s for r in self._ok()]
        return sum(times) if times and all(times) else None

    @property
    def successes_per_min(self) -> float | None:
        return 60.0 * self.successes / self.total_s if self.total_s else None

    @property
    def outcomes(self) -> dict[str, int]:
        """Episodes by how they ended; `other` holds every ending with no known verdict."""
        out = {"success": self.successes or 0, "failure": 0, "timeout": 0, "aborted": 0}
        for r in self._ok():
            for k in ("failure", "timeout", "aborted"):
                out[k] += r.verdicts.get(k, 0)
        out["other"] = max(0, (self.episodes or 0) - sum(out.values()))
        return out

    @property
    def summarisable(self) -> bool:
        return bool(self._ok())


# ---------------------------------------------------------------------------
# Loading one run
# ---------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    out = []
    for ln in path.read_text().splitlines():
        if ln.strip():
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
    return out


def force_summary(episodes: list[dict]) -> dict | None:
    from rollouts.baselines.run_record import force_summary as fs
    return fs(episodes)


def _peak_from_npz(run_dir: Path) -> float | None:
    """Largest |F| in `force_profiles.npz` (numpy only), or None."""
    path = run_dir / "force_profiles.npz"
    if not path.is_file():
        return None
    peak = None
    with np.load(path) as z:
        for k in z.files:
            if k.startswith("ee_force_") and z[k].size:
                m = float(np.linalg.norm(z[k], axis=-1).max())
                peak = m if peak is None else max(peak, m)
    return peak


def _reach_from_hdf5(run_dir: Path) -> tuple[dict | None, str | None]:
    """(numbers, None) from episodes.hdf5 attrs, or (None, reason)."""
    path = run_dir / "episodes.hdf5"
    if not path.is_file():
        return None, "no summary or episodes.jsonl in manifest, and no episodes.hdf5"
    try:
        import h5py
    except ImportError:
        return None, "episodes.hdf5 present but h5py is not installed"
    names, ok, forces, times, total = [], [], [], [], []
    try:
        with h5py.File(path, "r") as f:
            grp = f["data"] if "data" in f else f
            for name in sorted(grp.keys()):
                attrs = grp[name].attrs
                names.append(name)
                if "success" in attrs:
                    ok.append(bool(attrs["success"]))
                if "ee_force_max_n" in attrs:
                    forces.append(float(attrs["ee_force_max_n"]))
                if "duration_s" in attrs:
                    total.append(float(attrs["duration_s"]))
                if bool(attrs.get("success", False)) and "duration_s" in attrs:
                    times.append(float(attrs["duration_s"]))
    except OSError as exc:
        return None, f"episodes.hdf5 unreadable: {exc}"
    if not names:
        return None, "episodes.hdf5 holds no episodes"
    if not ok:
        return None, "episodes.hdf5 episodes carry no success attr"
    return {"episodes": len(names), "successes": sum(ok), "names": names,
            "mean_s": sum(times) / len(times) if times else None,
            "peak": max(forces) if forces else None, "times": times, "forces": forces,
            "total_s": sum(total) if len(total) == len(names) else None}, None


def episode_names_of(run_dir: Path) -> list[str]:
    """Names of the episodes in `episodes.hdf5` (the pages `viz episode` writes are
    `episode_<name>.html`); empty without the file or h5py."""
    path = run_dir / "episodes.hdf5"
    if not path.is_file():
        return []
    try:
        import h5py
        with h5py.File(path, "r") as f:
            grp = f["data"] if "data" in f else f
            return sorted(grp.keys())
    except (ImportError, OSError):
        return []


def load_run(path: Path, manifest: dict) -> RunInfo:
    info = RunInfo(path=Path(path), manifest=manifest,
                   domain=runs.domain_of(manifest, path), label=config_label(manifest))
    s = manifest.get("summary") or {}
    eps = read_jsonl(info.path / "episodes.jsonl")
    # Per-episode values for the charts; empty when the run kept no episode file.
    info.success_times = [float(e["wall_time_s"]) for e in eps
                          if e.get("success") and e.get("wall_time_s") is not None]
    info.episode_peaks = [float(e["ee_force_n"]["max"]) for e in eps if e.get("ee_force_n")]
    if s.get("episodes") is not None:
        info.episodes, info.successes = int(s["episodes"]), int(s.get("successes") or 0)
        info.mean_s, info.median_s = s.get("mean_time_to_success_s"), s.get("median_time_to_success_s")
        info.force = s.get("ee_force_n")
        info.verdicts, info.total_s = s.get("verdicts") or {}, s.get("total_episode_time_s")
        info.peak_force_n = (info.force or {}).get("peak")
    elif eps:
        ok = [e for e in eps if e.get("success")]
        times = info.success_times
        info.verdicts = Counter(e.get("verdict") for e in eps)
        info.total_s = sum(e.get("wall_time_s") or 0.0 for e in eps)
        info.episodes, info.successes = len(eps), len(ok)
        info.mean_s = sum(times) / len(times) if times else None
        info.median_s = sorted(times)[len(times) // 2] if times else None
        info.force = force_summary(eps)
        info.peak_force_n = (info.force or {}).get("peak")
    else:
        got, reason = _reach_from_hdf5(info.path)
        if got is None:
            info.note = reason
            return info
        info.episodes, info.successes = got["episodes"], got["successes"]
        info.mean_s, info.peak_force_n = got["mean_s"], got["peak"]
        info.success_times, info.episode_peaks, info.total_s = got["times"], got["forces"], got["total_s"]
        info.episode_names = got["names"]
        return info
    if info.peak_force_n is None:
        info.peak_force_n = _peak_from_npz(info.path)
    info.episode_names = episode_names_of(info.path)
    return info


# ---------------------------------------------------------------------------
# Grouping
# ---------------------------------------------------------------------------

def _row_key(label: str) -> tuple:
    for i, prefix in enumerate(_ORDER):
        if label == prefix or label.startswith(prefix + " "):
            tail = label[len(prefix):].strip().rstrip("x")
            try:
                return (i, float(tail), label)
            except ValueError:
                return (i, 0.0, label)
    return (len(_ORDER), 0.0, label)


def group(infos: list[RunInfo]) -> list[Entry]:
    """Entries by (label, domain, sweep), oldest run first inside each. A run outside
    any sweep is its own entry's newest; a sweep's runs are pooled."""
    entries: dict[tuple, Entry] = {}
    for r in infos:
        key = (r.label, r.domain, r.sweep, None if r.sweep else r.name)
        entries.setdefault(key, Entry(r.label, r.domain, [], r.sweep)).runs.append(r)
    for e in entries.values():
        e.runs.sort(key=lambda r: r.name)
    return list(entries.values())


def rows_of(entries: list[Entry]) -> list[tuple[str, dict[str, list[Entry]]]]:
    """[(label, {domain: [entries, newest first]})] in sheet order. A configuration with
    several runs or sweeps in one domain lists them newest first; the first is shown."""
    by_label: dict[str, dict[str, list[Entry]]] = {}
    for e in entries:
        by_label.setdefault(e.label, {}).setdefault(e.domain, []).append(e)
    for doms in by_label.values():
        for lst in doms.values():
            lst.sort(key=lambda e: e.newest.name, reverse=True)
    return sorted(by_label.items(), key=lambda kv: _row_key(kv[0]))


# ---------------------------------------------------------------------------
# Text for the page
# ---------------------------------------------------------------------------

def _pct(rate) -> str:
    return "n/a" if rate is None else f"{100 * rate:.0f}%"


def row_subtitle(manifest: dict) -> str:
    method = (manifest.get("run") or {}).get("method") or "unknown"
    speed = (manifest.get("parameters") or {}).get("speed_up_times")
    if method == "multifast":
        return ("same dp, residual policy on"
                if (manifest.get("policy") or {}).get("residual_enabled")
                else "diffusion policy, no residual")
    if method in ("bspline", "sail") and isinstance(speed, (int, float)):
        return f"speed {speed:g}x"
    return f"method {method}"


def _short_path(path) -> str:
    parts = Path(str(path)).parts if path else ()
    if parts and parts[-1] == "pretrained_model" and len(parts) >= 4:
        return f"{parts[-4]}/step {parts[-2]}"
    return "/".join(parts[-3:]) if len(parts) > 3 else "/".join(parts)


def checkpoint_text(manifest: dict) -> str | None:
    pol = manifest.get("policy") or {}
    if pol.get("residual_enabled") and (pol.get("residual_policy") or {}).get("path"):
        return _short_path(pol["residual_policy"]["path"])
    for key in ("base_policy", "checkpoint"):
        c = pol.get(key) or {}
        if c.get("path"):
            return _short_path(c["path"])
        if c.get("sha256"):
            return f"sha {str(c['sha256'])[:12]}"
    return None


def command_text(manifest: dict) -> str | None:
    cmd = manifest.get("command")
    if cmd is None:
        sessions = manifest.get("sessions") or []
        cmd = (sessions[-1].get("command") if sessions else None)
    cmd = cmd or {}
    argv = cmd.get("argv")
    if argv:
        return " ".join(["python", *[str(a) for a in argv]] if str(argv[0]).endswith(".py")
                        else [str(a) for a in argv])
    return cmd.get("entry")


def provenance(run: RunInfo) -> dict:
    """The fields of a run's provenance line, each None when the manifest lacks it."""
    git = run.manifest.get("git") or {}
    commit = str(git["commit"])[:7] + (" dirty" if git.get("dirty") else "") if git.get("commit") else None
    return {"run": run.name, "commit": commit, "ckpt": checkpoint_text(run.manifest),
            "command": command_text(run.manifest), "status": run.manifest.get("status")}


def short_task(name: str) -> str:
    """`KITCHEN_SCENE9_turn_on_the_stove` -> `KS9 turn on the stove`."""
    for long, tag in (("KITCHEN_SCENE", "KS"), ("LIVING_ROOM_SCENE", "LR"), ("STUDY_SCENE", "SS")):
        if name.startswith(long):
            num, _, tail = name[len(long):].partition("_")
            return f"{tag}{num} {tail.replace('_', ' ')}"
    return name.replace("_", " ")


def task_of(run: RunInfo) -> str:
    env = run.manifest.get("environment") or {}
    return str(env.get("task") or run.path.parent.name)


def osc_columns(entry: Entry) -> dict:
    """kp / damping ratio / step limit of an entry's runs; `mixed` when they differ,
    None when no run recorded OSC."""
    from rollouts.baselines.run_record import osc_settings
    seen = [osc_settings((r.manifest.get("environment") or {})) for r in entry.runs]
    seen = [s for s in seen if s]
    if not seen:
        return {"kp": None, "damping_ratio": None, "step_limit_cm": None}
    out = {}
    for k in ("kp", "damping_ratio", "step_limit_cm"):
        vals = {s[k] for s in seen}
        out[k] = next(iter(vals)) if len(vals) == 1 else "mixed"
    return out


def task_table(entries: list[Entry]) -> tuple[list[str], list[tuple[str, dict[str, RunInfo]]]]:
    """(column labels, [(task, {label: run})]) over sweep entries; a task's cell is
    the newest run of that label."""
    labels = [lab for lab, _ in rows_of(entries)]
    tasks: dict[str, dict[str, RunInfo]] = {}
    for e in entries:
        for r in e.runs:
            cell = tasks.setdefault(task_of(r), {})
            if e.label not in cell or r.name > cell[e.label].name:
                cell[e.label] = r
    return labels, sorted(tasks.items())
