"""Move run folders from the old output layout into the new one (S2).

`plan()` finds recognised old folders and says where each goes and what could be
recovered for its manifest. `execute()` moves them and writes the manifests. Nothing
unrecognised is touched, nothing is overwritten, nothing is deleted (a move is a move).
Standard library at import time; h5py and franka_config are used only if importable.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

from .layout import dataset_segment, stamp
from .manifest import FILE, SCHEMA, jsonable, load_raw, read_manifest, write_manifest

TS_NAME = re.compile(r"^(\d{8})_(\d{6})(?:[-_](.*))?$")
KNOWN_METHODS = ("sail", "bspline", "multifast", "diffusion", "dp", "pi05", "act", "libero")
PREP_FILES = ("sail.hdf5", "bspline.hdf5", "sysid.hdf5")
# Common fields (S7) that are listed in `migrated.unrecovered` when they come out null/empty.
CHECKED = ("dataset", "status", "created_at", "finished_at", "command", "git", "config",
           "inputs", "machine", "moves_arm")
LINK_DEPTH = 3


@dataclass
class Item:
    area: str
    src: Path
    kind: str
    ds_id: str | None
    label: str
    ts: str | None = None          # YYYYmmdd_HHMMSS
    name: str | None = None        # fixed destination folder name; else `<ts>-<label>`
    inside: str | None = None      # the source goes into the new folder under this name
    sidecars: list = field(default_factory=list)   # (source, name beside the new folder)
    existing: dict | None = None   # the manifest already in the folder
    recovered: dict = field(default_factory=dict)  # fields to set when the folder has none
    dst: Path | None = None
    skip: str | None = None
    report: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Small readers
# ---------------------------------------------------------------------------

def _mtime_ts(path: Path) -> str:
    return time.strftime("%Y%m%d_%H%M%S", time.localtime(path.stat().st_mtime))


def _iso(ts: str) -> str:
    return stamp(time.mktime(time.strptime(ts, "%Y%m%d_%H%M%S")))


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _h5_attrs(path: Path) -> dict:
    """Root attrs of an HDF5 file, strings decoded and a JSON `meta` parsed. {} if h5py
    is missing or the file cannot be read."""
    try:
        import h5py
        with h5py.File(path, "r") as fh:
            out = {}
            for k, v in fh.attrs.items():
                if isinstance(v, bytes):
                    v = v.decode("utf-8", "replace")
                elif hasattr(v, "item") and getattr(v, "shape", None) == ():
                    v = v.item()
                if isinstance(v, str) and v[:1] in "{[":
                    try:
                        v = json.loads(v)
                    except ValueError:
                        pass
                out[k] = v
            return out
    except Exception:
        return {}


def rig_for_arm(arm: str | None) -> str | None:
    """The rig profile that drives one physical arm: the default single-arm profile if
    it does, else the first profile whose only arm is that one. None if unknown."""
    if not arm:
        return None
    try:
        import franka_config as fc
        names = list(fc.profile_names())
        default = fc.default_single_arm_profile()
        order = ([default] if default in names else []) + [n for n in names if n != default]
        for n in order:
            if list(fc.profile(n).arms.values()) == [arm]:
                return n
    except Exception:
        pass
    return None


def _dirs(path: Path):
    try:
        return sorted(p for p in path.iterdir() if p.is_dir() and not p.is_symlink())
    except OSError:
        return []


# ---------------------------------------------------------------------------
# Finding old folders
# ---------------------------------------------------------------------------

def _nested_runs(root: Path, area: str, kind: str, ignored: list):
    """`<area>/<org>/<name>/<run>`: outputs (rollouts) and pipeline (training)."""
    for org in _dirs(root / area):
        for name in _dirs(org):
            for run in _dirs(name):
                rec = run / ("manifest.json" if area == "outputs" else "pipeline.json")
                m = TS_NAME.match(run.name)
                if not rec.is_file() and not m:
                    ignored.append(run)
                    continue
                doc = _json(rec) if rec.is_file() else None
                doc = doc if isinstance(doc, dict) else {}
                it = Item(area, run, kind, f"{org.name}/{name.name}", m.group(3) if m and m.group(3) else "unknown",
                          ts=m.group(1) + "_" + m.group(2) if m else _mtime_ts(run), name=run.name)
                if area == "outputs":
                    it.existing = _json(run / FILE) if (run / FILE).is_file() else None
                    repo = ((it.existing or {}).get("train_dataset") or {}).get("repo_id")
                    it.ds_id = repo or it.ds_id
                    meth = ((it.existing or {}).get("run") or {}).get("method")
                    it.label = meth or it.label
                else:
                    it.ds_id = doc.get("dataset") or it.ds_id
                    it.label = doc.get("name") or it.label
                    it.recovered = _pipeline_fields(doc)
                yield it


def _pipeline_fields(doc: dict) -> dict:
    out = {}
    if doc.get("created"):
        out["created_at"] = doc["created"]
    states = [s.get("state") for s in (doc.get("stages") or {}).values() if isinstance(s, dict)]
    if "failed" in states:
        out["status"] = "failed"
    elif states and all(s in ("done", "reused", "skipped") for s in states):
        out["status"] = "done"
    elif "stopped" in states:
        out["status"] = "interrupted"
    out["outputs"] = {"state_file": "pipeline.json"}
    return out


def _find_policies(root: Path, ignored: list):
    base = root / "policies"
    for a in _dirs(base):
        for b in _dirs(a):
            if b.name in KNOWN_METHODS:
                units, ds = [b], a.name
            else:
                units, ds = _dirs(b), f"{a.name}/{b.name}"
            for unit in units:
                yield Item("policies", unit, "training", ds, dataset_segment(unit.name),
                           ts=_mtime_ts(unit))
        ignored.extend(p for p in a.iterdir() if p.is_file())


def _find_policy_train(root: Path, ignored: list):
    """`policy/train/<type>_<repo>`; a repo id with a slash made `<type>_<org>/<name>`."""
    base = root / "policy" / "train"
    markers = ("checkpoints", "train_config.json", "wandb", "logs", "pretrained_model")
    for d in _dirs(base):
        typ, _, rest = d.name.partition("_")
        if not rest:
            ignored.append(d)
            continue
        runs = [(d, rest)]
        if not any((d / m).exists() for m in markers) and _dirs(d):
            runs = [(c, f"{rest}/{c.name}") for c in _dirs(d)]
        for folder, ds in runs:
            yield Item("policy/train", folder, "training", ds, dataset_segment(typ), ts=_mtime_ts(folder))


def _prep_dirs(folder: Path, depth: int = 0):
    if any((folder / n).is_file() for n in PREP_FILES):
        yield folder
    elif depth < 3:
        for sub in _dirs(folder):
            yield from _prep_dirs(sub, depth + 1)


def _find_baseline_prep(root: Path, ignored: list):
    base = root / "baseline_prep"
    for d in _prep_dirs(base) if base.is_dir() else ():
        ds = None
        for n in PREP_FILES:
            if (d / n).is_file():
                ds = _h5_attrs(d / n).get("source_repo_id") or ds
        yield Item("baseline_prep", d, "training", ds or d.relative_to(base).as_posix(), "prep",
                   ts=_mtime_ts(d))


def _find_analysis(root: Path, ignored: list):
    base = root / "analysis"
    if not base.is_dir():
        return
    for d in _dirs(base):
        m = re.match(r"^(.+)_real_eval_(\d{8})$", d.name)
        if m:
            it = Item("analysis", d, "eval", m.group(1), "real_eval", ts=m.group(2) + "_000000")
            zp = base / (d.name + ".zip")
            if zp.is_file():
                it.sidecars.append((zp, "zip"))
            yield it
            continue
        m = re.match(r"^(.+)_vs_.+$", d.name) or re.match(r"^(.+)_rollouts$", d.name)
        label = "compare" if "_vs_" in d.name else "rollouts"
        yield Item("analysis", d, "eval", m.group(1) if m else None, label if m else dataset_segment(d.name),
                   ts=_mtime_ts(d))
    ignored.extend(p for p in base.iterdir() if p.is_file()
                   and not (p.suffix == ".zip" and (base / p.stem).is_dir()))


def _rig_of(folder: Path) -> str | None:
    attrs = _h5_attrs(folder / "episodes.hdf5") if (folder / "episodes.hdf5").is_file() else {}
    meta = attrs.get("meta")
    arm = attrs.get("arm") or (meta.get("arm") if isinstance(meta, dict) else None)
    return rig_for_arm(arm)


def _find_ts_dirs(root: Path, area: str, label: str, ignored: list):
    for d in _dirs(root / area):
        m = TS_NAME.match(d.name)
        if m and not m.group(3):
            yield Item(area, d, "rollouts", _rig_of(d), label, ts=d.name, name=None)
        else:
            ignored.append(d)


def _find_real_traj(root: Path, ignored: list):
    for ds in _dirs(root / "real_traj"):
        for d in _dirs(ds):
            m = re.match(r"^(ep\d+|all)_(.+)_(\d{8}_\d{6})$", d.name)
            if m:
                yield Item("real_traj", d, "rollouts", ds.name, f"real_traj_{m.group(2)}", ts=m.group(3))
            else:
                ignored.append(d)


def _find_calib(root: Path, ignored: list):
    for f in sorted((root / "calib_check").glob("*")) if (root / "calib_check").is_dir() else ():
        m = re.match(r"^(\d{8}_\d{6})_(.+)\.html$", f.name)
        if f.is_file() and m:
            it = Item("calib_check", f, "calibration", None, "check", ts=m.group(1), inside=f.name)
            it.recovered = {"cameras": m.group(2)}
            yield it
        else:
            ignored.append(f)
    demo = root / "demo_images"
    if demo.is_dir() and not demo.is_symlink():
        yield Item("demo_images", demo, "calibration", None, "capture", ts=_mtime_ts(demo))


def _find_sysid(sysid_root: Path, ignored: list):
    if not sysid_root.is_dir():
        return
    for d in _dirs(sysid_root):
        m = TS_NAME.match(d.name)
        if m and m.group(3):
            rj = _json(d / "run.json") if (d / "run.json").is_file() else None
            rj = rj if isinstance(rj, dict) else {}
            args = rj.get("args") if isinstance(rj.get("args"), dict) else {}
            rig = args.get("rig") or args.get("rig_profile") or rig_for_arm(args.get("arm"))
            it = Item("sysid", d, "sysid", rig, m.group(3), ts=m.group(1) + "_" + m.group(2))
            it.recovered = _sysid_fields(rj)
            yield it
        elif (d / "ee_pose").is_dir():
            yield Item("sysid", d / "ee_pose", "sysid", d.name, "ee_pose", ts=_mtime_ts(d / "ee_pose"))
        else:
            ignored.append(d)


def _sysid_fields(rj: dict) -> dict:
    out = {}
    if rj.get("timestamp"):
        out["created_at"] = rj["timestamp"]
    if rj.get("hostname"):
        out["machine"] = {"host": rj["hostname"], "user": None}
    status = {"completed": "done", "aborted": "interrupted"}.get(rj.get("status"))
    if status:
        out["status"] = status
    return out


def _add_item(path: Path, kind: str, dataset: str) -> Item:
    if kind != "recordings":
        raise ValueError("--add moves a recording: pass --kind recordings")
    src = Path(path).expanduser()
    if not (src / "meta" / "info.json").is_file():
        raise ValueError(f"{src} is not a LeRobot dataset (no meta/info.json); nothing moved")
    return Item("add", src, "recordings", dataset, "record", ts=_mtime_ts(src), inside="dataset")


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

def plan(root: Path, sysid_root: Path | None, add: Item | None = None):
    """Returns (items, ignored). Every item has `dst` set, or `skip` saying why not."""
    root = Path(root).expanduser()
    ignored: list = []
    if add is not None:
        items = [add]
    else:
        items = []
        items += _nested_runs(root, "outputs", "rollouts", ignored)
        items += _nested_runs(root, "pipeline", "training", ignored)
        items += _find_policies(root, ignored)
        items += _find_policy_train(root, ignored)
        items += _find_baseline_prep(root, ignored)
        items += _find_analysis(root, ignored)
        items += _find_ts_dirs(root, "real_reach", "real_reach", ignored)
        items += _find_ts_dirs(root, "reach_residual", "reach_residual", ignored)
        items += _find_real_traj(root, ignored)
        items += _find_calib(root, ignored)
        if sysid_root:
            items += _find_sysid(Path(sysid_root).expanduser(), ignored)
    planned: set[Path] = set()
    for it in items:
        ds_seg = dataset_segment(it.ds_id) if it.ds_id else "unknown"
        parent = root / it.kind / ds_seg
        if root == it.src or it.src in root.parents:
            it.skip = "contains the data root"
            continue
        if it.name:                                       # fixed name: taken means skip
            dst = parent / it.name
        else:
            ts, n = it.ts, 0
            while True:                                   # made-up name: take the next free second
                dst = parent / f"{ts}-{dataset_segment(it.label)}"
                if dst not in planned and not dst.exists():
                    break
                ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(
                    time.mktime(time.strptime(ts, "%Y%m%d_%H%M%S")) + 1))
                n += 1
                if n > 500:
                    break
        if dst in planned or os.path.lexists(dst):
            it.skip = f"target exists: {dst}"
        it.dst = dst
        planned.add(dst)
    return items, ignored


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------

def _build_manifest(it: Item, old: Path, unrewritten: list) -> dict:
    ex = it.existing
    if ex is not None:                                    # schema 1 (or 2): keep, add what is missing
        doc = dict(ex)
        norm = read_manifest(it.src / FILE)
        for k, v in norm.items():
            doc.setdefault(k, v)
    else:
        doc = {"schema": SCHEMA}
    doc.setdefault("kind", it.kind)
    doc.setdefault("label", dataset_segment(it.label))
    doc.setdefault("run_id", it.dst.name)
    if doc.get("dataset") is None:
        doc["dataset"] = it.ds_id
    for k, v in it.recovered.items():
        if doc.get(k) is None:
            doc[k] = v
    created = doc.get("created_at")
    if created is None and it.ts:
        created = _iso(it.ts)
    doc["created_at"] = created
    try:
        mtime = stamp(it.dst.stat().st_mtime)
    except OSError:
        mtime = None
    doc["updated_at"] = doc.get("updated_at") or mtime
    for k in ("status", "reason", "finished_at", "command", "git", "config", "machine", "moves_arm"):
        doc.setdefault(k, None)
    if doc.get("inputs") is None:
        doc["inputs"] = []
        inputs_missing = True
    else:
        inputs_missing = False
    if it.area == "add":
        doc.setdefault("sessions", [])
    unrec = [k for k in CHECKED if doc.get(k) is None]
    if inputs_missing:
        unrec.append("inputs")
    migrated = {"from": str(old), "at": stamp(), "unrecovered": unrec}
    if unrewritten:
        migrated["unrewritten"] = unrewritten
    doc["migrated"] = migrated
    return doc


def _rewrite_strings(node, moved, unrewritten):
    if isinstance(node, str):
        for old, new in moved:
            if node == old or node.startswith(old + os.sep):
                return new + node[len(old):]
        if any(old in node for old, _ in moved) and node not in unrewritten:
            unrewritten.append(node)
        return node
    if isinstance(node, dict):
        return {k: _rewrite_strings(v, moved, unrewritten) for k, v in node.items()}
    if isinstance(node, list):
        return [_rewrite_strings(v, moved, unrewritten) for v in node]
    return node


def _move_pairs(items) -> list[tuple[str, str]]:
    pairs = []
    for it in items:
        if it.dst is None or it.skip or it.inside:
            continue
        for a, b in ((it.src, it.dst), (it.src.resolve(), it.dst.parent.resolve() / it.dst.name)):
            if (str(a), str(b)) not in pairs:
                pairs.append((str(a), str(b)))
    return pairs


def _link_fixes(old: Path, cur: Path, pairs) -> list[tuple[Path, str]]:
    """Symlinks under `cur` (the folder as it is now; `old` is where it was) whose target
    lay inside a moved folder: (link, new value). Relative stays relative."""
    fixes = []
    for dirpath, dirnames, filenames in os.walk(cur):
        depth = len(Path(dirpath).relative_to(cur).parts)
        for name in list(dirnames) + filenames:
            link = Path(dirpath) / name
            if not link.is_symlink():
                continue
            target = os.readlink(link)
            was_dir = old / link.parent.relative_to(cur)
            abs_t = os.path.normpath(target if os.path.isabs(target) else os.path.join(was_dir, target))
            for o, n in pairs:
                if abs_t == o or abs_t.startswith(o + os.sep):
                    new_abs = n + abs_t[len(o):]
                    new = new_abs if os.path.isabs(target) else os.path.relpath(new_abs, link.parent)
                    if new != target:
                        fixes.append((link, new))
                    break
        if depth >= LINK_DEPTH:
            dirnames[:] = []
        dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
    return fixes


def _pipeline_doc(folder: Path, pairs):
    """(new pipeline.json content or None, strings left unrewritten)."""
    pj = folder / "pipeline.json"
    doc = _json(pj) if pj.is_file() else None
    if not isinstance(doc, dict):
        return None, []
    unrew: list = []
    new = _rewrite_strings(doc, pairs, unrew)
    return (new if new != doc else None), unrew


# ---------------------------------------------------------------------------
# Running it
# ---------------------------------------------------------------------------

def preview(it: Item, pairs) -> dict:
    """What a dry run says about one item."""
    out = {"links": 0, "paths": 0, "unrewritten": []}
    if it.skip or it.inside:
        return out
    out["links"] = len(_link_fixes(it.src, it.src, pairs))
    new, unrew = _pipeline_doc(it.src, pairs)
    out["paths"] = 1 if new is not None else 0
    out["unrewritten"] = unrew
    return out


def _unrecovered_preview(it: Item) -> list[str]:
    old = it.src
    doc = _build_manifest(it, old, [])
    return doc["migrated"]["unrecovered"]


def _move(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    try:
        os.rename(src, dst)
    except OSError:
        shutil.move(str(src), str(dst))


def execute(items, pairs, log=print) -> dict:
    """Move every item that is not skipped and write its manifest. Returns counts."""
    moved, failed = [], []
    for it in items:
        if it.skip or it.dst is None:
            continue
        try:
            old = it.src
            if it.inside is None:
                _move(it.src, it.dst)
                folder = it.dst
            else:
                it.dst.mkdir(parents=True, exist_ok=False)
                _move(it.src, it.dst / it.inside)
                folder = it.dst
            for side, tag in it.sidecars:
                target = it.dst.parent / (it.dst.name + "." + tag)
                if not os.path.lexists(target):
                    _move(side, target)
            moved.append((it, old, folder))
        except OSError as exc:
            failed.append((it, str(exc)))
            log(f"  FAILED {it.src}: {exc}")
    for it, old, folder in moved:
        for link, new in _link_fixes(old, folder, pairs):
            tmp = link.with_name(link.name + ".migrate-tmp")
            os.symlink(new, tmp)
            os.replace(tmp, link)
        unrew: list = []
        new_pj, unrew = _pipeline_doc(folder, pairs)
        if new_pj is not None:
            pj = folder / "pipeline.json"
            tmp = pj.with_name(pj.name + ".tmp")
            tmp.write_text(json.dumps(new_pj, indent=2))
            tmp.replace(pj)
        it.existing = _json(folder / FILE) if it.inside is None and (folder / FILE).is_file() else None
        if it.inside is None and (folder / FILE).is_file() and it.existing is None:
            log(f"  note: {folder / FILE} is not valid JSON; left as is")
            continue
        it.src = folder if it.inside is None else folder / it.inside
        doc = _build_manifest(it, old, unrew)
        write_manifest(folder, doc)
    return {"moved": len(moved), "failed": len(failed)}
