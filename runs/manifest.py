"""Reading and writing `manifest.json`. Standard library only."""

from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

from .layout import dataset_segment

SCHEMA = 2
FILE = "manifest.json"


def jsonable(value):
    """Make a value writable: dataclasses, Paths, numpy scalars, enums."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if is_dataclass(value) and not isinstance(value, type):
        return jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    for attr in ("item", "tolist"):          # numpy scalars and arrays
        if hasattr(value, attr):
            try:
                return jsonable(getattr(value, attr)())
            except Exception:
                pass
    if hasattr(value, "value"):              # enums
        return jsonable(value.value)
    return str(value)


def manifest_path(path: str | Path) -> Path:
    p = Path(path).expanduser()
    return p if p.name.endswith(".json") else p / FILE


def write_manifest(path: str | Path, doc: dict) -> Path:
    """Atomic: write a temp file beside the manifest, then rename over it."""
    target = manifest_path(path)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(json.dumps(jsonable(doc), indent=2, sort_keys=False))
    tmp.replace(target)
    return target


def load_raw(path: str | Path) -> dict:
    return json.loads(manifest_path(path).read_text())


_V1_STATUS = {"completed": "done"}


def read_manifest(path: str | Path) -> dict:
    """Any manifest (schema 1 or 2, migrated or not) with schema 2's common fields.

    A schema-1 rollout manifest keeps its own sections (`run`, `environment`, ...)
    and gains top-level `status`, `reason`, `created_at`, `updated_at`,
    `finished_at`, `git` and `machine` taken from where schema 1 kept them.
    `status` `completed` reads as `done`.
    """
    doc = load_raw(path)
    if doc.get("schema") == SCHEMA:
        return doc
    run = doc.get("run") or {}
    env = doc.get("environment") or {}
    out = dict(doc)
    out["schema"] = doc.get("schema", 1)
    status = doc.get("status", run.get("status"))
    out["status"] = _V1_STATUS.get(status, status)
    out.setdefault("reason", run.get("reason"))
    out.setdefault("created_at", run.get("started_at"))
    out.setdefault("updated_at", run.get("updated_at"))
    out.setdefault("finished_at",
                   run.get("updated_at") if out["status"] not in (None, "running") else None)
    if "git" not in out and "git" in env:
        out["git"] = env["git"]
    if "machine" not in out and "machine" in env:
        out["machine"] = env["machine"]
    if run:
        out.setdefault("kind", "rollouts")
        out.setdefault("label", run.get("method"))
        out.setdefault("run_id", run.get("run_id"))
        repo = (doc.get("train_dataset") or {}).get("repo_id")
        if repo:
            out.setdefault("dataset", repo)
    return out


def _segment_dirs(kind_dir: Path, dataset):
    if not kind_dir.is_dir():
        return []
    if dataset is not None:
        seg = dataset_segment(dataset) if "/" in str(dataset) else str(dataset)
        return [kind_dir / seg]
    return sorted(p for p in kind_dir.iterdir() if p.is_dir())


def iter_runs(kind: str, dataset: str | None = None, kind_dir: str | Path | None = None):
    """Yield `(path, manifest)` for every run folder of a kind, oldest first.

    `dataset` is a dataset id or its `__` segment (default: every dataset).
    `kind_dir` is the kind directory itself (default `data_root() / kind`).
    Folders without a readable manifest are skipped. Ordered by folder name,
    which starts with the timestamp.
    """
    if kind_dir is None:
        from .layout import data_root
        kind_dir = data_root() / kind
    found = []
    for seg in _segment_dirs(Path(kind_dir).expanduser(), dataset):
        if not seg.is_dir():
            continue
        for run_dir in seg.iterdir():
            if run_dir.is_dir() and (run_dir / FILE).is_file():
                found.append(run_dir)
    for run_dir in sorted(found, key=lambda p: (p.name, p.parent.name)):
        try:
            yield run_dir, read_manifest(run_dir)
        except (OSError, ValueError):
            continue


def domain_of(manifest: dict, run_dir: str | Path | None = None) -> str:
    """`sim`, `real` or `unknown` for a run.

    `run.domain` if recorded; else `environment.physical_arm` means real,
    `environment.suite` or `environment.task` means sim; else a run folder
    whose `episodes.hdf5` has attribute `source = arm` is real (needs h5py).
    """
    run = manifest.get("run") or {}
    if run.get("domain") in ("sim", "real"):
        return run["domain"]
    env = manifest.get("environment") or {}
    if env.get("physical_arm"):
        return "real"
    if env.get("suite") or env.get("task"):
        return "sim"
    if run_dir is not None:
        h5 = Path(run_dir) / "episodes.hdf5"
        if h5.is_file():
            try:
                import h5py
            except ImportError:
                return "unknown"
            try:
                with h5py.File(h5, "r") as f:
                    src = f.attrs.get("source")
                if isinstance(src, bytes):
                    src = src.decode()
                if str(src) == "arm":
                    return "real"
            except OSError:
                pass
    return "unknown"
