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
