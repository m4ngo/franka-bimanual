"""`python -m runs show <run folder>`: the manifest, and the runs nested inside it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from .manifest import FILE, read_manifest


def nested_runs(folder: Path) -> list[Path]:
    """Folders below `folder` whose manifest names `folder` as its parent."""
    folder = folder.resolve()
    found = []
    for mf in sorted(folder.rglob(FILE)):
        sub = mf.parent
        if sub == folder:
            continue
        try:
            parent = read_manifest(mf).get("parent")
        except (OSError, ValueError):
            continue
        if parent and Path(parent).resolve() == folder:
            found.append(sub)
    return found


def run(args) -> int:
    folder = Path(args.run).expanduser()
    if folder.name == FILE:
        folder = folder.parent
    if not (folder / FILE).is_file():
        print(f"no manifest.json in {folder}", file=sys.stderr)
        return 1
    print(json.dumps(read_manifest(folder), indent=2))
    nested = nested_runs(folder)
    if nested:
        print("\nnested runs:")
        for sub in nested:
            m = read_manifest(sub)
            print(f"  {m.get('kind')}  {m.get('label')}  {m.get('status')}  {sub}")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("show", help="print a run's manifest and its nested runs")
    p.add_argument("run", help="run folder")
    p.set_defaults(func=run)
