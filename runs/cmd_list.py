"""`python -m runs list`: one line per run, newest first (S8)."""

from __future__ import annotations

import os
import re
import socket
import sys
from pathlib import Path

from .layout import KINDS, data_root, dataset_segment
from .manifest import FILE, read_manifest

_STAMP = re.compile(r"^(\d{8})_(\d{6})-")


def pid_alive(pid) -> bool:
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return False
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def effective_status(manifest: dict) -> str:
    """`running` shows as `interrupted?` when it was started on this machine and its
    process is gone."""
    status = manifest.get("status") or "unknown"
    if status != "running":
        return status
    host = (manifest.get("machine") or {}).get("host")
    sessions = manifest.get("sessions")
    command = (sessions[-1].get("command") if sessions else None) or manifest.get("command") or {}
    pid = command.get("pid")
    if host == socket.gethostname() and pid is not None and not pid_alive(pid):
        return "interrupted?"
    return status


def _short_commit(manifest: dict) -> str:
    git = manifest.get("git") or {}
    commit = git.get("commit")
    if not commit:
        return "-"
    return commit[:7] + ("+dirty" if git.get("dirty") else "")


def _folder_time(name: str) -> str:
    m = _STAMP.match(name)
    if not m:
        return "-"
    d, t = m.groups()
    return f"{d[:4]}-{d[4:6]}-{d[6:]} {t[:2]}:{t[2:4]}:{t[4:]}"


def scan(root: Path, kind=None, dataset=None):
    """Yield `(kind, dataset_segment, run_folder)` for exactly `<root>/<kind>/<ds>/<run>/`."""
    for k in KINDS:
        if kind and k != kind:
            continue
        kdir = root / k
        if not kdir.is_dir():
            continue
        for ds in sorted(kdir.iterdir()):
            if not ds.is_dir() or (dataset and ds.name != dataset_segment(dataset)):
                continue
            for run in sorted(ds.iterdir()):
                if run.is_dir():
                    yield k, ds.name, run


def rows(root: Path, kind=None, dataset=None, since=None, status=None):
    out = []
    for k, ds, folder in scan(root, kind, dataset):
        when = _folder_time(folder.name)
        if since and (when == "-" or when[:10] < since):
            continue
        label = folder.name.split("-", 1)[1] if _STAMP.match(folder.name) else folder.name
        if (folder / FILE).is_file():
            try:
                m = read_manifest(folder)
                shown = effective_status(m)
                commit = _short_commit(m)
            except (OSError, ValueError):
                shown, commit = "no manifest", "-"
        else:
            shown, commit = "no manifest", "-"
        if status and status not in (shown, shown.rstrip("?")):
            continue
        out.append((folder.name, [when, k, ds, label, shown, commit, str(folder)]))
    out.sort(key=lambda r: r[0], reverse=True)
    return [r for _, r in out]


def run(args) -> int:
    found = rows(data_root(args.root), args.kind, args.dataset, args.since, args.status)
    if args.limit is not None:
        found = found[: args.limit]
    for r in found:
        print("  ".join(r))
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("list", help="list runs, newest first")
    p.add_argument("--kind", choices=KINDS)
    p.add_argument("--dataset")
    p.add_argument("--since", metavar="YYYY-MM-DD")
    p.add_argument("--status")
    p.add_argument("--limit", type=int)
    p.set_defaults(func=run)
