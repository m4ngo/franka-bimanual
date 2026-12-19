"""`python -m runs begin` / `end`: run bookkeeping for shell wrappers (S3, S8)."""

from __future__ import annotations

import sys
from pathlib import Path

from .layout import KINDS
from .run import finish_session, new_run, resume_run, wrapper_command


def begin(args) -> int:
    try:
        command = wrapper_command()
        if args.resume:
            r = resume_run(args.kind, args.dataset, args.label, root=args.root, command=command)
        else:
            r = new_run(args.kind, args.dataset, args.label, moves_arm=args.moves_arm,
                        root=args.root, command=command)
    except (RuntimeError, FileNotFoundError, ValueError, FileExistsError) as exc:
        print(f"runs begin: {exc}", file=sys.stderr)
        return 1
    if args.resume and args.moves_arm and not r.manifest.get("moves_arm"):
        r.update(moves_arm=True)
    print(r.path)
    return 0


def status_for_exit(code: int) -> str:
    return "done" if code == 0 else "interrupted" if code == 130 else "failed"


def end(args) -> int:
    folder = Path(args.run).expanduser()
    status = status_for_exit(args.status_from_exit)
    reason = None if status == "done" else f"exit code {args.status_from_exit}"
    try:
        finish_session(folder, status, reason)
    except (OSError, ValueError) as exc:
        print(f"runs end: {exc}", file=sys.stderr)
        return 1
    return 0


def register(subparsers) -> None:
    b = subparsers.add_parser("begin", help="start (or resume) a run for a shell wrapper; prints its folder")
    b.add_argument("--kind", required=True, choices=KINDS)
    b.add_argument("--dataset", required=True)
    b.add_argument("--label", required=True)
    b.add_argument("--moves-arm", action="store_true")
    b.add_argument("--resume", action="store_true")
    b.set_defaults(func=begin)
    e = subparsers.add_parser("end", help="finish a run's latest session from a wrapper's exit code")
    e.add_argument("run", help="run folder")
    e.add_argument("--status-from-exit", type=int, required=True, metavar="CODE")
    e.set_defaults(func=end)
