"""`python -m runs rerun <run folder> [--yes]` (S4)."""

from __future__ import annotations


def register(subparsers) -> None:
    p = subparsers.add_parser("rerun", help="repeat a run into a new folder, after listing what differs")
    p.add_argument("run", help="the run folder")
    p.add_argument("--yes", action="store_true",
                   help="skip the question (a run that moves the arm still asks)")
    p.set_defaults(func=_run)


def _run(args) -> int:
    from .rerun_plan import rerun
    return rerun(args.run, yes=args.yes)
