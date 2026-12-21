"""`python -m viz convert <run> [--force]`: episodes.hdf5 for a run that has only dataset/."""

from __future__ import annotations

import sys


def add_arguments(parser) -> None:
    parser.add_argument("run", help="run folder holding dataset/ and manifest.json")
    parser.add_argument("--force", action="store_true",
                        help="rebuild episodes.hdf5 (and the companion file) when they exist")


def run(args) -> int:
    from viz.convert import ConvertError, convert_run

    try:
        names = convert_run(args.run, force=args.force)
    except ConvertError as e:
        print(f"viz convert: {e}", file=sys.stderr)
        return 1
    print(f"wrote {len(names)} episode(s) into {args.run}: {', '.join(names)}")
    return 0
