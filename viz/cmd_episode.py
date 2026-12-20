"""`python -m viz episode <run> [--episode NAME] [--out DIR]`: one page per episode of a run."""

from __future__ import annotations

import sys


def add_arguments(parser) -> None:
    parser.add_argument("run", help="run folder (or its episodes.hdf5)")
    parser.add_argument("--episode", default=None, help="only this episode (name or number)")
    parser.add_argument("--out", default=None, help="folder for the pages (default: the run folder)")


def run(args) -> int:
    from viz.episode_files import find_main_dir
    from viz.page import render_run_pages

    try:
        paths = render_run_pages(find_main_dir(args.run), out_dir=args.out, episode=args.episode)
    except (ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in paths:
        print(p)
    return 0
