"""`python -m viz <subcommand>`: one command for every visualisation.

Each subcommand is a module `viz.cmd_<name>` with `add_arguments(parser)` and
`run(args) -> int`. A module is imported only when its subcommand is chosen, so
`python -m viz --help` needs nothing beyond the standard library.
"""

from __future__ import annotations

import argparse
import importlib
import sys

SUBCOMMANDS = {
    "episode": ("viz.cmd_episode", "one interactive page per episode of a run"),
    "sysid": ("viz.cmd_sysid", "sysid comparison pages and aggregate"),
    "convert": ("viz.cmd_convert", "build episodes.hdf5 for an older run from its dataset"),
    "latency": ("viz.cmd_latency", "policy latency page"),
    "pcd": ("viz.cmd_pcd", "overlay policy-input point clouds, real against sim"),
    "summary": ("viz.cmd_summary", "summary sheet and table over many runs"),
    "package": ("viz.cmd_package", "bundle the real evaluation into a folder and zip"),
    "collect": ("viz.cmd_collect", "gather sheets, tables and videos of a sweep"),
    "demos": ("viz.cmd_demos", "real demonstrations against LIBERO demonstrations"),
    "deviation": ("viz.cmd_deviation", "rollouts against the demos they learned from"),
    "coverage": ("viz.cmd_coverage", "coverage figure for one episode file"),
    "saturation": ("viz.cmd_saturation", "joint torque utilisation pages"),
    "stitch": ("viz.cmd_stitch", "side-by-side or stacked episode video clips"),
    "rerun": ("viz.cmd_rerun", "Rerun viewer of one recorded episode"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m viz", description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="subcommand", metavar="<subcommand>")
    for name, (_, text) in SUBCOMMANDS.items():
        sub.add_parser(name, help=text, add_help=False)
    return parser


def _load(name: str):
    """The module of one subcommand, or None when it is not built yet."""
    module = SUBCOMMANDS[name][0]
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as e:
        if e.name == module:
            return None
        raise


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in SUBCOMMANDS:
        parser = build_parser()
        if argv and not argv[0].startswith("-"):
            parser.error(f"unknown subcommand {argv[0]!r}")
        parser.parse_args(argv or ["--help"])
        return 0
    name = argv[0]
    module = _load(name)
    if module is None:
        print(f"subcommand {name} is not built yet", file=sys.stderr)
        return 2
    parser = argparse.ArgumentParser(prog=f"python -m viz {name}", description=SUBCOMMANDS[name][1])
    module.add_arguments(parser)
    return int(module.run(parser.parse_args(argv[1:])) or 0)
