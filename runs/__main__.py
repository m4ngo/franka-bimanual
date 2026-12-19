"""`python -m runs <list|show|begin|end|rerun|migrate>`.

Each subcommand lives in `runs/cmd_<name>.py` and exposes `register(subparsers)`;
a module that does not exist is skipped. `--root` is added to every subcommand.
"""

from __future__ import annotations

import argparse
import importlib
import sys

COMMAND_MODULES = ("cmd_list", "cmd_show", "cmd_begin", "cmd_rerun", "cmd_migrate")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m runs", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in COMMAND_MODULES:
        try:
            module = importlib.import_module(f"runs.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"runs.{name}":
                raise
            continue
        module.register(sub)
    for p in sub.choices.values():
        if "--root" not in p._option_string_actions:
            p.add_argument("--root", default=None, help="data root (default: config / $FRANKA_DATA_ROOT)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
