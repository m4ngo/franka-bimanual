"""`python -m runs migrate [--confirm] [--sysid-root DIR] [--add PATH --kind recordings --dataset ID]`."""

from __future__ import annotations

import os
from pathlib import Path

from .layout import data_root
from . import migrate as mg


def register(sub) -> None:
    p = sub.add_parser("migrate", help="move old output folders into the dated layout (dry run by default)")
    p.add_argument("--confirm", action="store_true", help="move the folders and write manifests")
    p.add_argument("--sysid-root", default="~/sysid/outputs", help="old sysid output root")
    p.add_argument("--add", metavar="PATH", help="move one recording folder (a LeRobot dataset)")
    p.add_argument("--kind", default=None, help="with --add: recordings")
    p.add_argument("--dataset", default=None, help="with --add: the dataset repo id")
    p.set_defaults(func=run)


def _rel(path: Path, root: Path) -> str:
    try:
        return str(Path(path).relative_to(root))
    except ValueError:
        return str(path)


def run(args) -> int:
    root = data_root(args.root)
    add = None
    if args.add:
        if args.kind != "recordings" or not args.dataset:
            print("--add needs --kind recordings and --dataset <repo id>")
            return 2
        try:
            add = mg._add_item(args.add, args.kind, args.dataset)
        except ValueError as exc:
            print(exc)
            return 2
    elif args.kind or args.dataset:
        print("--kind and --dataset go with --add")
        return 2
    items, ignored = mg.plan(root, None if add else Path(args.sysid_root).expanduser(), add)
    pairs = mg._move_pairs(items)
    print(f"migrate {'' if args.confirm else '(dry run) '}root={root}")
    todo = [it for it in items if not it.skip]
    for it in items:
        if it.skip:
            print(f"  SKIP {_rel(it.src, root)}: {it.skip}")
            continue
        pv = mg.preview(it, pairs)
        print(f"  {_rel(it.src, root)} -> {_rel(it.dst, root)}")
        if not args.confirm:
            print(f"      unrecovered: {', '.join(mg._unrecovered_preview(it)) or 'none'}")
            if pv["links"]:
                print(f"      {pv['links']} reuse symlink(s) will be rewritten")
            if pv["paths"]:
                print("      pipeline.json paths naming the old folder will be rewritten")
            for s in pv["unrewritten"]:
                print(f"      not rewritten (pipeline.json): {s}")
    for p in ignored:
        print(f"  not recognised, left alone: {p}")
    if not items:
        print("  nothing to migrate")
    if not args.confirm:
        print(f"{len(todo)} folder(s) would move; run again with --confirm to do it.")
        return 0
    result = mg.execute(items, pairs)
    print(f"moved {result['moved']}, skipped {len(items) - len(todo)}, failed {result['failed']}")
    return 1 if result["failed"] else 0
