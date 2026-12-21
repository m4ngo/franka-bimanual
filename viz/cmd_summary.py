"""`python -m viz summary`: the summary sheet (`summary.html`), its PNGs and the stdout table.

    python -m viz summary --all                          # every run under the root
    python -m viz summary HuskyMango/pickup-bowl         # one training dataset
    python -m viz summary HuskyMango__pickup-bowl/20260924_170208-bspline   # one run
    python -m viz summary --sweep latest
    python -m viz summary --sweep sail_100_20 bsp_1x bsp_2x --out-dir ~/report
    python -m viz summary --runs <run dir> <run dir> --labels base residual

Reads the manifests the rollout entrypoints write (rollouts/baselines/ROLLOUT.md) and,
for reach runs without a summary, the attrs of `episodes.hdf5`. Only reads; nothing
touches the robot. The text table goes to stdout; the page
`summary.html` and its charts as PNGs for slides and Slack (`viz.summary_png`) go to
`<data root>/eval/<dataset>/<timestamp>-summary/` or `--out-dir`.
"""

from __future__ import annotations

import json
from pathlib import Path


def add_arguments(p) -> None:
    p.add_argument("task", nargs="?", default=None,
                   help="a training dataset id (HuskyMango/pickup-bowl) or its segment "
                        "(HuskyMango__pickup-bowl) under --root, or <segment>/<timestamp>-<method> "
                        "for one run")
    p.add_argument("--all", action="store_true", help="every task under the root")
    p.add_argument("--sweep", nargs="+", default=None,
                   help="only the rollouts tagged with these sweep ids (evaluate.py prints "
                        "them), pooled per configuration; 'latest' picks the newest on disk")
    p.add_argument("--runs", nargs="+", type=Path, default=None,
                   help="run directories as given, instead of searching --root")
    p.add_argument("--labels", nargs="+", default=None,
                   help="--runs only: a row name per run, default from the manifest")
    p.add_argument("--root", default=None, help="default <data root>/rollouts")
    p.add_argument("--json", action="store_true",
                   help="print the manifests as one JSON array instead of the table and page")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default <data root>/eval/<dataset>/<timestamp>-summary/")
    p.add_argument("--no-comparison", action="store_true",
                   help="with --sweep, leave out the methods table that compares the sweeps; "
                        "the per-sweep sections stay")


def _collect(args, root: Path) -> tuple[list[tuple[Path, dict]], str | None]:
    """([(run dir, manifest)], error). Newest last."""
    import runs

    if args.runs:
        items = []
        for d in args.runs:
            d = d.expanduser()
            try:
                items.append((d, runs.read_manifest(d / "manifest.json")))
            except (OSError, ValueError) as exc:
                return [], f"cannot read {d / 'manifest.json'}: {exc}"
        return items, None
    if args.all or not args.task:
        found = list(runs.iter_runs("rollouts", kind_dir=root))
    elif (root / args.task / "manifest.json").is_file():          # one run: <segment>/<run>
        p = root / args.task
        found = [(p, runs.read_manifest(p))]
    else:
        found = list(runs.iter_runs("rollouts", dataset=args.task, kind_dir=root))
    if not found:
        return [], f"no runs under {root / (args.task or '')}"
    if args.sweep:
        wanted = set()
        for name in args.sweep:
            if name == "latest":
                ids = {(m.get("run") or {}).get("sweep") for _, m in found} - {None}
                if not ids:
                    return [], ("no sweep-tagged runs on disk; only rollouts started through "
                                "rollouts.libero_sim.evaluate carry a sweep id")
                wanted.add(max(ids))
            else:
                wanted.add(name)
        found = [(p, m) for p, m in found if (m.get("run") or {}).get("sweep") in wanted]
        if not found:
            return [], f"no runs tagged {sorted(wanted)!r}"
    return found, None


def run(args) -> int:
    import runs
    from viz import summary as S
    from viz import summary_html, summary_text
    from viz._eval_out import dataset_of, out_folder

    if not (args.task or args.all or args.sweep or args.runs):
        print("name a task, or pass --all, --sweep <id> or --runs <dir...>")
        return 2
    if args.labels and not args.runs:
        print("--labels goes with --runs")
        return 2
    if args.labels and len(args.labels) != len(args.runs):
        print("--labels needs one name per run")
        return 2
    root = Path(args.root).expanduser() if args.root else runs.data_root() / "rollouts"
    if not args.runs and not root.is_dir():
        print(f"no rollouts yet: {root} does not exist")
        return 1
    items, error = _collect(args, root)
    if error:
        print(error)
        return 1

    if args.json:
        print(json.dumps([m for _, m in items], indent=2))
        return 0

    by_task: dict[str, list] = {}
    for path, m in items:
        by_task.setdefault(path.parent.name, []).append((path, m))
    for task in sorted(by_task):
        summary_text.render_task(task, by_task[task])
    for sweep in sorted({(m.get("run") or {}).get("sweep") for _, m in items} - {None}):
        summary_text.render_sweep(sweep, [(p, m) for p, m in items if (m.get("run") or {}).get("sweep") == sweep])
    print()

    infos = [S.load_run(p, m) for p, m in items]
    if args.labels:
        for info, label in zip(infos, args.labels):
            info.label = label
    inputs = [(f"run:{p.name}", p / "manifest.json") for p, _ in items]
    title = (f"Task: {args.task}" if args.task and not args.runs else
             f"Sweep: {', '.join(args.sweep)}" if args.sweep else
             "Runs" if args.runs else "All runs")
    source = str(root / "*/*/manifest.json") if not args.runs else "the given run folders"
    with out_folder(args.out_dir, dataset_of(items[0][1], items[0][0]), "summary", inputs) as out:
        for path in summary_html.write(title, infos, out, source,
                                       hide_methods=args.no_comparison and bool(args.sweep)):
            print(path)
    return 0
