"""`python -m viz sysid <dir> [--ref FILE]`: pages for a `sysid/run_sysid.py` run.

Each episode is drawn with the episode page, replay as the real side and the reference as the
sim side, plus the sysid sections from `<dir>/sweep.json` when it exists, and the aggregate page.
"""

from __future__ import annotations

import sys
from pathlib import Path


def add_arguments(parser) -> None:
    parser.add_argument("run", help="run_sysid.py run directory (with *_record_*.hdf5 or *.hdf5 replays)")
    parser.add_argument("--ref", default=None,
                        help="reference HDF5 (sim format); default: input_file in run.json")
    parser.add_argument("--out", default=None, help="folder for the pages (default: <run>/pages)")
    parser.add_argument("--fps", type=float, default=None, help="control rate (default: config)")


def _reference_file(run_dir: Path, ref) -> Path:
    import json

    if ref:
        return Path(ref).expanduser()
    meta = run_dir / "run.json"
    if meta.is_file():
        name = json.loads(meta.read_text()).get("input_file")
        if name and Path(name).is_file():
            return Path(name)
    raise FileNotFoundError("no reference file: pass --ref (run.json has no readable input_file)")


def load_items(run_dir: Path, ref_file: Path) -> list:
    """[(episode name, reference arrays, replay arrays)] matched by the `reference_episode` attr."""
    import h5py

    rec_files = sorted(p for p in run_dir.glob("*.hdf5") if "aggregate" not in p.name)
    items = []
    with h5py.File(ref_file, "r") as ref_f:
        group = ref_f[list(ref_f.keys())[0]]
        for path in rec_files:
            with h5py.File(path, "r") as f:
                if "data/episode_0" not in f:
                    continue
                ep = f["data/episode_0"]
                name = ep.attrs.get("reference_episode") or path.stem.split("record_", 1)[-1]
                if isinstance(name, bytes):
                    name = name.decode()
                if name not in group:
                    print(f"skipping {path.name}: reference episode {name!r} not in {ref_file}",
                          file=sys.stderr)
                    continue
                items.append((str(name), {k: group[name][k][:] for k in group[name]},
                              {k: ep[k][:] for k in ep}))
    return items


def run(args) -> int:
    import franka_config as fc
    from viz.sysid_sections import SWEEP_FILE, load_sweep, render_sysid_pages

    run_dir = Path(args.run).expanduser()
    try:
        items = load_items(run_dir, _reference_file(run_dir, args.ref))
        if not items:
            raise ValueError(f"no replay files matched the reference in {run_dir}")
        paths = render_sysid_pages(items, run_dir, args.fps or float(fc.control_fps()),
                                   sweep=load_sweep(run_dir / SWEEP_FILE), out_dir=args.out,
                                   argv=sys.argv)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for p in paths:
        print(p)
    return 0
