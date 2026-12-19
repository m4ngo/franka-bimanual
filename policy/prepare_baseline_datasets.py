#!/usr/bin/env python3
"""One EE_POS recording -> three training-ready artifacts: sysid HDF5, SAIL
HDF5, B-Spline HDF5. See policy/README.md for what each one contains and why.

    python policy/prepare_baseline_datasets.py --source-repo-id sysid-8-28

Without --out-dir the files go to a new run, <data root>/training/<dataset>/<ts>-prep/.

All three converters read the same recording purely offline (parquet + the
recorded video, never the arm), so this is safe to run any time after a
recording finishes.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import runs
import policy.bspline_bridge.dataset as bspline_dataset
import policy.sail_bridge.dataset as sail_dataset
import sysid.lerobot_to_hdf5 as sysid_hdf5
from policy.common import parse_image_size

logger = logging.getLogger("prepare_baseline_datasets")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-repo-id", required=True,
                    help="dataset root, or a repo id resolved under the data root")
    p.add_argument("--out-dir", default=None, type=Path,
                    help="directory to write sysid.hdf5, sail.hdf5, bspline.hdf5 into; default a new "
                         "<data root>/training/<dataset>/<ts>-prep/ run")
    p.add_argument("--episodes", default=None, help="comma-separated episode indices, default all")
    p.add_argument("--trim-start", default="auto")
    p.add_argument("--max-trim", type=int, default=5)
    p.add_argument("--min-steps", type=int, default=20)
    p.add_argument("--no-images", action="store_true",
                    help="skip camera frames in the SAIL/B-Spline HDF5s (schema/shape checks only)")
    p.add_argument("--image-size", default=None,
                    help="WxH to resize the SAIL and B-Spline camera frames, e.g. 84x84. "
                         "Default keeps the recording's resolution; the file's size is "
                         "what both policies train and roll out at")
    p.add_argument("--skip", nargs="*", choices=["sysid", "sail", "bspline"], default=[],
                    help="artifacts to skip")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    episodes = {int(x) for x in args.episodes.split(",")} if args.episodes else None

    inputs = []
    try:
        from lerobot_robot_bimanual_franka.lerobot_source import resolve_root
        inputs.append(("source", resolve_root(args.source_repo_id), "dataset"))
    except (ImportError, FileNotFoundError):
        pass    # the converters resolve (and complain about) the recording themselves
    if args.out_dir is None:
        run = runs.new_run("training", args.source_repo_id, "prep", moves_arm=False, inputs=inputs)
        args.out_dir = run.path
    else:
        # An explicit folder (a pipeline's datasets/) keeps its place; it just gets a manifest (S13).
        run = runs.attach_run(args.out_dir, "training", "prep", dataset=args.source_repo_id,
                              inputs=inputs, output_args=("--out-dir", str(args.out_dir)))
    with run:
        return _convert(args, episodes, run)


def _convert(args, episodes, run) -> int:
    jobs = {
        "sysid": lambda: sysid_hdf5.convert(
            args.source_repo_id, args.out_dir / "sysid.hdf5", episodes=episodes,
            trim_start=args.trim_start, max_trim=args.max_trim, min_steps=args.min_steps,
        ),
        "sail": lambda: sail_dataset.convert(
            args.source_repo_id, args.out_dir / "sail.hdf5", episodes=episodes,
            source_repo_id=args.source_repo_id,
            trim_start=args.trim_start, max_trim=args.max_trim, min_steps=args.min_steps,
            include_images=not args.no_images,
            image_size=parse_image_size(args.image_size),
        ),
        "bspline": lambda: bspline_dataset.convert(
            args.source_repo_id, args.out_dir / "bspline.hdf5", episodes=episodes,
            source_repo_id=args.source_repo_id,
            trim_start=args.trim_start, max_trim=args.max_trim, min_steps=args.min_steps,
            include_images=not args.no_images,
            image_size=parse_image_size(args.image_size),
        ),
    }

    failed = []
    for name, job in jobs.items():
        if name in args.skip:
            continue
        logger.info("=== %s ===", name)
        if job() != 0:
            failed.append(name)

    if failed:
        logger.error("failed: %s", ", ".join(failed))
        run.finish("failed", f"failed: {', '.join(failed)}")
        return 1
    logger.info("wrote all requested artifacts to %s", args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
