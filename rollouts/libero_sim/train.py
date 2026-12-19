#!/usr/bin/env python3
"""Train SAIL and B-Spline on the converted LIBERO tasks, one policy per task.

    python -m rollouts.libero_sim.train ~/franka_data/training/libero_90/<ts>-prep \
        --tasks-file rollouts/libero_sim/teacher_tasks.txt --steps 100000

A loop, not a new trainer: each task's HDF5 is handed to the unchanged
`policy.{sail,bspline}_bridge.train` as a subprocess, so the sim and the
hardware policies are trained by exactly the same code. Both trainers derive
their output directory from the id the converter stamped on the file, so each
training is a run `~/franka_data/training/<suite>__task_<i>/<ts>-<backend>/` (the
checkpoints are under its `<backend>/` folder) without an --output-dir here.

Tasks are named by their index in the suite (`--tasks 9 29`), or by directory.

A task that already holds a checkpoint is skipped, so an interrupted sweep is
resumed by running the same command again (--retrain overrides that). With
--resume, an unfinished training continues from its newest checkpoint instead
of starting over.
"""

from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]

from policy import diffusion_recipe  # noqa: E402
from rollouts.libero_sim import sim_env  # noqa: E402
from rollouts.baselines.run_record import read_source_repo_id  # noqa: E402
from policy.train_common import training_folders  # noqa: E402
from rollouts.baselines.run_record import _safe_segment  # noqa: E402

logger = logging.getLogger("baselines.libero.train")

BACKENDS = ("sail", "bspline")
# Where each trainer leaves the file its rollout takes as --ckpt, under its run folder.
_CKPT_GLOB = {"sail": "sail/*/models/model_epoch_*.pth",
              "bspline": "bspline/*/checkpoints/latest.ckpt"}
# What each trainer's --resume takes, from that checkpoint.
_RESUME_FROM = {"sail": lambda ckpt: ckpt,
                "bspline": lambda ckpt: ckpt.parent.parent}


def policies_root() -> Path | None:
    """`$FRANKA_POLICIES_ROOT`: the cluster jobs set it, so Tillicum keeps its own
    `<root>/<suite>/task_<i>/<backend>/` layout (what sync.sh fetch reads) and never
    asks for the workstation's data root. Unset on the workstation."""
    env = os.environ.get("FRANKA_POLICIES_ROOT")
    return Path(env).expanduser() if env else None


def backend_dirs(hdf5: Path, backend: str) -> list[Path]:
    """Output directories of this task's `backend` trainings, newest first, from the id
    the converter stamped on the file: `training/<suite>__task_<i>/<ts>-<backend>/`
    runs, or with FRANKA_POLICIES_ROOT the one `<root>/<suite>/task_<i>/`. The
    trainer's own `<backend>/<ts>/` folders sit inside either."""
    repo_id = read_source_repo_id(hdf5)
    if not repo_id:
        return []
    root = policies_root()
    if root is not None:
        return [root / _safe_segment(repo_id)]
    return training_folders(repo_id, backend)[::-1]


def _marker_in(out: Path, backend: str) -> Path:
    # The cluster layout keeps the marker where it always was, in `<task>/<backend>/`.
    return (out / backend if policies_root() is not None else out) / ".trained.json"


def checkpoint_for(hdf5: Path, backend: str) -> Path | None:
    """The newest checkpoint this task's `backend` policy already has, if any."""
    found = [c for d in backend_dirs(hdf5, backend) for c in glob.glob(str(d / _CKPT_GLOB[backend]))]
    return Path(max(found, key=os.path.getmtime)) if found else None


def marker_for(hdf5: Path, backend: str) -> Path | None:
    """Where a FINISHED training records the budget it finished: in the newest run
    that has one, else where the newest run would put it.

    The skip test cannot be "a checkpoint exists": both trainers checkpoint
    periodically, so an interrupted run leaves an early one behind and the task
    would be skipped as done and then rolled out half-trained.
    """
    dirs = backend_dirs(hdf5, backend)
    if not dirs:
        return None
    return next((m for m in (_marker_in(d, backend) for d in dirs) if m.is_file()),
                _marker_in(dirs[0], backend))


def finished_steps(hdf5: Path, backend: str) -> int | None:
    marker = marker_for(hdf5, backend)
    if marker is None or not marker.is_file():
        return None
    try:
        return int(json.loads(marker.read_text())["steps"])
    except Exception:
        return None


def trained_on_other_recipe(hdf5: Path, backend: str) -> bool:
    """A finished training whose marker predates, or differs from, the shared diffusion recipe."""
    marker = marker_for(hdf5, backend)
    if marker is None or not marker.is_file():
        return False
    try:
        return json.loads(marker.read_text()).get("recipe") != diffusion_recipe.fingerprint()
    except Exception:
        return True


def mark_finished(hdf5: Path, backend: str, steps: int | None, ckpt: Path | None) -> None:
    # The run that holds the newest checkpoint (<run>/<backend>/<ts>/<models|checkpoints>/<file>);
    # a --resume continues in the run it started from, not the newest folder.
    marker = _marker_in(ckpt.parents[3], backend) if ckpt is not None else marker_for(hdf5, backend)
    if marker is None:
        return
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps({
        "steps": steps, "backend": backend, "dataset": str(hdf5),
        "checkpoint": str(ckpt) if ckpt else None,
        "recipe": diffusion_recipe.fingerprint(),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }, indent=2))


def converted(task_dir: Path) -> bool:
    return any((task_dir / f"{b}.hdf5").is_file() for b in BACKENDS)


def prep_suite(prep_dir: Path) -> str:
    """The LIBERO suite `rollouts.libero_sim.dataset` stamped on this directory's tasks."""
    import h5py

    found = set()
    for d in filter(converted, prep_dir.iterdir()):
        hdf5 = next(d / f"{b}.hdf5" for b in BACKENDS if (d / f"{b}.hdf5").is_file())
        with h5py.File(hdf5, "r") as f:
            found.add(str(f["data"].attrs.get("libero_suite", "")))
    if len(found) != 1 or "" in found:
        raise SystemExit(f"{prep_dir} should hold one LIBERO suite's tasks, found "
                         f"{sorted(found) or 'none'}")
    return found.pop()


def _index_order(task_dir: Path) -> tuple:
    # task_2 before task_10; name-tagged directories after, by name.
    index = sim_env.tag_index(task_dir.name)
    return (index is None, index or 0, task_dir.name)


def task_dirs(prep_dir: Path, names: list[str] | None) -> list[Path]:
    """Converted task directories by index (`9`), tag (`task_9`) or directory
    name; every one when `names` is empty.

    libero_90 was converted before tasks were filed by index, so its directories
    carry the task's name. An index finds those through the suite's own order.
    """
    if not names:
        return sorted(filter(converted, prep_dir.iterdir()), key=_index_order)
    suite = None
    found, missing = [], []
    for n in names:
        d = prep_dir / n
        index = sim_env.tag_index(n)
        if not converted(d) and index is not None:
            d = prep_dir / sim_env.task_tag(index)
            if not converted(d):
                suite = suite or prep_suite(prep_dir)
                d = prep_dir / sim_env.task_names(suite)[sim_env.resolve_task(suite, n)]
        if converted(d):
            found.append(d)
        else:
            missing.append(n)
    if missing:
        raise SystemExit(f"not converted under {prep_dir}: {', '.join(missing)}")
    return found


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prep_dir", type=Path,
                   help="directory of <task>/{sail,bspline}.hdf5 from rollouts.libero_sim.dataset")
    p.add_argument("--backend", nargs="+", choices=BACKENDS, default=list(BACKENDS))
    p.add_argument("--tasks", nargs="+", default=None,
                   help="task indices in the suite (9), their tags (task_9) or directory "
                        "names; default every converted task")
    p.add_argument("--tasks-file", type=Path, default=None,
                   help="one task per line, as for --tasks; '#' comments ignored")
    p.add_argument("--steps", type=int, default=None,
                   help="gradient-step budget per policy; both trainers take it, so the "
                        "two are trained equally long")
    p.add_argument("--retrain", action="store_true", help="train even if a checkpoint exists")
    p.add_argument("--resume", action="store_true",
                   help="continue an unfinished training (checkpoints, no .trained.json) from its "
                        "newest checkpoint instead of starting over")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--log-dir", type=Path, default=None,
                   help="per-task logs; default <prep_dir>/train_logs")
    p.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                   help="everything after this is passed to each trainer")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)

    names = list(args.tasks or [])
    if args.tasks_file:
        names += [ln.split("#")[0].strip() for ln in args.tasks_file.read_text().splitlines()
                  if ln.split("#")[0].strip()]
    tasks = task_dirs(args.prep_dir, names or None)
    log_dir = args.log_dir or (args.prep_dir / "train_logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    jobs = [(d, b) for d in tasks for b in args.backend]
    logger.info("%d task(s) x %d backend(s) = %d training runs; logs in %s",
                len(tasks), len(args.backend), len(jobs), log_dir)

    failed, skipped, trained = [], 0, 0
    for i, (task_dir, backend) in enumerate(jobs, 1):
        hdf5 = task_dir / f"{backend}.hdf5"
        label = f"{task_dir.name}/{backend}"
        if not hdf5.is_file():
            logger.warning("[%d/%d] %s: no %s, skipping", i, len(jobs), label, hdf5.name)
            failed.append(f"{label} (no dataset)")
            continue
        stale = trained_on_other_recipe(hdf5, backend)
        if stale and not args.retrain:
            logger.info("[%d/%d] %s: trained on an earlier diffusion recipe; training it again",
                        i, len(jobs), label)
        done = None if args.retrain or stale else finished_steps(hdf5, backend)
        if done is not None and (args.steps is None or done >= args.steps):
            logger.info("[%d/%d] %s: already trained to %s steps (%s)", i, len(jobs),
                        label, done, checkpoint_for(hdf5, backend))
            skipped += 1
            continue

        cmd = [sys.executable, "-m", f"policy.{backend}_bridge.train", str(hdf5)]
        if policies_root() is not None:
            # An explicit --output-dir: the trainer never asks for the data root.
            cmd += ["--output-dir", str(backend_dirs(hdf5, backend)[0])]
        if args.steps is not None:
            cmd += ["--steps", str(args.steps)]
        resumable = args.resume and not args.retrain and not stale and done is None
        partial = checkpoint_for(hdf5, backend) if resumable else None
        if partial is not None:
            cmd += ["--resume", str(_RESUME_FROM[backend](partial))]
        cmd += list(args.extra)
        if args.dry_run:
            logger.info("[%d/%d] %s: %s", i, len(jobs), label, " ".join(cmd))
            continue

        log = log_dir / f"{task_dir.name}.{backend}.log"
        logger.info("[%d/%d] %s -> %s", i, len(jobs), label, log)
        t0 = time.time()
        with open(log, "w") as fh:
            rc = subprocess.call(cmd, cwd=str(_REPO_ROOT), stdout=fh, stderr=subprocess.STDOUT)
        mins = (time.time() - t0) / 60
        if rc != 0:
            logger.error("   failed (exit %d) after %.1f min; see %s", rc, mins, log)
            failed.append(label)
            continue
        trained += 1
        ckpt = checkpoint_for(hdf5, backend)
        mark_finished(hdf5, backend, args.steps, ckpt)
        logger.info("   done in %.1f min -> %s", mins, ckpt)

    logger.info("trained %d, skipped %d, failed %d", trained, skipped, len(failed))
    for f in failed:
        logger.error("  failed: %s", f)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
