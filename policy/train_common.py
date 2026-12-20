"""Shared by the two training entrypoints. stdlib-only: they run in the
workspace venv and hand the actual training to the baseline's interpreter."""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

import runs

logger = logging.getLogger("policy.train")

# Both upstreams crop 76 of an 84 px frame; the same fraction of whatever the
# converted file holds, so a full-resolution recording trains unshrunk.
CROP_FRACTION = 76 / 84


def crop_size(h: int, w: int) -> tuple[int, int]:
    return round(h * CROP_FRACTION), round(w * CROP_FRACTION)


def _require_dataset(source_repo_id: str | None) -> str:
    if not source_repo_id:
        raise SystemExit(
            "the HDF5 carries no source_repo_id (converted before the stamp existed); "
            "pass --output-dir, or reconvert with --source-repo-id"
        )
    return source_repo_id


def check_output(source_repo_id: str | None, override: Path | None) -> None:
    """Fail early when there is nowhere to put the run: no --output-dir and no id."""
    if override is None:
        _require_dataset(source_repo_id)


def preview_dir(source_repo_id: str | None, method: str) -> Path:
    """Where `begin_training` would put a run now, without creating it (dry runs)."""
    seg = runs.dataset_segment(_require_dataset(source_repo_id))
    return runs.data_root() / "training" / seg / f"{time.strftime('%Y%m%d_%H%M%S')}-{method}"


def begin_training(source_repo_id: str | None, override: Path | None, method: str, name: str,
                   inputs=()) -> tuple["runs.Run", Path]:
    """-> (run, output_dir) for one trainer invocation.

    No `override`: a new run `<root>/training/<dataset>/<ts>-<method>/`, which is the
    output dir; the trainer's own `<name>/<timestamp>/` folders go inside it.
    With `override` (--output-dir, e.g. a pipeline's run folder): that folder is
    the output dir and `<override>/<name>` gets a nested manifest (S13), so the
    pipeline's own manifest is never overwritten.
    """
    if override is not None:
        out = override.expanduser()
        run = runs.attach_run(out / name, "training", method, dataset=source_repo_id,
                              inputs=inputs, output_args=("--output-dir", str(override)))
        return run, out
    run = runs.new_run("training", _require_dataset(source_repo_id), method,
                       moves_arm=False, inputs=inputs)
    return run, run.path


def training_folders(source_repo_id: str, method: str) -> list[Path]:
    """Existing `<root>/training/<dataset>/<ts>-<method>/` folders, oldest first."""
    parent = runs.data_root() / "training" / runs.dataset_segment(source_repo_id)
    return sorted(p for p in parent.glob(f"[0-9]*_[0-9]*-{runs.dataset_segment(method)}") if p.is_dir())


def stream(cmd: list[str], cwd: Path, env: dict | None = None,
           watch: str | None = None, stdin_text: str | None = None) -> tuple[int, bool]:
    """Run, echoing output line by line; -> (returncode, whether `watch` appeared).

    `stdin_text` answers any prompt the child raises; nothing here is
    interactive, and a child blocked on input() would look like a hang.
    """
    logger.info("$ cd %s && %s", cwd, " ".join(cmd))
    seen = False
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    assert proc.stdout is not None and proc.stdin is not None
    proc.stdin.write(stdin_text or "")
    proc.stdin.close()
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if watch and watch in line:
                seen = True
    except KeyboardInterrupt:
        # Ctrl-C must stop the training, not just this wrapper.
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        raise
    return proc.wait(), seen
