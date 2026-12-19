"""Where an analysis tool writes by default: `<data root>/eval/<dataset>/<ts>-<tool>/`,
a run folder with a manifest naming what it read. Standard library plus `runs`."""

from __future__ import annotations

import contextlib
from pathlib import Path

import runs


def dataset_of(manifest: dict, run_dir: Path | None = None) -> str:
    """The training dataset of a rollout manifest (any schema), else its folder's dataset."""
    repo = (manifest.get("train_dataset") or {}).get("repo_id") or manifest.get("dataset")
    if repo:
        return str(repo)
    return Path(run_dir).parent.name if run_dir else "unknown"


@contextlib.contextmanager
def out_folder(explicit, dataset: str, label: str, inputs=()):
    """Yield the output folder. With `explicit` (an `--out-dir`) that folder is used
    as given, with a manifest attached; otherwise a new `eval/<dataset>/<ts>-<label>/` run is made and finished
    when the block ends."""
    if explicit:
        out = Path(explicit).expanduser()
        with runs.attach_run(out, "eval", label, dataset=dataset, moves_arm=False,
                             inputs=inputs, output_args=("--out-dir", str(out))) as run:
            yield run.path
        return
    with runs.new_run("eval", dataset, label, moves_arm=False, inputs=inputs) as run:
        yield run.path
