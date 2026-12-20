"""The run folder of a homed recording (S3), shared by the two recorders.

Standard library plus `runs` only, so it imports without lerobot. The recorders
create the run just before the dataset and pass `<run>/dataset` to
`LeRobotDataset.create` / `.resume`.
"""

from __future__ import annotations


def open_recording_run(repo_id: str, resume: bool, root=None):
    """A new `recordings/<ds>/<ts>-record/` run, or with `resume` the newest one for
    that dataset (raises FileNotFoundError when there is none). `moves_arm` is true:
    every recording commands the arm. `resume_args` come from `FRANKA_RUN_RESUME_ARG`
    when a wrapper started this process, else from the recorder's own `--resume`."""
    import runs
    if resume:
        return runs.resume_run("recordings", repo_id, "record", root=root)
    return runs.new_run("recordings", repo_id, "record", moves_arm=True, root=root)
