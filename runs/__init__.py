"""Dated run folders with a manifest: `<root>/<kind>/<dataset>/<YYYYmmdd_HHMMSS>-<label>/`.

Standard library only at import time (the baseline venvs import it); `franka_config`
is imported inside `data_root()` alone. The tool is `python -m runs`.
"""

from .layout import KINDS, data_root, dataset_segment
from .manifest import domain_of, iter_runs, read_manifest
from .run import (Run, attach_run, command_block, finish_session, new_run, resume_run,
                  take_rerun_of, wrapper_command)

__all__ = [
    "KINDS", "Run", "attach_run", "command_block", "data_root", "dataset_segment",
    "domain_of", "finish_session", "iter_runs", "new_run", "read_manifest", "resume_run", "take_rerun_of",
    "wrapper_command",
]
