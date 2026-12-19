"""The run folder every sysid tool writes into (S5): `sysid/<rig or ds>/<ts>-<label>/`
under the data root, with a manifest. An explicit output flag still wins and the folder
it names gets a manifest too (`runs.attach_run`, nested under an enclosing run if any).

Importing this needs only `runs`; the data root is resolved when a run is opened.
"""

from __future__ import annotations

import atexit
import sys
import time
from pathlib import Path

import runs


_LAST_ERROR: list = []


def _remember_error(kind, value, tb, _hook=sys.excepthook) -> None:
    _LAST_ERROR[:] = [(kind, value)]
    _hook(kind, value, tb)


def _guard(run: runs.Run) -> runs.Run:
    """Finish `run` as failed or interrupted if the process ends with it still `running`
    (an exception during setup or a hardware connect, before the tool's own finish)."""
    if sys.excepthook is not _remember_error:
        sys.excepthook = _remember_error

    def _close() -> None:
        if run.manifest.get("status") != "running":
            return
        if _LAST_ERROR:
            kind, value = _LAST_ERROR[0]
            status = "interrupted" if issubclass(kind, KeyboardInterrupt) else "failed"
            run.finish(status, f"{kind.__name__}: {value}")
        else:
            run.finish("failed", "exited before the run finished")

    atexit.register(_close)
    return run


def open_run(label: str, dataset: str, *, moves_arm: bool, out=None, out_root=None,
             inputs=(), output_args=()) -> runs.Run:
    """`out` names the run folder itself, `out_root` its parent (a dated
    `<ts>-<label>` folder is made inside it); with neither, a new dated folder under
    the data root. `moves_arm` is true only when a real-arm backend is driven."""
    return _guard(_open(label, dataset, moves_arm, out, out_root, inputs, output_args))


def _open(label, dataset, moves_arm, out, out_root, inputs, output_args) -> runs.Run:
    if out:
        return runs.attach_run(Path(out).expanduser(), "sysid", label, dataset=dataset,
                               moves_arm=moves_arm, inputs=inputs, output_args=output_args)
    if out_root:
        path = Path(out_root).expanduser() / f"{time.strftime('%Y%m%d_%H%M%S')}-{label}"
        return runs.attach_run(path, "sysid", label, dataset=dataset, moves_arm=moves_arm,
                               inputs=inputs, output_args=output_args)
    return runs.new_run("sysid", dataset, label, moves_arm=moves_arm, inputs=inputs,
                        output_args=output_args)
