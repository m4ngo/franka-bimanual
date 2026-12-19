"""setup_guard (rollouts/baselines/rollout_common.py): a setup failure finishes the run.

rollout_common imports lerobot, so the function is lifted out of the source by ast.
"""

from __future__ import annotations

import ast
import contextlib
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent / "rollouts/baselines/rollout_common.py"


def _load():
    node = next(n for n in ast.parse(SRC.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "setup_guard")
    ns = {"contextlib": contextlib}
    exec(compile(ast.Module([node], []), str(SRC), "exec"), ns)
    return ns["setup_guard"]


class _Record:
    def __init__(self):
        self.calls = []

    def finish(self, status, reason=None):
        self.calls.append((status, reason))


def run(tmp_root: Path) -> None:
    guard = _load()
    rec = _Record()
    with guard(rec):
        pass
    assert rec.calls == [], rec.calls

    rec = _Record()
    try:
        with guard(rec):
            raise RuntimeError("no robot")
    except RuntimeError:
        pass
    else:
        raise AssertionError("exception was swallowed")
    assert rec.calls == [("failed", "RuntimeError: no robot")], rec.calls

    rec = _Record()
    try:
        with guard(rec):
            raise KeyboardInterrupt
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("interrupt was swallowed")
    assert rec.calls[0][0] == "interrupted", rec.calls
