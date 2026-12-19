#!/usr/bin/env python3
"""viz/rollout_summary.find_runs finds run folders with a manifest and ignores the rest.

Run: python tests/viz_tests/test_rollout_summary.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from viz import rollout_summary


def _make(root: Path, rel: str, manifest: bool = True) -> Path:
    d = root / rel
    d.mkdir(parents=True)
    if manifest:
        (d / "manifest.json").write_text(json.dumps({"run": {"method": "sail"}}))
    else:
        (d / "notes.txt").write_text("not a run")
    return d


def test_find_runs_groups_runs_by_task_and_ignores_non_runs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a1 = _make(root, "suite/task_a/20260101_000000-sail")
        a2 = _make(root, "suite/task_a/20260102_000000-bspline")
        b1 = _make(root, "suite/task_b/20260101_000000-sail")
        _make(root, "suite/task_a/empty_run", manifest=False)
        runs = rollout_summary.find_runs(root, None)
        assert set(runs) == {"suite/task_a", "suite/task_b"}, sorted(runs)
        assert runs["suite/task_a"] == [a1, a2]  # sorted, newest last
        assert runs["suite/task_b"] == [b1]


def test_find_runs_narrows_to_a_task_prefix_and_handles_missing():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make(root, "suite/task_a/run1")
        _make(root, "other/task_c/run1")
        runs = rollout_summary.find_runs(root, "suite")
        assert set(runs) == {"suite/task_a"}
        assert rollout_summary.find_runs(root, "nope") == {}

def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
