#!/usr/bin/env python3
"""Offline check of the `runs` package: run folders, manifests, the `python -m runs` tool.

    PYTHONPATH=<repo> python tests/runs_tests/check_runs_offline.py

Loads every sibling `tests/runs_tests/_runs_check_*.py` and calls its `run(tmp_root)` under a fresh
temporary data root (`FRANKA_DATA_ROOT` points at it); an assert failing in a module
fails the check. No robot, no lerobot, no franka_config needed.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> int:
    modules = sorted(HERE.glob("_runs_check_*.py"))
    if not modules:
        print("check_runs_offline: no _runs_check_*.py modules found")
        return 1
    failed = 0
    for path in modules:
        tmp = Path(tempfile.mkdtemp(prefix="runs-check-"))
        saved = dict(os.environ)
        os.environ["FRANKA_DATA_ROOT"] = str(tmp)
        try:
            load(path).run(tmp)
            print(f"  ok   {path.stem}")
        except Exception:
            failed += 1
            print(f"  FAIL {path.stem}")
            traceback.print_exc()
        finally:
            os.environ.clear()
            os.environ.update(saved)
            shutil.rmtree(tmp, ignore_errors=True)
    if failed:
        print(f"check_runs_offline: {failed} of {len(modules)} modules failed")
        return 1
    print(f"check_runs_offline: ok ({len(modules)} modules)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
