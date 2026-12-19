"""Viz checks for `runs`: `out_folder` gives an explicit --out-dir a manifest too."""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from viz._eval_out import out_folder


def _status(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text())


def run(tmp_root: Path) -> None:
    ok = tmp_root / "explicit_ok"
    with out_folder(str(ok), "org/ds", "rollout_report") as out:
        assert out == ok and (out / "manifest.json").is_file()
        assert _status(out)["status"] == "running"
    m = _status(ok)
    assert m["status"] == "done" and m["kind"] == "eval", m
    assert m["dataset"] == "org/ds"

    bad = tmp_root / "explicit_bad"
    try:
        with out_folder(str(bad), "org/ds", "rollout_report"):
            raise ValueError("boom")
    except ValueError:
        pass
    assert _status(bad)["status"] == "failed"

    with out_folder(None, "org/ds", "rollout_report") as default:
        assert (default / "manifest.json").is_file()
    assert _status(default)["status"] == "done"
