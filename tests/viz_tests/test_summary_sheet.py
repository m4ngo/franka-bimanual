#!/usr/bin/env python3
"""The summary sheet (viz/summary*.py, `python -m viz summary`): row labels, sim/real
placement, the domain fallback rule, reach runs without a summary, the "cannot be
summarised" note, sweeps, and finding runs (the cases of the old summary test).

Needs numpy; the reach-run case also needs h5py and skips with the reason without it.
Run: python tests/viz_tests/test_summary_sheet.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path


import runs
from viz import summary as S
from viz import summary_html
from viz.labels import config_label

try:
    import h5py
except ImportError:
    h5py = None


def _manifest(method, domain=None, speed=None, residual=None, eps=20, ok=15, mean=10.0,
              peak=12.0, sweep=None, env=None, task="t"):
    m = {"run": {"method": method}, "status": "done", "git": {"commit": "9f3c21a1234"},
         "environment": env or {}, "parameters": {}, "policy": {},
         "summary": {"episodes": eps, "successes": ok, "success_rate": ok / eps,
                     "mean_time_to_success_s": mean, "median_time_to_success_s": mean,
                     "ee_force_n": {"mean": 1.0, "median": 1.0, "p95": 2.0, "max": peak,
                                    "peak": peak, "episodes": eps}}}
    if domain:
        m["run"]["domain"] = domain
    if sweep:
        m["run"]["sweep"] = sweep
    if speed is not None:
        m["parameters"]["speed_up_times"] = speed
    if residual is not None:
        m["policy"]["residual_enabled"] = residual
    return m


def _make(root: Path, rel: str, manifest: dict | None = None) -> Path:
    d = root / rel
    d.mkdir(parents=True)
    if manifest is None:
        (d / "notes.txt").write_text("not a run")
    else:
        (d / "manifest.json").write_text(json.dumps(manifest))
    return d


def test_config_labels_for_every_method():
    assert config_label(_manifest("bspline", speed=2.0)) == "B-Spline 2x"
    assert config_label(_manifest("sail", speed=5)) == "SAIL 5x"
    assert config_label(_manifest("multifast", residual=False)) == "base dp"
    assert config_label(_manifest("multifast", residual=True)) == "base dp + ZAP"
    assert config_label(_manifest("real_reach")) == "real_reach"
    assert config_label(_manifest("pi05")) == "pi05"


def test_find_runs_groups_by_dataset_and_ignores_non_runs():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        a1 = _make(root, "suite__task_a/20260101_000000-sail", {"run": {"method": "sail"}})
        a2 = _make(root, "suite__task_a/20260102_000000-bspline", {"run": {"method": "bspline"}})
        b1 = _make(root, "suite__task_b/20260101_000000-sail", {"run": {"method": "sail"}})
        _make(root, "suite__task_a/empty_run")
        found = [p for p, _ in runs.iter_runs("rollouts", kind_dir=root)]
        assert found == [a1, b1, a2], found           # by folder name, newest last
        only_a = [p for p, _ in runs.iter_runs("rollouts", dataset="suite__task_a", kind_dir=root)]
        assert only_a == [a1, a2]
        repo_id = [p for p, _ in runs.iter_runs("rollouts", dataset="suite/task_a", kind_dir=root)]
        assert repo_id == [a1, a2]
        assert list(runs.iter_runs("rollouts", dataset="nope", kind_dir=root)) == []


def _page(infos, root: Path) -> str:
    return summary_html.render("Task: t", infos, root, "test")


def test_rows_sim_and_real_side_by_side_newest_shown_with_older_listed():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        _make(root, "ds/20261201_000000-bspline", _manifest("bspline", "sim", speed=1, ok=10))
        newest = _make(root, "ds/20261202_000000-bspline", _manifest("bspline", "sim", speed=1, ok=16))
        _make(root, "ds/20261203_000000-bspline", _manifest("bspline", "real", speed=1, ok=12))
        _make(root, "ds/20261203_010000-multifast", _manifest("multifast", "real", residual=True))
        infos = [S.load_run(p, m) for p, m in runs.iter_runs("rollouts", kind_dir=root)]
        entries = S.group(infos)
        rows = dict(S.rows_of(entries))
        assert list(dict(S.rows_of(entries))) == ["base dp + ZAP", "B-Spline 1x"], list(rows)
        sim = rows["B-Spline 1x"]["sim"]
        assert sim[0].newest.path == newest and len(sim) == 2, "newest first, the older run listed"
        assert "real" in rows["B-Spline 1x"] and "sim" not in rows["base dp + ZAP"]
        page = _page(infos, root)
        assert "80%" in page and "16 / 20 eps" in page and "earlier: " in page
        assert page.index(">SIM<") < page.index(">REAL<")
        assert "no run for this task" in page          # ZAP has no sim run
        assert "?" not in page.replace("<?", "")       # no placeholder cells


def test_domain_fallback_rule_without_run_domain():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for rel, env in (("ds/20261201_000000-a", {"physical_arm": "left"}),
                         ("ds/20261201_000001-b", {"suite": "libero_90"}),
                         ("ds/20261201_000002-c", {})):
            _make(root, rel, _manifest("sail", speed=1, env=env))
        got = {p.name[-1]: S.load_run(p, m).domain for p, m in runs.iter_runs("rollouts", kind_dir=root)}
        assert got == {"a": "real", "b": "sim", "c": "unknown"}, got
        page = _page([S.load_run(p, m) for p, m in runs.iter_runs("rollouts", kind_dir=root)], root)
        assert ">UNKNOWN<" in page


def test_reach_run_without_summary_reads_hdf5_attrs():
    if h5py is None:
        print("SKIP test_reach_run_without_summary_reads_hdf5_attrs: h5py is not installed")
        return
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        d = _make(root, "ds/20261120_110000-real_reach", {"run": {"method": "real_reach", "domain": "real"}})
        with h5py.File(d / "episodes.hdf5", "w") as f:
            f.attrs["source"] = "arm"
            g = f.create_group("data")
            for name, ok, force in (("ep_000", True, 7.5), ("ep_001", False, 21.0), ("ep_002", True, 9.0)):
                eg = g.create_group(name)
                eg.attrs["success"] = ok
                eg.attrs["ee_force_max_n"] = force
        info = S.load_run(*next(iter(runs.iter_runs("rollouts", kind_dir=root))))
        assert info.summarisable and (info.episodes, info.successes) == (3, 2), info
        assert info.peak_force_n == 21.0 and info.label == "real_reach"
        page = _page([info], d.parent)
        assert "67%" in page and "21.0 N" in page and 'href="20261120_110000-real_reach/episode_ep_000.html"' in page


def test_run_with_nothing_summarisable_gets_the_note_not_dashes():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        m = {"run": {"method": "real_reach", "domain": "real"}, "status": "done"}
        _make(root, "ds/20261120_110000-real_reach", m)
        _make(root, "ds/20261121_110000-sail", _manifest("sail", "sim", speed=5))
        infos = [S.load_run(p, mm) for p, mm in runs.iter_runs("rollouts", kind_dir=root)]
        bad = [i for i in infos if not i.summarisable]
        assert len(bad) == 1 and "no summary or episodes.jsonl" in bad[0].note
        page = _page(infos, root)
        assert "cannot be summarised: no summary or episodes.jsonl" in page
        assert "Left out of the table" in page and ">real_reach<" not in page.split("Left out")[0]


def test_sweep_adds_per_task_table_and_osc_columns():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        osc = {"osc": {"kp": [300.0] * 6, "damping_ratio": [0.5] * 6, "output_max": [0.05] * 6}}
        for i, task in enumerate(("KITCHEN_SCENE9_turn_on_the_stove", "STUDY_SCENE1_pick_book")):
            _make(root, f"libero__{i}/20261201_00000{i}-sail",
                  _manifest("sail", "sim", speed=1, sweep="sw1", env={"suite": "libero_90", "task": task, **osc}))
        infos = [S.load_run(p, m) for p, m in runs.iter_runs("rollouts", kind_dir=root)]
        entries = S.group(infos)
        assert len(entries) == 1 and entries[0].pooled and entries[0].episodes == 40
        page = _page(infos, root)
        assert "Sweep sw1: outcome per task" in page and "KS9 turn on the stove" in page
        assert ">300<" in page and ">0.5<" in page and "5 cm" in page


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
