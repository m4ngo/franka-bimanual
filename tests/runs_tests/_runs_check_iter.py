"""`runs.iter_runs` and `runs.domain_of` on a temp tree."""

from __future__ import annotations

import json
from pathlib import Path

import runs


def _make(kind_dir: Path, seg: str, name: str, doc=None, raw=None) -> Path:
    d = kind_dir / seg / name
    d.mkdir(parents=True)
    if raw is not None:
        (d / "manifest.json").write_text(raw)
    elif doc is not None:
        (d / "manifest.json").write_text(json.dumps(doc))
    return d


def run(tmp: Path) -> None:
    roll = tmp / "rollouts"
    b = _make(roll, "org__b", "20240102_000000-x", {"schema": 2, "label": "b1"})
    a2 = _make(roll, "org__a", "20240103_000000-x", {"schema": 2, "label": "a2"})
    a1 = _make(roll, "org__a", "20240101_000000-x", {"schema": 2, "label": "a1"})
    _make(roll, "org__a", "20240104_000000-bad", raw="{not json")
    _make(roll, "org__a", "20240105_000000-none")           # no manifest
    _make(tmp / "training", "org__a", "20240101_000000-t", {"schema": 2, "label": "t"})

    got = list(runs.iter_runs("rollouts"))
    assert [p for p, _ in got] == [a1, b, a2], [p.name for p, _ in got]
    assert got[0][1]["label"] == "a1"
    # one dataset, by id or by segment
    assert [p for p, _ in runs.iter_runs("rollouts", "org/a")] == [a1, a2]
    assert [p for p, _ in runs.iter_runs("rollouts", "org__b")] == [b]
    assert list(runs.iter_runs("rollouts", "org__zzz")) == []
    assert [m["label"] for _, m in runs.iter_runs("training")] == ["t"]
    assert list(runs.iter_runs("sysid")) == []              # kind directory missing
    # kind_dir override
    other = tmp / "elsewhere"
    c = _make(other, "d", "20240101_000000-y", {"schema": 2, "label": "c"})
    assert [p for p, _ in runs.iter_runs("rollouts", kind_dir=other)] == [c]

    # domain_of, each branch
    assert runs.domain_of({"run": {"domain": "sim"}, "environment": {"physical_arm": "l"}}) == "sim"
    assert runs.domain_of({"run": {"domain": "real"}}) == "real"
    assert runs.domain_of({"environment": {"physical_arm": "left"}}) == "real"
    assert runs.domain_of({"environment": {"suite": "libero"}}) == "sim"
    assert runs.domain_of({"environment": {"task": "reach"}}) == "sim"
    assert runs.domain_of({}) == "unknown"
    assert runs.domain_of({}, tmp) == "unknown"             # no episodes.hdf5
    try:
        import h5py
    except ImportError:
        return
    for src, want in (("arm", "real"), ("dataset", "unknown")):
        d = tmp / f"h5_{src}"
        d.mkdir()
        with h5py.File(d / "episodes.hdf5", "w") as f:
            f.attrs["source"] = src
        assert runs.domain_of({}, d) == want, (src, want)
