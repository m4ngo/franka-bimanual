"""Checks for `python -m runs migrate`: dry run, --confirm, symlinks, skips, no-op rerun."""

from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path

import h5py

from runs.__main__ import main
from runs.manifest import read_manifest


def _w(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _tree(files) -> set:
    return {str(p.relative_to(files)) for p in files.rglob("*")}


def _cli(*argv) -> tuple[int, str]:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(list(argv))
    return code, buf.getvalue()


def _pipeline(root: Path, run: str, dataset: str, **extra) -> Path:
    d = root / "pipeline" / "org" / "name" / run
    doc = {"dataset": dataset, "name": "pipe", "created": "2026-10-01T10:00:00",
           "stages": {"convert": {"state": "done"}, "diffusion": {"state": "done"}}}
    doc.update(extra)
    _w(d / "pipeline.json", json.dumps(doc))
    _w(d / "diffusion" / "ckpt.txt")
    return d


def run(tmp: Path) -> None:
    root = tmp / "data"
    sysid = tmp / "sysid_outputs"
    root.mkdir()

    # outputs run, schema-1 manifest
    out = root / "outputs" / "HuskyMango" / "filter-10-29-basket" / "20261031_160628-multifast"
    v1 = {"run": {"run_id": "20261031_160628-multifast", "method": "multifast", "status": "completed",
                  "started_at": "2026-10-31T16:06:28", "updated_at": "2026-10-31T16:30:00"},
          "train_dataset": {"repo_id": "HuskyMango/filter-10-29-basket"},
          "environment": {"git": {"commit": "abc", "branch": "main", "dirty": False, "dirty_files": []},
                          "machine": {"host": "deepblue", "user": "franka"}},
          "summary": {"n": 3}}
    _w(out / "manifest.json", json.dumps(v1))
    _w(out / "dataset" / "meta" / "info.json", "{}")

    # pipeline runs: B is reused by A (relative link) and C (absolute link, other dataset)
    pb = _pipeline(root, "20261001_100000-b", "org/name")
    pa = _pipeline(root, "20261002_100000-a", "org/name")
    os.symlink("../20261001_100000-b/diffusion", pa / "diffusion_link")
    pc = _pipeline(root, "20261003_100000-c", "other/ds",
                   stages={"diffusion": {"state": "reused", "from_run": str(pb)}},
                   note=f"made from {pb} yesterday")
    os.symlink(str(pb / "diffusion"), pc / "abs_link")
    os.symlink("../20261001_100000-b/diffusion", pc / "rel_link")

    # sysid-style run
    sy = sysid / "20260716_211100_sim_rotation_only"
    _w(sy / "run.json", json.dumps({"status": "completed", "timestamp": "2026-07-16T21:11:00-07:00",
                                    "hostname": "deepblue", "args": {"arm": "right"}}))

    # single calibration html, baseline_prep, real_reach with an HDF5 arm attr, an --add recording
    _w(root / "calib_check" / "20261105_120000_cam1-cam2.html", "<html/>")
    prep = root / "baseline_prep" / "libero" / "task_0"
    prep.mkdir(parents=True)
    with h5py.File(prep / "sail.hdf5", "w") as f:
        f.attrs["source_repo_id"] = "org/prepdata"
    reach = root / "real_reach" / "20261110_090000"
    reach.mkdir(parents=True)
    with h5py.File(reach / "episodes.hdf5", "w") as f:
        f.attrs["arm"] = "right"
    rec = tmp / "my_recording"
    _w(rec / "meta" / "info.json", "{}")
    _w(rec / "data" / "chunk-000" / "ep.parquet", "p")
    stray = _w(root / "outputs" / "HuskyMango" / "filter-10-29-basket" / "notes.txt", "keep me")
    odd = root / "outputs" / "HuskyMango" / "filter-10-29-basket" / "scratch"
    odd.mkdir()
    taken_src = root / "outputs" / "A" / "B" / "20261201_000000-sail"
    _w(taken_src / "manifest.json", json.dumps({"run": {"method": "sail"}}))
    taken_dst = root / "rollouts" / "A__B" / "20261201_000000-sail"
    _w(taken_dst / "marker.txt", "already here")

    before = _tree(root) | {"S:" + x for x in _tree(sysid)}

    # --- dry run moves nothing and describes everything
    code, text = _cli("migrate", "--root", str(root), "--sysid-root", str(sysid))
    assert code == 0, text
    assert (_tree(root) | {"S:" + x for x in _tree(sysid)}) == before, "dry run moved something"
    for needle in ("rollouts/HuskyMango__filter-10-29-basket/20261031_160628-multifast",
                   "unrecovered:", "SKIP", "not recognised", "reuse symlink", "not rewritten"):
        assert needle in text, (needle, text)
    assert "calib_check" in text and "training/org__name" in text, text

    # --- confirm
    code, text = _cli("migrate", "--confirm", "--root", str(root), "--sysid-root", str(sysid))
    assert code == 0, text
    new = root / "rollouts" / "HuskyMango__filter-10-29-basket" / "20261031_160628-multifast"
    assert not out.exists() and (new / "dataset" / "meta" / "info.json").is_file()
    doc = json.loads((new / "manifest.json").read_text())
    assert doc["run"]["method"] == "multifast" and doc["summary"] == {"n": 3}, "schema-1 body kept"
    assert doc["schema"] == 1 and doc["status"] == "done" and doc["git"]["commit"] == "abc"
    assert doc["machine"]["host"] == "deepblue" and doc["dataset"] == "HuskyMango/filter-10-29-basket"
    mig = doc["migrated"]
    assert mig["from"] == str(out) and "T" in mig["at"]
    assert {"command", "config", "moves_arm", "inputs"} <= set(mig["unrecovered"]), mig
    assert "git" not in mig["unrecovered"] and "status" not in mig["unrecovered"], mig
    assert doc["command"] is None and doc["config"] is None and doc["moves_arm"] is None
    assert read_manifest(new)["status"] == "done"

    # pipeline runs and symlinks
    tdir = root / "training"
    nb, na = tdir / "org__name" / "20261001_100000-b", tdir / "org__name" / "20261002_100000-a"
    nc = tdir / "other__ds" / "20261003_100000-c"
    assert nb.is_dir() and na.is_dir() and nc.is_dir() and not pb.exists()
    assert (na / "diffusion_link" / "ckpt.txt").is_file(), "relative link must still resolve"
    assert os.readlink(nc / "abs_link") == str(nb / "diffusion"), os.readlink(nc / "abs_link")
    assert (nc / "abs_link" / "ckpt.txt").is_file() and (nc / "rel_link" / "ckpt.txt").is_file()
    assert os.readlink(nc / "rel_link") == "../../org__name/20261001_100000-b/diffusion"
    pj = json.loads((nc / "pipeline.json").read_text())
    assert pj["stages"]["diffusion"]["from_run"] == str(nb), pj
    pm = json.loads((nb / "manifest.json").read_text())
    assert pm["schema"] == 2 and pm["kind"] == "training" and pm["status"] == "done"
    assert pm["outputs"] == {"state_file": "pipeline.json"} and pm["label"] == "pipe"
    assert "command" in pm["migrated"]["unrecovered"] and pm["command"] is None
    mc = json.loads((nc / "manifest.json").read_text())
    assert mc["migrated"]["unrewritten"] == [f"made from {pb} yesterday"], mc["migrated"]

    # sysid run.json run, single html, prep, real_reach
    ns = root / "sysid" / "single_arm_right" / "20260716_211100-sim_rotation_only"
    assert (ns / "run.json").is_file() and not sy.exists()
    sm = json.loads((ns / "manifest.json").read_text())
    assert sm["status"] == "done" and sm["machine"] == {"host": "deepblue", "user": None}
    assert sm["created_at"] == "2026-07-16T21:11:00-07:00" and sm["kind"] == "sysid"
    html = root / "calibration" / "unknown" / "20261105_120000-check"
    assert (html / "20261105_120000_cam1-cam2.html").is_file() and (html / "manifest.json").is_file()
    assert json.loads((html / "manifest.json").read_text())["cameras"] == "cam1-cam2"
    preps = list((root / "training" / "org__prepdata").glob("*-prep"))
    assert len(preps) == 1 and (preps[0] / "sail.hdf5").is_file() and not prep.exists()
    rr = root / "rollouts" / "single_arm_right" / "20261110_090000-real_reach"
    assert (rr / "episodes.hdf5").is_file() and (rr / "manifest.json").is_file()

    # unrecognised things untouched; the taken target skipped and left whole
    assert stray.read_text() == "keep me" and odd.is_dir()
    assert taken_src.is_dir() and (taken_dst / "marker.txt").read_text() == "already here"
    assert not (taken_dst / "manifest.json").exists() and "SKIP" in text

    # --- second run: nothing new moves
    snap = _tree(root) | {"S:" + x for x in _tree(sysid)}
    code, text2 = _cli("migrate", "--confirm", "--root", str(root), "--sysid-root", str(sysid))
    assert code == 0 and "moved 0" in text2, text2
    assert (_tree(root) | {"S:" + x for x in _tree(sysid)}) == snap, "second run changed something"

    # --- --add a recording
    args = ["migrate", "--root", str(root), "--add", str(rec), "--kind", "recordings",
            "--dataset", "Org/rec set"]
    code, text = _cli(*args)
    assert code == 0 and rec.is_dir() and "recordings/Org__rec-set" in text, text
    code, text = _cli(*args, "--confirm")
    assert code == 0 and not rec.exists(), text
    got = list((root / "recordings" / "Org__rec-set").glob("*-record"))
    assert len(got) == 1 and (got[0] / "dataset" / "data" / "chunk-000" / "ep.parquet").is_file()
    rm = json.loads((got[0] / "manifest.json").read_text())
    assert rm["kind"] == "recordings" and rm["dataset"] == "Org/rec set" and rm["sessions"] == []
    assert "command" in rm["migrated"]["unrecovered"]
    # not a dataset, wrong kind: refused, nothing moved
    bad = tmp / "not_a_dataset"
    bad.mkdir()
    assert _cli("migrate", "--root", str(root), "--add", str(bad), "--kind", "recordings",
                "--dataset", "x/y")[0] == 2 and bad.is_dir()
    assert _cli("migrate", "--root", str(root), "--add", str(bad), "--kind", "training",
                "--dataset", "x/y")[0] == 2
