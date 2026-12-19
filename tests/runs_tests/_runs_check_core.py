"""Core checks for `runs`: layout, manifest fields, exits, provenance, nesting, resume."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import runs
from runs import provenance
from runs.manifest import read_manifest

S7_FIELDS = {"schema", "kind", "dataset", "label", "run_id", "status", "reason", "created_at",
             "updated_at", "finished_at", "command", "git", "config", "inputs", "machine",
             "moves_arm"}
COMMAND_FIELDS = {"argv", "cwd", "executable", "python", "pid", "output_args"}


def _raises(exc, fn, *a, **kw):
    try:
        fn(*a, **kw)
    except exc as e:
        return e
    raise AssertionError(f"{fn} did not raise {exc}")


def _config_dir(tmp: Path) -> Path:
    cdir = tmp / "cfg"
    (cdir / "home_poses").mkdir(parents=True)
    (cdir / "world.yaml").write_text("world: 1\n")
    (cdir / "control.yaml").write_text("control: 2\n")
    (cdir / "home_poses" / "a.json").write_text('{"q": [0]}')
    return cdir


def _git_repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    def git(*a):
        subprocess.run(("git", "-C", str(repo)) + a, check=True, capture_output=True)
    git("init", "-q")
    git("config", "user.email", "t@t")
    git("config", "user.name", "t")
    (repo / "a.txt").write_text("one\n")
    git("add", "a.txt")
    git("commit", "-q", "-m", "init")
    return repo


def _child(code: str, env: dict) -> str:
    e = {**os.environ, **env}
    repo_root = str(Path(runs.__file__).resolve().parents[1])
    e["PYTHONPATH"] = repo_root + os.pathsep + e.get("PYTHONPATH", "")
    return subprocess.run([sys.executable, "-c", code], env=e, capture_output=True,
                          text=True, check=True).stdout.strip()


def run(tmp: Path) -> None:
    cdir = _config_dir(tmp)
    repo = _git_repo(tmp)
    os.environ["FRANKA_CONFIG_DIR"] = str(cdir)
    provenance.REPO_ROOT = repo
    root = tmp / "data"

    # -- dataset_segment ---------------------------------------------------
    assert runs.dataset_segment("HuskyMango/filter-10-29-basket") == "HuskyMango__filter-10-29-basket"
    assert runs.dataset_segment("a b/c:d") == "a-b__c-d"
    assert runs.dataset_segment("../..") == "__", "a traversal id stays one harmless segment"
    assert runs.dataset_segment("") == "unknown" and runs.dataset_segment("..") == "unknown"

    # -- folder naming, every S7 field -------------------------------------
    r = runs.new_run("rollouts", "HuskyMango/pick", "sail", moves_arm=True, root=root)
    rel = r.path.relative_to(root).parts
    assert len(rel) == 3 and rel[0] == "rollouts" and rel[1] == "HuskyMango__pick", rel
    assert re.fullmatch(r"\d{8}_\d{6}-sail", rel[2]), rel
    m = json.loads((r.path / "manifest.json").read_text())
    assert S7_FIELDS <= set(m), S7_FIELDS - set(m)
    assert m["schema"] == 2 and m["status"] == "running" and m["moves_arm"] is True
    assert m["run_id"] == rel[2] and m["kind"] == "rollouts" and m["label"] == "sail"
    assert COMMAND_FIELDS <= set(m["command"]), COMMAND_FIELDS - set(m["command"])
    assert m["command"]["pid"] == os.getpid() and "entry" not in m["command"]
    assert set(m["machine"]) == {"host", "user"}
    assert m["git"]["commit"] and m["git"]["dirty"] is False and "parent" not in m
    assert not (r.path / "git.diff").exists(), "clean tree must not save a diff"
    assert "sessions" not in m, "only recordings carry sessions"
    r.finish("done")

    # -- config copy and hashes -------------------------------------------
    assert m["config"] == provenance.config_hashes(cdir)
    assert set(m["config"]) == {"world.yaml", "control.yaml", "home_poses" + "/a.json"}
    for rel_path in m["config"]:
        assert (r.path / "config" / rel_path).read_bytes() == (cdir / rel_path).read_bytes()
    assert m["config"]["world.yaml"] == provenance.sha256(cdir / "world.yaml")

    # -- same-second collision --------------------------------------------
    when = time.time()
    a = runs.new_run("eval", "x", "tool", moves_arm=False, root=root, when=when)
    _raises(FileExistsError, runs.new_run, "eval", "x", "tool", moves_arm=False, root=root, when=when)
    ts = time.strftime("%Y%m%d_%H%M%S")
    taken = root / "eval" / "y" / f"{ts}-tool"
    taken.mkdir(parents=True)
    b = runs.new_run("eval", "y", "tool", moves_arm=False, root=root)
    assert b.path != taken and b.path.parent == taken.parent
    _raises(ValueError, runs.new_run, "nonsense", "x", "tool", moves_arm=False, root=root)

    # -- the three exits ---------------------------------------------------
    def exit_status(body):
        run_ = runs.new_run("sysid", "exits", "t", moves_arm=False, root=root,
                            when=time.time() + exit_status.n)
        exit_status.n += 1
        try:
            with run_:
                body()
        except BaseException:
            pass
        m_ = json.loads((run_.path / "manifest.json").read_text())
        assert m_["finished_at"] and m_["updated_at"]
        return m_["status"], m_["reason"]
    exit_status.n = 0
    def boom():
        raise RuntimeError("boom")
    def raise_(e):
        def f():
            raise e
        return f
    assert exit_status(lambda: None) == ("done", None)
    assert exit_status(raise_(SystemExit(0))) == ("done", None)
    assert exit_status(raise_(SystemExit())) == ("done", None)
    st, why = exit_status(raise_(SystemExit(2)))
    assert st == "failed" and "2" in why
    st, why = exit_status(boom)
    assert st == "failed" and "RuntimeError: boom" in why
    assert exit_status(raise_(KeyboardInterrupt())) == ("interrupted", "KeyboardInterrupt")
    _raises(ValueError, runs.new_run("sysid", "bad", "t", moves_arm=False, root=root).finish, "weird")

    # the exception is re-raised
    reraised = False
    try:
        with runs.new_run("sysid", "reraise", "t", moves_arm=False, root=root):
            raise KeyError("k")
    except KeyError:
        reraised = True
    assert reraised

    # -- dirty tree: git.diff ----------------------------------------------
    (repo / "a.txt").write_text("two\n")
    d = runs.new_run("sysid", "dirty", "t", moves_arm=False, root=root)
    dm = json.loads((d.path / "manifest.json").read_text())
    assert dm["git"]["dirty"] is True and dm["git"]["dirty_files"] == ["a.txt"]
    assert "+two" in (d.path / "git.diff").read_text()
    old_cap = provenance.DIFF_CAP_BYTES
    provenance.DIFF_CAP_BYTES = 3
    try:
        big = runs.new_run("sysid", "dirty", "big", moves_arm=False, root=root)
    finally:
        provenance.DIFF_CAP_BYTES = old_cap
    assert not (big.path / "git.diff").exists()
    assert "cap" in json.loads((big.path / "manifest.json").read_text())["git"]["diff_skipped"]
    (repo / "a.txt").write_text("one\n")

    # -- dataset fingerprint and inputs ------------------------------------
    ds = tmp / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text(json.dumps({"total_episodes": 3, "total_frames": 30, "fps": 20}))
    (ds / "data").mkdir()
    (ds / "data" / "ep0.parquet").write_bytes(b"x" * 10)
    f1 = provenance.dataset_fingerprint(ds)
    assert f1 == provenance.dataset_fingerprint(ds)
    (ds / "data" / "ep0.parquet").write_bytes(b"x" * 11)
    assert provenance.dataset_fingerprint(ds) != f1
    ckpt = tmp / "ck.pt"
    ckpt.write_bytes(b"weights")
    inp = runs.new_run("rollouts", "i", "sail", moves_arm=False, root=root)
    inp.add_input("train", ds, "dataset")
    inp.add_input("policy", ckpt, "checkpoint")
    inp.add_input("gone", tmp / "missing", "file")
    rows = json.loads((inp.path / "manifest.json").read_text())["inputs"]
    assert rows[0]["kind"] == "dataset" and rows[0]["episodes"] == 3 and rows[0]["fingerprint"]
    assert rows[1]["sha256"] == provenance.sha256(ckpt) and rows[1]["size"] == 7 and rows[1]["mtime"]
    assert rows[2]["exists"] is False
    _raises(ValueError, inp.add_input, "x", ckpt, "bogus")

    # -- read_manifest: schema 1 -------------------------------------------
    old = tmp / "old"
    old.mkdir()
    v1 = {"schema_version": 1,
          "run": {"run_id": "20260101_000000-sail", "method": "sail", "sweep": None,
                  "status": "completed", "reason": None, "started_at": "2026-01-01T00:00:00+0000",
                  "updated_at": "2026-01-01T00:10:00+0000", "duration_s": 600.0},
          "train_dataset": {"repo_id": "HuskyMango/pick"},
          "environment": {"git": {"commit": "abc", "dirty": False}, "machine": {"host": "h", "user": "u"},
                          "rig_profile": "x"},
          "summary": {"episodes": 1}}
    (old / "manifest.json").write_text(json.dumps(v1))
    n = read_manifest(old)
    assert n["status"] == "done" and n["git"]["commit"] == "abc" and n["machine"]["host"] == "h"
    assert n["created_at"] == v1["run"]["started_at"] and n["finished_at"] == v1["run"]["updated_at"]
    assert n["run"]["method"] == "sail" and n["environment"]["rig_profile"] == "x"
    assert read_manifest(old / "manifest.json")["status"] == "done"
    v1["run"]["status"] = "running"
    (old / "manifest.json").write_text(json.dumps(v1))
    assert read_manifest(old)["status"] == "running" and read_manifest(old)["finished_at"] is None
    assert read_manifest(r.path)["schema"] == 2

    # -- entry: direct child of the wrapper, not a grandchild --------------
    code = ("import json,os,subprocess,sys,runs\n"
            "c = runs.command_block(kind='recordings')\n"
            "g = json.loads(subprocess.run([sys.executable,'-c',"
            "'import json,runs; print(json.dumps(runs.command_block(kind=\"recordings\")))'],"
            "capture_output=True,text=True,check=True).stdout)\n"
            "print(json.dumps([c,g]))")
    env = {"FRANKA_RUN_ENTRY": "operate/record_data.sh a b", "FRANKA_RUN_ENTRY_PID": str(os.getpid()),
           "FRANKA_RUN_RESUME_ARG": "4=false"}
    child, grand = json.loads(_child(code, env))
    assert child["entry"] == "operate/record_data.sh a b", child
    assert child["resume_args"] == [{"index": 4, "off": "false"}]
    assert "entry" not in grand, grand
    # a wrapper pid that is not our parent records nothing
    other = json.loads(_child(code, {**env, "FRANKA_RUN_ENTRY_PID": "1"}))[0]
    assert "entry" not in other

    # resume flag from the recorder's own argv
    ra = runs.run._resume_from_argv
    assert ra(["rec.py", "--resume", "true"]) == [{"index": 2, "off": "false"}]
    assert ra(["rec.py", "--resume", "--x"]) == [{"index": 1, "off": None}]
    assert ra(["rec.py", "--resume=true"]) == [{"index": 1, "off": "--resume=false"}]
    assert ra(["rec.py"]) is None

    # wrapper command (for `begin`): needs FRANKA_RUN_ENTRY, pid is the wrapper's
    os.environ.pop("FRANKA_RUN_ENTRY", None)
    _raises(RuntimeError, runs.wrapper_command)
    os.environ.update(FRANKA_RUN_ENTRY="wrap.sh x", FRANKA_RUN_ENTRY_PID="4242")
    wc = runs.wrapper_command()
    assert wc["entry"] == "wrap.sh x" and wc["pid"] == 4242 and wc["argv"] is None
    os.environ.pop("FRANKA_RUN_ENTRY"); os.environ.pop("FRANKA_RUN_ENTRY_PID")

    # -- nested runs --------------------------------------------------------
    os.environ.pop("FRANKA_RUN_PARENT", None)
    top = runs.new_run("training", "n", "pipe", moves_arm=False, root=root)
    assert os.environ["FRANKA_RUN_PARENT"] == str(top.path)
    child_dir = top.path / "stage1"
    sub = runs.attach_run(child_dir, "training", "stage1")
    sm = json.loads((child_dir / "manifest.json").read_text())
    assert sm["parent"] == str(top.path.resolve()) and sm["dataset"] == "n" and S7_FIELDS <= set(sm)
    assert sorted(p.name for p in top.path.parent.iterdir()) == [top.path.name], "no dated folder"
    assert not (child_dir / "config").exists()
    # FRANKA_RUN_PARENT does not give a new_run a parent
    again = runs.new_run("training", "n", "pipe2", moves_arm=False, root=root)
    assert "parent" not in json.loads((again.path / "manifest.json").read_text())
    # ... and attach_run uses it only for a path inside it, with no manifest above it
    loose = tmp / "loose"
    inside = loose / "deep" / "out"
    os.environ["FRANKA_RUN_PARENT"] = str(loose)
    assert json.loads((runs.attach_run(inside, "eval", "x").path / "manifest.json").read_text())["parent"] == str(loose.resolve())
    outside = tmp / "elsewhere" / "out"
    assert "parent" not in json.loads((runs.attach_run(outside, "eval", "x").path / "manifest.json").read_text())
    assert runs.attach_run(outside, "eval", "x").manifest["dataset"] == "unknown"
    os.environ.pop("FRANKA_RUN_PARENT")

    # -- FRANKA_RUN_RERUN_OF is consumed once ------------------------------
    os.environ["FRANKA_RUN_RERUN_OF"] = "/some/old/run"
    first = runs.new_run("sysid", "rr", "t", moves_arm=False, root=root, when=time.time() + 100)
    second = runs.new_run("sysid", "rr", "t", moves_arm=False, root=root, when=time.time() + 101)
    assert first.manifest["rerun_of"] == "/some/old/run" and "rerun_of" not in second.manifest
    assert "FRANKA_RUN_RERUN_OF" not in os.environ

    # -- recordings: sessions, resume --------------------------------------
    _raises(FileNotFoundError, runs.resume_run, "recordings", "HuskyMango/basket", "record", root=root)
    t0 = time.time()
    rec1 = runs.new_run("recordings", "HuskyMango/basket", "record", moves_arm=True, root=root, when=t0 - 20)
    (rec1.path / "dataset" / "meta").mkdir(parents=True)
    (rec1.path / "dataset" / "meta" / "info.json").write_text(json.dumps({"total_episodes": 2}))
    rec1.finish("done")
    m1 = json.loads((rec1.path / "manifest.json").read_text())
    assert len(m1["sessions"]) == 1 and m1["moves_arm"] is True
    s1 = m1["sessions"][0]
    assert {"started_at", "finished_at", "status", "command", "git", "episodes_before",
            "episodes_after"} <= set(s1)
    assert s1["episodes_before"] is None and s1["episodes_after"] == 2 and s1["status"] == "done"
    # a newer filter folder is never chosen; the newest *-record is
    newer = runs.new_run("recordings", "HuskyMango/basket", "filter", moves_arm=False, root=root, when=t0 - 10)
    rec2 = runs.new_run("recordings", "HuskyMango/basket", "record", moves_arm=True, root=root, when=t0 - 30)
    got = runs.resume_run("recordings", "HuskyMango/basket", "record", root=root)
    assert got.path == rec1.path and got.path != newer.path and got.path != rec2.path, got.path
    gm = json.loads((got.path / "manifest.json").read_text())
    assert gm["status"] == "running" and gm["finished_at"] is None
    assert len(gm["sessions"]) == 2 and gm["sessions"][1]["episodes_before"] == 2
    assert gm["sessions"][1]["status"] == "running" and gm["sessions"][0]["status"] == "done"
    (got.path / "dataset" / "meta" / "info.json").write_text(json.dumps({"total_episodes": 5}))
    runs.finish_session(got.path, "failed", "oops")
    gm = json.loads((got.path / "manifest.json").read_text())
    assert gm["status"] == "failed" and gm["sessions"][1]["episodes_after"] == 5
    assert gm["sessions"][0]["episodes_after"] == 2, "an earlier session is left alone"
    with runs.resume_run("recordings", "HuskyMango/basket", "record", root=root) as third:
        pass
    assert json.loads((third.path / "manifest.json").read_text())["status"] == "done"

    # -- data_root ----------------------------------------------------------
    assert runs.data_root() == Path(os.environ["FRANKA_DATA_ROOT"])
    assert runs.data_root(tmp / "other") == tmp / "other"
    saved = os.environ.pop("FRANKA_DATA_ROOT")
    try:
        sys.modules["franka_config"] = None  # makes `import franka_config` raise ImportError
        e = _raises(RuntimeError, runs.data_root)
        assert "franka_config" in str(e)
    finally:
        del sys.modules["franka_config"]
        os.environ["FRANKA_DATA_ROOT"] = saved
