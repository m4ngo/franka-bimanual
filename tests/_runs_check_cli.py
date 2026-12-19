"""CLI checks for `python -m runs`: list, show, begin, end."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import runs
from runs.manifest import read_manifest

REPO = Path(__file__).resolve().parent.parent

SCRIPT = r'''#!/usr/bin/env bash
set -euo pipefail
export FRANKA_RUN_ENTRY="$0 $*"
export FRANKA_RUN_ENTRY_PID=$$
export FRANKA_RUN_RESUME_ARG="4=false"
run_dir=$(python -m runs begin --kind recordings --dataset "$1" --label record --moves-arm ${2:+--resume})
[ -n "$run_dir" ]
trap 'python -m runs end "$run_dir" --status-from-exit $?' EXIT
mkdir -p "$run_dir/dataset/meta"
echo "{\"total_episodes\": $3}" > "$run_dir/dataset/meta/info.json"
exit "${4:-0}"
'''


def _cli(*args, env=None, cwd="/"):
    e = dict(os.environ)
    e["PYTHONPATH"] = str(REPO) + os.pathsep + e.get("PYTHONPATH", "")
    e.update(env or {})
    e.pop("FRANKA_RUN_ENTRY", None) if env is None else None
    return subprocess.run([sys.executable, "-m", "runs", *args], env=e, cwd=cwd,
                          capture_output=True, text=True)


def _make(root, kind, ds, ts, label, status="done", **extra):
    """A run folder with a hand-written manifest at a chosen time."""
    d = root / kind / ds / f"{ts}-{label}"
    d.mkdir(parents=True)
    if status is not None:
        doc = {"schema": 2, "kind": kind, "dataset": ds, "label": label, "run_id": d.name,
               "status": status, "git": {"commit": "abcdef1234", "dirty": True},
               "machine": {"host": "elsewhere"}, "command": {"pid": 1}}
        doc.update(extra)
        (d / "manifest.json").write_text(json.dumps(doc))
    return d


def _wrapper(tmp: Path, *args, extra_env=None):
    script = tmp / "wrap.sh"
    script.write_text(SCRIPT)
    env = dict(os.environ, PYTHONPATH=str(REPO), PATH=f"{Path(sys.executable).parent}:{os.environ['PATH']}")
    env.update(extra_env or {})
    return subprocess.run(["bash", str(script), *map(str, args)], env=env, capture_output=True, text=True)


def run(tmp_root: Path) -> None:
    # ---- list ----
    root = tmp_root / "listroot"
    _make(root, "rollouts", "dsA", "20261201_100000", "sail")
    _make(root, "recordings", "dsA", "20261203_100000", "record", status="failed")
    _make(root, "rollouts", "dsB", "20261202_100000", "bspline", status="running",
          machine={"host": "elsewhere"})
    gone = _make(root, "sysid", "dsB", "20261204_100000", "fit", status="running")
    m = json.loads((gone / "manifest.json").read_text())
    import socket
    m["machine"] = {"host": socket.gethostname()}
    m["command"] = {"pid": 2 ** 22 + 12345}
    (gone / "manifest.json").write_text(json.dumps(m))
    _make(root, "rollouts", "dsA", "20261205_100000", "bare", status=None)
    (root / "rollouts" / "dsA" / "20261201_100000-sail" / "nested" / "deep").mkdir(parents=True)
    (root / "rollouts" / "dsA" / "20261201_100000-sail" / "nested" / "manifest.json").write_text("{}")

    out = _cli("list", "--root", str(root))
    assert out.returncode == 0, out.stderr
    lines = out.stdout.splitlines()
    assert len(lines) == 5, lines
    names = [l.split("  ")[-1].rsplit("/", 1)[-1] for l in lines]
    assert names == sorted(names, reverse=True), names
    assert "no manifest" in lines[0] and "20261205_100000-bare" in lines[0], lines[0]
    assert "interrupted?" in lines[1] and "sysid" in lines[1], lines[1]
    assert "running" in out.stdout and sum("interrupted?" in l for l in lines) == 1
    assert "abcdef1+dirty" in out.stdout
    assert all("nested" not in l for l in lines)

    def listed(*a):
        r = _cli("list", "--root", str(root), *a)
        assert r.returncode == 0, r.stderr
        return r.stdout.splitlines()

    assert len(listed("--kind", "rollouts")) == 3
    assert len(listed("--dataset", "dsB")) == 2
    assert len(listed("--since", "2026-12-03")) == 3
    assert len(listed("--status", "failed")) == 1
    assert len(listed("--status", "interrupted?")) == 1
    assert len(listed("--limit", "2")) == 2

    # ---- begin / end from a wrapper script ----
    base = tmp_root / "wrapper"
    base.mkdir()
    env = {"FRANKA_DATA_ROOT": str(tmp_root / "wrapperdata")}
    r = _wrapper(base, "org/ds", "", 3, extra_env=env)
    assert r.returncode == 0, r.stderr
    folders = list((tmp_root / "wrapperdata" / "recordings" / "org__ds").glob("*-record"))
    assert len(folders) == 1, folders
    m = read_manifest(folders[0])
    assert m["status"] == "done" and m["moves_arm"] is True, m["status"]
    cmd = m["command"]
    assert cmd["entry"].endswith("wrap.sh org/ds  3") or "wrap.sh" in cmd["entry"], cmd["entry"]
    assert cmd["argv"] is None and cmd["executable"] is None
    assert cmd["pid"] != os.getpid() and cmd["resume_args"] == [{"index": 4, "off": "false"}], cmd
    sess = m["sessions"]
    assert len(sess) == 1 and sess[0]["episodes_before"] is None and sess[0]["episodes_after"] == 3, sess

    # resume: second session; failing exit status recorded
    r = _wrapper(base, "org/ds", "yes", 5, 7, extra_env=env)
    assert r.returncode == 7, (r.returncode, r.stderr)
    m = read_manifest(folders[0])
    assert len(m["sessions"]) == 2 and m["status"] == "failed", m["status"]
    assert m["sessions"][1]["episodes_before"] == 3 and m["sessions"][1]["episodes_after"] == 5
    assert len(list((tmp_root / "wrapperdata" / "recordings" / "org__ds").glob("*-record"))) == 1

    # resume with no earlier recording aborts the wrapper before it does anything
    r = _wrapper(base, "other", "yes", 1, extra_env=env)
    assert r.returncode != 0 and "nothing to resume" in r.stderr, r.stderr
    assert not (tmp_root / "wrapperdata" / "recordings" / "other").exists()

    # ---- begin direct ----
    data = tmp_root / "begindata"
    benv = {"FRANKA_DATA_ROOT": str(data), "FRANKA_RUN_ENTRY": "x.sh a b", "FRANKA_RUN_ENTRY_PID": "1"}
    r = _cli("begin", "--kind", "recordings", "--dataset", "d", "--label", "record", "--moves-arm", env=benv)
    assert r.returncode == 0 and r.stdout.strip() == str(Path(r.stdout.strip())) and r.stdout.count("\n") == 1, r
    assert read_manifest(r.stdout.strip())["moves_arm"] is True
    r = _cli("begin", "--kind", "recordings", "--dataset", "d", "--label", "filter", env=benv)
    assert r.returncode == 0 and read_manifest(r.stdout.strip())["moves_arm"] is False
    r = _cli("begin", "--kind", "recordings", "--dataset", "d", "--label", "record",
             env={"FRANKA_DATA_ROOT": str(data)})
    assert r.returncode != 0 and "FRANKA_RUN_ENTRY" in r.stderr and r.stdout == "", r

    # ---- show lists a nested run, list does not ----
    nroot = tmp_root / "nested"
    os.environ["FRANKA_DATA_ROOT"] = str(nroot)
    parent = runs.new_run("training", "d", "pipe", moves_arm=False)
    child = runs.attach_run(parent.path / "stages" / "prep", "training", "prep", dataset="d")
    r = _cli("show", str(parent.path))
    assert r.returncode == 0 and "nested runs:" in r.stdout and str(child.path) in r.stdout, r.stdout
    lst = _cli("list", "--root", str(nroot)).stdout.splitlines()
    assert len(lst) == 1 and "pipe" in lst[0], lst
    assert "nested runs:" not in _cli("show", str(child.path)).stdout
