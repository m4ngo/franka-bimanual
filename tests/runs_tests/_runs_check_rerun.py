"""Checks for `runs rerun` (S4): differences, confirmation, command choice."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import runs
from runs import provenance
from runs.rerun_plan import RerunError, make_plan, rerun

REPO_ROOT = Path(runs.__file__).resolve().parents[1]
SCRIPT = """\
import sys, runs
r = runs.new_run("eval", "ds", "again", moves_arm=False)
open(r.path / "args.txt", "w").write(" ".join(sys.argv[1:]))
r.finish("done")
"""


def _git(repo: Path, *a):
    subprocess.run(("git", "-C", str(repo)) + a, check=True, capture_output=True)


def _repo(tmp: Path) -> Path:
    repo = tmp / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "t@t")
    _git(repo, "config", "user.name", "t")
    (repo / "a.txt").write_text("one\n")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "init")
    return repo


def _commit(repo: Path) -> str:
    return provenance.git_state(repo)["commit"]


def _ask(answer):
    asked = []
    def fn(prompt):
        asked.append(prompt)
        return answer
    fn.asked = asked
    return fn


def _run(path, **kw):
    buf = io.StringIO()
    code = rerun(path, out=buf, env={**os.environ, "PYTHONPATH": str(REPO_ROOT)}, **kw)
    return code, buf.getvalue()


def _newest(tmp: Path, kind: str, ds: str) -> list[Path]:
    return sorted((tmp / kind / ds).glob("*"))


def run(tmp: Path) -> None:
    repo = _repo(tmp)
    cdir = tmp / "cfg"
    (cdir / "home_poses").mkdir(parents=True)
    (cdir / "world.yaml").write_text("world: 1\n")
    script = tmp / "child.py"
    script.write_text(SCRIPT)
    os.environ["FRANKA_CONFIG_DIR"] = str(cdir)
    ckpt = tmp / "model.pt"
    ckpt.write_text("weights")
    old_commit = _commit(repo)
    command = {"argv": [str(script), "--out", "OLDDIR", "--keep", "1"], "cwd": str(tmp),
               "executable": sys.executable, "python": "3", "pid": 1,
               "output_args": ["--out", "OLDDIR"]}
    orig = runs.new_run("eval", "ds", "orig", moves_arm=False, command=command)
    orig.add_input("policy", ckpt, "checkpoint")
    orig.update(git={"commit": old_commit, "dirty": False, "dirty_files": []})

    # nothing differs yet
    plan = make_plan(orig.path, repo=repo, cdir=cdir)
    assert plan.differences == [], plan.differences
    assert plan.tokens == [sys.executable, str(script), "--keep", "1"], plan.tokens  # output_args dropped

    # now change config, delete the checkpoint, add a commit
    (cdir / "world.yaml").write_text("world: 2\n")
    ckpt.unlink()
    (repo / "a.txt").write_text("two\n")
    _git(repo, "commit", "-q", "-am", "second")
    plan = make_plan(orig.path, repo=repo, cdir=cdir)
    text = "\n".join(plan.differences)
    assert "commit differs" in text, text
    assert "config/world.yaml differs" in text and "-world: 1" in text and "+world: 2" in text, text
    assert "model.pt is missing" in text, text
    (repo / "a.txt").write_text("three\n")
    assert "today's tree has uncommitted changes" in "\n".join(
        make_plan(orig.path, repo=repo, cdir=cdir).differences)
    _git(repo, "checkout", "a.txt")

    # declining asks and runs nothing; the question is asked and differences listed first
    ask = _ask("n")
    code, out = _run(orig.path, repo=repo, cdir=cdir, input_fn=ask)
    assert code == 1 and len(ask.asked) == 1 and "commit differs" in out, out
    assert len(_newest(tmp, "eval", "ds")) == 1

    # accepting runs it with today's code, output flag dropped, rerun_of recorded
    ask = _ask("y")
    code, out = _run(orig.path, repo=repo, cdir=cdir, input_fn=ask)
    assert code == 0 and len(ask.asked) == 1, out
    folders = [p for p in _newest(tmp, "eval", "ds") if p != orig.path]
    again = [p for p in folders if p.name.endswith("-again")]
    assert len(again) == 1, folders
    assert (again[0] / "args.txt").read_text() == "--keep 1"
    assert json.loads((again[0] / "manifest.json").read_text())["rerun_of"] == str(orig.path)

    # --yes skips the question for a non-arm run
    ask = _ask("n")
    code, _ = _run(orig.path, yes=True, repo=repo, cdir=cdir, input_fn=ask)
    assert code == 0 and not ask.asked

    # moves_arm always asks, even with --yes
    arm = runs.new_run("eval", "ds", "arm", moves_arm=True, command=command)
    arm.update(git={"commit": _commit(repo), "dirty": False})
    (cdir / "world.yaml").write_text("world: 1\n")
    arm_copy = arm.path / "config" / "world.yaml"
    arm_copy.parent.mkdir(parents=True, exist_ok=True)
    arm_copy.write_text("world: 1\n")
    (arm.path / "config" / "home_poses").mkdir(exist_ok=True)
    assert make_plan(arm.path, repo=repo, cdir=cdir).differences == []
    ask = _ask("n")
    code, out = _run(arm.path, yes=True, repo=repo, cdir=cdir, input_fn=ask)
    assert code == 1 and len(ask.asked) == 1 and "commands the robot arm" in out, out
    ask = _ask("y")
    code, _ = _run(arm.path, yes=True, repo=repo, cdir=cdir, input_fn=ask)
    assert code == 0 and len(ask.asked) == 1

    # a run with no command is refused
    bare = runs.new_run("eval", "ds", "bare", moves_arm=False)
    bare.update(command=None)
    code, out = _run(bare.path, yes=True, repo=repo, cdir=cdir, input_fn=_ask("y"))
    assert code == 1 and "no recorded command" in out, out
    try:
        make_plan(bare.path, repo=repo, cdir=cdir)
    except RerunError:
        pass
    else:
        raise AssertionError("no-command run was not refused")

    # recording: resume turned off by replacing a token (entry) or removing one (argv)
    entry = {"argv": None, "cwd": str(tmp), "executable": None, "python": "3", "pid": 1,
             "output_args": [], "entry": "operate/record_data.sh my/ds 5 'pick it' true",
             "resume_args": [{"index": 4, "off": "false"}]}
    rec = runs.new_run("recordings", "my/ds", "record", moves_arm=True, command=entry)
    plan = make_plan(rec.path, repo=repo, cdir=cdir)
    assert plan.tokens == ["operate/record_data.sh", "my/ds", "5", "pick it", "false"], plan.tokens
    assert plan.cwd == tmp
    argv_cmd = {"argv": ["rec.py", "--n", "3", "--resume"], "cwd": str(tmp / "gone"),
                "executable": "/usr/bin/python3", "python": "3", "pid": 1, "output_args": [],
                "resume_args": [{"index": 3, "off": None}]}
    rec2 = runs.new_run("recordings", "my/ds", "record", moves_arm=True, command=argv_cmd)
    plan = make_plan(rec2.path, repo=repo, cdir=cdir)
    assert plan.tokens == ["/usr/bin/python3", "rec.py", "--n", "3"], plan.tokens
    assert plan.cwd == repo, plan.cwd   # cwd gone -> repo root

    # a pipeline run passes its own config.yaml copy and lists a diff when the original changed
    ypath = tmp / "pipe.yaml"
    ypath.write_text("steps: 1\n")
    pcmd = {"argv": ["policy/train_pipeline.py", "start", str(ypath)], "cwd": str(tmp),
            "executable": sys.executable, "python": "3", "pid": 1, "output_args": []}
    pipe = runs.new_run("training", "ds", "pipe", moves_arm=False, command=pcmd)
    (pipe.path / "config.yaml").write_text("steps: 1\n")
    plan = make_plan(pipe.path, repo=repo, cdir=cdir)
    assert plan.tokens[-1] == str(pipe.path / "config.yaml"), plan.tokens
    ypath.write_text("steps: 2\n")
    plan = make_plan(pipe.path, repo=repo, cdir=cdir)
    assert any("pipe.yaml changed" in d and "+steps: 2" in d for d in plan.differences), plan.differences

    # the CLI is registered
    from runs.__main__ import build_parser
    assert build_parser().parse_args(["rerun", "x", "--yes"]).yes is True
