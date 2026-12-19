"""Rerun a run (S4): pick the command, list what differs from the recorded state, ask, run.

Standard library only. Git and config roots are arguments so the checks can point them
at temporary copies.
"""

from __future__ import annotations

import difflib
import os
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from . import provenance
from .manifest import FILE, load_raw
from .run import ENV_RERUN_OF

DIFF_LINES = 20


class RerunError(Exception):
    """The run cannot be rerun; the message says why."""


@dataclass
class Plan:
    tokens: list[str]
    cwd: Path
    differences: list[str] = field(default_factory=list)
    moves_arm: bool = False


def _first_command(doc: dict) -> dict | None:
    sessions = doc.get("sessions")
    if doc.get("kind") == "recordings" and sessions:
        return sessions[0].get("command")
    return doc.get("command")


def _apply_resume(tokens: list[str], resume_args) -> list[str]:
    """Replace the token at each `index` with `off`, or drop it when `off` is null."""
    out = list(tokens)
    for item in sorted(resume_args or [], key=lambda r: -r["index"]):
        i = item["index"]
        if not 0 <= i < len(out):
            raise RerunError(f"resume_args index {i} is outside the {len(out)}-token command")
        if item.get("off") is None:
            del out[i]
        else:
            out[i] = item["off"]
    return out


def _drop_output_args(tokens: list[str], output_args) -> list[str]:
    """Remove the output flag(s) and value(s): the whole recorded run of tokens when it
    appears contiguously, else each item's first occurrence."""
    out = list(tokens)
    items = [str(a) for a in output_args or []]
    if not items:
        return out
    n = len(items)
    for i in range(len(out) - n + 1):
        if out[i:i + n] == items:
            return out[:i] + out[i + n:]
    for item in items:
        if item in out:
            out.remove(item)
    return out


def build_command(doc: dict, run_dir: Path, repo: Path) -> tuple[list[str], Path, list[str]]:
    """`(argv, cwd, notes)` for the rerun. Raises RerunError for a run with no command."""
    cmd = _first_command(doc)
    if not cmd or not (cmd.get("entry") or cmd.get("argv")):
        raise RerunError(f"{run_dir} has no recorded command (a migrated run?), so there is "
                         "nothing to repeat. Start the run again by hand.")
    notes: list[str] = []
    if cmd.get("entry"):
        tokens = shlex.split(cmd["entry"])
        prefix: list[str] = []
    else:
        tokens = [str(a) for a in cmd["argv"]]
        prefix = [cmd["executable"]] if cmd.get("executable") else []
    tokens = _apply_resume(tokens, cmd.get("resume_args"))
    tokens = _drop_output_args(tokens, cmd.get("output_args"))
    cwd = Path(cmd["cwd"]) if cmd.get("cwd") and Path(cmd["cwd"]).is_dir() else repo
    if doc.get("kind") == "training" and (run_dir / "config.yaml").is_file():
        copy = run_dir / "config.yaml"
        for i, tok in enumerate(tokens):
            if tok.endswith((".yaml", ".yml")):
                original = Path(tok) if Path(tok).is_absolute() else cwd / tok
                tokens[i] = str(copy)
                if not original.is_file():
                    notes.append(f"pipeline yaml {original} no longer exists; using the run's copy")
                elif original.read_text() != copy.read_text():
                    notes.append(f"pipeline yaml {original} changed since the run; "
                                 "running the run's copy:\n" + _udiff(copy, original))
                break
    return prefix + tokens, cwd, notes


def _udiff(old: Path, new: Path) -> str:
    a = old.read_text(errors="replace").splitlines()
    b = new.read_text(errors="replace").splitlines()
    lines = list(difflib.unified_diff(a, b, f"then: {old.name}", f"now: {new.name}",
                                      lineterm="", n=1))
    if len(lines) > DIFF_LINES:
        lines = lines[:DIFF_LINES] + [f"... ({len(lines) - DIFF_LINES} more diff lines)"]
    return "\n".join("    " + l for l in lines)


def _config_differences(run_dir: Path, cdir: Path) -> list[str]:
    saved = run_dir / "config"
    if not saved.is_dir():
        return ["no config/ copy in the run folder; cannot compare config"]
    out = []
    then = {p.relative_to(saved).as_posix(): p for p in saved.rglob("*") if p.is_file()}
    now = {p.relative_to(cdir).as_posix(): p for p in provenance.config_files(cdir)}
    for rel in sorted(set(then) | set(now)):
        if rel not in now:
            out.append(f"config/{rel} was in the run and is gone now")
        elif rel not in then:
            out.append(f"config/{rel} is new since the run")
        elif provenance.sha256(then[rel]) != provenance.sha256(now[rel]):
            out.append(f"config/{rel} differs:\n{_udiff(then[rel], now[rel])}")
    return out


def _input_differences(doc: dict) -> list[str]:
    out = []
    for row in doc.get("inputs") or []:
        path, kind, role = row.get("path"), row.get("kind"), row.get("role")
        label = f"input {role or kind} {path}"
        if not path or not Path(path).exists():
            out.append(f"{label} is missing")
        elif kind == "dataset":
            if row.get("fingerprint") and provenance.dataset_fingerprint(path) != row["fingerprint"]:
                out.append(f"{label} changed (fingerprint differs)")
        elif row.get("sha256") and Path(path).is_file() and provenance.sha256(path) != row["sha256"]:
            out.append(f"{label} changed (sha256 differs)")
    return out


def differences(doc: dict, run_dir: Path, repo: Path, cdir: Path) -> list[str]:
    out = []
    git = doc.get("git") or {}
    now = provenance.git_state(repo)
    then_commit, now_commit = git.get("commit"), now.get("commit")
    if then_commit != now_commit:
        out.append(f"commit differs: run {str(then_commit)[:10]}, now {str(now_commit)[:10]}")
    if git.get("dirty"):
        files = ", ".join(git.get("dirty_files") or [])
        out.append("the recorded run had uncommitted changes" + (f" ({files})" if files else ""))
    if now.get("dirty"):
        out.append("today's tree has uncommitted changes (" + ", ".join(now.get("dirty_files") or []) + ")")
    out += _config_differences(run_dir, cdir)
    out += _input_differences(doc)
    return out


def make_plan(run_dir: Path, *, repo: Path | None = None, cdir: Path | None = None) -> Plan:
    run_dir = Path(run_dir).expanduser().resolve()
    if not (run_dir / FILE).is_file():
        raise RerunError(f"{run_dir} has no manifest.json")
    repo = Path(repo) if repo else provenance.REPO_ROOT
    cdir = Path(cdir) if cdir else provenance.config_dir()
    doc = load_raw(run_dir)
    tokens, cwd, notes = build_command(doc, run_dir, repo)
    diffs = differences(doc, run_dir, repo, cdir) + notes
    return Plan(tokens, cwd, diffs, bool(doc.get("moves_arm")))


def rerun(run_dir, *, yes: bool = False, repo=None, cdir=None, input_fn=input,
          out=None, env=None) -> int:
    """List differences, ask, run. Returns the child's exit code (1 when declined or
    refused)."""
    out = out or sys.stdout
    say = lambda s="": print(s, file=out)
    run_dir = Path(run_dir).expanduser().resolve()
    try:
        plan = make_plan(run_dir, repo=repo, cdir=cdir)
    except RerunError as exc:
        say(f"rerun: {exc}")
        return 1
    say(f"Rerun of {run_dir}")
    say("  command: " + shlex.join(plan.tokens))
    say(f"  in:      {plan.cwd}")
    if plan.differences:
        say("Differences from the recorded run (it runs with today's code and config):")
        for d in plan.differences:
            say("  - " + d.replace("\n", "\n    "))
    else:
        say("No differences from the recorded run.")
    if plan.moves_arm:
        say("This run commands the robot arm.")
    if plan.moves_arm or not yes:
        try:
            answer = input_fn("Run it now? [y/N] ").strip().lower()
        except EOFError:
            answer = ""
        if answer not in ("y", "yes"):
            say("Not run.")
            return 1
    child_env = dict(os.environ if env is None else env)
    child_env[ENV_RERUN_OF] = str(run_dir)
    try:
        return subprocess.run(plan.tokens, cwd=plan.cwd, env=child_env).returncode
    except OSError as exc:
        say(f"rerun: could not start the command: {exc}")
        return 127
