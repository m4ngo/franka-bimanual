"""Creating, resuming and finishing a run folder. Standard library only."""

from __future__ import annotations

import os
import socket
import sys
from pathlib import Path

from . import provenance
from .layout import KINDS, data_root, dataset_segment, make_folder, newest_folder, stamp
from .manifest import FILE, SCHEMA, jsonable, load_raw, manifest_path, write_manifest

STATUSES = ("running", "done", "failed", "interrupted")
ENV_PARENT = "FRANKA_RUN_PARENT"
ENV_RERUN_OF = "FRANKA_RUN_RERUN_OF"


# ---------------------------------------------------------------------------
# The command block
# ---------------------------------------------------------------------------

def _resume_from_env() -> list[dict] | None:
    """`FRANKA_RUN_RESUME_ARG=<n>=<off>` from a shell wrapper: token `n` of `entry`
    becomes `<off>` on rerun (empty `<off>` removes it)."""
    raw = os.environ.get("FRANKA_RUN_RESUME_ARG")
    if not raw or "=" not in raw:
        return None
    index, _, off = raw.partition("=")
    try:
        return [{"index": int(index), "off": off or None}]
    except ValueError:
        return None


def _resume_from_argv(argv: list[str]) -> list[dict] | None:
    """A Python recorder's own `--resume` flag: `--resume <value>` names the value
    (`off: "false"`), a bare `--resume` names the flag (`off: None`)."""
    for i, tok in enumerate(argv):
        if tok == "--resume":
            nxt = argv[i + 1] if i + 1 < len(argv) else None
            if nxt is not None and not nxt.startswith("-"):
                return [{"index": i + 1, "off": "false"}]
            return [{"index": i, "off": None}]
        if tok.startswith("--resume="):
            return [{"index": i, "off": "--resume=false"}]
    return None


def command_block(output_args=(), resume_args=None, *, kind: str | None = None) -> dict:
    """How this process was started (S7). `entry` is recorded only when the process
    is a direct child of the wrapper that exported `FRANKA_RUN_ENTRY` and
    `FRANKA_RUN_ENTRY_PID`, so grandchildren never inherit it."""
    argv = list(sys.argv)
    block = {
        "argv": argv,
        "cwd": os.getcwd(),
        "executable": sys.executable,
        "python": sys.version.split()[0],
        "pid": os.getpid(),
        "output_args": [str(a) for a in output_args],
    }
    entry = os.environ.get("FRANKA_RUN_ENTRY")
    if entry and os.environ.get("FRANKA_RUN_ENTRY_PID") == str(os.getppid()):
        block["entry"] = entry
    if resume_args is None and kind == "recordings":
        resume_args = _resume_from_env() if "entry" in block else _resume_from_argv(argv)
    if resume_args is not None:
        block["resume_args"] = resume_args
    return block


def wrapper_command(output_args=(), resume_args=None) -> dict:
    """The command block for `runs begin`: the wrapper's, not Python's. `entry` comes
    from `FRANKA_RUN_ENTRY` with no parent-pid check, `pid` is the wrapper's
    (`FRANKA_RUN_ENTRY_PID`), `argv` and `executable` are null."""
    entry = os.environ.get("FRANKA_RUN_ENTRY")
    if not entry:
        raise RuntimeError("FRANKA_RUN_ENTRY is not set: `runs begin` is for shell wrappers "
                           "that export it (S3).")
    pid = os.environ.get("FRANKA_RUN_ENTRY_PID")
    block = {
        "argv": None,
        "cwd": os.getcwd(),
        "executable": None,
        "python": sys.version.split()[0],
        "pid": int(pid) if pid and pid.isdigit() else os.getpid(),
        "output_args": [str(a) for a in output_args],
        "entry": entry,
    }
    if resume_args is None:
        resume_args = _resume_from_env()
    if resume_args is not None:
        block["resume_args"] = resume_args
    return block


def take_rerun_of() -> str | None:
    """Read and remove `FRANKA_RUN_RERUN_OF`: only the first run a process makes
    records `rerun_of`, never its grandchildren."""
    return os.environ.pop(ENV_RERUN_OF, None)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def _session(command: dict, git: dict, episodes_before) -> dict:
    return {"started_at": stamp(), "finished_at": None, "status": "running",
            "reason": None, "command": command, "git": git,
            "episodes_before": episodes_before, "episodes_after": None}


class Run:
    """One run folder and its manifest. A context manager: leaving the block
    finishes the run (`done`, `failed` or `interrupted`) and re-raises."""

    def __init__(self, path: Path, manifest: dict):
        self.path = Path(path)
        self.manifest = manifest
        self._finished = False

    @classmethod
    def open(cls, path: str | Path) -> "Run":
        """An existing run, manifest as written (no normalising)."""
        p = Path(path).expanduser()
        return cls(p.parent if p.name == FILE else p, load_raw(p))

    # -- writing ----------------------------------------------------------
    def write(self) -> Path:
        self.manifest["updated_at"] = stamp()
        return write_manifest(self.path, self.manifest)

    def update(self, **fields) -> None:
        self.manifest.update(jsonable(fields))
        self.write()

    def add_input(self, role: str, path: str | Path, kind: str = "file") -> dict:
        row = provenance.input_entry(role, path, kind)
        self.manifest.setdefault("inputs", []).append(row)
        self.write()
        return row

    def _apply_finish(self, status: str, reason: str | None) -> None:
        if status not in STATUSES:
            raise ValueError(f"status must be one of {STATUSES}, got {status!r}")
        now = stamp()
        m = self.manifest
        m.update(status=status, reason=reason, updated_at=now,
                 finished_at=None if status == "running" else now)
        sessions = m.get("sessions")
        if sessions:
            s = sessions[-1]
            s.update(status=status, reason=reason, finished_at=m["finished_at"])
            s["episodes_after"] = provenance.episodes_in(self.path / "dataset")
        self._finished = status != "running"

    def finish(self, status: str = "done", reason: str | None = None) -> None:
        self._apply_finish(status, reason)
        self.write()

    # -- context manager --------------------------------------------------
    def __enter__(self) -> "Run":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if self._finished:
            return False
        if exc_type is None:
            self.finish("done")
        elif issubclass(exc_type, KeyboardInterrupt):
            self.finish("interrupted", "KeyboardInterrupt")
        elif issubclass(exc_type, SystemExit):
            code = exc.code
            if code is None or code == 0:
                self.finish("done")
            else:
                self.finish("failed", f"SystemExit: {code}")
        else:
            self.finish("failed", f"{exc_type.__name__}: {exc}")
        return False


def _base_manifest(kind, dataset, label, run_id, moves_arm, command, git, inputs) -> dict:
    now = stamp()
    return {
        "schema": SCHEMA,
        "kind": kind,
        "dataset": dataset,
        "label": label,
        "run_id": run_id,
        "status": "running",
        "reason": None,
        "created_at": now,
        "updated_at": now,
        "finished_at": None,
        "command": command,
        "git": git,
        "config": provenance.config_hashes(),
        "inputs": [],
        "machine": {"host": socket.gethostname(), "user": provenance._user()},
        "moves_arm": bool(moves_arm),
    }


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


def _attach_inputs(run: Run, inputs) -> None:
    for item in inputs:
        if isinstance(item, dict):
            run.manifest["inputs"].append(item)
        else:
            role, path, *rest = item
            run.manifest["inputs"].append(provenance.input_entry(role, path, *rest))


def new_run(kind: str, dataset: str, label: str, *, moves_arm: bool, inputs=(),
            output_args=(), root=None, kind_dir=None, when: float | None = None,
            command: dict | None = None, resume_args=None) -> Run:
    """Create `<root>/<kind>/<dataset segment>/<ts>-<label>/` and its manifest
    (`status: running`). `kind_dir` names the `<root>/<kind>` folder directly (the
    rollout writers pass their own root); `command` replaces the one built from this
    process (`runs begin`). Exports FRANKA_RUN_PARENT for attach_run."""
    _check_kind(kind)
    parent = Path(kind_dir).expanduser() if kind_dir else data_root(root) / kind
    path = make_folder(parent / dataset_segment(dataset), label, when)
    command = command or command_block(output_args, resume_args, kind=kind)
    git = provenance.git_state()
    provenance.save_git_diff(path, git)
    manifest = _base_manifest(kind, dataset, dataset_segment(label), path.name,
                              moves_arm, command, git, inputs)
    if kind == "recordings":
        manifest["sessions"] = [_session(command, dict(git), provenance.episodes_in(path / "dataset"))]
    rerun_of = take_rerun_of()
    if rerun_of:
        manifest["rerun_of"] = rerun_of
    run = Run(path, manifest)
    _attach_inputs(run, inputs)
    provenance.copy_config(path)
    run.write()
    os.environ[ENV_PARENT] = str(path)
    return run


def resume_run(kind: str, dataset: str, label: str, *, root=None, kind_dir=None,
               command: dict | None = None, resume_args=None) -> Run:
    """Continue the newest `<ts>-<label>` folder for this dataset: appends a session
    and sets the run `running` again. Raises if there is none."""
    _check_kind(kind)
    parent = (Path(kind_dir).expanduser() if kind_dir else data_root(root) / kind) / dataset_segment(dataset)
    path = newest_folder(parent, label)
    if path is None or not (path / FILE).is_file():
        raise FileNotFoundError(
            f"nothing to resume: no earlier '*-{dataset_segment(label)}' run for dataset "
            f"{dataset!r} under {parent}. Start a new one instead.")
    run = Run.open(path)
    command = command or command_block((), resume_args, kind=kind)
    m = run.manifest
    if not m.get("sessions"):
        m["sessions"] = [_session(m.get("command"), m.get("git") or {}, None)
                         | {"started_at": m.get("created_at"), "status": m.get("status"),
                            "finished_at": m.get("finished_at")}]
    git = provenance.git_state()
    m["sessions"].append(_session(command, git, provenance.episodes_in(path / "dataset")))
    m.update(status="running", reason=None, finished_at=None)
    run.write()
    os.environ[ENV_PARENT] = str(path)
    return run


def attach_run(path: str | Path, kind: str, label: str, *, dataset: str | None = None,
               moves_arm: bool = False, inputs=(), output_args=(),
               command: dict | None = None) -> Run:
    """A nested run: write `manifest.json` in an existing output folder with `parent`
    set to the nearest enclosing folder that has a manifest. No dated folder is made.

    With no enclosing manifest, FRANKA_RUN_PARENT is used when `path` lies inside
    it; with neither the run simply has no `parent`."""
    _check_kind(kind)
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    parent = next((q for q in p.parents if (q / FILE).is_file()), None)
    if parent is None:
        env = os.environ.get(ENV_PARENT)
        if env and (Path(env).resolve() == p.parent or Path(env).resolve() in p.parents):
            parent = Path(env).resolve()
    if dataset is None:
        dataset = (load_raw(parent).get("dataset") if parent and (parent / FILE).is_file() else None) or "unknown"
    command = command or command_block(output_args, kind=kind)
    manifest = _base_manifest(kind, dataset, dataset_segment(label), p.name, moves_arm,
                              command, provenance.git_state(), inputs)
    if (p / FILE).is_file():
        old = load_raw(p)
        manifest = {**old, **manifest, "created_at": old.get("created_at", manifest["created_at"])}
    if parent:
        manifest["parent"] = str(parent)
    rerun_of = take_rerun_of()
    if rerun_of:
        manifest["rerun_of"] = rerun_of
    run = Run(p, manifest)
    _attach_inputs(run, inputs)
    run.write()
    return run


def finish_session(run, status: str, reason: str | None = None) -> Run:
    """Finish the latest session of a run given as a `Run` or a folder path."""
    if not isinstance(run, Run):
        run = Run.open(run)
    run.finish(status, reason)
    return run
