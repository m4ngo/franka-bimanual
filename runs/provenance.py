"""What produced a run: code, config, machine, inputs. Standard library only."""

from __future__ import annotations

import getpass
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

from .layout import stamp  # noqa: F401  (re-exported)

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMODULES = ("sysid/multi-fast", "policy/sail", "policy/bspline_policy")
DIFF_CAP_BYTES = 5 * 1024 * 1024


def sha256(path: str | Path | None) -> str | None:
    if not path or not Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_provenance(path: str | Path | None) -> dict:
    """Enough to tell later whether this is the same file."""
    if not path:
        return {"path": None, "exists": False}
    p = Path(path).expanduser()
    if not p.exists():
        return {"path": str(p), "exists": False}
    st = p.stat()
    return {
        "path": str(p.resolve()),
        "exists": True,
        "sha256": sha256(p) if p.is_file() else None,
        "size_bytes": st.st_size if p.is_file() else None,
        "modified_at": stamp(st.st_mtime),
    }


def describe_lerobot_dataset(root: str | Path | None) -> dict:
    """Episode/frame counts off a LeRobot dataset's own metadata.

    Read from meta/info.json rather than by opening the dataset: this is called
    while the dataset is still being written, and decoding video to count frames
    would be absurd. Note info.json carries no repo id -- that is exactly why the
    training dataset's id is stamped onto the converted HDF5 instead.
    """
    if not root:
        return {"path": None, "exists": False}
    p = Path(root).expanduser()
    info_path = p / "meta" / "info.json"
    if not info_path.is_file():
        return {"path": str(p), "exists": p.exists(), "info": None}
    try:
        info = json.loads(info_path.read_text())
    except Exception as exc:
        return {"path": str(p), "exists": True, "info_error": repr(exc)}
    return {
        "path": str(p.resolve()),
        "exists": True,
        "episodes": info.get("total_episodes"),
        "frames": info.get("total_frames"),
        "fps": info.get("fps"),
        "robot_type": info.get("robot_type"),
        "codebase_version": info.get("codebase_version"),
    }


def dataset_fingerprint(root: str | Path) -> str | None:
    """sha256 over the `meta/` files' contents and every other file's relative path
    and size. Video is not read, only sized."""
    p = Path(root).expanduser()
    if not p.is_dir():
        return None
    h = hashlib.sha256()
    for f in sorted(x for x in p.rglob("*") if x.is_file()):
        rel = f.relative_to(p).as_posix()
        if rel.startswith("meta/"):
            h.update(f"meta {rel}\0".encode())
            h.update(f.read_bytes())
        else:
            h.update(f"data {rel} {f.stat().st_size}\0".encode())
    return h.hexdigest()


def input_entry(role: str, path: str | Path, kind: str = "file") -> dict:
    """One `inputs` row: `{role, path, kind, ...}` (see S7)."""
    if kind not in ("dataset", "checkpoint", "file"):
        raise ValueError(f"input kind must be dataset, checkpoint or file, got {kind!r}")
    p = Path(path).expanduser()
    row = {"role": role, "path": str(p.resolve() if p.exists() else p), "kind": kind,
           "exists": p.exists()}
    if kind == "dataset":
        row.update({k: v for k, v in describe_lerobot_dataset(p).items()
                    if k not in ("path", "exists")})
        row["fingerprint"] = dataset_fingerprint(p)
    elif p.exists():
        st = p.stat()
        row.update(sha256=sha256(p) if p.is_file() else None,
                   size=st.st_size if p.is_file() else None, mtime=stamp(st.st_mtime))
    return row


def _git(repo: Path, *args, strip: bool = True):
    try:
        out = subprocess.run(("git", "-C", str(repo)) + args, capture_output=True,
                             text=True, timeout=30)
        if out.returncode != 0:
            return None
        return out.stdout.strip() if strip else out.stdout
    except Exception:
        return None


def git_state(repo: Path | None = None) -> dict:
    """Commit, branch and dirtiness of the code that produced the run, plus the
    commits of the submodules that are checked out.

    A dirty tree is recorded, not hidden: a run off uncommitted changes is not
    reproducible from the commit alone and the manifest should say so.
    """
    repo = Path(repo) if repo else REPO_ROOT
    # NOT stripped: a porcelain line is `XY path` with XY exactly two columns,
    # and stripping eats the leading space of the first line -- which silently
    # took the first character off the first filename.
    status = _git(repo, "status", "--porcelain", strip=False)
    files = [l[3:] for l in (status or "").splitlines() if len(l) > 3]
    state = {
        "commit": _git(repo, "rev-parse", "HEAD"),
        "branch": _git(repo, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(files) if status is not None else None,
        "dirty_files": sorted(files)[:50],
    }
    subs = {}
    for sub in SUBMODULES:
        if (repo / sub / ".git").exists():
            subs[sub] = _git(repo / sub, "rev-parse", "HEAD")
    if subs:
        state["submodules"] = subs
    # A container has no .git; its build stamps the `git describe` it came from.
    if os.environ.get("FRANKA_WS_IMAGE"):
        state["image"] = os.environ["FRANKA_WS_IMAGE"]
    return state


def save_git_diff(run_path: Path, git: dict, repo: Path | None = None) -> None:
    """When the tree is dirty, keep `git diff HEAD` as `git.diff` in the run folder
    (skipped, with `git.diff_skipped`, if over 5 MB). Mutates `git`."""
    if not git.get("dirty"):
        return
    repo = Path(repo) if repo else REPO_ROOT
    try:
        out = subprocess.run(("git", "-C", str(repo), "diff", "HEAD"),
                             capture_output=True, timeout=60)
    except Exception as exc:
        git["diff_skipped"] = f"git diff failed: {exc!r}"
        return
    if out.returncode != 0:
        git["diff_skipped"] = "git diff failed"
    elif len(out.stdout) > DIFF_CAP_BYTES:
        git["diff_skipped"] = f"diff is {len(out.stdout)} bytes, over the {DIFF_CAP_BYTES} byte cap"
    else:
        (Path(run_path) / "git.diff").write_bytes(out.stdout)


def config_dir() -> Path:
    env = os.environ.get("FRANKA_CONFIG_DIR")
    return Path(env).expanduser() if env else REPO_ROOT / "config"


def config_files(cdir: Path | None = None) -> list[Path]:
    cdir = Path(cdir) if cdir else config_dir()
    return sorted(list(cdir.glob("*.yaml")) + list((cdir / "home_poses").glob("*.json")))


def config_hashes(cdir: Path | None = None) -> dict[str, str]:
    """`{relative path: sha256}` for every `config/*.yaml` and `config/home_poses/*.json`."""
    cdir = Path(cdir) if cdir else config_dir()
    return {f.relative_to(cdir).as_posix(): sha256(f) for f in config_files(cdir)}


def copy_config(run_path: Path, cdir: Path | None = None) -> None:
    """Save the config files in force under `<run>/config/`."""
    cdir = Path(cdir) if cdir else config_dir()
    for f in config_files(cdir):
        dest = Path(run_path) / "config" / f.relative_to(cdir)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, dest)


def machine_state() -> dict:
    return {
        "host": socket.gethostname(),
        "user": _user(),
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "cwd": os.getcwd(),
        "argv": list(sys.argv),
    }


def _user() -> str | None:
    try:
        return getpass.getuser()
    except Exception:
        return os.environ.get("USER")


def episodes_in(dataset_root: str | Path) -> int | None:
    """`total_episodes` from `<dataset_root>/meta/info.json`, or None when absent."""
    try:
        return json.loads((Path(dataset_root) / "meta" / "info.json").read_text()).get("total_episodes")
    except Exception:
        return None
