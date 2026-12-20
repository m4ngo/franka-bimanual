#!/usr/bin/env python3
"""Static check of the repository layout. Stdlib only; imports nothing from the repo.

    python3 tests/repo_tests/check_layout.py

Runs from any folder, reads the tracked files (`git ls-files`) and lists every
problem, then exits 1. Exit 0 means none. The checks:

  1. No `sys.path` edit (insert/append/extend, `sys.path = ...`, `sys.path[...] = ...`,
     `sys.path += ...`) outside `sysid/multifast.py`.
  2. Every absolute import of a workspace package, `franka_config` or one of the five
     robot packages names a module file that exists in the repo. Resolved from the
     layout on disk, not by importing. `from pkg import name` must also name a
     submodule when `pkg/__init__.py` is empty.
  3. No bare sibling import: no import whose first name is `baselines`,
     `residual_wrapper`, `scripts`, or the stem of another tracked .py file. The NUC
     modules' flat fallbacks (inside `except`) and imports between files in
     `tests/` are allowed.
  4. No module or package named after a workspace package, `tests`, or a third-party
     name the repo imports (it would shadow the real one when a file is run by path).
  5. Every repo-relative path literal in tracked .py, .sh, .slurm, .yaml/.yml, .md and
     Dockerfile* files that starts with a top-level folder and ends in a file
     extension exists. Paths inside the three submodules, and paths with a
     placeholder (`<`, `{`, `*`, `$`), are skipped.
  6. No tracked file names an old location (see OLD_NAMES), outside the allowlist.

Scope: tracked files, minus the three submodules and `docs/plans`, `docs/maps`.
"""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Top-level folders of the layout.
TOP_FOLDERS = ("robot", "operate", "config", "calibration", "policy", "rollouts", "sysid",
               "viz", "tests")
WORKSPACE_PACKAGES = ("operate", "calibration", "policy", "rollouts", "sysid", "viz")
ROBOT_PACKAGES = ("lerobot_robot_bimanual_franka", "lerobot_teleoperator_gello",
                  "lerobot_teleoperator_spacemouse", "lerobot_camera_arv",
                  "lerobot_camera_framos")
# Where each importable top-level name lives: (folder holding the project, first name).
IMPORT_BASES = {
    **{p: ROOT for p in WORKSPACE_PACKAGES},
    **{p: ROOT / "robot" / p for p in ROBOT_PACKAGES},
    "franka_config": ROOT / "config" / "franka_config",
}

SUBMODULES = ("sysid/multi-fast", "policy/sail", "policy/bspline_policy")
EXCLUDED = SUBMODULES + ("docs/plans", "docs/maps")

# Files that may edit sys.path.
SYS_PATH_OK = {"sysid/multifast.py"}

# Modules that run on the NUC and keep a relative-then-flat try/except import.
NUC_MODULES = {"pylibfranka_server.py", "pylibfranka_control.py", "pylibfranka_shm.py",
               "osc_torque_controller.py", "torque_config.py", "franka_jacobian.py"}

# Names no module or package of ours may carry (S2.6).
CLASH_NAMES = set(WORKSPACE_PACKAGES) | {"tests", "libero", "robosuite", "lerobot", "utils", "cfg",
                                         "scripts", "robomimic", "diffusion_policy"}

# Old names that must not be imported as the first name of a bare import.
OLD_IMPORT_NAMES = {"baselines", "residual_wrapper", "scripts"}

PATH_EXTS = {".py", ".sh", ".slurm", ".yaml", ".yml", ".md"}

# Check 5: paths named in text that are missing on purpose.
MISSING_PATH_OK = {
    # cam_7's calibration file never existed in the repo; only its path moved.
    "calibration/cam_7_matrices.txt",
    # Example names the docs give for files the user supplies; none was tracked before the
    # move either (`git ls-tree d5321e9` has no data.hdf5, example.yaml or pickup-bowl.yaml).
    "sysid/data.hdf5",
    "policy/pipelines/example.yaml",
    # `config/home_poses/NAME.json` in operate/home_pose.py is a placeholder for a saved name.
    "config/home_poses/NAME.json",
    "policy/pipelines/pickup-bowl.yaml",
}

# Check 6: old locations. Each is (regex, description). A match is skipped when the
# path-like token around it is allowed (ALLOWED_TOKEN_PARTS).
# A name that follows a top-level folder (`rollouts/baselines/`) is the new location.
_UNDER_TOP = "".join(f"(?<!{t}/)" for t in TOP_FOLDERS)
OLD_NAMES = (
    (re.compile(r"(?<![\w-])scripts/"), "scripts/"),
    (re.compile(r"(?<![\w-])(?<!rollouts/)baselines/"), "baselines/"),
    (re.compile(r"(?:-m|from|import)\s+baselines\b"), "baselines module"),
    (re.compile(r"residual_wrapper"), "residual_wrapper"),
    (re.compile(r"frames/camera"), "frames/camera"),
    (re.compile(r"(?<![\w-])(?<!config/)home_poses/"), "top-level home_poses/"),
    (re.compile(r"(?<![\w-])(?<!policy/)pipelines/"), "top-level pipelines/"),
    (re.compile(r"(?<!sysid/)(?<![\w-])multi-fast/"), "multi-fast/ outside sysid/"),
)
# A match is allowed when the token around it contains one of these. Each entry is a
# place that is not in this repo, or is inside a submodule (so not an old location).
ALLOWED_TOKEN_PARTS = (
    "sysid/multi-fast/",     # inside the multi-fast submodule (its own scripts/, etc.)
    "policy/sail/",          # inside the SAIL submodule
    "policy/bspline_policy/",  # inside the B-Spline submodule
    "franka_data/",          # the data folder outside the repo: ~/franka_data/...
    "libero_data/",          # the LIBERO demos folder outside the repo
    "/tmp/",                 # scratch paths in examples
    "robomimic/scripts/",    # robomimic's own scripts/ folder (inside the SAIL fork)
)
# Check 6: single lines allowed to name an old location, as (file, text found on the line).
OLD_NAMES_LINE_OK = (
    # The README tells the user to delete the empty folders git leaves behind after the move.
    ("README.md", "remove the old empty `multi-fast/` and `baselines/` folders"),
    # Tree drawings in CLAUDE.md list a folder under its new parent: `config/` > `home_poses/`,
    # `policy/` > `pipelines/`, `rollouts/` > `baselines/`.
    ("CLAUDE.md", "├── policy/  "),
    ("CLAUDE.md", "├── rollouts/  "),
    # runs/ names the config files it hashes relative to config/ (`home_poses/*.json`).
    ("runs/provenance.py", "`home_poses/*.json`"),
    ("tests/runs_tests/_runs_check_core.py", '"home_poses/a.json"'),
    # SAIL's fork of robomimic has its own scripts/train.py (inside the policy/sail submodule).
    # sysid/panda_traj.py cites scripts of the external tsrobcvai/panda_control repo.
    ("sysid/panda_traj.py", "gen_excitation_traj.py"),
    ("sysid/panda_traj.py", "gen_chirp_traj.py"),
    # A link into the B-Spline submodule, written relative to policy/ (bspline_policy/...).
    ("policy/BSPLINE_POLICY.md", "bspline_policy/bspline_policy/bspline_policy/scripts/"),
    ("policy/SAIL.md", "(`scripts/train.py:235`)"),
    # openpi's own scripts/serve_policy.py, in the openpi repo (not this one).
    ("rollouts/residual/openpi_policy_wrapper.py", "scripts/serve_policy.py"),
    ("rollouts/residual/run_residual_openpi.py", "scripts/serve_policy.py"),
    # Says that both repos (this one and multi-fast) have a scripts/ folder.
    ("rollouts/libero_sim/collect_pi05.py", "both repos have a `scripts/`"),
    # On Tillicum the cluster-side copy of multi-fast keeps its own name `multi-fast/` and its
    # own `scripts/cluster/` paths (sync.sh writes `$DEST/multi-fast/`), so these are not old
    # locations in this repo.
    ("policy/tillicum/sync.sh", "scripts/cluster/"),
    ("policy/tillicum/sync.sh", "$DEST/multi-fast/"),
    ("NEW_DIFFUSION_POLICY_ARCH.md", "scripts/cluster/"),
    ("policy/sail_bridge/train.py", "(scripts/train.py:235)"),
)
# Whole files allowed to name old locations.
OLD_NAMES_FILE_OK = {
    ".gitmodules": "git keeps the old submodule names here on purpose (existing clones' .git/modules)",
    "tests/repo_tests/check_layout.py": "this file lists the old names",
}

TOKEN = re.compile(r"[\w./~${}@:+=-]+")
PATH_LITERAL = re.compile(
    r"(?P<path>(?:" + "|".join(TOP_FOLDERS) + r")/[\w./-]*\.[A-Za-z][A-Za-z0-9]{0,5})(?![\w<{*$%/])")
STDLIB = set(getattr(sys, "stdlib_module_names", ()))

problems: list[str] = []


def problem(rel: str, line: int | None, check: int, msg: str) -> None:
    where = f"{rel}:{line}" if line else rel
    problems.append(f"{where}: [{check}] {msg}")


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z"], check=True,
                         capture_output=True).stdout.decode()
    files = []
    for rel in out.split("\0"):
        if not rel:
            continue
        if any(rel == e or rel.startswith(e + "/") for e in EXCLUDED):
            continue
        if (ROOT / rel).is_file():
            files.append(rel)
    return files


def read(rel: str) -> str | None:
    try:
        return (ROOT / rel).read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return None


# ---------------------------------------------------------------------------
# Python checks (1-4)
# ---------------------------------------------------------------------------

def is_sys_path(node: ast.AST) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr == "path"
            and isinstance(node.value, ast.Name) and node.value.id == "sys")


def resolve_module(parts: list[str]) -> tuple[bool, Path | None]:
    """Does `a.b.c` name a module file or package in the layout? Returns (found, path)."""
    base = IMPORT_BASES[parts[0]]
    path = base
    for i, part in enumerate(parts):
        path = path / part
        last = i == len(parts) - 1
        if last:
            if path.with_suffix(".py").is_file():
                return True, path.with_suffix(".py")
            if (path / "__init__.py").is_file():
                return True, path / "__init__.py"
            return False, None
        if not (path / "__init__.py").is_file():
            return False, None
    return False, None


def handler_nodes(tree: ast.AST) -> set[int]:
    """Ids of every node inside an `except` body."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            for h in node.handlers:
                for stmt in h.body:
                    ids.update(id(n) for n in ast.walk(stmt))
    return ids


def check_python(rel: str, text: str, stems: dict[str, set[str]]) -> None:
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as e:
        problem(rel, e.lineno, 1, f"syntax error: {e.msg}")
        return
    name = Path(rel).name
    in_handler = handler_nodes(tree) if name in NUC_MODULES else set()
    own_folder = str(Path(rel).parent)

    for node in ast.walk(tree):
        # 1. sys.path edits
        if rel not in SYS_PATH_OK:
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr in ("insert", "append", "extend")
                    and is_sys_path(node.func.value)):
                problem(rel, node.lineno, 1, f"sys.path.{node.func.attr}(...)")
            targets = []
            if isinstance(node, ast.Assign):
                targets = node.targets
            elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
                targets = [node.target]
            for t in targets:
                if is_sys_path(t) or (isinstance(t, ast.Subscript) and is_sys_path(t.value)):
                    problem(rel, node.lineno, 1, "assignment to sys.path")

        # imports
        mods: list[tuple[str, list[str]]] = []   # (dotted module, imported names)
        if isinstance(node, ast.Import):
            mods = [(a.name, []) for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods = [(node.module, [a.name for a in node.names])]
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "import_module" and node.args
              and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            mods = [(node.args[0].value, [])]
        for dotted, names in mods:
            parts = dotted.split(".")
            first = parts[0]
            if first in IMPORT_BASES:
                # 2. resolves to a file in the repo
                found, path = resolve_module(parts)
                if not found:
                    problem(rel, node.lineno, 2, f"import {dotted} does not resolve to a file in the repo")
                elif path.name == "__init__.py" and path.stat().st_size == 0:
                    for n in names:
                        if n != "*" and not resolve_module(parts + [n])[0]:
                            problem(rel, node.lineno, 2,
                                    f"from {dotted} import {n}: {dotted} has an empty __init__.py and no module {n}")
                continue
            # 3. bare sibling imports
            if id(node) in in_handler:
                continue
            if first in OLD_IMPORT_NAMES:
                problem(rel, node.lineno, 3, f"import of old location {first!r}")
            elif first in stems and first not in STDLIB:
                folders = stems[first]
                if own_folder.startswith("tests/") and own_folder in folders:
                    continue   # tests/ files import a sibling in their own folder by bare name
                problem(rel, node.lineno, 3,
                        f"bare sibling import {first!r} (a tracked file {first}.py exists in "
                        f"{', '.join(sorted(folders))}); use the qualified import")


def check_names(py_files: list[str]) -> None:
    """4. No module or package named after a workspace package or a third-party name."""
    seen: set[str] = set()
    for rel in py_files:
        parts = Path(rel).with_suffix("").parts
        for i, part in enumerate(parts):
            if part == "__init__":
                continue
            if i == 0 and part in TOP_FOLDERS:
                continue    # the top-level folder itself
            if part in CLASH_NAMES:
                key = "/".join(parts[:i + 1])
                if key not in seen:
                    seen.add(key)
                    problem(key, None, 4, f"{part!r} is a workspace or third-party name")


# ---------------------------------------------------------------------------
# Text checks (5, 6)
# ---------------------------------------------------------------------------

def wants_path_check(rel: str) -> bool:
    name = Path(rel).name
    return Path(rel).suffix in PATH_EXTS or name.startswith("Dockerfile")


def in_submodule(path: str) -> bool:
    return any(path == s or path.startswith(s + "/") for s in SUBMODULES)


def check_path_literals(rel: str, text: str) -> None:
    for lineno, line in enumerate(text.splitlines(), 1):
        for m in PATH_LITERAL.finditer(line):
            path = m.group("path")
            before = line[:m.start()]
            # Repo-relative only when nothing path-like comes before it, or the part
            # before it is a variable or the workspace folder (`$REPO_ROOT/`, `franka_ws/`).
            if before and before[-1] not in " \t\"'`([=:,;<>@|\\":
                if before.endswith("/"):
                    prev = TOKEN.findall(before[:-1])
                    prev = prev[-1] if prev else ""
                    if not (re.fullmatch(r"\$\{?\w+\}?", prev) or prev.endswith("franka_ws")):
                        continue
                else:
                    continue
            if "..." in path:
                continue   # elided path in prose (`robot/pkg/.../file.py`)
            if in_submodule(path) or path in MISSING_PATH_OK:
                continue
            if not (ROOT / path).exists():
                problem(rel, lineno, 5, f"path does not exist: {path}")


def check_old_names(rel: str, text: str) -> None:
    if rel in OLD_NAMES_FILE_OK:
        return
    for lineno, line in enumerate(text.splitlines(), 1):
        squeezed = re.sub(r" {2,}", "  ", line)
        if any(rel == f and frag in squeezed for f, frag in OLD_NAMES_LINE_OK):
            continue
        # `cd sysid/multi-fast && .venv/bin/python scripts/...`: the scripts/ is the submodule's own.
        in_multifast = "cd sysid/multi-fast" in line
        for regex, label in OLD_NAMES:
            for m in regex.finditer(line):
                # The path-like token around the match.
                token = ""
                for t in TOKEN.finditer(line):
                    if t.start() <= m.start() < t.end() or t.start() < m.end() <= t.end():
                        token = t.group(0)
                        break
                if any(part in token for part in ALLOWED_TOKEN_PARTS):
                    continue
                if in_multifast and label == "scripts/":
                    continue
                # rollouts/libero_sim/*.md link the sibling folder as `../baselines/...`.
                if (label == "baselines/" and rel.startswith("rollouts/")
                        and line[:m.start()].endswith("../")):
                    continue
                problem(rel, lineno, 6, f"old location {label}: ...{line.strip()[:90]}")
                break


def main() -> int:
    files = tracked_files()
    py_files = [f for f in files if f.endswith(".py")]
    stems: dict[str, set[str]] = {}
    for f in py_files:
        stem = Path(f).stem
        if stem not in ("__init__", "__main__"):
            stems.setdefault(stem, set()).add(str(Path(f).parent))

    for rel in files:
        text = read(rel)
        if text is None:
            continue
        if rel.endswith(".py"):
            check_python(rel, text, stems)
        if wants_path_check(rel):
            check_path_literals(rel, text)
        check_old_names(rel, text)
    check_names(py_files)

    if problems:
        for p in sorted(set(problems)):
            print(p)
        print(f"\ncheck_layout: {len(set(problems))} problem(s) in {len(files)} tracked files")
        return 1
    print(f"check_layout: ok ({len(files)} tracked files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
