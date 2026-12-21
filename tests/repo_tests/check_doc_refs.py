#!/usr/bin/env python3
"""Check that relative links in the repo's markdown still point at something real.

    python tests/repo_tests/check_doc_refs.py [doc ...]

With no argument, checks every tracked `.md` file (from `git ls-files`) except
those under `docs/plans/` and `docs/maps/` and those inside submodules. If git
is unavailable it exits 1 with the reason. Arguments select specific files.

A link may point at a file or a folder. `#L<n>` is allowed on a file only; on a
folder it is a problem. For a `#L<n>` link the check prints nothing unless the
line is out of range or, when the link text is a `def`/`class`/assignment name,
the line does not contain that name.

Submodules are the paths in `.gitmodules`, followed into a downloaded
submodule's own `.gitmodules`. A submodule is "not downloaded" when its folder
is missing or empty. Any link that resolves inside such a folder is not
checked, even if mistyped, because it cannot be told apart until the
submodule is downloaded.

Exit codes: 1 on any problem; else 77 with one `SKIP: <submodule path> ...`
line per undownloaded submodule linked to; else 0.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
SKIP_EXIT = 77
_EXCLUDED = ("docs/plans/", "docs/maps/")
_LINK = re.compile(r"\[([^\]]+)\]\(([^)\s]+)\)")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_.]*")
_SUBMODULE_PATH = re.compile(r"^\s*path\s*=\s*(\S+)\s*$", re.M)


def _rel(path: Path) -> str:
    try:
        return path.relative_to(_REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def submodules(base: Path = _REPO_ROOT) -> list[Path]:
    """Every submodule folder under `base`, recursing into downloaded ones."""
    found: list[Path] = []
    gm = base / ".gitmodules"
    if not gm.is_file():
        return found
    for m in _SUBMODULE_PATH.finditer(gm.read_text()):
        folder = (base / m.group(1)).resolve()
        found.append(folder)
        if folder.is_dir() and any(folder.iterdir()):
            found.extend(submodules(folder))
    return found


def _undownloaded(subs: list[Path]) -> list[Path]:
    return [s for s in subs if not (s.is_dir() and any(s.iterdir()))]


def _inside(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


def tracked_docs() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "ls-files", "-z", "--", "*.md"],
            capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError) as e:
        print(f"cannot list tracked documents with git: {e}")
        raise SystemExit(1)
    subs = [_rel(s) for s in submodules()]
    docs = []
    for name in filter(None, out.split("\0")):
        if name.startswith(_EXCLUDED):
            continue
        if any(name == s or name.startswith(s + "/") for s in subs):
            continue
        docs.append(_REPO_ROOT / name)
    return docs


def check(doc: Path, empty_subs: list[Path], skipped: set[Path]) -> tuple[int, int]:
    problems = checked = 0
    name = _rel(doc.resolve())
    for m in _LINK.finditer(doc.read_text()):
        text, target = m.group(1), m.group(2)
        if target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        rel, _, frag = target.partition("#")
        path = (doc.parent / rel).resolve()
        sub = next((s for s in empty_subs if _inside(path, s)), None)
        if sub is not None:
            skipped.add(sub)
            continue
        if path.is_dir():
            if frag.startswith("L"):
                print(f"{name}: line link on a folder -> {target}")
                problems += 1
            continue
        if not path.is_file():
            print(f"{name}: missing file -> {target}")
            problems += 1
            continue
        if not frag.startswith("L"):
            continue
        lines = path.read_text().splitlines()
        try:
            n = int(frag[1:])
        except ValueError:
            print(f"{name}: bad line fragment -> {target}")
            problems += 1
            continue
        if not 1 <= n <= len(lines):
            print(f"{name}: line {n} outside {rel} ({len(lines)} lines)")
            problems += 1
            continue
        checked += 1
        line = lines[n - 1].strip()
        # Only when the link text looks like an identifier: a prose link such as
        # "the settle" carries no claim about what is on that line.
        ident = _NAME.fullmatch(text.strip("`"))
        if ident and ("def " in line or "class " in line or "=" in line):
            symbol = text.strip("`").split(".")[-1].split("(")[0]
            if symbol not in line:
                print(f"{name}: [{text}] -> {rel}:{n} is {line[:70]!r}")
                problems += 1
    return problems, checked


def main() -> int:
    docs = [Path(a) for a in sys.argv[1:]] or tracked_docs()
    empty_subs = _undownloaded(submodules())
    skipped: set[Path] = set()
    total = links = 0
    for doc in docs:
        if not doc.is_file():
            print(f"no such doc: {_rel(doc.resolve())}")
            total += 1
            continue
        p, c = check(doc, empty_subs, skipped)
        total += p
        links += c
    print(f"{links} line-numbered reference(s) checked, {total} problem(s)")
    if total:
        return 1
    if skipped:
        for s in sorted(skipped):
            print(f"SKIP: {_rel(s)} is not downloaded; links into it were not checked")
        return SKIP_EXIT
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
