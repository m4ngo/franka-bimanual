#!/usr/bin/env python
"""`python -m viz <subcommand> --help` exits 0 and lists flags, for every subcommand.

Subcommands import their heavy dependencies inside functions, so this needs numpy only.
Run: python tests/viz_tests/test_viz_cli.py
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from viz.cli import SUBCOMMANDS  # noqa: E402


def _help(*args: str) -> str:
    p = subprocess.run([sys.executable, "-m", "viz", *args, "--help"], cwd=ROOT,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, f"viz {' '.join(args)} --help exited {p.returncode}: {p.stderr[-400:]}"
    return p.stdout


def test_top_level_help_lists_every_subcommand():
    out = _help()
    for name in SUBCOMMANDS:
        assert name in out, f"{name} missing from `python -m viz --help`"


def test_every_subcommand_help_lists_flags():
    for name in SUBCOMMANDS:
        out = _help(name)
        assert "usage:" in out, name
        assert out.count("--") >= 1, f"{name} --help lists no flags:\n{out}"


def main() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {type(exc).__name__}: {exc}")
    print(f"{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
