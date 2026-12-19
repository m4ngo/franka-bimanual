#!/usr/bin/env python3
"""Runs sysid/identify_payload.py's own selftest() (no hardware); passes only if it reports success.

Run: python tests/sysid_tests/test_identify_payload.py
"""

from __future__ import annotations

import sys

from sysid import identify_payload


def test_selftest_reports_success():
    assert identify_payload.selftest(), "sysid/identify_payload.py selftest() returned false"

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
