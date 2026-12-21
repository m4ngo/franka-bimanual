#!/usr/bin/env python3
"""rollouts/baselines/force_log: force_stats, note and force_attrs, against hand-worked numbers.

Run: python tests/rollouts_tests/test_force_log.py
"""

from __future__ import annotations

import sys

import numpy as np

from rollouts.baselines.force_log import force_attrs, force_stats, note


def test_force_stats_of_known_vectors():
    # Norms by hand: 3-4-0 -> 5, 0-0-12 -> 12, 1-2-2 -> 3. Mean 20/3, median 5, max 12.
    stats = force_stats([[3, 4, 0], [0, 0, 12], [1, 2, 2]])
    assert stats["mean"] == round(20 / 3, 4), stats
    assert stats["median"] == 5.0, stats
    assert stats["max"] == 12.0, stats
    # p95 of sorted [3, 5, 12] at position 0.95 * 2 = 1.9: 5 + 0.9 * (12 - 5) = 11.3.
    assert abs(stats["p95"] - 11.3) < 1e-9, stats


def test_force_stats_empty_is_none():
    assert force_stats(np.zeros((0, 3))) is None


def test_note_formats_and_empties():
    assert note(None) == ""
    assert note({}) == ""
    s = {"mean": 3.14, "median": 3.0, "p95": 11.6, "max": 40.4}
    # mean to one decimal, p95 and max to none.
    assert note(s) == ", |F| mean/p95/max 3.1/12/40 N", note(s)


def test_force_attrs_names_and_absence():
    attrs = force_attrs({"ee_force": np.array([[3.0, 4.0, 0.0]])})
    assert attrs == {"ee_force_mean_n": 5.0, "ee_force_median_n": 5.0,
                     "ee_force_p95_n": 5.0, "ee_force_max_n": 5.0}, attrs
    assert force_attrs({}) == {}
    assert force_attrs({"ee_force": np.zeros((0, 3))}) == {}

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
