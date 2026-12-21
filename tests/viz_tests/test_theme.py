#!/usr/bin/env python3
"""One palette for every visualisation: no colour is spelled out outside viz/theme.py.

Standard library only. Run: python tests/viz_tests/test_theme.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

from viz import theme

# Every file that draws something, outside the submodules.
FILES = [p for p in sorted((ROOT / "viz").glob("*.py")) if p.name != "theme.py"] + [
    ROOT / "calibration/check_camera_calibration.py", ROOT / "policy/train_pipeline.py"]
LITERAL = re.compile(
    r"#[0-9a-fA-F]{6}\b|:#[0-9a-fA-F]{3}\b|['\"]#[0-9a-fA-F]{3}['\"]|\brgba?\(|system-ui"
    r"|colou?r\s*[=:]\s*['\"](?!var\(|\{|#?['\"])[a-zA-Z]+['\"]"
    r"|['\"](?:crimson|firebrick|royalblue|steelblue|seagreen|darkorange|goldenrod|gold|dimgray|slategray|"
    r"slateblue|mediumvioletred|red|green|blue|black|white|gray|grey|orange|purple|[Vv]iridis|plotly_white)['\"]")


def test_no_colour_outside_the_theme():
    bad = [f"{p.relative_to(ROOT)}:{i}: {line.strip()[:90]}" for p in FILES
           for i, line in enumerate(p.read_text().splitlines(), 1) if LITERAL.search(line)]
    assert not bad, "use viz/theme.py:\n  " + "\n  ".join(bad)


def test_series_never_use_a_reserved_colour_and_are_distinct():
    reserved = {theme.SIM, theme.REAL, theme.BASE, theme.RESIDUAL, *theme.AXES, *theme.OUTCOME.values()}
    assert len({theme.SIM, theme.REAL, theme.BASE, theme.RESIDUAL}) == 4
    for n in (1, 5, 6, 40):
        assert not reserved & set(theme.series(n)), n
    assert not reserved & {theme.TARGET, theme.FORCE, theme.MOMENT, theme.ERROR, *theme.RAMP}
    assert theme.series(3) == list(theme.SERIES[:3])
    for n in (1, 8, 9, 30):
        assert len(set(theme.series(n))) == n, n


def test_labelled_series_keep_the_sim_and_real_colours():
    assert theme.labelled(["real run", "sim"]) == [theme.REAL, theme.SIM]
    got = theme.labelled(["base", "real", "real 2"])
    assert got[1] == theme.REAL and theme.SIM not in got and len(set(got)) == 3


def test_text_on_a_fill_and_bgr():
    assert theme.text_on(theme.WARN) == theme.INK and theme.text_on(theme.BAD) == theme.SURFACE
    assert theme.bgr("#010203") == (3, 2, 1)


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
