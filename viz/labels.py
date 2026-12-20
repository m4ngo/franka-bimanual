"""Names a run's configuration for page headers and summary rows (PLAN S5, "Rows").

Standard library only.
"""

from __future__ import annotations


def _speed(manifest: dict):
    return (manifest.get("parameters") or {}).get("speed_up_times")


def _fmt(x) -> str:
    try:
        return f"{float(x):g}"
    except (TypeError, ValueError):
        return str(x)


def config_label(manifest: dict) -> str:
    """The configuration a run belongs to, from its manifest.

    `bspline` -> `B-Spline <speed>x`, `sail` -> `SAIL <speed>x`, `multifast` -> `base dp`
    or `base dp + ZAP` by `policy.residual_enabled`; any other method by its name (a reach
    run by its label); `unknown` for a manifest that names none.
    """
    manifest = manifest or {}
    run = manifest.get("run") or {}
    method = run.get("method") or manifest.get("label")
    speed = _speed(manifest)
    if method == "bspline":
        return f"B-Spline {_fmt(speed)}x" if speed is not None else "B-Spline"
    if method == "sail":
        return f"SAIL {_fmt(speed)}x" if speed is not None else "SAIL"
    if method == "multifast":
        return "base dp + ZAP" if (manifest.get("policy") or {}).get("residual_enabled") else "base dp"
    return str(method) if method else "unknown"
