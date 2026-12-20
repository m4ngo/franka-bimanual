"""The name a configuration carries on a summary sheet (S5 "Rows").

The old package script's `condition` is the same rule, restricted to the methods the
real evaluation bundles. Standard library only.
"""

from __future__ import annotations


def config_label(manifest: dict) -> str:
    """`bspline` -> `B-Spline <speed>x`, `sail` -> `SAIL <speed>x`, `multifast` ->
    `base dp` or `base dp + ZAP` by `policy.residual_enabled`; any other method,
    reach runs included, by its `run.method` name."""
    method = (manifest.get("run") or {}).get("method") or manifest.get("label") or "unknown"
    speed = (manifest.get("parameters") or {}).get("speed_up_times")
    if method in ("bspline", "sail"):
        name = "B-Spline" if method == "bspline" else "SAIL"
        return f"{name} {speed:g}x" if isinstance(speed, (int, float)) else name
    if method == "multifast":
        return "base dp + ZAP" if (manifest.get("policy") or {}).get("residual_enabled") else "base dp"
    return method
