#!/usr/bin/env python3
"""viz/sysid_sections: compute_trajectory_errors on trajectories with a known offset and
rotation, resolve_world_frame_offset, and a save_aggregate_html smoke test.

Run: python tests/viz_tests/test_sysid_errors.py
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path

import numpy as np

from viz import sysid_sections as spc
from viz import theme

T = 12


def _path() -> np.ndarray:
    t = np.arange(T, dtype=float)
    return np.stack([0.01 * t, 0.2 + 0.0 * t, 0.3 + 0.005 * t], axis=1)


def _quats(angle: float) -> np.ndarray:
    """xyzw, `angle` rad about z, repeated."""
    return np.tile([0.0, 0.0, np.sin(angle / 2), np.cos(angle / 2)], (T, 1))


def _pair(pos_offset, rot):
    """ref has no qpos, so its world offset falls back to the configured one."""
    off = spc.WORLD_FRAME_OFFSET
    ref = {"eef_pos": _path() + off, "eef_quat": _quats(0.0)}
    rec = {"eef_pos": _path() + np.asarray(pos_offset), "eef_quat": _quats(rot)}
    return ref, rec


def test_known_position_offset_and_rotation():
    ref, rec = _pair([0.03, 0.0, 0.04], 0.2)  # 3-4-5: a 0.05 m offset
    out = spc.compute_trajectory_errors(ref, rec, name="x")
    assert out["name"] == "x" and out["n_steps"] == T
    for k in ("mean", "max", "rms", "final"):
        assert abs(out["position_error_m"][k] - 0.05) < 1e-9, (k, out["position_error_m"])
        assert abs(out["rotation_error_rad"][k] - 0.2) < 1e-9, (k, out["rotation_error_rad"])
    assert abs(out["initial_offset"]["position_m"] - 0.05) < 1e-9
    assert abs(out["initial_offset"]["rotation_rad"] - 0.2) < 1e-9
    # A constant offset is exactly what the start-aligned error removes.
    assert out["start_aligned"]["position_error_m"]["max"] < 1e-9
    assert out["start_aligned"]["rotation_error_rad"]["max"] < 1e-6


def test_identical_trajectories_have_zero_error():
    ref, rec = _pair([0.0, 0.0, 0.0], 0.0)
    out = spc.compute_trajectory_errors(ref, rec)
    assert out["position_error_m"]["max"] < 1e-12
    assert out["rotation_error_rad"]["max"] < 1e-7


def test_truncates_to_the_shorter_trajectory():
    ref, rec = _pair([0.0, 0.0, 0.0], 0.0)
    rec = {k: v[:5] for k, v in rec.items()}
    assert spc.compute_trajectory_errors(ref, rec)["n_steps"] == 5


def test_qvel_saturation_fraction():
    ref, rec = _pair([0.0, 0.0, 0.0], 0.0)
    q = np.zeros((T, 7)); q[:3, 0] = 1.9; q[3:, 0] = 1.0  # clamp 2.0: 0.9 of it is 1.8
    rec["qvel"] = q
    out = spc.compute_trajectory_errors(ref, rec)["qvel_l2"]
    assert abs(out["max"] - 1.9) < 1e-12 and abs(out["saturated_fraction"] - 3 / T) < 1e-12


def test_world_offset_falls_back_to_the_configured_base():
    assert np.array_equal(spc.resolve_world_frame_offset({}), spc.WORLD_FRAME_OFFSET)
    empty = {"qpos": np.zeros((0, 7)), "eef_pos": np.zeros((0, 3))}
    assert np.array_equal(spc.resolve_world_frame_offset(empty), spc.WORLD_FRAME_OFFSET)


def test_world_offset_is_measured_from_the_reference():
    q = np.zeros((4, 7)); q[:, 3] = -1.0; q[1:, 0] = 0.1
    fk = np.array([spc.franka_fk_chain(row)[7][:3, 3] for row in q])
    for off in ([-0.56, 0.0, 0.9], [-0.6, 0.05, 0.95]):
        got = spc.resolve_world_frame_offset({"qpos": q, "eef_pos": fk + off})
        assert np.allclose(got, off, atol=1e-12), (off, got)
    # A single outlier row does not move the median.
    eef = fk + np.array([-0.56, 0.0, 0.9]); eef[0] += 5.0
    got = spc.resolve_world_frame_offset({"qpos": q, "eef_pos": eef})
    assert np.allclose(got, [-0.56, 0.0, 0.9], atol=1e-12)


def test_save_aggregate_html_writes_a_page():
    ref, rec = _pair([0.01, 0.0, 0.0], 0.1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "agg.html"
        spc.save_aggregate_html([("x", ref, rec)], str(path), fps=20.0)
        text = path.read_text()
    assert "<html" in text.lower() and "Plotly.newPlot" in text
    # The reference (sim, dashed) is drawn first in the sim colour, the recording in the real one.
    dashed = re.search(r'"line":\{[^}]*"dash":"dash"[^}]*\}', text).group(0)
    assert theme.SIM in dashed and text.index(theme.SIM) < text.index(theme.REAL)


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
