#!/usr/bin/env python3
"""viz episode page: one page per episode, overlay and errors.json only with a sim replay,
the reduced page, and sections absent from the data absent from the page.

Needs the multi-fast source (utils/sysid/episode_hdf5.py), plotly and h5py.
Run: python tests/viz_tests/test_episode_page.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import h5py  # noqa: F401
    import plotly  # noqa: F401
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(77)

from viz import episode_files as ef
from viz import geometry
from viz.labels import config_label
from viz.page import render_run_pages

HOME_Q = np.array([0.0, -0.161037389, 0.0, -2.44459747, 0.0, 2.22675220, 0.7853981634])
T = 30
SITE_ROT = Rotation.from_rotvec([0.0, 0.0, -1.571289])
SITE_POS = np.array([0.0, 0.0, -0.0069])


def real_episode(shift: float = 0.0):
    q = HOME_Q + 0.02 * np.sin(np.linspace(0, 3, T))[:, None] * np.ones(7)
    pose = geometry.poses_from_qs(q).astype(np.float64)
    goal = pose.copy()
    goal[:, :3] += np.array([0.003, 0.0, 0.002])
    t = np.arange(T)[:, None]
    arrays = {
        "action": goal, "qpos": q, "qvel": np.zeros((T, 7)),
        "eef_pos": pose[:, :3] + shift, "eef_quat": pose[:, 3:],
        "eef_goal_pos": goal[:, :3], "eef_goal_quat": goal[:, 3:],
        "kp": 150.0 + 20.0 * np.sin(t) * np.ones((T, 6)), "kd": 25.0 * np.ones((T, 6)),
        "ee_force": np.abs(np.sin(t / 5.0)) * np.array([[4.0, 0.0, 3.0]]),
    }
    attrs = {
        "num_samples": T, "fps": 20.0, "frame": "base", "quat_order": "xyzw",
        "ee_convention": "O_T_EE", "action_format": "absolute_pose_quat", "action_space": "EE_POS",
        "init_qpos": HOME_Q, "obs_timing": "post_period", "arm": "left", "success": True,
        "ee_pos0": pose[0, :3], "ee_quat0": pose[0, 3:],
    }
    return arrays, attrs


def sim_episode(arrays, attrs):
    def to_site(p, qq):
        r = Rotation.from_quat(qq)
        return p + r.apply(SITE_POS), (r * SITE_ROT).as_quat()

    site = [to_site(p, qq) for p, qq in zip(arrays["eef_pos"] + 0.004, arrays["eef_quat"])]
    gsite = [to_site(p, qq) for p, qq in zip(arrays["eef_goal_pos"], arrays["eef_goal_quat"])]
    sp = np.array([a for a, _ in site]); sq = np.array([b for _, b in site])
    gp = np.array([a for a, _ in gsite]); gq = np.array([b for _, b in gsite])
    sim_arrays = {"action": np.hstack([gp, gq]), "qpos": arrays["qpos"], "qvel": arrays["qvel"],
                  "eef_pos": sp, "eef_quat": sq, "eef_goal_pos": gp, "eef_goal_quat": gq}
    sim_attrs = {
        "num_samples": T, "fps": 20.0, "frame": "base_sim", "quat_order": "xyzw",
        "ee_convention": "robosuite_grip_site", "action_format": "absolute_pose_quat",
        "action_space": "EE_POS", "init_qpos": HOME_Q,
        "site_in_otee_rotvec": SITE_ROT.as_rotvec(), "site_in_otee_pos": SITE_POS,
        "goal_transport_max_m": 0.0, "start_qpos_max_err_rad": 0.0, "obs_timing": "post_period",
    }
    return sim_arrays, sim_attrs


def make_run(root: Path, *, sim=False, companion=True, names=("000", "001")) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    eps, sims = [], []
    for k, name in enumerate(names):
        a, at = real_episode(shift=0.001 * k)
        eps.append((name, a, {**at, "episode": k}))
        sims.append((name, *sim_episode(a, at)))
        if companion:
            ef.write_companion_episode(root, name, {
                "gripper": np.linspace(1, 0, T), "gripper_goal": (np.arange(T) < 15).astype(float),
                "chunk_base": np.tile(np.linspace(0, 0.1, 4)[None, :, None], (T, 1, 3)) + 0.3,
                "chunk_total": np.tile(np.linspace(0, 0.1, 4)[None, :, None], (T, 1, 3)) + 0.31,
                "chunk_index": np.arange(T) // 10}, video=f"videos/ep{k:03d}.mp4")
    episode_hdf5.write_episodes(root / "episodes.hdf5", eps, producer="test")
    if sim:
        episode_hdf5.write_episodes(root / "sim_replay.hdf5", sims, producer="test_replay")
    (root / "manifest.json").write_text(json.dumps({
        "schema": 2, "kind": "rollouts", "status": "done",
        "run": {"method": "sail", "domain": "real"}, "parameters": {"speed_up_times": 5},
        "command": {"argv": ["python", "rollouts/baselines/sail_rollout.py", "--speed", "5"]},
        "git": {"commit": "9f3c21abcdef", "dirty": False},
        "inputs": [{"role": "policy_checkpoint", "path": "training/x/ckpt/step_60000", "kind": "checkpoint"}],
        "environment": {"physical_arm": "left", "rig_profile": "single_arm_franka"}}))
    return root


def render(run_dir, **kw):
    err = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
        paths = render_run_pages(run_dir, **kw)
    return paths, err.getvalue()


def sections(path: Path) -> list:
    text = path.read_text()
    start = text.index('id="page-sections">') + len('id="page-sections">')
    return [s["id"] for s in json.loads(text[start:text.index("</script>", start)])]


def test_label_rule():
    assert config_label({"run": {"method": "bspline"}, "parameters": {"speed_up_times": 2}}) == "B-Spline 2x"
    assert config_label({"run": {"method": "sail"}, "parameters": {"speed_up_times": 5.0}}) == "SAIL 5x"
    assert config_label({"run": {"method": "multifast"}, "policy": {"residual_enabled": True}}) == "base dp + ZAP"
    assert config_label({"run": {"method": "multifast"}}) == "base dp"
    assert config_label({"label": "reach fit B"}) == "reach fit B"
    assert config_label({}) == "unknown"


def test_full_pages_and_no_overlay_without_replay():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run")
        paths, warnings = render(run)
        assert [p.name for p in paths] == ["episode_000.html", "episode_001.html"]
        assert not (run / "errors.json").exists()
        assert warnings == ""
        html = paths[0].read_text()
        assert "SAIL 5x" in html and "REAL" in html and "9f3c21a" in html
        assert "training/x/ckpt/step_60000" in html and "sail_rollout.py" in html
        assert "SIM REPLAY" not in html
        got = sections(paths[0])
        assert got == ["header", "3d", "video", "position", "orientation", "gripper", "gains",
                       "force"], got
        assert 'src="videos/ep000.mp4"' in html
        assert "episode_001.html" in html                           # next-episode link
        one, _ = render(run, episode="001", out_dir=Path(tmp) / "out")
        assert [p.name for p in one] == ["episode_001.html"] and one[0].parent.name == "out"


def test_overlay_and_errors_json_only_with_replay():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", sim=True)
        paths, _ = render(run)
        got = sections(paths[0])
        assert "error" in got and got.index("error") == len(got) - 1
        assert "SIM REPLAY" in paths[0].read_text()
        doc = json.loads((run / "errors.json").read_text())
        assert doc["schema"] == "real_reach_errors/1" and doc["alignment"] == "index"
        assert [e["episode"] for e in doc["episodes"]] == ["000", "001"]
        e0 = doc["episodes"][0]
        assert e0["n_steps_compared"] == T
        assert abs(e0["position_error_m"]["max"] - 0.004 * np.sqrt(3)) < 1e-6, e0["position_error_m"]
        assert e0["rotation_error_rad"]["max"] < 1e-6


def test_sim_replay_kept_elsewhere_through_the_name_multifast_calls():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", sim=True)
        elsewhere = Path(tmp) / "elsewhere.hdf5"
        (run / "sim_replay.hdf5").rename(elsewhere)
        cmd = [sys.executable, str(ROOT / "viz" / "plot_episodes.py"), str(run / "episodes.hdf5"), "--sim"]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            [str(ROOT), str(ROOT / "config" / "franka_config"), os.environ.get("PYTHONPATH", "")])}
        done = subprocess.run([*cmd, str(elsewhere)], env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert "SIM REPLAY" in (run / "episode_000.html").read_text()
        assert (run / "errors.json").is_file()
        missing = subprocess.run([*cmd, str(run / "nope.hdf5")], env=env, capture_output=True, text=True)
        assert missing.returncode == 1 and "no sim replay" in missing.stderr


def test_page_opens_offline():
    with tempfile.TemporaryDirectory() as tmp:
        paths, _ = render(make_run(Path(tmp) / "run", names=("000",)))
        assert '<script src="http' not in paths[0].read_text().replace("'", '"')
        assert "cdn.plot.ly/plotly-" not in paths[0].read_text()


def test_companion_missing_or_wrong_length_warns_and_drops_sections():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "none", companion=False)
        paths, warnings = render(run)
        assert warnings.count("warning:") == 2                        # one per episode
        got = sections(paths[0])
        assert "gripper" not in got and "video" not in got and "position" in got
        assert "<video" not in paths[0].read_text()

        run = make_run(Path(tmp) / "short", names=("000",))
        ef.write_companion_episode(run, "000", {"gripper": np.zeros(T - 3)})
        paths, warnings = render(run)
        assert warnings.count("warning:") == 1 and "gripper has" in warnings
        assert "gripper" not in sections(paths[0])


def test_force_and_gains_absent_when_not_recorded():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", names=("000",))
        a, at = real_episode()
        del a["ee_force"]
        a["kp"] = np.full((T, 6), 150.0)                              # constant: no gains panel
        episode_hdf5.write_episodes(run / "episodes.hdf5", [("000", a, {**at, "episode": 0})])
        paths, _ = render(run)
        got = sections(paths[0])
        assert "force" not in got and "gains" not in got
        assert "EE force" not in paths[0].read_text()


def test_forces_from_force_profiles_npz():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", names=("000",))
        a, at = real_episode()
        del a["ee_force"]
        episode_hdf5.write_episodes(run / "episodes.hdf5", [("000", a, {**at, "episode": 0})])
        np.savez(run / "force_profiles.npz", ee_force_000=np.ones((12, 3)), control_freq=np.float64(20))
        paths, _ = render(run)
        assert "force" in sections(paths[0])


def test_reduced_page():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "sim_run"
        (run / "videos").mkdir(parents=True)
        (run / "videos" / "libero_ep001_failure.mp4").write_bytes(b"")
        (run / "episodes.jsonl").write_text(
            json.dumps({"episode": 1, "success": False, "verdict": "timeout", "steps": 300,
                        "wall_time_s": 30.0, "seed": 1011}) + "\n")
        np.savez(run / "force_profiles.npz", ee_force_001=np.ones((300, 3)), control_freq=np.float64(10))
        (run / "manifest.json").write_text(json.dumps({
            "schema": 2, "run": {"method": "sail", "domain": "sim"},
            "parameters": {"speed_up_times": 5}, "environment": {"suite": "libero_goal"}}))
        paths, _ = render(run)
        assert [p.name for p in paths] == ["episode_001.html"]
        html = paths[0].read_text()
        assert "Reduced page." in html and "SIM" in html and "TIMEOUT" in html
        assert sections(paths[0]) == ["header", "video", "force", "outcome"]
        assert "videos/libero_ep001_failure.mp4" in html
        # no force file and no video: only the header and the outcome
        (run / "force_profiles.npz").unlink()
        (run / "videos" / "libero_ep001_failure.mp4").unlink()
        paths, _ = render(run)
        assert sections(paths[0]) == ["header", "outcome"]


def test_unconverted_run_and_empty_run_are_errors():
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp) / "r"
        (run / "dataset").mkdir(parents=True)
        for kw in ({},):
            try:
                render(run)
            except ValueError as e:
                assert "viz convert" in str(e)
            else:
                raise AssertionError("expected ValueError")
        empty = Path(tmp) / "empty"
        empty.mkdir()
        try:
            render(empty)
        except ValueError as e:
            assert "nothing to draw" in str(e)
        else:
            raise AssertionError("expected ValueError")


def test_extra_panel_hook():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(Path(tmp) / "run", names=("000",))

        def draw(b, row, col):
            b.line(row, col, b.ts, np.zeros(len(b.ts)), "zero")
            return "note"

        paths, _ = render(run, extra_sections=[("Extra thing", draw)])
        assert sections(paths[0])[-1] == "extra-thing"


def main() -> int:
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok    {name}")
            except Exception as e:
                import traceback

                traceback.print_exc()
                print(f"FAIL  {name}: {e}")
                fails += 1
    print("PASS" if not fails else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
