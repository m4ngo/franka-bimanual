"""Sysid pages: error numbers unchanged by the move, the pair run files, the sweep sections and
`python -m viz sysid` on a synthetic run (no robot, no robosuite). Run: python <this file>."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "config" / "franka_config", ROOT / "robot" / "lerobot_robot_bimanual_franka"):
    sys.path.insert(0, str(p))

import numpy as np
from scipy.spatial.transform import Rotation

try:
    import h5py
    import plotly  # noqa: F401
    from sysid.multifast import add_to_path

    add_to_path()
    from utils.sysid import episode_hdf5  # noqa: F401
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(0)

from viz import sysid_sections as ss

T = 40
OFFSET = np.array([-0.6, 0.0, 0.9])


def _traj(seed: int, world: bool) -> dict:
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, T)[:, None]
    pos = np.hstack([0.4 + 0.1 * t, 0.05 * np.sin(6 * t), 0.3 + 0.1 * t])
    quat = Rotation.from_rotvec(np.stack([0 * t[:, 0], 0 * t[:, 0], 0.5 * t[:, 0]], axis=1)).as_quat()
    qpos = np.tile(np.array([0, -0.5, 0, -2.0, 0, 1.5, 0.7]), (T, 1)) + 0.02 * np.cumsum(
        rng.normal(size=(T, 7)), axis=0)
    d = {"eef_pos": pos + (OFFSET if world else 0), "eef_quat": quat, "qpos": qpos,
         "qvel": np.zeros((T, 7)), "action": np.zeros((T, 7)),
         "eef_goal_pos": pos + (OFFSET if world else 0), "eef_goal_quat": quat,
         "t_sim": np.arange(T) / 20.0, "fault_count": np.zeros(T)}
    return {k: v.astype(np.float32) for k, v in d.items()}


def _items(n=2):
    out = []
    for i in range(n):
        ref = _traj(i, world=True)
        # resolve_world_frame_offset needs eef_pos - FK(qpos) constant: build the offset in.
        fk = np.array([ss.franka_fk_chain(q)[7][:3, 3] for q in ref["qpos"].astype(np.float64)])
        ref["eef_pos"] = (fk + OFFSET).astype(np.float32)
        ref["eef_goal_pos"] = ref["eef_pos"].copy()
        rec = _traj(i + 10, world=False)
        rec["eef_pos"] = (fk + 0.005 * np.sin(np.arange(T))[:, None]).astype(np.float32)
        out.append((f"episode_{i}", ref, rec))
    return out


def test_errors_match_the_old_module():
    from viz import sysid_plot_common as old

    for name, ref, rec in _items():
        new = ss.compute_trajectory_errors(ref, rec, name=name)
        was = old.compute_trajectory_errors(ref, rec, name=name)
        assert json.dumps(new, sort_keys=True) == json.dumps(was, sort_keys=True), name
    assert new["position_error_m"]["mean"] > 0
    with tempfile.TemporaryDirectory() as td:
        errs = [ss.compute_trajectory_errors(r, c, name=n) for n, r, c in _items()]
        with contextlib.redirect_stdout(io.StringIO()):
            ss.save_errors_json(errs, f"{td}/a.json")
            old.save_errors_json(errs, f"{td}/b.json")
        assert Path(f"{td}/a.json").read_text() == Path(f"{td}/b.json").read_text()


def test_pair_files_are_valid_episode_files():
    with tempfile.TemporaryDirectory() as td:
        ss.write_pair_run(_items(), td, 20.0)
        for fname, frame in ((episode_hdf5.REAL_FILE, "base"), (episode_hdf5.SIM_FILE, "base_sim")):
            eps = episode_hdf5.read_episodes(Path(td) / fname)
            assert [e[0] for e in eps] == ["episode_0", "episode_1"]
            for name, arrays, attrs, _ in eps:
                assert attrs["frame"] == frame
                bad = [m for m in episode_hdf5.validate_episode(name, arrays, attrs)
                       if "unit norm" not in m]
                assert not bad, bad
        sim = episode_hdf5.read_episodes(Path(td) / episode_hdf5.SIM_FILE)[0][1]
        # the reference is in the robot base frame now: the same numbers the error code compares
        ref = _items()[0][1]
        assert np.allclose(sim["eef_pos"], ref["eef_pos"] - ss.resolve_world_frame_offset(ref), atol=1e-5)


SWEEP = {
    "n_episodes": 12, "knobs": ["kp_pos", "kd_pos"], "default": {"kp_pos": 1.0, "kd_pos": 1.0},
    "candidates": [{"setting": {"kp_pos": kp, "kd_pos": kd}, "score": abs(kp - 1.05) + abs(kd - 1.0) + 0.8,
                    "mean_err_m": 0.01 * (abs(kp - 1.05) + 1)}
                   for kp in (0.8, 0.95, 1.0, 1.05, 1.25) for kd in (0.8, 1.0, 1.2)],
    "per_gain": [{"gain": "kp_pos", "before_m": 0.031, "after_m": 0.012},
                 {"gain": "friction_kc", "before_m": 0.029, "after_m": 0.007}],
}


def test_sweep_sections():
    assert ss.sweep_sections(None) == []
    assert ss.sweep_sections({}) == []
    secs = [fn(None, None, None, None) for fn in ss.sweep_sections(SWEEP)]
    assert [s[0] for s in secs] == ["per-gain", "sweep-scores", "candidates"]
    cand = secs[2][2]
    assert "Top candidates (of 15)" in cand and "kp_pos 1.05x, kd_pos 1x" in cand
    assert "(default)" in cand and "background:#f1e6f4" in cand and "Scored on 12 episodes" in cand
    only = [fn(None, None, None, None)[0] for fn in ss.sweep_sections({"per_gain": SWEEP["per_gain"]})]
    assert only == ["per-gain"]


def _make_run(td: Path) -> Path:
    run = td / "run"
    run.mkdir()
    items = _items()
    with h5py.File(td / "ref.hdf5", "w") as f:
        g = f.create_group("data")
        for name, ref, _ in items:
            for k, v in ref.items():
                g.create_dataset(f"{name}/{k}", data=v)
    for i, (name, _, rec) in enumerate(items):
        with h5py.File(run / f"{i}_record_{name}.hdf5", "w") as f:
            ep = f.create_group("data/episode_0")
            for k, v in rec.items():
                ep.create_dataset(k, data=v)
            ep.attrs["reference_episode"] = name
    (run / "run.json").write_text(json.dumps({"input_file": str(td / "ref.hdf5")}))
    return run


def test_cli_end_to_end():
    from viz.cli import main

    with tempfile.TemporaryDirectory() as td:
        run = _make_run(Path(td))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert main(["sysid", str(run)]) == 0
        pages = sorted((run / "pages").glob("episode_*.html"))
        assert [p.name for p in pages] == ["episode_episode_0.html", "episode_episode_1.html"]
        text = pages[0].read_text()
        assert "SIM REPLAY" in text and "Tracking error" in text
        assert "sec-per-gain" not in text           # no sweep.json: no sysid-only sections
        assert (run / "aggregate.html").is_file()
        assert json.loads((run / "errors.json").read_text())["aggregate"]["n_trajectories"] == 2
        (run / "sweep.json").write_text(json.dumps(SWEEP))
        with contextlib.redirect_stdout(io.StringIO()):
            assert main(["sysid", str(run), "--out", str(Path(td) / "pg")]) == 0
        text = (Path(td) / "pg" / "episode_episode_1.html").read_text()
        ids = json.loads(text.split('id="page-sections">')[1].split("</script>")[0])
        assert [s["id"] for s in ids][-3:] == ["per-gain", "sweep-scores", "candidates"], ids
        with contextlib.redirect_stderr(io.StringIO()):
            assert main(["sysid", str(Path(td) / "nowhere")]) == 1


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    fn()
                print(f"ok    {name}")
            except Exception as e:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                print(f"FAIL  {name}: {e!r}")
                fails += 1
    print("PASS" if not fails else f"{fails} FAILED")
    sys.exit(1 if fails else 0)
