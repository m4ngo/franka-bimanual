#!/usr/bin/env python3
"""viz convert: tiny LeRobot-shaped runs become validated episode files.

Run: python tests/viz_tests/test_convert.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

try:
    import h5py  # noqa: F401
    import pandas as pd
    import pyarrow  # noqa: F401
except ImportError as e:
    print(f"SKIP: {e}")
    sys.exit(0)
if not (ROOT / "sysid" / "multi-fast" / "utils" / "sysid" / "episode_hdf5.py").is_file():
    print("SKIP: multi-fast episode_hdf5.py is not present")
    sys.exit(0)

from scipy.spatial.transform import Rotation

from sysid.multifast import add_to_path

add_to_path()
from utils.sysid import episode_hdf5  # noqa: E402

from viz import episode_files as ef  # noqa: E402
from viz.cli import main as viz_main  # noqa: E402
from viz.convert import ConvertError, convert_run, delta_rotvec  # noqa: E402

NAMES = ["x", "y", "z", "qx", "qy", "qz", "qw", "gripper", "kp", "kd"]
HOME_Q = np.array([0.0, -0.4, 0.0, -2.1, 0.0, 1.7, 0.8])


def make_run(root, control_mode, episodes=((0, 6), (1, 4)), jsonl=None, force_rows=None,
             chunks=False, name="run"):
    """A run folder: dataset episodes given as (dataset_episode_index, rows)."""
    run = Path(root) / name
    (run / "dataset" / "data" / "chunk-000").mkdir(parents=True)
    (run / "dataset" / "meta").mkdir(parents=True)
    rng = np.random.default_rng(0)
    frames = []
    for ds_idx, n in episodes:
        for t in range(n):
            q = HOME_Q + 0.01 * t + 0.001 * ds_idx
            state = np.append(q, 0.1 * t)
            if control_mode == "EE_POS":
                row = [0.4 + 0.01 * t, 0.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.5, 150.0, 20.0]
            else:
                dq = Rotation.from_rotvec([0.0, 0.0, 0.02 if t % 2 else 0.0]).as_quat()
                row = [0.01, 0.0, -0.01, *dq, 0.5, 150.0, 20.0]
            frames.append({"observation.state": state.astype(np.float32),
                           "action": np.array(row, np.float32),
                           "episode_index": ds_idx, "frame_index": t})
    pd.DataFrame(frames).to_parquet(run / "dataset" / "data" / "chunk-000" / "file-000.parquet")
    (run / "dataset" / "meta" / "info.json").write_text(json.dumps(
        {"fps": 20, "features": {"action": {"names": [f"r_{n}" for n in NAMES]}}}))
    (run / "manifest.json").write_text(json.dumps({
        "run": {"method": "sail", "status": "completed"},
        "policy": {"control_mode": control_mode},
        "environment": {"key_prefix": "r", "physical_arm": "right"}}))
    if jsonl is not None:
        (run / "episodes.jsonl").write_text("\n".join(json.dumps(e) for e in jsonl) + "\n")
    if force_rows:
        np.savez(run / "force_profiles.npz", **{
            k: rng.normal(size=(n, 3)).astype(np.float32) for k, n in force_rows.items()})
    if chunks:
        np.savez(run / "chunks.npz",
                 chunk_step_000=np.array([0, 3]), chunk_pose_000=rng.normal(size=(2, 5, 7)).astype(np.float32))
    return run


def read_main(run):
    return {name: (arrays, attrs) for name, arrays, attrs, _ in
            episode_hdf5.read_episodes(run / "episodes.hdf5")}


def test_ee_pos_converts_and_validates():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, "EE_POS", jsonl=[{"episode": 0, "success": True},
                                             {"episode": 1, "verdict": "failure"}])
        names = convert_run(run)
        assert names == ["episode_000", "episode_001"]
        assert episode_hdf5.validate(run / "episodes.hdf5", legacy_ok=False) == []
        arrays, attrs = read_main(run)["episode_000"]
        assert attrs["action_format"] == "absolute_pose_quat" and attrs["action_space"] == "EE_POS"
        assert attrs["ee_convention"] == "O_T_EE" and attrs["obs_timing"] == "pre_action"
        assert attrs["source"] == "dataset" and attrs["qvel_source"] == "central_difference"
        assert attrs["success"] is True and read_main(run)["episode_001"][1]["success"] is False
        assert "goal_reconstructed" not in attrs
        assert np.array_equal(arrays["action"][:, :3], arrays["eef_goal_pos"])
        assert np.array_equal(arrays["action"][:, 3:7], arrays["eef_goal_quat"])
        assert np.allclose(arrays["init_qpos" if "init_qpos" in arrays else "qpos"][0], HOME_Q, atol=1e-6)
        assert np.allclose(attrs["init_qpos"], HOME_Q, atol=1e-6)
        assert arrays["kp"].shape == (6, 6) and np.all(arrays["kp"] == 150.0)
        assert np.all(arrays["kd"] == 20.0)
        # central difference of 0.01 rad per row at 20 fps is 0.2 rad/s
        assert np.allclose(arrays["qvel"], 0.2, atol=1e-4)
        extra = ef.read_companion(run)
        assert np.allclose(extra["episode_000"]["gripper"], 0.1 * np.arange(6), atol=1e-6)
        assert np.all(extra["episode_000"]["gripper_goal"] == 0.5)


def test_ee_delta_reconstructs_goal_and_flags_it():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, "EE_DELTA")
        convert_run(run)
        assert episode_hdf5.validate(run / "episodes.hdf5", legacy_ok=False) == []
        arrays, attrs = read_main(run)["episode_000"]
        assert attrs["action_format"] == "metric_quat" and attrs["action_space"] == "EE_DELTA"
        assert attrs["goal_reconstructed"] == 1
        assert np.allclose(arrays["eef_goal_pos"], arrays["eef_pos"] + arrays["action"][:, :3], atol=1e-6)
        # row 1 has a rotation delta: goal = Rot(rotvec) * Rot(fk quat)
        drot = delta_rotvec(arrays["action"][1, 3:7])
        want = (Rotation.from_rotvec(drot) * Rotation.from_quat(arrays["eef_quat"][1])).as_quat()
        assert np.allclose(np.abs(arrays["eef_goal_quat"][1] @ want), 1.0, atol=1e-5)
        # row 2 has none: the latched orientation of row 1 is held, as OSCGoalBuilder does
        assert np.allclose(arrays["eef_goal_quat"][2], arrays["eef_goal_quat"][1], atol=1e-6)
        # row 0 has none and nothing is latched yet: the FK orientation itself
        assert np.allclose(arrays["eef_goal_quat"][0], arrays["eef_quat"][0], atol=1e-6)


def test_refuses_existing_file_then_force_rebuilds():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, "EE_POS")
        convert_run(run)
        before = (run / "episodes.hdf5").read_bytes()
        try:
            convert_run(run)
        except ConvertError as e:
            assert "--force" in str(e)
        else:
            raise AssertionError("expected a refusal")
        assert (run / "episodes.hdf5").read_bytes() == before
        assert viz_main(["convert", str(run)]) == 1
        assert viz_main(["convert", str(run), "--force"]) == 0
        assert episode_hdf5.validate(run / "episodes.hdf5", legacy_ok=False) == []


def test_force_copied_only_when_row_count_matches():
    with tempfile.TemporaryDirectory() as tmp:
        run = make_run(tmp, "EE_POS", force_rows={
            "ee_force_000": 6, "ee_torque_000": 5, "ee_force_001": 4, "ee_torque_001": 4})
        warnings = []
        convert_run(run, warn=warnings.append)
        main = read_main(run)
        assert "ee_force" in main["episode_000"][0] and "ee_torque" not in main["episode_000"][0]
        assert "ee_force" in main["episode_001"][0] and "ee_torque" in main["episode_001"][0]
        assert len(warnings) == 1 and "ee_torque_000" in warnings[0]
        assert episode_hdf5.validate(run / "episodes.hdf5", legacy_ok=False) == []


def test_dataset_episode_index_mapping():
    with tempfile.TemporaryDirectory() as tmp:
        # run episodes 0 and 1 were dataset episodes 5 and 2 (an aborted attempt in between)
        run = make_run(tmp, "EE_POS", episodes=((2, 4), (5, 6)),
                       jsonl=[{"episode": 0, "dataset_episode_index": 5, "success": True},
                              {"episode": 1, "dataset_episode_index": 2, "success": False}],
                       force_rows={"ee_force_000": 6, "ee_force_001": 4}, chunks=True)
        assert convert_run(run) == ["episode_000", "episode_001"]
        main = read_main(run)
        assert main["episode_000"][1]["num_samples"] == 6 and main["episode_000"][1]["success"] is True
        assert main["episode_001"][1]["num_samples"] == 4 and main["episode_001"][1]["success"] is False
        assert "ee_force" in main["episode_000"][0] and "ee_force" in main["episode_001"][0]
        extra = ef.read_companion(run)
        # chunks.npz is keyed by the run episode: only episode 0 has plans
        assert "chunk_index" in extra["episode_000"] and "chunk_index" not in extra["episode_001"]
        idx = extra["episode_000"]["chunk_index"]
        assert list(idx) == [0, 0, 0, 1, 1, 1]
        base = extra["episode_000"]["chunk_base"]
        assert base.shape == (6, 5, 3) and np.isnan(base[1]).all() and not np.isnan(base[3]).any()
        assert ef.join_extra(6, "episode_000", extra, warn=lambda m: (_ for _ in ()).throw(AssertionError(m)))


def test_no_dataset_is_an_error():
    with tempfile.TemporaryDirectory() as tmp:
        try:
            convert_run(tmp)
        except ConvertError:
            pass
        else:
            raise AssertionError("expected an error")
        assert viz_main(["convert", tmp]) == 1


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"ok   {name}")
            except Exception as e:  # noqa: BLE001
                failed += 1
                import traceback
                traceback.print_exc()
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
